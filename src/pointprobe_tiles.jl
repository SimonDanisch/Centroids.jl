# Transpose each group of routed rows into 64-row tiles, then search that
# group's packed centers through the same cooperative matrix code as cell assignment.
# Keep the closest anchors in a heap in workgroup memory. Selection uses the
# first lane, while all lanes take part in each distance reduction.
# The paired wave kernels run on Lava. Its pinned compiler exposes the XOR
# shuffle intrinsic directly, before the KernelInterface override was added.
@inline probe_shuffle_xor(value, mask) = M.Lava.subgroup_shuffle_xor(value, mask)

@inline function insert_probe_distance!(gaps, choices, gap, at, count)
    one = Int32(1)
    @inbounds begin
        gap < gaps[one] || return
        hole = one
        child = hole+hole
        while child <= count
            if child < count && gaps[child+one] > gaps[child]
                child += one
            end
            value = gaps[child]
            value > gap || break
            gaps[hole] = value
            choices[hole] = choices[child]
            hole = child
            child = hole+hole
        end
        gaps[hole] = gap
        choices[hole] = at
    end
    return
end

@inline function publish_point_probe_routes!(slots, ranks, counts, choices, row, probes, lane, width)
    # The first lane builds the heap. All lanes publish the selected routes.
    KI.barrier()
    one = Int32(1)
    base = (row-one)*probes
    @inbounds for i in lane:width:probes
        slot = choices[i]
        rank = M.Atomix.@atomic :monotonic counts[slot] += one
        slots[base+i] = slot
        ranks[base+i] = rank
    end
    return nothing
end

function point_probe_routes!(slots, ranks, counts, points, anchors, near, cell, active,
                           shortlist::Int32, ::Val{probes}, ::Val{width},
                           ::Val{paired}=Val(false)) where {probes,width,paired}
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    row = ((group.y % Int32)-one)*Int32(256)+(group.x % Int32)
    gaps = KI.localmemory(Float32,Val((probes,)),Val(1))
    choices = KI.localmemory(Int32,Val((probes,)),Val(2))
    count = Int32(probes)
    half, feature = divrem(lane-one,Int32(32))
    @inbounds begin
        row <= active[1] || return
        for i in lane:Int32(width):count
            gaps[i] = floatmax(Float32)
            choices[i] = Int32(0)
        end
        KI.barrier()
        if paired
            # Process two anchors per wave, one in each 32-lane half.
            base = (row-one)*Int32(96)+feature+one
            x = Float32(points[base])
            y = Float32(points[base+Int32(32)])
            z = Float32(points[base+Int32(64)])
            first = (cell[1]-one)*shortlist
            for at in one:Int32(2):shortlist
                anchor = near[first+min(at+half,shortlist)]
                i = (anchor-one)*Int32(96)+feature+one
                a = x-anchors[i]
                b = y-anchors[i+Int32(32)]
                c = z-anchors[i+Int32(64)]
                gap = muladd(c,c,muladd(b,b,a*a))
                gap += probe_shuffle_xor(gap,Int32(1))
                gap += probe_shuffle_xor(gap,Int32(2))
                gap += probe_shuffle_xor(gap,Int32(4))
                gap += probe_shuffle_xor(gap,Int32(8))
                gap += probe_shuffle_xor(gap,Int32(16))
                second = KI.shfl(gap,Int32(33))
                if lane == one
                    insert_probe_distance!(gaps,choices,gap,at,count)
                    at < shortlist && insert_probe_distance!(gaps,choices,second,at+one,count)
                end
            end
        else
            base = (row-one)*Int32(96)+lane
            point = if width == 64
                (Float32(points[base]),lane <= Int32(32) ? Float32(points[base+Int32(64)]) : 0f0)
            else
                (Float32(points[base]),Float32(points[base+Int32(32)]),Float32(points[base+Int32(64)]))
            end
            first = (cell[1]-one)*shortlist
            for at in one:shortlist
                anchor = near[first+at]
                gap = probe_distance96(point,anchors,anchor,lane)
                lane == one && insert_probe_distance!(gaps,choices,gap,at,count)
            end
        end
        publish_point_probe_routes!(slots,ranks,counts,choices,row,count,lane,Int32(width))
    end
    return
end

paired_point_probes(dev, lanes) = lanes==64 && is_vulkan_device(dev) && KI.supports_shuffle(dev,Float32)

function gather_probe_anchors!(packed,bias,anchors,near,cell,shortlist::Int32,columns::Int32)
    index = graphindex()
    index <= columns || return
    depth = Int32(96)
    one = Int32(1)
    @inbounds begin
        target = (index-one)*depth
        source = index <= shortlist ? (near[(cell[1]-one)*shortlist+index]-one)*depth : Int32(0)
        norm = 0f0
        for feature in one:depth
            x = index <= shortlist ? Float16(anchors[source+feature]) : Float16(0)
            packed[target+feature] = x
            v = Float32(x)
            norm = muladd(v,v,norm)
        end
        bias[index] = norm
    end
    return
end

function cooperative_probe_route_scores!(deltas,queries,anchors,bias,rows::Int32,active)
    one = Int32(1)
    tile = Int32(64)
    depth = Int32(96)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    row_tile = (group.x % Int32)-one
    column_tile = (group.y % Int32)-one
    row_start = row_tile*tile
    col_start = column_tile*tile
    @inbounds row_start < active[1] || return
    scores = cooperative_cell_products!(queries,anchors,row_start,col_start*depth,rows,depth,lane,Val(true))
    # Each wave writes one full row at a time, in shortlist tiles.
    column = (lane-one) & Int32(63)
    row_group = (lane-one) >> Int32(6)
    @inbounds begin
        b = bias[col_start+column+one]
        offset = (column_tile*(rows÷tile)+row_tile)*tile*tile+column+one
        for row in row_group:Int32(2):tile-one
            deltas[offset+row*tile] = muladd(-2f0,scores[row+one+column*tile],b)
        end
    end
    return
end

function point_probe_routes_from_scores!(slots,ranks,counts,deltas,active,rows::Int32,
                                          shortlist::Int32,::Val{probes}) where {probes}
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    tile = Int32(64)
    row = ((group.y % Int32)-one)*Int32(256)+(group.x % Int32)
    gaps = KI.localmemory(Float32,Val((probes,)),Val(1))
    choices = KI.localmemory(Int32,Val((probes,)),Val(2))
    count = Int32(probes)
    @inbounds begin
        row <= active[1] || return
        for i in lane:tile:count
            gaps[i] = floatmax(Float32)
            choices[i] = Int32(0)
        end
        KI.barrier()
        for first in Int32(0):tile:shortlist-one
            at = first+lane
            gap = at <= shortlist ? deltas[first*rows+(row-one)*tile+lane] : floatmax(Float32)
            bound = KI.shfl(lane == one ? gaps[one] : 0f0,one)
            mask = KI.sub_group_ballot(gap < bound)
            # Retain the same insertion order for entries that can enter the heap.
            while !iszero(mask)
                source = trailing_zeros(mask) % Int32 + one
                candidate = KI.shfl(gap,source)
                lane == one && insert_probe_distance!(gaps,choices,candidate,first+source,count)
                mask &= mask-UInt64(1)
            end
        end
        publish_point_probe_routes!(slots,ranks,counts,choices,row,count,lane,tile)
    end
    return
end

function point_probe_tile_offsets!(query_prefix,tile_prefix,query_threads,tile_threads,counts,near,cell,
                                        padded,shortlist::Int32,segments::Int32,stride::Int32)
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    lanes = Int32(128)
    tile = Int32(64)
    items = cld(shortlist,lanes)
    lo = (lane-one)*items+one
    hi = min(lane*items,shortlist)
    row_scan = KI.localmemory(Int32,Val((256,)),Val(1))
    tile_scan = KI.localmemory(Int32,Val((256,)),Val(2))
    total_rows = Int32(0)
    total_tiles = Int32(0)
    @inbounds begin
        base = (cell[1]-one)*shortlist
        for slot in lo:hi
            query_tiles = cld(counts[slot],tile)
            anchor = near[base+slot]
            center_tiles = (padded[anchor+one]-padded[anchor])÷tile
            query_prefix[slot] = total_rows
            tile_prefix[slot] = total_tiles
            total_rows += query_tiles
            total_tiles += query_tiles*center_tiles
        end
        row_scan[lane] = total_rows
        tile_scan[lane] = total_tiles
    end
    KI.barrier()
    at = Int32(0)
    step = one
    while step < lanes
        next = lanes-at
        @inbounds begin
            nr = row_scan[at+lane]
            nt = tile_scan[at+lane]
            if lane > step
                nr += row_scan[at+lane-step]
                nt += tile_scan[at+lane-step]
            end
            row_scan[next+lane] = nr
            tile_scan[next+lane] = nt
        end
        KI.barrier()
        at = next
        step += step
    end
    @inbounds begin
        if lane > one
            sum_rows = row_scan[at+lane-one]
            sum_tiles = tile_scan[at+lane-one]
            for slot in lo:hi
                query_prefix[slot] += sum_rows
                tile_prefix[slot] += sum_tiles
            end
        end
        if lane == lanes
            all_rows = row_scan[at+lane]
            all_tiles = tile_scan[at+lane]
            query_prefix[shortlist+one] = all_rows
            tile_prefix[shortlist+one] = all_tiles
            query_threads[1] = Int32(128)*all_rows
            threads = Int32(128)*all_tiles
            for j in one:segments
                tile_threads[j] = clamp(threads-(j-one)*stride,Int32(0),stride)
            end
        end
    end
    return
end

@inline function point_probe_tile_slot(prefix, tile, shortlist)
    lo, hi = Int32(1), shortlist+Int32(1)
    @inbounds while hi-lo > Int32(1)
        middle = lo+(hi-lo)÷Int32(2)
        if prefix[middle] <= tile
            lo = middle
        else
            hi = middle
        end
    end
    return lo
end

function scatter_point_probe_rows!(indices, query_prefix, ranks, slots, active, probes::Int32)
    i = graphindex()
    @inbounds if i <= active[1]*probes
        anchor_slot = slots[i]
        row = (i-Int32(1))÷probes+Int32(1)
        indices[Int32(64)*query_prefix[anchor_slot]+ranks[i]] = row
    end
    return
end

function transpose_point_probe_rows!(queries,indices,points,query_prefix,counts,shortlist::Int32)
    one = Int32(1)
    width = Int32(64)
    stride = Int32(66)
    depth = Int32(96)
    tile = (KI.get_group_id().x % Int32)-one
    lane = KI.get_local_id().x % Int32
    values = KI.localmemory(Float16,Val((66*96,)),Val(1))
    @inbounds begin
        slot = point_probe_tile_slot(query_prefix,tile,shortlist)
        grouped_start = (tile-query_prefix[slot])*width
        valid = min(width,counts[slot]-grouped_start)
        for i in lane:Int32(128):width*depth
            row,feature = divrem(i-one,depth)
            source = row < valid ? indices[tile*width+row+one] : one
            values[feature*stride+row+one] = row < valid ? points[(source-one)*depth+feature+one] : Float16(0)
        end
    end
    KI.barrier()
    @inbounds for i in lane:Int32(128):width*depth
        feature,row = divrem(i-one,width)
        queries[tile*width*depth+i] = values[feature*stride+row+one]
    end
    return
end

function pack_cooperative_probe_centers!(packed, bias, source, ids, d::Int32, columns::Int32)
    index = graphindex()
    index <= columns || return
    one = Int32(1)
    @inbounds begin
        center = ids[index]
        target = (index-one)*d
        from = (center-one)*d
        norm = 0f0
        for f in one:d
            value = center == 0 ? Float16(0) : Float16(source[from+f])
            packed[target+f] = value
            x = Float32(value)
            norm = muladd(x,x,norm)
        end
        bias[index] = norm
    end
    return
end

function reserve_cooperative_point_moves!(targets, claims, labels, points, centers, counts, slots, ranks,
                                tile_prefix, query_prefix, ids, minima, active, start, probes::Int32, d::Int32, k::Int32)
    row = graphindex()
    one = Int32(1)
    @inbounds begin
        row <= active[1] || return
        index = start[1]+row-one
        origin = labels[index]
        targets[row] = origin
        na = counts[origin]
        na > one || return
        best = Float32(na)/Float32(na-one)*graphdistance(points,centers,row,origin,d,k)
        chosen = origin
        base = (row-one)*probes
        for i in one:probes
            slot = slots[base+i]
            row_tile, lane = divrem(ranks[base+i]-one,Int32(64))
            query_tiles = query_prefix[slot+one]-query_prefix[slot]
            first_tile = tile_prefix[slot]+row_tile
            for tile in first_tile:query_tiles:tile_prefix[slot+one]-one
                at = tile*Int32(64)+lane+one
                gap = minima[at]
                if gap < best
                    best = gap
                    chosen = ids[at]
                end
            end
        end
        if chosen != origin
            targets[row] = chosen
            M.Atomix.@atomic :monotonic claims[origin] max index
            M.Atomix.@atomic :monotonic claims[chosen] max index
        end
    end
    return
end

function reserve_cooperative_point_moves_wave!(targets,claims,labels,points,centers,counts,slots,ranks,
                                                  tile_prefix,query_prefix,ids,minima,active,start,probes::Int32,k::Int32)
    group=KI.get_group_id()
    lane=KI.get_local_id().x % Int32
    one=Int32(1)
    tilewidth=Int32(64)
    row=((group.y % Int32)-one)*Int32(256)+(group.x % Int32)
    @inbounds begin
        row <= active[1] || return
        index=start[1]+row-one
        origin=labels[index]
        lane == one && (targets[row]=origin)
        na=counts[origin]
        na > one || return
        limit=lane == one ? Float32(na)/Float32(na-one)*graphdistance(points,centers,row,origin,Int32(96),k) : 0f0
        limit=KI.shfl(limit,one)
        best=limit
        chosen=origin
        route=typemax(Int32)
        base=(row-one)*probes
        for probe in lane:tilewidth:probes
            slot=slots[base+probe]
            row_tile,local_row=divrem(ranks[base+probe]-one,tilewidth)
            query_tiles=query_prefix[slot+one]-query_prefix[slot]
            for entry in tile_prefix[slot]+row_tile:query_tiles:tile_prefix[slot+one]-one
                at=entry*tilewidth+local_row+one
                gap=minima[at]
                if gap < best
                    best,chosen,route=gap,ids[at],probe
                end
            end
        end
        # Equal distances retain the earlier route, as in the serial scan.
        step=Int32(32)
        while step > 0
            gap=probe_shuffle_xor(best,step)
            other_route=probe_shuffle_xor(route,step)
            other_center=probe_shuffle_xor(chosen,step)
            if gap < best || (gap == best && other_route < route)
                best,chosen,route=gap,other_center,other_route
            end
            step ÷= Int32(2)
        end
        if lane == one && chosen != origin
            targets[row]=chosen
            M.Atomix.@atomic :monotonic claims[origin] max index
            M.Atomix.@atomic :monotonic claims[chosen] max index
        end
    end
    return
end

function cooperative_point_probe_minima!(ids,minima,queries,centers,bias,indices,lookup,norms,
                                    labels,label_start,addition_weights,query_prefix,tile_prefix,route_counts,
                                    padded,near,cell,shortlist::Int32,base_tile::Int32)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    tile = Int32(64)
    global_tile = (group.x % Int32)-one+base_tile
    @inbounds begin
        slot = point_probe_tile_slot(tile_prefix,global_tile,shortlist)
        query_tiles = query_prefix[slot+one]-query_prefix[slot]
        column_tile, row_tile = divrem(global_tile-tile_prefix[slot],query_tiles)
        anchor = near[(cell[1]-one)*shortlist+slot]
        row_offset = (query_prefix[slot]+row_tile)*tile
        column_offset = padded[anchor]+column_tile*tile
        valid_rows = min(tile,route_counts[slot]-row_tile*tile)
    end
    # The first matrix staging barrier also publishes the candidate metadata.
    local_targets = KI.localmemory(Int32,Val((64,)),Val(6))
    local_bias = KI.localmemory(Float32,Val((64,)),Val(7))
    local_weights = addition_weights === nothing ? nothing : KI.localmemory(Float32,Val((64,)),Val(8))
    @inbounds if lane <= tile
        column = column_offset+lane
        target = lookup[column]
        local_targets[lane] = target
        local_bias[lane] = bias[column]
        local_weights === nothing || (local_weights[lane] = target > 0 ? addition_weights[target] : 0f0)
    end
    depth = Int32(96)
    shared_scores = cooperative_cell_products!(queries,centers,row_offset*depth,column_offset*depth,
                                               tile,depth,lane,Val(true))
    # Both halves of the workgroup search the same rows over disjoint columns.
    # On ties, retain the result from the earlier columns.
    partial_gaps = KI.localmemory(Float32,Val((128,)),Val(4))
    partial_centers = KI.localmemory(Int32,Val((128,)),Val(5))
    half, local_row = divrem(lane-one,tile)
    local_row += one
    if local_row <= valid_rows
        @inbounds begin
            row = norms === nothing ? Int32(0) : indices[row_offset+local_row]
            current = labels === nothing ? Int32(0) : labels[label_start[1]+row-one]
            norm = norms === nothing ? 0f0 : norms[row]
            best = floatmax(Float32)
            center = Int32(0)
            first_column = half*Int32(32)
            for column in first_column+one:first_column+Int32(32)
                target = local_targets[column]
                if target != 0 && target != current
                    value = muladd(-2f0,shared_scores[local_row+(column-one)*tile],local_bias[column])
                    weighted = local_weights === nothing ? value : max(0f0,value+norm)*local_weights[column]
                    if weighted < best
                        best,center = weighted,target
                    end
                end
            end
            partial_gaps[lane] = best
            partial_centers[lane] = center
        end
    end
    KI.barrier()
    @inbounds if lane <= valid_rows
        right = lane+tile
        selected = partial_gaps[lane] <= partial_gaps[right] ? lane : right
        at = global_tile*tile+lane
        ids[at] = partial_centers[selected]
        minima[at] = partial_gaps[selected]
    end
    return
end

# Pad each fine-center group to a whole matrix tile. Its codebook remains
# fixed over the sweep, and the chosen moves are checked against the current sums.
function prepare_cooperative_probe_centers!(graph, source, groups::Members, keep)
    padded_offsets = Int32[0;cumsum(64 .* cld.(diff(groups.offsets),64))]
    storage_size = Int(last(padded_offsets))
    widest = maximum(diff(padded_offsets))÷64
    widemul(storage_size,96) <= typemax(Int32) ||
        throw(ArgumentError("cooperative point probe center table exceeds the device index range"))
    ids = zeros(Int32,storage_size)
    for cell in 1:length(padded_offsets)-1
        count = groups.offsets[cell+1]-groups.offsets[cell]
        copyto!(ids,padded_offsets[cell]+1,groups.index,groups.offsets[cell]+1,count)
    end
    dev = graph.dev
    padded = keep(M.Buffer(dev,padded_offsets))
    lookup = keep(M.Buffer(dev,ids))
    packed = keep(M.Buffer(dev,Float16,(96,storage_size)))
    bias = keep(M.Buffer(dev,Float32,(storage_size,)))
    M.dispatch!(graph,pack_cooperative_probe_centers!, (packed,bias,source,lookup,
                 Int32(96),Int32(storage_size)),storage_size)
    return (;padded,lookup,packed,bias,max_tiles=Int(widest))
end

function dispatch_point_probe_routes!(g,slots,ranks,counts,work,state,rows,probes,shortlist)
    dev = g.dev
    lanes = KI.sub_group_size(dev)
    paired = paired_point_probes(dev,lanes)
    columns = 64*cld(shortlist,64)
    # Bound the dense scratch. Narrow shortlists use the scalar wave search.
    if paired && shortlist >= 512 && rows%64 == 0 && widemul(rows,columns) <= (1<<25)
        queries = M.Transient.Buffer(g,Float16,96*rows)
        anchors = M.Transient.Buffer(g,Float16,96*columns)
        bias = M.Transient.Buffer(g,Float32,columns)
        deltas = M.Transient.Buffer(g,Float32,rows*columns)
        M.dispatch!(g,gather_probe_anchors!, (anchors,bias,state.anchors,state.near,work.cell,
                     Int32(shortlist),Int32(columns)),columns)
        M.dispatch!(g,transpose_grouped_rows!, (queries,work.points,work.active,Int32(96),Int32(rows),
                     Int32(96*rows)),96*rows)
        M.dispatch!(g,cooperative_probe_route_scores!, (deltas,queries,anchors,bias,Int32(rows),work.active),
                     (2rows,cld(columns,64));group=(128,1))
        M.dispatch!(g,point_probe_routes_from_scores!, (slots,ranks,counts,deltas,work.active,
                     Int32(rows),Int32(shortlist),Val(probes)),(256*64,cld(rows,256));group=(64,1))
    else
        M.dispatch!(g,point_probe_routes!, (slots,ranks,counts,work.points,state.anchors,state.near,
                     work.cell,work.active,Int32(shortlist),Val(probes),Val(lanes),Val(paired)),
                     (256*lanes,cld(rows,256));group=(lanes,1))
    end
    return nothing
end

function point_probe_tiles!(g, work, state, group_data, rows, probes, shortlist, keep)
    dev = g.dev
    maxcols = group_data.max_tiles
    query_tiles = cld(rows*probes,64)+shortlist
    maximum_tiles = query_tiles*maxcols
    tile_limit = 65535
    segments = cld(maximum_tiles,tile_limit)
    query_tiles <= tile_limit && 64*maximum_tiles <= typemax(Int32) &&
        64*96*query_tiles <= typemax(Int32) ||
        throw(ArgumentError("cooperative point probe window exceeds the device index range"))
    route_slots = M.Transient.Buffer(g,Int32,rows*probes)
    ranks = M.Transient.Buffer(g,Int32,rows*probes)
    route_counts = M.Transient.Buffer(g,Int32,shortlist)
    query_prefix = M.Transient.Buffer(g,Int32,shortlist+1)
    tile_prefix = M.Transient.Buffer(g,Int32,shortlist+1)
    query_threads = keep(M.Buffer(dev,Int32,(1,)))
    tile_threads = keep(M.Buffer(dev,Int32,(segments,)))
    query_rows = M.Transient.Buffer(g,Int32,64*query_tiles)
    queries = M.Transient.Buffer(g,Float16,64*96*query_tiles)
    ids = M.Transient.Buffer(g,Int32,64*maximum_tiles)
    minima = M.Transient.Buffer(g,Float32,64*maximum_tiles)
    norms = state.addition_weights === nothing ? nothing : M.Transient.Buffer(g,Float32,rows)
    M.dispatch!(g,clearmoveclaims!, (route_counts,nothing,Int32(shortlist)),shortlist)
    dispatch_point_probe_routes!(g,route_slots,ranks,route_counts,work,state,rows,probes,shortlist)
    M.dispatch!(g,point_probe_tile_offsets!, (query_prefix,tile_prefix,query_threads,tile_threads,route_counts,state.near,
                 work.cell,group_data.padded,Int32(shortlist),Int32(segments),Int32(128*tile_limit)),128;group=128)
    M.dispatch!(g,scatter_point_probe_rows!, (query_rows,query_prefix,ranks,route_slots,work.active,Int32(probes)),rows*probes)
    M.dispatch!(g,transpose_point_probe_rows!, (queries,query_rows,work.points,query_prefix,route_counts,Int32(shortlist)),
                 M.DeviceRange(query_threads;max=128*query_tiles,at=1);group=128)
    norms === nothing || M.dispatch!(g,grouped_point_norms!, (norms,work.points,work.active,Int32(96)),rows)
    for segment in 1:segments
        base = (segment-1)*tile_limit
        range = M.DeviceRange(tile_threads;max=128*min(tile_limit,maximum_tiles-base),at=segment)
        M.dispatch!(g,cooperative_point_probe_minima!, (ids,minima,queries,group_data.packed,group_data.bias,
                     query_rows,group_data.lookup,norms,state.labels,work.start,state.addition_weights,
                     query_prefix,tile_prefix,route_counts,group_data.padded,state.near,work.cell,
                     Int32(shortlist),Int32(base)),range;group=128)
    end
    return (;route_slots,ranks,tile_prefix,query_prefix,ids,minima)
end

function dispatch_cooperative_point_probes!(g, work, state, group_data, rows, probes, shortlist, keep)
    (;route_slots,ranks,tile_prefix,query_prefix,ids,minima) =
        point_probe_tiles!(g,work,state,group_data,rows,probes,shortlist,keep)
    args = (work.targets,state.claims,state.labels,work.points,state.centers,state.counts,route_slots,ranks,
            tile_prefix,query_prefix,ids,minima,work.active,work.start,Int32(probes))
    if paired_point_probes(g.dev,KI.sub_group_size(g.dev)) && KI.supports_shuffle(g.dev,Int32)
        M.dispatch!(g,reserve_cooperative_point_moves_wave!, (args...,Int32(state.k)),
                    (256*64,cld(rows,256));group=(64,1))
    else
        M.dispatch!(g,reserve_cooperative_point_moves!, (args...,Int32(96),Int32(state.k)),rows)
    end
    return nothing
end
