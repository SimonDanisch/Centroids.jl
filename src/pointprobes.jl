# Each sample ranks the coarse centers in its cell's shortlist. Its fine
# search reads only the selected groups, whose centers are packed consecutively.

function pack_probe_centers!(packed, centers, members, d::Int32, items::Int32, threads::Int32)
    i = graphindex()
    i <= threads || return
    one = Int32(1)
    @inbounds for at in i:threads:items
        column, feature = divrem(at-one,d)
        source = members[column+one]
        packed[at] = Float16(centers[(source-one)*d+feature+one])
    end
    return
end

function point_probe_sweep!(dev, ds::Dataset, labels, centers::Matrix{Float32}, coarse_labels,
                            coarse_centers::Matrix{Float32}, workspace;
                            probes, shortlist, anchor_count=size(coarse_centers,2), seed=1, window=16_384,
                            prepared_rows=nothing, prepared_path=nothing, stage=Returns(nothing),
                            online_sums=nothing, cooperative::Bool=false, retries::Integer=0)
    cells = size(coarse_centers,2)
    0 < probes <= min(shortlist,anchor_count) <= anchor_count <= cells ||
        throw(ArgumentError("invalid point probe anchors or shortlist"))
    stage(:point_probe_centers,0,size(centers,2))
    anchors = anchor_count==cells ? coarse_centers : first(cellpartition(dev,coarse_centers,anchor_count,seed))
    assigner = Assigner(dev,centers,anchor_count;selection_parts=cld(anchor_count,512))
    groups = try
        Members(assign!(assigner,anchors),anchor_count)
    finally
        close(assigner)
    end
    stage(:point_probe_shortlist,0,cells)
    near = cellneighbors(coarse_centers,anchors,min(shortlist,anchor_count))
    fit(points, rows, reader=nothing) = point_probe_sweep!(dev,labels,points,rows,centers,anchors,groups,near;
                                                          probes,window,stage,grouped_reader=reader,
                                                          online_sums,cooperative,retries)
    if prepared_rows === nothing
        stage(:group_samples,0,length(labels))
        return with_grouped_rows(fit,ds,coarse_labels,cells,workspace;buffered=true,
                                 report=(done,total)->stage(:group_samples,done,total))
    end
    prepared_path === nothing && return fit(prepared_rows...)
    return open(io->fit(prepared_rows...,io),prepared_path,"r")
end

@inline function probe_distance96(point::NTuple{3,Float32}, centers, column, lane)
    index = (column-Int32(1))*Int32(96)+lane
    @inbounds begin
        a = point[1]-centers[index]
        b = point[2]-centers[index+Int32(32)]
        c = point[3]-centers[index+Int32(64)]
        return KI.sub_group_reduce_add(muladd(c,c,muladd(b,b,a*a)))
    end
end

@inline function probe_distance96(point::NTuple{2,Float32}, centers, column, lane)
    index = (column-Int32(1))*Int32(96)+lane
    @inbounds begin
        delta = point[1]-centers[index]
        value = delta*delta
        if lane <= Int32(32)
            delta = point[2]-centers[index+Int32(64)]
            value = muladd(delta,delta,value)
        end
        return KI.sub_group_reduce_add(value)
    end
end

@generated function point_probe_labels!(labels, points, centers, packed, anchors, offsets, members,
                                        near, cell, start, active, d::Int32, lanes::Int32,
                                        shortlist::Int32, ::Val{probes}, ::Val{register_width},
                                        counts, claims, targets) where {probes,register_width}
    online = counts !== Nothing
    load = if register_width == 64
        quote
            base = (row-one)*Int32(96)+lane
            second = lane <= Int32(32) ? Float32(points[base+Int32(64)]) : 0f0
            point = (Float32(points[base]),second)
        end
    elseif register_width == 32
        quote
            base = (row-one)*Int32(96)+lane
            point = (Float32(points[base]),Float32(points[base+Int32(32)]),Float32(points[base+Int32(64)]))
        end
    else
        nothing
    end
    distance(table, column) = register_width == 0 ?
        :(sweepgraphdistance(points,$table,row,$column,d,lane,lanes)) :
        :(probe_distance96(point,$table,$column,lane))
    probe_gaps = [Symbol(:probe_gap_,i) for i in 1:probes]
    probe_anchors = [Symbol(:probe_anchor_,i) for i in 1:probes]
    initialize = [:( $(probe_gaps[i]) = floatmax(Float32); $(probe_anchors[i]) = Int32(0) ) for i in 1:probes]
    insert = [quote
        if $(probe_gaps[i]) < $(probe_gaps[i-1])
            ($(probe_gaps[i]),$(probe_gaps[i-1])) = ($(probe_gaps[i-1]),$(probe_gaps[i]))
            ($(probe_anchors[i]),$(probe_anchors[i-1])) = ($(probe_anchors[i-1]),$(probe_anchors[i]))
        end
    end for i in probes:-1:2]
    candidate_cost = online ? quote
        nb = counts[candidate]
        Float32(nb) / Float32(nb+one) * $(distance(:packed,:at))
    end : distance(:packed,:at)
    original_cost = online ? quote
        na = counts[origin]
        if na <= one
            lane == one && (targets[row] = origin)
            return
        end
        Float32(na) / Float32(na-one) * $(distance(:centers,:origin))
    end : distance(:centers,:origin)
    search = [quote
        anchor = $(probe_anchors[i])
        if anchor > 0
            for at in offsets[anchor]+one:offsets[anchor+one]
                candidate = members[at]
                if !($online) || candidate != origin
                    gap = $candidate_cost
                    if gap < best
                        best, chosen = gap, candidate
                    end
                end
            end
        end
    end for i in 1:probes]
    finish = if online
        quote
            if lane == one
                targets[row] = chosen
                if chosen != origin
                    M.Atomix.@atomic :monotonic claims[origin] max index
                    M.Atomix.@atomic :monotonic claims[chosen] max index
                end
            end
        end
    else
        quote
            # Verify the selected center at full center precision before moving.
            if chosen != origin && $(distance(:centers,:chosen)) < original && lane == one
                labels[index] = chosen
            end
        end
    end
    return quote
        group = KI.get_group_id()
        lane = KI.get_local_id().x % Int32
        one = Int32(1)
        row = (group.y % Int32-one)*Int32(256)+group.x % Int32
        @inbounds begin
            row <= active[1] || return
            index = start[1]+row-one
            origin = labels[index]
            $load
            original = $original_cost
            best, chosen = original, origin
            near_start = (cell[1]-one)*shortlist
            $(initialize...)
            for probe in one:shortlist
                anchor = near[near_start+probe]
                gap = $(distance(:anchors,:anchor))
                if gap < $(last(probe_gaps))
                    $(last(probe_gaps)), $(last(probe_anchors)) = gap, anchor
                    $(insert...)
                end
            end
            $(search...)
            $finish
        end
        return
    end
end

function reset_point_move_claims!(claims, targets, labels, active, start)
    row = graphindex()
    @inbounds begin
        row <= active[1] || return
        origin = labels[start[1]+row-Int32(1)]
        target = targets[row]
        origin != target || return
        zero_claim = Int32(0)
        M.Atomix.@atomic :monotonic claims[origin] min zero_claim
        M.Atomix.@atomic :monotonic claims[target] min zero_claim
    end
    return
end

function reserve_remaining_point_moves!(claims, targets, labels, points, centers, counts, active, start,
                                        d::Int32, k::Int32)
    row = graphindex()
    one = Int32(1)
    @inbounds begin
        row <= active[1] || return
        index = start[1]+row-one
        origin = labels[index]
        target = targets[row]
        origin != target || return
        na = counts[origin]
        na > one || return
        nb = counts[target]
        leave = graphdistance(points,centers,row,origin,d,k)*Float32(na)/Float32(na-one)
        enter = graphdistance(points,centers,row,target,d,k)*Float32(nb)/Float32(nb+one)
        leave > enter || return
        M.Atomix.@atomic :monotonic claims[origin] max index
        M.Atomix.@atomic :monotonic claims[target] max index
    end
    return
end

"""
Refine a warm assignment by selecting coarse groups separately for each sample,
from its cell's `near` shortlist. The Float16 search rechecks its selected
center at Float32 precision. With `online_sums`, candidates use Hartigan's
cluster-size weights and update the means after checking conflict-free moves.
For 96-dimensional data, `cooperative` batches routes into matrix tiles.
`retries` rechecks moves that competed for the same cluster in a batch.
"""
function point_probe_sweep!(dev, labels::Vector{Int32}, grouped::AbstractMatrix{Float16}, point_groups::Members,
                            centers::Matrix{Float32}, anchors::Matrix{Float32}, center_groups::Members,
                            near::Matrix{Int32}; probes::Integer, window::Integer=16_384,
                            grouped_reader::Union{Nothing,IO}=nothing, stage=Returns(nothing),
                            online_sums::Union{Nothing,ClusterSums}=nothing, cooperative::Bool=false,
                            retries::Integer=0)
    d,n = size(grouped)
    shortlist,cells = size(near)
    k = size(centers,2)
    n > 0 && d > 0 && window > 0 && 0 < probes <= shortlist <= size(anchors,2) ||
        throw(ArgumentError("invalid point probe dimensions"))
    length(labels)==n && size(centers,1)==size(anchors,1)==d &&
        length(point_groups.offsets)==cells+1 && point_groups.offsets[end]==n &&
        length(center_groups.offsets)==size(anchors,2)+1 && center_groups.offsets[end]==k ||
        throw(DimensionMismatch("point probes need matching samples, centers and cells"))
    all(in(1:k),labels) && all(in(axes(anchors,2)),near) ||
        throw(ArgumentError("invalid point probe labels or neighbors"))
    online_sums === nothing || size(online_sums.sums)==(d,k) && length(online_sums.counts)==k ||
        throw(DimensionMismatch("point probe sums must match the centers"))
    retries >= 0 && (retries == 0 || online_sums !== nothing) ||
        throw(ArgumentError("point probe retries require online sums"))
    rows = min(window,n)
    max(n,widemul(d,k),widemul(d,rows),widemul(d,size(anchors,2)),length(near)) <= typemax(Int32) ||
        throw(ArgumentError("point probes exceed the device's index range"))
    cansearchondevice(dev) || throw(ArgumentError("point probes require device subgroup reductions"))
    online_sums === nothing || KI.supports_atomics(dev) ||
        throw(ArgumentError("online point probes require device atomics"))
    lanes = KI.sub_group_size(dev)
    register_width = d==96 && lanes in (32,64) ? lanes : 0
    if cooperative
        t = M.GEMM_TILE
        shape = KI.MatrixShape(Float16,Float32,t,t,t,KI.SubgroupScope())
        register_width != 0 && online_sums !== nothing && KI.supports(dev,shape) ||
            throw(ArgumentError("cooperative point probes require 96 features, online sums and matrix support"))
    end
    buffers = M.Resource[]
    plans = M.Plan[]
    keep(resource) = (push!(buffers,resource); resource)
    function record(graph)
        plan = M.record!(M.Plan(graph;budget=Inf))
        push!(plans,plan)
        return plan
    end
    try
        resident = keep(M.Buffer(dev,Int32,(n,)))
        source = keep(device_matrix(dev,centers))
        coarse = keep(device_matrix(dev,anchors))
        neighbors = keep(M.Buffer(dev,near))
        stage(:group_labels,0,n)
        transfer_cell_labels!(dev,resident,labels,point_groups.index,Val(true),
                              (done,total)->stage(:group_labels,done,total))
        packing = M.Graph(dev)
        group_data = if cooperative
            prepare_cooperative_probe_centers!(packing,source,center_groups,keep)
        else
            packed = keep(M.Buffer(dev,Float16,(d,k)))
            offsets = keep(M.Buffer(dev,Int32.(center_groups.offsets)))
            members = keep(M.Buffer(dev,center_groups.index))
            threads = min(d*k,1<<20)
            M.dispatch!(packing,pack_probe_centers!, (packed,source,members,Int32(d),Int32(d*k),Int32(threads)),threads)
            (;packed,offsets,members)
        end
        sums, counts, claims = if online_sums === nothing
            (nothing,nothing,nothing)
        else
            coordinates = KI.supports_float64(dev) ? online_sums.sums : Float32.(online_sums.sums)
            sums = keep(device_matrix(dev,coordinates))
            counts = keep(M.Buffer(dev,Int32.(online_sums.counts)))
            claims = keep(M.Buffer(dev,Int32,(k,)))
            M.dispatch!(packing,clearmoveclaims!, (claims,nothing,Int32(k)),k)
            (sums,counts,claims)
        end
        addition_weights = if cooperative
            weights = keep(M.Buffer(dev,Float32,(k,)))
            M.dispatch!(packing,candidate_move_weights!, (weights,nothing,counts,Int32(k)),k)
            weights
        else
            nothing
        end
        M.run!(record(packing))

        slots = map(1:2) do _
            points = keep(M.Buffer(dev,Float16,(d,rows)))
            cell = keep(M.GPURef(dev,Int32(1)))
            start = keep(M.GPURef(dev,Int32(1)))
            active = keep(M.GPURef(dev,Int32(0)))
            graph = M.Graph(dev)
            targets = claims === nothing ? nothing : M.Transient.Buffer(graph,Int32,rows)
            if cooperative
                work = (;points,cell,start,active,targets)
                state = (;k,labels=resident,centers=source,anchors=coarse,near=neighbors,counts,claims,addition_weights)
                dispatch_cooperative_point_probes!(graph,work,state,group_data,rows,probes,shortlist,keep)
            else
                M.dispatch!(graph,point_probe_labels!, (resident,points,source,group_data.packed,coarse,
                             group_data.offsets,group_data.members,neighbors,cell,start,active,
                             Int32(d),Int32(lanes),Int32(shortlist),Val(probes),Val(register_width),
                             counts,claims,targets),(256*lanes,cld(rows,256));group=(lanes,1))
            end
            if claims !== nothing
                commit = (resident,nothing,sums,source,counts,points,claims,targets,active,Int32(d),nothing,start,
                          addition_weights)
                M.dispatch!(graph,commitmoves!,commit,rows)
                for _ in 1:retries
                    M.dispatch!(graph,reset_point_move_claims!, (claims,targets,resident,active,start),rows)
                    M.dispatch!(graph,reserve_remaining_point_moves!, (claims,targets,resident,points,source,
                                 counts,active,start,Int32(d),Int32(k)),rows)
                    M.dispatch!(graph,commitmoves!,commit,rows)
                end
            end
            return (;points,cell,start,active,plan=record(graph),staging=Vector{Float16}(undef,d*rows))
        end
        windows = [(;cell,first,count=min(rows,point_groups.offsets[cell+1]-first+1))
                   for cell in 1:cells for first in point_groups.offsets[cell]+1:rows:point_groups.offsets[cell+1]]
        grouped_reader === nothing || seekstart(grouped_reader)
        function read_window(window, slot)
            resize!(slot.staging,d*window.count)
            if grouped_reader === nothing
                copyto!(slot.staging,1,grouped,d*(window.first-1)+1,d*window.count)
            else
                read!(grouped_reader,slot.staging)
            end
            return slot
        end
        stage(:row_probes,0,n)
        prefetch_windows(read_window,windows,slots) do i,window,slot
            slot.points[:] = slot.staging
            slot.cell[] = Int32(window.cell)
            slot.start[] = Int32(window.first)
            slot.active[] = Int32(window.count)
            M.run!(slot.plan)
            if i%16==0 || i==length(windows)
                M.waitfor!(slot.plan)
                stage(:row_probes,window.first+window.count-1,n)
            end
        end
        M.waitidle(dev)
        stage(:restore_label_order,0,n)
        transfer_cell_labels!(dev,resident,labels,point_groups.index,Val(false),
                              (done,total)->stage(:restore_label_order,done,total))
        return labels
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,buffers)
    end
end
