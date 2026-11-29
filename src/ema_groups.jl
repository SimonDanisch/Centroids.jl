function ema_member_offsets!(offsets, members, homes, cells::Int32, k::Int32)
    cell = graphindex()
    cell <= cells+Int32(1) || return
    lo, hi = Int32(0), k
    @inbounds while lo < hi
        mid = lo+(hi-lo)÷Int32(2)
        if homes[members[mid+Int32(1)]] < cell
            lo = mid+Int32(1)
        else
            hi = mid
        end
    end
    @inbounds offsets[cell] = lo
    return
end

function grouped_ema_train!(dev, ds::Dataset, labels, initial::Matrix{Float32},
                            coarse_labels, coarse_centers, workspace;
                            probes, prepared_rows=nothing, prepared_path=nothing, follow_cells::Bool=false,
                            center_cells::Integer=size(coarse_centers,2), seed::Integer=1,
                            stage=Returns(nothing), kwargs...)
    cells = size(coarse_centers,2)
    0 < probes <= center_cells <= cells || throw(ArgumentError("invalid EMA center cells or probes"))
    stage(:group_centers,0,size(initial,2))
    anchors = center_cells == cells ? coarse_centers : first(cellpartition(dev,coarse_centers,center_cells,seed))
    assigner = Assigner(dev,initial,center_cells;selection_parts=max(1,cld(center_cells,512)))
    center_groups = try
        Members(assign!(assigner,anchors),center_cells)
    finally
        close(assigner)
    end
    stage(:group_centers,size(initial,2),size(initial,2))
    near = cellneighbors(coarse_centers,anchors,probes)
    home_neighbors = !follow_cells || anchors === coarse_centers ? near : cellneighbors(anchors,probes)
    train(points, groups, reader=nothing) = grouped_ema_train!(dev,labels,points,groups,initial,
                                         center_groups,near;grouped_reader=reader,stage,seed,kwargs...,
                                         coarse_centers=follow_cells ? anchors : nothing,home_neighbors)
    if prepared_rows === nothing
        stage(:group_samples,0,length(labels))
        return with_grouped_rows(train,ds,coarse_labels,cells,workspace;
                                 buffered=true,report=(done,total)->stage(:group_samples,done,total))
    end
    prepared_path === nothing && return train(prepared_rows...)
    return open(reader->train(prepared_rows...,reader),prepared_path,"r")
end

function ema_window_width!(width, threads, candidate_offsets, invalid, offsets, near, cell, active,
                           probes::Int32, capacity::Int32, covered,
                           segments::Int32, threads_per_segment::Int32,
                           ::Val{measure_exposure}) where {measure_exposure}
    graphindex() == Int32(1) || return
    one = Int32(1)
    total = Int32(0)
    @inbounds begin
        begin_at = (cell[1]-one)*probes
        measure_exposure || covered === nothing || (covered[near[begin_at+one]] = one)
        for p in one:probes
            q = near[begin_at+p]
            total += offsets[q+one]-offsets[q]
            candidate_offsets === nothing || (candidate_offsets[p] = total)
            measure_exposure && covered !== nothing && (covered[q] += active[1])
        end
        if total == 0 || total > capacity
            flag = total == 0 ? typemax(Int32) : total
            M.Atomix.@atomic :monotonic invalid[1] max flag
        end
        width[1] = clamp(total,one,capacity)
        if threads !== nothing
            needed = Int32(128)*cld(active[1],Int32(64))*cld(width[1],Int32(64))
            for j in one:segments
                threads[j] = clamp(needed-(j-one)*threads_per_segment,Int32(0),threads_per_segment)
            end
        end
    end
    return
end

function ema_cell_candidates!(lookup, tile, bias, centers, norms, offsets, members,
                              near, cell, prefix, width, probes::Int32, d::Int32,
                              dp::Int32, stripes::Int32)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    probe = group.x % Int32
    one = Int32(1)
    stripe = Int32(128)*(group.y % Int32-one)
    @inbounds begin
        # One group of stripes per probe copies its contiguous range of
        # candidate ids and features. The last probe slot zero-pads the tile.
        padding = probe > probes
        if padding
            first = min(width[1],prefix[probes])
            last = Int32(64)*cld(width[1],Int32(64))
            source = Int32(0)
        else
            first = probe == one ? Int32(0) : prefix[probe-one]
            last = min(width[1],prefix[probe])
            source = offsets[near[(cell[1]-one)*probes+probe]]
        end
        for i in stripe+lane:Int32(128)*stripes:(last-first)*dp
            column, feature = divrem(i-one,dp)
            center = padding ? Int32(0) : members[source+column+one]
            destination = first+column
            tile[destination*dp+feature+one] = center > 0 && feature < d ?
                centers[(center-one)*d+feature+one] : 0f0
            if feature == 0
                lookup[destination+one] = center
                bias[destination+one] = center > 0 ? norms[center] : floatmax(Float32)
            end
        end
    end
    return
end

function clear_ema_cell_coverage!(covered, cells::Int32)
    c = graphindex()
    @inbounds c <= cells && (covered[c] = Int32(0))
    return
end

function ema_global_labels!(first, lookup, active, resident, start)
    row = graphindex()
    @inbounds if row <= active[1]
        label = max(Int32(1),lookup[first[row]])
        first[row] = label
        resident === nothing || (resident[start[1]+row-Int32(1)] = label)
    end
    return
end

function keep_ema_labels!(first, gaps, lookup, points, centers, resident, start, active, width,
                          d::Int32, k::Int32)
    i = graphindex()
    @inbounds begin
        i <= active[1] || return
        j = start[1]+(i-Int32(1))
        from = resident[j]
        to = lookup[first[i]]
        first[i] = from
        (to == from || to == 0) && return
        old = graphdistance(points,centers,i,from,d,k)
        new = graphdistance(points,centers,i,to,d,k)
        if new < old
            first[i] = to
            resident[j] = to
            gaps[i] = width[1] == 1 ? old-new : min(gaps[i],old-new)
        else
            gaps[i] = new-old
        end
    end
    return
end

function keep_ema_graph_labels!(first, gaps, lookup, targets, points, centers, resident,
                                start, active, width, d::Int32, k::Int32)
    i = graphindex()
    @inbounds begin
        i <= active[1] || return
        j = start[1]+i-Int32(1)
        from = resident[j]
        grouped = lookup[first[i]]
        graph = targets[i]
        chosen = from
        best = graphdistance(points,centers,i,from,d,k)
        runner = floatmax(Float32)
        if grouped > 0
            distance = grouped == from ? best : graphdistance(points,centers,i,grouped,d,k)
            if grouped != from
                if distance < best
                    runner, best, chosen = best, distance, grouped
                else
                    runner = distance
                end
            end
            if gaps !== nothing && width[1] > 1
                runner = min(runner,distance+gaps[i])
            end
        end
        if graph != from && graph != grouped
            distance = graphdistance(points,centers,i,graph,d,k)
            if distance < best
                runner, best, chosen = best, distance, graph
            else
                runner = min(runner,distance)
            end
        end
        first[i] = chosen
        resident[j] = chosen
        gaps === nothing || (gaps[i] = runner == floatmax(Float32) ? 0f0 : runner-best)
    end
    return
end

function follow_ema_cells!(homes, centers, anchors, near, d::Int32, k::Int32,
                           probes::Int32, lanes::Int32)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    j = (group.y % Int32-one)*Int32(256)+group.x % Int32
    j <= k || return
    @inbounds begin
        home = homes[j]
        candidates = (home-one)*probes
        base = (j-one)*d
        nearest, best = home, Inf32
        for p in one:probes
            candidate = near[candidates+p]
            at = (candidate-one)*d
            squared = 0f0
            for f in lane:lanes:d
                delta = centers[base+f]-anchors[at+f]
                squared = muladd(delta,delta,squared)
            end
            distance = KI.sub_group_reduce_add(squared)
            if distance < best
                nearest, best = candidate, distance
            end
        end
        lane == one && (homes[j] = nearest)
    end
    return
end

"""
Fit a resident codebook with cost-based revival and two-level assignment.
Training shuffles contiguous windows of samples grouped by coarse cell. It
accumulates an EMA batch over several windows before updating the codebook.
An empty batch only decays a center's statistics when the batch covered its
cell. Revived centers inherit the donor's cell. The GPU rebuilds cell membership
after each revival and can move centers to nearby coarse anchors between epochs.
Warm fits can carry forward the previous assignment as an extra candidate in
each training window. Labels are returned in original order.
An optional `epoch_trace(epoch, total, mean_squared_distance)` reports a
fixed sample of the assignments made during each training epoch.
An optional `timings(epoch, passes)` reports Mantle timings for the window
search, batch reset and center update plans.
With `adjust_exposure`, each cell's decay accounts for the share of its
candidate rows that the current batch included.
With `compact_candidates`, one device dispatch packs each probe's center
indices, features and biases, padding only the last tile.
A warm fit can use `graph_candidates` to search from each row's current
center and compare the result with the two-level search.
"""
function grouped_ema_train!(dev, labels, grouped::AbstractMatrix{Float16}, point_groups::Members,
                            initial::Matrix{Float32}, center_groups::Members, near;
                            epochs::Integer, batch::Integer, window::Integer=16_384,
                            warm_weight::Real=2.0^-16, step_scale::Real=1,
                            seed::Integer=1, grouped_reader::Union{Nothing,IO}=nothing,
                            coarse_centers::Union{Nothing,Matrix{Float32}}=nothing,
                            home_neighbors=near,
                            revive_every::Integer=0,
                            report=Returns(nothing), stage=Returns(nothing), keep_existing::Bool=false,
                            retain_fit_labels::Bool=false,
                            merge_span::Integer=typemax(Int32), split_tiles::Integer=0, timings=nothing,
                            epoch_trace=nothing, adjust_exposure::Bool=false,
                            compact_candidates::Bool=false,
                            native_accumulation::Bool=native_float_atomic_add(dev),
                            combine_sums::Bool=native_accumulation && window>=2048 &&
                                               length(labels)>=5000*size(initial,2),
                            graph_candidates::Union{Nothing,Matrix{Int32}}=nothing,
                            graph_hops::Integer=4)
    d,k = size(initial)
    n = length(labels)
    probes,query_cells = size(near)
    cells = length(center_groups.offsets)-1
    epochs > 0 && 0 < window <= batch <= n && 0 < k <= n && probes > 0 && min(query_cells,cells) > 0 ||
        throw(ArgumentError("invalid grouped EMA dimensions"))
    all(in(1:cells),near) && (coarse_centers === nothing || all(in(1:cells),home_neighbors)) ||
        throw(ArgumentError("invalid EMA cell neighbor"))
    isfinite(warm_weight) && warm_weight > 0 && isfinite(step_scale) && step_scale > 0 ||
        throw(ArgumentError("invalid grouped EMA weights"))
    revive_every >= 0 || throw(ArgumentError("invalid EMA revival interval"))
    0 < merge_span <= typemax(Int32) || throw(ArgumentError("invalid EMA tile reduction span"))
    0 <= split_tiles <= typemax(UInt16) || throw(ArgumentError("invalid EMA tile dispatch limit"))
    coarse_centers === nothing || size(coarse_centers)==(d,cells) && size(home_neighbors)==(probes,cells) ||
        throw(DimensionMismatch("EMA coarse centers must use the same cells"))
    !keep_existing || all(in(1:k),labels) || throw(ArgumentError("invalid warm EMA labels"))
    !retain_fit_labels || keep_existing || throw(ArgumentError("retained fit labels need a warm start"))
    graph_candidates === nothing ||
        keep_existing && retain_fit_labels && size(graph_candidates)==(TOP,k) && graph_hops>0 ||
        throw(ArgumentError("EMA graph candidates require a matching center graph and retained labels"))
    size(grouped)==(d,n) && length(point_groups.offsets)==query_cells+1 &&
        point_groups.offsets[end]==n && length(point_groups.index)==n &&
        center_groups.offsets[end]==k && length(center_groups.index)==k ||
        throw(DimensionMismatch("EMA points and centers must use the same cells"))
    tile = M.GEMM_TILE
    shape = KI.MatrixShape(Float16,Float32,tile,tile,tile,KI.SubgroupScope())
    KI.supports(dev,shape) && cansearchondevice(dev) && KI.supports_atomics(dev) ||
        throw(ArgumentError("grouped EMA requires cooperative matrices, subgroup reductions and atomics"))
    dp = cld(d,M.SGEMM_BK)*M.SGEMM_BK
    rows = cld(window,64)*64
    combine_sums &= native_accumulation && is_vulkan_device(dev) &&
                    KI.sub_group_size(dev)==64 && KI.supports_shuffle(dev,Int32)
    initial_counts = diff(center_groups.offsets)
    widest = maximum(sum(c->initial_counts[c],view(near,:,j)) for j in axes(near,2))
    capacity = min(k,2widest+64)
    padded = cld(capacity,64)*64
    compact_candidates &= probes < typemax(UInt16)
    blocks = cld(capacity,64)
    max_tiles = cld(rows,64)*blocks
    tile_limit = iszero(split_tiles) ? Int(typemax(UInt16)) : split_tiles
    compact = max_tiles <= tile_limit || !iszero(split_tiles)
    segments = compact ? cld(max_tiles,tile_limit) : 0
    max(n,widemul(d,k),widemul(dp,padded),widemul(rows,dp),widemul(max_tiles,128)) <= typemax(Int32) ||
        throw(ArgumentError("grouped EMA exceeds the device's index range"))
    homes = Vector{Int32}(undef,k)
    for c in 1:cells, j in members(center_groups,c)
        homes[j] = c
    end
    windows = [(cell=c,lo=lo,count=min(rows,point_groups.offsets[c+1]-lo+1))
               for c in 1:query_cells for lo in point_groups.offsets[c]+1:rows:point_groups.offsets[c+1]]
    buffers = M.Resource[]
    plans = M.Plan[]
    keep(resource) = (push!(buffers,resource); resource)
    function record(graph; profile=false)
        plan = M.record!(M.Plan(graph;budget=Inf,profile))
        push!(plans,plan)
        return plan
    end
    try
        centers = keep(device_matrix(dev,initial))
        weights = keep(M.Buffer(dev,fill(Float32(warm_weight),k)))
        sum_type = native_accumulation ? Float32 : Int32
        sums = keep(M.Buffer(dev,sum_type,(d,k)))
        counts = keep(M.Buffer(dev,Int32,(k,)))
        epoch_sums = keep(M.Buffer(dev,zeros(sum_type,d,k)))
        epoch_counts = keep(M.Buffer(dev,zeros(Int32,k)))
        norms = keep(M.Buffer(dev,Float32,(k,)))
        home = keep(M.Buffer(dev,homes))
        members_by_cell = keep(M.Buffer(dev,center_groups.index))
        offsets = keep(M.Buffer(dev,Int32.(center_groups.offsets)))
        neighbors = keep(M.Buffer(dev,near))
        resident = keep(M.Buffer(dev,Int32,(n,)))
        adjacency = graph_candidates === nothing ? nothing : keep(M.Buffer(dev,graph_candidates))
        if keep_existing
            stage(:group_labels,0,n)
            transfer_cell_labels!(dev,resident,labels,point_groups.index,Val(true),
                                  (done,total)->stage(:group_labels,done,total))
        end
        covered = keep(M.Buffer(dev,Int32,(cells,)))
        group_rows = if adjust_exposure
            totals = zeros(Int32,cells)
            for c in 1:query_cells, p in 1:probes
                totals[near[p,c]] += Int32(point_groups.offsets[c+1]-point_groups.offsets[c])
            end
            keep(M.Buffer(dev,totals))
        end
        batch_ratio = adjust_exposure ? keep(M.GPURef(dev,1f0)) : nothing
        sample_stride = Int32(min(n,128))
        sample_errors = epoch_trace === nothing ? nothing : keep(M.Buffer(dev,Int32,(1024,)))
        reset_errors = if sample_errors !== nothing
            g = M.Graph(dev)
            M.dispatch!(g,clear_ema_cell_coverage!,(sample_errors,Int32(1024)),1024)
            record(g)
        end
        alpha = keep(M.GPURef(dev,1f0))
        final = keep(M.GPURef(dev,Int32(0)))
        invalid = keep(M.GPURef(dev,Int32(0)))
        revival = ema_revival_state(dev,buffers,plans,centers,weights,epoch_sums,epoch_counts,
                                      d,d,k,seed;center_cells=home)
        ak = M.AcceleratedKernels
        ids_by_cell, cell_ids = M.storage(members_by_cell), M.storage(home)
        member_scratch = ak.workspace(ak.sortperm!,ids_by_cell,cell_ids)
        update_norms!(g) = M.dispatch!(g,centernorms!, (norms,centers,Int32(d),Int32(k)),k)
        rebuild = M.Graph(dev)
        M.dispatch!(rebuild,ema_member_offsets!, (offsets,members_by_cell,home,Int32(cells),Int32(k)),cells+1)
        update_norms!(rebuild)
        rebuildplan = record(rebuild)
        followplan = if coarse_centers !== nothing
            anchors = keep(device_matrix(dev,coarse_centers))
            nearby = home_neighbors === near ? neighbors : keep(M.Buffer(dev,home_neighbors))
            follow = M.Graph(dev)
            M.dispatch!(follow,follow_ema_cells!, (home,centers,anchors,nearby,Int32(d),Int32(k),
                        Int32(probes),Int32(revival.lanes)),revival.shape(k);group=revival.group)
            record(follow)
        end

        threads = min(d*k,1<<20)
        clear!(g) = M.dispatch!(g,clear_child_sums!, (sums,counts,Int32(d*k),Int32(k),Int32(threads),
                                  revival.axis_batch,revival.gap_batch),threads)
        begin_batch = M.Graph(dev)
        clear!(begin_batch)
        M.dispatch!(begin_batch,clear_ema_cell_coverage!, (covered,Int32(cells)),cells)
        beginplan = record(begin_batch;profile=timings !== nothing)
        update = M.Graph(dev)
        M.dispatch!(update,update_ema_revival!, (centers,weights,sums,counts,revival.moments,revival.axes,
                        revival.lengths,revival.costs,revival.axis_batch,revival.gap_batch,alpha,
                        Int32(d),Int32(k),Int32(revival.lanes),home,covered,norms,
                        group_rows,batch_ratio),revival.shape(k);group=revival.group)
        updateplan = record(update;profile=timings !== nothing)
        finish = M.Graph(dev)
        M.dispatch!(finish,update_children!, (centers,epoch_sums,epoch_counts,Int32(d),Int32(d*k),Int32(threads)),threads)
        update_norms!(finish)
        finishplan = record(finish)

        slots = map(1:min(2,length(windows))) do _
            points = keep(M.Buffer(dev,Float16,(d,rows)))
            cell = keep(M.GPURef(dev,Int32(1)))
            active = keep(M.GPURef(dev,Int32(rows)))
            start = keep(M.GPURef(dev,Int32(1)))
            width = keep(M.GPURef(dev,Int32(capacity)))
            tile_threads = compact ? keep(M.Buffer(dev,Int32,(segments,))) : nothing
            function searchplan(training)
                g = M.Graph(dev)
                lookup = M.Transient.Buffer(g,Int32,padded)
                candidates = M.Transient.Buffer(g,Float16,dp,padded)
                bias = M.Transient.Buffer(g,Float32,padded)
                queries = M.Transient.Buffer(g,Float16,rows,dp)
                ids = M.Transient.Buffer(g,Int32,rows*blocks)
                minima = M.Transient.Buffer(g,Float32,rows*blocks)
                runners = training ? M.Transient.Buffer(g,Float32,rows*blocks) : nothing
                gaps = training ? M.Transient.Buffer(g,Float32,rows) : nothing
                first_center = M.Transient.Buffer(g,Int32,rows)
                prefix = compact_candidates ? M.Transient.Buffer(g,Int32,probes) : nothing
                M.dispatch!(g,ema_window_width!, (width,tile_threads,prefix,invalid,offsets,neighbors,cell,active,
                            Int32(probes),Int32(capacity),training ? covered : nothing,
                            Int32(segments),Int32(128*tile_limit),Val(adjust_exposure)),1)
                if compact_candidates
                    stripes = 16
                    M.dispatch!(g,ema_cell_candidates!, (lookup,candidates,bias,centers,norms,offsets,
                                members_by_cell,neighbors,cell,prefix,width,Int32(probes),Int32(d),Int32(dp),
                                Int32(stripes)),(128*(probes+1),stripes);group=(128,1))
                else
                    M.dispatch!(g,cellcandidates!, (lookup,offsets,members_by_cell,neighbors,cell,
                                Int32(probes),Int32(capacity),Int32(padded)),padded)
                    M.dispatch!(g,gathercenters!, (candidates,bias,centers,norms,lookup,Int32(d),Int32(dp),
                                Int32(dp*padded)),dp*padded)
                end
                M.dispatch!(g,transpose_grouped_rows!, (queries,points,active,Int32(d),Int32(rows),
                            Int32(rows*dp)),rows*dp)
                args = (ids,minima,queries,candidates,bias,active,width,Int32(rows),Int32(dp),
                        nothing,nothing,nothing,nothing,nothing,Val(compact),Val(true),runners)
                if compact
                    for segment in 1:segments
                        base = (segment-1)*tile_limit
                        range = M.DeviceRange(tile_threads;max=128*min(tile_limit,max_tiles-base),at=segment)
                        M.dispatch!(g,fused_cell_minima!, (args...,Int32(base)),range;group=128)
                    end
                else
                    M.dispatch!(g,fused_cell_minima!, args, (2rows,blocks);group=(128,1))
                end
                if blocks > merge_span
                    entries = rows*cld(blocks,merge_span)
                    partial_ids = M.Transient.Buffer(g,Int32,entries)
                    partial_min = M.Transient.Buffer(g,Float32,entries)
                    partial_runners = training ? M.Transient.Buffer(g,Float32,entries) : nothing
                    M.dispatch!(g,partial_cell_minima!, (partial_ids,partial_min,partial_runners,ids,minima,runners,
                                active,width,Int32(rows),Int32(merge_span),Int32(entries)),entries)
                    M.dispatch!(g,merge_fused_cell_minima!, (first_center,partial_ids,partial_min,active,width,
                                Int32(rows),partial_runners,gaps,Int32(merge_span)),rows)
                else
                    M.dispatch!(g,merge_fused_cell_minima!, (first_center,ids,minima,active,width,
                                Int32(rows),runners,gaps),rows)
                end
                if adjacency !== nothing
                    targets = M.Transient.Buffer(g,Int32,rows)
                    M.dispatch!(g,reservegraphmoves!, (targets,nothing,points,centers,nothing,resident,
                                adjacency,active,Int32(d),Int32(k),Int32(revival.lanes),Int32(graph_hops),start),
                                revival.shape(rows);group=revival.group)
                    M.dispatch!(g,keep_ema_graph_labels!, (first_center,gaps,lookup,targets,points,centers,
                                resident,start,active,width,Int32(d),Int32(k)),rows)
                elseif training && retain_fit_labels
                    M.dispatch!(g,keep_ema_labels!, (first_center,gaps,lookup,points,centers,resident,
                                start,active,width,Int32(d),Int32(k)),rows)
                elseif !training && keep_existing
                    M.dispatch!(g,compare_grouped_assignment!, (resident,first_center,lookup,points,centers,
                                start,active,Int32(d),Int32(k)),rows)
                else
                    M.dispatch!(g,ema_global_labels!, (first_center,lookup,active,training ? nothing : resident,start),rows)
                end
                if training
                    M.dispatch!(g,tally_ema_batch!, (sums,counts,epoch_sums,epoch_counts,queries,first_center,
                                active,final,Int32(d),Int32(rows),Int32(rows*d),Val(combine_sums)),rows*d;
                                group=combine_sums ? 128 : nothing)
                    M.dispatch!(g,tally_ema_revival!, (revival.axis_batch,revival.gap_batch,queries,centers,revival.axes,
                                first_center,gaps,active,final,Int32(d),Int32(rows),Int32(revival.lanes),
                                sample_errors,sample_errors === nothing ? nothing : start,sample_stride),
                                revival.shape(rows);group=revival.group)
                end
                return record(g;profile=training && timings !== nothing)
            end
            (;points,cell,active,start,staging=Vector{Float16}(undef,d*rows),fit=searchplan(true),assign=searchplan(false))
        end
        function read_window(j,slot)
            w = windows[j]
            resize!(slot.staging,d*w.count)
            if grouped_reader === nothing
                copyto!(slot.staging,1,grouped,d*(w.lo-1)+1,d*w.count)
            else
                seek(grouped_reader,sizeof(Float16)*d*(w.lo-1))
                read!(grouped_reader,slot.staging)
            end
            return slot
        end
        function each_window(f,selection)
            if grouped_reader === nothing
                for (i,j) in enumerate(selection)
                    f(i,j,read_window(j,slots[mod1(i,length(slots))]))
                end
            else
                prefetch_windows(f,read_window,selection,slots)
            end
            return
        end
        function run_window!(slot, w, plan)
            slot.points[:] = slot.staging
            slot.active[] = Int32(w.count)
            slot.cell[] = Int32(w.cell)
            slot.start[] = Int32(w.lo)
            M.run!(plan)
            return
        end
        order = collect(eachindex(windows))
        rng = Xoshiro(seed)
        sample_budget = max(1,(64<<20)÷(sizeof(Float16)*d*rows))
        size0 = ema_step_size(n,k,batch,epochs)*step_scale
        function rebuild_members!(follow)
            follow && followplan !== nothing && M.run!(followplan)
            ak.sortperm!(ids_by_cell,cell_ids;workspace=member_scratch)
            M.flush!(dev)
            M.run!(rebuildplan)
        end
        M.run!(rebuildplan)
        steps = 0
        for epoch in 1:epochs
            shuffle!(rng,order)
            final[] = Int32(epoch==epochs)
            reset_errors === nothing || M.run!(reset_errors)
            M.run!(beginplan)
            held, done = 0, 0
            each_window(order) do i,j,slot
                w = windows[j]
                run_window!(slot,w,slot.fit)
                done += w.count
                held += w.count
                if held >= batch || i == length(order)
                    fraction = ((epoch-1)+(done-held)/n)/epochs
                    alpha[] = Float32(clamp(size0*(0.55+0.45*cospi(fraction)),1e-4,1))
                    batch_ratio === nothing || (batch_ratio[] = Float32(held/n))
                    M.run!(updateplan)
                    steps += 1
                    if revive_every > 0 && steps%revive_every==0 &&
                       (epoch < epochs || i < length(order))
                        revive_ema!(dev,revival)
                        rebuild_members!(false)
                    end
                    i < length(order) && M.run!(beginplan)
                    held = 0
                end
                if i%sample_budget==0 || i==length(order)
                    M.waitfor!(slot.fit)
                    stage(:ema_training,(epoch-1)*n+done,epochs*n)
                end
            end
            M.waitfor!(updateplan)
            if sample_errors !== nothing
                error_parts = reinterpret(Float32,Array(M.storage(sample_errors)))
                epoch_trace(epoch,epochs,sum(Float64,error_parts)/(n÷sample_stride))
            end
            if timings !== nothing
                passes = vcat(M.timings(first(slots).fit),M.timings(beginplan),M.timings(updateplan))
                timings(epoch,passes)
            end
            if epoch < epochs && (revive_every == 0 || followplan !== nothing)
                revive_every == 0 && revive_ema!(dev,revival)
                rebuild_members!(true)
            end
            report(epoch,epochs)
        end
        M.run!(finishplan)
        followplan === nothing || rebuild_members!(true)
        stage(:ema_assignment,0,n)
        each_window(eachindex(windows)) do i,j,slot
            w = windows[j]
            run_window!(slot,w,slot.assign)
            if i%sample_budget==0 || i==length(windows)
                M.waitfor!(slot.assign)
                stage(:ema_assignment,w.lo+w.count-1,n)
            end
        end
        required = only(Array(M.storage(invalid)))
        required == 0 || error(required == typemax(Int32) ? "an EMA cell lost all nearby centers" :
                               "EMA cell search needs $required candidates, capacity was $capacity")
        stage(:restore_label_order,0,n)
        transfer_cell_labels!(dev,resident,labels,point_groups.index,Val(false),
                              (done,total)->stage(:restore_label_order,done,total))
        storage = M.storage(centers)
        for lo in 1:(1<<24):length(initial)
            copyto!(initial,lo,storage,lo,min(1<<24,length(initial)-lo+1))
        end
        return labels
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,buffers)
    end
end
