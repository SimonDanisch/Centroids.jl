@inline function streamed_ema_minimum(row,route_slots,ranks,query_prefix,tile_prefix,ids,minima,
                                      probes::Int32,first_probe::Int32,probe_step::Int32)
    one = Int32(1)
    tile = Int32(64)
    best = floatmax(Float32)
    target = Int32(0)
    @inbounds for p in first_probe:probe_step:probes
        position = (row-one)*probes+p
        slot = route_slots[position]
        row_tile, lane = divrem(ranks[position]-one,tile)
        query_tiles = query_prefix[slot+one]-query_prefix[slot]
        for entry in tile_prefix[slot]+row_tile:query_tiles:tile_prefix[slot+one]-one
            at = entry*tile+lane+one
            distance = minima[at]
            candidate = ids[at]
            if candidate > 0 && (distance < best || distance == best && candidate < target)
                best,target = distance,candidate
            end
        end
    end
    return best,target
end

@inline function retain_streamed_ema_label(source,centers,row,origin,target,k::Int32)
    depth = Int32(96)
    if target != 0 && target != origin &&
       graphdistance(source,centers,row,target,depth,k) < graphdistance(source,centers,row,origin,depth,k)
        return target
    end
    return origin
end

function select_streamed_ema_centers!(first,labels,source,centers,start,active,route_slots,ranks,
                                     query_prefix,tile_prefix,ids,minima,probes::Int32,k::Int32)
    row = graphindex()
    one = Int32(1)
    @inbounds begin
        row <= active[1] || return
        index = start[1]+row-one
        _,target = streamed_ema_minimum(row,route_slots,ranks,query_prefix,tile_prefix,ids,minima,probes,one,one)
        kept = retain_streamed_ema_label(source,centers,row,labels[index],target,k)
        labels[index] = kept
        first === nothing || (first[row] = kept)
    end
    return
end

# Each wave selects one sample's candidate and accumulates its contiguous features.
function select_and_tally_streamed_ema!(labels,source,centers,start,active,route_slots,ranks,
                                       query_prefix,tile_prefix,ids,minima,probes::Int32,k::Int32,
                                       sums,counts,epoch_sums,epoch_counts,final,score_sums,score_counts)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    width = Int32(64)
    depth = Int32(96)
    row = ((group.y % Int32)-one)*Int32(256)+(group.x % Int32)
    @inbounds begin
        row <= active[1] || return
        best,target = streamed_ema_minimum(row,route_slots,ranks,query_prefix,tile_prefix,ids,minima,probes,lane,width)
        stride = width÷Int32(2)
        while stride > 0
            v = probe_shuffle_xor(best,stride)
            j = probe_shuffle_xor(target,stride)
            if v < best || v == best && j < target
                best,target = v,j
            end
            stride ÷= Int32(2)
        end
        index = start[1]+row-one
        kept = lane == one ? retain_streamed_ema_label(source,centers,row,labels[index],target,k) : Int32(0)
        kept = KI.shfl(kept,one)
        lane == one && (labels[index] = kept)
        if sums !== nothing
            last = final[1]
            raw = (row-one)*depth
            for f in lane:width:depth
                save_ema_sum!(sums,counts,epoch_sums,epoch_counts,kept,f-one,depth,
                              source[raw+f],one,last)
            end
        elseif score_sums !== nothing
            lane == one && (M.Atomix.@atomic :monotonic score_counts[kept] += one)
            base = (kept-one)*depth
            raw = (row-one)*depth
            for feature in lane:width:depth
                add_float_bits!(score_sums,base+feature,Float64(source[raw+feature]))
            end
        end
    end
    return
end

function convert_ema_window!(half,source,active,features::Int32)
    i = graphindex()
    @inbounds if i <= active[1]*features
        half[i] = Float16(source[i])
    end
    return
end

"""
Refit a warm codebook in file order, letting each sample select its own coarse
groups. Read the original coordinates for the EMA and use Float16 tiles for
the candidate search. The coarse groups remain fixed during the fit.
With `shuffle_windows`, each training batch combines windows from across the
file while the final assignment still reads in file order.
On a device with Float64 warm-start accumulation, `score_out` can receive
the final `ClusterSums` in a `Ref{Union{Nothing,ClusterSums}}` during assignment.
"""
function pointstream_ema_train!(dev, ds::Dataset{Matrix{Float32}}, labels::Vector{Int32},
                                initial::Matrix{Float32}; epochs::Integer,batch::Integer,
                                anchors::Integer,probes::Integer,window::Integer=4096,
                                seed::Integer=1,step_scale::Real=1,
                                shuffle_windows::Bool=false,
                                score_out::Union{Nothing,Ref{Union{Nothing,ClusterSums}}}=nothing,
                                workspace=nothing,
                                report=Returns(nothing),stage=Returns(nothing))
    d,n = size(ds.points)
    k = size(initial,2)
    size(initial,1)==d==96 && length(labels)==n && 0 < k <= n <= typemax(Int32) &&
        widemul(d,k)<=typemax(Int32) && 0 < probes <= anchors <= k &&
        0 < window <= batch <= n && epochs > 0 && isfinite(step_scale) && step_scale > 0 ||
        throw(ArgumentError("invalid file-order EMA dimensions"))
    all(in(1:k),labels) || throw(ArgumentError("file-order EMA needs a complete warm assignment"))
    tile = M.GEMM_TILE
    shape = KI.MatrixShape(Float16,Float32,tile,tile,tile,KI.SubgroupScope())
    KI.supports(dev,shape) && cansearchondevice(dev) && KI.supports_atomics(dev) ||
        throw(ArgumentError("file-order EMA requires cooperative matrices and device atomics"))
    score_out === nothing || (score_out[] = nothing)
    rows = 64*cld(window,64)
    stage(:group_centers,0,k)
    rng = Xoshiro(seed)
    sample_count = min(k,64anchors)
    sample = sample_count == k ? initial : initial[:,view(randperm(rng,k),1:sample_count)]
    coarse_centers,groups = cellpartition(dev,sample,anchors,seed)
    if sample_count < k
        assigner = Assigner(dev,initial,anchors;selection_parts=cld(anchors,512))
        groups = try
            Members(assign!(assigner,coarse_centers),anchors)
        finally
            close(assigner)
        end
    end
    stage(:group_centers,k,k)
    buffers = M.Resource[]
    plans = M.Plan[]
    keep(resource) = (push!(buffers,resource); resource)
    function record(graph)
        plan = M.record!(M.Plan(graph;budget=Inf))
        push!(plans,plan)
        return plan
    end
    try
        centers = keep(device_matrix(dev,initial))
        anchor_buffer = keep(device_matrix(dev,coarse_centers))
        near = keep(M.Buffer(dev,reshape(Int32.(1:anchors),:,1)))
        cell = keep(M.GPURef(dev,Int32(1)))
        resident = keep(M.Buffer(dev,labels))
        alpha = keep(M.GPURef(dev,1f0))
        final = keep(M.GPURef(dev,Int32(0)))
        weights = keep(M.Buffer(dev,fill(Float32(batch/k),k)))
        sum_type = native_float_atomic_add(dev) ? Float32 : Int32
        sums = keep(M.Buffer(dev,sum_type,(d,k)))
        counts = keep(M.Buffer(dev,Int32,(k,)))
        epoch_sums = keep(M.Buffer(dev,zeros(sum_type,d,k)))
        epoch_counts = keep(M.Buffer(dev,zeros(Int32,k)))
        packing = M.Graph(dev)
        packed = prepare_cooperative_probe_centers!(packing,centers,groups,keep)
        packplan = record(packing)
        threads = min(d*k,1<<20)
        clear = M.Graph(dev)
        M.dispatch!(clear,clear_child_sums!, (sums,counts,Int32(d*k),Int32(k),Int32(threads)),threads)
        clearplan = record(clear)
        update = M.Graph(dev)
        M.dispatch!(update,ema_update_centers!, (centers,sums,counts,weights,alpha,
                                             Int32(d),Int32(d*k),Int32(threads)),threads)
        M.dispatch!(update,ema_update_weights!, (weights,counts,alpha,Int32(k)),k)
        updateplan = record(update)
        finish = M.Graph(dev)
        M.dispatch!(finish,update_children!, (centers,epoch_sums,epoch_counts,Int32(d),Int32(d*k),Int32(threads)),threads)
        finishplan = record(finish)
        state = (;anchors=anchor_buffer,near,labels=nothing,addition_weights=nothing)
        lanes = KI.sub_group_size(dev)
        fused_tally = paired_point_probes(dev,lanes) && KI.supports_shuffle(dev,Int32)
        collect_score = score_out !== nothing && fused_tally && canwarmondevice(dev)
        score_sums = collect_score ? keep(M.Buffer(dev,zeros(Int64,d,k))) : nothing
        score_counts = collect_score ? keep(M.Buffer(dev,zeros(Int32,k))) : nothing
        slots = map(1:2) do _
            source = keep(M.Buffer(dev,Float32,(d,rows)))
            start = keep(M.GPURef(dev,Int32(1)))
            active = keep(M.GPURef(dev,Int32(rows)))
            function search(training)
                graph = M.Graph(dev)
                points = M.Transient.Buffer(graph,Float16,d*rows)
                M.dispatch!(graph,convert_ema_window!, (points,source,active,Int32(d)),rows*d)
                work = (;points,cell,active,start)
                (;route_slots,ranks,tile_prefix,query_prefix,ids,minima) =
                    point_probe_tiles!(graph,work,state,packed,rows,probes,anchors,keep)
                if fused_tally
                    M.dispatch!(graph,select_and_tally_streamed_ema!, (resident,source,centers,start,active,
                                route_slots,ranks,query_prefix,tile_prefix,ids,minima,Int32(probes),Int32(k),
                                training ? sums : nothing,counts,epoch_sums,epoch_counts,final,
                                training ? nothing : score_sums,training ? nothing : score_counts),
                                (256*lanes,cld(rows,256));group=(lanes,1))
                else
                    first = training ? M.Transient.Buffer(graph,Int32,rows) : nothing
                    M.dispatch!(graph,select_streamed_ema_centers!, (first,resident,source,centers,start,active,
                            route_slots,ranks,query_prefix,tile_prefix,ids,minima,Int32(probes),Int32(k)),rows)
                    if training
                        transposed = M.Transient.Buffer(graph,Float32,rows,d)
                        M.dispatch!(graph,transpose_grouped_rows!, (transposed,source,active,Int32(d),
                                    Int32(rows),Int32(rows*d)),rows*d)
                        M.dispatch!(graph,tally_ema_batch!, (sums,counts,epoch_sums,epoch_counts,transposed,
                                    first,active,final,Int32(d),Int32(rows),Int32(rows*d)),rows*d)
                    end
                end
                return record(graph)
            end
            (;source,start,active,train=search(true),assign=search(false))
        end
        starts = collect(1:rows:n)
        initial_step = ema_step_size(n,k,batch,epochs)*step_scale
        report_every = max(1,(128<<20)÷(sizeof(Float32)*d*rows))
        M.run!(packplan)
        withpointreader(ds,rows) do reader
            alternate = reader === nothing ? nothing : alternate_reader(reader)
            for epoch in 1:epochs+1
                training = epoch <= epochs
                phase = training ? :ema_training : :ema_assignment
                total = training ? epochs*n : n
                epoch_start = training ? (epoch-1)*n : 0
                order = if !training
                    starts
                elseif shuffle_windows
                    shuffle(rng,starts)
                else
                    circshift(starts,rand(rng,0:length(starts)-1))
                end
                done,held = 0,0
                final[] = Int32(epoch==epochs)
                training && M.run!(clearplan)
                stage(phase,epoch_start,total)
                eachpointwindow(ds,rows,order,reader,alternate) do step,lo,count,input,offset
                    slot = slots[mod1(step,length(slots))]
                    # A full direct-read buffer can go straight to the plan.
                    # The run copies the pending store before the reader reuses it.
                    items = d*count
                    slot.source[:] = input isa Vector{Float32} && offset==1 && length(input)==items ?
                                     input : view(vec(input),offset:offset+items-1)
                    slot.start[] = Int32(lo)
                    slot.active[] = Int32(count)
                    plan = training ? slot.train : slot.assign
                    M.run!(plan)
                    done += count
                    held += count
                    if training && (held >= batch || step == length(order))
                        fraction = (epoch_start+done-held)/(epochs*n)
                        alpha[] = Float32(clamp(initial_step*(0.55+0.45*cospi(fraction)),1e-4,1))
                        M.run!(updateplan)
                        (step < length(order) || epoch < epochs) && M.run!(packplan)
                        step < length(order) && M.run!(clearplan)
                        held = 0
                    end
                    if step%report_every == 0 || step == length(order)
                        M.waitfor!(plan)
                        stage(phase,epoch_start+done,total)
                    end
                end
                if training
                    M.waitfor!(updateplan)
                    report(epoch,epochs)
                    if epoch == epochs
                        M.run!(finishplan)
                        M.run!(packplan)
                    end
                end
            end
        end
        stage(:restore_labels,0,n)
        storage = M.storage(resident)
        for first in 1:(1<<24):n
            count = min(1<<24,n-first+1)
            copyto!(labels,first,storage,first,count)
            stage(:restore_labels,first+count-1,n)
        end
        copyto!(initial,M.storage(centers))
        collect_score && (score_out[] = download_warm_sums(score_sums,score_counts,workspace))
        return labels
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,reverse(buffers))
    end
end
