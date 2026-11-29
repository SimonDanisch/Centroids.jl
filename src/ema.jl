# The batch step uses the decay-rate law of Bessa et al., arXiv:2611.09501.
ema_step_size(n,k,b,epochs) = clamp(0.8244*k^(-0.4617)*b^0.9003*n^(-0.4498)*epochs^(-0.1057),1e-4,1.0)

function gather_ema_batch!(tile, source, order, start, valid, final, d::Int32, rows::Int32, items::Int32)
    index = graphindex()
    index <= items || return
    o = Int32(1)
    feature, row = divrem(index-o,rows)
    @inbounds if row < valid[1] && feature < d
        position = start[1]+row
        sample = final[1] < 0 ? position : order[position]
        tile[index] = source[(sample-o)*d+feature+o]
    else
        tile[index] = 0f0
    end
    return
end

function ema_bias!(bias, centers, d::Int32, k::Int32, padded::Int32, ::Val{T}) where {T}
    j = graphindex()
    j <= padded || return
    @inbounds if j <= k
        base = (j-Int32(1))*d
        sum = zero(T)
        for f in Int32(1):d
            sum += abs2(T(centers[base+f]))
        end
        bias[j] = Float32(sum)
    else
        bias[j] = floatmax(Float32)
    end
    return
end

function ema_partial_minima!(ids, minima, scores, bias, rows::Int32,
                             width::Int32, columns::Int32, items::Int32, runners=nothing)
    i = graphindex()
    i <= items || return
    o = Int32(1)
    block, row = divrem(i-o, rows)
    first = block*width+o
    best = floatmax(Float32)
    runner = best
    center = first
    @inbounds begin
        for j in first:min(first+width-o, columns)
            value = muladd(-2f0, scores[row+o+(j-o)*rows], bias[j])
            if value < best
                runners === nothing || (runner = best)
                best = value
                center = j
            elseif runners !== nothing && value < runner
                runner = value
            end
        end
        ids[i] = center
        minima[i] = best
        runners === nothing || (runners[i] = runner)
    end
    return
end

function ema_merge_minima!(labels, ids, minima, rows::Int32, blocks::Int32,
                            runners=nothing, gaps=nothing)
    i = graphindex()
    i <= rows || return
    o = Int32(1)
    best = floatmax(Float32)
    runner = best
    center = o
    @inbounds begin
        for block in Int32(0):blocks-o
            at = i + block*rows
            value = minima[at]
            if value < best
                runners === nothing || (runner = min(runner,best,runners[at]))
                best = value
                center = ids[at]
            elseif runners !== nothing
                runner = min(runner,value)
            end
        end
        labels[i] = center
        gaps === nothing || (gaps[i] = runner == floatmax(Float32) ? 0f0 : runner-best)
    end
    return
end

@inline function add_ema_sum!(sums, i, value::Float32)
    if eltype(sums) === Float32
        @inbounds M.Atomix.@atomic :monotonic sums[i] += value
    else
        add_float_bits!(sums,i,value)
    end
    return
end

@inline function save_ema_sum!(sums, counts, epoch_sums, epoch_counts,
                               center, feature, d, value, count, final)
    one = Int32(1)
    at = (center-one)*d+feature+one
    @inbounds begin
        add_ema_sum!(sums,at,value)
        feature == 0 && (M.Atomix.@atomic :monotonic counts[center] += count)
        if final == one
            add_ema_sum!(epoch_sums,at,value)
            feature == 0 && (M.Atomix.@atomic :monotonic epoch_counts[center] += count)
        end
    end
    return
end

function tally_ema_batch!(sums, counts, epoch_sums, epoch_counts, points, labels, valid, final,
                          d::Int32, rows::Int32, items::Int32,
                          ::Val{combine}=Val(false)) where {combine}
    i = graphindex()
    i <= items || return
    o = Int32(1)
    feature, row = divrem(i-o,rows)
    @inbounds begin
        last = final[1]
        present = row < valid[1] && last >= 0
        if combine
            # Lanes in this wave visit one feature across consecutive rows.
            # Sum contributions to the leading lane's center before updating it.
            lane = KI.get_sub_group_local_id(Int32)
            center = present ? labels[row+o] : Int32(0)
            first_center = KI.shfl(center,o)
            shared = present && center == first_center
            count = count_ones(KI.sub_group_ballot(shared)) % Int32
            if count >= Int32(8)
                total = KI.sub_group_reduce_add(shared ? Float32(points[i]) : 0f0)
                lane == o && save_ema_sum!(sums,counts,epoch_sums,epoch_counts,
                                          first_center,feature,d,total,count,last)
                shared && return
            end
        end
        present || return
        save_ema_sum!(sums,counts,epoch_sums,epoch_counts,
                      labels[row+o],feature,d,Float32(points[i]),o,last)
    end
    return
end

function ema_update_centers!(centers, sums, counts, weights, alpha, d::Int32, items::Int32, threads::Int32)
    i = graphindex()
    i <= threads || return
    o = Int32(1)
    @inbounds begin
        step = alpha[1]
        for f in i:threads:items
            j = (f-o)÷d+o
            count = counts[j]
            count > 0 || continue
            old_weight = (1f0-step)*weights[j]
            numerator = muladd(step,reinterpret(Float32,sums[f]),old_weight*centers[f])
            centers[f] = numerator / muladd(step,Float32(count),old_weight)
        end
    end
    return
end

function ema_update_weights!(weights, counts, alpha, k::Int32)
    j = graphindex()
    @inbounds if j <= k
        step = alpha[1]
        weights[j] = muladd(step,Float32(counts[j]),(1f0-step)*weights[j])
    end
    return
end

function tally_ema_revival!(axis_batch, gap_batch, points, centers, axes, labels, gaps, valid, final,
                            d::Int32, rows::Int32, lanes::Int32, sample_errors=nothing,
                            start=nothing, sample_stride::Int32=Int32(1))
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    row = (group.y % Int32-one)*Int32(256)+group.x % Int32
    @inbounds begin
        row <= valid[1] && final[1] >= 0 || return
        j = labels[row]
        base = (j-one)*d
        projection = 0f0
        for f in lane:lanes:d
            delta = points[row+(f-one)*rows]-centers[base+f]
            projection = muladd(delta,axes[base+f],projection)
        end
        projection = KI.sub_group_reduce_add(projection)
        lane == one && add_ema_sum!(gap_batch,j,gaps[row])
        for f in lane:lanes:d
            delta = points[row+(f-one)*rows]-centers[base+f]
            add_ema_sum!(axis_batch,base+f,projection*delta)
        end
        if sample_errors !== nothing
            sample = start[1]+row-one
            if sample%sample_stride==0
                squared = 0f0
                for f in lane:lanes:d
                    delta = points[row+(f-one)*rows]-centers[base+f]
                    squared = muladd(delta,delta,squared)
                end
                distance = KI.sub_group_reduce_add(squared)
                bucket = (sample÷sample_stride)%Int32(1024)+one
                lane == one && add_float_bits!(sample_errors,bucket,distance)
            end
        end
    end
    return
end

function update_ema_revival!(centers, weights, sums, counts, moments, axes, lengths,
                             cost, axis_batch, gap_batch, alpha,
                             d::Int32, k::Int32, lanes::Int32, homes=nothing, covered=nothing,
                             norms=nothing, group_rows=nothing, batch_ratio=nothing)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    j = (group.y % Int32-one)*Int32(256)+group.x % Int32
    @inbounds begin
        j <= k || return
        step = alpha[1]
        step > 0f0 || return
        retained = 1f0-step
        count = counts[j]
        covered === nothing || count > 0 || covered[homes[j]] > 0 || return
        if group_rows !== nothing
            home = homes[j]
            observed = covered[home]
            if observed > 0
                ratio = Float32(observed)/(Float32(group_rows[home])*batch_ratio[1])
                effective = min(1f0,step*ratio)
                retained = 1f0-effective
                step = effective/ratio
            end
        end
        old_weight = KI.sub_group_reduce_add(lane == one ? retained*weights[j] : 0f0)
        weight = muladd(step,Float32(count),old_weight)
        base = (j-one)*d
        squared = 0f0
        center_squared = 0.0
        for f in lane:lanes:d
            at = base+f
            value = muladd(step,reinterpret(Float32,axis_batch[at]),retained*moments[at])
            moments[at] = value
            squared = muladd(value,value,squared)
            if count > 0
                updated = muladd(step,reinterpret(Float32,sums[at]),old_weight*centers[at])/weight
                centers[at] = updated
                norms === nothing || (center_squared += abs2(Float64(updated)))
            end
        end
        if norms !== nothing && count > 0
            center_norm = KI.sub_group_reduce_add(center_squared)
            lane == one && (norms[j] = Float32(center_norm))
        end
        norm = sqrt(KI.sub_group_reduce_add(squared))
        if lane == one
            lengths[j] = norm
            cost[j] = muladd(step,reinterpret(Float32,gap_batch[j]),retained*cost[j])
            weights[j] = weight
        end
        if norm > 0f0
            for f in lane:lanes:d
                axes[base+f] = moments[base+f]/norm
            end
        end
    end
    return
end

function rank_ema_donors!(keys, cheap, costs, lengths, weights, cost_order, k::Int32)
    j = graphindex()
    @inbounds if j <= k
        middle = (k+Int32(1))÷Int32(2)
        upper = k÷Int32(2)+Int32(1)
        threshold = 0.15f0*(costs[cost_order[middle]]+costs[cost_order[upper]])
        weak = costs[j] <= 0f0 || costs[j] < threshold
        cheap[j] = Int32(weak)
        keys[j] = weak || weights[j] <= 0f0 ? -floatmax(Float32) : lengths[j]
    end
    return
end

function split_ema_centers!(centers, weights, costs, axes, moments, lengths,
                            keys, cheap, cost_order, donor_order, epoch_sums, epoch_counts,
                            d::Int32, k::Int32, lanes::Int32, center_cells=nothing)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    j = (group.y % Int32-one)*Int32(256)+group.x % Int32
    @inbounds begin
        j <= k || return
        replace, donor = cost_order[j], donor_order[j]
        cheap[replace] != 0 && keys[donor] > 0f0 || return
        # All lanes use the original weight before the first lane halves it.
        spread = lane == one ? sqrt(Float32(2/π)*keys[donor]/weights[donor]) : 0f0
        spread = KI.sub_group_reduce_add(spread)
        a, b = (replace-one)*d, (donor-one)*d
        for f in lane:lanes:d
            direction = axes[b+f]
            center = centers[b+f]
            centers[a+f] = muladd(spread,direction,center)
            centers[b+f] = muladd(-spread,direction,center)
            axes[a+f] = direction
            moment = Float32(0.5-1/π)*moments[b+f]
            moments[a+f] = moment
            moments[b+f] = moment
            epoch_sums[a+f] = Int32(0)
            epoch_sums[b+f] = Int32(0)
        end
        if lane == one
            center_cells === nothing || (center_cells[replace] = center_cells[donor])
            weights[replace] = weights[donor] *= 0.5f0
            costs[replace] = costs[donor] *= 0.5f0
            lengths[replace] = lengths[donor] *= Float32(0.5-1/π)
            epoch_counts[replace] = Int32(0)
            epoch_counts[donor] = Int32(0)
        end
    end
    return
end

function ema_revival_state(dev, buffers, plans, centers, weights, epoch_sums, epoch_counts,
                           d, dp, k, seed; center_cells=nothing)
    lanes = KI.sub_group_size(dev)
    shape(rows) = (256*lanes,cld(rows,256))
    group = (lanes,1)
    axes_host = zeros(Float32,dp,k)
    rng = Xoshiro(seed)
    for j in 1:k
        direction = view(axes_host,1:d,j)
        randn!(rng,direction)
        direction ./= sqrt(sum(abs2,direction))
    end
    axes = M.Buffer(dev,axes_host)
    moments = M.Buffer(dev,zeros(Float32,dp,k))
    lengths = M.Buffer(dev,Float32,(k,))
    costs = M.Buffer(dev,zeros(Float32,k))
    sum_type = eltype(epoch_sums)
    axis_batch = M.Buffer(dev,sum_type,(dp,k))
    gap_batch = M.Buffer(dev,sum_type,(k,))
    keys = M.Buffer(dev,Float32,(k,))
    cheap = M.Buffer(dev,Int32,(k,))
    cost_order = M.Buffer(dev,Int32,(k,))
    donor_order = M.Buffer(dev,Int32,(k,))
    append!(buffers,(axes,moments,lengths,costs,axis_batch,gap_batch,keys,cheap,cost_order,donor_order))
    rank = M.Graph(dev)
    M.dispatch!(rank,rank_ema_donors!, (keys,cheap,costs,lengths,weights,cost_order,Int32(k)),k)
    rankplan = M.record!(M.Plan(rank;budget=Inf))
    push!(plans,rankplan)
    split = M.Graph(dev)
    M.dispatch!(split,split_ema_centers!, (centers,weights,costs,axes,moments,lengths,
                keys,cheap,cost_order,donor_order,epoch_sums,epoch_counts,
                Int32(dp),Int32(k),Int32(lanes),center_cells),shape(k);group)
    splitplan = M.record!(M.Plan(split;budget=Inf))
    push!(plans,splitplan)
    ak = M.AcceleratedKernels
    bycost, cost_values = M.storage(cost_order), M.storage(costs)
    bylength, donor_keys = M.storage(donor_order), M.storage(keys)
    cost_scratch = ak.workspace(ak.sortperm!,bycost,cost_values)
    donor_scratch = ak.workspace(ak.sortperm!,bylength,donor_keys;rev=true)
    return (;axes,moments,lengths,costs,axis_batch,gap_batch,lanes,shape,group,rankplan,splitplan,
             bycost,cost_values,bylength,donor_keys,cost_scratch,donor_scratch)
end

function revive_ema!(dev, revival)
    ak = M.AcceleratedKernels
    ak.sortperm!(revival.bycost,revival.cost_values;workspace=revival.cost_scratch)
    M.flush!(dev)
    M.run!(revival.rankplan)
    ak.sortperm!(revival.bylength,revival.donor_keys;rev=true,workspace=revival.donor_scratch)
    M.flush!(dev)
    M.run!(revival.splitplan)
    return nothing
end

"""
Fit a flat codebook with exponentially averaged cluster means. Resident
training shuffles rows. Streamed training reads contiguous windows, shuffled
between epochs for cost-based revival. With `cost_based_revival`, the GPU accumulates the gap to the
second closest center and tracks each cluster's main direction. It uses those
statistics to replace cheap centers with splits after every five steps.
`cooperative` uses Float16 products with Float32 accumulation for assignment.
The caller verifies labels in a separate assignment pass.
"""
function ema_train!(dev, ds::Dataset{Matrix{Float32}}, initial::Matrix{Float32};
                    epochs::Integer, batch::Integer, step_scale::Real=1,
                    streamed::Bool=false, warm_weight::Real=2.0^-16,
                    labels::Union{Nothing,Vector{Int32}}=nothing,
                    seed::Integer=1, report=Returns(nothing), progress=Returns(nothing),
                    cost_based_revival::Bool=false, cooperative::Bool=false, prefetch::Bool=false)
    d,n = size(ds.points)
    k = size(initial,2)
    d > 0 && 0 < k <= n || throw(ArgumentError("invalid sample or center count"))
    epochs > 0 && 0 < batch <= n && isfinite(step_scale) && step_scale > 0 ||
        throw(ArgumentError("invalid EMA training budget"))
    isfinite(warm_weight) && warm_weight > 0 || throw(ArgumentError("invalid initial EMA weight"))
    size(initial,1)==d || throw(DimensionMismatch("initial centers have the wrong feature count"))
    labels === nothing || length(labels)==n ||
        throw(DimensionMismatch("expected one output label per sample"))
    !cost_based_revival || cansearchondevice(dev) && KI.supports_atomics(dev) ||
        throw(ArgumentError("cost-based revival requires device subgroup reductions and atomics"))
    if cooperative
        tile = M.GEMM_TILE
        matrix_shape = KI.MatrixShape(Float16,Float32,tile,tile,tile,KI.SubgroupScope())
        KI.supports(dev,matrix_shape) || throw(ArgumentError("device lacks cooperative Float16 matrix operations"))
    end
    # The fused minimum kernel works on 64×64 tiles independently of GEMM's
    # larger cooperative matrix dispatch tiles.
    bm = cooperative ? 64 : M.SGEMM_BM
    bn = cooperative ? 64 : M.SGEMM_BN
    rows = cld(batch,bm)*bm
    kp = cld(k,bn)*bn
    dp = cld(d,M.SGEMM_BK)*M.SGEMM_BK
    bias_precision = Val(KI.supports_float64(dev) ? Float64 : Float32)
    padded = zeros(Float32,dp,kp)
    padded[1:d,1:k] = initial
    centers = M.Buffer(dev,padded)
    sums = M.Buffer(dev,Int32,(dp,k))
    counts = M.Buffer(dev,Int32,(k,))
    epoch_sums = M.Buffer(dev,zeros(Int32,dp,k))
    epoch_counts = M.Buffer(dev,zeros(Int32,k))
    weights = M.Buffer(dev,fill(Float32(warm_weight),k))
    order = M.Buffer(dev,Int32.(1:(streamed ? batch : n)))
    start = M.GPURef(dev,Int32(1))
    valid = M.GPURef(dev,Int32(batch))
    alpha = M.GPURef(dev,1f0)
    final = M.GPURef(dev,Int32(0))
    buffers = M.Resource[centers,sums,counts,epoch_sums,epoch_counts,weights,order,start,valid,alpha,final]
    plans = M.Plan[]
    try
        active_width = cooperative ? M.GPURef(dev,Int32(k)) : nothing
        active_width === nothing || push!(buffers,active_width)
        threads = min(dp*k,1<<20)
        revival = cost_based_revival ?
                  ema_revival_state(dev,buffers,plans,centers,weights,epoch_sums,epoch_counts,d,dp,k,seed) : nothing
        slots = map(1:(streamed ? 2 : 1)) do _
            source = streamed ? M.Buffer(dev,Float32,(d,batch)) : M.Buffer(dev,ds.points)
            push!(buffers,source)
            g = M.Graph(dev)
            tile = M.Transient.Buffer(g,Float32,rows,dp)
            bias = M.Transient.Buffer(g,Float32,kp)
            first = if labels === nothing
                M.Transient.Buffer(g,Int32,rows)
            else
                output = M.Buffer(dev,Int32,(rows,))
                push!(buffers,output)
                output
            end
            width = cooperative ? bn : 256
            blocks = cld(k,width)
            ids = M.Transient.Buffer(g,Int32,rows*blocks)
            minima = M.Transient.Buffer(g,Float32,rows*blocks)
            runners = revival === nothing ? nothing : M.Transient.Buffer(g,Float32,rows*blocks)
            gaps = revival === nothing ? nothing : M.Transient.Buffer(g,Float32,rows)
            axis_batch = revival === nothing ? nothing : revival.axis_batch
            gap_batch = revival === nothing ? nothing : revival.gap_batch
            M.dispatch!(g,clear_child_sums!, (sums,counts,Int32(dp*k),Int32(k),Int32(threads),axis_batch,gap_batch),threads)
            M.dispatch!(g,gather_ema_batch!, (tile,source,order,start,valid,final,Int32(d),Int32(rows),Int32(rows*dp)),rows*dp)
            M.dispatch!(g,ema_bias!, (bias,centers,Int32(dp),Int32(k),Int32(kp),bias_precision),kp)
            if cooperative
                queries = M.Transient.Buffer(g,Float16,rows,dp)
                codebook = M.Transient.Buffer(g,Float16,dp,kp)
                M.dispatch!(g,pack_grouped_rows!, (queries,tile,Int32(rows*dp)), rows*dp)
                M.dispatch!(g,pack_grouped_rows!, (codebook,centers,Int32(dp*kp)), dp*kp)
                M.dispatch!(g,fused_cell_minima!, (ids,minima,queries,codebook,bias,valid,active_width,
                            Int32(rows),Int32(dp),nothing,nothing,nothing,nothing,nothing,
                            Val(false),Val(true),runners),(2rows,blocks);group=(128,1))
                M.dispatch!(g,merge_fused_cell_minima!, (first,ids,minima,valid,active_width,
                            Int32(rows),runners,gaps),rows)
            else
                scores = M.Transient.Buffer(g,Float32,rows,kp)
                M.scalar_gemm_dispatch!(g,scores,tile,centers,rows,kp,dp,1f0,0f0;name="scores")
                M.dispatch!(g,ema_partial_minima!, (ids,minima,scores,bias,Int32(rows),Int32(width),
                                                   Int32(k),Int32(rows*blocks),runners),rows*blocks)
                M.dispatch!(g,ema_merge_minima!, (first,ids,minima,Int32(rows),Int32(blocks),runners,gaps),rows)
            end
            M.dispatch!(g,tally_ema_batch!, (sums,counts,epoch_sums,epoch_counts,tile,first,valid,final,
                                             Int32(dp),Int32(rows),Int32(rows*dp)),rows*dp)
            if revival === nothing
                M.dispatch!(g,ema_update_centers!, (centers,sums,counts,weights,alpha,
                            Int32(dp),Int32(dp*k),Int32(threads)),threads)
                M.dispatch!(g,ema_update_weights!, (weights,counts,alpha,Int32(k)),k)
            else
                M.dispatch!(g,tally_ema_revival!, (revival.axis_batch,revival.gap_batch,tile,centers,
                            revival.axes,first,gaps,valid,final,Int32(dp),Int32(rows),Int32(revival.lanes)),
                            revival.shape(rows);group=revival.group)
                M.dispatch!(g,update_ema_revival!, (centers,weights,sums,counts,
                            revival.moments,revival.axes,revival.lengths,revival.costs,
                            revival.axis_batch,revival.gap_batch,alpha,Int32(dp),Int32(k),Int32(revival.lanes)),
                            revival.shape(k);group=revival.group)
            end
            plan = M.record!(M.Plan(g))
            push!(plans,plan)
            return (; source,plan,first)
        end
        finish = M.Graph(dev)
        M.dispatch!(finish,update_children!, (centers,epoch_sums,epoch_counts,Int32(dp),Int32(dp*k),Int32(threads)),threads)
        finishplan = M.record!(M.Plan(finish))
        push!(plans,finishplan)
        rng = Xoshiro(seed)
        indices = streamed ? Int32[] : Int32.(1:n)
        blocks = cld(n,batch)
        window_order = streamed && cost_based_revival ? collect(0:blocks-1) : nothing
        schedule = epochs*blocks
        size0 = ema_step_size(n,k,batch,epochs)*step_scale
        step = 0
        withpointreader(ds,batch) do reader
            alternate = streamed && prefetch && reader !== nothing ?
                        alternate_reader(reader) : nothing
            for epoch in 1:epochs
                rotation = streamed && window_order === nothing && epoch>1 ? rand(rng,0:blocks-1) : 0
                window_order === nothing || shuffle!(rng,window_order)
                if !streamed
                    shuffle!(rng,indices)
                    copyto!(M.storage(order),indices)
                end
                final[] = Int32(epoch==epochs)
                done = 0
                starts = [batch*(window_order === nothing ? mod(b-1+rotation,blocks) : window_order[b])+1
                          for b in 1:blocks]
                eachpointwindow(ds,batch,starts,reader,alternate;streamed) do b,lo,count,source,offset
                    slot = slots[mod1(b,length(slots))]
                    if streamed
                        b>length(slots) && M.waitfor!(slot.plan)
                        copyto!(M.storage(slot.source),1,source,offset,d*count)
                    end
                    fraction = step/max(1,schedule-1)
                    alpha[] = Float32(clamp(size0*(0.55+0.45*cospi(fraction)),1e-4,1))
                    start[] = streamed ? Int32(1) : Int32(lo)
                    valid[] = Int32(count)
                    M.run!(slot.plan)
                    step += 1
                    if revival !== nothing && step%5==0 && step < schedule
                        revive_ema!(dev,revival)
                    end
                    step%32==0 && M.waitfor!(slot.plan)
                    done += count
                    progress(epoch,done,n)
                end
                foreach(slot->M.waitfor!(slot.plan),slots)
                report(epoch,epochs)
            end
        end
        M.run!(finishplan)
        M.waitfor!(finishplan)
        if labels !== nothing
            alpha[] = 0f0
            final[] = Int32(-1)
            progress(epochs+1,0,n)
            pending = zeros(Int,length(slots))
            function collect_labels(at)
                lo = pending[at]
                count = min(batch,n-lo+1)
                slot = slots[at]
                M.waitfor!(slot.plan)
                copyto!(labels,lo,M.storage(slot.first),1,count)
                progress(epochs+1,lo+count-1,n)
            end
            withpointreader(ds,batch) do reader
                alternate = streamed && prefetch && reader !== nothing ?
                            alternate_reader(reader) : nothing
                eachpointwindow(ds,batch,1:batch:n,reader,alternate;streamed) do b,lo,count,source,offset
                    at = mod1(b,length(slots))
                    pending[at]>0 && collect_labels(at)
                    slot = slots[at]
                    streamed && copyto!(M.storage(slot.source),1,source,offset,d*count)
                    start[] = streamed ? Int32(1) : Int32(lo)
                    valid[] = Int32(count)
                    M.run!(slot.plan)
                    pending[at] = lo
                end
            end
            for at in sortperm(pending)
                pending[at]>0 && collect_labels(at)
            end
        end
        host = Array(M.storage(centers))
        initial .= view(host,1:d,1:k)
        return initial
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,buffers)
    end
end
