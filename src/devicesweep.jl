"A new window can reserve any cluster, and starts with no accepted moves."
function clearmoveclaims!(claims, moved, k::Int32)
    j = graphindex()
    @inbounds begin
        j <= k && (claims[j] = Int32(0))
        moved !== nothing && j == 1 && (moved[1] = Int32(0))
    end
    return
end

function reservemoves!(targets, claims, points, centers, counts, labels, ids, valid,
                       d::Int32, k::Int32, graph_only::Bool, start=nothing)
    i = graphindex()
    @inbounds begin
        i <= valid[1] || return
        claim = start === nothing ? i : start[1]+(i-Int32(1))
        a = labels[claim]
        targets[i] = a
        na = counts[a]
        na > 1 || return
        last = Int32(TOP)
        base = ((graph_only ? a : i)-Int32(1))*last
        best = Float32(na) / Float32(na-Int32(1)) * graphdistance(points, centers, i, a, d, k)
        chosen = a
        for slot in Int32(1):last
            b = ids[base+slot]
            (a == b || !(0 < b <= k)) && continue
            nb = counts[b]
            distance = Float32(nb) / Float32(nb+Int32(1)) * graphdistance(points, centers, i, b, d, k)
            if distance < best
                best = distance
                chosen = b
            end
        end
        if a != chosen
            targets[i] = chosen
            M.Atomix.@atomic :monotonic claims[a] max claim
            M.Atomix.@atomic :monotonic claims[chosen] max claim
        end
    end
    return
end

@inline function sweepgraphdistance(points, centers, i, j, d, lane, lanes)
    one = Int32(1)
    row = (i - one) * d
    center = (j - one) * d
    distance = 0f0
    @inbounds for f in lane:lanes:d
        difference = Float32(points[row+f]) - Float32(centers[center+f])
        distance = muladd(difference, difference, distance)
    end
    return KI.sub_group_reduce_add(distance)
end

"""Search the closest alternative's neighbors with one subgroup per sample."""
function reservegraphmoves!(targets, claims, points, centers, counts, labels, ids, valid,
                            d::Int32, k::Int32, lanes::Int32, hops::Int32, start=nothing)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    i = (group.y % Int32 - one) * Int32(256) + group.x % Int32
    @inbounds begin
        i <= valid[1] || return
        claim = start === nothing ? i : start[1]+(i-one)
        a = labels[claim]
        if lane == one
            targets[i] = a
        end
        na = counts === nothing ? Int32(2) : counts[a]
        na > one || return
        own = sweepgraphdistance(points, centers, i, a, d, lane, lanes)
        best = counts === nothing ? own : Float32(na) / Float32(na-one) * own
        chosen = a
        current = a
        previous = Int32(0)
        width = Int32(TOP)
        for _ in one:hops
            base = (current-one) * width
            alternate = Int32(0)
            alternate_gain = floatmax(Float32)
            for slot in one:width
                b = ids[base+slot]
                (b == a || b == current || b == previous || !(0 < b <= k)) && continue
                distance = sweepgraphdistance(points, centers, i, b, d, lane, lanes)
                nb = counts === nothing ? Int32(0) : counts[b]
                gain = counts === nothing ? distance : Float32(nb) / Float32(nb+one) * distance
                if gain < best
                    best = gain
                    chosen = b
                end
                if gain < alternate_gain
                    alternate_gain = gain
                    alternate = b
                end
            end
            alternate == 0 && break
            previous, current = current, alternate
        end
        if lane == one && a != chosen
            targets[i] = chosen
            if claims !== nothing
                M.Atomix.@atomic :monotonic claims[a] max claim
                M.Atomix.@atomic :monotonic claims[chosen] max claim
            end
        end
    end
    return
end

function graph_removal_costs!(labels, points, centers, graph, costs, errors, recipients, valid,
                              d::Int32, k::Int32, lanes::Int32)
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    i = (group.y % Int32 - one) * Int32(256) + group.x % Int32
    @inbounds begin
        i <= valid[1] || return
        a = labels[i]
        own = sweepgraphdistance(points, centers, i, a, d, lane, lanes)
        best = floatmax(Float32)
        other = a
        width = Int32(TOP)
        selected = width+one
        base = (a-one)*width
        for slot in one:width
            b = graph[base+slot]
            (b == a || !(0 < b <= k)) && continue
            distance = sweepgraphdistance(points, centers, i, b, d, lane, lanes)
            if distance < best
                best = distance
                other = b
                selected = slot
            end
        end
        if lane == one
            labels[i] = other
            errors === nothing || add_float_bits!(errors, a, own)
            M.Atomix.@atomic :monotonic recipients[a] |= one << (selected-one)
            other == a || add_float_bits!(costs, a, max(0f0,best-own))
        end
    end
    return
end

"""Estimate removal costs and record the best surviving neighbor of each row."""
function graph_removal_costs(dev, ds, labels, centers, graph; window=65_536,
                             progress=Returns(nothing), collect_rows=nothing, workspace=nothing,
                             collect_errors::Bool=true)
    cansearchondevice(dev) && KI.supports_atomics(dev) ||
        throw(ArgumentError("removal costs require device subgroup reductions and atomics"))
    d, k = size(centers)
    n = length(labels)
    rows = min(window,n)
    lanes = KI.sub_group_size(dev)
    others = if workspace === nothing || n*sizeof(Int32) <= 1<<30
        similar(labels)
    else
        mktemp(workspace) do _, io
            vec(scratch_matrix(io,Int32,(1,n)))
        end
    end
    device_centers = device_matrix(dev,centers)
    device_graph = M.Buffer(dev,graph)
    costs = M.Buffer(dev,zeros(Int32,k))
    errors = collect_errors ? M.Buffer(dev,zeros(Int32,k)) : nothing
    recipients = M.Buffer(dev,zeros(Int32,k))
    buffers = M.Resource[device_centers,device_graph,costs,recipients]
    errors === nothing || push!(buffers,errors)
    plans = M.Plan[]
    try
        slots = map(1:min(2,cld(n,rows))) do _
            points = M.Buffer(dev,Float32,(d,rows))
            ids = M.Buffer(dev,Int32,(rows,))
            active = M.GPURef(dev,Int32(rows))
            append!(buffers,(points,ids,active))
            g = M.Graph(dev)
            M.dispatch!(g,graph_removal_costs!, (ids,points,device_centers,device_graph,costs,errors,recipients,
                            active,Int32(d),Int32(k),Int32(lanes)),
                            (256*lanes,cld(rows,256));group=(lanes,1))
            plan = M.record!(M.Plan(g))
            push!(plans,plan)
            return (;points,ids,active,plan)
        end
        pending = zeros(Int,length(slots))
        function readback(at)
            slot = slots[at]
            lo = pending[at]
            count = min(rows,n-lo+1)
            M.waitfor!(slot.plan)
            copyto!(others,lo,M.storage(slot.ids),1,count)
            progress(lo+count-1,n)
        end
        withpointreader(ds,rows) do reader
            for (index,lo) in enumerate(1:rows:n)
                at = mod1(index,length(slots))
                pending[at] > 0 && readback(at)
                slot = slots[at]
                count = min(rows,n-lo+1)
                source, offset = pointwindow(ds,lo,count,reader)
                copyto!(M.storage(slot.points),1,source,offset,d*count)
                copyto!(M.storage(slot.ids),1,labels,lo,count)
                slot.active[] = Int32(count)
                M.run!(slot.plan)
                pending[at] = lo
                collect_rows === nothing || collect_rows(source,offset,lo,count)
            end
        end
        for at in sortperm(pending)
            pending[at] > 0 && readback(at)
        end
        residuals = errors === nothing ? nothing : reinterpret(Float32,Array(M.storage(errors)))
        return (;others,recipients=Array(M.storage(recipients)),costs=reinterpret(Float32,Array(M.storage(costs))),
                errors=residuals)
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,buffers)
    end
end

"""
Apply only moves that won both cluster reservations. Their cluster pairs are
disjoint, so the sums can be updated in parallel without any cluster seeing
another move while its gain is checked. Sums use Float64 unless the backend
requires Float32.
"""
function commitmoves!(labels, moved, sums, centers, counts, points, claims, targets, valid,
                      d::Int32, norms = nothing, claim_start = nothing, addition_weights = nothing)
    i = graphindex()
    T = eltype(sums) === Float32 ? Float32 : Float64
    @inbounds begin
        i <= valid[1] || return
        claim = claim_start === nothing ? i : claim_start[1]+(i-Int32(1))
        a = labels[claim]
        b = targets[i]
        a != b && claims[a] == claim && claims[b] == claim || return
        na = counts[a]
        nb = counts[b]
        o = Int32(1)
        xa, xb, p = (a-o)*d, (b-o)*d, (i-o)*d
        left = zero(T)
        right = zero(T)
        ia = one(T) / T(na)
        ib = nb == 0 ? zero(T) : one(T) / T(nb)
        for f in o:d
            x = T(points[p+f])
            left += abs2(x - reinterpret(T, sums[xa+f])*ia)
            right += abs2(x - reinterpret(T, sums[xb+f])*ib)
        end
        leave = left * T(na) / T(na-o)
        enter = right * T(nb) / T(nb+o)
        leave > enter || return
        sa = one(T) / T(na-o)
        sb = one(T) / T(nb+o)
        norm_a = 0f0
        norm_b = 0f0
        for f in o:d
            x = T(points[p+f])
            from = reinterpret(T, sums[xa+f]) - x
            to = reinterpret(T, sums[xb+f]) + x
            sums[xa+f] = reinterpret(eltype(sums), from)
            sums[xb+f] = reinterpret(eltype(sums), to)
            a_mean = Float32(from*sa)
            b_mean = Float32(to*sb)
            centers[xa+f] = a_mean
            centers[xb+f] = b_mean
            if norms !== nothing
                norm_a = muladd(a_mean,a_mean,norm_a)
                norm_b = muladd(b_mean,b_mean,norm_b)
            end
        end
        if norms !== nothing
            norms[a] = norm_a
            norms[b] = norm_b
        end
        counts[a] = na-o
        counts[b] = nb+o
        if addition_weights !== nothing
            addition_weights[a] = Float32(na-o)/Float32(na)
            addition_weights[b] = Float32(nb+o)/Float32(nb+o+o)
        end
        labels[claim] = b
        if moved !== nothing
            M.Atomix.@atomic :monotonic moved[1] += o
        end
    end
    return
end

function inertia_parts!(out, sums, counts, d::Int32, k::Int32, span::Int32, number::Int32)
    i = graphindex()
    i <= number || return
    o = Int32(1)
    first = (i-o)*span+o
    last = min(first+span-o, k)
    total = 0.0
    @inbounds begin
        for j in first:last
            count = counts[j]
            count > 0 || continue
            base = (j-o)*d
            norm = 0.0
            for f in o:d
                norm += abs2(sums[base+f])
            end
            total += norm / Float64(count)
        end
        out[i] = total
    end
    return
end

"""
Prepare two file windows and persistent centers and sums for a succession of
GPU Hartigan sweeps. The ordering of moves differs from the host sweep.
"""
function devicesweeper(dev, cs, hostcenters, rows, n;
                       graph = nothing, hops::Integer = 0, resident::Bool=false)
    d, k = size(hostcenters)
    hops >= 0 && (hops == 0 || graph !== nothing && cansearchondevice(dev)) ||
        throw(ArgumentError("neighborhood searches require a graph and subgroup reductions"))
    !resident || graph !== nothing && n <= typemax(Int32) ||
        throw(ArgumentError("resident labels require a center graph and Int32 sample indices"))
    sums = device_matrix(dev,cs.sums)
    centers = device_matrix(dev,hostcenters)
    counts = M.Buffer(dev, Int32.(cs.counts))
    claims = M.Buffer(dev, Int32, (k,))
    reduction = M.Buffer(dev, Float64, (cld(k, 64),))
    buffers = M.Resource[sums, centers, counts, claims, reduction]
    graphbuffer = graph === nothing ? nothing : M.Buffer(dev, graph)
    graphbuffer === nothing || push!(buffers, graphbuffer)
    plans = M.Plan[]
    slots = []
    try
        all_labels = resident ? M.Buffer(dev,Int32,(n,)) : nothing
        all_labels === nothing || push!(buffers,all_labels)
        all_moves = resident ? M.Buffer(dev,Int32,(1,)) : nothing
        clearplan = if resident
            push!(buffers,all_moves)
            clear = M.Graph(dev)
            M.dispatch!(clear,clearmoveclaims!, (claims,all_moves,Int32(k)),k)
            plan = M.record!(M.Plan(clear;budget=Inf))
            push!(plans,plan)
            plan
        end
        for _ in 1:min(2, cld(n, rows))
            points = M.Buffer(dev, Float32, (d, rows))
            labels = resident ? all_labels : M.Buffer(dev, Int32, (rows,))
            ids = graphbuffer === nothing ? M.Buffer(dev, Int32, (TOP, rows)) : graphbuffer
            moved = resident ? all_moves : M.Buffer(dev, Int32, (1,))
            valid = M.GPURef(dev, Int32(rows))
            start = resident ? M.GPURef(dev,Int32(1)) : nothing
            append!(buffers, (points, valid))
            resident ? push!(buffers,start) : append!(buffers,(labels,moved))
            graphbuffer === nothing && push!(buffers, ids)
            g = M.Graph(dev)
            targets = M.Transient.Buffer(g, Int32, rows)
            resident || M.dispatch!(g, clearmoveclaims!, (claims, moved, Int32(k)), k)
            if hops > 0
                lanes = KI.sub_group_size(dev)
                M.dispatch!(g, reservegraphmoves!, (targets, claims, points, centers, counts, labels, ids,
                            valid, Int32(d), Int32(k), Int32(lanes), Int32(hops),start),
                            (256*lanes,cld(rows,256)); group = (lanes,1))
            else
                M.dispatch!(g, reservemoves!, (targets, claims, points, centers, counts, labels, ids,
                                               valid, Int32(d), Int32(k), graphbuffer !== nothing,start), rows)
            end
            M.dispatch!(g, commitmoves!, (labels, moved, sums, centers, counts, points,
                                          claims, targets, valid, Int32(d),nothing,start), rows)
            plan = M.record!(resident ? M.Plan(g;budget=Inf) : M.Plan(g))
            push!(plans, plan)
            staging = resident ? Vector{Float32}(undef,d*rows) : nothing
            push!(slots, (; plan, points, labels, ids, moved, valid, start, staging))
        end
        g = M.Graph(dev)
        M.dispatch!(g, inertia_parts!, (reduction, sums, counts, Int32(d), Int32(k), Int32(64),
                                        Int32(length(reduction))), length(reduction))
        scoring = M.record!(M.Plan(g))
        push!(plans, scoring)
        return (; dev, centers, sums, counts, reduction, scoring, rows, slots, buffers, plans,
                graph_only = graphbuffer !== nothing, all_labels, all_moves, clearplan)
    catch
        foreach(M.free!, plans)
        foreach(M.free!, buffers)
        rethrow()
    end
end

function closedevicesweeper(sweep)
    M.waitidle(sweep.dev)
    foreach(M.free!, reverse(sweep.plans))
    foreach(M.free!, sweep.buffers)
    return nothing
end

function devicesweep!(sweep, ds, ids, labels; progress = Returns(nothing), prefetch::Bool=true)
    d, n = size(ds.points)
    rows = sweep.rows
    pending = fill(0, length(sweep.slots))
    moved = Vector{Int32}(undef, 1)
    moves = 0
    all_labels = sweep.all_labels === nothing ? nothing : M.storage(sweep.all_labels)
    label_chunk = 1<<24
    if all_labels !== nothing
        for lo in 1:label_chunk:n
            copyto!(all_labels,lo,labels,lo,min(label_chunk,n-lo+1))
        end
        M.run!(sweep.clearplan)
    end
    function collectwindow(slot, lo)
        count = min(rows, n-lo+1)
        M.waitfor!(slot.plan)
        copyto!(labels, lo, M.storage(slot.labels), 1, count)
        progress(lo+count-1, n)
        copyto!(moved, M.storage(slot.moved))
        return Int(moved[1])
    end
    withpointreader(ds, rows) do reader
        alternate = prefetch && reader !== nothing ? alternate_reader(reader) : nothing
        uploads_per_wait = max(1,(64<<20)÷(sizeof(Float32)*d*rows))
        eachpointwindow(ds,rows,1:rows:n,reader,alternate) do index,lo,count,source,offset
            at = mod1(index, length(sweep.slots))
            slot = sweep.slots[at]
            if all_labels === nothing
                pending[at] > 0 && (moves += collectwindow(slot, pending[at]))
                copyto!(M.storage(slot.points), 1, source, offset, d*count)
                copyto!(M.storage(slot.labels), 1, labels, lo, count)
                if !sweep.graph_only
                    copyto!(M.storage(slot.ids), 1, ids, TOP*(lo-1)+1, TOP*count)
                end
            else
                slot.start[] = Int32(lo)
                items = d*count
                if source isa Vector{Float32} && offset==1 && length(source)==items
                    slot.points[:] = source
                else
                    resize!(slot.staging,items)
                    copyto!(slot.staging,1,source,offset,items)
                    slot.points[:] = slot.staging
                end
            end
            slot.valid[] = Int32(count)
            M.run!(slot.plan)
            pending[at] = lo
            if all_labels !== nothing && (index%uploads_per_wait==0 || lo+count-1==n)
                M.waitfor!(slot.plan)
                progress(lo+count-1,n)
            end
        end
    end
    if all_labels === nothing
        for at in sortperm(pending)
            pending[at] > 0 && (moves += collectwindow(sweep.slots[at], pending[at]))
        end
    end
    M.run!(sweep.scoring)
    M.waitfor!(sweep.scoring)
    score = max(0.0, ds.sqnorm - sum(Array(M.storage(sweep.reduction))))
    if all_labels !== nothing
        for lo in 1:label_chunk:n
            copyto!(labels,lo,all_labels,lo,min(label_chunk,n-lo+1))
        end
        moves = Int(only(Array(M.storage(sweep.all_moves))))
    end
    return (; moves, candidates = moves, score)
end

"""
Refine a warm checkpoint directly against the resident center graph. Each
sample consults the neighbors of its assigned cluster, so this path needs
only the labels file and the center graph as candidate storage.
"""
function refinegraph!(dev, ds, labels, cs, centers; sweeps::Integer, window = 65_536,
                      stage = Returns(nothing), trace = Returns(nothing), retain_sums::Bool = false,
                      hops::Integer = 0, resident::Bool=false)
    sweeps > 0 || throw(ArgumentError("a graph refinement needs at least one sweep"))
    KI.supports_float64(dev) && KI.supports_atomics(dev) ||
        throw(ArgumentError("graph refinement requires Float64 and device atomics"))
    n = length(labels)
    reviveempty!(labels, cs, ds)
    means!(centers, cs)
    stage(:center_graph, 0, 1)
    graph = centergraph(dev, centers; report = (done,total) -> stage(:center_graph,done,total))
    engine = devicesweeper(dev, cs, centers, min(window,n), n; graph, hops, resident)
    score = inertia(ds, cs)
    moves = 0
    try
        for _ in 1:sweeps
            stage(:sweep, 0, n)
            result = devicesweep!(engine, ds, nothing, labels;
                                  progress = (done,total) -> stage(:sweep,done,total))
            score = result.score
            moves += result.moves
            trace(score)
            result.moves == 0 && break
        end
        if retain_sums
            copyto!(cs.sums, M.storage(engine.sums))
            copyto!(cs.counts, Array(M.storage(engine.counts)))
            @threads for j in eachindex(cs.counts)
                cs.squares[j] = sqnorm(view(cs.sums,:,j))
            end
        end
        return (; inertia = score, moves)
    finally
        closedevicesweeper(engine)
    end
end

@inline function add_float_bits!(bits, i, x::T) where {T<:Union{Float32,Float64}}
    word = T === Float32 ? Int32 : Int64
    old = M.Atomix.@atomic :monotonic bits[i]
    while true
        next = reinterpret(word, reinterpret(T, old) + x)
        changed = M.Atomix.@atomicreplace :monotonic :monotonic bits[i] old => next
        changed.success && return
        old = changed.old
    end
end

function accumulate_children!(sums, counts, points, parents, centers, first, active,
                              d::Int32, lanes::Int32)
    i = KI.get_group_id().x % Int32
    localid = KI.get_local_id().x % Int32
    o = Int32(1)
    @inbounds begin
        i <= active[1] || return
        parent = parents[i]
        from = (i-o)*d
        best = floatmax(Float32)
        child = first[parent]
        for j in first[parent]:first[parent+o]-o
            offset = (j-o)*d
            value = 0f0
            for f in localid:lanes:d
                delta = points[from+f] - centers[offset+f]
                value = muladd(delta, delta, value)
            end
            distance = KI.sub_group_reduce_add(value)
            if distance < best
                child = j
                best = distance
            end
        end
        if localid == o
            M.Atomix.@atomic :monotonic counts[child] += o
        end
        offset = (child-o)*d
        for f in localid:lanes:d
            add_float_bits!(sums, offset+f, points[from+f])
        end
    end
    return
end

function clear_child_sums!(sums, counts, entries::Int32, k::Int32, threads::Int32,
                           other_sums=nothing, other_counts=nothing)
    start = graphindex()
    start <= threads || return
    @inbounds begin
        for i in start:threads:entries
            sums[i] = Int32(0)
            other_sums === nothing || (other_sums[i] = Int32(0))
        end
        for i in start:threads:k
            counts[i] = Int32(0)
            other_counts === nothing || (other_counts[i] = Int32(0))
        end
    end
    return
end

function update_children!(centers, sums, counts, d::Int32, entries::Int32, threads::Int32)
    start = graphindex()
    start <= threads || return
    o = Int32(1)
    @inbounds begin
        for i in start:threads:entries
            count = counts[(i-o)÷d+o]
            count > 0 && (centers[i] = reinterpret(Float32, sums[i]) / Float32(count))
        end
    end
    return
end

"""
Fit the child centers in file order. Assignments and Float32 training sums
share a GPU pass. The solver subsequently scores the resulting labels with
fresh Float64 sums.
"""
function deviceseedlloyd!(dev, centers, ds, parents, first, passes, report;
                          window = 32_768, stage = Returns(nothing))
    if !cansearchondevice(dev) || !KI.supports_atomics(dev)
        return seedlloyd!(centers, ds, parents, first, passes, report; window, stage)
    end
    d, k = size(centers)
    n = length(parents)
    rows = min(window, n)
    rows > 0 || throw(ArgumentError("a child fitting window must contain samples"))
    lanes = KI.sub_group_size(dev)
    means = M.Buffer(dev, centers)
    boundaries = M.Buffer(dev, first)
    sums = M.Buffer(dev, Int32, (d, k))
    counts = M.Buffer(dev, Int32, (k,))
    buffers = M.Resource[means, boundaries, sums, counts]
    slots = []
    plans = M.Plan[]
    try
        threads = min(d*k, 1 << 20)
        reset = M.Graph(dev)
        M.dispatch!(reset, clear_child_sums!, (sums, counts, Int32(d*k), Int32(k), Int32(threads)), threads)
        clearplan = M.record!(M.Plan(reset))
        push!(plans, clearplan)
        for _ in 1:min(2, cld(n, rows))
            points = M.Buffer(dev, Float32, (d, rows))
            parent = M.Buffer(dev, Int32, (rows,))
            valid = M.GPURef(dev, Int32(rows))
            append!(buffers, (points, parent, valid))
            g = M.Graph(dev)
            M.dispatch!(g, accumulate_children!, (sums, counts, points, parent, means, boundaries, valid,
                                                   Int32(d), Int32(lanes)), rows*lanes; group = lanes)
            plan = M.record!(M.Plan(g))
            push!(plans, plan)
            push!(slots, (; plan, points, parent, valid))
        end
        update = M.Graph(dev)
        M.dispatch!(update, update_children!, (means, sums, counts, Int32(d), Int32(d*k), Int32(threads)), threads)
        updateplan = M.record!(M.Plan(update))
        push!(plans, updateplan)
        withpointreader(ds, rows) do reader
            for pass in 1:passes
                stage(:fit_children_samples, 0, n)
                M.run!(clearplan)
                for (index, lo) in enumerate(1:rows:n)
                    slot = slots[mod1(index, length(slots))]
                    if index > length(slots)
                        M.waitfor!(slot.plan)
                        stage(:fit_children_samples, lo-1-(length(slots)-1)*rows, n)
                    end
                    count = min(rows, n-lo+1)
                    loadpoints!(M.storage(slot.points), ds, lo, count, reader)
                    copyto!(M.storage(slot.parent), 1, parents, lo, count)
                    slot.valid[] = Int32(count)
                    M.run!(slot.plan)
                end
                M.run!(updateplan)
                M.waitfor!(updateplan)
                stage(:fit_children_samples, n, n)
                report(pass, passes)
            end
        end
        copyto!(centers, M.storage(means))
        return centers
    finally
        M.waitidle(dev)
        foreach(M.free!, reverse(plans))
        foreach(M.free!, buffers)
    end
end
