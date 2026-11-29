"""
    movegain(ds, i, cs, a, b) -> Float64

What the inertia falls by when sample `i` leaves cluster `a` for cluster `b` and
both means follow (Hartigan and Wong):
`n_a/(n_a-1) |x - m_a|^2 - n_b/(n_b+1) |x - m_b|^2`. Exact for the sums in `cs`.
"""
@inline function movegain(ds::Dataset, i::Integer, cs::ClusterSums, a::Integer, b::Integer)
    na = @inbounds cs.counts[a]
    nb = @inbounds cs.counts[b]
    leave = na / (na - 1) * meandistance(ds, i, cs, a)
    # An empty cluster takes the sample as its mean, at no cost.
    nb == 0 && return leave
    return leave - nb / (nb + 1) * meandistance(ds, i, cs, b)
end

"""
    neardistance(ds, i, centers, cs, j) -> Float32

The squared distance of sample `i` to the mean of cluster `j`, as cheaply as a
prediction needs it: from `centers` in `Float32` for dense samples, and from the
sums for sparse ones, where that costs only the sample's nonzeros.
"""
@inline function neardistance(ds::Dataset{<:AbstractMatrix}, i::Integer, centers::Matrix{Float32},
                              cs::ClusterSums, j::Integer)
    acc = 0f0
    @inbounds @simd for f in axes(centers, 1)
        acc += abs2(ds.points[f, i] - centers[f, j])
    end
    return acc
end

@inline neardistance(ds::Dataset{SparseSamples}, i::Integer, centers::Matrix{Float32},
                     cs::ClusterSums, j::Integer) = Float32(meandistance(ds, i, cs, j))

"""
For each sample, a threshold on cumulative center motion below which its last
negative Hartigan gain remains negative. Valid for unchanged labels and
candidate lists while all clusters have at least `min_count` samples.
"""
mutable struct SweepBounds
    until::Vector{Float32}
    drift::Float64
    min_count::Int
end

"Fill empty clusters with single samples without increasing inertia."
function reviveempty!(labels::Vector{Int32}, cs::ClusterSums, ds::Dataset)
    empty = findall(iszero, cs.counts)
    next = 1
    @inbounds for i in eachindex(labels)
        next > length(empty) && break
        from = labels[i]
        cs.counts[from] > 1 || continue
        to = empty[next]
        move!(cs, ds, i, from, to)
        labels[i] = to
        next += 1
    end
    return labels
end

"""
    predict!(target, gain, labels, cs, ds, centers, ids, dirty)

For every sample, the best cluster to move to among the centers `ids` lists for
it and what Hartigan's rule says the move gains, by [`neardistance`](@ref) with
every thread of the host. A sample that is its cluster's last gets no gain, and
neither does one whose own cluster and listed clusters are all clean in `dirty`:
nothing it was compared with has changed since it was last looked at.
"""
function predict!(target::Vector{Int32}, gain::Vector{Float32}, labels::Vector{Int32},
                  cs::ClusterSums, ds::Dataset, centers::Matrix{Float32}, ids::Matrix{Int32},
                  dirty::BitVector, lo::Integer = 1, hi::Integer = length(labels),
                  bounds::Union{Nothing,SweepBounds} = nothing)
    counts = cs.counts
    k = length(counts)
    min_count = bounds === nothing ? 2 : bounds.min_count
    enter_weight = sqrt(min_count / (min_count + 1))
    leave_weight = sqrt(min_count / (min_count - 1))
    @threads for i in lo:hi
        @inbounds begin
            a = labels[i]
            na = counts[a]
            slot = i - lo + 1
            target[slot] = a
            gain[slot] = -1f0
            na > 1 || continue
            bounds !== nothing && bounds.until[i] > bounds.drift && continue
            stale = dirty[a]
            for t in axes(ids, 1)
                j = ids[t, i]
                stale |= j <= k && dirty[j]
            end
            stale || continue
            leave = Float32(na / (na - 1)) * neardistance(ds, i, centers, cs, a)
            best = Inf32
            for t in axes(ids, 1)
                j = ids[t, i]
                (j == a || j > k) && continue
                nj = counts[j]
                v = nj == 0 ? 0f0 : Float32(nj / (nj + 1)) * neardistance(ds, i, centers, cs, j)
                if v < best
                    best = v
                    target[slot] = j
                end
            end
            gain[slot] = leave - best
            if bounds !== nothing && isfinite(best)
                b = sqrt(Float64(best))
                l = sqrt(Float64(leave))
                # Past-to-current weight ratios stay between these bounds.
                # Use extra slack for the Float32 distances and the threshold.
                slack = enter_weight * b - leave_weight * l
                slack -= 16 * eps(Float32) * features(ds) * (b + l)
                until = bounds.drift + slack / (1 + leave_weight)
                bounds.until[i] = slack > 0 ? prevfloat(Float32(until)) : 0f0
            end
        end
    end
    return nothing
end

"""
    sweep!(labels, cs, ds, centers, ids, target, gain, dirty) -> (; moves, gain, candidates)

One round of Hartigan's single-sample moves. [`predict!`](@ref) names a target
and a gain for every sample from its list of near centers, and the samples with
a gain are taken in the order of the dataset, which is the order a dataset
larger than memory can be read in. Each move is then decided by
[`movegain`](@ref) against the sums as they are at that moment, in `Float64`, so
every move made lowers the inertia by exactly its gain and `gain` is their sum.
`centers` follows the sums of the clusters that changed, and `dirty`, which says
on entry which clusters changed since the samples were last looked at, says on
return which ones this round changed.
"""
function sweep!(labels::Vector{Int32}, cs::ClusterSums, ds::Dataset, centers::Matrix{Float32},
                ids::Matrix{Int32}, target::Vector{Int32}, gain::Vector{Float32}, dirty::BitVector;
                progress = Returns(nothing), bounds::Union{Nothing,SweepBounds} = nothing)
    window = length(target)
    streaming = window < length(labels)
    # Dense predictions only need the counts and the means at round start.
    # Each window can then apply its moves while the samples are still hot.
    snapshot = streaming ? ClusterSums(cs.sums, copy(cs.counts), cs.squares) : cs
    changed = falses(length(dirty))
    moves = 0
    total = 0.0
    candidates = 0
    for lo in 1:window:length(labels)
        hi = min(lo + window - 1, length(labels))
        predict!(target, gain, labels, snapshot, ds, centers, ids, dirty, lo, hi, bounds)
        @inbounds for i in lo:hi
            slot = i - lo + 1
            gain[slot] > 0f0 || continue
            candidates += 1
            from = labels[i]
            to = target[slot]
            cs.counts[from] > 1 || continue
            g = movegain(ds, i, cs, from, to)
            g > 0 || continue
            move!(cs, ds, i, from, to)
            labels[i] = to
            changed[from] = true
            changed[to] = true
            moves += 1
            total += g
        end
        progress(hi, length(labels))
    end
    motion = 0.0
    @inbounds for j in findall(changed)
        squared = 0.0
        for f in axes(centers, 1)
            new = Float32(cs.sums[f, j] / cs.counts[j])
            if bounds !== nothing
                squared += abs2(Float64(new) - Float64(centers[f, j]))
            end
            centers[f, j] = new
        end
        motion = max(motion, squared)
    end
    bounds === nothing || (bounds.drift = nextfloat(bounds.drift + sqrt(motion)))
    copyto!(dirty, changed)
    return (; moves, gain = total, candidates)
end

refinementdevice(::Lister) = nothing

"""
    refine!(labels, a, ds; seconds, refresh, lists, report, trace)
        -> (; labels, inertia, rounds, moves, passes, device, ids, settled)

Hartigan's method from `labels`. `a` lists the `TOP` nearest centers of every
sample for the means of the labels; [`sweep!`](@ref) then works from those
lists, round after round on the host, each round looking only at the samples
near a cluster the last one changed, until the lists are `refresh` rounds old, a
fifth of the samples have moved since, or a round makes no move. A round on
fresh lists that makes no move ends it: no sample gains by moving to any center
of its list. The inertia never rises.

`lists` are lists to start from instead of a pass of its own, for centers close
to the means of `labels`; they count as old. `ids` are the lists at the end,
`settled` whether the fixed point was reached, and `device` the time spent in
the `passes` passes. `prune` tracks distance bounds between rounds for dense
datasets. `report(round, inertia, moves, candidates, seconds)` and
`trace(inertia)` are called after each round.
"""
function refine!(labels::Vector{Int32}, a::Lister, ds::Dataset;
                 seconds::Real = Inf, refresh::Integer = 40,
                 lists::Union{Nothing,Matrix{Int32}} = nothing,
                 window::Integer = length(labels), report = Returns(nothing), trace = Returns(nothing),
                 stage = Returns(nothing), prune::Bool = false, initial_sums = nothing)
    start = time()
    cs = if initial_sums === nothing
        stage(:cluster_sums, 0, a.n)
        ClusterSums(ds, labels, a.k; progress = (done, total) -> stage(:cluster_sums, done, total))
    else
        size(initial_sums.sums) == (features(ds), a.k) && sum(initial_sums.counts) == a.n ||
            throw(DimensionMismatch("warm-start sums do not match the dataset"))
        initial_sums
    end
    had_empty = any(iszero, cs.counts)
    reviveempty!(labels, cs, ds)
    initial_score = inertia(ds, cs)
    centers = means!(zeros(Float32, features(ds), a.k), cs)
    slots = min(window, a.n)
    slots > 0 || throw(ArgumentError("a refinement window must contain samples"))
    ds.points isa SparseSamples && slots < a.n &&
        throw(ArgumentError("windowed refinement requires dense samples"))
    device = 0.0
    passes = 0
    fresh = lists === nothing
    ids = lists
    if ids === nothing
        device += @elapsed ids = lists!(a, centers)
        passes += 1
    end
    backend = ds.points isa AbstractMatrix && time()-start < seconds ? refinementdevice(a) : nothing
    gpu = backend === nothing ? nothing :
          devicesweeper(backend, cs, centers, min(slots, 32_768, max(1, a.k ÷ 16)), a.n)
    target = gpu === nothing ? similar(labels, slots) : nothing
    gain = gpu === nothing ? Vector{Float32}(undef, slots) : nothing
    dirty = gpu === nothing ? trues(a.k) : nothing
    safe_count = prune && gpu === nothing ? minimum(cs.counts) ÷ 2 : 0
    bounds = ds.points isa AbstractMatrix && safe_count >= 2 ?
             SweepBounds(zeros(Float32, a.n), 0.0, safe_count) : nothing
    gpu === nothing || (cs = nothing)
    age = 0
    since = 0
    rounds = 0
    total = 0
    settled = false
    try
        while time() - start < seconds
            stage(:sweep, 0, a.n)
            progress = (done, total) -> stage(:sweep, done, total)
            if gpu === nothing
                r = sweep!(labels, cs, ds, centers, ids, target, gain, dirty; bounds, progress)
                score = inertia(ds, cs)
                if bounds !== nothing && minimum(cs.counts) < bounds.min_count
                    bounds = nothing
                end
            else
                r = devicesweep!(gpu, ds, ids, labels; progress)
                score = r.score
            end
            rounds += 1
            age += 1
            total += r.moves
            since += r.moves
            report(rounds, score, r.moves, r.candidates, time() - start)
            trace(score)
            if r.moves == 0 && age == 1 && fresh
                settled = true
                break
            end
            time() - start >= seconds && break
            if r.moves == 0 || age >= refresh || 5 * since > a.n
                gpu === nothing || copyto!(centers, M.storage(gpu.centers))
                device += @elapsed ids = renew(a, ds, centers, ids)
                dirty === nothing || fill!(dirty, true)
                if bounds !== nothing
                    fill!(bounds.until, 0f0)
                    bounds.drift = 0.0
                end
                passes += 1
                age = 0
                since = 0
                fresh = true
            end
        end
    finally
        gpu === nothing || closedevicesweeper(gpu)
    end
    # The sums were moved one sample at a time. Rebuild them in file order
    # before a result can replace the incumbent.
    if total == 0 && !had_empty
        return (; labels, inertia = initial_score, rounds, moves = total, passes, device, ids, settled)
    end
    stage(:verify_inertia, 0, a.n)
    exact = ClusterSums(ds, labels, a.k; progress = (done, total) -> stage(:verify_inertia, done, total))
    return (; labels, inertia = inertia(ds, exact), rounds, moves = total, passes, device, ids, settled)
end
