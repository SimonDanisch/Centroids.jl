"""
    search!(labels, a, ds; seconds, margin, lloyd, lists, part, report, trace)
        -> (; labels, inertia, ids, cycles, accepted, passes, device, swapping)

Hartigan's method to its fixed point, then cycles that leave it: [`swap!`](@ref)
moves centers from clusters that are cheap to remove to clusters worth
splitting, [`refine!`](@ref) settles the result, and the cycle counts if the
inertia fell. `margin` below one makes the swaps optimistic: a split is tried
when its predicted gain is only that share of the removal's cost, because the
prediction is a few steps of 2-means on the cluster alone and the refinement
that follows finds more. A cycle that does not pay is undone and halves the
distance of `margin` to one; the search ends when no swap is left to try or
after `seconds`.

With `lloyd` the search is [`scan!`](@ref) instead: swaps judged at the fixed
point of Lloyd's iteration. That is for tasks where a pass that lists the
nearest centers costs less than a round on the host, which is the case when
clusters are few and every round touches every sample; `cycles` and `accepted`
then count its trials.

A cycle costs two passes when nothing else comes up: the lists for the swapped
centers, which the refinement starts from, and the pass that confirms its fixed
point, whose lists the next cycle reads its costs from. `lists` are lists for
`labels` to start from; `ids` are those of the result; `part` is how much of the
dataset the splits are proposed from ([`proposals`](@ref)). `passes` counts the
passes, `device` is their time and `swapping` the time in [`swap!`](@ref).
`report(cycle, inertia, swaps, accepted, margin, seconds)` is called after each
cycle and `trace(inertia)` after every round of a refinement. `initial_share`
limits the first refinement to a fraction of the budget. `checkpoint(labels,
inertia)` receives the initial settled result and each accepted improvement.
"""
function search!(labels::Vector{Int32}, a::Lister, ds::Dataset;
                 seconds::Real = Inf, margin::Real = 0.5, lloyd::Bool = false,
                 lists::Union{Nothing,Matrix{Int32}} = nothing, part::Integer = length(labels),
                 window::Union{Nothing,Integer} = nothing,
                 initial_share::Real = 1, report = Returns(nothing), trace = Returns(nothing),
                 stage = Returns(nothing), checkpoint = Returns(nothing), prune::Bool = false,
                 initial_sums = nothing)
    start = time()
    left() = seconds - (time() - start)
    lloyd && return scan!(labels, a, ds; seconds, report, trace)
    rows = something(window, length(labels))
    first = refine!(labels, a, ds; seconds = initial_share * seconds, lists, trace, window = rows,
                    stage, prune, initial_sums)
    best = (; labels = first.labels, inertia = first.inertia, ids = first.ids)
    device = first.device
    passes = first.passes
    swapping = 0.0
    centers = zeros(Float32, features(ds), a.k)
    cycles = 0
    accepted = 0
    checkpoint(best.labels, best.inertia)
    report(cycles, best.inertia, 0, true, margin, time() - start)
    while left() > 0
        stage(:split_proposals, 0, a.n)
        cs = ClusterSums(ds, best.labels, a.k)
        means!(centers, cs)
        swapping += @elapsed s = swap!(centers, ds, best.labels, best.ids; margin, part, window, cs, stage)
        (s.swaps == 0 || left() <= 0) && break
        device += @elapsed moved = renewswap(a, ds, centers, best.ids, best.labels, s.offspring)
        trial = refine!(moved[1, :], a, ds; seconds = left(), lists = moved, trace, window = rows, stage, prune)
        device += trial.device
        passes += trial.passes + 1
        cycles += 1
        pays = trial.inertia < best.inertia
        if pays
            best = (; labels = trial.labels, inertia = trial.inertia, ids = trial.ids)
            accepted += 1
            checkpoint(best.labels, best.inertia)
        else
            margin = (1 + margin) / 2
        end
        report(cycles, best.inertia, s.swaps, pays, margin, time() - start)
        margin > 0.999 && !pays && break
    end
    return (; best..., cycles, accepted, passes, device, swapping)
end

"""
    settle(trial, a, ds, labels, cs; settle, passes) -> (; labels, sums, inertia)

Lloyd's iteration from the centers `trial`, with the sums carried over from
`labels` and `cs`, so that only the samples that change cluster are added up
again. Stops when at most `settle` of the samples move in a pass. `trial` ends
as the means of the result.
"""
function settle(trial::Matrix{Float32}, a::Lister, ds::Dataset, labels::Vector{Int32},
                cs::ClusterSums; settle::Real = 0.0005, passes::Integer = 300)
    sums = copy(cs)
    current = labels
    for _ in 1:passes
        next = assign!(a, trial)
        moved = relabel!(sums, ds, current, next)
        current = next
        means!(trial, sums)
        moved <= settle * a.n && break
    end
    return (; labels = current, sums, inertia = inertia(ds, sums))
end

"""
    scan!(labels, a, ds; seconds, report, trace)
        -> (; labels, inertia, ids, cycles, accepted, passes, device, swapping)

A search by swaps for few clusters, each judged at the fixed point of Lloyd's
iteration ([`settle`](@ref)). First several swaps at once, chosen as
[`swap!`](@ref) chooses them, for as long as that pays. Then, from the fixed
point reached, every pair of a cluster to remove and a cluster to split is a
candidate, in the order of what [`proposals`](@ref) predict for it; the first
one that ends below the inertia at hand becomes the state, and the candidates
are drawn up again from there. Ends when no pair pays or after `seconds`, with
[`refine!`](@ref) on what it found. `cycles` counts the candidates tried and
`accepted` the ones kept.
"""
function scan!(labels::Vector{Int32}, a::Lister, ds::Dataset;
               seconds::Real = Inf, report = Returns(nothing), trace = Returns(nothing))
    start = time()
    # The last tenth is for the refinement at the end.
    left() = 0.9 * seconds - (time() - start)
    k = a.k
    cs = ClusterSums(ds, labels, k)
    centers = means!(zeros(Float32, features(ds), k), cs)
    state = settle(centers, a, ds, labels, cs; settle = 0)
    labels, cs = state.labels, state.sums
    score = state.inertia
    trace(score)
    trial = similar(centers)
    tried = 0
    kept = 0
    device = 0.0
    passes = 0
    swapping = 0.0
    take(t) = begin
        labels, cs, score = t.labels, t.sums, t.inertia
        copyto!(centers, trial)
        kept += 1
        trace(score)
    end
    # Several swaps at once first, as optimistic as `search!` makes them: with
    # few clusters that is often the step into the better basin, and one settle
    # judges all of them.
    margin = 0.5
    while margin < 0.999 && left() > 0
        device += @elapsed ids = lists!(a, centers)
        passes += 1
        copyto!(trial, centers)
        swapping += @elapsed swapped = swap!(trial, ds, labels, ids; margin, cs)
        swapped.swaps == 0 && break
        t = settle(trial, a, ds, labels, cs)
        tried += 1
        t.inertia < score ? take(t) : (margin = (1 + margin) / 2)
    end
    paying = true
    while paying && left() > 0
        paying = false
        device += @elapsed ids = lists!(a, centers)
        passes += 1
        swapping += @elapsed p = proposals(ds, labels, centers, ids, k; cs)
        pairs = [(r, s) for r in 1:k for s in 1:k if r != s]
        sort!(pairs; by = ((r, s),) -> p.gains[s] - p.costs[r], rev = true)
        for (r, s) in pairs
            left() > 0 || break
            copyto!(trial, centers)
            trial[:, r] = view(p.first, :, s)
            trial[:, s] = view(p.second, :, s)
            t = settle(trial, a, ds, labels, cs)
            tried += 1
            t.inertia < score || continue
            take(t)
            paying = true
            break
        end
    end
    last = refine!(labels, a, ds; seconds = max(seconds - (time() - start), 0), trace)
    report(tried, last.inertia, kept, true, 1.0, time() - start)
    return (; labels = last.labels, inertia = last.inertia, ids = last.ids, cycles = tried, accepted = kept,
            passes = passes + last.passes, device = device + last.device, swapping)
end

"""
    sharpen(dev, ds, a, labels; seconds, share, layouts, exact, trace) -> (; a, labels, ids)

What an approximate lister needs before the search can trust its lists: for
[`TwoLevelAssigner`](@ref), a refinement on its lists takes `labels` on for at
most `share` of `seconds`, and then the lists are completed. With `exact`, by
one exact pass of the device for the means reached. Otherwise the cells are
drawn afresh `layouts` times, each new layout's lists merged into the ones at
hand, and the result goes once through the wide form of [`expand`](@ref): a
layout misses the nearest center of a tenth of the samples or more, and which
ones depends on the cells. deep_1M against 10,000 centers, share of the samples
whose nearest center is in their list: one layout 86%, two 94%, four 98%, four
and the wide look 99.2%; and 60 s of the whole solver end 0.50% above the
reference's best on one layout's lists alone, 0.60% below it on exact ones.
Any other lister is exact already and is handed back as is, with no lists.
"""
sharpen(dev, ds::Dataset, a::Lister, labels::Vector{Int32}; seconds::Real, trace, options...) =
    (; a, labels, ids = nothing)

function sharpen(dev, ds::Dataset, a::TwoLevelAssigner, labels::Vector{Int32};
                 seconds::Real, share::Real = 0.15, layouts::Integer = 3, exact::Bool = false, trace)
    k = a.k
    first = refine!(labels, a, ds; seconds = share * seconds, trace)
    centers = clustercenters(ds, first.labels, k)
    ids = first.ids
    try
        if exact
            probes = size(a.near, 1)
            close(a)
            whole = Assigner(dev, ds, k)
            try
                ids = lists!(whole, centers)
            finally
                close(whole)
            end
            a = TwoLevelAssigner(dev, ds, k; probes)
        else
            for layout in 1:layouts
                probes = size(a.near, 1)
                close(a)
                a = TwoLevelAssigner(dev, ds, k; probes, seed = layout)
                ids = merge(ds, centers, ids, lists!(a, centers))
            end
            ids = expand(ds, centers, ids, centergraph(dev, centers); wide = true)
        end
        return (; a, labels = first.labels, ids)
    catch
        close(a)
        rethrow()
    end
end

function validate_fit_inputs(ds, k, seconds)
    0 < k <= samples(ds) && k < typemax(Int32) ||
        throw(ArgumentError("cluster count must be in 1:$(min(samples(ds), typemax(Int32) - 1))"))
    seconds >= 0 || throw(ArgumentError("the time budget must be nonnegative"))
    return nothing
end

"""
    solve(dev, ds, k; seconds, seed, labels, margin, provider, sharp, report, trace)
        -> (; labels, inertia, starts, seconds, passes, device, swapping, lloyd, tree, twolevel)

A labelling of `ds` into `k` clusters, the best of as many starts as fit in
`seconds`: each start draws `k` samples as centers, with seeds counted up from
`seed`, and runs [`search!`](@ref). A search that ends before the time is up
makes room for the next start; with many clusters the first one takes it all.
With `labels`, the first start goes on from that labelling instead of drawing
centers, which is how a long task is continued.

`seconds` is a soft budget. The first assignment and the current refinement
pass can finish after the budget expires. The returned labels are 1-based.

Who lists the nearest centers is measured (`provider`, by default
[`lister`](@ref)), with `sharp` as the options of [`sharpen`](@ref), and so is whether
a start goes through [`lloyd!`](@ref) and [`scan!`](@ref): a pass of the lister
is timed against [`roundcost`](@ref), and Lloyd's passes are used wherever they
are the cheaper of the two.
`report(start, inertia, best, seconds)` is called after each start, and
`trace(inertia)` whenever a labelling with that inertia exists.
"""
function solve(dev, ds::Dataset, k::Integer; seconds::Real = 100, seed::Integer = 1,
               labels::Union{Nothing,Vector{Int32}} = nothing, margin::Real = 0.5,
               provider = lister, sharp::NamedTuple = (;),
               report = Returns(nothing), trace = Returns(nothing))
    validate_fit_inputs(ds, k, seconds)
    if labels !== nothing
        length(labels) == samples(ds) ||
            throw(DimensionMismatch("expected one warm-start label per sample"))
        all(in(1:k), labels) || throw(ArgumentError("warm-start labels must be in 1:$k"))
    end
    begun = time()
    left() = seconds - (time() - begun)
    a = provider(dev, ds, k; seconds)
    try
        best = (; labels = Int32[], inertia = Inf)
        starts = 0
        passes = 0
        device = 0.0
        swapping = 0.0
        # Compile and warm the assignment plan before comparing it to a host round.
        probe = randomcenters(ds, k; rng = Xoshiro(seed))
        assign!(a, probe)
        lloyd = minimum(@elapsed(assign!(a, probe)) for _ in 1:4) < roundcost(ds)
        while starts == 0 || left() > 0
            if starts == 0 && labels !== nothing
                from = copy(labels)
            else
                centers = randomcenters(ds, k; rng = Xoshiro(seed + starts))
                device += @elapsed begin
                    from = lloyd ? lloyd!(centers, a, ds; settle = 0.001, seconds = left(), trace).labels :
                                   assign!(a, centers)
                end
            end
            ready = sharpen(dev, ds, a, from; seconds = left(), trace, sharp...)
            a = ready.a
            r = search!(ready.labels, a, ds; seconds = left(), margin, lloyd, lists = ready.ids, trace)
            starts += 1
            passes += r.passes + 1
            device += r.device
            swapping += r.swapping
            r.inertia < best.inertia && (best = (; labels = r.labels, inertia = r.inertia))
            report(starts, r.inertia, best.inertia, time() - begun)
        end
        return (; best..., starts, seconds = time() - begun, passes, device, swapping, lloyd,
                tree = a isa TreeAssigner, twolevel = a isa TwoLevelAssigner)
    finally
        close(a)
    end
end
