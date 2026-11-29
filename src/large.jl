# Datasets larger than memory.
#
# Nothing here asks which of all the centers is nearest to a sample: with a
# hundred million samples and a million centers that question is 10^16
# multiply-adds, and the dataset is on disk. Instead the clustering is grown.
# A coarse one comes from a part of the dataset that fits in memory; every
# sample is listed against it once; then each cluster is given several centers
# of its own, a sample's new list is drawn from the children of the clusters on
# its old one, and Hartigan's rounds settle that level before the next. Every
# step is a sweep over the samples in the order of the file.

"""
    GraphLister(dev, n, k, alternate, progress) -> GraphLister

A lister for a dataset too large for a pass of its own: it renews lists through
the centers' neighbours ([`expand`](@ref)) and cannot make them from nothing.
`alternate(ids)` supplies a second buffer for a swap trial so the best lists
are kept until the trial is accepted.
"""
struct GraphLister{D,A,F} <: Lister
    dev::D
    n::Int
    k::Int
    alternate::A
    progress::F
    accelerate::Bool
end

GraphLister(dev, n, k, alternate, progress; accelerate::Bool = true) =
    GraphLister(dev, n, k, alternate, progress, accelerate)

Base.close(::GraphLister) = nothing

refinementdevice(a::GraphLister) =
    a.accelerate && a.n >= 1_000_000 && a.k >= 200_000 &&
    KI.supports_float64(a.dev) && KI.supports_atomics(a.dev) ? a.dev : nothing

function graphsearch(a::GraphLister, ds, centers, ids, graph; kwargs...)
    if a.accelerate && a.n >= 1_000_000
        return deviceexpand(a.dev, ds, centers, ids, graph; kwargs...)
    end
    return expand(ds, centers, ids, graph; kwargs...)
end

function renew(a::GraphLister, ds::Dataset, centers::AbstractMatrix{Float32}, ids::Matrix{Int32})
    a.progress(:center_graph, 0, 1)
    graph = centergraph(a.dev, centers; resident = a.accelerate && KI.supports_float64(a.dev),
                        report = (done, total) -> a.progress(:center_graph, done, total))
    return graphsearch(a, ds, centers, ids, graph; out = ids,
                       report = (done, total) -> a.progress(:list_refresh, done, total))
end

function renewswap(a::GraphLister, ds, centers, ids, labels, offspring)
    a.progress(:center_graph, 0, 1)
    graph = centergraph(a.dev, centers; resident = a.accelerate && KI.supports_float64(a.dev),
                        report = (done, total) -> a.progress(:center_graph, done, total))
    return graphsearch(a, ds, centers, ids, graph; out = a.alternate(ids), offspring, labels,
                       report = (done, total) -> a.progress(:swap_assignment, done, total))
end

listbuffer(::Nothing, n::Integer) = Matrix{Int32}(undef, TOP, n)

function listbuffer(directory::AbstractString, n::Integer)
    mktemp(directory) do _, io
        # The map keeps the file alive after mktemp unlinks it. Its pages are
        # reclaimable while another file window is being processed.
        Mmap.mmap(io, Matrix{Int32}, (TOP, n))
    end
end

lists!(a::GraphLister, centers::AbstractMatrix{Float32}) = throw(ArgumentError(
    "a GraphLister renews lists it is given; it has no pass that makes them from nothing"))

"""
    hostlists(ds, centers) -> Matrix{Int32}

The `TOP` nearest of the columns of `centers` for every sample, on the host:
every sample against every center, for the few centers of a coarse clustering.
"""
function hostlists(ds::Dataset{<:AbstractMatrix}, centers::Matrix{Float32})
    k = size(centers, 2)
    every = Int32(1):Int32(k)
    ids = Matrix{Int32}(undef, TOP, samples(ds))
    @threads for thread in 1:nthreads()
        best = Vector{Float32}(undef, TOP)
        at = Vector{Int32}(undef, TOP)
        @inbounds for i in thread:nthreads():samples(ds)
            fill!(best, Inf32)
            fill!(at, Int32(k + 1))
            consider!(best, at, ds.points, i, centers, every)
            for u in 1:TOP
                ids[u, i] = at[u]
            end
        end
    end
    return ids
end

"""
    streamlists(dev, ds, centers; window, report) -> Matrix{Int32}

List the exact nearest centers in file order. The same Mantle buffers and
recorded plan are reused for each window, including the partial final window.
`report(done, total)` counts the samples whose lists have been read back.
"""
function streamlists(dev, ds::Dataset{<:AbstractMatrix}, centers::Matrix{Float32};
                     window::Integer = 262_144, report = Returns(nothing),
                     ids::Matrix{Int32} = listbuffer(nothing, samples(ds)))
    d, n = size(ds.points)
    batch = min(window, n)
    batch > 0 || throw(ArgumentError("a streaming window must contain samples"))
    a = Assigner(dev, view(ds.points, :, 1:batch), size(centers, 2))
    try
        upload!(a, centers)
        staging = zeros(Float32, a.rows, a.chunks.dp * length(a.chunks))
        for lo in 1:batch:n
            count = min(batch, n - lo + 1)
            M.run!(a.plan)
            # Stage the next file window while the device processes this one.
            next = lo + batch
            following = clamp(n - next + 1, 0, batch)
            for c in 1:cld(following, a.rows)
                offset = (c-1)*a.rows
                rows = min(following - offset, a.rows)
                cols = (c-1)*a.chunks.dp
                permutedims!(view(staging, 1:rows, cols+1:cols+d),
                             view(ds.points, :, next+offset:next+offset+rows-1), (2, 1))
            end
            M.waitidle(dev)
            copyto!(ids, TOP*(lo-1)+1, M.storage(a.ids), 1, TOP*count)
            report(lo + count - 1, n)
            remaining = a.rows * a.chunks.dp * cld(following, a.rows)
            offset = 0
            for buffer in a.chunks.buffers
                remaining == 0 && break
                flat = M.storage(buffer)
                used = min(remaining, length(flat))
                copyto!(flat, 1, staging, offset + 1, used)
                offset += used
                remaining -= used
            end
        end
        return ids
    finally
        close(a)
    end
end

"""
    children(counts, k) -> Vector{Int32}

How `k` centers are shared out among clusters of the sizes `counts`, in
proportion to their size and at least one each: the first child of every
cluster, and one past the last.
"""
function children(counts::Vector{Int}, k::Integer)
    parents = length(counts)
    k >= parents || throw(ArgumentError("$k centers for $parents clusters"))
    share = (k - parents) .* counts ./ max(sum(counts), 1)
    each = 1 .+ floor.(Int, share)
    # The centers the rounding left over go to the largest remainders.
    for j in partialsortperm(share .- floor.(share), 1:k-sum(each); rev = true)
        each[j] += 1
    end
    return Int32.(cumsum(vcat(1, each)))
end

"""
    seeds(ds, labels, first; rng) -> Matrix{Float32}

A center for every child: each cluster's children are samples of it, drawn
uniformly in one sweep over the labels (a reservoir a cluster), and read in the
order of the dataset.
"""
function seeds(ds::Dataset{<:AbstractMatrix}, labels::Vector{Int32}, first::Vector{Int32};
               rng::AbstractRNG = Random.default_rng())
    k = Int(first[end]) - 1
    chosen = zeros(Int32, k)
    seen = zeros(Int, length(first) - 1)
    @inbounds for i in eachindex(labels)
        j = labels[i]
        room = first[j+1] - first[j]
        seen[j] += 1
        if seen[j] <= room
            chosen[first[j]+seen[j]-1] = i
        else
            slot = rand(rng, 1:seen[j])
            slot <= room && (chosen[first[j]+slot-1] = i)
        end
    end
    centers = zeros(Float32, features(ds), k)
    # A cluster with fewer samples than children leaves children without a
    # seed: they stay at the origin, empty, until a sample moves in.
    for c in sortperm(chosen)
        chosen[c] > 0 && sample!(view(centers, :, c), ds.points, chosen[c])
    end
    return centers
end

"""
    inherit(ds, centers, ids, first) -> Matrix{Int32}

Lists for the next level: for every sample, the `TOP` nearest among the children
of the clusters its list names, the children of cluster `j` being the centers
`first[j] : first[j+1] - 1`.
"""
function inherit(ds::Dataset{<:AbstractMatrix}, centers::Matrix{Float32}, ids::Matrix{Int32},
                 first::Vector{Int32}; out::Matrix{Int32} = similar(ids), window::Integer = 1 << 20,
                 report = Returns(nothing))
    parents = length(first) - 1
    none = Int32(size(centers, 2) + 1)
    n = size(ids, 2)
    workers = [(Vector{Float32}(undef, TOP), Vector{Int32}(undef, TOP)) for _ in 1:nthreads()]
    for start in 1:window:n
        count = min(window, n - start + 1)
        @threads for thread in eachindex(workers)
            best, at = workers[thread]
            lo = start + fld((thread - 1) * count, length(workers))
            hi = start + fld(thread * count, length(workers)) - 1
            @inbounds for i in lo:hi
                fill!(best, Inf32)
                fill!(at, none)
                for u in axes(ids, 1)
                    j = ids[u, i]
                    j > parents && continue
                    consider!(best, at, ds.points, i, centers, first[j]:first[j+1]-Int32(1))
                end
                for u in 1:TOP
                    out[u, i] = at[u]
                end
            end
        end
        report(start + count - 1, n)
    end
    return out
end

"The cluster counts of a level-by-level growth to `k`: by `branch` down to at most `base`."
function levels(k::Integer; base::Integer = 1000, branch::Integer = 10)
    k > 0 && base > 0 && branch > 1 || throw(ArgumentError("invalid cluster growth levels"))
    ks = [Int(k)]
    while ks[1] > base
        pushfirst!(ks, cld(ks[1], branch))
    end
    return ks
end

"""
Take short contiguous blocks distributed across the file for the coarse fit.
Blocks are read in order, with one random position per stratum.
"""
function coarsesample(ds::Dataset{<:AbstractMatrix}, count::Integer, rng::AbstractRNG;
                      block::Integer = 4096, report = Returns(nothing))
    n = samples(ds)
    points = Matrix{Float32}(undef, features(ds), count)
    indices = Vector{Int32}(undef, count)
    for lo in 1:block:count
        hi = min(lo + block - 1, count)
        first = fld((lo - 1) * n, count) + 1
        last = fld(hi * n, count)
        source = rand(rng, first:last-(hi-lo))
        copyto!(view(points, :, lo:hi), view(ds.points, :, source:source+hi-lo))
        @inbounds for i in lo:hi
            indices[i] = source + i - lo
        end
        report(hi, count)
    end
    return (; dataset = Dataset(ds.name, points), indices)
end

"Start each saved assignment with its parent and nearby parent centers."
function parentlists!(ids::Matrix{Int32}, labels::Vector{Int32}, graph::Matrix{Int32};
                      window::Integer, report)
    k = size(graph, 2)
    n = length(labels)
    none = Int32(k + 1)
    for lo in 1:window:n
        hi = min(lo + window - 1, n)
        @threads for i in lo:hi
            @inbounds begin
                parent = labels[i]
                ids[1, i] = parent
                place = 2
                for neighbor in view(graph, :, parent)
                    (neighbor == parent || neighbor == none) && continue
                    ids[place, i] = neighbor
                    place += 1
                    place > TOP && break
                end
                for row in place:TOP
                    ids[row, i] = none
                end
            end
        end
        report(hi, n)
    end
    return ids
end

"""
Fit the new centers on the sample before reading the whole file. Each sample
chooses among the children of its current cluster, preserving the allocation
of centers between parents.
"""
function seedlloyd!(centers::Matrix{Float32}, ds::Dataset{<:AbstractMatrix},
                   parents::Vector{Int32}, first::Vector{Int32}, passes::Integer, report;
                   window::Integer = 1 << 20, stage = Returns(nothing))
    d, k = size(centers)
    n = length(parents)
    progress = (done, total) -> stage(:fit_children_samples, done, total)
    function closest_child(points, i, parent)
        @inbounds begin
            best = Inf32
            at = first[parent]
            for j in first[parent]:first[parent+1]-Int32(1)
                distance = 0f0
                @simd for f in 1:d
                    distance += abs2(points[f, i] - centers[f, j])
                end
                if distance < best
                    best, at = distance, j
                end
            end
            return at
        end
    end
    for pass in 1:passes
        progress(0, n)
        sums = routed_sums(ds, parents, k, length(first) - 1, closest_child; window, progress)
        means!(centers, sums)
        report(pass, passes)
    end
    return centers
end

"""
    grow(dev, ds, k; seconds, part, base, branch, seed, window, workspace, initial, report, trace)
        -> (; labels, inertia, levels, seconds)

A labelling of a dataset larger than memory into `k` clusters. The coarsest
level of [`levels`](@ref) is solved on up to `part` samples distributed across
the file with [`solve`](@ref); [`streamlists`](@ref) lists every sample against
it. Each further level gives every cluster its [`children`](@ref) from
[`seeds`](@ref), lets the samples [`inherit`](@ref) their lists, and settles
with [`refine!`](@ref) on a [`GraphLister`](@ref). The levels before the last
share a third of `seconds` between them; the last has the rest, for
[`search!`](@ref), whose split candidates are collected across the whole file
within a budget of `part` samples. With `workspace`, the two reusable
candidate-list buffers are backed by temporary files in that directory.
`initial` may supply a matrix of already fitted centers for the coarsest level.
`parent_labels` may supply their saved labels. Their center graph seeds the
lists, including when resuming refinement at the saved cluster count.
`initial_sums` may supply the sums just computed from those labels for a run
that resumes at the same cluster count. Refinement may mutate these sums.
With `exact`, the final level refreshes its inherited lists with a full
streamed assignment before refinement.
`initial_share` caps the fraction of final search time spent in its first
refinement, leaving time to test split proposals.
When the sample is large enough, `childpasses` Lloyd passes fit the new
centers within their parent clusters before assigning the whole file.
`full_childpasses` instead fits on the complete dataset in windows.
`checkpoint_growth` saves the final inherited assignment before expanding it.
`accelerate` uses the device for large streamed training, assignments and
independent Hartigan moves when the backend supports the required operations.
`report(level, clusters, inertia, seconds)` is called after each level and
`trace(inertia)` after each round of the last.
"""
function grow(dev, ds::Dataset{<:AbstractMatrix}, k::Integer; seconds::Real = 600,
              part::Integer = 4_000_000, base::Integer = 1000, branch::Integer = 10,
              seed::Integer = 1, window::Integer = 262_144, report = Returns(nothing),
              trace = Returns(nothing), stage = Returns(nothing), checkpoint = Returns(nothing),
              workspace::Union{Nothing,AbstractString} = nothing,
              initial::Union{Nothing,Matrix{Float32}} = nothing, exact::Bool = false,
              initial_share::Real = 1, margin::Real = 0.5, prune::Bool = false,
              childpasses::Integer = 5, full_childpasses::Integer = 0,
              parent_labels::Union{Nothing,Vector{Int32}} = nothing,
              checkpoint_growth::Bool = false, accelerate::Bool = true, initial_sums = nothing)
    validate_fit_inputs(ds, k, seconds)
    part > 0 && window > 0 || throw(ArgumentError("sample size and window must be positive"))
    begun = time()
    left() = seconds - (time() - begun)
    n = samples(ds)
    ks = levels(k; base, branch)
    initial === nothing && min(part, n) < ks[1] &&
        throw(ArgumentError("the initial sample must contain at least $(ks[1]) rows"))
    if parent_labels !== nothing
        initial !== nothing || throw(ArgumentError("saved labels require initial centers"))
        length(parent_labels) == n || throw(DimensionMismatch("expected $n saved parent labels"))
        all(in(1:ks[1]), parent_labels) || throw(ArgumentError("invalid saved parent label"))
    end
    initial_sums === nothing || (parent_labels !== nothing && length(ks) == 1) ||
        throw(ArgumentError("initial sums require labels for the target cluster count"))
    early = seconds / 3 / max(length(ks), 2)
    count = min(part, n)
    fit_children = full_childpasses == 0 && childpasses > 0 && length(ks) > 1 && 8 * ks[2] <= count
    training = if initial === nothing || fit_children
        stage(:coarse_sample, 0, count)
        coarsesample(ds, count, Xoshiro(seed); report = (done, total) -> stage(:coarse_sample, done, total))
    else
        nothing
    end
    if initial === nothing
        head = training.dataset
        stage(:coarse_fit, 0, 1)
        coarse = solve(dev, head, ks[1]; seconds = early, seed)
        centers = means!(zeros(Float32, features(ds), ks[1]), ClusterSums(head, coarse.labels, ks[1]))
    else
        size(initial) == (features(ds), ks[1]) ||
            throw(DimensionMismatch("initial centers must match the coarsest growth level"))
        centers = initial
    end
    firstbuffer = listbuffer(workspace, n)
    spare = Ref{Union{Nothing,Matrix{Int32}}}(nothing)
    alternate = ids -> begin
        ids === firstbuffer || return firstbuffer
        if spare[] === nothing
            spare[] = listbuffer(workspace, n)
        end
        return spare[]::Matrix{Int32}
    end
    lister(k) = GraphLister(dev, n, k, alternate, stage; accelerate)
    ids = firstbuffer
    labels = if parent_labels === nothing
        stage(:coarse_assignment, 0, n)
        streamlists(dev, ds, centers; window, ids,
                    report = (done, total) -> stage(:coarse_assignment, done, total))
        ids[1, :]
    else
        stage(:center_graph, 0, 1)
        graph = centergraph(dev, centers; resident = accelerate && KI.supports_float64(dev),
                            report = (done, total) -> stage(:center_graph, done, total))
        stage(:parent_lists, 0, n)
        parentlists!(ids, parent_labels, graph; window,
                     report = (done, total) -> stage(:parent_lists, done, total))
        length(ks) == 1 ? copy(parent_labels) : parent_labels
    end
    rng = Xoshiro(seed)
    for level in 1:length(ks)-1
        if level > 1 || parent_labels === nothing
            stage(:refinement, level, length(ks))
            settled = refine!(labels, lister(ks[level]), ds; seconds = early, lists = ids, window, stage, prune)
            labels, ids, score = settled.labels, settled.ids, settled.inertia
            report(level, ks[level], score, time() - begun)
            checkpoint(ks[level], labels, score, time() - begun)
        end
        stage(:growth, level, length(ks)-1)
        counts = zeros(Int, ks[level])
        @inbounds for label in labels
            counts[label] += 1
        end
        first = children(counts, ks[level+1])
        stage(:child_seeds, 0, 0)
        centers = seeds(ds, labels, first; rng)
        if full_childpasses > 0
            stage(:fit_children, 0, full_childpasses)
            fitted = (done, total) -> stage(:fit_children, done, total)
            if accelerate && n >= 1_000_000
                deviceseedlloyd!(dev, centers, ds, labels, first, full_childpasses, fitted;
                                 window = min(window, 32_768), stage)
            else
                seedlloyd!(centers, ds, labels, first, full_childpasses, fitted; window, stage)
            end
        elseif fit_children && 8 * ks[level+1] <= count
            stage(:fit_children, 0, childpasses)
            seedlloyd!(centers, training.dataset, labels[training.indices], first, childpasses,
                       (done, total) -> stage(:fit_children, done, total))
        end
        stage(:inheritance, 0, n)
        inherited = (done, total) -> stage(:inheritance, done, total)
        if accelerate && n >= 1_000_000
            ids = deviceinherit(dev, ds, centers, ids, first; out = ids, window = min(window, 32_768),
                                report = inherited)
        else
            ids = inherit(ds, centers, ids, first; out = ids, window, report = inherited)
        end
        labels = ids[1, :]
    end
    training = nothing
    # The inherited lists only know the children of eight parents. Search the
    # new graph before letting the final refinement rely on those lists.
    if length(ks) > 1
        stage(:list_expansion, 0, 1)
        sum_progress = (done, total) -> stage(:inherited_sums, done, total)
        cs = if accelerate && ds.source !== nothing && ds.points isa Matrix{Float32} && canwarmondevice(dev)
            _, sums = device_warm_dataset(dev,ds.name,ds.points,labels,k;
                                         source=ds.source,workspace,progress=sum_progress)
            sums
        else
            ClusterSums(ds, labels, k; progress=sum_progress)
        end
        checkpoint_growth && checkpoint(k, labels, inertia(ds, cs), time() - begun)
        centers = means!(zeros(Float32, features(ds), k), cs)
        progress = (done, total) -> stage(:list_expansion, done, total)
        if exact
            streamlists(dev, ds, centers; window, ids, report = progress)
        else
            graph = centergraph(dev, centers; resident = accelerate && KI.supports_float64(dev),
                                report = (done, total) -> stage(:center_graph, done, total))
            if parent_labels === nothing
                expand(ds, centers, ids, graph; wide = true, out = ids, report = progress)
            else
                graphsearch(lister(k), ds, centers, ids, graph; steps = 5, out = ids, report = progress)
            end
        end
        labels = ids[1, :]
    end
    stage(:refinement, length(ks), length(ks))
    save = (labels, score) -> checkpoint(k, labels, score, time() - begun)
    found = search!(labels, lister(k), ds; seconds = left(), lists = ids, part, window, trace, stage,
                    initial_share, margin, checkpoint = save, prune, initial_sums)
    labels, score = found.labels, found.inertia
    report(length(ks), k, score, time() - begun)
    return (; labels, inertia = score, levels = ks, seconds = time() - begun)
end
