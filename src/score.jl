"""
    ClusterSums(ds, labels, k) -> ClusterSums

The sum and the number of the samples of each cluster, in `Float64`: all the
inertia of a labelling needs beyond the dataset's own squared norm. Each cluster
gets its samples in the order of the dataset, as the challenge's scorer adds
them, whatever the number of threads. The dataset is gone through a window at a
time, every thread adding the clusters that are its own, so a dataset larger
than memory is read once, front to back. `squares` holds the squared norm of each
sum; it is exact when the sums are built and kept up to date by the moves of
sparse samples, whose distances need it. Dense samples do not read it after a
move.
"""
struct ClusterSums
    sums::Matrix{Float64}
    counts::Vector{Int}
    squares::Vector{Float64}
end

function ClusterSums(ds::Dataset, labels::AbstractVector{<:Integer}, k::Integer;
                     window::Integer = 1 << 20, progress = Returns(nothing))
    return routed_sums(ds, labels, k, k, assigned_cluster; window, progress)
end

assigned_cluster(points, i, label) = label

@inline function addsample_norm!(out, points, i)
    norm = 0.0
    @inbounds @simd for f in eachindex(out)
        x = Float64(points[f, i])
        out[f] += x
        norm += x*x
    end
    return norm
end

"Read the norm and the warm-start sums in one pass over the dense file."
function warm_dataset(name, points::Matrix{Float32}, labels, k; source = nothing, progress = Returns(nothing))
    ds = Dataset(String(name), points, Float64[], 0.0, source)
    norm = Ref(0.0)
    sums = routed_sums(ds, labels, k, k, assigned_cluster; window = 1 << 20, progress, norm)
    return Dataset(ds.name, points, ds.norms, norm[], source), sums
end

# A routing group owns all the clusters that choose can return for it.
# Route by the existing label before workers pick a cluster and add the sample.
function routed_sums(ds::Dataset, labels::AbstractVector{<:Integer}, k::Integer,
                     groups::Integer, choose::F; window::Integer, progress, norm = nothing) where {F}
    d, n = size(ds.points)
    Base.require_one_based_indexing(labels)
    k > 0 && groups > 0 && window > 0 ||
        throw(ArgumentError("cluster count, routing groups, and window must be positive"))
    length(labels) == n || throw(DimensionMismatch("$(length(labels)) labels for $n samples"))
    sums = zeros(Float64, d, k)
    counts = zeros(Int, k)
    parts = min(nthreads(), max(1, groups))
    span = max(1, cld(groups, parts))
    # Route a file window to the workers once, retaining sample order within
    # each worker and giving it a contiguous range of clusters to update.
    route = Vector{Int32}(undef, min(window, n))
    offsets = zeros(Int, parts + 1)
    next = similar(offsets)
    owner = [cld(j, span) for j in 1:groups]
    norms = norm === nothing ? nothing : zeros(Float64, parts)
    # Read mapped data once in file order before the workers process their
    # interleaved clusters. Otherwise they can all fault on the same pages.
    buffer = ds.points isa Matrix{Float32} && isempty(ds.norms) && n > window ?
             Matrix{Float32}(undef, d, window) : nothing
    points = something(buffer, ds.points)
    withpointreader(ds, min(window, n)) do reader
        for lo in 1:window:n
            hi = min(lo + window - 1, n)
            sample_offset = lo - 1
            if buffer !== nothing
                loadpoints!(buffer, ds, lo, hi-lo+1, reader)
                sample_offset = 0
            end
            fill!(offsets, 0)
            @inbounds for i in lo:hi
                label = labels[i]
                1 <= label <= groups || throw(ArgumentError("label $label at sample $i is outside 1:$groups"))
                offsets[owner[label]+1] += 1
            end
            cumsum!(offsets, offsets)
            copyto!(next, offsets)
            @inbounds for i in lo:hi
                part = owner[labels[i]]
                route[next[part] += 1] = i - lo + 1
            end
            @threads for part in 1:parts
                total = 0.0
                @inbounds for place in offsets[part]+1:offsets[part+1]
                    slot = route[place]
                    i = lo + slot - 1
                    sample = sample_offset + slot
                    j = choose(points, sample, Int(labels[i]))
                    counts[j] += 1
                    if norms === nothing
                        addsample!(view(sums, :, j), points, sample, 1.0)
                    else
                        total += addsample_norm!(view(sums, :, j), points, sample)
                    end
                end
                norms === nothing || (norms[part] += total)
            end
            progress(hi, n)
        end
    end
    norm === nothing || (norm[] = sum(norms))
    squares = zeros(Float64, k)
    @threads for j in 1:k
        acc = 0.0
        @inbounds @simd for f in 1:d
            acc += abs2(sums[f, j])
        end
        squares[j] = acc
    end
    return ClusterSums(sums, counts, squares)
end

Base.copy(cs::ClusterSums) = ClusterSums(copy(cs.sums), copy(cs.counts), copy(cs.squares))

clusters(cs::ClusterSums) = length(cs.counts)

"""
    move!(cs, ds, i, a, b)

Sample `i` from cluster `a` to cluster `b` in the sums.
"""
@inline function move!(cs::ClusterSums, ds::Dataset{<:AbstractMatrix}, i::Integer, a::Integer, b::Integer)
    @inbounds begin
        cs.counts[a] -= 1
        cs.counts[b] += 1
        @simd for f in axes(cs.sums, 1)
            x = Float64(ds.points[f, i])
            cs.sums[f, a] -= x
            cs.sums[f, b] += x
        end
    end
    return cs
end

@inline function move!(cs::ClusterSums, ds::Dataset{SparseSamples}, i::Integer, a::Integer, b::Integer)
    @inbounds begin
        from = view(cs.sums, :, a)
        to = view(cs.sums, :, b)
        # |s - x|^2 and |s + x|^2 from the sums as they are before the move.
        cs.squares[a] += ds.norms[i] - 2 * dotsample(ds.points, i, from)
        cs.squares[b] += ds.norms[i] + 2 * dotsample(ds.points, i, to)
        cs.counts[a] -= 1
        cs.counts[b] += 1
        addsample!(from, ds.points, i, -1.0)
        addsample!(to, ds.points, i, 1.0)
    end
    return cs
end

"""
    relabel!(cs, ds, old, new) -> moved

Bring the sums of `old` to those of the labels `new` and return how many samples
changed cluster. Only the moved samples are touched, unless that is more work
than adding everything up again.
"""
function relabel!(cs::ClusterSums, ds::Dataset, old::AbstractVector{Int32}, new::AbstractVector{Int32})
    moved = count(i -> @inbounds(old[i] != new[i]), eachindex(old, new))
    if 8 * moved > length(new)
        fresh = ClusterSums(ds, new, clusters(cs))
        copyto!(cs.sums, fresh.sums)
        copyto!(cs.counts, fresh.counts)
        copyto!(cs.squares, fresh.squares)
        return moved
    end
    @inbounds for i in eachindex(old, new)
        old[i] == new[i] || move!(cs, ds, i, old[i], new[i])
    end
    return moved
end

"""
    inertia(ds, cs) -> Float64
    inertia(ds, labels, k) -> Float64

The score of the challenge: the sum of the squared distances of the samples to
the mean of their cluster, as `sum |x|^2 - sum_j |s_j|^2 / n_j` over the
clusters that have a sample. From sums that sparse samples moved through, the
squared norms are the ones kept along; `inertia(ds, labels, k)` adds everything
up afresh and is the score.
"""
function inertia(ds::Dataset{<:AbstractMatrix}, cs::ClusterSums)
    between = 0.0
    @inbounds for j in 1:clusters(cs)
        cs.counts[j] > 0 || continue
        acc = 0.0
        for f in axes(cs.sums, 1)
            acc += abs2(cs.sums[f, j])
        end
        between += acc / cs.counts[j]
    end
    return max(0.0, ds.sqnorm - between)
end

function inertia(ds::Dataset{SparseSamples}, cs::ClusterSums)
    between = 0.0
    @inbounds for j in 1:clusters(cs)
        cs.counts[j] > 0 && (between += cs.squares[j] / cs.counts[j])
    end
    return max(0.0, ds.sqnorm - between)
end

inertia(ds::Dataset, labels::AbstractVector{<:Integer}, k::Integer) =
    inertia(ds, ClusterSums(ds, labels, k))

"""
    clustercenters(ds, labels, k) -> Matrix{Float32}

Compute the mean of each labeled cluster. Column `j` is the center of
cluster `j`. An empty cluster has a zero column.
"""
function clustercenters(ds::Dataset, labels::AbstractVector{<:Integer}, k::Integer)
    sums = ClusterSums(ds, labels, k)
    return means!(zeros(Float32, features(ds), k), sums)
end

"""
    means!(centers, cs) -> centers

The mean of each cluster into the columns of `centers`. A cluster without a
sample keeps the center it had.
"""
function means!(centers::AbstractMatrix{Float32}, cs::ClusterSums)
    @threads for j in 1:clusters(cs)
        @inbounds begin
            cs.counts[j] > 0 || continue
            scale = 1.0 / cs.counts[j]
            @simd for f in axes(cs.sums, 1)
                centers[f, j] = cs.sums[f, j] * scale
            end
        end
    end
    return centers
end

"""
    meandistance(ds, i, cs, j) -> Float64

The squared distance of sample `i` to the mean of cluster `j` as `cs` has it.
"""
@inline function meandistance(ds::Dataset{<:AbstractMatrix}, i::Integer, cs::ClusterSums, j::Integer)
    scale = 1.0 / cs.counts[j]
    acc = 0.0
    @inbounds @simd for f in axes(cs.sums, 1)
        acc += abs2(Float64(ds.points[f, i]) - cs.sums[f, j] * scale)
    end
    return acc
end

@inline function meandistance(ds::Dataset{SparseSamples}, i::Integer, cs::ClusterSums, j::Integer)
    @inbounds begin
        scale = 1.0 / cs.counts[j]
        product = dotsample(ds.points, i, view(cs.sums, :, j))
        return max(0.0, ds.norms[i] - 2 * scale * product + scale^2 * cs.squares[j])
    end
end
