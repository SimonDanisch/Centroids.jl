"""
    TreeAssigner(ds, k) -> TreeAssigner

The distance pass on the host: a k-d tree over the centers, asked for the `TOP`
nearest of every sample by all threads. In a few dimensions that is a fraction
of what the device needs to compare every sample with every center (road
network, 3 features, 4.3 million samples against 43,487 centers: 0.17 s here,
14 s there); in a hundred it is the same comparison done slowly.
[`lister`](@ref) times both.
"""
struct TreeAssigner <: Lister
    n::Int
    k::Int
    points::Matrix{Float32}
    norms::Vector{Float64}
end

TreeAssigner(ds::Dataset{Matrix{Float32}}, k::Integer) = TreeAssigner(samples(ds), Int(k), ds.points, ds.norms)

Base.close(::TreeAssigner) = nothing

"The samples as static vectors, which is what the tree is asked with."
vectors(points::Matrix{Float32}, ::Val{D}) where {D} = reinterpret(reshape, SVector{D,Float32}, points)

tree(t::TreeAssigner, centers::AbstractMatrix{Float32}) =
    (NearestNeighbors.KDTree(Matrix(centers)), vectors(t.points, Val(size(t.points, 1))))

"""
    query!(ids, values, tree, samples, norms)

The `size(ids, 1)` nearest points of `tree` for every sample, nearest first, as
the columns of `ids`; with `values`, the squared distance less the sample's own
squared norm for each, which is what the device's pass reports.
"""
function query!(ids::AbstractMatrix{Int32}, values::Union{Nothing,AbstractMatrix{Float32}},
                tree, samples, norms::Vector{Float64})
    near = size(ids, 1)
    @threads for t in 1:nthreads()
        found = Vector{Int}(undef, near)
        distance = Vector{Float32}(undef, near)
        @inbounds for i in t:nthreads():length(samples)
            NearestNeighbors.knn!(found, distance, tree, samples[i], near, true)
            for u in 1:near
                ids[u, i] = found[u]
                values === nothing || (values[u, i] = abs2(Float64(distance[u])) - norms[i])
            end
        end
    end
    return ids
end

"Lists of `TOP` for `t`, filled past its `k` centers with an index that is none of them."
blanklists(t::TreeAssigner) = fill(Int32(t.k + 1), TOP, t.n)

function lists!(t::TreeAssigner, centers::AbstractMatrix{Float32})
    ids = blanklists(t)
    query!(view(ids, 1:min(TOP, t.k), :), nothing, tree(t, centers)..., t.norms)
    return ids
end

function nearest!(t::TreeAssigner, centers::AbstractMatrix{Float32})
    ids = blanklists(t)
    values = fill(floatmax(Float32), TOP, t.n)
    near = 1:min(TOP, t.k)
    query!(view(ids, near, :), view(values, near, :), tree(t, centers)..., t.norms)
    return Nearest(ids, values)
end

function assign!(t::TreeAssigner, centers::AbstractMatrix{Float32})
    ids = Matrix{Int32}(undef, 1, t.n)
    query!(ids, nothing, tree(t, centers)..., t.norms)
    return vec(ids)
end

"""
    lister(dev, ds, k; seconds, devicesample, treesample) -> Lister

Who lists the nearest centers of `ds` for `k` centers. The device's pass and the
k-d tree are both timed on the first samples of the dataset, the tree on fewer
because in many dimensions it is slow, and the cheaper one a sample is taken.
When that is the device and one exact pass over the whole dataset would still
take more than a hundredth of the `seconds` there are for the task, the pass is
the approximate one of [`TwoLevelAssigner`](@ref).
"""
function lister(dev, ds::Dataset{Matrix{Float32}}, k::Integer; seconds::Real = Inf,
                devicesample::Integer = 1 << 18, treesample::Integer = 1 << 12)
    centers = randomcenters(ds, k; rng = Xoshiro(0))
    part(m) = Dataset(ds.name, ds.points[:, 1:min(m, samples(ds))])
    few = part(treesample)
    host = TreeAssigner(few, k)
    lists!(host, centers)
    treetime = minimum(@elapsed(lists!(host, centers)) for _ in 1:3) / samples(few)
    some = part(devicesample)
    device = Assigner(dev, some, k)
    lists!(device, centers)
    devicetime = minimum(@elapsed(lists!(device, centers)) for _ in 1:4) / samples(some)
    close(device)
    treetime < devicetime && return TreeAssigner(ds, k)
    devicetime * samples(ds) > seconds / 100 && return TwoLevelAssigner(dev, ds, k)
    return Assigner(dev, ds, k)
end
