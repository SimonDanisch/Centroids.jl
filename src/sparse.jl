"""
    SparseAssigner(ds, k) -> SparseAssigner

The distance pass for sparse samples, on the host. The centers are dense, so a
sample's inner products with all of them are one update of a `k`-long vector for
each of its nonzero features, with the centers laid out one feature a column;
the `TOP` lowest of `|c|^2 - 2 x.c` are then picked from that vector. All
threads, one sample at a time each.
"""
struct SparseAssigner <: Lister
    n::Int
    k::Int
    points::SparseSamples
end

SparseAssigner(ds::Dataset{SparseSamples}, k::Integer) = SparseAssigner(samples(ds), Int(k), ds.points)

Base.close(::SparseAssigner) = nothing

lister(dev, ds::Dataset{SparseSamples}, k::Integer; seconds::Real = Inf) = SparseAssigner(ds, k)

"""
    query!(ids, values, t, centers)

The `size(ids, 1)` nearest of the columns of `centers` for every sample of `t`,
nearest first, as the columns of `ids`; with `values`, `|c|^2 - 2 x.c` for each.
"""
function query!(ids::AbstractMatrix{Int32}, values::Union{Nothing,AbstractMatrix{Float32}},
                t::SparseAssigner, centers::AbstractMatrix{Float32})
    k = t.k
    near = size(ids, 1)
    points = t.points
    byfeature = permutedims(centers)
    bias = Float32[sqnorm(view(centers, :, j)) for j in 1:k]
    @threads for thread in 1:nthreads()
        score = Vector{Float32}(undef, k)
        best = Vector{Float32}(undef, near)
        at = Vector{Int32}(undef, near)
        @inbounds for i in thread:nthreads():t.n
            copyto!(score, bias)
            for z in nonzeros(points, i)
                weight = -2f0 * points.value[z]
                f = points.index[z]
                @simd for j in 1:k
                    score[j] = muladd(weight, byfeature[j, f], score[j])
                end
            end
            fill!(best, floatmax(Float32))
            fill!(at, Int32(k + 1))
            for j in 1:k
                v = score[j]
                v < best[near] || continue
                place = near
                while place > 1 && best[place-1] > v
                    best[place] = best[place-1]
                    at[place] = at[place-1]
                    place -= 1
                end
                best[place] = v
                at[place] = j
            end
            for u in 1:near
                ids[u, i] = at[u]
                values === nothing || (values[u, i] = best[u])
            end
        end
    end
    return ids
end

function lists!(t::SparseAssigner, centers::AbstractMatrix{Float32})
    ids = fill(Int32(t.k + 1), TOP, t.n)
    query!(view(ids, 1:min(TOP, t.k), :), nothing, t, centers)
    return ids
end

function nearest!(t::SparseAssigner, centers::AbstractMatrix{Float32})
    ids = fill(Int32(t.k + 1), TOP, t.n)
    values = fill(floatmax(Float32), TOP, t.n)
    near = 1:min(TOP, t.k)
    query!(view(ids, near, :), view(values, near, :), t, centers)
    return Nearest(ids, values)
end

function assign!(t::SparseAssigner, centers::AbstractMatrix{Float32})
    ids = Matrix{Int32}(undef, 1, t.n)
    query!(ids, nothing, t, centers)
    return vec(ids)
end
