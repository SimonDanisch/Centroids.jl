# What the solver does with a sample, once for samples as the columns of a
# matrix and once for sparse ones. Everything else is written against these.

"The squared norm of each sample, in `Float64`."
function sqnorms(points::AbstractMatrix{Float32})
    norms = Vector{Float64}(undef, size(points, 2))
    @threads for i in axes(points, 2)
        acc = 0.0
        @inbounds @simd for f in axes(points, 1)
            acc += abs2(Float64(points[f, i]))
        end
        norms[i] = acc
    end
    return norms
end

function sqnorms(points::SparseSamples)
    norms = Vector{Float64}(undef, size(points, 2))
    @threads for i in eachindex(norms)
        acc = 0.0
        @inbounds for z in nonzeros(points, i)
            acc += abs2(Float64(points.value[z]))
        end
        norms[i] = acc
    end
    return norms
end

"Sample `i` into `out`, every feature of it."
function sample!(out::AbstractVector{Float32}, points::AbstractMatrix{Float32}, i::Integer)
    @inbounds copyto!(out, view(points, :, i))
    return out
end

function sample!(out::AbstractVector{Float32}, points::SparseSamples, i::Integer)
    fill!(out, 0f0)
    @inbounds for z in nonzeros(points, i)
        out[points.index[z]] = points.value[z]
    end
    return out
end

"`weight` times sample `i` added to `out`."
@inline function addsample!(out::AbstractVector{Float64}, points::AbstractMatrix{Float32}, i::Integer, weight::Real)
    @inbounds @simd for f in eachindex(out)
        out[f] += weight * points[f, i]
    end
    return out
end

@inline function addsample!(out::AbstractVector{Float64}, points::SparseSamples, i::Integer, weight::Real)
    @inbounds for z in nonzeros(points, i)
        out[points.index[z]] += weight * points.value[z]
    end
    return out
end

"The inner product of sample `i` and `v`, in `Float64`."
@inline function dotsample(points::AbstractMatrix{Float32}, i::Integer, v::AbstractVector)
    acc = 0.0
    @inbounds @simd for f in eachindex(v)
        acc += Float64(points[f, i]) * Float64(v[f])
    end
    return acc
end

@inline function dotsample(points::SparseSamples, i::Integer, v::AbstractVector)
    acc = 0.0
    @inbounds for z in nonzeros(points, i)
        acc += Float64(points.value[z]) * Float64(v[points.index[z]])
    end
    return acc
end

"""
    sqdist(ds, i, c, cnorm) -> Float64

The squared distance of sample `i` to the vector `c`, whose squared norm is
`cnorm`. Dense samples take the difference feature by feature; sparse ones go
through the norms and the inner product, which only touches their nonzeros.
"""
@inline function sqdist(ds::Dataset{<:AbstractMatrix}, i::Integer, c::AbstractVector, cnorm::Real)
    acc = 0.0
    @inbounds @simd for f in eachindex(c)
        acc += abs2(Float64(ds.points[f, i]) - Float64(c[f]))
    end
    return acc
end

@inline sqdist(ds::Dataset{SparseSamples}, i::Integer, c::AbstractVector, cnorm::Real) =
    @inbounds max(0.0, ds.norms[i] - 2 * dotsample(ds.points, i, c) + cnorm)
