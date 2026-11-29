"""
    randomcenters(ds, k; rng) -> Matrix{Float32}

`k` distinct samples of `ds` as the columns of the result.
"""
function randomcenters(ds::Dataset, k::Integer; rng::AbstractRNG = Random.default_rng())
    centers = Matrix{Float32}(undef, features(ds), k)
    for (j, i) in enumerate(randperm(rng, samples(ds))[1:k])
        sample!(view(centers, :, j), ds.points, i)
    end
    return centers
end

"""
    plusplus(ds, k; rng) -> Matrix{Float32}

k-means++ seeding (Arthur and Vassilvitskii): the first center is a sample drawn
uniformly, each further one a sample drawn with probability proportional to its
squared distance to the nearest center so far. Host arithmetic, `n d` a center.
"""
function plusplus(ds::Dataset, k::Integer; rng::AbstractRNG = Random.default_rng())
    n = samples(ds)
    centers = Matrix{Float32}(undef, features(ds), k)
    nearest = fill(Inf, n)
    cumulative = Vector{Float64}(undef, n)
    pick = rand(rng, 1:n)
    for j in 1:k
        c = sample!(view(centers, :, j), ds.points, pick)
        j == k && break
        cnorm = sqnorm(c)
        @threads for i in 1:n
            @inbounds nearest[i] = min(nearest[i], sqdist(ds, i, c, cnorm))
        end
        cumsum!(cumulative, nearest)
        pick = min(searchsortedfirst(cumulative, rand(rng) * cumulative[end]), n)
    end
    return centers
end

"""
    lloyd!(centers, a, ds; passes, settle, seconds, report, trace) -> (; labels, inertia, passes)

Lloyd's iteration from `centers`, which end as the means of the final labels:
assign every sample to its nearest center on the device, move every center to
the mean of its samples. Stops when at most `settle` of the samples change
cluster in a pass, after `passes`, or after `seconds`. A cluster without a
sample keeps its center. `report(pass, inertia, moved, seconds)` and
`trace(inertia)` are called after each pass.
"""
function lloyd!(centers::Matrix{Float32}, a::Lister, ds::Dataset;
                passes::Integer = typemax(Int), settle::Real = 0, seconds::Real = Inf,
                report = Returns(nothing), trace = Returns(nothing))
    start = time()
    labels = assign!(a, centers)
    cs = ClusterSums(ds, labels, a.k)
    done = 1
    report(done, inertia(ds, cs), a.n, time() - start)
    while done < passes && time() - start < seconds
        means!(centers, cs)
        next = assign!(a, centers)
        moved = relabel!(cs, ds, labels, next)
        labels = next
        done += 1
        score = inertia(ds, cs)
        report(done, score, moved, time() - start)
        trace(score)
        moved <= settle * a.n && break
    end
    means!(centers, cs)
    return (; labels, inertia = inertia(ds, cs), passes = done)
end

"""
    roundcost(ds; sample) -> seconds

What one round of [`sweep!`](@ref) over every sample of `ds` costs this host,
measured on `sample` of them: `TOP + 1` distances a sample, on all threads.
[`solve`](@ref) sets it against the time of a pass that lists the nearest
centers.
"""
function roundcost(ds::Dataset; sample::Integer = 50_000)
    m = min(sample, samples(ds))
    centers = randomcenters(ds, TOP + 1; rng = Xoshiro(0))
    cs = ClusterSums(ds, Int32.(mod1.(1:samples(ds), TOP + 1)), TOP + 1)
    sink = zeros(Float32, nthreads())
    work() = @threads for t in 1:nthreads()
        acc = 0f0
        @inbounds for i in t:nthreads():m, j in 1:TOP+1
            acc += neardistance(ds, i, centers, cs, j)
        end
        sink[t] = acc
    end
    work()
    return minimum(@elapsed(work()) for _ in 1:3) * samples(ds) / m
end
