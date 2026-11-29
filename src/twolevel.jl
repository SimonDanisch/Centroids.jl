# Two levels: when every sample against every center is too much.
#
# The space is cut into cells once, by a coarse k-means of the samples, and the
# dataset goes to the device in the order of the cells. For a pass, each center
# is put in the cell it lies in, and the samples of a cell are compared with the
# centers of that cell and of the `probes - 1` cells next to it, nothing else:
# a GEMM per chunk of samples against that cell's few centers, then the same
# scan as the full pass. The lists it gives are approximate, in that a center
# across more than those cells is not seen.

"""
    TwoLevelAssigner(dev, ds, k; cells, probes, rows, seed) -> TwoLevelAssigner

The approximate distance pass of `ds` against `k` centers on `dev`, as one
recorded plan. `cells` cells with `k / cells` centers each on average, and a
sample compared with the centers of `probes` cells: `probes k / cells` centers
instead of `k`. The table of a cell's centers has half as much room again, and a
cell with more than that loses the ones from its farthest neighbours.

How much it misses, deep_5M against 50,000 centers on an RX 7900 XTX, where the
exact pass takes 22 s: with 447 cells, 16 probes find the nearest center of 83%
of the samples in 1.3 s and 32 probes that of 90% in 2.4 s; 2000 cells and 128
probes, 95% in 7.3 s. So its lists are never taken alone: [`renew`](@ref) merges
them with the lists at hand, and what one layout of cells misses another finds:
`seed` draws the cells, and [`sharpen`](@ref) rebuilds with a new one.
"""
struct TwoLevelAssigner{D,B,S,L,W,V,P} <: Lister
    dev::D
    n::Int
    k::Int
    rows::Int
    width::Int
    cells::Matrix{Float32}
    near::Matrix{Int32}
    order::Vector{Int32}
    chunks::Chunks{B}
    centers::B
    bias::V
    table::L
    scores::S
    ids::L
    values::W
    first::L
    plan::P
    hostcenters::Matrix{Float32}
    hostbias::Vector{Float32}
    hosttable::Vector{Int32}
end

"For each column of `points`, the nearest column of `cells`. Host arithmetic."
function nearestcolumn(cells::Matrix{Float32}, points::AbstractMatrix{Float32}; block::Integer = 4096)
    m = size(cells, 2)
    n = size(points, 2)
    norms = Float32[sqnorm(view(cells, :, c)) for c in 1:m]
    found = Vector{Int32}(undef, n)
    products = Matrix{Float32}(undef, m, block)
    for lo in 1:block:n
        hi = min(lo + block - 1, n)
        mul!(view(products, :, 1:hi-lo+1), cells', view(points, :, lo:hi))
        @threads for j in lo:hi
            best = Inf32
            at = 1
            @inbounds for c in 1:m
                v = norms[c] - 2 * products[c, j-lo+1]
                v < best && ((best, at) = (v, c))
            end
            found[j] = at
        end
    end
    return found
end

function cellpartition(dev, points::AbstractMatrix{Float32}, cells::Integer, seed::Integer)
    n = size(points, 2)
    part = Dataset("cell sample", points[:, 1:min(n, 64 * cells)])
    coarse = Assigner(dev, part, cells)
    cellcenters = randomcenters(part, cells; rng = Xoshiro(seed))
    try
        lloyd!(cellcenters, coarse, part; passes = 8)
    finally
        close(coarse)
    end
    whole = Assigner(dev, points, cells)
    try
        return cellcenters, Members(assign!(whole, cellcenters), cells)
    finally
        close(whole)
    end
end

cellneighbors(cellcenters::Matrix{Float32}, probes::Integer) =
    cellneighbors(cellcenters,cellcenters,probes)

function cellneighbors(queries::Matrix{Float32}, anchors::Matrix{Float32}, probes::Integer)
    d, cells = size(anchors)
    d == size(queries,1) || throw(DimensionMismatch("coarse center features do not match"))
    same_cells = queries === anchors
    near = Matrix{Int32}(undef, probes, size(queries,2))
    @threads for worker in 1:nthreads()
        gaps = Vector{Float32}(undef, cells)
        permutation = Vector{Int}(undef, cells)
        @inbounds for c in worker:nthreads():size(queries,2)
            for o in 1:cells
                gap = 0f0
                @simd for f in 1:d
                    gap += abs2(queries[f,c]-anchors[f,o])
                end
                gaps[o] = gap
            end
            same_cells && (gaps[c] = -1f0)
            near[:, c] = partialsortperm!(permutation, gaps, 1:probes)
        end
    end
    return near
end

function TwoLevelAssigner(dev, ds::Dataset{<:AbstractMatrix}, k::Integer;
                          cells::Integer = round(Int, 2 * sqrt(k)), probes::Integer = 32,
                          rows::Integer = 4096, seed::Integer = 0)
    d, n = size(ds.points)
    dp = cld(d, M.SGEMM_BK) * M.SGEMM_BK
    probes = min(probes, cells)
    cellcenters, members = cellpartition(dev, ds.points, cells, seed)
    # The dataset in the order of the cells, every cell padded to whole chunks.
    order = Int32[]
    chunkcell = Int32[]
    for c in 1:cells
        idx = Centroids.members(members, c)
        for lo in 1:rows:length(idx)
            piece = view(idx, lo:min(lo + rows - 1, length(idx)))
            append!(order, piece)
            append!(order, zeros(Int32, rows - length(piece)))
            push!(chunkcell, c)
        end
    end
    chunks = Chunks(dev, rows, dp, length(chunkcell), (host, u) -> begin
        fill!(host, 0f0)
        @inbounds for i in 1:rows
            sample = order[(u-1)*rows+i]
            sample == 0 && continue
            for f in 1:d
                host[i, f] = ds.points[f, sample]
            end
        end
    end)
    near = cellneighbors(cellcenters, probes)
    width = cld(ceil(Int, 1.5 * probes * k / cells), M.SGEMM_BN) * M.SGEMM_BN
    centers = M.Buffer(dev, Float32, (dp, width * cells))
    bias = M.Buffer(dev, Float32, (width * cells,))
    table = M.Buffer(dev, Int32, (width * cells,))
    scores = M.Buffer(dev, Float32, (rows, width))
    total = length(order)
    ids = M.Buffer(dev, Int32, (TOP * total,))
    values = M.Buffer(dev, Float32, (TOP * total,))
    first = M.Buffer(dev, Int32, (total,))
    g = M.Graph(dev)
    for (u, c) in enumerate(chunkcell)
        M.scalar_gemm_dispatch!(g, scores, chunk(chunks, u),
                                M.viewof(centers, (dp, width); offset = (c - 1) * dp * width),
                                rows, width, dp, 1f0, 0f0; name = "scores$u")
        M.dispatch!(g, nearestof!,
                    (ids, values, first, scores, bias, table,
                     Int32(rows), Int32(width), Int32((u - 1) * rows), Int32((c - 1) * width)),
                    rows; name = "nearest$u")
    end
    plan = M.Plan(g)
    M.record!(plan)
    return TwoLevelAssigner(dev, n, Int(k), Int(rows), width, cellcenters, near, order, chunks,
                            centers, bias, table, scores, ids, values, first, plan,
                            zeros(Float32, dp, width * cells), fill(floatmax(Float32), width * cells),
                            fill(Int32(k + 1), width * cells))
end

function Base.close(t::TwoLevelAssigner)
    M.free!(t.plan)
    close(t.chunks)
    foreach(M.free!, (t.centers, t.bias, t.table, t.scores, t.ids, t.values, t.first))
    return nothing
end

"""
    upload!(t, centers)

Every center into the cell it lies in, and each cell's table filled with the
centers of its neighbourhood, its own first: the centers themselves, their
squared norms and which center each column is. A column past the last center of
a cell keeps the largest bias and names no center.
"""
function upload!(t::TwoLevelAssigner, centers::AbstractMatrix{Float32})
    d, k = size(centers)
    k == t.k || throw(DimensionMismatch("$k centers for an assigner of $(t.k)"))
    cells = size(t.cells, 2)
    members = Members(nearestcolumn(t.cells, centers), cells)
    fill!(t.hostbias, floatmax(Float32))
    fill!(t.hosttable, Int32(k + 1))
    @threads for c in 1:cells
        column = (c - 1) * t.width
        room = t.width
        @inbounds for p in axes(t.near, 1), j in Centroids.members(members, t.near[p, c])
            room == 0 && break
            room -= 1
            column += 1
            acc = 0.0
            for f in 1:d
                x = centers[f, j]
                t.hostcenters[f, column] = x
                acc += abs2(Float64(x))
            end
            t.hostbias[column] = acc
            t.hosttable[column] = j
        end
    end
    copyto!(M.storage(t.centers), t.hostcenters)
    copyto!(M.storage(t.bias), t.hostbias)
    copyto!(M.storage(t.table), t.hosttable)
    return t
end

"What the device wrote in the order of the cells, back in the order of the dataset."
function unpermute(t::TwoLevelAssigner, buffer, width::Integer)
    there = reshape(Array(M.storage(buffer)), width, :)
    here = Matrix{eltype(there)}(undef, width, t.n)
    @threads for position in eachindex(t.order)
        @inbounds begin
            sample = t.order[position]
            sample == 0 && continue
            for u in 1:width
                here[u, sample] = there[u, position]
            end
        end
    end
    return here
end

function pass!(t::TwoLevelAssigner, centers::AbstractMatrix{Float32})
    upload!(t, centers)
    M.run!(t.plan)
    M.waitidle(t.dev)
    return t
end

lists!(t::TwoLevelAssigner, centers::AbstractMatrix{Float32}) = unpermute(pass!(t, centers), t.ids, TOP)

function nearest!(t::TwoLevelAssigner, centers::AbstractMatrix{Float32})
    pass!(t, centers)
    return Nearest(unpermute(t, t.ids, TOP), unpermute(t, t.values, TOP))
end

assign!(t::TwoLevelAssigner, centers::AbstractMatrix{Float32}) = vec(unpermute(pass!(t, centers), t.first, 1))

"""
    consider!(best, at, points, i, centers, candidates)

The centers `candidates` names, for sample `i`, into the sorted `best` distances
and the centers `at` that have them, skipping one that is there already.
"""
@inline function consider!(best::Vector{Float32}, at::Vector{Int32}, points::AbstractMatrix{Float32},
                           i::Integer, centers::Matrix{Float32}, candidates::AbstractVector{Int32},
                           visited::Union{Nothing,BitVector} = nothing,
                           touched::Union{Nothing,Vector{Int32}} = nothing)
    k = size(centers, 2)
    last = length(best)
    @inbounds for j in candidates
        j > k && continue
        if visited === nothing
            seen = false
            for w in 1:last
                seen |= at[w] == j
            end
            seen && continue
        else
            visited[j] && continue
            visited[j] = true
            push!(touched, j)
        end
        v = 0f0
        @simd for f in axes(centers, 1)
            v += abs2(points[f, i] - centers[f, j])
        end
        v < best[last] || continue
        place = last
        while place > 1 && best[place-1] > v
            best[place] = best[place-1]
            at[place] = at[place-1]
            place -= 1
        end
        best[place] = v
        at[place] = j
    end
    return nothing
end

"""
    merge(ds, centers, old, new) -> Matrix{Int32}

For every sample, the `TOP` nearest of the centers either of its two lists
names, nearest first, by the distance to `centers` on the host.
"""
function merge(ds::Dataset{<:AbstractMatrix}, centers::Matrix{Float32}, old::Matrix{Int32}, new::Matrix{Int32})
    none = Int32(size(centers, 2) + 1)
    out = similar(old)
    @threads for thread in 1:nthreads()
        best = Vector{Float32}(undef, TOP)
        at = Vector{Int32}(undef, TOP)
        @inbounds for i in thread:nthreads():size(old, 2)
            fill!(best, Inf32)
            fill!(at, none)
            consider!(best, at, ds.points, i, centers, view(old, :, i))
            consider!(best, at, ds.points, i, centers, view(new, :, i))
            for u in 1:TOP
                out[u, i] = at[u]
            end
        end
    end
    return out
end

"""
    tiledcentergraph(dev, centers; cells, probes, seed, selection_parts, resident, report) -> Matrix{Int32}

Compute center neighbors from nearby cells, with a single device plan and
enough storage for one cell's candidates. The resident two-level assigner
duplicates candidate centers across cells, which is too large at millions of
centers. The resident path gathers each cell's table from shared coordinates,
then reuses it for all query batches in the cell.
The query tiles have few rows, so the nearest-center scan is split into
ranges of roughly 512 center columns by default.
"""
function tiledcentergraph(dev, centers::Matrix{Float32}; cells::Integer = round(Int, 2 * sqrt(size(centers, 2))),
                          probes::Integer = 32, seed::Integer = 0,
                          selection_parts::Union{Nothing,Integer} = nothing,
                          resident::Bool = KI.supports_float64(dev), report = Returns(nothing))
    d, k = size(centers)
    cells = min(cells, k)
    probes = min(probes, cells)
    cellcenters, groups = cellpartition(dev, centers, cells, seed)
    near = cellneighbors(cellcenters, probes)
    width = min(k, ceil(Int, 1.5 * probes * k / cells))
    rows = clamp(nextpow(2, cld(k, cells)), M.SGEMM_BM, 1024)
    padded = cld(width, M.SGEMM_BN) * M.SGEMM_BN
    parts = something(selection_parts, clamp(cld(padded, 512), 1, 128))
    resident && return residentcentergraph(dev, centers, groups, near, rows, width, padded, parts, report)
    a = Assigner(dev, zeros(Float32, d, rows), width;
                 scratch = 4 * rows * padded, selection_parts = parts)
    try
        queries = zeros(Float32, rows, a.chunks.dp)
        points = M.storage(only(a.chunks.buffers))
        localids = Matrix{Int32}(undef, TOP, rows)
        lookup = Vector{Int32}(undef, width)
        graph = Matrix{Int32}(undef, TOP, k)
        for c in 1:cells
            indices = members(groups, c)
            if !isempty(indices)
                fill!(a.hostbias, floatmax(Float32))
                used = 0
                @inbounds for cell in view(near, :, c)
                    for j in members(groups, cell)
                        used == width && break
                        used += 1
                        lookup[used] = j
                        norm = 0.0
                        for f in 1:d
                            x = centers[f, j]
                            a.hostcenters[f, used] = x
                            norm += abs2(Float64(x))
                        end
                        a.hostbias[used] = norm
                    end
                    used == width && break
                end
                copyto!(M.storage(a.centers), a.hostcenters)
                copyto!(M.storage(a.bias), a.hostbias)
                for lo in 1:rows:length(indices)
                    n = min(rows, length(indices) - lo + 1)
                    @inbounds for i in 1:n, f in 1:d
                        queries[i, f] = centers[f, indices[lo+i-1]]
                    end
                    copyto!(points, queries)
                    M.run!(a.plan)
                    M.waitidle(dev)
                    copyto!(localids, 1, M.storage(a.ids), 1, TOP * n)
                    @inbounds for i in 1:n, j in 1:TOP
                        column = localids[j, i]
                        graph[j, indices[lo+i-1]] = column <= used ? lookup[column] : Int32(k + 1)
                    end
                end
            end
            report(c, cells)
        end
        return graph
    finally
        close(a)
    end
end

"""
    centergraph(dev, centers) -> Matrix{Int32}

For each center, itself and the `TOP - 1` centers nearest to it, as a column:
the exact pass of the device with the centers as the samples, which is `k^2 d`
and small next to anything that involves the dataset, or the two-level pass
where even that is too much. Two independent cell layouts and two graph
updates recover neighbors missed by either layout.
"""
function centergraph(dev, centers::Matrix{Float32}; exact::Bool = size(centers, 2) <= 250_000,
                     resident::Bool = KI.supports_float64(dev), device_finish::Bool=resident,
                     report = Returns(nothing))
    if !exact
        first = tiledcentergraph(dev, centers; seed = 0, resident, report = (done, total) -> report(done, 2 * total))
        second = tiledcentergraph(dev, centers; seed = 1, resident,
                                  report = (done, total) -> report(total + done, 2 * total))
        device_finish && cansearchondevice(dev) && return finishcentergraph(dev,centers,first,second)
        points = Dataset("centers", centers, Float64[], 0.0)
        graph = merge(points, centers, first, second)
        for _ in 1:2
            graph = expand(points, centers, graph, graph)
        end
        return graph
    end
    k = size(centers, 2)
    parts = resident && k >= 8192 ? clamp(cld(k, 512), 1, 128) : 1
    among = Assigner(dev, centers, k; selection_parts = parts)
    try
        graph = lists!(among, centers)
        report(k, k)
        return graph
    finally
        close(among)
    end
end

"""
    expand(ds, centers, ids, graph; wide, steps) -> Matrix{Int32}

New lists from the ones at hand and the centers' own neighbours: for every
sample, the `TOP` nearest among the centers its list names and the centers
`graph` lists next to each of those, by the distance on the host. A sample
looks where it already is, which is where its nearest centers are once its list
is roughly right, and where a center that was just split off turns up, next to
the one it came from. `wide` also looks at the neighbours of those neighbours,
`TOP` times the work, for lists that are not roughly right yet. Each extra
step follows only the graph edges of the best candidates found so far.
"""
function expand(ds::Dataset{<:AbstractMatrix}, centers::Matrix{Float32}, ids::Matrix{Int32},
                graph::Matrix{Int32}; wide::Bool = false, steps::Integer = 1,
                out::Matrix{Int32} = similar(ids),
                offspring::Union{Nothing,Vector{Int32}} = nothing,
                labels::Union{Nothing,Vector{Int32}} = nothing,
                report = Returns(nothing), window::Integer = 1 << 20)
    k = size(centers, 2)
    none = Int32(k + 1)
    n = size(ids, 2)
    workers = map(1:nthreads()) do _
        (Vector{Float32}(undef, TOP), Vector{Int32}(undef, TOP), falses(k), Int32[], Vector{Int32}(undef, TOP))
    end
    for first in 1:window:n
        count = min(window, n - first + 1)
        @threads for thread in eachindex(workers)
            best, at, visited, touched, frontier = workers[thread]
            lo = first + fld((thread - 1) * count, length(workers))
            hi = first + fld(thread * count, length(workers)) - 1
            @inbounds for i in lo:hi
                fill!(best, Inf32)
                fill!(at, none)
                consider!(best, at, ds.points, i, centers, view(ids, :, i), visited, touched)
                if offspring !== nothing
                    parent = labels[i]
                    child = offspring[parent]
                    consider!(best, at, ds.points, i, centers, parent:parent, visited, touched)
                    child > 0 && consider!(best, at, ds.points, i, centers, child:child, visited, touched)
                end
                for u in axes(ids, 1)
                    j = ids[u, i]
                    j > k && continue
                    if offspring !== nothing
                        child = offspring[j]
                        child > 0 && consider!(best, at, ds.points, i, centers, child:child, visited, touched)
                    end
                    consider!(best, at, ds.points, i, centers, view(graph, :, j), visited, touched)
                    wide || continue
                    for w in axes(graph, 1)
                        near = graph[w, j]
                        near <= k && consider!(best, at, ds.points, i, centers, view(graph, :, near), visited, touched)
                    end
                end
                for _ in 2:steps
                    copyto!(frontier, at)
                    for j in frontier
                        j <= k && consider!(best, at, ds.points, i, centers, view(graph, :, j), visited, touched)
                    end
                    at == frontier && break
                end
                for u in 1:TOP
                    out[u, i] = at[u]
                end
                for j in touched
                    visited[j] = false
                end
                empty!(touched)
            end
        end
        report(first + count - 1, n)
    end
    return out
end

renewswap(a::Lister, ds, centers, ids, labels, offspring) = renew(a, ds, centers, ids)

renew(t::TwoLevelAssigner, ds::Dataset, centers::AbstractMatrix{Float32}, ids::Matrix{Int32}) =
    expand(ds, centers, ids, centergraph(t.dev, centers))
