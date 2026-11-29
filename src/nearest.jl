"Centers the distance pass keeps for each sample, nearest first."
const TOP = 8

"Scan a range in order, keeping the smallest values in sorted registers."
function topscan(lo, hi, value, id; distinct = false, initial = :o)
    last = Symbol(:b_, TOP)
    lastat = Symbol(:a_, TOP)
    unique = distinct ? quote
        Base.Cartesian.@nexprs $TOP t -> (seen |= a_t == key)
    end : nothing
    return quote
        Base.Cartesian.@nexprs $TOP t -> (b_t = floatmax(Float32); a_t = $initial)
        j = $lo
        while j <= $hi
            v = $value
            if v < $last
                key = $id
                seen = false
                $unique
                if !seen
                    $last = v
                    $lastat = key
                    Base.Cartesian.@nexprs $(TOP - 1) s -> begin
                        if b_{$TOP + 1 - s} < b_{$TOP - s}
                            (b_{$TOP + 1 - s}, b_{$TOP - s}) = (b_{$TOP - s}, b_{$TOP + 1 - s})
                            (a_{$TOP + 1 - s}, a_{$TOP - s}) = (a_{$TOP - s}, a_{$TOP + 1 - s})
                        end
                    end
                end
            end
            j += o
        end
    end
end

"""
One thread a sample scans its row of `scores`. `biasat(j)` is where column
`j`'s bias is and `idof(a)` the center a column stands for.
"""
function topbody(biasat, idof)
    scan = topscan(:o, :kp, :(muladd(-2f0, scores[i + (j - o) * rows], bias[$(biasat(:j))])), :j)
    return quote
        i = KI.get_global_id().x % Int32
        i <= rows || return
        o = Int32(1)
        @inbounds begin
            $scan
            base = (offset + i - o) * Int32($TOP)
            Base.Cartesian.@nexprs $TOP t -> (ids[base + Int32(t)] = $(idof(:a_t)); values[base + Int32(t)] = b_t)
            first[offset + i] = $(idof(:a_1))
        end
        return
    end
end

@eval begin
    """
        nearest!(ids, values, first, scores, bias, rows, kp, offset)

    For each of the `rows` samples of a chunk, the `TOP` centers with the lowest
    `bias[j] - 2 scores[i, j]`, lowest first, which orders the centers as the
    squared distance does when `scores` holds the inner products of samples and
    centers and `bias` the squared norms of the centers. One thread a sample; the
    threads of a wave read one column of `scores` side by side, and a value only
    enters the sorted registers when it beats the last of them. Results go to
    column `offset + i` of `ids` and `values`, and the nearest alone to `first`,
    for a pass that wants nothing else back.
    """
    function nearest!(ids, values, first, scores, bias, rows::Int32, kp::Int32, offset::Int32)
        $(topbody(j -> j, a -> a))
    end

    """
        nearestof!(ids, values, first, scores, bias, table, rows, kp, offset, slot)

    [`nearest!`](@ref) against a chosen few of the centers: column `j` of
    `scores` is the center `table[slot + j]`, with its bias at `bias[slot + j]`,
    and it is that center the results name.
    """
    function nearestof!(ids, values, first, scores, bias, table,
                        rows::Int32, kp::Int32, offset::Int32, slot::Int32)
        $(topbody(j -> :(slot + $j), a -> :(table[slot + $a])))
    end

    "Scan one contiguous range of centers for one sample."
    function partialnearest!(ids, values, scores, bias, rows::Int32, kp::Int32,
                             width::Int32, count::Int32)
        thread = KI.get_global_id().x % Int32
        thread <= count || return
        o = Int32(1)
        part, row = divrem(thread - o, rows)
        i = row + o
        lo = part * width + o
        hi = min(kp, lo + width - o)
        @inbounds begin
            $(topscan(:lo, :hi, :(muladd(-2f0, scores[i + (j - o) * rows], bias[j])), :j))
            base = (thread - o) * Int32($TOP)
            Base.Cartesian.@nexprs $TOP t -> (ids[base + Int32(t)] = a_t; values[base + Int32(t)] = b_t)
        end
        return
    end

    "Scan the partial lists in center-range order, preserving the serial tie order."
    function mergenearest!(ids, values, first, partialids, partialvalues,
                           rows::Int32, parts::Int32, offset::Int32)
        i = KI.get_global_id().x % Int32
        i <= rows || return
        o = Int32(1)
        stride = Int32($TOP)
        start = (i - o) * stride
        stop = parts * stride
        at(j) = start + ((j - o) ÷ stride) * rows * stride + (j - o) % stride + o
        @inbounds begin
            $(topscan(:o, :stop, :(partialvalues[at(j)]), :(partialids[at(j)])))
            base = (offset + i - o) * stride
            Base.Cartesian.@nexprs $TOP t -> (ids[base + Int32(t)] = a_t; values[base + Int32(t)] = b_t)
            first[offset + i] = a_1
        end
        return
    end
end

"""
The `TOP` nearest centers of every sample, nearest first, as the columns of
`ids`, and `|c|^2 - 2 x.c` for each of them in `values`: add the sample's own
squared norm for the squared distance. `first`, `second`, `value1` and `value2`
are the first two rows.
"""
struct Nearest
    ids::Matrix{Int32}
    values::Matrix{Float32}
    first::Vector{Int32}
    second::Vector{Int32}
    value1::Vector{Float32}
    value2::Vector{Float32}
end

Nearest(ids::Matrix{Int32}, values::Matrix{Float32}) =
    Nearest(ids, values, ids[1, :], ids[2, :], values[1, :], values[2, :])

"""
What answers, for a set of centers, which of them are nearest to each sample of
a dataset: [`nearest!`](@ref) (lists and values), [`lists!`](@ref) (lists) and
[`assign!`](@ref) (the nearest alone), with fields `n` and `k`.
[`Assigner`](@ref) asks the device, [`TreeAssigner`](@ref) a k-d tree.
"""
abstract type Lister end

"""
    renew(a, ds, centers, ids) -> Matrix{Int32}

New lists for `centers`, given the ones at hand. An exact pass has no use for
the old ones; an approximate one keeps what they had found.
"""
renew(a::Lister, ds, centers::AbstractMatrix{Float32}, ids::Matrix{Int32}) = lists!(a, centers)

"""
    Chunks(dev, rows, dp, count, write!; bytes) -> Chunks

Samples on the device in `count` chunks of `rows` samples by `dp` features, a
sample a row, as many chunks to a buffer as fit in `bytes`. `write!(host, c)`
writes chunk `c` into a `rows x dp` matrix. Few buffers, because a plan lists
every buffer it touches and one a chunk is twenty thousand of them for twenty
million samples; [`chunk`](@ref) is the view a pass reads.
"""
struct Chunks{B}
    buffers::Vector{B}
    rows::Int
    dp::Int
    per::Int
    count::Int
end

function Chunks(dev, rows::Integer, dp::Integer, count::Integer, write!; bytes::Integer = 1 << 30)
    per = max(1, bytes ÷ (4 * rows * dp))
    host = Matrix{Float32}(undef, rows, dp * per)
    buffers = map(1:per:count) do first
        here = min(per, count - first + 1)
        for c in 1:here
            write!(view(host, :, (c-1)*dp+1:c*dp), first + c - 1)
        end
        M.Buffer(dev, here == per ? host : host[:, 1:dp*here])
    end
    return Chunks(buffers, Int(rows), Int(dp), per, Int(count))
end

"Chunk `c` as the `rows x dp` matrix a GEMM reads."
chunk(ch::Chunks, c::Integer) =
    M.viewof(ch.buffers[(c-1)÷ch.per+1], (ch.rows, ch.dp); offset = ((c - 1) % ch.per) * ch.rows * ch.dp)

Base.length(ch::Chunks) = ch.count
Base.close(ch::Chunks) = foreach(M.free!, ch.buffers)

"""
    Assigner(dev, ds, k; scratch = 1 << 30, selection_parts = 1) -> Assigner

The distance pass of `ds` against `k` centers on `dev`, as one recorded plan:
the dataset lives on the device in chunks of `rows` samples, and each chunk is a
GEMM against the centers into a scratch matrix of at most `scratch` bytes
followed by the [`nearest!`](@ref) kernel over it. [`nearest!`](@ref) uploads centers,
replays the plan and reads the lists; [`assign!`](@ref) reads only the nearest.

Features and centers are padded with zeros to the GEMM's block, and a padding
center gets the largest bias, so it is never the nearest.
`selection_parts` splits the scan across independent ranges of the centers
when a tile has too few sample rows to occupy the GPU.
"""
struct Assigner{D,B,S,L,W,V,P} <: Lister
    dev::D
    n::Int
    k::Int
    rows::Int
    chunks::Chunks{B}
    centers::B
    bias::V
    scores::S
    ids::L
    values::W
    first::L
    plan::P
    hostcenters::Matrix{Float32}
    hostbias::Vector{Float32}
end

Assigner(dev, ds::Dataset{<:AbstractMatrix}, k::Integer; kwargs...) =
    Assigner(dev, ds.points, k; kwargs...)

function selectionscratch(g, rows, kp, selection_parts)
    width = cld(kp, selection_parts)
    parts = cld(kp, width)
    entries = TOP * rows * parts
    ids = parts > 1 ? M.Transient.Buffer(g, Int32, entries) : nothing
    values = parts > 1 ? M.Transient.Buffer(g, Float32, entries) : nothing
    return (; width, parts, ids, values)
end

function selecttile!(g, ids, values, first, scores, bias, rows, kp, offset, scratch; suffix = "")
    if scratch.parts == 1
        M.dispatch!(g, nearest!, (ids, values, first, scores, bias, Int32(rows), Int32(kp), Int32(offset)),
                    rows; name = "nearest$suffix")
    else
        count = rows * scratch.parts
        M.dispatch!(g, partialnearest!, (scratch.ids, scratch.values, scores, bias, Int32(rows),
                                         Int32(kp), Int32(scratch.width), Int32(count)),
                    count; name = "partialnearest$suffix")
        M.dispatch!(g, mergenearest!, (ids, values, first, scratch.ids, scratch.values, Int32(rows),
                                       Int32(scratch.parts), Int32(offset)), rows; name = "mergenearest$suffix")
    end
    return nothing
end

function Assigner(dev, points::AbstractMatrix{Float32}, k::Integer;
                  scratch::Integer = 1 << 30, selection_parts::Integer = 1,
                  profile::Bool = false)
    selection_parts >= 1 || throw(ArgumentError("selection_parts must be positive"))
    d, n = size(points)
    dp = cld(d, M.SGEMM_BK) * M.SGEMM_BK
    kp = cld(k, M.SGEMM_BN) * M.SGEMM_BN
    # The largest power of two of rows whose scores fit the scratch, a multiple
    # of the GEMM's row block and no more than the dataset needs.
    maxrows = max(M.SGEMM_BM, nextpow(2, n))
    rows = clamp(prevpow(2, scratch ÷ (4 * kp)), M.SGEMM_BM, maxrows)
    nchunks = cld(n, rows)
    chunks = Chunks(dev, rows, dp, nchunks, (host, c) -> begin
        fill!(host, 0f0)
        lo = (c - 1) * rows
        count = min(rows, n - lo)
        permutedims!(view(host, 1:count, 1:d), view(points, :, lo+1:lo+count), (2, 1))
    end)
    centers = M.Buffer(dev, Float32, (dp, kp))
    bias = M.Buffer(dev, Float32, (kp,))
    scores = M.Buffer(dev, Float32, (rows, kp))
    total = nchunks * rows
    ids = M.Buffer(dev, Int32, (TOP * total,))
    values = M.Buffer(dev, Float32, (TOP * total,))
    first = M.Buffer(dev, Int32, (total,))
    g = M.Graph(dev)
    selection = selectionscratch(g, rows, kp, selection_parts)
    for c in 1:nchunks
        M.scalar_gemm_dispatch!(g, scores, chunk(chunks, c), centers, rows, kp, dp, 1f0, 0f0;
                                name = "scores$c")
        selecttile!(g, ids, values, first, scores, bias, rows, kp, (c - 1) * rows, selection; suffix = string(c))
    end
    plan = M.Plan(g; profile)
    M.record!(plan)
    return Assigner(dev, n, Int(k), rows, chunks, centers, bias, scores, ids, values, first, plan,
                    zeros(Float32, dp, kp), fill(floatmax(Float32), kp))
end

function Base.close(a::Assigner)
    M.free!(a.plan)
    close(a.chunks)
    foreach(M.free!, (a.centers, a.bias, a.scores, a.ids, a.values, a.first))
    return nothing
end

"""
    nearest!(a, centers) -> Nearest

The `TOP` nearest of the columns of `centers` for every sample of `a`'s dataset.
"""
function nearest!(a::Assigner, centers::AbstractMatrix{Float32})
    upload!(a, centers)
    M.run!(a.plan)
    M.waitidle(a.dev)
    take(buffer) = reshape(resize!(Array(M.storage(buffer)), TOP * a.n), TOP, a.n)
    return Nearest(take(a.ids), take(a.values))
end

"""
    lists!(a, centers) -> Matrix{Int32}

The `TOP` nearest of the columns of `centers` for every sample, as the columns
of the result: [`nearest!`](@ref) without the values, which are half of what it
reads back.
"""
function lists!(a::Assigner, centers::AbstractMatrix{Float32})
    upload!(a, centers)
    M.run!(a.plan)
    M.waitidle(a.dev)
    return reshape(resize!(Array(M.storage(a.ids)), TOP * a.n), TOP, a.n)
end

"""
    assign!(a, centers) -> Vector{Int32}

The nearest of the columns of `centers` for every sample: the same pass as
[`nearest!`](@ref), reading back four bytes a sample instead of sixty-four.
"""
function assign!(a::Assigner, centers::AbstractMatrix{Float32})
    upload!(a, centers)
    M.run!(a.plan)
    M.waitidle(a.dev)
    return resize!(Array(M.storage(a.first)), a.n)
end

"The columns of `centers` and their squared norms onto `a`'s device."
function upload!(a::Assigner, centers::AbstractMatrix{Float32})
    d, k = size(centers)
    k == a.k || throw(DimensionMismatch("$k centers for an assigner of $(a.k)"))
    @inbounds for j in 1:k
        acc = 0.0
        for f in 1:d
            c = centers[f, j]
            a.hostcenters[f, j] = c
            acc += abs2(Float64(c))
        end
        a.hostbias[j] = acc
    end
    copyto!(M.storage(a.centers), a.hostcenters)
    copyto!(M.storage(a.bias), a.hostbias)
    return a
end
