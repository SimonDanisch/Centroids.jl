"""
Samples with few nonzero features each, one after the other: sample `i` has the
features `index[ptr[i]+1 : ptr[i+1]]`, numbered from one, with the values at the
same places of `value`. The layout of a CSR matrix, which is how the challenge
stores its sparse datasets.
"""
struct SparseSamples
    features::Int
    ptr::Vector{Int}
    index::Vector{Int32}
    value::Vector{Float32}
end

Base.size(p::SparseSamples) = (p.features, length(p.ptr) - 1)
Base.size(p::SparseSamples, dim::Integer) = size(p)[dim]

"The places of sample `i` in `index` and `value`."
Base.@propagate_inbounds nonzeros(p::SparseSamples, i::Integer) = p.ptr[i]+1:p.ptr[i+1]

"""
    Dataset(name; dir, keep_norms=true) -> Dataset
    Dataset(name, points) -> Dataset

Wrap a `d × n` matrix of finite `Float32` values with samples in columns, or
load a dataset prepared by `inertia-download`. The challenge loader maps
dense data from disk and uses [`SparseSamples`](@ref) for sparse datasets.
Keep the input matrix unchanged while the dataset is in use.

`norms` holds the squared norm of each sample and `sqnorm` their sum.
Dense datasets loaded for [`grow`](@ref) may omit the per-sample vector with
`keep_norms=false`.
"""
struct Dataset{P}
    name::String
    points::P
    norms::Vector{Float64}
    sqnorm::Float64
    source::Union{Nothing,String}
end

Dataset(name, points, norms, sqnorm) = Dataset(String(name), points, norms, Float64(sqnorm), nothing)

function Dataset(name::AbstractString, points::Union{Matrix{Float32},SparseSamples})
    all(>(0), size(points)) || throw(ArgumentError("a dataset needs samples and features"))
    norms = sqnorms(points)
    total = sum(norms)
    isfinite(total) || throw(ArgumentError("dataset samples must be finite"))
    return Dataset(String(name), points, norms, total)
end

function Dataset(name::AbstractString;
                 dir::AbstractString = joinpath(homedir(), ".cache", "the-inertia-challenge"),
                 keep_norms::Bool = true, progress = Returns(nothing))
    points = challenge_points(name, dir)
    (keep_norms || points isa SparseSamples) && return Dataset(name, points)
    total = 0.0
    window = 1 << 20
    n = size(points, 2)
    all(>(0), size(points)) || throw(ArgumentError("a dataset needs samples and features"))
    for first in 1:window:n
        last = min(first + window - 1, n)
        total += sum(sqnorms(view(points, :, first:last)))
        progress(last, n)
    end
    isfinite(total) || throw(ArgumentError("dataset samples must be finite"))
    return Dataset(String(name), points, Float64[], total, challenge_file(name, dir))
end

challenge_file(name, dir) = joinpath(dir, (occursin(r"^deep_\d+M$", name) ? "deep" : name) * ".f32")

function challenge_points(name, dir)
    # The DEEP datasets are the first rows of one file, the count in the name.
    deep = match(r"^deep_(\d+)M$", name)
    stem = deep === nothing ? name : "deep"
    meta = read(joinpath(dir, "$stem.json"), String)
    stored = parse(Int, match(r"\"n_samples\":\s*(\d+)", meta).captures[1])
    n = deep === nothing ? stored : 1_000_000 * parse(Int, deep.captures[1])
    n <= stored || throw(ArgumentError("$name wants $n samples and $stem.f32 holds $stored"))
    d = parse(Int, match(r"\"n_features\":\s*(\d+)", meta).captures[1])
    dense = challenge_file(name, dir)
    if isfile(dense)
        return Mmap.mmap(dense, Matrix{Float32}, (d, n))
    end
    ptr = Vector{Int}(reinterpret(Int64, read(joinpath(dir, "$stem.indptr.i64"))))
    index = Vector{Int32}(reinterpret(Int32, read(joinpath(dir, "$stem.indices.i32")))) .+ Int32(1)
    value = Vector{Float32}(reinterpret(Float32, read(joinpath(dir, "$stem.data.f32"))))
    return SparseSamples(d, ptr, index, value)
end

"For files larger than RAM, read aligned windows without populating the page cache."
function withpointreader(f, ds::Dataset, rows::Integer)
    path = ds.source
    if !Sys.islinux() || path === nothing || sizeof(ds.points) <= Sys.total_memory()
        return f(nothing)
    end
    # Linux O_DIRECT | O_CLOEXEC. Unaligned tails use the original mapping.
    fd = ccall(:open, Cint, (Cstring, Cint), path, Cint(0o40000 | 0o2000000))
    fd < 0 && return f(nothing)
    try
        buffer = Mmap.mmap(Vector{Float32}, size(ds.points, 1)*rows; shared = false)
        return f((; fd, buffer))
    finally
        ccall(:close, Cint, (Cint,), fd)
    end
end

function pointwindow(ds::Dataset, first::Integer, count::Integer, reader)
    d = size(ds.points, 1)
    offset = d*(first-1)
    items = d*count
    bytes = sizeof(Float32)*items
    start = sizeof(Float32)*offset
    if reader !== nothing && start % 4096 == 0 && bytes % 4096 == 0
        buffer = reader.buffer
        done = 0
        GC.@preserve buffer while done < bytes
            ptr = Ptr{UInt8}(pointer(buffer)) + done
            got = ccall(:pread, Cssize_t, (Cint, Ptr{UInt8}, Csize_t, Int64),
                        reader.fd, ptr, bytes-done, start+done)
            if got < 0
                Libc.errno() == Libc.EINTR && continue
                Libc.errno() == Libc.EINVAL && break
                Base.systemerror("reading dataset window", true)
            end
            got > 0 || throw(EOFError())
            done += got
        end
        done == bytes && return buffer,1
    end
    return ds.points,offset+1
end

function prefetch_windows(f, load, items, slots)
    isempty(items) && return
    @sync begin
        prepare(i) = Threads.@spawn load(items[i],slots[mod1(i,length(slots))])
        pending = prepare(1)
        for i in eachindex(items)
            value = fetch(pending)
            i < length(items) && (pending = prepare(i+1))
            f(i,items[i],value)
        end
    end
    return
end

function eachpointwindow(f, ds, rows, starts, reader, alternate; streamed=true)
    n = samples(ds)
    count(lo) = min(rows,n-lo+1)
    if alternate === nothing
        for (batch,lo) in enumerate(starts)
            source, offset = streamed ? pointwindow(ds,lo,count(lo),reader) : (nothing,1)
            f(batch,lo,count(lo),source,offset)
        end
        return
    end
    load(lo,input) = pointwindow(ds,lo,count(lo),input)
    prefetch_windows(load,starts,(reader,alternate)) do batch,lo,window
        f(batch,lo,count(lo),window...)
    end
    return
end

alternate_reader(reader) = (;reader.fd,buffer=Mmap.mmap(Vector{Float32},length(reader.buffer);shared=false))

function loadpoints!(destination, ds::Dataset, first::Integer, count::Integer, reader)
    source, offset = pointwindow(ds,first,count,reader)
    return copyto!(destination,1,source,offset,features(ds)*count)
end

function scratch_matrix(io, ::Type{T}, dims::Tuple{Int,Int}) where {T}
    if Sys.islinux() && all(>(0),dims)
        bytes = Int64(widemul(dims...)*sizeof(T))
        # Allocate before scattering rows so later sequential reads do not
        # have to follow extents laid out in input order.
        allocated = ccall(:fallocate,Cint,(Cint,Cint,Int64,Int64),fd(io),0,0,bytes)
        if allocated != 0
            err = Base.Libc.errno()
            err in (-Base.UV_ENOTSUP,-Base.UV_ENOSYS,-Base.UV_EINVAL) ||
                throw(SystemError("allocate sample scratch file",err))
        end
    end
    return Mmap.mmap(io,Matrix{T},dims)
end

function device_matrix(dev, values::Matrix{T}) where {T}
    buffer = M.Buffer(dev,T,size(values))
    try
        copyto!(M.storage(buffer),1,values,1,length(values))
    catch
        M.free!(buffer)
        rethrow()
    end
    return buffer
end

device_matrix(dev, values::AbstractMatrix) = M.Buffer(dev,values)

Base.show(io::IO, ds::Dataset) =
    print(io, "Dataset(", ds.name, ", ", samples(ds), " x ", features(ds),
          ds.points isa SparseSamples ? ", sparse)" : ")")

samples(ds::Dataset) = size(ds.points, 2)
features(ds::Dataset) = size(ds.points, 1)
