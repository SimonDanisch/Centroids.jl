canwarmondevice(dev) = false
is_vulkan_device(dev) = false

@static if isdefined(M, :atomicfloatadd)
    const native_float_atomic_add = M.atomicfloatadd
else
    native_float_atomic_add(dev) = true
end

@static if isdefined(M, :LavaDevice)
    is_vulkan_device(::M.LavaDevice) = true

    @static if !isdefined(M, :atomicfloatadd)
        # Older Mantle versions enable this feature when the physical device advertises it.
        function native_float_atomic_add(dev::M.LavaDevice)
            physical = dev.physical_device
            M.has_extension(physical, "VK_EXT_shader_atomic_float") || return false
            features = M.supportedfeatures(physical, M.VK.PhysicalDeviceShaderAtomicFloatFeaturesEXT)
            return features.shader_buffer_float_32_atomic_add
        end
    end

    function canwarmondevice(dev::M.LavaDevice)
        cansearchondevice(dev) && Float64 in KI.sub_group_reduce_add_types(dev) || return false
        features = M.devicefeatures(dev.physical_device, M.VK.PhysicalDeviceVulkan12Features,
                                    (:shader_buffer_int_64_atomics,))
        return features.shader_buffer_int_64_atomics
    end
end

function clear_warm_sums!(sums, counts, total, entries::Int32, k::Int32, threads::Int32,
                          cluster_norms = nothing, fixed_sums = nothing)
    start = graphindex()
    start <= threads || return
    @inbounds begin
        total !== nothing && start == 1 && (total[1] = Int64(0))
        for i in start:threads:entries
            sums[i] = Int64(0)
            fixed_sums === nothing || (fixed_sums[i] = Int64(0))
        end
        for i in start:threads:k
            counts[i] = Int32(0)
            cluster_norms === nothing || (cluster_norms[i] = Int64(0))
        end
    end
    return
end

function accumulate_warm_sums!(sums, counts, norms, points, labels, valid, d::Int32, lanes::Int32,
                               side_sums = nothing, side_counts = nothing, side_labels = nothing,
                               cluster_norms = nothing, label_start = nothing,
                               ::Val{fixed}=Val(false)) where {fixed}
    i = KI.get_group_id().x % Int32
    localid = KI.get_local_id().x % Int32
    o = Int32(1)
    @inbounds begin
        i <= valid[1] || return
        row = label_start === nothing ? i : label_start[1]+(i-o)
        j = labels[row]
        p = (i-o)*d
        c = (j-o)*d
        other = side_labels === nothing ? o : side_labels[i]
        side = (other-o)*d
        squared = 0.0
        for f in localid:lanes:d
            value = Float64(points[p+f])
            if fixed
                amount = isfinite(value) ? unsafe_trunc(Int64,value*0x1p24) : Int64(0)
                M.Atomix.@atomic :monotonic sums[c+f] += amount
            else
                add_float_bits!(sums, c+f, value)
            end
            side_sums === nothing || add_float_bits!(side_sums,side+f,value)
            squared += abs2(value)
        end
        norm = KI.sub_group_reduce_add(squared)
        if localid == o
            norms[i] = norm
            M.Atomix.@atomic :monotonic counts[j] += o
            cluster_norms === nothing || add_float_bits!(cluster_norms,j,norm)
            if side_counts !== nothing
                M.Atomix.@atomic :monotonic side_counts[other] += o
            end
        end
    end
    return
end

function warm_norm_totals!(total, norms, valid, span::Int32)
    i = graphindex()
    o = Int32(1)
    first = (i-o)*span+o
    @inbounds begin
        first <= valid[1] || return
        last = min(first+span-o, valid[1])
        value = 0.0
        for j in first:last
            value += norms[j]
        end
        add_float_bits!(total, o, value)
    end
    return
end

"""
Compute the sample norm and saved cluster sums together, in one streamed
Float64 pass. Integer compare-and-swap preserves all the input's Float32
values through the GPU accumulation. Addition order may differ from the host.
An optional `(labels, k)` pair collects a second assignment during that pass.
When provided, `cluster_errors` receives each primary cluster's inertia.
"""
function device_warm_dataset(dev, name, points::Matrix{Float32}, labels, k, secondary = nothing;
                             source = nothing, window = 32_768, progress = Returns(nothing),
                             cluster_errors::Union{Nothing,Vector{Float64}} = nothing,
                             workspace::Union{Nothing,AbstractString} = nothing)
    if !canwarmondevice(dev)
        cluster_errors === nothing || throw(ArgumentError("per-cluster errors require device accumulation"))
        ds, sums = warm_dataset(name, points, labels, k; source, progress)
        secondary === nothing && return ds,sums
        _, other = warm_dataset(name, points, secondary...; source)
        return ds,sums,other
    end
    ds = Dataset(String(name), points, Float64[], 0.0, source)
    d, n = size(points)
    length(labels) == n || throw(DimensionMismatch("expected $n saved labels"))
    all(in(1:k), labels) || throw(ArgumentError("saved labels are outside the cluster table"))
    cluster_errors === nothing || length(cluster_errors) == k ||
        throw(DimensionMismatch("expected $k primary cluster errors"))
    if secondary !== nothing
        other_labels, other_k = secondary
        length(other_labels) == n || throw(DimensionMismatch("expected $n secondary labels"))
        all(in(1:other_k),other_labels) || throw(ArgumentError("secondary labels are outside the cluster table"))
    end
    rows = min(window, n)
    rows > 0 || throw(ArgumentError("a warm-start window must contain samples"))
    lanes = KI.sub_group_size(dev)
    sums = M.Buffer(dev, Int64, (d,k))
    counts = M.Buffer(dev, Int32, (k,))
    total = M.Buffer(dev, Int64, (1,))
    buffers = M.Resource[sums, counts, total]
    plans = M.Plan[]
    try
        cluster_norms = cluster_errors === nothing ? nothing : M.Buffer(dev,Int64,(k,))
        cluster_norms === nothing || push!(buffers,cluster_norms)
        other = if secondary === nothing
            nothing
        else
            side_sums = M.Buffer(dev,Int64,(d,other_k))
            push!(buffers,side_sums)
            side_counts = M.Buffer(dev,Int32,(other_k,))
            push!(buffers,side_counts)
            (; sums=side_sums, counts=side_counts)
        end
        threads = min(d*k, 1 << 20)
        reset = M.Graph(dev)
        M.dispatch!(reset, clear_warm_sums!, (sums,counts,total,Int32(d*k),Int32(k),Int32(threads),
                                             cluster_norms), threads)
        if other !== nothing
            side_threads = min(d*other_k,1<<20)
            M.dispatch!(reset,clear_warm_sums!, (other.sums,other.counts,nothing,Int32(d*other_k),
                                                Int32(other_k),Int32(side_threads)), side_threads)
        end
        clearplan = M.record!(M.Plan(reset))
        push!(plans, clearplan)
        slots = map(1:min(2,cld(n,rows))) do _
            tile = M.Buffer(dev, Float32, (d,rows))
            ids = M.Buffer(dev, Int32, (rows,))
            valid = M.GPURef(dev, Int32(rows))
            append!(buffers, (tile, ids, valid))
            other_ids = other === nothing ? nothing : M.Buffer(dev,Int32,(rows,))
            other_ids === nothing || push!(buffers,other_ids)
            side = other === nothing ? (nothing,nothing,nothing) : (other.sums,other.counts,other_ids)
            g = M.Graph(dev)
            norms = M.Transient.Buffer(g, Float64, rows)
            M.dispatch!(g, accumulate_warm_sums!, (sums, counts, norms, tile, ids, valid,
                                                   Int32(d), Int32(lanes), side...,cluster_norms), rows*lanes; group=lanes)
            M.dispatch!(g, warm_norm_totals!, (total, norms, valid, Int32(128)), cld(rows,128))
            plan = M.record!(M.Plan(g))
            push!(plans, plan)
            return (; plan, tile, ids, other_ids, valid)
        end
        M.run!(clearplan)
        withpointreader(ds, rows) do reader
            alternate = reader === nothing ? nothing : alternate_reader(reader)
            eachpointwindow(ds,rows,1:rows:n,reader,alternate) do index,lo,count,input,offset
                slot = slots[mod1(index,length(slots))]
                if index > length(slots)
                    M.waitfor!(slot.plan)
                    progress(lo-1-(length(slots)-1)*rows, n)
                end
                copyto!(M.storage(slot.tile),1,input,offset,d*count)
                copyto!(M.storage(slot.ids),1,labels,lo,count)
                other === nothing || copyto!(M.storage(slot.other_ids),1,other_labels,lo,count)
                slot.valid[] = Int32(count)
                M.run!(slot.plan)
            end
        end
        M.waitidle(dev)
        progress(n,n)
        norm = reinterpret(Float64, only(Array(M.storage(total))))
        result = Dataset(ds.name, points, ds.norms, norm, source)
        main = download_warm_sums(sums,counts,workspace)
        if cluster_errors !== nothing
            norms_by_cluster = reinterpret(Float64,Array(M.storage(cluster_norms)))
            @inbounds for j in eachindex(cluster_errors)
                cluster_errors[j] = max(0.0,norms_by_cluster[j]-main.squares[j]/max(main.counts[j],1))
            end
        end
        other === nothing && return result,main
        return result,main,download_warm_sums(other.sums,other.counts,workspace)
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,buffers)
    end
end

function download_warm_sums(sums, counts, workspace)
    dims = size(sums)
    coordinates = if workspace === nothing || prod(dims)*sizeof(Float64) <= 1<<30
        Matrix{Float64}(undef,dims)
    else
        mktemp(workspace) do _, io
            scratch_matrix(io,Float64,dims)
        end
    end
    storage = M.storage(sums)
    GC.@preserve coordinates begin
        bits = unsafe_wrap(Matrix{Int64},Ptr{Int64}(pointer(coordinates)),dims;own=false)
        window = (64<<20) ÷ sizeof(Int64)
        for lo in 1:window:length(bits)
            count = min(window,length(bits)-lo+1)
            copyto!(bits,lo,storage,lo,count)
        end
    end
    sizes = Int.(Array(M.storage(counts)))
    squares = Vector{Float64}(undef,length(sizes))
    @threads for j in eachindex(sizes)
        @inbounds squares[j] = sqnorm(view(coordinates,:,j))
    end
    return ClusterSums(coordinates,sizes,squares)
end
