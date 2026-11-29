"""
Group the samples by their saved coarse labels for repeated cell searches.
Keep the original row numbers and use half precision only in the scratch
file. The original full-precision samples remain available for scoring.
"""
function with_grouped_rows(f, ds, labels, cells, workspace;
                           window = 1 << 20, report = Returns(nothing), device = nothing,
                           buffered::Bool = false,
                           scratch_path::Union{Nothing,AbstractString} = nothing)
    d, n = size(ds.points)
    length(labels) == n || throw(DimensionMismatch("wrong number of coarse labels"))
    d > 0 && n > 0 && cells > 0 && window > 0 ||
        throw(ArgumentError("invalid sample dimensions or number of cells"))
    offsets = zeros(Int, cells+1)
    for c in labels
        1 <= c <= cells || throw(ArgumentError("coarse label outside the cell table"))
        offsets[c+1] += 1
    end
    cumsum!(offsets, offsets)
    cursor = copy(offsets)
    order = Vector{Int32}(undef, n)
    function build(io)
        grouped = scratch_matrix(io,Float16,(d,n))
        Sys.isunix() && Mmap.madvise!(grouped,Mmap.MADV_RANDOM)
        if device === nothing
            rows = min(window, n)
            points = Matrix{Float32}(undef, d, rows)
            starts = zeros(Int,cells,min(nthreads(),cld(rows,16_384)))
            previous = similar(cursor)
            withpointreader(ds, rows) do reader
                for lo in 1:rows:n
                    count = min(rows, n-lo+1)
                    loadpoints!(points, ds, lo, count, reader)
                    scatter_grouped_rows!(grouped, order, cursor, previous, starts, points, labels, lo, count)
                    report(lo+count-1, n)
                end
            end
        else
            device_grouped_rows!(device, grouped, order, cursor, ds, labels;
                                 window = min(window, 65_536), report)
        end
        members = Members(offsets, order)
        Sys.isunix() && Mmap.madvise!(grouped,Mmap.MADV_SEQUENTIAL)
        return buffered ? f(grouped,members,io) : f(grouped,members)
    end
    scratch_path === nothing && return mktemp((_,io)->build(io),workspace)
    ispath(scratch_path) && throw(ArgumentError("grouped sample file already exists"))
    return open(build,scratch_path,"w+")
end

function scatter_grouped_rows!(grouped, order, cursor, previous, starts, points, labels, lo, count)
    cells, workers = size(starts)
    stride = cld(count,workers)
    fill!(starts,0)
    @threads for worker in 1:workers
        @inbounds for i in (worker-1)*stride+1:min(worker*stride,count)
            starts[labels[lo+i-1],worker] += 1
        end
    end
    @inbounds for c in 1:cells
        position = cursor[c]
        previous[c] = position
        for worker in 1:workers
            group_count = starts[c,worker]
            starts[c,worker] = position
            position += group_count
        end
        cursor[c] = position
    end
    @threads for worker in 1:workers
        @inbounds for i in (worker-1)*stride+1:min(worker*stride,count)
            c = labels[lo+i-1]
            position = starts[c,worker] += 1
            order[position] = lo+i-1
        end
    end
    cells_per_worker = cld(cells,workers)
    # Sort the writes by destination so each cell touches a continuous range
    # of the scratch file while the source window still fits in memory.
    @threads for worker in 1:workers
        @inbounds for c in (worker-1)*cells_per_worker+1:min(worker*cells_per_worker,cells)
            for position in previous[c]+1:cursor[c]
                i = order[position]-lo+1
                @simd for feature in axes(grouped,1)
                    grouped[feature,position] = Float16(points[feature,i])
                end
            end
        end
    end
    return nothing
end

function pack_grouped_rows!(packed, points, items::Int32)
    i = graphindex()
    @inbounds i <= items && (packed[i] = Float16(points[i]))
    return
end

function device_grouped_rows!(dev, grouped, order, cursor, ds, labels;
                              window, report)
    d, n = size(ds.points)
    rows = min(window,n)
    buffers = M.Resource[]
    plans = M.Plan[]
    host = Matrix{Float16}(undef,d,rows)
    starts = zeros(Int,length(cursor)-1,min(nthreads(),cld(rows,16_384)))
    previous = similar(cursor)
    try
        slots = map(1:min(2,cld(n,rows))) do _
            points = M.Buffer(dev,Float32,(d,rows))
            half = M.Buffer(dev,Float16,(d,rows))
            append!(buffers,(points,half))
            g = M.Graph(dev)
            M.dispatch!(g, pack_grouped_rows!, (half,points,Int32(d*rows)), d*rows)
            plan = M.record!(M.Plan(g))
            push!(plans,plan)
            return (;points,half,plan)
        end
        pending = zeros(Int,length(slots))
        function readback(at)
            lo = pending[at]
            lo == 0 && return
            slot = slots[at]
            count = min(rows,n-lo+1)
            M.waitfor!(slot.plan)
            copyto!(host,1,M.storage(slot.half),1,d*count)
            scatter_grouped_rows!(grouped, order, cursor, previous, starts, host, labels, lo, count)
            report(lo+count-1,n)
        end
        withpointreader(ds,rows) do reader
            for (batch,lo) in enumerate(1:rows:n)
                at = mod1(batch,length(slots))
                readback(at)
                slot = slots[at]
                count = min(rows,n-lo+1)
                loadpoints!(M.storage(slot.points),ds,lo,count,reader)
                M.run!(slot.plan)
                pending[at] = lo
            end
        end
        for at in sortperm(pending)
            readback(at)
        end
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,buffers)
    end
    return nothing
end

function transpose_grouped_rows!(queries, points, active, d::Int32, rows::Int32, items::Int32)
    i = graphindex()
    i <= items || return
    one = Int32(1)
    feature, row = divrem(i-one, rows)
    T = eltype(queries)
    @inbounds queries[i] = row < active[1] && feature < d ?
                           T(points[row*d+feature+one]) : zero(T)
    return
end

function compare_grouped_assignment!(labels, first, lookup, points, centers, start, active,
                                    d::Int32, k::Int32)
    i = graphindex()
    @inbounds begin
        i <= active[1] || return
        j = start[1]+(i-Int32(1))
        from = labels[j]
        to = lookup[first[i]]
        (to == from || to == 0) && return
        old = graphdistance(points, centers, i, from, d, k)
        new = graphdistance(points, centers, i, to, d, k)
        new < old && (labels[j] = to)
    end
    return
end

function reserve_grouped_moves!(targets, claims, labels, first, lookup, counts, start, active,
                                points, centers, d::Int32, k::Int32)
    i = graphindex()
    @inbounds begin
        i <= active[1] || return
        claim = start[1]+(i-Int32(1))
        from = labels[claim]
        to = lookup[first[i]]
        targets[i] = from
        na = counts[from]
        (to == 0 || from == to || na <= 1) && return
        nb = counts[to]
        leave = Float32(na)/Float32(na-Int32(1)) * graphdistance(points,centers,i,from,d,k)
        enter = Float32(nb)/Float32(nb+Int32(1)) * graphdistance(points,centers,i,to,d,k)
        enter < leave || return
        targets[i] = to
        M.Atomix.@atomic :monotonic claims[from] max claim
        M.Atomix.@atomic :monotonic claims[to] max claim
    end
    return
end

function grouped_point_norms!(norms, points, active, d::Int32)
    i = graphindex()
    @inbounds begin
        i <= active[1] || return
        base = (i-Int32(1))*d
        squared = 0f0
        for f in Int32(1):d
            squared = muladd(Float32(points[base+f]),Float32(points[base+f]),squared)
        end
        norms[i] = squared
    end
    return
end

function candidate_move_weights!(weights, lookup, counts, width::Int32)
    i = graphindex()
    @inbounds if i <= width
        j = lookup === nothing ? i : lookup[i]
        count = j > 0 ? counts[j] : Int32(0)
        weights[i] = Float32(count)/Float32(count+Int32(1))
    end
    return
end

function merge_cell_minima!(first, best, ids, minima, rows::Int32, blocks::Int32,
                            offset::Int32)
    i = graphindex()
    i <= rows || return
    @inbounds begin
        distance = offset == 0 ? floatmax(Float32) : best[i]
        center = offset == 0 ? Int32(1) : first[i]
        for block in Int32(0):blocks-Int32(1)
            at = i + block*rows
            value = minima[at]
            if value < distance
                distance = value
                center = ids[at]+offset
            end
        end
        first[i] = center
        best[i] = distance
    end
    return
end

@inline function cooperative_cell_products!(queries, centers, query_offset, center_offset,
                                            rows::Int32, depth::Int32, lane,
                                            ::Val{vectorized}) where {vectorized}
    one = Int32(1)
    tile = Int32(64)
    fragment = Int32(16)
    wave = (lane-one) ÷ Int32(32)
    wave_row = (wave & one)*Int32(32)
    wave_column = (wave >> one)*Int32(32)
    shared_queries = vectorized ? KI.localmemory(M.GemmV4,Val((512,)),Val(1)) :
                                 KI.localmemory(Float16,Val((1024,)),Val(1))
    shared_centers = vectorized ? KI.localmemory(M.GemmV4,Val((1280,)),Val(2)) :
                                 KI.localmemory(Float16,Val((1024,)),Val(2))
    shared_scores = KI.localmemory(Float32,Val((4096,)),Val(3))
    query_stride = vectorized ? Int32(16) : tile
    center_stride = vectorized ? Int32(10) : fragment

    lane0 = lane-one
    query_column = lane0 >> Int32(3)
    query_vector = lane0 & Int32(7)
    center_column = lane0 >> one
    center_vector = lane0 & one
    query_byte_offset = UInt32(2*(Int32(8)*query_vector+query_column*rows))
    center_byte_offset = UInt32(2*(center_column*depth+Int32(8)*center_vector))
    query_pointer = vectorized ? pointer(queries)+2*query_offset : nothing
    center_pointer = vectorized ? pointer(centers)+2*center_offset : nothing
    next_query = vectorized ? M.gemmload16(query_pointer,query_byte_offset) : nothing
    next_center = vectorized ? M.gemmload16(center_pointer,center_byte_offset) : nothing

    Base.Cartesian.@nexprs 2 j -> Base.Cartesian.@nexprs 2 i ->
        product_i_j = zero(M.AcceleratedMatrix{Float32,16,16,M.Accumulator})
    @inbounds for start in Int32(0):fragment:depth-one
        query_base = Int32(0)
        center_base = Int32(0)
        if vectorized
            # Alternate LDS regions and prefetch the next fragment while the
            # current one is staged. A barrier then serves both fragments.
            buffer = (start÷fragment) & one
            query_base = Int32(256)*buffer
            center_base = Int32(640)*buffer
            M.stage16!(shared_queries,query_base+one+query_column*query_stride+2*query_vector,next_query)
            M.stage16!(shared_centers,center_base+one+center_column*center_stride+2*center_vector,next_center)
            if start+fragment < depth
                next_query = M.gemmload16(query_pointer+2*(start+fragment)*rows,query_byte_offset)
                next_center = M.gemmload16(center_pointer+2*(start+fragment),center_byte_offset)
            end
        else
            for at in lane:Int32(128):Int32(1024)
                feature_a, q = divrem(at-one,tile)
                c, feature_b = divrem(at-one,fragment)
                shared_queries[at] = queries[query_offset+q+one+(start+feature_a)*rows]
                shared_centers[at] = centers[center_offset+c*depth+start+feature_b+one]
            end
        end
        KI.barrier()
        query_scale = vectorized ? Int32(4) : one
        Base.Cartesian.@nexprs 2 i -> a_i = M.AcceleratedMatrix{Float16,16,16,M.MatrixA}(
            shared_queries,query_base+one+(wave_row+Int32(i-1)*fragment)÷query_scale,query_stride)
        Base.Cartesian.@nexprs 2 j -> b_j = M.AcceleratedMatrix{Float16,16,16,M.MatrixB}(
            shared_centers,center_base+one+(wave_column+Int32(j-1)*fragment)*center_stride,center_stride)
        Base.Cartesian.@nexprs 2 j -> Base.Cartesian.@nexprs 2 i ->
            product_i_j = muladd(a_i,b_j,product_i_j)
        vectorized || KI.barrier()
    end
    Base.Cartesian.@nexprs 2 j -> Base.Cartesian.@nexprs 2 i ->
        copyto!(shared_scores,one+wave_row+Int32(i-1)*fragment+
                (wave_column+Int32(j-1)*fragment)*tile,tile,product_i_j)
    KI.barrier()
    return shared_scores
end

"""
Reduce each cooperative matrix tile to one candidate per row in workgroup
memory. The distance matrix never needs to be written to device memory.
"""
function fused_cell_minima!(ids, minima, queries, centers, bias, active, active_width,
                            rows::Int32, depth::Int32,
                            norms = nothing, weights = nothing, labels = nothing, lookup = nothing,
                            label_start = nothing,
                            ::Val{compact} = Val(false), ::Val{vectorized} = Val(false),
                            runners = nothing, base_tile::Int32=Int32(0)) where {compact,vectorized}
    group = KI.get_group_id()
    lane = KI.get_local_id().x % Int32
    one = Int32(1)
    tile = Int32(64)
    valid_rows = @inbounds active[1]
    width = @inbounds active_width[1]
    row_tile,column_tile = if compact
        row_tiles = cld(valid_rows,tile)
        column_tiles = cld(width,tile)
        index = group.x % Int32-one+base_tile
        index < row_tiles*column_tiles || return
        strip_width = Int32(8)
        strip,within = divrem(index,strip_width*row_tiles)
        first_column = strip*strip_width
        row,column = divrem(within,min(strip_width,column_tiles-first_column))
        (row,first_column+column)
    else
        (group.x % Int32-one,group.y % Int32-one)
    end
    row_offset = row_tile*tile
    column_offset = column_tile*tile
    row_offset < valid_rows && column_offset < width || return
    column_count = min(tile,width-column_offset)
    local_bias = KI.localmemory(Float32,Val((64,)),Val(6))
    local_weights = weights === nothing ? nothing : KI.localmemory(Float32,Val((64,)),Val(7))
    local_targets = weights === nothing ? nothing : KI.localmemory(Int32,Val((64,)),Val(8))
    @inbounds if lane <= column_count
        candidate = column_offset+lane
        local_bias[lane] = bias[candidate]
        if weights !== nothing
            local_weights[lane] = weights[candidate]
            local_targets[lane] = lookup[candidate]
        end
    end
    products = cooperative_cell_products!(queries,centers,row_offset,column_offset*depth,
                                          rows,depth,lane,Val(vectorized))
    half,local_row = divrem(lane-one,tile)
    local_row += one
    row = row_offset+local_row
    partial_gaps = KI.localmemory(Float32,Val((128,)),Val(4))
    partial_centers = KI.localmemory(Int32,Val((128,)),Val(5))
    partial_runners = runners === nothing ? nothing : KI.localmemory(Float32,Val((128,)),Val(9))
    if row <= valid_rows
        current = labels === nothing ? Int32(0) : @inbounds(labels[label_start[1]+(row-one)])
        norm = norms === nothing ? 0f0 : @inbounds(norms[row])
        best = floatmax(Float32)
        runner = best
        first_column = half*Int32(32)
        center = column_offset+first_column+one
        @inbounds for column in first_column+one:min(first_column+Int32(32),column_count)
            value = muladd(-2f0,products[local_row+(column-one)*tile],local_bias[column])
            if weights !== nothing
                target = local_targets[column]
                value = ifelse(target == 0 || target == current,floatmax(Float32),
                               max(0f0,value+norm)*local_weights[column])
            end
            if value < best
                runners === nothing || (runner = best)
                best = value
                center = column_offset+column
            elseif runners !== nothing && value < runner
                runner = value
            end
        end
        @inbounds begin
            partial_gaps[lane] = best
            partial_centers[lane] = center
            runners === nothing || (partial_runners[lane] = runner)
        end
    end
    KI.barrier()
    @inbounds if lane <= tile && row <= valid_rows
        right = lane+tile
        chosen,other = partial_gaps[lane] <= partial_gaps[right] ? (lane,right) : (right,lane)
        at = column_tile*rows+row
        ids[at] = partial_centers[chosen]
        minima[at] = partial_gaps[chosen]
        runners === nothing || (runners[at] = min(partial_runners[chosen],partial_gaps[other]))
    end
    return
end

@inline function scan_cell_minima(i, indices, minima, runners, rows, lo, hi)
    best = floatmax(Float32)
    runner = best
    center = Int32(1)
    @inbounds for block in lo:hi
        offset = i+block*rows
        value = minima[offset]
        if value < best
            runners === nothing || (runner = min(runner,best,runners[offset]))
            best = value
            center = indices[offset]
        elseif runners !== nothing
            runner = min(runner,value)
        end
    end
    return center,best,runner
end

function partial_cell_minima!(outids, outmin, outrunners, indices, minima, runners,
                              active, width, rows::Int32, span::Int32, entries::Int32)
    i = graphindex()
    i <= entries || return
    one = Int32(1)
    part, row = divrem(i-one,rows)
    @inbounds begin
        blocks = cld(width[1],Int32(64))
        lo = part*span
        row < active[1] && lo < blocks || return
        center,best,runner = scan_cell_minima(row+one,indices,minima,runners,rows,lo,min(blocks,lo+span)-one)
        outids[i] = center
        outmin[i] = best
        outrunners === nothing || (outrunners[i] = runner)
    end
    return
end

function merge_fused_cell_minima!(first, indices, minima, active, active_width, rows::Int32,
                                 runners = nothing, gaps = nothing, span::Int32 = Int32(1))
    i = graphindex()
    @inbounds begin
        i <= active[1] || return
        blocks = cld(cld(active_width[1],Int32(64)),span)
        center,best,runner = scan_cell_minima(i,indices,minima,runners,rows,Int32(0),blocks-Int32(1))
        first[i] = center
        gaps === nothing || (gaps[i] = runner == floatmax(Float32) ? 0f0 : runner-best)
    end
    return
end

function update_grouped_codebook!(centers, parts, sums, counts, d::Int32, k::Int32,
                                 span::Int32, length_parts::Int32)
    i = graphindex()
    i <= length_parts || return
    one = Int32(1)
    lo = (i-one)*span+one
    hi = min(lo+span-one,k)
    norm = 0.0
    @inbounds for j in lo:hi
        count = counts[j]
        count > 0 || continue
        inverse = 1.0 / Float64(count)
        base = (j-one)*d
        squared = 0.0
        for f in one:d
            value = reinterpret(Float64, sums[base+f])
            centers[base+f] = Float32(value*inverse)
            squared += abs2(value)
        end
        norm += squared*inverse
    end
    @inbounds parts[i] = norm
    return
end

function merge_fixed_grouped_sums!(sums,fixed,entries::Int32,threads::Int32)
    first = graphindex()
    @inbounds for i in first:threads:entries
        value = reinterpret(Float64,sums[i])+Float64(fixed[i])*0x1p-24
        sums[i] = reinterpret(Int64,value)
        fixed[i] = Int64(0)
    end
    return
end

function permute_cell_labels!(grouped, original, order, first, active, ::Val{to_cells}) where {to_cells}
    i = graphindex()
    @inbounds if i <= active[1]
        cell_row = first[1]+(i-Int32(1))
        original_row = order[i]
        if to_cells
            grouped[cell_row] = original[original_row]
        else
            original[original_row] = grouped[cell_row]
        end
    end
    return
end

function can_permute_labels(dev, n)
    n >= 1<<24 && isdefined(M, :probe_device_memory_budget) &&
        applicable(M.probe_device_memory_budget, dev) || return false
    bytes = sizeof(Int32)*(n+(4<<22))
    return any(M.probe_device_memory_budget(dev)) do heap
        available = heap.budget > 0 ? heap.budget-heap.usage : heap.size
        heap.device_local && available >= bytes
    end
end

function transfer_cell_labels!(dev, grouped, labels, order, direction::Val{to_cells}, progress;
                               on_device = can_permute_labels(dev,length(labels))) where {to_cells}
    n = length(labels)
    if !on_device
        staging = Vector{Int32}(undef,min(n,1<<20))
        for lo in 1:length(staging):n
            count = min(length(staging),n-lo+1)
            if to_cells
                @inbounds for i in 1:count
                    staging[i] = labels[order[lo+i-1]]
                end
                copyto!(M.storage(grouped),lo,staging,1,count)
            else
                copyto!(staging,1,M.storage(grouped),lo,count)
                @inbounds for i in 1:count
                    labels[order[lo+i-1]] = staging[i]
                end
            end
            progress(lo+count-1,n)
        end
        return
    end

    rows = min(n,1<<22)
    original = M.Buffer(dev,Int32,(n,))
    buffers = M.Resource[original]
    plan = nothing
    try
        indices = M.Buffer(dev,Int32,(rows,))
        push!(buffers,indices)
        first = M.GPURef(dev,Int32(1))
        push!(buffers,first)
        active = M.GPURef(dev,Int32(rows))
        push!(buffers,active)
        graph = M.Graph(dev)
        M.dispatch!(graph,permute_cell_labels!, (grouped,original,indices,first,active,direction), rows)
        plan = M.record!(M.Plan(graph;budget=Inf))
        storage = M.storage(original)
        if to_cells
            for lo in 1:rows:n
                copyto!(storage,lo,labels,lo,min(rows,n-lo+1))
            end
        end
        staging = Vector{Int32}(undef,rows)
        for (batch,lo) in enumerate(1:rows:n)
            count = min(rows,n-lo+1)
            resize!(staging,count)
            copyto!(staging,1,order,lo,count)
            indices[:] = staging
            first[] = Int32(lo)
            active[] = Int32(count)
            M.run!(plan)
            batch%4==0 && M.waitfor!(plan)
            to_cells && progress(lo+count-1,n)
        end
        M.waitfor!(plan)
        if !to_cells
            for lo in 1:rows:n
                count = min(rows,n-lo+1)
                copyto!(labels,lo,storage,lo,count)
                progress(lo+count-1,n)
            end
        end
    finally
        plan === nothing || M.free!(plan)
        foreach(M.free!,buffers)
    end
    return
end

"""
Search each cell and its neighboring cells with resident centers on the GPU.
Labels stay in device memory in cell order between passes. Only the current
sample window is transferred per query.
"""
function cellstream_assign!(dev, labels, grouped, point_groups::Members,
                            centers::Matrix{Float32}, center_groups::Members, near;
                            window::Integer = 16_384, score_columns::Integer = 0,
                            passes::Integer = 1, online_passes::Integer = 0,
                            cooperative::Bool = false, fused::Bool = false, bake_cells::Bool = false,
                            bake_upload::Bool = false, compact_tiles::Bool = false,
                            vectorized_tiles::Bool = false,
                            fixed_sums::Bool = true,
                            grouped_reader::Union{Nothing,IO} = nothing,
                            neighbor_graph::Union{Nothing,Matrix{Int32}}=nothing,
                            neighbor_passes::Integer=0, neighbor_hops::Integer=4,
                            trace = Returns(nothing),
                            report = Returns(nothing), stage = Returns(nothing))
    d, k = size(centers)
    n = length(labels)
    probes, cells = size(near)
    n > 0 && probes > 0 && cells > 0 && window > 0 && score_columns >= 0 ||
        throw(ArgumentError("invalid cell assignment dimensions or score tile width"))
    epochs = passes + online_passes + neighbor_passes
    passes > 0 && online_passes >= 0 && (epochs == 1 || canwarmondevice(dev)) ||
        throw(ArgumentError("repeated cell passes require device Float64 accumulation"))
    neighbor_passes >= 0 && (neighbor_passes == 0 ||
        neighbor_graph !== nothing && size(neighbor_graph)==(TOP,k) &&
        neighbor_hops > 0 && cansearchondevice(dev)) ||
        throw(ArgumentError("grouped graph passes require a matching center graph and subgroup reductions"))
    !fused || cooperative && score_columns == 0 ||
        throw(ArgumentError("the fused search uses cooperative matrices and no score tiles"))
    grouped_reader === nothing || bake_upload ||
        throw(ArgumentError("buffered grouped rows require a host upload buffer"))
    if cooperative
        shape = M.MatrixShape(Float16,Float32,M.GEMM_TILE,M.GEMM_TILE,M.GEMM_TILE,M.SubgroupScope())
        M.supports(dev,shape) ||
            throw(ArgumentError("cell assignment requires the requested cooperative matrix shape"))
    end
    size(grouped) == (d, n) && length(point_groups.offsets) == cells+1 &&
        length(center_groups.offsets) == cells+1 ||
        throw(DimensionMismatch("point and center groups must use the same cells"))
    cell_widths = if fused
        counts = diff(center_groups.offsets)
        [sum(j -> counts[j], view(near,:,c)) for c in axes(near,2)]
    else
        fill(min(k, ceil(Int, 1.5 * probes * k / cells)), cells)
    end
    width = max(1, maximum(cell_widths))
    row_block = cooperative ? M.TENSILE_BM : M.SGEMM_BM
    column_block = cooperative ? M.TENSILE_BN : M.SGEMM_BN
    matrix_type = cooperative ? Float16 : Float32
    rows = cld(min(window,n), row_block) * row_block
    # Every finite Float16 value is an integer multiple of 2^-24. Bound the
    # number of additions before each merge so even a single sum cannot overflow.
    fixed_sums &= passes>1 && eltype(grouped)===Float16 && online_passes==0 &&
                  neighbor_passes==0 && rows<=(1<<20)
    padded = cld(width, column_block) * column_block
    dp = cld(d, M.SGEMM_BK) * M.SGEMM_BK
    columns = score_columns == 0 ? padded :
              min(padded, cld(score_columns, column_block) * column_block)
    score_entries = fused ? widemul(rows,cld(width,64)) : widemul(rows,columns)
    max(n,score_entries,widemul(d,k),widemul(dp,rows),widemul(dp,padded)) <= typemax(Int32) ||
        throw(ArgumentError("cell assignment exceeds the device's index range"))
    norms = M.Buffer(dev, Float32, (k,))
    source = device_matrix(dev,centers)
    members = M.Buffer(dev, center_groups.index)
    offsets = M.Buffer(dev, Int32.(center_groups.offsets))
    neighbors = M.Buffer(dev, near)
    lookup = M.Buffer(dev, Int32, (padded,))
    tile = M.Buffer(dev, matrix_type, (dp,padded))
    bias = M.Buffer(dev, Float32, (padded,))
    cell = M.GPURef(dev, Int32(1))
    resident_labels = M.Buffer(dev, Int32, (n,))
    buffers = M.Resource[norms,source,members,offsets,neighbors,lookup,tile,bias,cell,resident_labels]
    plans = M.Plan[]
    try
        order = point_groups.index
        stage(:group_labels,0,n)
        transfer_cell_labels!(dev,resident_labels,labels,order,Val(true),
                              (done,total)->stage(:group_labels,done,total))

        initial = M.Graph(dev)
        M.dispatch!(initial, centernorms!, (norms,source,Int32(d),Int32(k)), k)
        normplan = M.record!(M.Plan(initial))
        push!(plans, normplan)

        loadcell!(g) = M.dispatch!(g, cellcandidates!, (lookup,offsets,members,neighbors,cell,Int32(probes),
                                                       Int32(width),Int32(padded)), padded)
        gather!(g) = M.dispatch!(g, gathercenters!, (tile,bias,source,norms,lookup,Int32(d),Int32(dp),
                                                    Int32(dp*padded)), dp*padded)
        cellplan = if bake_cells
            nothing
        else
            groups = M.Graph(dev)
            loadcell!(groups)
            gather!(groups)
            prepared = M.record!(M.Plan(groups;budget=Inf))
            push!(plans, prepared)
            prepared
        end

        fit = if epochs > 1
            sums = M.Buffer(dev, Int64, (d,k))
            counts = M.Buffer(dev, Int32, (k,))
            total = M.Buffer(dev, Int64, (1,))
            parts = M.Buffer(dev, Float64, (cld(k,64),))
            append!(buffers, (sums,counts,total,parts))
            fixed = fixed_sums ? M.Buffer(dev,Int64,(d,k)) : nothing
            fixed === nothing || push!(buffers,fixed)
            threads = min(d*k,1<<20)
            reset = M.Graph(dev)
            M.dispatch!(reset, clear_warm_sums!, (sums,counts,total,Int32(d*k),Int32(k),
                                                 Int32(threads),nothing,fixed), threads)
            clearplan = M.record!(M.Plan(reset))
            push!(plans,clearplan)
            means = M.Graph(dev)
            M.dispatch!(means, update_grouped_codebook!, (source,parts,sums,counts,Int32(d),
                          Int32(k),Int32(64),Int32(length(parts))), length(parts))
            meanplan = M.record!(M.Plan(means))
            push!(plans,meanplan)
            mergeplan = if fixed !== nothing
                merge = M.Graph(dev)
                M.dispatch!(merge,merge_fixed_grouped_sums!, (sums,fixed,Int32(d*k),Int32(threads)),threads)
                plan = M.record!(M.Plan(merge;budget=Inf))
                push!(plans,plan)
                plan
            end
            (;sums,counts,total,parts,clearplan,meanplan,fixed,mergeplan)
        else
            nothing
        end

        adjacency = neighbor_passes > 0 ? M.Buffer(dev,neighbor_graph) : nothing
        adjacency === nothing || push!(buffers,adjacency)
        claims = online_passes+neighbor_passes > 0 ? M.Buffer(dev, Int32, (k,)) : nothing
        claimplan = if claims === nothing
            nothing
        else
            push!(buffers,claims)
            reset = M.Graph(dev)
            M.dispatch!(reset,clearmoveclaims!, (claims,nothing,Int32(k)), k)
            cleared = M.record!(M.Plan(reset))
            push!(plans,cleared)
            cleared
        end

        blocks = fused ? cld(width,64) : cld(columns,256)
        max_tiles = cld(rows,64)*blocks
        compact = fused && compact_tiles && max_tiles <= typemax(UInt16)
        slots = map(1:min(2,cld(n,rows))) do _
            points = M.Buffer(dev,Float16,(d,rows))
            active = M.GPURef(dev, Int32(rows))
            start = M.GPURef(dev, Int32(1))
            append!(buffers, (points,active,start))
            active_width = fused ? M.GPURef(dev,Int32(width)) : nothing
            fused && push!(buffers,active_width)
            tile_threads = compact ? M.GPURef(dev,Int32(128*max_tiles)) : nothing
            compact && push!(buffers,tile_threads)
            function batchplan(online)
                g = M.Graph(dev)
                bake_cells && loadcell!(g)
                (bake_cells || online) && gather!(g)
                queries = M.Transient.Buffer(g, matrix_type, rows, dp)
                scores = fused ? nothing : M.Transient.Buffer(g, Float32, rows, columns)
                indices = M.Transient.Buffer(g, Int32, rows*blocks)
                minima = M.Transient.Buffer(g, Float32, rows*blocks)
                first = M.Transient.Buffer(g, Int32, rows)
                best = columns < padded ? M.Transient.Buffer(g, Float32, rows) : nothing
                M.dispatch!(g, transpose_grouped_rows!, (queries,points,active,Int32(d),Int32(rows),
                                                        Int32(rows*dp)), rows*dp)
                if fused
                    adjustment = if online
                        point_norms = M.Transient.Buffer(g, Float32, rows)
                        weights = M.Transient.Buffer(g, Float32, width)
                        M.dispatch!(g, grouped_point_norms!, (point_norms,points,active,Int32(d)), rows)
                        M.dispatch!(g, candidate_move_weights!, (weights,lookup,fit.counts,Int32(width)), width)
                        (point_norms,weights,resident_labels,lookup,start)
                    else
                        (nothing,nothing,nothing,nothing,nothing)
                    end
                    range = compact ? M.DeviceRange(tile_threads;max=128*max_tiles) : (rows*2,blocks)
                    group = compact ? 128 : (128,1)
                    M.dispatch!(g, fused_cell_minima!, (indices,minima,queries,tile,bias,active,active_width,
                                 Int32(rows),Int32(dp),adjustment...,Val(compact),Val(vectorized_tiles)), range;group)
                    M.dispatch!(g, merge_fused_cell_minima!, (first,indices,minima,active,active_width,
                                 Int32(rows)), rows)
                else
                    for offset in 0:columns:padded-1
                        padded_count = min(columns, padded-offset)
                        count = min(columns, width-offset)
                        parts = cld(count, 256)
                        products = M.viewof(scores, (rows,padded_count))
                        candidates = M.viewof(tile, (dp,padded_count); offset = dp*offset)
                        biases = M.viewof(bias, (padded_count,); offset)
                        if cooperative
                            M.coopmat_gemm_dispatch!(g,products,queries,candidates,rows,padded_count,dp;
                                                     blk_split=(1,1), name="cell distances")
                        else
                            M.scalar_gemm_dispatch!(g, products, queries, candidates, rows, padded_count, dp,
                                                    1f0, 0f0; name = "cell distances")
                        end
                        M.dispatch!(g, ema_partial_minima!, (indices,minima,products,biases,Int32(rows),
                                              Int32(256),Int32(count),Int32(rows*parts)), rows*parts)
                        if best === nothing
                            M.dispatch!(g, ema_merge_minima!, (first,indices,minima,Int32(rows),Int32(parts)), rows)
                        else
                            M.dispatch!(g, merge_cell_minima!, (first,best,indices,minima,Int32(rows),
                                                                Int32(parts),Int32(offset)), rows)
                        end
                    end
                end
                if online
                    targets = M.Transient.Buffer(g, Int32, rows)
                    M.dispatch!(g, reserve_grouped_moves!, (targets,claims,resident_labels,first,lookup,fit.counts,start,active,
                                                           points,source,Int32(d),Int32(k)), rows)
                    M.dispatch!(g, commitmoves!, (resident_labels,nothing,fit.sums,source,fit.counts,points,
                                                  claims,targets,active,Int32(d),norms,start), rows)
                else
                    M.dispatch!(g, compare_grouped_assignment!, (resident_labels,first,lookup,points,source,start,active,
                                                                  Int32(d),Int32(k)), rows)
                    if fit !== nothing
                        lanes = KI.sub_group_size(dev)
                        point_norms = M.Transient.Buffer(g, Float64, rows)
                        destination = fixed_sums ? fit.fixed : fit.sums
                        M.dispatch!(g, accumulate_warm_sums!, (destination,fit.counts,point_norms,points,
                                    resident_labels,active,Int32(d),Int32(lanes),nothing,nothing,nothing,
                                    nothing,start,Val(fixed_sums)), rows*lanes; group = lanes)
                        M.dispatch!(g, warm_norm_totals!, (fit.total,point_norms,active,Int32(128)), cld(rows,128))
                    end
                end
                recorded = M.record!(M.Plan(g;budget=Inf))
                push!(plans, recorded)
                return recorded
            end
            plan = batchplan(false)
            onlineplan = online_passes > 0 ? batchplan(true) : nothing
            neighborplan = if adjacency !== nothing
                g = M.Graph(dev)
                target = M.Transient.Buffer(g,Int32,rows)
                lanes = KI.sub_group_size(dev)
                M.dispatch!(g,reservegraphmoves!, (target,claims,points,source,fit.counts,
                            resident_labels,adjacency,active,Int32(d),Int32(k),Int32(lanes),
                            Int32(neighbor_hops),start),(256*lanes,cld(rows,256));group=(lanes,1))
                M.dispatch!(g,commitmoves!, (resident_labels,nothing,fit.sums,source,fit.counts,
                            points,claims,target,active,Int32(d),nothing,start),rows)
                recorded = M.record!(M.Plan(g;budget=Inf))
                push!(plans,recorded)
                recorded
            end
            staging = bake_upload ? Vector{Float16}(undef,d*rows) : M.storage(points)
            return (;points,staging,active,start,active_width,tile_threads,plan,onlineplan,neighborplan)
        end

        pending = zeros(Int,length(slots))
        uploads_per_wait = max(1,(64<<20) ÷ (sizeof(Float16)*d*rows))
        selected_plan(slot,epoch) = epoch <= passes ? slot.plan :
            epoch <= passes+online_passes ? slot.onlineplan : slot.neighborplan
        function finish_window(at, epoch)
            last = pending[at]
            last > 0 || return
            slot = slots[at]
            M.waitfor!(selected_plan(slot,epoch))
            report((epoch-1)*n+last, epochs*n)
        end
        stage(:cell_assignment,0,epochs*n)
        for epoch in 1:epochs
            grouped_reader === nothing || seekstart(grouped_reader)
            online = epoch > passes
            is_neighbor_pass = epoch > passes+online_passes
            (fit === nothing || online) || M.run!(fit.clearplan)
            # Window positions increase within the pass, so new reservations
            # supersede older ones without clearing the table between windows.
            online && M.run!(claimplan)
            is_neighbor_pass || M.run!(normplan)
            fill!(pending,0)
            batch = 0
            pending_sums = 0
            for c in 1:cells
                lo, hi = point_groups.offsets[c]+1, point_groups.offsets[c+1]
                lo <= hi || continue
                if !is_neighbor_pass
                    cell[] = Int32(c)
                    bake_cells || M.run!(cellplan)
                end
                for first in lo:rows:hi
                    batch += 1
                    at = mod1(batch, length(slots))
                    bake_upload || finish_window(at,epoch)
                    slot = slots[at]
                    count = min(hi-first+1, rows)
                    bake_upload && resize!(slot.staging,d*count)
                    if grouped_reader === nothing
                        copyto!(slot.staging, 1, grouped, d*(first-1)+1, d*count)
                    else
                        read!(grouped_reader,slot.staging)
                    end
                    bake_upload && (slot.points[:] = slot.staging)
                    slot.start[] = Int32(first)
                    slot.active[] = Int32(count)
                    if !is_neighbor_pass
                        fused && (slot.active_width[] = Int32(cell_widths[c]))
                        compact && (slot.tile_threads[] = Int32(128*cld(count,64)*cld(cell_widths[c],64)))
                    end
                    M.run!(selected_plan(slot,epoch))
                    if fixed_sums
                        pending_sums += count
                        if pending_sums >= (1<<20)
                            M.run!(fit.mergeplan)
                            pending_sums = 0
                        end
                    end
                    pending[at] = first+count-1
                    if bake_upload && batch % uploads_per_wait == 0
                        # The upload has been copied into submission-owned
                        # memory. Queue a bounded number of windows together.
                        finish_window(at,epoch)
                        fill!(pending,0)
                    end
                end
            end
            for at in sortperm(pending)
                finish_window(at,epoch)
            end
            if fit !== nothing
                pending_sums == 0 || M.run!(fit.mergeplan)
                M.run!(fit.meanplan)
                M.waitfor!(fit.meanplan)
                norm = reinterpret(Float64,only(Array(M.storage(fit.total))))
                !fixed_sums || isfinite(norm) || throw(ArgumentError("fixed sums require finite Float16 rows"))
                trace(epoch,norm-sum(Array(M.storage(fit.parts))))
            end
        end
        stage(:restore_label_order,0,n)
        transfer_cell_labels!(dev,resident_labels,labels,order,Val(false),
                              (done,total)->stage(:restore_label_order,done,total))
        return labels
    finally
        M.waitidle(dev)
        foreach(M.free!, reverse(plans))
        foreach(M.free!, buffers)
    end
end

function cellstream_assign!(dev, ds::Dataset, labels, centers::Matrix{Float32},
                            coarse_labels, coarse_centers::Matrix{Float32}, workspace::AbstractString;
                            probes::Integer, window::Integer = 16_384, score_columns::Integer = 0,
                            passes::Integer = 1, online_passes::Integer = 0,
                            device_grouping::Bool = false, cooperative::Bool = false,
                            fused::Bool = false, bake_cells::Bool = false, bake_upload::Bool = false,
                            compact_tiles::Bool = false, vectorized_tiles::Bool = false,
                            prepared_rows = nothing, buffered_rows::Bool = false,
                            prepared_path::Union{Nothing,AbstractString} = nothing,
                            exhaustive::Bool = false,
                            neighbor_passes::Integer=0, neighbor_hops::Integer=4,
                            trace = Returns(nothing), stage = Returns(nothing))
    cells = size(coarse_centers,2)
    n = length(labels)
    0 < probes <= cells || throw(ArgumentError("invalid number of neighboring cells"))
    k = size(centers,2)
    groups,near = if exhaustive
        Members([0,k],Int32.(1:k)),ones(Int32,1,1)
    else
        stage(:group_centers,0,k)
        coarse = Assigner(dev,centers,cells; selection_parts=max(1,cld(cells,512)))
        grouped = try
            Members(assign!(coarse,coarse_centers),cells)
        finally
            close(coarse)
        end
        stage(:group_centers,k,k)
        grouped,cellneighbors(coarse_centers,probes)
    end
    neighbor_graph = if neighbor_passes > 0
        stage(:center_graph,0,0)
        centergraph(dev,centers;report=(done,total)->stage(:center_graph,done,total))
    end
    function fit_rows(points, rows, grouped_reader = nothing)
        exhaustive && (rows = Members([0,n],rows.index))
        return cellstream_assign!(dev,labels,points,rows,centers,groups,near;
                                   window,score_columns,passes,online_passes,cooperative,fused,bake_cells,bake_upload,
                                   compact_tiles,vectorized_tiles,grouped_reader,trace,stage,
                                   neighbor_graph,neighbor_passes,neighbor_hops,
                                   report=(done,total)->stage(:cell_assignment,done,total))
    end
    if prepared_rows !== nothing
        if buffered_rows && prepared_path !== nothing
            return open(io->fit_rows(prepared_rows...,io),prepared_path,"r")
        end
        return fit_rows(prepared_rows...)
    end
    stage(:group_samples,0,n)
    return with_grouped_rows(fit_rows,ds,coarse_labels,cells,workspace;
                             report=(done,total)->stage(:group_samples,done,total),
                             device=device_grouping ? dev : nothing,buffered=buffered_rows)
end
