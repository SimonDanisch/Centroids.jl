@inline graphindex() = KI.get_global_id().x % Int32

@static if isdefined(KI, :sub_group_reduce_add)
    @inline subgroup_sum(value) = KI.sub_group_reduce_add(value)
    supports_subgroup_sum(dev, T) = T in KI.sub_group_reduce_add_types(dev)
else
    @inline subgroup_sum(value) = KI.sub_group_reduce(+, value)
    supports_subgroup_sum(dev, T) = KI.supports_shuffle(dev, T)
end

function centernorms!(norms, centers, features::Int32, k::Int32)
    j = graphindex()
    j <= k || return
    @inbounds begin
        base = (j - Int32(1)) * features
        norm = 0.0
        for f in Int32(1):features
            norm += abs2(Float64(centers[base+f]))
        end
        norms[j] = Float32(norm)
    end
    return
end

function cellcandidates!(lookup, offsets, members, near, cell, probes::Int32,
                         width::Int32, padded::Int32)
    i = graphindex()
    i <= padded || return
    o = Int32(1)
    @inbounds begin
        selected = Int32(0)
        if i <= width
            slot = i
            base = (cell[1] - o) * probes
            for p in o:probes
                c = near[base+p]
                start = offsets[c]
                count = offsets[c+o] - start
                if slot <= count
                    selected = members[start+slot]
                    break
                end
                slot -= count
            end
        end
        lookup[i] = selected
    end
    return
end

function gathercenters!(tile, bias, centers, norms, lookup, d::Int32, dp::Int32, count::Int32)
    i = graphindex()
    i <= count || return
    o = Int32(1)
    column, feature = divrem(i-o, dp)
    @inbounds begin
        center = lookup[column+o]
        tile[i] = center > 0 && feature < d ? centers[(center-o)*d+feature+o] : 0f0
        if feature == 0
            bias[column+o] = center > 0 ? norms[center] : floatmax(Float32)
        end
    end
    return
end

function gatherqueries!(queries, centers, members, offsets, cell, start, d::Int32,
                        rows::Int32, count::Int32)
    i = graphindex()
    i <= count || return
    o = Int32(1)
    feature, row = divrem(i-o, rows)
    @inbounds begin
        position = start[1] + row
        if position <= offsets[cell[1]+o] && feature < d
            j = members[position]
            queries[i] = centers[(j-o)*d+feature+o]
        else
            queries[i] = 0f0
        end
    end
    return
end

function scatterneighbors!(output, ids, lookup, members, offsets, cell, start, none::Int32, count::Int32)
    i = graphindex()
    i <= count || return
    o = Int32(1)
    row, rank = divrem(i-o, Int32(TOP))
    @inbounds begin
        position = start[1] + row
        if position <= offsets[cell[1]+o]
            j = members[position]
            found = lookup[ids[i]]
            output[(j-o)*Int32(TOP)+rank+o] = found > 0 ? found : none
        end
    end
    return
end

"""
Build one center graph from a resident table. The host submits cell and batch
indices; the recorded plans gather coordinates, select neighbors and scatter
the final IDs in file order.
"""
function residentcentergraph(dev, centers, groups, near, rows, width, padded, parts, report)
    d, k = size(centers)
    dp = cld(d, M.SGEMM_BK) * M.SGEMM_BK
    source = device_matrix(dev,centers)
    members = M.Buffer(dev, groups.index)
    offsets = M.Buffer(dev, Int32.(groups.offsets))
    neighbors = M.Buffer(dev, near)
    norms = M.Buffer(dev, Float32, (k,))
    lookup = M.Buffer(dev, Int32, (padded,))
    tile = M.Buffer(dev, Float32, (dp, padded))
    bias = M.Buffer(dev, Float32, (padded,))
    output = M.Buffer(dev, Int32, (TOP, k))
    cell = M.GPURef(dev, Int32(1))
    start = M.GPURef(dev, Int32(1))
    buffers = (source, members, offsets, neighbors, norms, lookup, tile, bias, output, cell, start)
    plans = M.Plan[]
    try
        normgraph = M.Graph(dev)
        M.dispatch!(normgraph, centernorms!, (norms, source, Int32(d), Int32(k)), k)
        normplan = M.record!(M.Plan(normgraph))
        push!(plans, normplan)

        cellgraph = M.Graph(dev)
        M.dispatch!(cellgraph, cellcandidates!, (lookup, offsets, members, neighbors, cell,
                                                Int32(size(near, 1)), Int32(width), Int32(padded)), padded)
        M.dispatch!(cellgraph, gathercenters!, (tile, bias, source, norms, lookup, Int32(d), Int32(dp),
                                               Int32(dp*padded)), dp*padded)
        cellplan = M.record!(M.Plan(cellgraph))
        push!(plans, cellplan)

        querygraph = M.Graph(dev)
        queries = M.Transient.Buffer(querygraph, Float32, rows, dp)
        scores = M.Transient.Buffer(querygraph, Float32, rows, padded)
        ids = M.Transient.Buffer(querygraph, Int32, TOP*rows)
        values = M.Transient.Buffer(querygraph, Float32, TOP*rows)
        first = M.Transient.Buffer(querygraph, Int32, rows)
        selection = selectionscratch(querygraph, rows, padded, parts)
        M.dispatch!(querygraph, gatherqueries!, (queries, source, members, offsets, cell, start,
                                                Int32(d), Int32(rows), Int32(rows*dp)), rows*dp)
        M.scalar_gemm_dispatch!(querygraph, scores, queries, tile, rows, padded, dp, 1f0, 0f0; name = "scores")
        selecttile!(querygraph, ids, values, first, scores, bias, rows, padded, 0, selection)
        M.dispatch!(querygraph, scatterneighbors!, (output, ids, lookup, members, offsets, cell, start,
                                                   Int32(k+1), Int32(TOP*rows)), TOP*rows)
        queryplan = M.record!(M.Plan(querygraph))
        push!(plans, queryplan)

        M.run!(normplan)
        cells = size(near, 2)
        for c in 1:cells
            lo = groups.offsets[c] + 1
            hi = groups.offsets[c+1]
            if lo <= hi
                cell[] = Int32(c)
                M.run!(cellplan)
                for i in lo:rows:hi
                    start[] = Int32(i)
                    M.run!(queryplan)
                end
            end
            c % 32 == 0 && M.waitfor!(queryplan)
            report(c, cells)
        end
        M.waitfor!(queryplan)
        return Array(M.storage(output))
    finally
        M.waitidle(dev)
        foreach(M.free!, reverse(plans))
        foreach(M.free!, buffers)
    end
end

@inline function candidatecenter(seeds, graph, offspring, labels, sample, slot, k, swaps)
    o = Int32(1)
    top = Int32(TOP)
    base = (sample-o)*top
    if slot <= top
        return @inbounds seeds[base+slot]
    end
    extra = slot - top
    if swaps
        @inbounds if extra <= Int32(2)
            parent = labels[sample]
            return extra == o ? parent : offspring[parent]
        end
        extra -= Int32(2)
    end
    parent, neighbor = divrem(extra-o, top+Int32(swaps))
    @inbounds begin
        center = seeds[base+parent+o]
        center <= k || return k+o
        swaps && neighbor == 0 && return offspring[center]
        return graph[(center-o)*top+neighbor+o-Int32(swaps)]
    end
end

"One wave computes a squared distance for a sample and a graph candidate."
function candidate_distances!(found, distances, points, centers, ids, graph, offspring, labels,
                              active, stable, d::Int32, k::Int32, slots::Int32, lanes::Int32,
                              swaps::Bool, retry::Bool, start=nothing, ::Val{combine}=Val(false)) where {combine}
    group = KI.get_group_id()
    slot = group.x % Int32
    i = group.y % Int32
    localid = KI.get_local_id().x % Int32
    o = Int32(1)
    @inbounds begin
        i <= active[1] && slot <= slots || return
        retry && stable !== nothing && stable[i] != 0 && return
        row = start === nothing ? i : start[1]+(i-o)
        center = if combine && slot > Int32(TOP)
            graph[(row-o)*Int32(TOP)+slot-Int32(TOP)]
        else
            candidatecenter(ids, graph, offspring, labels, row, slot, k, swaps && offspring !== nothing)
        end
        if 0 < center <= k
            p = (row-o)*d
            c = (center-o)*d
            sum = 0f0
            for f in localid:lanes:d
                delta = points[p+f] - centers[c+f]
                sum = muladd(delta, delta, sum)
            end
            distance = subgroup_sum(sum)
        else
            distance = floatmax(Float32)
        end
        if localid == o
            address = (i-o)*slots+slot
            found[address] = center
            distances[address] = distance
        end
    end
    return
end

@eval function selectcandidates!(out, ids, distances, active, incoming, stable,
                                 slots::Int32, none::Int32, track::Bool, retry::Bool, start=nothing)
    i = graphindex()
    o = Int32(1)
    @inbounds begin
        i <= active[1] || return
        row = start === nothing ? i : start[1]+(i-o)
        output = (row-o)*Int32($TOP)
        if retry && stable !== nothing && stable[i] != 0
            Base.Cartesian.@nexprs $TOP t -> (out[output+Int32(t)] = incoming[output+Int32(t)])
            return
        end
        base = (i-o)*slots
        $(topscan(:o, :slots, :(distances[base+j]), :(ids[base+j]); distinct = true, initial = :none))
        Base.Cartesian.@nexprs $TOP t -> (out[output+Int32(t)] = a_t)
        if track && stable !== nothing
            same = true
            Base.Cartesian.@nexprs $TOP t -> (same &= a_t == incoming[output+Int32(t)])
            stable[i] = Int32(same)
        end
    end
    return
end

"Keep coordinates and both neighbor layouts resident while merging and refreshing them."
function finishcentergraph(dev, centers, first, second; window::Integer=32_768)
    d,k = size(centers)
    rows = min(window,k)
    rows > 0 && max(widemul(d,k),widemul(TOP,k)) < typemax(Int32) ||
        throw(ArgumentError("invalid resident center graph dimensions"))
    size(first)==size(second)==(TOP,k) || throw(DimensionMismatch("center graph layouts do not match"))
    lanes = KI.sub_group_size(dev)
    buffers = M.Resource[]
    plans = M.Plan[]
    keep(resource) = (push!(buffers,resource); resource)
    try
        coordinates = keep(device_matrix(dev,centers))
        a = keep(M.Buffer(dev,first))
        b = keep(M.Buffer(dev,second))
        merged = keep(M.Buffer(dev,Int32,(TOP,k)))
        start = keep(M.GPURef(dev,Int32(1)))
        active = keep(M.GPURef(dev,Int32(rows)))
        function runpass!(out, seed, graph, combine)
            columns = combine ? 2TOP : TOP*(TOP+1)
            g = M.Graph(dev)
            indices = M.Transient.Buffer(g,Int32,columns*rows)
            distances = M.Transient.Buffer(g,Float32,columns*rows)
            M.dispatch!(g,candidate_distances!, (indices,distances,coordinates,coordinates,
                        seed,graph,nothing,nothing,active,nothing,Int32(d),Int32(k),
                        Int32(columns),Int32(lanes),false,false,start,Val(combine)),
                        (columns*lanes,rows);group=(lanes,1))
            M.dispatch!(g,selectcandidates!, (out,indices,distances,active,seed,nothing,
                        Int32(columns),Int32(k+1),false,false,start),rows)
            plan = M.record!(M.Plan(g;budget=Inf))
            push!(plans,plan)
            for lo in 1:rows:k
                start[] = Int32(lo)
                active[] = Int32(min(rows,k-lo+1))
                M.run!(plan)
            end
            M.waitfor!(plan)
        end
        runpass!(merged,a,b,true)
        runpass!(a,merged,merged,false)
        runpass!(merged,a,a,false)
        return Array(M.storage(merged))
    finally
        M.waitidle(dev)
        foreach(M.free!,reverse(plans))
        foreach(M.free!,buffers)
    end
end

@inline function graphdistance(points, centers, i, j, d, k)
    0 < j <= k || return floatmax(Float32)
    o = Int32(1)
    p = (i-o)*d
    c = (j-o)*d
    distance = 0f0
    @inbounds for f in o:d
        delta = points[p+f] - centers[c+f]
        distance = muladd(delta, delta, distance)
    end
    return distance
end

@eval function inherit_candidates!(found, distances, points, centers, ids, first, active,
                                   d::Int32, parents::Int32, none::Int32, lanes::Int32)
    group = KI.get_group_id()
    slot = group.x % Int32
    i = group.y % Int32
    localid = KI.get_local_id().x % Int32
    o = Int32(1)
    @inbounds begin
        i <= active[1] || return
        top = Int32($TOP)
        parent = ids[(i-o)*top+slot]
        lo = parent <= parents ? first[parent] : o
        hi = parent <= parents ? first[parent+o]-o : Int32(0)
        $(topscan(:lo, :hi,
                  quote
                      p = (i-o)*d
                      c = (j-o)*d
                      value = 0f0
                      for feature in localid:lanes:d
                          delta = points[p+feature] - centers[c+feature]
                          value = muladd(delta, delta, value)
                      end
                      subgroup_sum(value)
                  end, :j; initial = :none))
        if localid == o
            base = ((i-o)*top+slot-o)*top
            Base.Cartesian.@nexprs $TOP t -> (found[base+Int32(t)] = a_t; distances[base+Int32(t)] = b_t)
        end
    end
    return
end

cansearchondevice(dev) = KI.supports_subgroups(dev) && supports_subgroup_sum(dev, Float32)

function clearstability!(stable, rows::Int32)
    i = graphindex()
    @inbounds i <= rows && (stable[i] = Int32(0))
    return
end

"""
Replay two search plans in file order, staging the next window while the
previous one is computing. `record` wires up the search for a buffer slot.
"""
function file_search!(record, owned, dev, ds, ids, out; window, labels, report)
    d, n = size(ds.points)
    rows = min(window, n)
    slots = []
    plans = M.Plan[]
    try
        rows > 0 || throw(ArgumentError("a file search window must contain samples"))
        for _ in 1:min(2, cld(n, rows))
            points = M.Buffer(dev, Float32, (d, rows))
            initial = M.Buffer(dev, Int32, (TOP, rows))
            last = M.Buffer(dev, Int32, (TOP, rows))
            current = M.Buffer(dev, Int32, (labels === nothing ? 1 : rows,))
            active = M.GPURef(dev, Int32(rows))
            append!(owned, (points, initial, last, current, active))
            g = M.Graph(dev)
            record(g, points, initial, last, current, active, rows)
            plan = M.record!(M.Plan(g))
            push!(plans, plan)
            push!(slots, (; plan, points, initial, last, current, active))
        end
        pending = fill(0, length(slots))
        function collectwindow(slot, lo)
            count = min(rows, n-lo+1)
            M.waitfor!(slot.plan)
            copyto!(out, TOP*(lo-1)+1, M.storage(slot.last), 1, TOP*count)
            report(lo+count-1, n)
        end
        withpointreader(ds, rows) do reader
            for (index, lo) in enumerate(1:rows:n)
                at = mod1(index, length(slots))
                slot = slots[at]
                pending[at] > 0 && collectwindow(slot, pending[at])
                count = min(rows, n-lo+1)
                loadpoints!(M.storage(slot.points), ds, lo, count, reader)
                copyto!(M.storage(slot.initial), 1, ids, TOP*(lo-1)+1, TOP*count)
                labels === nothing || copyto!(M.storage(slot.current), 1, labels, lo, count)
                slot.active[] = Int32(count)
                M.run!(slot.plan)
                pending[at] = lo
            end
        end
        for at in sortperm(pending)
            pending[at] > 0 && collectwindow(slots[at], pending[at])
        end
        return out
    finally
        M.waitidle(dev)
        foreach(M.free!, plans)
        foreach(M.free!, owned)
    end
end

"""
Follow the center graph for consecutive sample windows on the GPU, with
one copy of the coordinates and graph shared by the two window plans.
"""
function deviceexpand(dev, ds::Dataset{<:AbstractMatrix}, centers, ids, graph;
                      steps::Integer = 1, window::Integer = 32_768, out = similar(ids),
                      offspring = nothing, labels = nothing, report = Returns(nothing))
    cansearchondevice(dev) ||
        return expand(ds, centers, ids, graph; steps, window, out, offspring, labels, report)
    steps > 0 || throw(ArgumentError("a graph search needs at least one step"))
    offspring === nothing || labels !== nothing || throw(ArgumentError("swaps require sample labels"))
    d, k = size(centers)
    lanes = KI.sub_group_size(dev)
    source = device_matrix(dev,centers)
    neighbors = M.Buffer(dev, graph)
    split = M.Buffer(dev, offspring === nothing ? zeros(Int32, 1) : offspring)
    owned = M.Resource[source, neighbors, split]
    swapslots = offspring === nothing ? 0 : TOP+2
    return file_search!(owned, dev, ds, ids, out; window, labels, report) do g, points, initial, last, current, active, rows
        found = M.Transient.Buffer(g, Int32, (TOP*(TOP+1)+swapslots)*rows)
        distances = M.Transient.Buffer(g, Float32, length(found))
        stable = steps > 1 ? M.Transient.Buffer(g, Int32, rows) : initial
        steps > 1 && M.dispatch!(g, clearstability!, (stable, Int32(rows)), rows)
        temp = steps > 1 ? M.Transient.Buffer(g, Int32, TOP*rows) : nothing
        other = steps > 2 ? M.Transient.Buffer(g, Int32, TOP*rows) : nothing
        incoming = initial
        for step in 1:steps
            outgoing = step == steps ? last : isodd(step) ? temp : other
            columns = TOP*(TOP+1) + (step == 1 ? swapslots : 0)
            swapping = swapslots > 0 && step == 1
            M.dispatch!(g, candidate_distances!, (found, distances, points, source, incoming,
                                                  neighbors, split, current, active, stable, Int32(d),
                                                  Int32(k), Int32(columns), Int32(lanes), swapping, step > 1),
                        (columns*lanes, rows); group = (lanes, 1), name = "distances$step")
            M.dispatch!(g, selectcandidates!, (outgoing, found, distances, active, incoming, stable,
                                               Int32(columns), Int32(k+1), steps > 1, step > 1),
                        rows; name = "select$step")
            incoming = outgoing
        end
    end
end

"List the nearest children of the saved parent candidates, one wave per parent."
function deviceinherit(dev, ds, centers, ids, first; window = 32_768, out = similar(ids), report = Returns(nothing))
    cansearchondevice(dev) || return inherit(ds, centers, ids, first; window, out, report)
    d, k = size(centers)
    lanes = KI.sub_group_size(dev)
    source = device_matrix(dev,centers)
    children = M.Buffer(dev, first)
    owned = M.Resource[source, children]
    return file_search!(owned, dev, ds, ids, out; window, labels = nothing, report) do g, points, initial, last, _, active, rows
        found = M.Transient.Buffer(g, Int32, TOP*TOP*rows)
        distances = M.Transient.Buffer(g, Float32, length(found))
        M.dispatch!(g, inherit_candidates!, (found, distances, points, source, initial, children, active,
                                             Int32(d), Int32(length(first)-1), Int32(k+1), Int32(lanes)),
                    (TOP*lanes, rows); group = (lanes, 1))
        M.dispatch!(g, selectcandidates!, (last, found, distances, active, initial, initial,
                                           Int32(TOP*TOP), Int32(k+1), false, false), rows)
    end
end
