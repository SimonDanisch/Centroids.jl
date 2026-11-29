"""
    Members(labels, k) -> Members

The samples of each cluster, in the order of the dataset: cluster `j` owns
`index[offsets[j]+1 : offsets[j+1]]`.
"""
struct Members
    offsets::Vector{Int}
    index::Vector{Int32}
end

function Members(labels::AbstractVector{<:Integer}, k::Integer)
    offsets = zeros(Int, k + 1)
    @inbounds for l in labels
        offsets[l + 1] += 1
    end
    cumsum!(offsets, offsets)
    next = offsets[1:k]
    index = Vector{Int32}(undef, length(labels))
    @inbounds for (i, l) in enumerate(labels)
        index[next[l] += 1] = i
    end
    return Members(offsets, index)
end

Base.@propagate_inbounds members(m::Members, j::Integer) =
    view(m.index, m.offsets[j]+1:m.offsets[j+1])

"""
    removalcosts(ds, labels, centers, ids, k) -> (; costs, others)

What the inertia rises by when a center goes and its samples move to the best
other center of their list, the other centers staying where they are: the sum
over the cluster of the gap between the two distances, zero for an empty
cluster. `others` names that other center for every sample. From `centers` on
the host, so it holds for any labels and lists, whoever made them.
"""
function removalcosts(ds::Dataset, labels::Vector{Int32}, centers::Matrix{Float32},
                      ids::Matrix{Int32}, k::Integer; window::Integer = 1 << 20,
                      cs::ClusterSums = ClusterSums(ds, labels, k), progress = Returns(nothing))
    gaps = Vector{Float32}(undef, min(window, length(labels)))
    residual = similar(gaps)
    others = similar(labels)
    costs = zeros(Float64, k)
    errors = zeros(Float64, k)
    for lo in 1:window:length(labels)
        hi = min(lo + window - 1, length(labels))
        @threads for i in lo:hi
            @inbounds begin
                a = labels[i]
                best = Inf32
                other = a
                for t in axes(ids, 1)
                    j = ids[t, i]
                    (j == a || j > k || cs.counts[j] == 0) && continue
                    v = neardistance(ds, i, centers, cs, j)
                    v < best && ((best, other) = (v, j))
                end
                own = neardistance(ds, i, centers, cs, a)
                others[i] = other
                gaps[i-lo+1] = other == a ? 0f0 : max(0f0, best - own)
                residual[i-lo+1] = own
            end
        end
        @inbounds for i in lo:hi
            j = labels[i]
            costs[j] += gaps[i-lo+1]
            errors[j] += residual[i-lo+1]
        end
        progress(hi, length(labels))
    end
    return (; costs, others, errors, counts = cs.counts)
end

"""
Two centers for one cluster and what the inertia falls by when they replace its
mean, the other clusters untouched. Scratch for one thread of [`splits`](@ref).
"""
struct Split
    mean::Vector{Float64}
    sum1::Vector{Float64}
    sum2::Vector{Float64}
    c1::Vector{Float32}
    c2::Vector{Float32}
end

Split(d::Integer) = Split(zeros(d), zeros(d), zeros(d), zeros(Float32, d), zeros(Float32, d))

sqnorm(v::AbstractVector) = sum(x -> abs2(Float64(x)), v)

"""
    split!(s, ds, idx; iterations) -> gain

A 2-means of the samples `idx`, started from the sample farthest from their mean
and the one farthest from that, left in `s.c1` and `s.c2`. Returns the error
around the mean minus the error around the two centers.
"""
function split!(s::Split, ds::Dataset, idx::AbstractVector{Int32}; iterations::Integer = 4)
    m = length(idx)
    m >= 2 || return 0.0
    points = ds.points
    fill!(s.mean, 0.0)
    for i in idx
        addsample!(s.mean, points, i, 1.0)
    end
    s.mean ./= m
    around = sqnorm(s.mean)
    whole = 0.0
    far = idx[1]
    reach = -1.0
    for i in idx
        dist = sqdist(ds, i, s.mean, around)
        whole += dist
        dist > reach && ((far, reach) = (i, dist))
    end
    sample!(s.c1, points, far)
    n1 = sqnorm(s.c1)
    other = idx[1]
    reach = -1.0
    for i in idx
        dist = sqdist(ds, i, s.c1, n1)
        dist > reach && ((other, reach) = (i, dist))
    end
    sample!(s.c2, points, other)
    halves = settle_split!(s, ds, idx, iterations)
    return isfinite(halves) ? whole - halves : 0.0
end

function settle_split!(s, ds, idx, iterations)
    m = length(idx)
    points = ds.points
    n1 = sqnorm(s.c1)
    n2 = sqnorm(s.c2)
    for _ in 1:iterations
        fill!(s.sum1, 0.0)
        fill!(s.sum2, 0.0)
        first = 0
        for i in idx
            if sqdist(ds, i, s.c1, n1) <= sqdist(ds, i, s.c2, n2)
                first += 1
                addsample!(s.sum1, points, i, 1.0)
            else
                addsample!(s.sum2, points, i, 1.0)
            end
        end
        (first == 0 || first == m) && return Inf
        @inbounds @simd for f in eachindex(s.c1)
            s.c1[f] = s.sum1[f] / first
            s.c2[f] = s.sum2[f] / (m - first)
        end
        n1 = sqnorm(s.c1)
        n2 = sqnorm(s.c2)
    end
    halves = 0.0
    for i in idx
        halves += min(sqdist(ds, i, s.c1, n1), sqdist(ds, i, s.c2, n2))
    end
    return halves
end

"Try a second split through the mean along the feature with the largest residual variance."
function split_axis!(s, ds::Dataset{<:AbstractMatrix}, idx, mean, iterations)
    length(idx) >= 2 || return 0.0
    scatter = s.sum1
    fill!(scatter,0.0)
    @inbounds for i in idx
        @simd for feature in eachindex(mean)
            scatter[feature] += abs2(Float64(ds.points[feature,i])-mean[feature])
        end
    end
    axis = argmax(scatter)
    scale = sqrt(scatter[axis]/length(idx))
    whole = sum(scatter)
    s.c1 .= mean
    s.c2 .= mean
    s.c1[axis] -= scale
    s.c2[axis] += scale
    halves = settle_split!(s,ds,idx,iterations)
    return isfinite(halves) ? whole-halves : 0.0
end

"""
    splits(ds, m; iterations) -> (; gains, first, second)

[`split!`](@ref) for every cluster: the gain of each, and the two centers as the
columns of `first` and `second`.
"""
function splits(ds::Dataset, m::Members; iterations::Integer = 4, axis_seeds::Bool = false,
                 first_side::Union{Nothing,Vector{Bool}} = nothing)
    first_side === nothing || length(first_side) == samples(ds) ||
        throw(DimensionMismatch("expected one split label per sample"))
    d = features(ds)
    k = length(m.offsets) - 1
    gains = zeros(Float64, k)
    first = Matrix{Float32}(undef, d, k)
    second = Matrix{Float32}(undef, d, k)
    bounds = round.(Int, range(0, k; length = nthreads() + 1))
    @threads for t in 1:nthreads()
        s = Split(d)
        axis = axis_seeds ? Split(d) : nothing
        @inbounds for j in bounds[t]+1:bounds[t+1]
            rows = members(m,j)
            gain = split!(s,ds,rows;iterations)
            pick = s
            if axis !== nothing
                alternate = split_axis!(axis,ds,rows,s.mean,iterations)
                if alternate > gain
                    pick = axis
                    gain = alternate
                end
            end
            gains[j] = gain
            first[:, j] = pick.c1
            second[:, j] = pick.c2
            if first_side !== nothing
                n1 = sqnorm(pick.c1)
                n2 = sqnorm(pick.c2)
                for i in rows
                    first_side[i] = sqdist(ds,i,pick.c1,n1) <= sqdist(ds,i,pick.c2,n2)
                end
            end
        end
    end
    return (; gains, first, second)
end

"""
    proposals(ds, labels, centers, ids, k; iterations, part) -> (; members, costs, others, gains, first, second)

What a swap is chosen from: the cost of removing each cluster and where its
samples would go ([`removalcosts`](@ref)) and, for each, the gain and the two
centers of splitting it ([`splits`](@ref)). The splits read the samples of a
cluster wherever they lie, so for a dataset larger than memory they are made
from its first `part` samples only, the gains scaled up to the whole; `members`
are then the members among those.
"""
function proposals(ds::Dataset, labels::Vector{Int32}, centers::Matrix{Float32},
                   ids::Matrix{Int32}, k::Integer; iterations::Integer = 4,
                   part::Integer = length(labels), cs::ClusterSums = ClusterSums(ds, labels, k))
    part = min(part, length(labels))
    m = Members(view(labels, 1:part), k)
    split = splits(ds, m; iterations)
    split.gains .*= length(labels) / part
    return (; members = m, removalcosts(ds, labels, centers, ids, k; cs)..., split..., slots = Base.OneTo(k))
end

"""
Choose split candidates by their residual error. Collect all samples of the
selected clusters in one file-order pass, within a fixed memory budget, then
run the same two-means as the in-memory solver on those complete clusters.
"""
function streamproposals(ds::Dataset{<:AbstractMatrix}, labels::Vector{Int32},
                         centers::Matrix{Float32}, ids::Matrix{Int32}, k::Integer;
                         iterations::Integer, window::Integer, part::Integer,
                         cs::ClusterSums = ClusterSums(ds, labels, k), stage = Returns(nothing))
    stage(:removal_costs, 0, length(labels))
    removal = removalcosts(ds, labels, centers, ids, k; window, cs,
                           progress = (done, total) -> stage(:removal_costs, done, total))
    chosen = select_split_clusters(removal.errors, removal.counts, part)
    cache, grouped, slots = collect_clusters(ds, labels, removal.counts, chosen; window, stage)
    stage(:fit_splits, 0, length(chosen))
    split = splits(cache, grouped; iterations)
    gains = zeros(Float64, k)
    gains[chosen] = split.gains
    return (; members = Members(labels, k), removal..., gains, split.first, split.second, slots)
end

function select_split_clusters(errors, counts, room)
    chosen = Int[]
    for j in sortperm(errors; rev = true)
        n = counts[j]
        2 <= n <= room || continue
        push!(chosen, j)
        room -= n
        room < 2 && break
    end
    return sort!(chosen)
end

function cluster_cache(ds, counts, chosen; window, keep_positions, workspace)
    slots = zeros(Int32, length(counts))
    for (slot, j) in enumerate(chosen)
        slots[j] = slot
    end
    offsets = cumsum(vcat(0, counts[chosen]))
    next = copy(offsets)
    d = features(ds)
    points = if workspace === nothing
        Matrix{Float32}(undef, d, offsets[end])
    else
        mktemp(workspace) do _, io
            scratch_matrix(io,Float32,(d,offsets[end]))
        end
    end
    positions = keep_positions ? Vector{Int32}(undef, offsets[end]) : nothing
    partition = if workspace === nothing
        nothing
    else
        # Append within ranges of adjacent clusters so each input window
        # touches a few contiguous spans of the scratch file. Members maps
        # each cluster back to its rows within those spans.
        rows = max(1,(128<<20) ÷ (d*sizeof(Float32)))
        starts = Int[0]
        buckets = Vector{Int32}(undef,length(chosen))
        for slot in eachindex(chosen)
            offsets[slot]-starts[end] >= rows && push!(starts,offsets[slot])
            buckets[slot] = length(starts)
        end
        (;buckets,starts,index=Vector{Int32}(undef,offsets[end]),
          destinations=Vector{Int32}(undef,window))
    end
    return (;points,slots,offsets,next,positions,partition)
end

function cache_cluster_window!(cache, labels, source, source_offset, lo, count)
    (;points,slots,next,positions,partition) = cache
    d = size(points,1)
    if partition === nothing
        @inbounds for i in 1:count
            row = lo+i-1
            slot = slots[labels[row]]
            slot == 0 && continue
            at = next[slot] += 1
            copyto!(points,d*(at-1)+1,source,source_offset+d*(i-1),d)
            positions === nothing || (positions[at] = row)
        end
    else
        (;buckets,starts,index,destinations) = partition
        # Reserve destinations in input order before copying independent rows.
        @inbounds for i in 1:count
            slot = slots[labels[lo+i-1]]
            at = Int32(0)
            if slot != 0
                at = starts[buckets[slot]] += 1
                index[next[slot] += 1] = at
            end
            destinations[i] = at
        end
        @threads for i in 1:count
            @inbounds begin
                at = destinations[i]
                at == 0 && continue
                copyto!(points,d*(at-1)+1,source,source_offset+d*(i-1),d)
                positions === nothing || (positions[at] = lo+i-1)
            end
        end
    end
    return nothing
end

function finish_cluster_cache(ds, cache)
    # Dense split distances don't need per-sample norms.
    data = Dataset(ds.name,cache.points,Float64[],0.0)
    index = cache.partition === nothing ? Int32.(1:cache.offsets[end]) : cache.partition.index
    grouped = Members(cache.offsets,index)
    return cache.positions === nothing ? (data,grouped,cache.slots) :
                                         (data,grouped,cache.slots,cache.positions)
end

function collect_clusters(ds, labels, counts, chosen; window, stage, keep_positions = false,
                          workspace::Union{Nothing,AbstractString} = nothing)
    n = length(labels)
    cache = cluster_cache(ds,counts,chosen;window=min(window,n),keep_positions,workspace)
    stage(:collect_splits,0,n)
    withpointreader(ds,min(window,n)) do reader
        for lo in 1:window:n
            count = min(window,n-lo+1)
            source, offset = pointwindow(ds,lo,count,reader)
            cache_cluster_window!(cache,labels,source,offset,lo,count)
            stage(:collect_splits,lo+count-1,n)
        end
    end
    return finish_cluster_cache(ds,cache)
end

"""
Exchange cheap clusters for splits of high-error clusters. Consider complete
clusters and keep each disappearing cluster's recipients distinct from the
clusters being split. The caller compares the new assignment with its
checkpoint before accepting the exchange.
"""
function redistribute!(dev, ds::Dataset{<:AbstractMatrix}, labels::Vector{Int32},
                       cs::ClusterSums, centers::Matrix{Float32}, graph::Matrix{Int32};
                       part::Integer = min(length(labels),8_000_000),
                       window::Integer = 1 << 20, iterations::Integer = 5,
                       margin::Real = 1, axis_seeds::Bool = true,
                       stage = Returns(nothing), workspace = nothing, cluster_errors = nothing,
                       seed_centers::Bool = false)
    n = length(labels)
    k = size(centers,2)
    if cluster_errors === nothing
        stage(:removal_costs,0,n)
        stats = graph_removal_costs(dev,ds,labels,centers,graph;workspace,
                                    progress=(done,total)->stage(:removal_costs,done,total))
        chosen = select_split_clusters(stats.errors,cs.counts,part)
        isempty(chosen) && return (;swaps=0,gain=0.0)
        cache, groups, _, positions = collect_clusters(ds,labels,cs.counts,chosen;
                                                       window,stage,workspace,keep_positions=true)
    else
        length(cluster_errors) == k || throw(DimensionMismatch("expected $k cluster errors"))
        chosen = select_split_clusters(cluster_errors,cs.counts,part)
        isempty(chosen) && return (;swaps=0,gain=0.0)
        removal_window = min(window,262_144,n)
        collection = cluster_cache(ds,cs.counts,chosen;
                                   window=removal_window,workspace,keep_positions=true)
        stage(:removal_and_collection,0,n)
        stats = graph_removal_costs(dev,ds,labels,centers,graph;window=removal_window,workspace,collect_errors=false,
                    collect_rows=(source,offset,lo,count)->cache_cluster_window!(collection,labels,source,offset,lo,count),
                    progress=(done,total)->stage(:removal_and_collection,done,total))
        cache, groups, _, positions = finish_cluster_cache(ds,collection)
    end
    stage(:fit_splits,0,length(chosen))
    first_side = Vector{Bool}(undef,samples(cache))
    fitted = splits(cache,groups;iterations,axis_seeds,first_side)
    stage(:fit_splits,length(chosen),length(chosen))
    remove = partialsortperm(stats.costs,1:min(k,4*length(chosen)))
    # A cluster's rows can only move to one of its graph neighbors. The GPU
    # accumulates that set as a bitmask while it computes the removal cost.
    recipients(j) = (slot > TOP ? Int32(j) : graph[slot,j] for slot in 1:TOP+1
                     if !iszero(stats.recipients[j] & (Int32(1) << (slot-1))))
    (;freed,reuse,swaps,gain) = pair_redistribution(stats.costs,chosen,fitted.gains,
                                                  remove,recipients,margin)
    swaps == 0 && return (;swaps,gain)
    stage(:apply_redistribution,0,n)
    for lo in 1:window:n
        hi = min(lo+window-1,n)
        @threads for i in lo:hi
            @inbounds freed[labels[i]] && (labels[i] = stats.others[i])
        end
        stage(:apply_redistribution,hi,n)
    end
    @threads for slot in eachindex(chosen)
        reuse[slot] == 0 && continue
        @inbounds for i in members(groups,slot)
            first_side[i] && (labels[positions[i]] = reuse[slot])
        end
        if seed_centers
            copyto!(view(centers,:,reuse[slot]),view(fitted.first,:,slot))
            copyto!(view(centers,:,chosen[slot]),view(fitted.second,:,slot))
        end
    end
    return (;swaps,gain)
end

function pair_redistribution(costs, chosen, gains, remove, recipients_for, margin)
    k = length(costs)
    freed = falses(k)
    protected = falses(k)
    splitting = falses(k)
    reuse = zeros(Int32,length(chosen))
    donors = sortperm(gains;rev=true)
    next = 1
    swaps = 0
    gain = 0.0
    unavailable(j) = freed[j] || protected[j] || splitting[j]
    @inbounds for j in remove
        unavailable(j) && continue
        recipients = recipients_for(j)
        any(r->r==j || freed[r] || splitting[r],recipients) && continue
        while next <= length(donors) && unavailable(chosen[donors[next]])
            next += 1
        end
        next > length(donors) && break
        cost = costs[j]
        gains[donors[next]] > margin*cost || break
        for rank in next:length(donors)
            selected = donors[rank]
            gains[selected] > margin*cost || break
            donor = chosen[selected]
            (unavailable(donor) || donor == j || donor in recipients) && continue
            reuse[selected] = j
            freed[j] = true
            splitting[donor] = true
            for r in recipients
                protected[r] = true
            end
            gain += gains[selected]-cost
            swaps += 1
            break
        end
    end
    return (;freed,reuse,swaps,gain)
end

"""
    swap!(centers, ds, labels, ids; margin, iterations, part) -> (; swaps, gain)

Move centers from where they are cheap to where they pay: the cluster that
costs least to remove gives its center to the cluster that gains most from a
split, as long as the gain is more than `margin` times the cost. Each cluster
takes part once, and a cluster that receives the samples of a removed one is
not removed itself, so the predicted gains add up: with the other centers fixed,
the inertia falls by at least `gain`.

`centers` are the means of `labels`, and `ids` each sample's list of near
centers.
"""
function swap!(centers::Matrix{Float32}, ds::Dataset, labels::Vector{Int32}, ids::Matrix{Int32};
               margin::Real = 1.0, iterations::Integer = 4, part::Integer = length(labels),
               window::Union{Nothing,Integer} = nothing,
               cs::ClusterSums = ClusterSums(ds, labels, size(centers, 2)), stage = Returns(nothing))
    k = size(centers, 2)
    p = window === nothing ? proposals(ds, labels, centers, ids, k; iterations, part, cs) :
        streamproposals(ds, labels, centers, ids, k; iterations, part, window, cs, stage)
    m = p.members
    byCost = sortperm(p.costs)
    byGain = sortperm(p.gains; rev = true)
    removed = falses(k)
    keep = falses(k)       # receives a removed cluster, or is split: stays
    split = falses(k)
    next = 1
    swaps = 0
    gain = 0.0
    offspring = zeros(Int32, k)
    @inbounds for r in byCost
        (keep[r] || split[r]) && continue
        any(i -> removed[p.others[i]], members(m, r)) && continue
        while next <= k && (removed[byGain[next]] || split[byGain[next]] || byGain[next] == r)
            next += 1
        end
        next <= k || break
        s = byGain[next]
        p.gains[s] > margin * p.costs[r] || break
        removed[r] = true
        split[s] = true
        keep[s] = true
        for i in members(m, r)
            keep[p.others[i]] = true
        end
        slot = p.slots[s]
        centers[:, r] = view(p.first, :, slot)
        centers[:, s] = view(p.second, :, slot)
        offspring[s] = r
        swaps += 1
        gain += p.gains[s] - p.costs[r]
    end
    return (; swaps, gain, offspring)
end

"""
Refit temporarily with extra centers seeded in high-error clusters, following
Fritzke's breathing k-means (arXiv:2006.15666). Rank the
enlarged clusters by removal cost, then settle again at the original count.
Keep each cycle only when the same rows have lower inertia.
"""
function region_rebalance(dev, ds::Dataset{Matrix{Float32}}, labels::Vector{Int32}, k::Integer;
                          fraction::Real = 0.1, cycles::Integer = 3, passes::Integer = 16,
                          seed::Integer = 1)
    n = samples(ds)
    k > 1 && n > k || return (; labels, inertia = inertia(ds, labels, k))
    0 < fraction <= 1 && cycles >= 0 && passes > 0 ||
        throw(ArgumentError("invalid regional refit budget"))
    extra = clamp(round(Int, fraction*k), 1, min(k,n-k))
    full_k = k + extra
    d = features(ds)
    norms = isempty(ds.norms) ? sqnorms(ds.points) : ds.norms
    normal = Assigner(dev, ds, k)
    try
        enlarged = Assigner(dev, ds, full_k)
        try
            centers = zeros(Float32,d,full_k)
            best = inertia(ds, labels, k)
            rng = Xoshiro(seed)
            for _ in 1:cycles
                sums = ClusterSums(ds,labels,k)
                means!(view(centers,:,1:k),sums)
                residuals = -sums.squares ./ max.(sums.counts,1)
                @inbounds for i in eachindex(labels)
                    residuals[labels[i]] += norms[i]
                end
                for (offset,j) in enumerate(partialsortperm(residuals,1:extra;rev=true))
                    @inbounds for f in 1:d
                        centers[f,k+offset] = muladd(0.01f0,randn(rng,Float32),centers[f,j])
                    end
                end
                fitted = lloyd!(centers,enlarged,ds;passes)
                ids = lists!(enlarged,centers)
                membership = Members(fitted.labels,full_k)
                costs = removalcosts(ds,fitted.labels,centers,ids,full_k)
                kept = trues(full_k)
                occupied = falses(full_k)
                left = extra
                order = sortperm(costs.costs)
                for j in order
                    occupied[j] && continue
                    members_j = members(membership,j)
                    any(i->costs.others[i]==j || !kept[costs.others[i]],members_j) && continue
                    kept[j] = false
                    for i in members_j
                        occupied[costs.others[i]] = true
                    end
                    left -= 1
                    iszero(left) && break
                end
                # Highly overlapping groups can exhaust disjoint recipients.
                # A fresh exact assignment judges the remaining removals.
                if left > 0
                    for j in order
                        kept[j] || continue
                        kept[j] = false
                        left -= 1
                        iszero(left) && break
                    end
                end
                reduced = lloyd!(centers[:,kept],normal,ds;passes)
                if reduced.inertia < best
                    labels = reduced.labels
                    best = reduced.inertia
                end
            end
            return (; labels, inertia = best)
        finally
            close(enlarged)
        end
    finally
        close(normal)
    end
end
