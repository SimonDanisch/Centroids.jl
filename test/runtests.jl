using Test, Random
using Random: randperm
import Mantle
import Centroids as CT

# A dataset small enough for the host to check everything: clumps in 24 dimensions.
function clumps(rng, n, d, k)
    means = 4f0 .* randn(rng, Float32, d, k)
    return means[:, rand(rng, 1:k, n)] .+ randn(rng, Float32, d, n)
end

hostinertia(points, labels, k) = sum(1:k) do j
    members = findall(==(j), labels)
    isempty(members) && return 0.0
    X = Float64.(points[:, members])
    sum(abs2, X .- sum(X; dims = 2) ./ length(members))
end

@testset "Centroids" begin
    rng = Xoshiro(7)
    points = clumps(rng, 6000, 24, 40)
    ds = CT.Dataset("clumps", points)
    dev = Mantle.Device()
    k = 70
    a = CT.Assigner(dev, ds, k)

    @testset "public input and output contract" begin
        tiny = CT.Dataset("tiny", Float32[1 3 6; 2 4 8])
        labels = Int32[1, 1, 2]
        @test CT.clustercenters(tiny, labels, 3) == Float32[2 6 0; 3 8 0]
        @test CT.inertia(tiny, labels, 3) ≈ 4.0
        @test_throws ArgumentError CT.Dataset("empty", zeros(Float32, 2, 0))
        @test_throws ArgumentError CT.Dataset("nonfinite", fill(Float32(NaN), 2, 1))
        @test_throws ArgumentError CT.inertia(tiny, Int32[1, 0, 2], 2)
        @test_throws ArgumentError CT.clustercenters(tiny, Int32[1, 3, 2], 2)
        @test_throws DimensionMismatch CT.inertia(tiny, Int32[1, 2], 2)
        @test_throws ArgumentError CT.solve(dev, tiny, 4)
        @test_throws ArgumentError CT.solve(dev, tiny, 2; seconds = -1)
        @test_throws ArgumentError CT.solve(dev, tiny, 2; labels = Int32[1, 0, 2])

        exact = CT.Assigner(dev, tiny, 2)
        try
            @test CT.assign!(exact, Float32[2 6; 3 8]) == labels
        finally
            close(exact)
        end
    end

    @testset "the inertia is that of the labels' means" begin
        labels = Int32.(rand(rng, 1:k, CT.samples(ds)))
        @test CT.inertia(ds, labels, k) ≈ hostinertia(points, labels, k) rtol = 1e-10
        cs = CT.ClusterSums(ds, labels, k)
        disk = CT.Dataset(ds.name, points, Float64[], ds.sqnorm)
        buffered = CT.ClusterSums(disk, labels, k; window = 1999)
        @test buffered.sums == cs.sums
        @test buffered.counts == cs.counts
        warmed, warm_sums = CT.warm_dataset(ds.name, ds.points, labels, k)
        @test warmed.sqnorm ≈ ds.sqnorm rtol = 1e-12
        @test warm_sums.sums == cs.sums
        @test warm_sums.counts == cs.counts
        other = Int32.(rand(rng, 1:k, CT.samples(ds)))
        @test CT.relabel!(cs, ds, labels, other) == count(labels .!= other)
        @test CT.inertia(ds, cs) ≈ hostinertia(points, other, k) rtol = 1e-10
    end

    @testset "the device lists the nearest centers in order" begin
        centers = CT.randomcenters(ds, k; rng)
        nn = CT.nearest!(a, centers)
        C = Float64.(centers)
        norms = vec(sum(abs2, C; dims = 1))
        for i in 1:97:CT.samples(ds)
            v = norms .- 2 .* (C' * Float64.(points[:, i]))
            want = partialsortperm(v, 1:CT.TOP)
            @test nn.ids[:, i] == want
            @test nn.values[:, i] ≈ v[want] rtol = 1e-4
        end
        @test nn.first == nn.ids[1, :]
    end

    @testset "partitioned selection preserves ties and partial tiles" begin
        queries = points[:, 1:139]
        centers = CT.randomcenters(ds, 197; rng = Xoshiro(26))
        tied = [1, 2, 34, 66, 98, 130, 162, 194, 195]
        for center in tied
            centers[:, center] = queries[:, 1]
        end
        scratch = 4 * Mantle.SGEMM_BM * cld(size(centers, 2), Mantle.SGEMM_BN) * Mantle.SGEMM_BN
        serial = CT.Assigner(dev, queries, size(centers, 2); scratch)
        split = CT.Assigner(dev, queries, size(centers, 2); scratch, selection_parts = 8)
        try
            expected = CT.nearest!(serial, centers)
            got = CT.nearest!(split, centers)
            @test expected.ids[:, 1] == tied[1:CT.TOP]
            @test got.ids == expected.ids
            @test got.values == expected.values
            @test got.first == expected.first
        finally
            close(split)
            close(serial)
        end
    end

    @testset "Hartigan's rounds only go down, to a fixed point" begin
        labels = CT.nearest!(a, CT.randomcenters(ds, k; rng)).first
        before = CT.inertia(ds, labels, k)
        scores = Float64[]
        r = CT.refine!(labels, a, ds; report = (round, score, rest...) -> push!(scores, score))
        @test issorted(scores; rev = true)
        @test r.inertia < before
        @test r.inertia ≈ hostinertia(points, r.labels, k) rtol = 1e-10
        # At the fixed point no single sample gains by moving anywhere at all.
        cs = CT.ClusterSums(ds, r.labels, k)
        gains = [CT.movegain(ds, i, cs, r.labels[i], j)
                 for i in 1:53:CT.samples(ds) for j in 1:k
                 if j != r.labels[i] && cs.counts[r.labels[i]] > 1]
        @test maximum(gains) <= 1e-6 * r.inertia

        collapsed = fill(Int32(1), CT.samples(ds))
        before = CT.inertia(ds, collapsed, k)
        filled = CT.refine!(collapsed, a, ds; seconds = 0, lists = r.ids)
        @test length(unique(filled.labels)) == k
        @test filled.inertia < before
    end

    @testset "the search does not end above its first fixed point" begin
        start = CT.nearest!(a, CT.randomcenters(ds, k; rng = Xoshiro(3))).first
        fixed = CT.refine!(copy(start), a, ds)
        found = CT.search!(copy(start), a, ds)
        @test found.inertia <= fixed.inertia
        @test found.inertia ≈ hostinertia(points, found.labels, k) rtol = 1e-10
        @test all(in(1:k), found.labels)
    end

    @testset "the lists and the nearest alone are the same pass" begin
        centers = CT.randomcenters(ds, k; rng = Xoshiro(11))
        nn = CT.nearest!(a, centers)
        @test CT.lists!(a, centers) == nn.ids
        @test CT.assign!(a, centers) == nn.first
    end

    @testset "streaming preserves the tail window and move order" begin
        centers = CT.randomcenters(ds, k; rng = Xoshiro(11))
        want = CT.lists!(a, centers)
        mktempdir() do folder
            mapped = CT.listbuffer(folder, CT.samples(ds))
            got = CT.streamlists(dev, ds, centers; window = 2048, ids = mapped)
            @test got === mapped
            @test got == want
            labels = want[1, :]
            resident = CT.refine!(copy(labels), a, ds; lists = want)
            streamed = CT.refine!(copy(labels), a, ds; lists = got, window = 1999)
            @test streamed.labels == resident.labels
            @test streamed.inertia == resident.inertia

            graph = CT.centergraph(dev, centers)
            expected = CT.expand(ds, centers, want, graph; wide = true)
            @test CT.expand(ds, centers, got, graph; wide = true, out = got, window = 1777) == expected

            means = CT.means!(similar(centers), CT.ClusterSums(ds, labels, k))
            resident_splits = CT.proposals(ds, labels, means, want, k)
            streamed_splits = CT.streamproposals(ds, labels, means, want, k;
                                                 iterations = 4, window = 1999, part = length(labels))
            @test streamed_splits.gains == resident_splits.gains
            @test streamed_splits.costs == resident_splits.costs

            first = CT.children(CT.ClusterSums(ds, labels, k).counts, 2k)
            children = CT.seeds(ds, labels, first; rng = Xoshiro(37))
            resident_children = CT.seedlloyd!(copy(children), ds, labels, first, 2, Returns(nothing))
            mapped_ds = CT.Dataset(ds.name, ds.points, Float64[], ds.sqnorm)
            @test CT.seedlloyd!(copy(children), mapped_ds, labels, first, 2, Returns(nothing);
                                window = 1999) == resident_children

            saved = copy(labels)
            CT.parentlists!(mapped, saved, graph; window = 1999, report = Returns(nothing))
            @test mapped[1, :] == saved
            @test all(i -> all(j -> j == saved[i] || j in view(graph, :, saved[i]),
                               view(mapped, :, i)), eachindex(saved))
            if CT.cansearchondevice(dev)
                if CT.KI.supports_atomics(dev)
                    fitted = CT.deviceseedlloyd!(dev, copy(children), mapped_ds, labels, first, 2,
                                                Returns(nothing); window = 1999)
                    @test fitted ≈ resident_children rtol = 1e-5
                end
                inherited = CT.inherit(ds, resident_children, mapped, first)
                device_inherited = CT.deviceinherit(dev, ds, resident_children, mapped, first; window = 1999)
                @test CT.inertia(ds, device_inherited[1, :], 2k) ≈
                      CT.inertia(ds, inherited[1, :], 2k) rtol = 1e-8
                expanded = CT.expand(ds, centers, want, graph; steps = 3)
                device_expanded = CT.deviceexpand(dev, ds, centers, want, graph; steps = 3, window = 1999)
                @test CT.inertia(ds, device_expanded[1, :], k) ≈
                      CT.inertia(ds, expanded[1, :], k) rtol = 1e-8

                first_graph = copy(graph)
                second_graph = copy(graph)
                first_graph[5:end,:] .= k+1
                second_graph[1:4,:] .= k+1
                vertices = CT.Dataset("centers",centers)
                combined = CT.merge(vertices,centers,first_graph,second_graph)
                for _ in 1:2
                    combined = CT.expand(vertices,centers,combined,combined)
                end
                @test CT.finishcentergraph(dev,centers,first_graph,second_graph;window=7) == combined
            end
        end
    end

    if CT.KI.supports_float64(dev) && CT.KI.supports_atomics(dev)
        @testset "GPU reservations preserve exact cluster sums" begin
            centers = CT.randomcenters(ds, k; rng = Xoshiro(37))
            ids = CT.lists!(a, centers)
            labels = ids[1, :]
            sums = CT.ClusterSums(ds, labels, k)
            CT.reviveempty!(labels, sums, ds)
            CT.means!(centers, sums)
            sweep = CT.devicesweeper(dev, sums, centers, 417, length(labels))
            try
                result = CT.devicesweep!(sweep, ds, ids, labels)
                exact = CT.ClusterSums(ds, labels, k)
                @test result.moves > 0
                @test exact.counts == Array(Mantle.storage(sweep.counts))
                @test exact.sums ≈ Array(Mantle.storage(sweep.sums)) rtol = 1e-12
                @test result.score ≈ CT.inertia(ds, exact) rtol = 1e-12
                @test result.score < CT.inertia(ds, sums)
                stages = Symbol[]
                unchanged = CT.refine!(copy(labels), a, ds; seconds = 0, lists = ids,
                    initial_sums = exact, stage = (phase, _, _) -> push!(stages, phase))
                @test unchanged.labels == labels
                @test unchanged.inertia == CT.inertia(ds, exact)
                @test isempty(stages)
            finally
                CT.closedevicesweeper(sweep)
            end
        end

        @testset "resident graph labels preserve the order of reservations" begin
            centers = CT.randomcenters(ds, k; rng = Xoshiro(39))
            baseline = CT.assign!(a, centers)
            sums = CT.ClusterSums(ds, baseline, k)
            CT.reviveempty!(baseline, sums, ds)
            CT.means!(centers, sums)
            graph = CT.centergraph(dev, centers)
            hops = CT.cansearchondevice(dev) ? 2 : 0
            streamed, resident = map((false,true)) do on_device
                labels = copy(baseline)
                sweep = CT.devicesweeper(dev, sums, centers, 417, length(labels);
                                        graph, hops, resident=on_device)
                try
                    result = CT.devicesweep!(sweep, ds, nothing, labels)
                    (; result,labels)
                finally
                    CT.closedevicesweeper(sweep)
                end
            end
            @test resident.labels == streamed.labels
            @test resident.result == streamed.result
            @test resident.result.score ≈ CT.inertia(ds, resident.labels, k) rtol=1e-12
        end
    end

    @testset "Lloyd's passes on the device end at a fixed point" begin
        centers = CT.randomcenters(ds, k; rng = Xoshiro(5))
        scores = Float64[]
        r = CT.lloyd!(centers, a, ds; report = (pass, score, rest...) -> push!(scores, score))
        @test issorted(scores; rev = true)
        @test CT.assign!(a, centers) == r.labels
        @test r.inertia ≈ hostinertia(points, r.labels, k) rtol = 1e-10
    end

    @testset "alternate split seeds keep the best fit" begin
        subset = CT.Dataset("split seeds",points[:,1:191])
        labels = Int32.(mod1.(1:191,3))
        membership = CT.Members(labels,3)
        initial = CT.splits(subset,membership)
        first_side = Vector{Bool}(undef,CT.samples(subset))
        alternate = CT.splits(subset,membership;axis_seeds=true,first_side)
        @test all(alternate.gains .>= initial.gains)
        counts = diff(membership.offsets)
        ram = CT.collect_clusters(subset,labels,counts,[1,3];window=57,stage=Returns(nothing),keep_positions=true)
        mktempdir() do workspace
            disk = CT.collect_clusters(subset,labels,counts,[1,3];window=57,stage=Returns(nothing),
                                       workspace,keep_positions=true)
            @test disk[2].offsets == ram[2].offsets
            @test disk[1].points[:,disk[2].index] == ram[1].points
            @test disk[4][disk[2].index] == ram[4]
        end
        new_centers = hcat(alternate.first,alternate.second)
        for cluster in 1:3
            original = CT.members(membership,cluster)
            middle = CT.clustercenters(subset,Int32.(mod1.(1:191,3)),3)[:,cluster]
            before = sum(i->CT.sqdist(subset,i,middle,0.0),original)
            after = sum(i->min(CT.sqdist(subset,i,view(new_centers,:,cluster),0.0),
                              CT.sqdist(subset,i,view(new_centers,:,cluster+3),0.0)),original)
            @test alternate.gains[cluster] ≈ before-after rtol=1e-10
            @test all(i->first_side[i] == (CT.sqdist(subset,i,view(new_centers,:,cluster),0.0) <=
                                         CT.sqdist(subset,i,view(new_centers,:,cluster+3),0.0)),original)
        end
    end

    @testset "an incompatible removal does not discard a later split" begin
        costs = [Inf,Inf,1.0,2.0,Inf]
        recipients(j) = (j == 3 ? 1 : 5,)
        plan = CT.pair_redistribution(costs,[1,2],[10.0,0.5],[3,4],recipients,1.0)
        @test plan.reuse == Int32[4,0]
        @test plan.gain == 8.0
    end

    if CT.canwarmondevice(dev)
        @testset "warm statistics share one device pass" begin
            primary = Int32.(mod1.(1:size(points,2),k))
            secondary = Int32.(mod1.(1:size(points,2),13))
            cluster_errors = zeros(k)
            loaded, fine, coarse = CT.device_warm_dataset(dev,"two assignments",points,primary,k,
                                                           (secondary,13);window=417,cluster_errors)
            @test loaded.sqnorm ≈ ds.sqnorm rtol=1e-12
            for (sums, labels, groups) in ((fine,primary,k),(coarse,secondary,13))
                exact = CT.ClusterSums(ds,labels,groups)
                @test sums.counts == exact.counts
                @test sums.sums ≈ exact.sums rtol=1e-12
            end
            @test sum(cluster_errors) ≈ CT.inertia(ds,fine) rtol=1e-12
            if CT.KI.supports_atomics(dev)
                chosen = CT.select_split_clusters(cluster_errors,fine.counts,1000)
                cache = CT.cluster_cache(ds,fine.counts,chosen;window=417,keep_positions=true,workspace=nothing)
                graph = repeat(reshape(Int32.(1:CT.TOP),:,1),1,k)
                graph[:,1] .= 1
                removal = CT.graph_removal_costs(dev,ds,primary,CT.clustercenters(ds,primary,k),graph;window=417,
                    collect_rows=(source,offset,lo,count)->CT.cache_cluster_window!(cache,primary,source,offset,lo,count))
                masks = zeros(Int32,k)
                for i in eachindex(primary)
                    from, to = primary[i], removal.others[i]
                    slot = from == to ? CT.TOP+1 : findfirst(==(to),view(graph,:,from))
                    masks[from] |= Int32(1) << (slot-1)
                end
                @test removal.recipients == masks
                costs_only = CT.graph_removal_costs(dev,ds,primary,CT.clustercenters(ds,primary,k),graph;
                                                     window=417,collect_errors=false)
                @test costs_only.errors === nothing
                @test costs_only.others == removal.others
                @test costs_only.recipients == removal.recipients
                @test costs_only.costs ≈ removal.costs
                shared = CT.finish_cluster_cache(ds,cache)
                separate = CT.collect_clusters(ds,primary,fine.counts,chosen;
                                              window=417,stage=Returns(nothing),keep_positions=true)
                @test shared[1].points == separate[1].points
                @test shared[4] == separate[4]

                compact = CT.Dataset("split seeds",Float32[0 0 0 10 10 10 20 20 20 20 20 21])
                compact_labels = Int32[1,1,1,1,1,1,2,2,3,3,3,4]
                sums = CT.ClusterSums(compact,compact_labels,4)
                centers = CT.clustercenters(compact,compact_labels,4)
                before = CT.inertia(compact,sums)
                compact_graph = repeat(reshape(Int32[1,2,3,4,0,0,0,0],:,1),1,4)
                exchange = CT.redistribute!(dev,compact,compact_labels,sums,centers,compact_graph;
                                             part=12,seed_centers=true)
                @test exchange.swaps == 1
                @test CT.inertia(compact,compact_labels,4) < before
                @test 0f0 in centers && 10f0 in centers
            end
        end

        @testset "cell label transfer restores the original row order" begin
            order = shuffle(Xoshiro(72), Int32.(1:763))
            labels = Int32.(mod1.(1:length(order),43))
            grouped = Mantle.Buffer(dev,Int32,(length(labels),))
            try
                CT.transfer_cell_labels!(dev,grouped,labels,order,Val(true),Returns(nothing);on_device=true)
                @test Array(Mantle.storage(grouped)) == labels[order]
                restored = zeros(Int32,length(labels))
                CT.transfer_cell_labels!(dev,grouped,restored,order,Val(false),Returns(nothing);on_device=true)
                @test restored == labels
            finally
                Mantle.free!(grouped)
            end
        end

        @testset "online cell moves keep the grouped sums consistent" begin
            points16 = Float16.(points[:,1:917])
            local_ds = CT.Dataset("online cells",Float32.(points16))
            local_k = 11
            shape = Mantle.MatrixShape(Float16,Float32,Mantle.GEMM_TILE,Mantle.GEMM_TILE,
                                      Mantle.GEMM_TILE,Mantle.SubgroupScope())
            for fused in (Mantle.supports(dev,shape) ? (false,true) : (false,))
                labels = Int32.(mod1.(1:CT.samples(local_ds),local_k))
                coarse = Int32.(mod1.(1:length(labels),3))
                centers = CT.randomcenters(local_ds,local_k; rng=Xoshiro(119))
                history = Float64[]
                neighbor_passes = CT.cansearchondevice(dev) ? 1 : 0
                mktempdir() do workspace
                    CT.cellstream_assign!(dev,local_ds,labels,centers,coarse,
                        CT.clustercenters(local_ds,coarse,3),workspace;
                        probes=3,window=128,online_passes=3,cooperative=fused,fused,
                        bake_cells=fused,bake_upload=fused,compact_tiles=fused,vectorized_tiles=fused,
                        buffered_rows=fused,neighbor_passes,
                        trace=(_,score)->push!(history,score))
                end
                @test length(history) == 4+neighbor_passes
                @test all(diff(history) .<= 1e-8)
                @test history[end] < first(history)
                @test history[end] ≈ CT.inertia(local_ds,labels,local_k) rtol=1e-11
            end
            if Mantle.supports(dev,shape)
                centers = zeros(Float32,16,777)
                centers[1,:] .= 1:size(centers,2)
                expected = Int32.(777:-1:571)
                grouped = Float16.(centers[:,expected])
                rows = CT.Members(vcat(fill(Int32(1),137),fill(Int32(2),70)),3)
                groups = CT.Members(fill(Int32(1),size(centers,2)),3)
                near = reshape(Int32[1,2,3],1,3)
                expected[138:end] .= 1
                for optimized in (false,true)
                    labels = fill(Int32(1),size(grouped,2))
                    CT.cellstream_assign!(dev,labels,grouped,rows,centers,groups,near;
                                          cooperative=true,fused=true,compact_tiles=optimized,
                                          vectorized_tiles=optimized)
                    @test labels == expected
                end
            end
        end
    end

    @testset "streamed EMA labels preserve row order through the tail window" begin
        tiny = CT.Dataset("EMA tail", points[:,1:917])
        count = 29
        exact = CT.Assigner(dev,tiny,count)
        try
            variants = CT.cansearchondevice(dev) && CT.KI.supports_atomics(dev) ? (false,true) : (false,)
            for cost_based_revival in variants
                centers = CT.randomcenters(tiny,count; rng = Xoshiro(40))
                labels = zeros(Int32,CT.samples(tiny))
                steps = Tuple{Int,Int}[]
                CT.ema_train!(dev,tiny,centers;epochs=2,batch=223,streamed=true,labels,cost_based_revival,
                              progress=(epoch,done,_)->push!(steps,(epoch,done)))
                @test labels == CT.assign!(exact,centers)
                @test steps[end-4:end] == [(3,223), (3,446), (3,669), (3,892), (3,917)]
            end
        finally
            close(exact)
        end
    end

    if Sys.islinux()
        @testset "prefetched EMA windows preserve shuffled reads and the tail" begin
            rows = 128
            source = reshape(Float32.(1:8*611),8,:)
            prefetch_data = CT.Dataset("prefetch fixture",source)
            starts = [257,1,513,129,385]
            mktemp() do _, io
                write(io,source)
                flush(io)
                reader = (;fd=fd(io),buffer=Vector{Float32}(undef,8rows))
                alternate = (;reader.fd,buffer=similar(reader.buffer))
                CT.eachpointwindow(prefetch_data,rows,starts,reader,alternate) do _,lo,count,input,offset
                    @test view(vec(input),offset:offset+8count-1) == vec(view(source,:,lo:lo+count-1))
                end
            end
        end
    end

    tile = Mantle.GEMM_TILE
    shape = Mantle.MatrixShape(Float16,Float32,tile,tile,tile,Mantle.SubgroupScope())
    if Mantle.supports(dev,shape) && CT.cansearchondevice(dev) && CT.KI.supports_atomics(dev)
        @testset "cooperative EMA searches every center tile and the final row window" begin
            k = 129
            centers = reshape(Float32.(0:k-1),1,k)
            repeated = CT.Dataset("EMA cooperative tiles",repeat(centers,1,3))
            for streamed in (false,true)
                labels = zeros(Int32,CT.samples(repeated))
                CT.ema_train!(dev,repeated,copy(centers);epochs=2,batch=100,streamed,labels,
                              cooperative=true,cost_based_revival=true)
                @test labels == repeat(Int32.(1:k),3)
            end
            home = Int32.(ifelse.(repeated.points[1,:] .< 64,1,2))
            groups = CT.Members(home,2)
            codebook = CT.Members(home[1:k],2)
            probes = Int32[1 2; 2 1]
            grouped = Float16.(repeated.points[:,groups.index])
            labels = zeros(Int32,CT.samples(repeated))
            CT.grouped_ema_train!(dev,labels,grouped,groups,copy(centers),codebook,probes;
                                  epochs=2,batch=64,window=64,merge_span=1,split_tiles=2,
                                  compact_candidates=true)
            @test labels == repeat(Int32.(1:k),3)
            query_groups = CT.Members([min(3,Int(x)÷32+1) for x in vec(repeated.points)],3)
            queries = Float16.(repeated.points[:,query_groups.index])
            neighbors = Int32[1 1 2; 2 2 1]
            mktemp() do _, reader
                write(reader,queries)
                flush(reader)
                fill!(labels,0)
                CT.grouped_ema_train!(dev,labels,queries,query_groups,copy(centers),codebook,neighbors;
                                      epochs=2,batch=64,window=64,grouped_reader=reader,
                                      coarse_centers=reshape(Float32[32,96],1,:),home_neighbors=probes,
                                      revive_every=5)
                @test labels == repeat(Int32.(1:k),3)
            end
            warm = repeat(Int32.(1:k),3)
            codebook_copy = copy(centers)
            epoch_errors = Float64[]
            CT.grouped_ema_train!(dev,warm,queries,query_groups,codebook_copy,codebook,Int32[1 2 2];
                                  epochs=1,batch=64,window=64,keep_existing=true,retain_fit_labels=true,
                                  epoch_trace=(_,_,error)->push!(epoch_errors,error),adjust_exposure=true)
            @test warm == repeat(Int32.(1:k),3)
            @test codebook_copy ≈ centers rtol=2eps(Float32)
            @test length(epoch_errors) == 1 && 0 <= only(epoch_errors) <= 1e-8

            warm[66] = 65
            graph = Int32[clamp(j + (isodd(p) ? -1 : 1),1,k) for p in 1:CT.TOP, j in 1:k]
            CT.grouped_ema_train!(dev,warm,queries,query_groups,copy(centers),codebook,Int32[1 1 1];
                                  epochs=1,batch=64,window=64,keep_existing=true,retain_fit_labels=true,
                                  graph_candidates=graph,graph_hops=1)
            @test warm == repeat(Int32.(1:k),3)

            # Most lanes update the same center, with a minority and a short tail.
            shared_labels = Int32[iszero(i%8) ? 2 : 1 for i in 1:119]
            shared_points = reshape(Float16[2j+i%4/4 for (i,j) in enumerate(shared_labels)],1,:)
            shared_groups = CT.Members(ones(Int32,119),1)
            shared_codebook = CT.Members(ones(Int32,2),1)
            fitted_centers = Float32[2 4]
            fitted_labels = similar(shared_labels)
            CT.grouped_ema_train!(dev,fitted_labels,shared_points,shared_groups,fitted_centers,
                                  shared_codebook,ones(Int32,1,1);epochs=1,batch=64,window=64,
                                  combine_sums=true)
            @test fitted_labels == shared_labels
            expected_centers = CT.clustercenters(CT.Dataset("shared EMA sums",Float32.(shared_points)),
                                                 shared_labels,2)
            @test fitted_centers ≈ expected_centers rtol=2eps(Float32)

            file_centers = zeros(Float32,96,4)
            file_centers[1,:] = Float32[1,3,5,7]
            file_labels = Int32[mod1(i,4) for i in 1:131]
            file_rows = CT.Dataset("file-order EMA tail",file_centers[:,file_labels])
            for shuffle_windows in (false,true)
                file_trial = copy(file_labels)
                fitted = copy(file_centers)
                file_trial[end] = Int32(1)
                score_out = Ref{Union{Nothing,CT.ClusterSums}}(nothing)
                CT.pointstream_ema_train!(dev,file_rows,file_trial,fitted;
                                         epochs=2,batch=128,anchors=2,probes=2,window=64,
                                         shuffle_windows,score_out)
                @test file_trial == file_labels
                @test fitted == CT.clustercenters(file_rows,file_labels,4)
                lanes = CT.KI.sub_group_size(dev)
                if CT.paired_point_probes(dev,lanes) && CT.KI.supports_shuffle(dev,Int32) && CT.canwarmondevice(dev)
                    expected = CT.ClusterSums(file_rows,file_labels,4)
                    @test score_out[].counts == expected.counts
                    @test score_out[].sums == expected.sums
                end
            end
        end
    end

    if CT.cansearchondevice(dev)
        @testset "point probes choose coarse groups separately for each row" begin
            probe_centers = reshape(Float32[0,2,8,10],1,:)
            probe_anchors = reshape(Float32[1,9],1,:)
            probe_points = reshape(Float16[0,2,8,10,9.75],1,:)
            probe_groups = CT.Members(Int32[1,1,1,2,1],2)
            probe_center_groups = CT.Members(Int32[1,1,2,2],2)
            probe_grouped = probe_points[:,probe_groups.index]
            probe_reader = IOBuffer(collect(reinterpret(UInt8,vec(probe_grouped))))
            probe_labels = Int32[1,1,1,3,2]
            CT.point_probe_sweep!(dev,probe_labels,probe_grouped,probe_groups,probe_centers,probe_anchors,
                                  probe_center_groups,Int32[1 2; 2 1];probes=1,window=2,grouped_reader=probe_reader)
            @test probe_labels == Int32[1,2,3,4,4]
        end
    end
    if CT.cansearchondevice(dev) && CT.KI.supports_atomics(dev)
        @testset "point probes accept a move that improves both fitted means" begin
            move_points = reshape(Float32[0,5,8,8],1,:)
            move_labels = Int32[1,1,2,2]
            move_sums = CT.ClusterSums(CT.Dataset("point probe move",move_points),move_labels,2)
            move_centers = CT.means!(zeros(Float32,1,2),move_sums)
            move_groups = CT.Members(fill(Int32(1),4),1)
            move_center_groups = CT.Members(Int32[1,2],2)
            CT.point_probe_sweep!(dev,move_labels,Float16.(move_points),move_groups,move_centers,
                                  move_centers,move_center_groups,reshape(Int32[1,2],2,1);
                                  probes=2,window=2,online_sums=move_sums)
            @test move_labels == Int32[1,2,2,2]
        end
        probe_shape = Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope())
        if Mantle.supports(dev,probe_shape) && CT.KI.sub_group_size(dev) in (32,64)
            @testset "cooperative probes preserve the fitted-mean move and tail rows" begin
                tile_points = zeros(Float32,96,7)
                tile_points[1,:] = Float32[0,0,5,5,8,8,8]
                tile_labels = Int32[1,1,1,1,2,2,2]
                tile_sums = CT.ClusterSums(CT.Dataset("cooperative probe move",tile_points),tile_labels,2)
                tile_centers = CT.means!(zeros(Float32,96,2),tile_sums)
                tile_groups = CT.Members(fill(Int32(1),7),1)
                tile_center_groups = CT.Members(Int32[1,2],2)
                CT.point_probe_sweep!(dev,tile_labels,Float16.(tile_points),tile_groups,tile_centers,
                                      tile_centers,tile_center_groups,reshape(Int32[1,2],2,1);
                                      probes=2,window=6,online_sums=tile_sums,cooperative=true,retries=1)
                @test tile_labels == Int32[1,1,2,2,2,2,2]
            end
        end
    end

    @testset "single swaps to Lloyd's fixed point do not end above their start" begin
        centers = CT.randomcenters(ds, 12; rng = Xoshiro(9))
        few = CT.Assigner(dev, ds, 12)
        start = CT.lloyd!(centers, few, ds)
        found = CT.scan!(copy(start.labels), few, ds; seconds = 20)
        @test found.inertia <= start.inertia
        @test found.inertia ≈ hostinertia(points, found.labels, 12) rtol = 1e-10
        close(few)
    end

    @testset "solve from scratch, fewer clusters than the device lists" begin
        r = CT.solve(dev, ds, 5; seconds = 2)
        @test r.inertia ≈ hostinertia(points, r.labels, 5) rtol = 1e-10
        @test sort(unique(r.labels)) == 1:5
    end
    close(a)

    @testset "a k-d tree lists what the device lists" begin
        flat = CT.Dataset("flat", clumps(Xoshiro(2), 5000, 3, 30))
        centers = CT.randomcenters(flat, 90; rng = Xoshiro(4))
        device = CT.Assigner(dev, flat, 90)
        host = CT.TreeAssigner(flat, 90)
        want = CT.nearest!(device, centers)
        got = CT.nearest!(host, centers)
        # Equal distances may come in either order: compare the distances, and the ids where they differ.
        @test got.values ≈ want.values rtol = 1e-3 atol = 1e-3
        @test count(got.ids .!= want.ids) <= 0.001 * length(want.ids)
        @test CT.lists!(host, centers) == got.ids
        @test CT.assign!(host, centers) == got.first
        close(device)
        # Fewer centers than the lists are long: the rest names no center.
        tiny = CT.nearest!(CT.TreeAssigner(flat, 3), centers[:, 1:3])
        @test all(tiny.ids[4:end, :] .== 4)
        @test all(in(1:3), tiny.ids[1:3, :])
        # Whoever is faster here, the solver works through it.
        r = CT.solve(dev, flat, 40; seconds = 3)
        @test r.inertia ≈ hostinertia(flat.points, r.labels, 40) rtol = 1e-10
        @test r.tree isa Bool && r.lloyd isa Bool
    end

    @testset "two levels list a subset, and merged lists lose nothing" begin
        centers = CT.randomcenters(ds, k; rng = Xoshiro(13))
        exact = CT.Assigner(dev, ds, k)
        want = CT.lists!(exact, centers)
        close(exact)
        graph = CT.centergraph(dev, centers)
        # Probing every cell exercises the shared tile, including its partial
        # query batches, against the exact center graph.
        tiled = CT.tiledcentergraph(dev, centers; cells = 12, probes = 12)
        @test tiled == graph
        two = CT.TwoLevelAssigner(dev, ds, k; cells = 12, probes = 3, rows = 256)
        got = CT.nearest!(two, centers)
        @test all(in(1:k+1), got.ids)
        @test CT.lists!(two, centers) == got.ids
        @test CT.assign!(two, centers) == got.first
        # Whatever it lists is listed nearest first, with the true distances.
        C = Float64.(centers)
        for i in 1:211:CT.samples(ds)
            listed = filter(<=(k), got.ids[:, i])
            dist = [sum(abs2, Float64.(points[:, i]) .- C[:, j]) for j in listed]
            @test issorted(dist; lt = (x, y) -> x < y - 1e-3)
        end
        # It finds most of the nearest centers, not all; merged with the exact lists it has all.
        @test 0.5 < count(got.first .== want[1, :]) / CT.samples(ds) <= 1
        # Two ways of computing a distance may order near-equal centers differently, so
        # compare what is listed, and how near the first is, not the order.
        gap(i, j) = sum(abs2, Float64.(points[:, i]) .- C[:, j])
        merged = CT.renew(two, ds, centers, want)
        @test all(gap(i, merged[1, i]) <= gap(i, want[1, i]) * (1 + 1e-5) for i in 1:CT.samples(ds))
        same = CT.merge(ds, centers, want, want)
        @test all(sort(same[:, i]) == sort(want[:, i]) for i in 1:CT.samples(ds))
        close(two)
    end

    @testset "sparse samples give what their dense copy gives" begin
        rng = Xoshiro(21)
        d, n, kk = 400, 3000, 25
        # Each sample: a few features of its clump's pattern, unit norm.
        patterns = [sort(randperm(rng, d)[1:30]) for _ in 1:12]
        ptr = [0]
        index = Int32[]
        value = Float32[]
        for i in 1:n
            features = sort(unique(vcat(rand(rng, patterns[mod1(i, 12)], 10), rand(rng, 1:d, 2))))
            x = rand(rng, Float32, length(features)) .+ 0.5f0
            x ./= sqrt(sum(abs2, x))
            append!(index, features)
            append!(value, x)
            push!(ptr, length(index))
        end
        sparse = CT.Dataset("sparse", CT.SparseSamples(d, ptr, index, value))
        full = zeros(Float32, d, n)
        for i in 1:n, z in ptr[i]+1:ptr[i+1]
            full[index[z], i] = value[z]
        end
        dense = CT.Dataset("dense", full)
        @test sparse.norms ≈ dense.norms
        labels = Int32.(rand(rng, 1:kk, n))
        @test CT.inertia(sparse, labels, kk) ≈ CT.inertia(dense, labels, kk) rtol = 1e-10
        # Moves keep the sums and their squared norms in step with a fresh count.
        cs = CT.ClusterSums(sparse, labels, kk)
        other = copy(labels)
        other[1:40] .= Int32.(rand(rng, 1:kk, 40))
        CT.relabel!(cs, sparse, labels, other)
        fresh = CT.ClusterSums(sparse, other, kk)
        @test cs.sums ≈ fresh.sums atol = 1e-9
        @test cs.squares ≈ fresh.squares rtol = 1e-9
        @test CT.inertia(sparse, cs) ≈ CT.inertia(dense, other, kk) rtol = 1e-9
        @test CT.movegain(sparse, 7, fresh, other[7], mod1(other[7] + 1, kk)) ≈
              CT.movegain(dense, 7, CT.ClusterSums(dense, other, kk), other[7], mod1(other[7] + 1, kk)) rtol = 1e-6 atol = 1e-9
        # The lists are those of the device on the dense copy.
        centers = CT.randomcenters(sparse, kk; rng = Xoshiro(3))
        @test centers == CT.randomcenters(dense, kk; rng = Xoshiro(3))
        host = CT.SparseAssigner(sparse, kk)
        device = CT.Assigner(dev, dense, kk)
        got = CT.nearest!(host, centers)
        want = CT.nearest!(device, centers)
        @test got.values ≈ want.values rtol = 1e-3 atol = 1e-3
        @test count(got.ids .!= want.ids) <= 0.01 * length(want.ids)
        @test CT.assign!(host, centers) == got.first
        close(device)
        # And the solver runs through, ending on a labelling whose score is the dense one's.
        r = CT.solve(dev, sparse, kk; seconds = 4)
        @test CT.inertia(dense, r.labels, kk) ≈ r.inertia rtol = 1e-9
        @test r.inertia < CT.inertia(sparse, CT.assign!(host, centers), kk)
    end
end
