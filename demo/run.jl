using Centroids, Mantle
using Printf: @printf
using Random: Xoshiro

function synthetic_dataset()
    rng = Xoshiro(42)
    features, samples, clusters = 96, 32_768, 64
    means = 3f0 .* randn(rng, Float32, features, clusters)
    labels = rand(rng, 1:clusters, samples)
    points = means[:, labels] .+ 0.7f0 .* randn(rng, Float32, features, samples)
    return Centroids.Dataset("Synthetic embeddings", points), clusters
end

# Select the recorded GPU distance pass even when the auto selector would
# choose a CPU tree on a small demo.
gpu_lister(device, dataset, clusters; seconds) = Centroids.Assigner(device, dataset, clusters)

function profile_assignment(device, dataset, centers)
    assigner = Centroids.Assigner(device, dataset.points, size(centers, 2); profile = true)
    try
        expected = Centroids.assign!(assigner, centers)
        durations = map(1:9) do _
            seconds = @elapsed labels = Centroids.assign!(assigner, centers)
            @assert labels == expected
            seconds
        end
        @printf("Warm assignment  %.2f ms wall per replay (median of %d)\n",
                1000 * sort!(durations)[5], length(durations))
        passes = filter(pass -> isfinite(pass.gpu_ms), Mantle.timings(assigner.plan))
        if !isempty(passes)
            println("Mantle pass timings (median GPU time)")
            for pass in passes
                @printf("  %-30s %8.3f ms\n", pass.name, pass.gpu_ms)
            end
        end
    finally
        close(assigner)
    end
    return nothing
end

function run_demo(args = ARGS)
    profile = "--profile" in args
    paths = filter(!=("--profile"), args)
    length(paths) <= 1 || throw(ArgumentError("usage: run.jl [--profile] [INERTIA_DATA_DIR]"))
    dataset, clusters, budget = if isempty(paths)
        synthetic, k = synthetic_dataset()
        synthetic, k, 3
    else
        Centroids.Dataset("deep_1M"; dir = only(paths)), 1_000, 25
    end
    device = Mantle.Device()
    @printf("%s  ·  %d vectors  ·  %d features  ·  k = %d\n",
            dataset.name, size(dataset.points, 2), size(dataset.points, 1), clusters)
    println("Fitting with Mantle's recorded GPU assignment")
    result = Centroids.solve(device, dataset, clusters;
                             seconds = budget, seed = 42, provider = gpu_lister)
    verified = Centroids.inertia(dataset, result.labels, clusters)
    @assert isapprox(verified, result.inertia; rtol = 1e-9, atol = 1e-9)
    centers = Centroids.clustercenters(dataset, result.labels, clusters)
    @printf("Inertia  %.4f\n", verified)
    @printf("Solver time  %.2f s\n", result.seconds)
    @printf("Output  %d labels, %d × %d centers\n",
            length(result.labels), size(centers, 1), size(centers, 2))
    profile && profile_assignment(device, dataset, centers)
    return (; result.labels, centers, inertia = verified)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_demo()
end
