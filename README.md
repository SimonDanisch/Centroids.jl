# Centroids.jl

**GPU-accelerated k-means in Julia, powered by [Mantle.jl](https://github.com/SimonDanisch/Mantle.jl).**

Centroids groups embeddings and other numerical vectors into `k` clusters. A fit returns one cluster label per vector and reports inertia, the sum of squared distances to the cluster centers. You can recover the centers from the labels.

Centroids fits datasets in memory and can stream dense vectors from disk when they exceed GPU memory. The streamed path reuses upload buffers and replays recorded Mantle compute graphs. On hardware with the required matrix and atomic operations, the GPU batches distance calculations and accumulates cluster updates. That pipeline clustered **500 million 96-dimensional vectors (192 GB)** on a single Radeon RX 7900 XTX with 24 GB of VRAM.

Mantle also powers MantleToolbox's GPU model runners, image filtering, and meshing. RayMakie brings GPU path tracing to Makie scenes, including custom lighting and materials written in Julia. [Benchmark results](docs/inertia.md) · [MantleToolbox](https://github.com/SimonDanisch/MantleToolbox.jl) · [Try the browser demos](https://simondanisch.github.io/MantleToolbox.jl/) · [RayMakie gallery](https://makie.org/website/blogposts/raytracing/)

## Run the demo

Use Julia 1.12. The demo uses Mantle's default device, including native Metal on Apple silicon. Run it from the repository root.

```sh
julia --project=demo -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)'
julia --project=demo demo/run.jl
```

The demo creates 32,768 vectors, fits 64 centers, and independently recomputes the inertia from the resulting labels. The [demo project](demo/Project.toml) locks a reproducible set of public GPU dependencies. Add `--profile` for warmed Mantle pass timings, or follow the [demo guide](demo/README.md) to run on one million public DEEP vectors.

## What Mantle does

```mermaid
flowchart LR
    file["Float32 sample file"] --> windows["Reusable window buffers"]
    windows --> mantle_plan["Recorded Mantle compute graph"]
    state["Resident centers and labels"] <--> mantle_plan
    mantle_plan --> output["Final labels and cluster sums"]
```

Centroids records the GPU stages once for each reusable window slot. Mantle schedules buffer uploads and compute passes, then replays the recording as new rows arrive. The file-order training path routes each vector to coarse groups, searches their centers with cooperative matrix operations, and reduces the distances on the GPU. The graph also updates the training sums. On supported devices, final assignment tallies the Float64 cluster sums in the same pass.

The host stages sample windows and handles file I/O. Centers and labels stay on the GPU during the streamed fit. [Kernel timings](docs/inertia.md)

## Use it in Julia

Start with the demo project to load the pinned GPU stack and the package from this checkout.

```julia
using Centroids, Mantle

# One sample per column, one feature per row.
points = rand(Float32, 96, 20_000)
data = Centroids.Dataset("embeddings", points)
device = Mantle.Device()

k = 128
fit = Centroids.solve(device, data, k; seconds = 10, seed = 42)

fit.labels                                         # one 1-based Int32 per sample
fit.inertia                                        # lower is better at fixed k
Centroids.clustercenters(data, fit.labels, k)       # 96 × 128 Float32 matrix
Centroids.inertia(data, fit.labels, k)               # recompute from the labels
```

`solve` is the in-memory entry point. It selects candidate providers based on the input, including Mantle's GPU assignment, a CPU k-d tree for low-dimensional data, and a sparse CPU path. The time budget is soft because a started pass completes. Pass `labels = fit.labels` to start from an existing assignment.

For file-backed dense inputs, [`Centroids.grow`](src/large.jl) starts with a smaller clustering and refines it in windows. Its `workspace` keyword stores candidate lists on disk. The package also includes streamed GPU training and refinement routines for larger runs.

## Benchmarks

The Inertia Challenge ranks k-means assignments on public datasets by inertia. Lower is better at the same cluster count. In runs verified locally with the official scorer, Centroids matched or beat the published best on **49 of 50 tasks**. It achieved lower inertia on **all eight** `deep_100M` and `deep_500M` tasks, which together account for **93.77%** of the leaderboard weight. [Inertia Challenge](https://cakedev0.github.io/the-inertia-challenge/) · [Full results and methods](docs/inertia.md)

On five million vectors at 50,000 clusters, Centroids on the Radeon completed the fit and final assignment **3.18× as fast** as EMeans on a 12-core Ryzen, with slightly lower inertia.

| Implementation | Fit and final assignment | Inertia ↓ |
| --- | ---: | ---: |
| EMeans on a 12-core Ryzen 9 7900X | 160.8 s | 1,651,419.97 |
| Centroids on Mantle and a Radeon RX 7900 XTX | **50.5 s** | **1,650,744.66** |

Both runs used the same starting centers, 20 epochs and batches of 16,384 rows. Timings start after compilation. [Comparison details](docs/inertia.md#local-cpugpu-comparison)

## Development

After instantiating the demo project, run `julia --project=demo test/runtests.jl`. The suite uses Mantle's default device, checks GPU results against host calculations, and tests incomplete streaming windows. It enables additional checks when the device supports the required operations.

To test with Mesa Lavapipe on a Linux machine that also has a hardware GPU, select it for that process.

```sh
julia --project=demo -e 'using Mantle; Mantle.defaultdevice!("lavapipe"); include("test/runtests.jl")'
```

[MIT License](LICENSE)
