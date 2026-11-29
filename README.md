# Centroids.jl

**Disk-to-GPU k-means in Julia with [Mantle.jl](https://github.com/SimonDanisch/Mantle.jl).**

Centroids clustered **500 million 96-dimensional vectors (192 GB)** on one Radeon RX 7900 XTX with 24 GB of VRAM. Its locally verified results beat the published best on **all eight** Inertia Challenge tasks for `deep_100M` and `deep_500M`. Together those tasks account for 93.77% of the leaderboard weight. [Results and benchmark methods](docs/inertia.md)

| Same starting centers, `deep_5M` at 50,000 clusters | Fit and final assignment | Inertia ↓ |
| --- | ---: | ---: |
| EMeans on a 12-core Ryzen 9 7900X | 160.8 s | 1,651,419.97 |
| Centroids on Mantle and a Radeon RX 7900 XTX | **50.5 s** | **1,650,744.66** |

Centroids completed the matched-start fit and final assignment **3.18× as fast** in this comparison. Both runs used 20 epochs and batches of 16,384 rows. Timings start after compilation. The challenge scorer verified the GPU labels separately. [Comparison details](docs/inertia.md#local-cpugpu-comparison)

## Run the demo

Use Julia 1.12 and a Vulkan compute driver. From the repository root, run:

```sh
julia --project=demo -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)'
julia --project=demo demo/run.jl
```

The demo creates 32,768 vectors, fits 64 centers, and independently recomputes the inertia from the resulting labels. The [demo project](demo/Project.toml) pins the GPU stack to public commits. Add `--profile` for warmed Mantle pass timings, or follow the [demo guide](demo/README.md) to run on one million public DEEP vectors.

## What Mantle does

```mermaid
flowchart LR
    file["Float32 sample file"] --> windows["Reusable window buffers"]
    windows --> mantle_plan["Recorded Mantle Vulkan graph"]
    state["Resident centers and labels"] <--> mantle_plan
    mantle_plan --> output["Final labels and cluster sums"]
```

Centroids records the GPU stages once for each reusable window slot. Mantle schedules buffer uploads and compute passes, then replays the recording as new rows arrive. The file-order training path routes each vector to coarse groups, searches their centers with cooperative matrix operations, and reduces the distances on the GPU. The graph also updates the training sums. On supported devices, final assignment tallies the Float64 cluster sums in the same pass.

The host stages sample windows and handles file I/O. Centers and labels stay on the GPU during the streamed fit. The official scorer checks the final labels against the original Float32 data. [Kernel timings and full results](docs/inertia.md)

## Use it in Julia

Start with the demo project to load the pinned GPU stack and the package from this checkout.

```julia
using Centroids, Mantle

# One sample per column, one feature per row.
points = rand(Float32, 96, 20_000)
data = Centroids.Dataset("embeddings", points)
device = Mantle.Device(Mantle.VulkanAPI())

k = 128
fit = Centroids.solve(device, data, k; seconds = 10, seed = 42)

fit.labels                                         # one 1-based Int32 per sample
fit.inertia                                        # lower is better at fixed k
Centroids.clustercenters(data, fit.labels, k)       # 96 × 128 Float32 matrix
Centroids.inertia(data, fit.labels, k)               # recompute from the labels
```

`solve` is the in-memory entry point. It selects candidate providers based on the input, including Mantle's Vulkan assignment, a CPU k-d tree for low-dimensional data, and a sparse CPU path. The time budget is soft because a started pass completes. Pass `labels = fit.labels` to start from an existing assignment.

For file-backed dense inputs, [`Centroids.grow`](src/large.jl) starts with a smaller clustering and refines it in windows. Its `workspace` keyword stores candidate lists on disk. The largest challenge runs used additional streamed GPU training and refinement routines in the package.

## Development

After instantiating the demo project, run `julia --project=demo test/runtests.jl`. The suite checks the Vulkan paths against host calculations and exercises incomplete streaming windows.

[MIT License](LICENSE)
