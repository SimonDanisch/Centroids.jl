# The Inertia Challenge with Centroids and Mantle

Centroids clustered **500 million 96-dimensional vectors (192 GB)** on one Radeon RX 7900 XTX with 24 GB of VRAM. The GPU processed the data in windows using recorded Mantle compute graphs. The official scorer verified that the resulting inertia beat the published scores on all eight tasks for the 100-million- and 500-million-vector datasets at snapshot `db6f436`. [Score table](#results) · [Run the Julia demo](../demo/README.md) · [Inertia Challenge](https://cakedev0.github.io/the-inertia-challenge/)

## Explore the GPU stack

- **Mantle.jl** records the upload and compute passes for each reusable window slot. Centroids replays them as new rows arrive, with cluster state resident on the GPU. Mantle uses the same Julia graph API for compute, graphics, and ray tracing, with Vulkan and native Metal backends. [Mantle and its examples](https://github.com/SimonDanisch/Mantle.jl)
- **MantleToolbox.jl** brings model runners, image filtering, and meshing to Mantle. In the WebGPU preview, click a point on an image to see SAM 2 segment it in your browser. [Try the WebGPU demos](https://simondanisch.github.io/MantleToolbox.jl/) · [Browse the packages](https://github.com/SimonDanisch/MantleToolbox.jl#packages)
- **RayMakie** adds GPU path tracing to Makie scenes. Its black-hole demo compiles a custom Julia medium that bends light around the accretion disk. [RayMakie gallery and examples](https://makie.org/website/blogposts/raytracing/)

[![A generated apple followed by three path-traced views of the mesh reconstructed by Hunyuan3D](https://raw.githubusercontent.com/SimonDanisch/Mantle.jl/7e4e30a4877de52eba191b3a9453a7dde8477b20/docs/assets/showcase/mantle-toolbox-hunyuan3d.jpg)](https://github.com/SimonDanisch/MantleToolbox.jl/tree/main/Hunyuan3DRunner)

MantleToolbox reconstructs a mesh from an image with Hunyuan3D, and RayMakie renders it from new angles.

## Results

The 100-million- and 500-million-vector datasets account for **93.77%** of the overall weight. The fits used Vulkan on Linux with a Ryzen 9 7900X with 12 cores. The official scorer recomputes the cluster means and inertia from the submitted labels and the original Float32 data.

The official scorer verified all 50 archived tasks and confirmed every cluster was nonempty. The results match or beat the published best on 49 tasks. Inserting those local scores into the leaderboard at snapshot `db6f436` projects first overall. The one task above the published best is `rcv1` at eight clusters, where inertia is 0.000237% higher. [Current leaderboard](https://cakedev0.github.io/the-inertia-challenge/) · [100M snapshot](https://raw.githubusercontent.com/cakedev0/the-inertia-challenge/db6f43687478e120dfaad65373d124e2bb181a3b/scores/deep_100M.jsonl) · [500M snapshot](https://raw.githubusercontent.com/cakedev0/the-inertia-challenge/db6f43687478e120dfaad65373d124e2bb181a3b/scores/deep_500M.jsonl)

| Dataset | Clusters | Centroids inertia | Published best | Lower by |
| --- | ---: | ---: | ---: | ---: |
| `deep_100M` | 1,000 | 46,404,449.43 | 46,409,048.91 | 0.00991% |
| `deep_100M` | 10,000 | 38,374,289.96 | 38,376,498.47 | 0.00575% |
| `deep_100M` | 100,000 | 32,186,643.18 | 32,187,074.63 | 0.00134% |
| `deep_100M` | 1,000,000 | 26,523,226.69 | 26,523,568.87 | 0.00129% |
| `deep_500M` | 5,000 | 202,816,196.48 | 202,826,200.80 | 0.00493% |
| `deep_500M` | 50,000 | 169,889,939.09 | 169,890,966.60 | 0.00060% |
| `deep_500M` | 500,000 | 143,470,508.85 | 143,473,500.08 | 0.00208% |
| `deep_500M` | 5,000,000 | 117,735,147.39 | 117,735,935.87 | 0.00067% |

## Local CPU/GPU comparison

This `deep_5M` comparison used 50,000 clusters, the same initial centers, 20 epochs and batches of 16,384 rows. The CPU ran the public `sklearn-contrib-emeans` 0.5.0 implementation on a 12-core Ryzen 9 7900X. Centroids used cost-based revival and fused cooperative-matrix assignment on the RX 7900 XTX. Timings cover the fit and final assignment after compilation. The official scorer verified the GPU labels after fitting. [EMeans source](https://github.com/cakedev0/sklearn-contrib-emeans)

| Implementation | Time | Inertia ↓ |
| --- | ---: | ---: |
| EMeans on CPU | 160.8 s | 1,651,419.97 |
| Centroids on Mantle | 50.5 s | 1,650,744.66 |

## How the larger fits run

- **Recorded graph replay.** Mantle records one graph for each reusable window slot. The application stages new samples and replays that graph with the current center buffers.
- **GPU candidate search.** Each sample chooses coarse center groups. Routed queries are packed into tiles for cooperative Float16 matrix products with Float32 accumulation. The GPU reduces each tile to its best candidates.
- **GPU updates.** Training accumulates per-center sums and counts on the device. For final assignment on supported devices, the same pass also collects exact Float64 cluster sums from the original coordinates.
- **Warm refinement.** The solver tries cluster splits and Hartigan moves, which account for the change to both cluster means when a row moves. GPU refinement rechecks competing moves before applying them. The official scorer checks the retained labels against the full Float32 dataset.

Shuffling the order of training windows reduced inertia on the smaller paired test and improved the large checks. The final assignment reads in file order.

## Selected measurements

The challenge results came from successive warm fits and refinements. These timings each identify the stage measured.

| Run | Stage | Measured performance |
| --- | --- | ---: |
| `deep_500M`, 500,000 clusters | Training phase of a six-epoch shuffled-window fit | 4.1 million rows/s from disk |
| `deep_500M`, 500,000 clusters | Final 128-probe refinement of all 500 million rows | 3 min 59 s |
| `deep_500M`, 50,000 clusters | One exhaustive assignment sweep, streaming included | 2.09 million rows/s, 20.1 TFLOP/s of distance products |
| `deep_100M`, 1,000,000 clusters | Training in a twelve-epoch shuffled-window fit | 1.95 million rows/s from disk |

Measured GPU busy time was 98–99% in short samples from the 500,000-cluster training runs. The 256-probe matrix stage on `deep_100M` reached 18.3 TFLOP/s on useful row-center products. The same card reached 22.7 TFLOP/s on a dense 8,192 × 8,192 calibration with 96 features and 751 GB/s on a 512 MiB device copy.

The following paired tests used matching inputs and checked the assignments or proposed moves.

| Optimization | Stage measured | Before | After |
| --- | --- | ---: | ---: |
| Cooperative coarse routing, parallel prefix scan and coalesced row reordering | Median 128-probe search per 8,192-row window | 12.72 ms | 7.51 ms |
| Parallel route writes and wave-level move selection | Median 256-probe search on eight paired windows | 10.91 ms | 9.95 ms |
| Fuse selection and training accumulation on `deep_5M` at 50,000 clusters | Three warm epochs and final assignment at 16 probes | 3.20 s | 2.81 s |
| Accumulate exact sums during final assignment on `deep_5M` at 50,000 clusters | Warm final assignment plus sum collection | 1.03 s | 0.92 s |

On 3.1 million sampled `deep_500M` rows at 50,000 clusters, using native Float32 atomics for training sums raised throughput from 0.23 million to 7.23 million rows/s at 2,048 rows per window. With 8,192-row windows it reached 9.44 million rows/s. These sampled runs used input in host memory. Four full-file training epochs averaged 6.6 million rows/s with disk reads included.

On 8.4 million file-backed rows, reusing the aligned input buffers removed a host copy and raised warm throughput from 5.24 million to 7.59 million rows/s at a 64 MiB queue size. At most one label differed across the upload variants.

## Final checkpoints

The last runs below began from earlier fitted labels. These times measure individual warm stages through official verification.

| Dataset and clusters | Last measured fit | Time |
| --- | --- | ---: |
| `deep_100M`, 10,000 | Streamed warm fit | 5 min 3 s |
| `deep_100M`, 100,000 | Ten shuffled epochs and a 192-probe refinement | 5 min 5 s |
| `deep_100M`, 1,000,000 | Fourteen shuffled epochs with 48 probes and smaller updates | 14 min 37 s |
| `deep_500M`, 50,000 | Six shuffled epochs from the previous checkpoint | 14 min 34 s |
| `deep_500M`, 500,000 | Eight shuffled epochs and a 128-probe refinement | 29 min 38 s |
| `deep_500M`, 5,000,000 | Split trials and a 128-probe refinement with retries | 26 min 37 s, including packing |

The five-million-cluster result followed several larger training and assignment runs. One stage trained for 12 epochs with batches of 1,638,400 rows, 12,500 center groups, and 128 probes per sample group, then ran three 256-probe assignment sweeps and two graph sweeps. Batching per-row candidates into cooperative matrix tiles later cut the 64-probe scan from 54 min 41 s to 10 min 53 s. The final verified score was 117,735,147.39 with all five million clusters nonempty.

The demo exercises Mantle's recorded GPU assignment and can print per-pass timings on your machine. It includes a small generated dataset and a public one-million-vector case. [Demo guide](../demo/README.md) · [Challenge scorer and data downloader](https://github.com/cakedev0/the-inertia-challenge)
