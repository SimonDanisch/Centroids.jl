# Centroids on Mantle

Run this headless demo with Julia 1.12. On Apple silicon, Mantle uses Metal and
the pinned Metal.jl version requires macOS 15 or later. On other platforms,
Mantle uses Vulkan and needs a Vulkan compute driver. The published benchmark
timings were measured on Linux with an AMD Radeon RX 7900 XTX.

From the Centroids repository root, instantiate the demo project once and run
the script.

```sh
julia --project=demo -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)'
julia --project=demo demo/run.jl
```

The project pins the interdependent GPU packages to public commits and loads
Centroids from the checkout above it. KernelInterface comes from the
`lib/KernelInterface` subdirectory of the pinned KernelAbstractions checkout.
The [lockfile](Manifest.toml) records the dependency versions from Julia
1.12.7. Julia needs network access to fetch the packages on the first install.

The default example generates a deterministic synthetic dataset and fits
64 centers. [The script](run.jl) explicitly selects the recorded GPU
assignment so it exercises Mantle even on a small input. It checks the
reported inertia against an independent calculation from the output labels
and returns both the labels and the centers.

Add `--profile` to time repeated assignment from those fitted centers.

```sh
julia --project=demo demo/run.jl --profile
```

The profiler prints the median wall time of nine warmed assignment passes.
It also reports per-pass GPU timings when the backend provides timestamps.
Wall time includes uploading the centers and reading back the labels. The demo
checks that the replays produce identical assignments. The solver's initial
wall time can include first-use compilation.

## Use a public benchmark dataset

For a one-million-vector run, install the [Inertia Challenge downloader](https://github.com/cakedev0/the-inertia-challenge)
and point the demo at the directory it writes.

```sh
python -m pip install 'inertia-scorer[download]'
inertia-download deep_1M --data-dir ./inertia-data
julia --project=demo demo/run.jl --profile ./inertia-data
```

This mode fits 1,000 centers with a 25-second soft solver budget. Downloading
the dataset and compiling the GPU kernels add time to a first run. The
input file is about 384 MB.

Run `julia --project=demo test/runtests.jl` from the repository root to check
the package on the same GPU setup.
