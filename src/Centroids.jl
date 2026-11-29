"""
k-means for the lowest inertia, with the distance pass on a GPU through Mantle.

Mantle GPU plans list nearby centers and stream dense batches through training,
cluster sums, and refinement. The host scorer uses `Float64` sums. GPU
refinement uses `Float64` where the device supports it. A CPU k-d tree can serve
low-dimensional assignments, and sparse samples use a sparse CPU path.
"""
module Centroids

public Dataset, clustercenters, grow, inertia, solve

import Mantle
const M = Mantle
import KernelInterface as KI
import NearestNeighbors
using StaticArrays: SVector
using Mmap
using LinearAlgebra: mul!
using Random
using Base.Threads: @threads, nthreads

include("data.jl")
include("samples.jl")
include("score.jl")
include("nearest.jl")
include("tree.jl")
include("sparse.jl")
include("lloyd.jl")
include("swap.jl")
include("twolevel.jl")
include("devicegraph.jl")
include("devicesweep.jl")
include("devicestats.jl")
include("ema.jl")
include("cellstream.jl")
include("pointprobe_tiles.jl")
include("pointprobes.jl")
include("ema_groups.jl")
include("ema_pointstream.jl")
include("hartigan.jl")
include("search.jl")
include("large.jl")

end
