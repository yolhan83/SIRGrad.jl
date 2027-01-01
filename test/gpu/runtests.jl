# The arrays of a GPU, apart from the tests of the processor.
#
#     julia --project=test/gpu test/gpu/runtests.jl                  all the files
#     julia --project=test/gpu test/gpu/runtests.jl forward rules    some of them
#
# No GPU is needed: the kernels on a `JLArray` are compiled by the same tools as for a GPU, and run by POCL on the processor.
using Test
import GPUArrays

# An element read from the processor is an error, as on a GPU
GPUArrays.allowscalar(false)

const FILES = ["array_traits", "forward", "rules", "broadcasts"]
const SELECTED = isempty(ARGS) ? FILES : ARGS
@testset "GPU arrays" begin
    @testset "$file" for file in SELECTED
        include(joinpath(@__DIR__, file * ".jl"))
    end
end
