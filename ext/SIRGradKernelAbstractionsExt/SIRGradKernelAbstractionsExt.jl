module SIRGradKernelAbstractionsExt

using SIRGrad
import KernelAbstractions as KA
import KernelInterface as KI
using SIRGrad: SIRGradConfig, ReverseConfig, @kernel_rules, ACT_CONST, ACT_DUPLICATED,
               KernelArray, by_value,
               record_kernel, kernel_arrays, ForwardKernel,
               argument_tangents, directions, from_directions, hold_types,
               kernel_memory, new_memory,
               new_tangents,
               KernelWithMemory, wrapped_tangent, call_with_memory, with_launch

include("launches.jl")

end
