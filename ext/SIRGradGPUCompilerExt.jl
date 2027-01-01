#=============================================================================
 The methods of a device

 A back end replaces some functions of Julia in its kernels, in tables that only its jobs of GPUCompiler know. A kernel that is
 compiled gives its job.
=============================================================================#
module SIRGradGPUCompilerExt
using SIRGrad: SIRGrad
import GPUCompiler
import KernelInterface as KI

_empty_kernel() = nothing

const _TABLES = Dict{Type,Vector{Core.MethodTable}}()
const _LOCK = ReentrantLock()
function SIRGrad.device_tables(backend::KI.Backend)
    return lock(_LOCK) do
        get!(() -> _read_tables(backend), _TABLES, typeof(backend))
    end
end
function _read_tables(backend)
    jobs = Any[]
    GPUCompiler.with_compile_hook(job -> push!(jobs, job)) do
        KI.kernel_function(backend, _empty_kernel, Tuple{})
    end
    isempty(jobs) && return Core.MethodTable[]
    return collect(Core.MethodTable, GPUCompiler.method_tables(last(jobs)))
end
end
