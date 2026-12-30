# Reverse rules of operations on whole arrays, on a GPU and on the CPU
# Generic over AbstractGPUArray with strictly zero scalar indexing and 100% type stability.

#=============================================================================
 Detection & Boundary Predicates (delegating to `src/core/array_traits.jl`)
=============================================================================#

# `A(undef, dims...)`, apart from the constructors that copy an array
function _new_gpu_array(
        ::Type{A}, ::UndefInitializer, dims::Vararg{Any,N}) where {A<:AbstractGPUArray,N}
    A(
        undef, dims...)
end
function _is_new_gpu_array(f::FuncRef, args::TypeList)::Bool
    # The interpreter gives the type of the function
    f.f isa Type || return false
    A = TypeRef(Base.isType(f.f) ? _params(f.f)[1] : f.f)
    return A.type isa Type && A.type <: AbstractGPUArray && !isempty(args) &&
           args[1].type === UndefInitializer
end

@inline function _is_supported_gpu_op(f::FuncRef)::Bool
    return f.f === Base.Broadcast.materialize ||
           f.f === Base.Broadcast.materialize! ||
           f.f === Base.sum ||
           f.f === Base.prod ||
           f.f === Base.maximum ||
           f.f === Base.minimum ||
           f.f === Base.mapreduce ||
           f.f === Base.:* ||
           f.f === LinearAlgebra.mul! ||
           f.f === LinearAlgebra.dot ||
           f.f === LinearAlgebra.norm ||
           f.f === LinearAlgebra.tr ||
           f.f === Base.:\ ||
           f.f === LinearAlgebra.det ||
           f.f === LinearAlgebra.logdet ||
           f.f === Base.view ||
           f.f === Base.reshape ||
           f.f === Base.vec ||
           f.f === Base.permutedims ||
           f.f === LinearAlgebra.transpose ||
           f.f === LinearAlgebra.adjoint ||
           f.f === Base.copy ||
           f.f === Base.copyto! ||
           f.f === Base.cat ||
           f.f === Base.vcat ||
           f.f === Base.hcat ||
           f.f === Base.fill! ||
           f.f === Base.getindex ||
           f.f === Base.setindex!
end

"""
    has_gpu_rule(f, argtypes)::Bool

Return `true` when `f` is a supported high-level GPU operation and at least one
argument type satisfies `is_gpu_array_type`.
"""
const _GPU_MAPREDUCE_OPS = Union{typeof(Base.:+),typeof(Base.add_sum),
    typeof(Base.:*),typeof(Base.mul_prod),typeof(Base.max),typeof(Base.min)}

function has_gpu_rule(f::FuncRef, argtypes::TypeRef)::Bool
    if f.f === Base.Broadcast.materialize || f.f === Base.Broadcast.materialize! ||
       f.f === _broadcast_once
        return true
    end
    if f.f === Base.mapreduce
        ts = _type_list(argtypes.type)
        return length(ts) == 3 && ts[2].type <: _GPU_MAPREDUCE_OPS &&
               is_gpu_array_type(ts[3])
    end
    _is_supported_gpu_op(f) || return false
    ts = _type_list(argtypes.type)
    if (f.f === Base.getindex || f.f === Base.setindex!) &&
       (isempty(ts) || !(ts[1].type <: AbstractArray))
        return false
    end
    for T in ts
        is_device_array_type(T) && return true
    end
    return false
end
