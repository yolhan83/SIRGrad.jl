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

# The functions whose rule takes arrays of any kind, of the CPU or of a device
_is_broadcast_rule(f::FuncRef)::Bool = f.f === Base.Broadcast.materialize ||
                                       f.f === Base.Broadcast.materialize! ||
                                       f.f === _broadcast_once
