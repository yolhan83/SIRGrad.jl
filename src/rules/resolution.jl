#=============================================================================
 Rule resolution hierarchy
=============================================================================#

# Numbers made of several ones (dual numbers seen as structs) and arrays of structs: the cotangent of a struct is
# not a number, so that the rules written for numbers (`dot`, `*`, ...) are wrong for them.
const _STRUCTURAL_FUNCTIONS = _functions([getindex, setindex!, copy, copyto!, fill!, sum])
function _is_struct_number_call(
        f::FuncRef, argtypes::TypeRef, numbers::TypeRef)::Bool
    types = _type_list(argtypes.type)
    f in _STRUCTURAL_FUNCTIONS && !(f.f === sum && length(types) > 1) && return false
    return any(T -> _holds_structs(T, numbers), types)
end
function _holds_structs(T::TypeRef, numbers::TypeRef)::Bool
    T.type isa DataType || return false
    if T.type <: AbstractArray
        E = TypeRef(_eltype(T.type))
        return Base.isconcretetype(E.type) &&
               !(E.type <: AbstractArray && !_is_value_array(E.type)) &&
               !ismutabletype(E.type) &&
               !_is_number(E, numbers) && _activity(E.type) == ACT_ACTIVE
    end
    return T.type <: Real && Base.isconcretetype(T.type) && !_is_number(T, numbers) &&
           !_inactive(T.type)
end
function _is_number(T::TypeRef, numbers::TypeRef)
    T.type <:
    Union{AbstractFloat,Complex{<:AbstractFloat},numbers.type,Complex{<:numbers.type}}
end

function _is_readonly_active_array(T::TypeRef, world::UInt)::Bool
    T = _unwrap_type(T)
    T.type isa DataType && T.type <: AbstractArray || return false
    return !(T.type <: AbstractRange) && _activity(T.type) != ACT_CONST &&
           (!_is_writable_array(T, world) || _has_own_iterate(T, world))
end
# The `iterate` of Base follows the indices, which the rules that read elements rely on. That of a package may follow any order.
function _has_own_iterate(T::TypeRef, world::UInt)::Bool
    Base.isconcretetype(T.type) || return false
    match = Base._which(Tuple{typeof(iterate),T.type}; world,
        raise = false)::Union{Nothing,Core.MethodMatch}
    return match !== nothing && match.method.module !== Base
end
# Wrappers that define `setindex!` whatever their parent: only the parent says whether the elements are in memory
const _ArrayWrappers = Union{_Transposed,Symmetric,Hermitian,UpperTriangular,
    LowerTriangular,UnitUpperTriangular,UnitLowerTriangular,
    SubArray,Base.ReshapedArray,PermutedDimsArray}
function _has_readonly_array(T::TypeRef, world::UInt)::Bool
    T = _unwrap_type(T)
    T.type isa DataType || return false
    # A reduction can read through a collection of arrays, e.g. reduce(vcat, xs).
    if T.type <: Array{<:AbstractArray} && isconcretetype(T.type)
        return _has_readonly_array(TypeRef(_eltype(T.type)), world)
    end
    if isconcretetype(T.type) && T.type <: _ArrayWrappers
        # The first field stores the parent, including for wrappers whose eltype is an array.
        _has_readonly_array(TypeRef(fieldtype(T.type, 1)), world) && return true
    end
    return _is_readonly_active_array(T, world) ||
           (T.type <: Union{Base.Broadcast.Broadcasted,Tuple} &&
            any(P -> _has_readonly_array(P, world), _type_params(T)))
end

# Whether a call reads an array that computes its elements, in both modes: its tangent, or its shadow, does not hold theirs
function _is_computed_array_call(f::FuncRef, argtypes::TypeRef, world::UInt)::Bool
    types = _type_list(argtypes.type)
    if f.f === getindex || f.f === setindex!
        # `b[:] = s` reads the elements of `s`
        k = f.f === getindex ? 1 : 2
        return length(types) >= k && _has_readonly_array(types[k], world)
    end
    return any(T -> _has_readonly_array(T, world), types) &&
           !any(_type_contains_gpu, types)
end
# For reverse mode: an array such as a `SVector` has no shadow to write in either. Its tangent holds those of its elements, so
# that the rules of forward mode are right for it.
function _is_immutable_array_call(f::FuncRef, argtypes::TypeRef)::Bool
    _is_computed_array_call(f, argtypes, get_world_counter()) && return true
    types = _type_list(argtypes.type)
    f.f === getindex || f.f === setindex! ||
        return any(_has_value_array, types) && !any(_type_contains_gpu, types)
    return !isempty(types) && _has_value_array(types[1])
end

# Generic element rules require an indexable tangent in forward and a writable shadow in reverse.
# Explicit rules can handle the representation of their own types.
function _structural_rule(f::FuncRef, tt::TypeRef, config::SIRGradConfig;
        forward::Bool, ignored::Bool = ignores_rules(f, tt), chainrules::Bool = true)::Symbol
    ignored && return :recurse
    imported = chainrules && _takes_imported_chainrule(f, tt, forward)
    imported && (!forward || has_frule(f, tt, config)) && return :chainrule
    enzyme = forward ? _uses_enzyme_forward(f, tt, config) :
             config.enzyme_rules && has_enzyme_rule(f, tt)
    enzyme && return :enzyme
    # A user frule can consume the structural tangent directly.
    forward && has_frule(f, tt, config; user_only = true) && return :chainrule
    return :recurse
end

"""
    resolve_call_rule(f, argtypes, config::SIRGradConfig)::Symbol

Select the AD rule strategy for calling `f` with `argtypes` in strict priority:
1. `:inactive`
2. `:rule`, those of SIRGrad (`rules/rule_system.jl`)
3. `:primitive`
4. `:enzyme`
5. `:chainrule`
6. `:recurse`

Exceptions to this order:
- a rule named with [`@import_chainrule`](@ref) comes before those of SIRGrad for functions of packages, and before those of
  `EnzymeRules`;
- [`@ignore_rules`](@ref) skips the rules of other packages, not the primitives;
- calls on immutable arrays and on dual numbers of another package only take an imported or an `EnzymeRules` rule.
"""
function resolve_call_rule(
        f::FuncRef, argtypes::TypeRef, config::SIRGradConfig)::Symbol
    is_enzyme_inactive(f, argtypes) && return :inactive
    if has_rule(f, argtypes)
        return !_is_broadcast_rule(f) && _takes_imported_chainrule(f, argtypes, false) ?
               :chainrule :
               :rule
    end
    _kw_enzyme_rule(f, argtypes, config, false) === :enzyme && return :enzyme
    ignored = ignores_rules(f, argtypes)
    # A rule that this call cannot take, because its function modifies an argument used elsewhere
    chainrules = !_structural_constructor(f) &&
                 (config.ignored_rules.type === Union{} ||
                  !(_call_signature(f, argtypes).type <: config.ignored_rules.type))
    if _is_immutable_array_call(f, argtypes) ||
       _is_struct_number_call(f, argtypes, TypeRef(config.numbers.type))
        return _structural_rule(f, argtypes, config; forward = false, ignored, chainrules)
    end
    has_primitive_rule(f, argtypes.type) && return :primitive
    ignored && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    chainrules && _takes_imported_chainrule(f, argtypes, false) && return :chainrule
    config.enzyme_rules && has_enzyme_rule(f, argtypes) && return :enzyme
    chainrules && has_chainrule(f, argtypes, config) && return :chainrule
    return :recurse
end

"Whether reading an element needs the derivative of the array access."
needs_structural_read(A::Type{<:AbstractArray}) = _has_readonly_array(
    TypeRef(A), get_world_counter())

# The caller reads the derivative of a result as that of its elements, which the tangent of an array that computes them does not hold
function _elements(y::AbstractArray)
    out = similar(Array{eltype(y)}, axes(y))
    for i in eachindex(y)
        out[i] = y[i]
    end
    return out
end
struct _ElementsOf{F} <: Function
    f::F
    # `typeof` of a type, which may be the function, does not say which one
    _ElementsOf(f) = new{Core.Typeof(f)}(f)
end
@inline (g::_ElementsOf)(xs::Vararg{Any,N}) where {N} = _elements(g.f(xs...))
function _computes_elements(R::TypeRef)::Bool
    T = TypeRef(widen_type(R.type))
    return Base.isconcretetype(T.type) && T.type <: AbstractArray &&
           !(T.type <: StridedArray) && _has_readonly_array(T, get_world_counter())
end
