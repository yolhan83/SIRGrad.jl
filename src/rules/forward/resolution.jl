#=============================================================================
 Rule resolution
=============================================================================#

# `mapreduce(f, op, x; init)`... where `init` holds numbers in another object, such as a vector or a struct. The rules only
# know those that are numbers: the code of Base is differentiated. A GPU has no such code.
function _starts_from_object(f::FuncRef, argtypes::TypeRef)::Bool
    f.f === Core.kwcall || return false
    ts = _type_list(argtypes.type)
    length(ts) >= 3 && ts[1].type isa DataType && ts[1].type <: NamedTuple &&
        Base.isconcretetype(ts[1].type) && hasfield(ts[1].type, :init) || return false
    I = TypeRef(fieldtype(ts[1].type, :init))
    F = ts[2]
    is_reduction = F.type <: Union{_Reduction,typeof(mapreduce)}
    is_reduction || F.type === typeof(extrema) || return false
    known = F.type === typeof(extrema) ? Tuple{Number,Number} : Number
    return !(I.type <: known) && !_is_fwd_inactive(I.type) &&
           !any(_type_contains_gpu, ts)
end

# Host-only LAPACK forward rules match `StridedMatrix` / `LU` / `Cholesky` / `_RealSymmetric`,
# which also include GPU arrays (`AbstractGPUArray <: DenseArray <: StridedArray`).
# Never capture GPU calls with host-only rules so EnzymeRules/ChainRules/KA recursion can run.
const _HOST_ONLY_FORWARD_LINALG = _functions([
    LinearAlgebra.lu, LinearAlgebra.lu!, LinearAlgebra.inv!,
    LinearAlgebra.cholesky, LinearAlgebra.eigvals, LinearAlgebra.eigen,
    LinearAlgebra.svdvals])

function _is_host_only_forward_on_device(f::FuncRef, argtypes::TypeRef)::Bool
    if f in _HOST_ONLY_FORWARD_LINALG
        ts = _type_list(argtypes.type)
        return any(has_device_type, ts)
    elseif f.f === Core.kwcall
        ts = _type_list(argtypes.type)
        length(ts) >= 3 || return false
        K = TypeRef(Base.unwrap_unionall(ts[2].type))
        K.type isa DataType && isdefined(K.type, :instance) &&
            FuncRef(K.type.instance) in _HOST_ONLY_FORWARD_LINALG || return false
        return any(has_device_type, ts)
    elseif f.f === (\) || f.f === LinearAlgebra.ldiv!
        ts = _type_list(argtypes.type)
        return !isempty(ts) &&
               ts[1].type <: Union{LinearAlgebra.LU,LinearAlgebra.Cholesky} &&
               any(has_device_type, ts)
    end
    return false
end

# An array that computes its elements when they are read, as `a[i]^2`. Its tangent has the form of its fields, and is not an array of the
# tangents of the elements: a rule that reads elements from it would be wrong. As in reverse mode, such an array has no `setindex!`. A
# wrapper of Base has one, whatever it wraps, and a static array has one that throws. A `DenseArray` stores its elements, even the
# memory of a kernel that has none. A type that is not concrete may hide such an array: the answer then waits for the type met at run time.
function _computes_elements(A::TypeRef, world::UInt)::Bool
    is_broadcast = A.type <: Base.Broadcast.Broadcasted
    is_broadcast || A.type <: AbstractArray && !(A.type <: DenseArray) || return false
    _is_fwd_inactive(A.type) && return false
    Base.isconcretetype(A.type) || return true
    is_broadcast &&
        return _any_computes_elements(_type_list(fieldtype(A.type, :args)::Type), world)
    _writable_shadow(A, world) || return true
    for F in _field_types(A.type)
        # The nodes of a tree may hold each other
        F.type !== A.type && _computes_elements(F, world) && return true
    end
    return false
end
function _any_computes_elements(ts::TypeList, world::UInt)::Bool
    for T in ts
        _computes_elements(T, world) && return true
    end
    return false
end
"Whether a rule that reads elements from the tangent of an array of type `A` would be wrong: see `_computes_elements`."
computes_elements(A::Type{<:AbstractArray})::Bool = _computes_elements(
    TypeRef(A), get_world_counter())
# An array or a tuple that holds such arrays, as `[c, c]`
function _holds_computed_elements(T::TypeRef, world::UInt)::Bool
    Base.isconcretetype(T.type) || return false
    ts = T.type <: AbstractArray ? TypeList((_eltype(T.type),)) :
         T.type <: Union{Tuple,NamedTuple} ? _field_types(T.type) : TypeList()
    for S in ts
        S.type === T.type && continue
        (_computes_elements(S, world) || _holds_computed_elements(S, world)) && return true
    end
    return false
end

# Whether our rule would read wrong elements. The functions of Julia have a code, which is right for any array. Those of SIRGrad may only
# work by their rule, as `_dict_set!`: they keep it for an argument that the rule accepts whatever its type, and handles as an object. So
# does `deepcopy`, whose code calls the runtime, and which copies the fields of the tangent.
# A rule that takes the configuration gives the array as it is to the code that it differentiates, or differentiates the reads. The rules
# of other modules are written for their types, and know the form of the tangent.
function _rule_misreads(f::FuncRef, argtypes::TypeRef, world::UInt)::Bool
    ts = _type_list(argtypes.type)
    _any_computes_elements(ts, world) && !(f.f isa Core.Builtin) || return false
    _forward_rule_takes_config(f, argtypes) && return false
    m = _forward_rule_method(_forward_rule_call(f, ts), world)
    m !== nothing && m.module === (@__MODULE__) || return false
    _module_of(TypeRef(Core.Typeof(f.f))) === (@__MODULE__) || return f.f !== deepcopy
    for (k, T) in enumerate(ts)
        _computes_elements(T, world) || continue
        others = copy(ts)
        others[k] = TypeRef(_AnyObject)
        _forward_rule_method(_forward_rule_call(f, others), world) === m || return true
    end
    return false
end
struct _AnyObject end
_forward_rule_call(f::FuncRef, ts::TypeList)::TypeRef = TypeRef(Tuple{
    typeof(forward_rule),Core.Typeof(f.f),_tuple_type(ts),Tuple})

# A rule of ChainRules receives the tangents of the elements (`_read_elements`), and gives those of the result. It cannot be used when such
# an array is inside another object, or is the result: its tangent needs the form of the fields.
function _chainrule_misreads(
        f::FuncRef, argtypes::TypeRef, config::SIRGradConfig, world::UInt)::Bool
    ts = _type_list(argtypes.type)
    computes = _any_computes_elements(ts, world)
    holds = any(T -> _holds_computed_elements(T, world), ts)
    computes || holds || return false
    _needs_elements(f, argtypes, config) || return false
    return holds ||
           _computes_elements(TypeRef(_return_type(f.f, argtypes.type, world)::Type), world)
end

"""
    resolve_forward_rule(f, argtypes, config)::Symbol

Select the forward strategy for `f(::argtypes...)` in strict priority: `:inactive`, `:rule` (those of SIRGrad),
`:enzyme` (`EnzymeRules.forward`), `:chainrule` (`frule`), `:recurse` (differentiate its body). With
`config.reverse_rules`, the rules of the reverse mode: `:transposed_enzyme`, `:transposed_chainrule`.
"""
function resolve_forward_rule(
        f::FuncRef, @nospecialize(argtypes), config::SIRGradConfig,
        world::UInt = get_world_counter())::Symbol
    (f in _INACTIVE_CALLS || is_enzyme_inactive(f, TypeRef(argtypes))) && return :inactive
    tt = TypeRef(Tuple{argtypes.parameters...})
    own = (f.f !== convert || argtypes <: Tuple{Type{<:Number},Number}) &&
          !_is_host_only_forward_on_device(f, tt) &&
          has_forward_rule(f, tt)
    # The rules of SIRGrad come first, with keywords too: `sum(x; dims = 1)`
    if !config.reverse_rules && !own
        kw_rule = _kw_enzyme_rule(f, TypeRef(argtypes), config, true)
        kw_rule === :recurse || return kw_rule
    end
    # A specialized map may return a lazy array, and its broadcasted
    # counterpart need not return a Broadcasted object at all.
    if f.f === map && argtypes <: Tuple{Any,AbstractArray} &&
       !(argtypes <: Tuple{Any,Array})
        match = Base._which(Tuple{typeof(map),argtypes.parameters...}; world,
            raise = false)::Union{Nothing,Core.MethodMatch}
        if match !== nothing && match.method.module !== Base
            ignores_rules(f, TypeRef(argtypes)) && return :recurse
            _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
            return :recurse
        end
    end
    _starts_from_object(f, TypeRef(argtypes)) && return :recurse
    own && _rule_misreads(f, tt, world) && return :recurse
    own && return :rule
    if config.reverse_rules
        rule = resolve_call_rule(f, TypeRef(argtypes), config)
        return rule === :enzyme ? :transposed_enzyme :
               rule === :chainrule ? :transposed_chainrule : :recurse
    end
    ignores_rules(f, TypeRef(argtypes)) && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    is_imported_chainrule(f, TypeRef(argtypes)) &&
        has_frule(f, TypeRef(argtypes), config) &&
        !_chainrule_misreads(f, tt, config, world) && return :chainrule
    _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
    has_frule(f, TypeRef(argtypes), config) &&
        !_chainrule_misreads(f, tt, config, world) && return :chainrule
    return :recurse
end
