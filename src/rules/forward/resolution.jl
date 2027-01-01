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
    if !(f.f isa Core.Builtin) && _is_immutable_array_call(f, tt, world; forward = true)
        # Configured rules control their reads. Internal helpers and deepcopy operate on
        # whole objects, and an extension can supply a rule for its representation.
        if own
            (_forward_rule_takes_config(f, tt) || f.f === deepcopy ||
             _module_of(TypeRef(Core.Typeof(f.f))) === (@__MODULE__) ||
             _has_matching_method(FuncRef(forward_rule),
                 TypeRef(Tuple{Core.Typeof(f.f),tt.type,Tuple}), true)) &&
                return :rule
            !config.reverse_rules && _kw_enzyme_rule(f, tt, config, true) === :enzyme &&
                return :enzyme
        end
        config.reverse_rules ||
            return _structural_rule(f, tt, config; forward = true)
    elseif own
        return :rule
    end
    if config.reverse_rules
        rule = resolve_call_rule(f, TypeRef(argtypes), config)
        return rule === :enzyme ? :transposed_enzyme :
               rule === :chainrule ? :transposed_chainrule : :recurse
    end
    ignores_rules(f, TypeRef(argtypes)) && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    is_imported_chainrule(f, TypeRef(argtypes)) &&
        has_frule(f, TypeRef(argtypes), config) &&
        return :chainrule
    _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
    has_frule(f, TypeRef(argtypes), config) && return :chainrule
    return :recurse
end
