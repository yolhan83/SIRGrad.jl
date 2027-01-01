#=============================================================================
 Rules of ChainRules whose types are not those of the call

 One policy for every `rrule` and `frule`, on the types only and never on the name of the function:
 1. the result and the derivatives have types that the call can take: the rule is used;
 2. they can be converted: the rule is used, and SIRGrad converts them;
 3. otherwise the rule is left, and the code of the function is differentiated.

 Leaving a rule is only possible before the program runs. When Julia does not know the types, the rule is used: what can be converted
 still is, and the rest throws a clear error.
=============================================================================#

function _rule_misfits(f::FuncRef, argtypes::TypeRef, forward::Bool)::Bool
    ts = _type_list(argtypes.type)
    all(T -> isconcretetype(T.type) || Base.isType(T.type), ts) || return false
    return forward ? _frule_misfits(f, ts) : _rrule_misfits(f, ts)
end
function _takes_imported_chainrule(f::FuncRef, argtypes::TypeRef, forward::Bool)::Bool
    return is_imported_chainrule(f, argtypes) && !_rule_misfits(f, argtypes, forward)
end

# The types are kept in `TypeRef`s, as in all the compiler part
_inferred(f::F, T::TypeRef) where {F} = TypeRef(infer_return_type(FuncRef(f), T.type))
_type_of_call(f::FuncRef, ts::TypeList)::TypeRef = TypeRef(
    infer_return_type(f, Tuple{_raw_types(ts)...}))
_members(T::TypeRef)::TypeList = _map_types(identity, Base.uniontypes(T.type))
_never_returns(T::TypeRef)::Bool = T.type === Union{}
function _is_pair(T::TypeRef)::Bool
    return T.type isa DataType && T.type <: Tuple && !Base.isvatuple(T.type) &&
           length(_type_list(T.type)) == 2
end
_part(T::TypeRef, k::Int)::TypeRef = _type_list(T.type)[k]

_rrule_types(f::FuncRef, ts::TypeList)::TypeRef = _inferred(chainrule_fwd,
    TypeRef(Tuple{SIRGradRuleConfig,Core.Typeof(f.f),_raw_types(ts)...}))
function _rrule_misfits(f::FuncRef, ts::TypeList)::Bool
    pair = _rrule_types(f, ts)
    _never_returns(pair) && return true
    _is_pair(pair) || return false
    R, Y = _part(pair, 1), _type_of_call(f, ts)
    if _never_equal(R, Y)
        _converts_result(f, R, Y) && _converts(Y, R) || return true
        Y = R
    end
    D = _cotangent_given(Y)
    _never_returns(D) && return false
    ds = _inferred(_unthunked_cotangents, TypeRef(Tuple{_part(pair, 2).type,D.type}))
    _never_returns(ds) && return true
    return all(T -> _cotangents_misfit(T, ts), _members(ds).refs)
end
_unthunked_cotangents(pullback, dy) = _unthunk_all(pullback(_chainrule_cotangent(dy)))
_unthunk_all(ds::Tuple) = map(ChainRulesCore.unthunk, ds)
_unthunk_all(ds) = ds

function _frule_types(f::FuncRef, ts::TypeList, ds::TypeList)::TypeRef
    return _inferred(ChainRulesCore.frule,
        TypeRef(Tuple{SIRGradForwardRuleConfig,Tuple{NoTangent,_raw_types(ds)...},
            Core.Typeof(f.f),_raw_types(ts)...}))
end
_frule_tangent_type(T::TypeRef)::TypeRef = _inferred(
    _to_frule_tangent, TypeRef(Tuple{T.type,forward_tangent_type(T.type, 1)}))
function _frule_misfits(f::FuncRef, ts::TypeList)::Bool
    pair = _frule_types(f, ts, _map_types(T -> _frule_tangent_type(T).type, ts))
    _never_returns(pair) && return true
    _is_pair(pair) || return false
    R, Y = _part(pair, 1), _type_of_call(f, ts)
    _never_equal(R, Y) && !_converts_result(f, R, Y) && return true
    dy = _part(pair, 2)
    return !_inactive(Y.type) && (dy.type === Nothing || _derivative_misfits(dy, Y))
end

# A call that always throws has no type of result to compare
_never_equal(R::TypeRef, Y::TypeRef)::Bool = !_never_returns(Y) &&
                                             typeintersect(R.type, Y.type) === Union{}
# The rule of a function that holds data has a derivative for it, which `_ConvertedRule` does not know
_converts_result(f::FuncRef, R::TypeRef, Y::TypeRef)::Bool = _inactive(Core.Typeof(f.f)) &&
                                                             _converts(R, Y)
function _converts(A::TypeRef, B::TypeRef)::Bool
    return isconcretetype(A.type) && isconcretetype(B.type) &&
           !_never_returns(_inferred(convert, TypeRef(Tuple{Type{B.type},A.type})))
end

# The type of the cotangent that the pullback receives, `Union{}` when it is not known
function _cotangent_given(Y::TypeRef)::TypeRef
    isconcretetype(Y.type) || return TypeRef(Union{})
    act = _activity(Y.type)
    return act == ACT_ACTIVE ? TypeRef(cotangent_type(Y.type)) :
           act == ACT_DUPLICATED ? TypeRef(shadow_type_for_arg(Y, act)) : TypeRef(Union{})
end

function _cotangents_misfit(D::TypeRef, ts::TypeList)::Bool
    D.type isa DataType || return false
    D.type <: ChainRulesCore.AbstractZero && return false
    D.type <: Tuple || return isconcretetype(D.type)
    Base.isvatuple(D.type) && return false
    given = _type_list(D.type)
    before = length(given) - length(ts)
    before in (0, 1) || return true
    none = found = false
    for k in 1:length(ts)
        _inactive(ts[k].type) && continue
        d = given[k + before]
        _derivative_misfits(d, ts[k]) && return true
        d.type === Nothing ? (none = true) : (found = true)
    end
    # `nothing` for some arguments only: they may be constant in this call, which is not known here
    return none && !found
end
# Whether a derivative of type `D` cannot be converted to that of a value of type `T`
function _derivative_misfits(D::TypeRef, T::TypeRef)::Bool
    T.type <: Union{Number,AbstractArray} || return false
    return all(U -> _is_no_derivative(U, T), _members(D).refs)
end
function _is_no_derivative(U::TypeRef, T::TypeRef)::Bool
    isconcretetype(U.type) || return false
    return U.type <: Union{Tuple,AbstractString,Symbol} ||
           U.type <: (T.type <: Number ? AbstractArray : Number)
end

#=
 The conversions
=#

# The rule of `f`, whose result becomes a `Y`
struct _ConvertedRule{Y,F}
    f::F
end
_ConvertedRule{Y}(f::F) where {Y,F} = _ConvertedRule{Y,F}(f)
struct _ConvertedPullback{R,P}
    pullback::P
end
_ConvertedPullback{R}(pb::P) where {R,P} = _ConvertedPullback{R,P}(pb)
(p::_ConvertedPullback{R})(dy) where {R} = p.pullback(_as_result(R, dy))
@inline _as_result(::Type{R}, dy::AbstractArray) where {R<:AbstractArray} = convert(R, dy)
@inline _as_result(::Type{R}, dy::Number) where {R<:Number} = ChainRulesCore.ProjectTo(zero(R))(dy)
@inline _as_result(::Type, dy) = dy
@inline function chainrule_fwd(
        rcfg::SIRGradRuleConfig, c::_ConvertedRule{Y}, args...) where {Y}
    y, pullback = chainrule_fwd(rcfg, c.f, args...)
    return (convert(Y, y), _ConvertedPullback{typeof(y)}(pullback))
end
@inline function _call_frule(rcfg::SIRGradForwardRuleConfig, c::_ConvertedRule{Y},
        df, xs::Tuple, dxs::Tuple) where {Y}
    y, dy = _call_frule(rcfg, c.f, df, xs, dxs)
    return (convert(Y, y), dy)
end

# What to call for the rule of `fn` in a call whose result is a `Y`: the function itself, or a `_ConvertedRule`
function _rule_callee(fn::FuncRef, argtypes::TypeRef, Y::TypeRef, forward::Bool)::FuncRef
    isconcretetype(Y.type) && _inactive(Core.Typeof(fn.f)) || return fn
    ts = _type_list(argtypes.type)
    pair = forward ?
           _frule_types(fn, ts, _map_types(T -> _frule_tangent_type(T).type, ts)) :
           _rrule_types(fn, ts)
    _is_pair(pair) || return fn
    R = _part(pair, 1)
    _never_equal(R, Y) && _converts(R, Y) || return fn
    return FuncRef(_construct(_ConvertedRule{Y.type}, fn.f))
end

# The derivative `d` that a rule gives for `x`, with the shape and the type of number of `x`. An array of the CPU goes to the
# device in `accumulate_tangent!`, and in `_materialize_tangent` in forward mode.
@inline _fit_derivative(x, d) = d
@inline function _fit_derivative(x::AbstractArray{T,N}, d::AbstractArray{S}) where {T,N,S}
    e = ndims(d) == N ? d : reshape(d, size(x))
    return T <: Real && S <: Complex ? real.(e) : e
end
