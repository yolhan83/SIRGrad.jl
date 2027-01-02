#=============================================================================
 The rules of SIRGrad

 A rule says how to differentiate the calls of a function, without reading its code. All those of SIRGrad and of its
 extensions are methods of the functions below. They come before the rules of `EnzymeRules` and ChainRules, and do not
 need them.

 Reverse mode, for a function that only reads its arguments:

     keep(config, ::typeof(f), y, (x,)) = copy(x)                        # what the reverse needs, `nothing` by default
     reverse_rule(config, ::typeof(f), dy, kept, (x,), (dx,)) = ...      # adds to `dx`

 SIRGrad calls the function itself, so that a rule cannot change its value, and a derivative of this derivative finds the
 call. For a function that modifies its arguments, or whose result needs a shadow of its own, `augmented_rule` replaces
 `keep`: it makes the call and gives the value, its shadow, and what the reverse needs. `modifies` names the arguments
 that it writes, and the reverse gives them back the content that they had.

 The derivative of an argument travels in one of two ways:
 - an object that holds memory has a shadow, `dx`, of the same shape, where the rule adds. It is `nothing` for a constant;
 - a number, or a struct of numbers, is passed `by_value`: its `dx` is `nothing`, and the reverse returns its cotangent.
 `reverse_rule` returns one entry per argument: a cotangent for those passed by value, `nothing` for the others.
 An argument that holds both has a `Ref` to a full shadow, where the rule adds.

 Forward mode: `forward_rule(f, xs, dxs) -> (y, dy)`. This is enough for any number of directions; a method with
 `Val(B)` before `f` computes `B` of them at once.
=============================================================================#

"""
    ReverseConfig{Result,Args,Restore}(ad)

What a reverse rule may ask about the call that it differentiates: [`by_value`](@ref), [`result_by_value`](@ref),
[`must_restore`](@ref). `ad` is the configuration of the derivative, for a rule that differentiates a function it receives.
"""
struct ReverseConfig{Result,Args,Restore}
    ad::SIRGradConfig
end

"""
    by_value(config, k)::Bool

Whether the reverse must return the cotangent of the argument `k`.
"""
@inline by_value(::ReverseConfig{R,A}, k::Int) where {R,A} = A[k]::Bool
"Whether `dy` is the cotangent of the result, and not its shadow."
@inline result_by_value(::ReverseConfig{R}) where {R} = R::Bool
"""
    must_restore(config)::Bool
    must_restore(config, k)::Bool

Whether the program uses, before the call, the content of an argument that the call overwrites, or that of the argument `k`.
"""
@inline must_restore(::ReverseConfig{R,A,S}) where {R,A,S} = S isa Bool ? S : any(S)
@inline must_restore(::ReverseConfig{R,A,S}, k::Int) where {R,A,S} = S isa Bool ? S :
                                                                     k <= length(S) &&
                                                                     S[k]::Bool

"""
    modifies(f) -> Tuple of Int
    modifies(f, argtypes::Type{<:Tuple})

Positions of the arguments that a function with a rule writes. The rule of a function that is not declared here must not
write any. The second form is for `Core.kwcall`, whose arguments start with the keyword arguments and the function.
"""
modifies(f) = ()
modifies(f, argtypes) = modifies(f)

"""
    reads_back(f, argtypes::Type{<:Tuple})::Bool

Whether the reverse rule of `f` reads the arrays that `f` writes. When it does not, [`must_restore`](@ref) only tells what the rest of the program
needs.
"""
reads_back(f, argtypes) = true

"""
    is_opaque(f, argtypes::Type{<:Tuple})::Bool

Whether no analysis reads the code of `f`, a function that compiles others for instance. Its rule must then refuse itself to write a
derivative in a constant. For this, the derivative of a tuple of arguments is a tuple, with `nothing` for the constants.
"""
is_opaque(f, argtypes) = false

"""
    SimilarCall(signature::Type{<:Tuple}, positions::Int...)

A call whose code has the same effects as that of a function with a rule: `signature` starts with the type of its function, and
`positions` are those of its arguments among the arguments of the function with the rule, 0 for one that is not among them.
"""
struct SimilarCall
    signature::TypeRef
    positions::Vector{Int}
end
function SimilarCall(signature::Type{<:Tuple}, positions::Int...)
    SimilarCall(TypeRef(signature), Int[positions...])
end

"""
    behaves_like(f, argtypes::Type{<:Tuple})::SimilarCall

For a function that calls another one, received as an argument: what it modifies depends on this other function. SIRGrad reads the
code of this [`SimilarCall`](@ref) instead of `modifies(f)`.
"""
behaves_like(f, argtypes) = SimilarCall(TypeRef(Union{}), Int[])

"""
    keep(config, f, y, args::Tuple)

What `reverse_rule` needs from the call `y = f(args...)`. The program may write in the arguments and in `y` afterwards: copy
what is read. The reverse pass may run several times, and must not modify it.
"""
@inline keep(config, f, y, args) = nothing

"""
    augmented_rule(config, f, args::Tuple, shadows::Tuple) -> (y, dy, kept)

Replaces the call of `f` and `keep`. `dy` is the shadow of the result (see [`result_shadow`](@ref)), `nothing` if it is passed by
value or constant.
"""
function augmented_rule end

"""
    reverse_rule(config, f, dy, kept, args::Tuple, shadows::Tuple) -> Tuple

Propagates `dy`, the cotangent of the result or its shadow, to the arguments. For a result that holds both numbers and memory it is
a `MixedCotangent`, with both.
"""
function reverse_rule end

# The call of a function whose rule has no `augmented_rule`
@inline function _call_and_keep(
        config::ReverseConfig, f::F, args::Vararg{Any,N}) where {F,N}
    y = f(args...)
    return (y, keep(config, f, y, args))
end

"""
    result_shadow(config, y)

A new shadow for the result `y`, full of zeros.
"""
function result_shadow(::ReverseConfig, y)
    act = classify_type(Core.Typeof(y))
    return act == ACT_DUPLICATED ? make_shadow(y) :
           act == ACT_MIXED ? extract_fshadow(y) : nothing
end

function _reverse_config(
        result::Bool, values::Vector{Bool}, restores::Bool, ad::SIRGradConfig)
    return _construct(ReverseConfig{result,Tuple(values),restores}, ad)
end
function _reverse_config(
        result::Bool, values::Vector{Bool}, restores::Vector{Bool}, ad::SIRGradConfig)
    return _construct(ReverseConfig{result,Tuple(values),Tuple(restores)}, ad)
end
_constant_type(x::Operand)::TypeRef = TypeRef(typeof(_raw(x)))

function _has_method(rule::FuncRef, middle::TypeList, args::TypeRef,
        by_extension::Bool = false)::Bool
    sig = TypeRef(Tuple{ReverseConfig,_raw_types(middle)...,args.type,Tuple})
    return sig.type !== Union{} && _has_matching_method(rule, sig, by_extension)
end

"""
    has_rule(f, argtypes)::Bool

Whether SIRGrad has a reverse rule for this call. Those of `rules/arrays` are for broadcasts.
"""
function has_rule(f::FuncRef, argtypes::TypeRef)::Bool
    f.f === nothing && return false
    if f.f === Base.Broadcast.materialize || f.f === Base.Broadcast.materialize!
        # An extension may have a rule for types of its package
        return !_is_immutable_array_call(f, argtypes) ||
               _has_reverse_method(f, argtypes, true)
    end
    f.f isa Core.Builtin && return false
    return _has_reverse_method(f, argtypes)
end
function _has_reverse_method(
        f::FuncRef, argtypes::TypeRef, by_extension::Bool = false)::Bool
    return _has_method(FuncRef(reverse_rule), TypeList[Core.Typeof(f.f), Any, Any],
        argtypes, by_extension)
end
function _has_augmented_rule(f::FuncRef, argtypes::TypeRef)::Bool
    return _has_method(FuncRef(augmented_rule), TypeList[Core.Typeof(f.f)], argtypes)
end

"""
    forward_rule(f, xs::Tuple, dxs::Tuple) -> (y, dy)
    forward_rule(::Val{B}, f, xs::Tuple, dxs::Tuple) -> (y, dys)
    forward_rule(config::SIRGradConfig, f, xs::Tuple, dxs::Tuple)

The value and the derivative of `f(xs...)` in the direction `dxs`. A direction is `nothing` for a constant, and so is `dy`.
In the second form the directions are `TangentBatch`es; without it, the first one is used for each of them. The last form is for
a rule that differentiates a function that it receives: `config` says how, and in how many directions.

The rule of a function that modifies its arguments writes their tangents in place, and runs the function once: it has the second
form too.
"""
function forward_rule end

# A rule for one direction written in another module, for more precise types than the rule of SIRGrad for several ones: it comes
# first here too. Not for a function that may modify its arguments: it would run once for each direction.
function _prefers_one_direction(
        f::FuncRef, argtypes::TypeRef, config::SIRGradConfig, world::UInt)::Bool
    one = _forward_rule_method(
        TypeRef(Tuple{typeof(forward_rule),Core.Typeof(f.f),argtypes.type,Tuple}), world)
    one === nothing && return false
    several = _forward_rule_method(
        TypeRef(Tuple{
            typeof(forward_rule),Val{config.width},Core.Typeof(f.f),argtypes.type,Tuple}), world)
    several === nothing && return false
    return one.module !== several.module &&
           Base.morespecific(_rule_arguments(one).type, _rule_arguments(several).type) &&
           !_may_modify_arguments(f, argtypes, config, world)
end
# The method that a call of `forward_rule` with this signature takes
function _forward_rule_method(sig::TypeRef, world::UInt)::Union{Nothing,Method}
    match = Base._which(
        sig.type; world,
        raise = false)::Union{Nothing,Core.MethodMatch}
    return match === nothing ? nothing : match.method
end
# The types of the function and of the arguments that a rule takes
function _rule_arguments(m::Method)::TypeRef
    ps = _params(Base.unwrap_unionall(m.sig))
    return TypeRef(Base.rewrap_unionall(
        Tuple{ps[end - 2],ps[end - 1]}, m.sig))
end

"""
    has_forward_rule(f, argtypes)::Bool

Same as [`has_rule`](@ref) in forward mode. The rules of SIRGrad for the functions of Base read the elements of the tangents:
an array that computes its own only takes those of its package.
"""
function has_forward_rule(f::FuncRef, argtypes::TypeRef)::Bool
    _forward_rule_takes_config(f, argtypes) && return true
    sig = TypeRef(Tuple{Core.Typeof(f.f),argtypes.type,Tuple})
    hasmethod(forward_rule, sig.type) || return false
    return _takes_objects(f) ||
           !_is_computed_array_call(f, argtypes, get_world_counter()) ||
           _has_matching_method(FuncRef(forward_rule), sig, true)
end
# The helpers of SIRGrad and `deepcopy` handle an array as any object, without reading its elements
function _takes_objects(f::FuncRef)::Bool
    return f.f isa Core.Builtin || f.f === deepcopy ||
           f.f isa Function && _module_of(TypeRef(typeof(f.f))) === (@__MODULE__)
end
function _forward_rule_takes_config(f::FuncRef, argtypes::TypeRef)::Bool
    return hasmethod(
        forward_rule, Tuple{SIRGradConfig,Core.Typeof(f.f),argtypes.type,Tuple})
end
function _forward_rule_takes_lanes(f::FuncRef, argtypes::TypeRef, width::Int)::Bool
    return hasmethod(forward_rule,
        Tuple{_FwdLanes{width,typeof(_DEFAULT_FWD_OPTS)},Core.Typeof(f.f),
            argtypes.type,Tuple})
end
