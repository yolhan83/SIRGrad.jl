#=============================================================================
 Functions called by a function that has a rule

 The rule of a function such as `tmap(f, x)` must differentiate `f`, which it receives. These tools run the two passes of a
 function of the rule, that calls `f`, as often as the rule needs and in any task: each run has a tape of its own.

 `f` runs once, in the forward pass: its effects are not repeated, and a function that draws random numbers has the derivative
 of what it returned.

 The forward mode around the reverse mode, for second derivatives, runs the same rule on several `lanes`: the values, then their
 derivative in each direction. Everything that a rule does with a value, it does with each lane. A lane is `nothing` when it
 has no derivative. Without this outer mode there is one lane, and `outer` is `nothing`.
=============================================================================#

"""
    _Lanes{W}(config)

The outer forward mode, with its number of directions `W` in its type: a derivative around these tools then knows how many lanes
there are. As a value, each tuple of lanes would have an unknown length for it.
"""
struct _Lanes{W}
    config::SIRGradConfig
end
_lanes_of(config::SIRGradConfig) = _Lanes{config.width}(config)
_lanes_of(::Nothing) = nothing
const _Outer = Union{Nothing,SIRGradConfig,_Lanes}

"`op` on each lane of `xs`."
_each_lane(op::F, xs::Tuple...) where {F} = ntuple(
    k -> op(map(x -> x[k], xs)...), length(xs[1]))

"""
    called_plan(config, f, args, activities; aliased = false, restore = false)

The two passes of `f(args...)`. `aliased`: two arguments may share memory. `restore`: the reverse gives back their content to
the arguments that `f` modifies.
"""
function called_plan(config::ReverseConfig, f, args::Tuple, activities::Tuple;
        aliased::Bool = false, restore::Bool = false)
    return get_or_compile_plan(f, Tuple{map(Core.Typeof, args)...}, activities,
        _child_config(config.ad, aliased, restore))
end

"What the reverse pass of one run needs. `xs` and `shadows` have one tuple of arguments per lane."
struct CalledRecord{T<:Tuple,X<:Tuple,S<:Tuple,Y<:Tuple}
    tapes::T
    xs::X
    shadows::S
    ys::Y
end

"""
    record_call(outer, plan, f, xs, shadows)::CalledRecord

Forward pass of `f(xs[1]...)`.
"""
function record_call(
        outer::SIRGradConfig, plan::CompiledADPlan, f, xs::Tuple, shadows::Tuple)
    return record_call(_lanes_of(outer), plan, f, xs, shadows)
end
function record_call(outer::Union{Nothing,_Lanes}, plan::CompiledADPlan, f, xs::Tuple,
        shadows::Tuple)
    # Read in the type of the pass, which the compiler knows
    T = _first_argument(plan.fwds_mc)
    tapes = map(_ -> _empty_tape(T), xs)
    ys = _run_lanes(outer, plan.fwds_mc,
        _each_lane(
            (tape, x, dx) -> (tape, f, x..., nothing, dx...), tapes, xs, shadows))
    return CalledRecord(tapes, xs, shadows, ys)
end

"""
    replay_call(outer, plan, f, record, dys) -> one tuple per lane

Reverse pass: `dys` is the cotangent of the result, `nothing` for zero. Gives the cotangents of the arguments passed by value.
"""
function replay_call(
        outer::SIRGradConfig, plan::CompiledADPlan, f, r::CalledRecord, dys::Tuple)
    return replay_call(_lanes_of(outer), plan, f, r, dys)
end
function replay_call(outer::Union{Nothing,_Lanes}, plan::CompiledADPlan, f,
        r::CalledRecord, dys::Tuple)
    rev = plan.rev_mc
    seeds = map(dy -> _seed_of(plan, rev, r.ys[1], dy), dys)
    grads = _run_lanes(outer,
        rev,
        _each_lane(
            (tape, dy, x, dx) -> (tape, dy, f, x..., nothing, dx...), r.tapes, seeds, r.xs,
            r.shadows))
    # Without the function of the rule
    return map(g -> g === nothing ? nothing : Base.tail(g), grads)
end

# The cotangent that the reverse pass takes for the result `y`, `nothing` standing for zero
function _seed_of(plan::CompiledADPlan, rev, y, dy)
    _takes_mixed(_seed_type(rev), plan) && return _fit_dret(rev, mixed_cotangent(y, dy))
    dy === nothing || return _fit_dret(rev, _structural(dy))
    return _fit_dret(
        rev, plan.ret_activity == ACT_DUPLICATED ? make_shadow(y) : nothing)
end

_first_argument(::MistyClosure{<:Core.OpaqueClosure{A}}) where {A} = fieldtype(A, 1)
_run_lanes(::Nothing, mc::MistyClosure, lanes::Tuple{Tuple}) = (_call_ad(mc, lanes[1]...),)
# By `_call_opaque`, whose rule only calls itself: a derivative around this one needs no other rule, and does not read the
# compiler
function _run_lanes(outer::_Lanes{W}, mc::MistyClosure, lanes::Tuple) where {W}
    xs = lanes[1]
    dxs = ntuple(
        i -> _joined_lanes(outer, xs[i], map(l -> l[i], Base.tail(lanes))), Val(length(xs)))
    y, dy = _call_opaque(_with_discarded_result(outer.config, false),
        _opaque_activity(dxs), Val(W), mc.oc, xs..., nothing, dxs...)
    return (y, _separate_lanes(outer, y, dy)...)
end
"The tangent of `x` that forward mode expects, from the lanes that hold it."
function _joined_lanes(::_Lanes{W}, x, ds::Tuple) where {W}
    (_is_fwd_inactive(Core.Typeof(x)) || all(isnothing, ds)) && return nothing
    full = map(d -> d === nothing ? zero_tangent(x) : to_tangent(x, d), ds)
    return W == 1 ? full[1] : TangentBatch(full)
end
function _separate_lanes(::_Lanes{W}, y, dy) where {W}
    dy === nothing && return ntuple(Returns(nothing), Val(W))
    W == 1 && return (to_tangent(y, dy),)
    return to_tangent_batch(Val(W), y, dy).vals
end

#=
 The derivative of an argument, for a rule that runs a function several times at once
=#

"Activity of the argument `x`, whose shadow is `dx`, in a call that receives it as the rule does."
function argument_activity(value::Bool, x, dx)::ActivityKind
    value && return ACT_ACTIVE
    dx === nothing && return ACT_CONST
    act = classify_type(Core.Typeof(x))
    return act == ACT_CONST ? ACT_CONST : act == ACT_MIXED ? ACT_MIXED : ACT_DUPLICATED
end
"The shadow that the passes of a function expect, from the one that a rule receives."
passed_shadow(::Nothing, act::ActivityKind) = nothing
function passed_shadow(dx, act::ActivityKind)
    act == ACT_MIXED ? _fshadow_part(dx[], dx[]) :
    act == ACT_DUPLICATED ? _as_shadow(dx, Val(ACT_DUPLICATED)) : nothing
end
"A new one, full of zeros."
private_shadow(x, act::ActivityKind) = _make_arg_shadow(x, act)
"Adds the content of a private shadow to the shadow of the argument."
function add_shadow!(dx, private, act::ActivityKind)
    (dx === nothing || private === nothing) && return nothing
    accumulate_tangent!(passed_shadow(dx, act), private)
    return nothing
end
add_cotangent(::Nothing, b) = b
add_cotangent(a, ::Nothing) = a
add_cotangent(::Nothing, ::Nothing) = nothing
add_cotangent(a, b) = accumulate_tangent(a, b)

#=
 What the function called does
=#

const _CalledEffects = @NamedTuple{written::Vector{Int}, in_turn::Bool}
const _CALLED_EFFECTS = Dict{_Key,_CalledEffects}()
_clear_called_effects!() = (empty!(_CALLED_EFFECTS); nothing)

"""
    called_effects(config, signature) -> (; written, in_turn)

`written`: positions of the arguments that a call of this signature modifies, that of its function being 0. `in_turn`: it uses `threadid()`, so that
several tasks may use the same memory one after the other. Refuses what the reverse of a parallel program cannot follow, such
as a lock.
"""
function called_effects(config::ReverseConfig, signature::Type{<:Tuple})::_CalledEffects
    world = get_world_counter()
    key = _Key((signature, world, config.ad))
    known = lock(() -> get(_CALLED_EFFECTS, key, nothing), _PLAN_CACHE_LOCK)
    known === nothing || return known
    Base.isdispatchtuple(signature) || return (
        written = collect(0:(fieldcount(signature) - 1)), in_turn = true)
    inspection = _LoopInspection(config.ad, world, TypeRef[], Ref(false))
    _inspect_function!(inspection, TypeRef(signature))
    mutated = _call_params(TypeRef(signature), config.ad, world).mutated
    effects = (written = mutated .- 1, in_turn = inspection.reused[])
    lock(() -> (_CALLED_EFFECTS[key] = effects), _PLAN_CACHE_LOCK)
    return effects
end

#=
 Forward mode
=#

"""
    called_derivative(config, f, df, signature, active) -> d

`d(xs, dxs)` gives the value and the derivative of `f(xs...)`. `signature` is the `Tuple` type of the arguments, and `active`
tells which ones have a derivative.
"""
function called_derivative(
        config::SIRGradConfig, f, df, signature::Type{<:Tuple}, active::Tuple)
    Base.isdispatchtuple(signature) || return _CalledAtRunTime(config, f, df)
    tt = Tuple{typeof(_nested_apply),Core.Typeof(f),signature.parameters...}
    mask = (false, df !== nothing, active...)
    plan = _forward_plan(tt, mask, _with_discarded_result(config, false))
    return _CalledDerivative(plan.closure, f, df)
end
struct _CalledDerivative{C,F,D}
    closure::C
    f::F
    df::D
end
@inline (d::_CalledDerivative)(xs::Tuple, dxs::Tuple) = d.closure(
    _nested_apply, d.f, xs..., nothing, d.df, dxs...)
struct _CalledAtRunTime{F,D}
    config::SIRGradConfig
    f::F
    df::D
end
(d::_CalledAtRunTime)(xs::Tuple, dxs::Tuple) = forward_call(d.config, d.f, d.df, xs, dxs)

"The directions that a rule with `config` receives, each of the type of its argument."
full_tangents(outer::Union{SIRGradConfig,_Lanes}, xs::Tuple, dxs::Tuple) = map(
    (x, d) -> full_tangent(outer, x, d), xs, dxs)
full_tangent(config::SIRGradConfig, x, d) = full_tangent(_lanes_of(config), x, d)
function full_tangent(::_Lanes{W}, x, d) where {W}
    (d === nothing || _is_fwd_inactive(Core.Typeof(x))) && return nothing
    return W == 1 ? to_tangent(x, d) : to_tangent_batch(Val(W), x, d)
end
"One direction after the other, as a tuple."
directions(config::SIRGradConfig, d) = directions(_lanes_of(config), d)
directions(::_Lanes{W}, ::Nothing) where {W} = ntuple(Returns(nothing), Val(W))
directions(::_Lanes{W}, d) where {W} = W == 1 ? (d,) : d.vals
"The other way."
from_directions(config::SIRGradConfig, ds::Tuple) = from_directions(_lanes_of(config), ds)
function from_directions(::_Lanes{W}, ds::Tuple) where {W}
    all(isnothing, ds) ? nothing :
    W == 1 ? ds[1] : TangentBatch(ds)
end
