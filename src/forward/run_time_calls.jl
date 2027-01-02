#=============================================================================
 Run-time rule resolution (dynamic dispatch)
=============================================================================#

@inline _entry_rule(f::F, xs::Tuple, dxs::Tuple) where {F} = forward_rule(
    f, xs, _entry_tangents(f, dxs))
@inline _entry_rule(l::_FwdLanes{1}, f::F, xs::Tuple, dxs::Tuple) where {F} = forward_rule(
    l, f, xs, _entry_tangents(f, dxs))
@inline _entry_rule(l::_FwdLanes{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F} = forward_rule(
    l, f, xs, _entry_tangents_batch(Val(B), f, dxs))

const _FWD_RULE_CACHE = Dict{Tuple{Type,SIRGradConfig},Tuple{Symbol,UInt}}()
_clear_forward_rules!() = (empty!(_FWD_RULE_CACHE); nothing)

@inline _to_tangent_or_nothing_batch(::Val{B}, x, ::Nothing) where {B} = nothing
@inline _to_tangent_or_nothing_batch(w::Val{B}, x, dx) where {B} = to_tangent_batch(
    w, x, dx)

function _forward_call_rule(config::SIRGradConfig, f, xs::Tuple, d::Tuple)
    argtypes = TypeRef(Tuple{map(Core.Typeof, xs)...})
    _forward_rule_takes_config(FuncRef(f), argtypes) &&
        return forward_rule(config, f, xs, d)
    if (config.width == 1 ||
        !_prefers_one_direction(FuncRef(f), argtypes, config, get_world_counter())) &&
       _forward_rule_takes_lanes(FuncRef(f), argtypes, config.width)
        return _entry_rule(_fwd_lanes(config), f, xs, d)
    end
    config.width == 1 && return forward_rule(f, xs, _entry_tangents(f, d))
    _prefers_one_direction(FuncRef(f), argtypes, config, get_world_counter()) ?
    _rule_by_lanes(Val(config.width), f, xs, d) :
    _entry_rule_batch(Val(config.width), f, xs, d)
end
function _forward_call_enzyme(
        config::SIRGradConfig, f, dfm, R, xs::Tuple, d::Tuple, world::UInt)
    rule = _select_enzyme_forward(f, Tuple{map(Core.Typeof, xs)...},
        R, (dfm !== nothing, map(!isnothing, d)...), config.width, world)
    rule === :enzyme_scalar &&
        return _enzyme_forward_lanes(Val(config.width), f, dfm, R, xs, d)
    config.width == 1 ? enzyme_forward(f, dfm, R, xs, d) :
    enzyme_forward_batch(Val(config.width), f, dfm, R, xs, d)
end
function _forward_call_chainrule(config::SIRGradConfig, f, dfm, xs::Tuple, d::Tuple)
    rcfg = SIRGradForwardRuleConfig(config)
    modified = _modified_arguments(FuncRef(f), TypeRef(Tuple{map(Core.Typeof, xs)...}),
        config, get_world_counter())
    if !isempty(modified)
        k = Tuple(modified)
        return config.width == 1 ?
               chainrule_forward_modifying(rcfg, k, f, dfm, xs, d) :
               chainrule_forward_restored(Val(config.width), rcfg, k, f, dfm, xs, d)
    end
    config.width == 1 ? chainrule_forward(rcfg, f, dfm, xs, d) :
    chainrule_forward_batch(Val(config.width), rcfg, f, dfm, xs, d)
end

# The plans of a call whose argument types are a small `Union`: its concrete signatures (`Val`s), which of the function and
# the arguments are active (`Val`s), and one closure for each signature. `forward_split` chooses one with `isa` in
# code that the compiler sees, as `@unionsplit` of WrappedUnions does for a wrapped type
struct _SplitPlans{S<:Tuple,M<:Tuple,C<:Tuple}
    sigs::S
    mask::M
    closures::C
end

const _SPLIT_ARGS = Tuple{_SplitPlans,Val,Any,Any,Tuple,Tuple}

function _split_plans(
        sigs::Vector{TypeRef}, active::Vector{Bool}, closures::Vector{Operand})
    return _SplitPlans(Tuple(Val(s.type) for s in sigs), Tuple(Val(a) for a in active),
        Tuple(_raw(c) for c in closures))
end

@noinline _throw_split() = throw(ArgumentError(
    "SIRGrad: the run-time types of a call are none of those it was compiled for"))

@inline _split_tangent(::Val{false}, w, x, d) = nothing
@inline _split_tangent(::Val{true}, ::Val{1}, x, d) = to_tangent(x, d)
@inline _split_tangent(::Val{true}, w::Val, x, d) = to_tangent_batch(w, x, d)

# Tuple construction widens type objects. T isa Type{T} holds even when
# (T,) isa Tuple{Type{T}} does not, so check and narrow each argument.
@inline _split_matches(t, ::Val{S}) where {S} = all(map(isa, t, fieldtypes(S)))
@inline function _split_call(c, ::Val{S}, mask, w, t, dt) where {S}
    u = map(Core.typeassert, t, fieldtypes(S))
    return c(u..., map((m, x, dx) -> _split_tangent(m, w, x, dx), mask, u, dt)...)
end
# Without recursion, which the types of the closures would make too deep for inference (at most 4 signatures)
@inline function forward_split(p::_SplitPlans, w::Val, f, df, xs::Tuple, dxs::Tuple)
    t, dt = (f, xs...), (df, dxs...)
    s, c = p.sigs, p.closures
    n = length(s)
    _split_matches(t, s[1]) && return _split_call(c[1], s[1], p.mask, w, t, dt)
    n >= 2 && _split_matches(t, s[2]) && return _split_call(c[2], s[2], p.mask, w, t, dt)
    n >= 3 && _split_matches(t, s[3]) && return _split_call(c[3], s[3], p.mask, w, t, dt)
    n >= 4 && _split_matches(t, s[4]) && return _split_call(c[4], s[4], p.mask, w, t, dt)
    return _throw_split()
end

"""
    forward_call(config, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Differentiate `f(xs...)` with the rule or plan selected from the run-time types. Used when the argument types
are not known at compile time.
"""
function forward_call(config::SIRGradConfig, f, df, xs::Tuple, dxs::Tuple)
    B = config.width
    d = B == 1 ? _map_args(to_tangent_or_nothing, xs, dxs) :
        _map_args((x, dx) -> _to_tangent_or_nothing_batch(Val(B), x, dx), xs, dxs)
    if f isa Core.OpaqueClosure
        return _call_opaque(
            config, _opaque_activity(d), Val(B), f, xs..., nothing, d...)
    end
    dfm = B == 1 ? to_tangent_or_nothing(f, df) :
          _to_tangent_or_nothing_batch(Val(B), f, df)
    if dfm === nothing && all(isnothing, d)
        y = f(xs...)
        return (y, B == 1 ? zero_tangent(y) : zero_tangent_batch(Val(B), y))
    end
    tt = Tuple{Core.Typeof(f),map(Core.Typeof, xs)...}
    world = get_world_counter()
    rule = lock(_PLAN_CACHE_LOCK) do
        rule_world = _latest_rule_world_locked(world)
        entry = get(_FWD_RULE_CACHE, (tt, config), nothing)
        if entry !== nothing && entry[2] >= rule_world
            return entry[1]
        end
        r = resolve_forward_rule(FuncRef(f), Tuple{map(Core.Typeof, xs)...}, config)
        _FWD_RULE_CACHE[(tt, config)] = (r, world)
        return r
    end
    if rule === :inactive
        return (f(xs...), nothing)
    elseif rule === :rule
        return Base.invokelatest(_forward_call_rule, config, f, xs, d)
    elseif rule === :enzyme || rule === :enzyme_scalar
        R = infer_return_type(FuncRef(f), Tuple{map(Core.Typeof, xs)...}, world)
        return Base.invokelatest(_forward_call_enzyme, config, f, dfm, R, xs, d, world)
    elseif rule === :chainrule
        return Base.invokelatest(_forward_call_chainrule, config, f, dfm, xs, d)
    end
    plan = _forward_plan(tt, (dfm !== nothing, map(!isnothing, d)...), config)
    return plan.closure(f, xs..., dfm, d...)
end

# Base.map uses a Vector{Any} for long tuples. Keep each argument and its tangent at a known index.
@generated function _map_args(f, xs::Tuple, ys::Tuple)
    n = min(fieldcount(xs), fieldcount(ys))
    return Expr(:tuple, (:(f(getfield(xs, $i), getfield(ys, $i))) for i in 1:n)...)
end
@generated function _opaque_activity(d::Tuple)
    flags = [:(!isnothing(getfield(d, $i))) for i in 1:fieldcount(d)]
    return :(Val((false, $(flags...))))
end

@inline to_tangent_or_nothing(x, ::Nothing) = nothing
@inline to_tangent_or_nothing(x, dx) = to_tangent(x, dx)

_component_tangents(t::Tuple, ::Nothing) = map(Returns(nothing), t)
_component_tangents(t::Tuple, dc) = map(_component_tangent, t, Tuple(dc))
function _component_tangents_batch(::Val{B}, t::Tuple, ::Nothing) where {B}
    map(Returns(nothing), t)
end
function _component_tangents_batch(w::Val{B}, t::Tuple, dc::TangentBatch{B}) where {B}
    lanes = map(Tuple, dc.vals)
    return ntuple(Val(length(t))) do j
        _is_fwd_inactive(typeof(t[j])) ? nothing :
        TangentBatch(ntuple(b -> lanes[b][j], w))
    end
end

# A second forward pass must differentiate the selected computation, never cache
# lookup (locks, world ages, atomic slots). Specializing this call on the runtime
# types lets the ordinary transform select the inner rule, including custom JVPs.
# The arguments are written one by one: beyond 32, Julia does not infer `f(xs...)`, and the plan would hold the same call again.
@generated _nested_apply(f, xs::Vararg{Any,N}) where {N} = Expr(
    :call, :f, (:(getfield(xs, $i)) for i in 1:N)...)

function _nested_forward(w::Val{B}, ::typeof(forward_call), args, ds) where {B}
    config, f, df, xs, dxs = args
    tt = Tuple{typeof(_nested_apply),Core.Typeof(f),map(Core.Typeof, xs)...}
    mask = (false, df !== nothing, map(!isnothing, dxs)...)
    plan = _forward_plan(tt, mask, config)
    d = B == 1 ? _component_tangents(xs, ds[4]) : _component_tangents_batch(w, xs, ds[4])
    dd = B == 1 ? _component_tangents(dxs, ds[5]) : _component_tangents_batch(w, dxs, ds[5])
    return _pushforward_plan(
        w, config, plan, (_nested_apply, f, xs..., nothing, df, dxs...),
        (nothing, ds[2], d..., nothing, ds[3], dd...))
end

# The rule of `_call_opaque` calls `_call_opaque` again, on the closure that differentiates the first one: whatever the
# order, this rule is the only one needed, and all its types follow from those of its arguments. Through `forward_call`,
# the next order would differentiate a call without types.
# The arguments are written one by one: their number doubles at each order, and Julia does not infer `f(xs...)` beyond 32.
@generated function _nested_forward(
        w::Val{B}, ::typeof(_call_opaque), args::Tuple, ds::Tuple) where {B}
    total = fieldcount(args)
    xs = Any[:(getfield(args, $i)) for i in 4:total]
    # With the trailing flag of `_ForwardClosure`
    push!(xs, true)
    dxs = Any[:(_materialized(w, getfield(args, $i), getfield(ds, $i))) for i in 4:total]
    push!(dxs, nothing)
    names = [Symbol(:d, i) for i in eachindex(dxs)]
    # The closure that differentiates the first one: its plan is looked up when the program runs, but its type is known, as
    # in `_call_opaque`
    Mask, W, O = _params(fieldtype(args, 2))[1], _params(fieldtype(args, 3))[1],
    fieldtype(args, 4)
    sig_params = _params(_params(O)[1])
    types = TypeList(Tuple(begin
                               F = fieldtype(args, 4 + i)
                               S = i <= length(sig_params) ? sig_params[i] : Any
                               Base.isType(S) && S <: F ? S : F
                           end
    for i in 1:((total - 5) ÷ 2)))
    argtypes = Tuple{_raw_types(types)...}
    inner = :(_plan_of_opaque(getfield(args, 4), $Mask, config, TypeRef($argtypes)))
    R = _params(O)[2]
    inner = if Base.isconcretetype(R)
        C = _forward_closure_type(vcat(TypeList[O], types), Mask, R, W)
        :(getfield($inner.closure::$C, 1))
    else
        :(_opaque_closure($inner))
    end
    return quote
        config = getfield(args, 1)
        inner = $inner
        outer = _with_discarded_result(_with_width(config, B), false)
        $((:($name = $dx) for (name, dx) in zip(names, dxs))...)
        mask = _opaque_activity(($(names...),))
        return _call_opaque(outer, mask, w, inner, $(xs...), nothing, $(names...))
    end
end
@inline _materialized(::Val{1}, x, dx) = to_tangent_or_nothing(x, dx)
@inline _materialized(w::Val, x, dx) = _to_tangent_or_nothing_batch(w, x, dx)
_opaque_mask(::Val{M}) where {M} = M

function _pushforward_plan(::Val{B}, config, plan, xs, ds) where {B}
    # The inner plan has already handled discarded results. The outer width
    # is independent of the inner one. Include _ForwardClosure's trailing flag.
    outer = _with_discarded_result(_with_width(config, B), false)
    return forward_call(
        outer, _opaque_closure(plan), nothing, (xs..., true), (ds..., nothing))
end

for f in (forward_call, _call_opaque)
    @eval forward_rule(::typeof($f), args::Tuple, ds::Tuple) = _nested_forward(
        Val(1), $f, args, ds)
    @eval forward_rule(w::Val, ::typeof($f), args::Tuple, ds::Tuple) = _nested_forward(
        w, $f, args, ds)
end

# What a splat gives: an array may have its own `iterate`
function _iterated(c::AbstractArray)
    y = eltype(c)[]
    for v in c
        push!(y, v)
    end
    return y
end
# `f(conts[1]..., conts[2]..., ...)`
function forward_apply(config::SIRGradConfig, f, df, conts::Tuple, dconts::Tuple)
    xs, dxs = (), ()
    B = config.width
    for (c, dc) in zip(conts, dconts)
        # The elements of its tangent are not those that the function receives
        if dc !== nothing && c isa AbstractArray &&
           needs_structural_read(typeof(c))
            c, dc = forward_call(config, _iterated, nothing, (c,), (dc,))
        end
        t = Tuple(c)
        xs = (xs..., t...)
        if dc === nothing
            dxs = (dxs..., map(Returns(nothing), t)...)
        elseif B == 1
            dxs = (dxs..., _component_tangents(t, to_tangent(c, dc))...)
        else
            dxs = (dxs...,
                _component_tangents_batch(Val(B), t, to_tangent_batch(Val(B), c, dc))...)
        end
    end
    return forward_call(config, f, df, xs, dxs)
end

#=============================================================================
 Constant memory given to a function chosen when the program runs

 A constant array stored in a structure has a tangent there, made of zeros. When this function writes a derivative into it,
 a read of the array itself would miss it.
=============================================================================#

# The tangents of the constants in what the call receives, the function included
@noinline function _constant_tangents(constants::Tuple, xs::Tuple, dxs::Tuple)::Vector{Any}
    memory, seen, found = Base.IdSet{Any}(), Base.IdSet{Any}(), Any[]
    foreach(c -> _collect_memory!(memory, _constant_value_of(c)), constants)
    for (x, dx) in zip(xs, dxs)
        dx isa TangentBatch ?
        foreach(d -> _collect_tangents!(found, memory, seen, x, d), dx.vals) :
        _collect_tangents!(found, memory, seen, x, dx)
    end
    return found
end
@noinline function _check_constants(tangents::Vector{Any})
    seen = Base.IdSet{Any}()
    all(d -> _is_zero_everywhere(seen, d), tangents) || _throw_const_write()
    return nothing
end
_constant_value_of(c) = c
_constant_value_of(c::_SharedObject) = _shared_value(c)
# Two arrays may share their elements, as `x` and `vec(reshape(x, 2, 2))`
_memory_of(@nospecialize(x)) = x isa Array ? getfield(x, :ref).mem : x
function _has_parts(@nospecialize(x))
    !(_is_value_type(typeof(x)) ||
      x isa Union{Module,Type,Core.MethodInstance,Method} ||
      x isa Function && isbits(x))
end
function _collect_memory!(memory::Base.IdSet{Any}, @nospecialize(x))
    _has_parts(x) && !(_memory_of(x) in memory) || return nothing
    ismutable(x) && push!(memory, _memory_of(x))
    _each_part(p -> _collect_memory!(memory, p), x)
    return nothing
end
function _each_part(f::F, @nospecialize(x)) where {F}
    if x isa Union{Array,Memory}
        _is_value_type(eltype(x)) || foreach(i -> isassigned(x, i) && f(x[i]), eachindex(x))
    elseif !(x isa AbstractGPUArray)
        foreach(i -> isdefined(x, i) && f(getfield(x, i)), 1:nfields(x))
    end
    return nothing
end
# `dx` has the form of `x`
function _collect_tangents!(found::Vector{Any}, memory::Base.IdSet{Any},
        seen::Base.IdSet{Any}, @nospecialize(x), @nospecialize(dx))
    _has_parts(x) && typeof(x) === typeof(dx) && !(dx in seen) || return nothing
    ismutable(dx) && push!(seen, dx)
    _memory_of(x) in memory && push!(found, dx)
    # Also inside: the call may take a part out of an object
    if x isa Union{Array,Memory}
        _is_value_type(eltype(x)) && return nothing
        for i in eachindex(x)
            isassigned(x, i) && isassigned(dx, i) &&
                _collect_tangents!(found, memory, seen, x[i], dx[i])
        end
    elseif !(x isa AbstractGPUArray)
        for i in 1:nfields(x)
            isdefined(x, i) && isdefined(dx, i) &&
                _collect_tangents!(found, memory, seen, getfield(x, i), getfield(dx, i))
        end
    end
    return nothing
end
function _is_zero_everywhere(seen::Base.IdSet{Any}, @nospecialize(dx))::Bool
    dx isa Union{Nothing,Number} && return _is_fwd_inactive(typeof(dx)) || iszero(dx)
    dx isa AbstractGPUArray && return _is_zero_tangent(dx)
    # Not only the memory that `dx` refers to: also the numbers of an object made of bits, as in an array of tuples
    _is_fwd_inactive(typeof(dx)) && return true
    if ismutable(dx)
        dx in seen && return true
        push!(seen, dx)
    end
    # The elements of an array, and the fields of anything else
    dx isa Union{Array,Memory} && return all(
        i -> !isassigned(dx, i) || _is_zero_everywhere(seen, dx[i]), eachindex(dx))
    return all(i -> !isdefined(dx, i) || _is_zero_everywhere(seen, getfield(dx, i)),
        1:nfields(dx))
end
for f in (_constant_tangents, _check_constants)
    push!(_INACTIVE_CALLS, FuncRef(f))
    @eval EnzymeRules.inactive(::typeof($f), args...) = nothing
end
