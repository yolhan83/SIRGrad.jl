#=============================================================================
 Forward rules for Base threading and synchronization primitives

 Locks, semaphores, events, and conditions carry no derivatives in forward
 mode: the tangent is computed inside the critical section alongside the
 value. Rules are restricted to concrete Base synchronization types so custom
 `AbstractLock` subtypes with differentiable mutations are never silently
 treated as inactive. Reverse mode intentionally keeps refusing these (task
 ordering is not recorded on the tape), so these rules are forward-only and
 do not mark lock types as globally inactive.
=============================================================================#

# `GenericCondition{SpinLock}` is used internally by `ReentrantLock`/`Semaphore`/`Event` on Julia 1.13.
const _BaseCondition = Union{Threads.Condition,Base.GenericCondition{Threads.SpinLock}}
const _Lockable = Union{ReentrantLock,Threads.SpinLock,_BaseCondition}
const _SyncTypes = Union{
    Type{ReentrantLock},Type{Threads.SpinLock},Type{Base.Semaphore},Type{Base.Event},
    Type{Threads.Condition}}
const _LockOps = Union{typeof(lock),typeof(unlock),typeof(trylock),typeof(islocked)}
const _SemOps = Union{typeof(Base.acquire),typeof(Base.release)}
const _EventOps = Union{typeof(notify),typeof(wait),typeof(reset)}
const _CondOps = Union{typeof(notify),typeof(wait)}

# Pure synchronization calls that never read or write differentiated values (used by `constant_writes.jl`
# in forward mode so Julia 1.13's `current_task()` inside `lock`/`wait` is not mistaken for `task_local_storage`).
function _is_inactive_sync_call(types::TypeList)::Bool
    n = length(types)
    n == 0 && return false
    F = types[1].type
    F <: _SyncTypes && return true
    if n == 2
        A = types[2].type
        return (F <: _LockOps && A <: _Lockable) ||
               (F <: _SemOps && A <: Base.Semaphore) ||
               (F <: _EventOps && A <: Base.Event) ||
               (F <: _CondOps && A <: _BaseCondition)
    elseif n == 4 && F === typeof(Core.kwcall)
        return types[2].type <: NamedTuple && types[3].type <: _CondOps &&
               types[4].type <: _BaseCondition
    end
    return false
end

# Block inlining in `SIRGradInterpreter` (forward mode only) for Base synchronization calls that have a `forward_rule`.
function _is_sync_forward_call(f_val::FuncRef, arg_params::TypeList)::Bool
    f = f_val.f
    f === nothing && return false
    n = length(arg_params)
    if f === Core.kwcall && n >= 3
        K = _unwrap_type(arg_params[2]).type
        A = _unwrap_type(arg_params[3]).type
        return (K === typeof(notify) || K === typeof(wait)) && A <: _BaseCondition
    end
    f isa DataType &&
        f <: Union{ReentrantLock,Threads.SpinLock,Base.Semaphore,Base.Event,
            Threads.Condition} && return true
    if n == 1
        A = _unwrap_type(arg_params[1]).type
        return (f isa _LockOps && A <: _Lockable) ||
               (f isa _SemOps && A <: Base.Semaphore) ||
               (f isa _EventOps && A <: Base.Event) ||
               (f isa _CondOps && A <: _BaseCondition)
    elseif n == 2
        A = _unwrap_type(arg_params[2]).type
        return (f === lock && A <: _Lockable) ||
               (f === Base.acquire && A <: Base.Semaphore) ||
               (f === notify && _unwrap_type(arg_params[1]).type <: _BaseCondition)
    end
    return false
end

for T in (ReentrantLock, Threads.SpinLock, Base.Semaphore, Base.Event, Threads.Condition)
    @eval @inline forward_rule(::Type{$T}, xs::Tuple, ::Tuple) = ($T(xs...), nothing)
end

for f in (lock, unlock, trylock, islocked)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{_Lockable}, ::Tuple) = (
        $f(xs...), nothing)
end

@inline function forward_rule(
        cfg::SIRGradConfig, ::typeof(lock), xs::Tuple{Any,_Lockable}, dxs::Tuple)
    f, l = xs
    df = dxs[1]
    lock(l)
    try
        return forward_call(cfg, f, df, (), ())
    finally
        unlock(l)
    end
end

for f in (Base.acquire, Base.release)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{Base.Semaphore}, ::Tuple) = (
        $f(xs...), nothing)
end

@inline function forward_rule(
        cfg::SIRGradConfig, ::typeof(Base.acquire), xs::Tuple{Any,Base.Semaphore}, dxs::Tuple)
    f, s = xs
    df = dxs[1]
    Base.acquire(s)
    try
        return forward_call(cfg, f, df, (), ())
    finally
        Base.release(s)
    end
end

for f in (notify, wait, reset)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{Base.Event}, ::Tuple) = (
        $f(xs...), nothing)
end

@inline forward_rule(::typeof(notify), xs::Tuple{_BaseCondition}, ::Tuple) = (
    notify(xs...), nothing)
@inline forward_rule(::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(notify),_BaseCondition}, ::Tuple) = (
    Core.kwcall(xs...), nothing)
@inline function forward_rule(
        ::typeof(notify), xs::Tuple{_BaseCondition,Any}, dxs::Tuple)
    if dxs[2] !== nothing
        err = ArgumentError(
            "SIRGrad forward mode cannot propagate derivatives through `notify` with an active value.")
        # Wake any waiting tasks with the error so `@threads`/`@sync` cannot deadlock.
        notify(xs[1], err; error = true)
        throw(err)
    end
    return notify(xs...), nothing
end
@inline function forward_rule(::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(notify),_BaseCondition,Any}, dxs::Tuple)
    if dxs[4] !== nothing
        err = ArgumentError(
            "SIRGrad forward mode cannot propagate derivatives through `notify` with an active value.")
        notify(xs[3], err; error = true)
        throw(err)
    end
    return Core.kwcall(xs...), nothing
end

# `notify(c, x)` can pass an active value to `wait(c)` without carrying its tangent across tasks.
@inline function _check_inactive_wait(y)
    is_inactive_type(typeof(y)) || throw(ArgumentError(
        "SIRGrad forward mode cannot propagate derivatives through `wait(::Threads.Condition)` receiving a value of type `$(typeof(y))`."))
    return y, nothing
end
@inline forward_rule(::typeof(wait), xs::Tuple{_BaseCondition}, ::Tuple) = _check_inactive_wait(
    wait(xs...))
@inline forward_rule(::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(wait),_BaseCondition}, ::Tuple) = _check_inactive_wait(
    Core.kwcall(xs...))
