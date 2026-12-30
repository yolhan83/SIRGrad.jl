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

const _SYNC_CONSTRUCTORS = _functions([
    ReentrantLock, Threads.SpinLock, Base.Semaphore, Base.Event, Threads.Condition])
const _LOCK_FUNCS = _functions([lock, unlock, trylock, islocked])
const _SEM_FUNCS = _functions([Base.acquire, Base.release])
const _EVENT_FUNCS = _functions([notify, wait, reset])
const _COND_FUNCS = _functions([notify, wait])

# Pure synchronization calls that never read or write differentiated values (used by `constant_writes.jl`
# in forward mode so Julia 1.13's `current_task()` inside `lock`/`wait` is not mistaken for `task_local_storage`).
function _is_inactive_sync_call(types::TypeList)::Bool
    n = length(types)
    n == 0 && return false
    F = types[1]
    _has_type(F, TypeRef(_SyncTypes)) && return true
    if n == 2
        A = types[2]
        return (_has_type(F, TypeRef(_LockOps)) && _has_type(A, TypeRef(_Lockable))) ||
               (_has_type(F, TypeRef(_SemOps)) && _has_type(A, TypeRef(Base.Semaphore))) ||
               (_has_type(F, TypeRef(_EventOps)) && _has_type(A, TypeRef(Base.Event))) ||
               (_has_type(F, TypeRef(_CondOps)) && _has_type(A, TypeRef(_BaseCondition)))
    elseif n == 3
        # `notify(c, val)` has a `forward_rule` that rejects active values at run time after waking waiters.
        return F == TypeRef(typeof(notify)) && _has_type(types[2], TypeRef(_BaseCondition))
    elseif n == 4 && F == TypeRef(typeof(Core.kwcall))
        return _has_type(types[2], TypeRef(NamedTuple)) &&
               _has_type(types[3], TypeRef(_CondOps)) &&
               _has_type(types[4], TypeRef(_BaseCondition))
    elseif n == 5 && F == TypeRef(typeof(Core.kwcall))
        return _has_type(types[2], TypeRef(NamedTuple)) &&
               types[3] == TypeRef(typeof(notify)) &&
               _has_type(types[4], TypeRef(_BaseCondition))
    end
    return false
end

# Block inlining in `SIRGradInterpreter` (forward mode only) for Base synchronization calls that have a `forward_rule`.
function _is_sync_forward_call(f_val::FuncRef, arg_params::TypeList)::Bool
    n = length(arg_params)
    if f_val == FuncRef(Core.kwcall) && n >= 3
        K = _unwrap_type(arg_params[2])
        A = _unwrap_type(arg_params[3])
        return _has_type(K, TypeRef(_CondOps)) && _has_type(A, TypeRef(_BaseCondition))
    end
    f_val in _SYNC_CONSTRUCTORS && return true
    if n == 1
        A = _unwrap_type(arg_params[1])
        return (f_val in _LOCK_FUNCS && _has_type(A, TypeRef(_Lockable))) ||
               (f_val in _SEM_FUNCS && _has_type(A, TypeRef(Base.Semaphore))) ||
               (f_val in _EVENT_FUNCS && _has_type(A, TypeRef(Base.Event))) ||
               (f_val in _COND_FUNCS && _has_type(A, TypeRef(_BaseCondition)))
    elseif n == 2
        A = _unwrap_type(arg_params[2])
        return (f_val == FuncRef(lock) && _has_type(A, TypeRef(_Lockable))) ||
               (f_val == FuncRef(Base.acquire) && _has_type(A, TypeRef(Base.Semaphore))) ||
               (f_val == FuncRef(notify) &&
                _has_type(_unwrap_type(arg_params[1]), TypeRef(_BaseCondition)))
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
