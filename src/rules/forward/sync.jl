#=============================================================================
 Forward rules for Base threading and synchronization primitives

 Locks, semaphores, events, and conditions carry no derivatives in forward
 mode: the tangent is computed inside the critical section alongside the
 value. Reverse mode intentionally keeps refusing these (task ordering is not
 recorded on the tape), so these rules are forward-only and do not mark lock
 types as globally inactive.
=============================================================================#

const _Lockable = Union{Base.AbstractLock,Base.GenericCondition}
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
               (F <: _CondOps && A <: Base.GenericCondition)
    elseif n == 4 && F === typeof(Core.kwcall)
        return types[2].type <: NamedTuple && types[3].type <: _CondOps &&
               types[4].type <: Base.GenericCondition
    end
    return false
end

for T in (ReentrantLock, Threads.SpinLock, Base.Semaphore, Base.Event, Threads.Condition)
    @eval @inline forward_rule(::Type{$T}, xs::Tuple, ::Tuple) = ($T(xs...), nothing)
end

for f in (lock, unlock, trylock, islocked)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{_Lockable}, ::Tuple) = ($f(xs...),
        nothing)
end

@inline function forward_rule(cfg::SIRGradConfig, ::typeof(lock),
        (f, l)::Tuple{Any,_Lockable}, (df, _)::Tuple{Any,Any})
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

@inline function forward_rule(cfg::SIRGradConfig, ::typeof(Base.acquire),
        (f, s)::Tuple{Any,Base.Semaphore}, (df, _)::Tuple{Any,Any})
    Base.acquire(s)
    try
        return forward_call(cfg, f, df, (), ())
    finally
        Base.release(s)
    end
end

for f in (notify, wait, reset)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{Base.Event}, ::Tuple) = ($f(xs...),
        nothing)
end

for f in (notify, wait)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{Base.GenericCondition}, ::Tuple) = (
        $f(xs...), nothing)
    @eval @inline forward_rule(::typeof(Core.kwcall),
    xs::Tuple{NamedTuple,typeof($f),Base.GenericCondition}, ::Tuple) = (
        Core.kwcall(xs...), nothing)
end
