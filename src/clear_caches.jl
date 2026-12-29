const _EXTENSION_CACHE_CLEARERS = Function[]

# Extensions register their own caches here so `clear_plan_cache!()` empties them too.
function _register_cache_clearer!(f::Function)
    lock(_PLAN_CACHE_LOCK) do
        f in _EXTENSION_CACHE_CLEARERS || push!(_EXTENSION_CACHE_CLEARERS, f)
    end
    return nothing
end

# The caches that depend on the methods defined so far. The schedules of `Revolve` are not among them: they only depend on
# the number of steps.
function clear_plan_cache!()
    hooks = Function[]
    lock(_PLAN_CACHE_LOCK)
    try
        _clear_plans!()
        _clear_call_effects!()
        _clear_called_effects!()
        _clear_memory_summaries!()
        _clear_forward_plans!()
        _clear_opaque_plans!()
        _clear_opaque_codes!()
        _clear_forward_rules!()
        _clear_static_closures!()
        _clear_device_code!()
        _clear_known_kernels!()
        append!(hooks, _EXTENSION_CACHE_CLEARERS)
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
    # Run extension clearers outside `_PLAN_CACHE_LOCK` to avoid lock-order inversions with extension locks.
    for f in hooks
        f()
    end
    return nothing
end
