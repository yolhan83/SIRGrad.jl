#=============================================================================
 Plan compilation
=============================================================================#

# Functions with a rule have no IR worth differentiating: wrap the single call
function _single_call_sci(f::FuncRef, tt::TypeRef, R::TypeRef)
    types = _params_from(tt.type, 1)
    n = length(types)
    entry = Block()
    push!(entry, 1, Expr(:call, f.f, Any[Argument(i) for i in 2:n]...), R.type)
    entry.terminator = ReturnNode(SSAValue(1))
    return StructuredIRCode(Any[_raw_types(types)...], Any[], entry, 1)
end

function _capture_forward(tt::TypeRef, config::SIRGradConfig, world::UInt)
    F = TypeRef(_params(tt.type)[1])
    f = F.type isa DataType && isdefined(F.type, :instance) ? FuncRef(F.type.instance) :
        (F.type isa DataType && F.type <: Type && !(_params(F.type)[1] isa TypeVar) ?
         FuncRef(_params(F.type)[1]) :
         FuncRef(nothing))
    argt = TypeRef(Tuple{_raw_types(_params_from(tt.type, 2))...})
    # Differentiated by `_forward_threads!`, not from its code, which starts tasks
    f.f === Threads.threading_run &&
        return _single_call_sci(f, tt, TypeRef(Nothing)), nothing, TypeRef(Nothing), config
    if f.f isa Core.Builtin ||
       (f.f !== nothing && resolve_forward_rule(f, argt.type, config, world) !== :recurse)
        if !(f.f isa Core.Builtin)
            mi_rule = try
                resolve_method_instance(tt.type, world)
            catch
                nothing
            end
            mi_rule !== nothing &&
                _track_code_instance!(mi_rule, SIRGradInterpreter(config; world = world))
        end
        R = TypeRef(infer_return_type(f, argt.type, world))
        return _single_call_sci(f, tt, R), nothing, R, config
    end
    if F.type isa Type && F.type <: _ForwardClosure
        sci, R = _forward_closure_source(tt.type, config, world)
        return sci, nothing, R, config
    end
    mi, sci, R, config = _capture_with_boxes(
        tt.type, config, world, FuncRef(F.type), argt.type)
    # The synthetic opaque entry already has one argument per actual value.
    F.type <: Core.OpaqueClosure && return sci, nothing, R, config
    _is_derivative_code(F) && return sci, nothing, R, config
    _rewrite_forward_calls!(sci, _map_types(widen_type, sci.argtypes), config)
    _hoist_invariants!(sci, config.verify_ir, false)
    return sci, mi, R, config
end

"""
    compile_forward_plan(tt, mask, config; world) -> ForwardADPlan

Capture the structured IR of the call signature `tt = Tuple{typeof(f), argtypes...}`, differentiate it with
respect to the arguments selected by `mask` and compile the result.
"""
function compile_forward_plan(
        @nospecialize(tt::Type{<:Tuple}), @nospecialize(mask::_Mask), config::SIRGradConfig;
        world::UInt = get_world_counter(), in_progress::_InProgress = _InProgress(),
        emissions::_EmissionCounts = nothing, splice::Bool = false)
    n = length(_params(tt))
    length(mask) == n ||
        throw(ArgumentError("expected $n activity flags for $tt, got $(length(mask))"))
    sci, mi, R, config = _capture_forward(TypeRef(tt), config, world)
    return _compile_forward_plan(
        _Key((tt, mask)), TypeRef(tt), mask, sci, mi, R, config, world, in_progress, emissions; splice)
end

# `Tuple{Type{T}, ...}` never matches a runtime tuple `(T, ...)` because `typeof(T)` is `DataType`/`UnionAll`/etc.
function _widen_tuple_type(T::TypeRef)
    Base.isType(T.type) &&
        return (_params(T.type)[1] isa TypeVar ? Type : typeof(_params(T.type)[1]))
    T.type isa Union && return Union{
        _widen_tuple_type(TypeRef(T.type.a)),_widen_tuple_type(TypeRef(T.type.b))}
    if T.type isa DataType && T.type <: Tuple
        return Tuple{_raw_types(_map_types(_widen_tuple_type, _params_from(T.type, 1)))...}
    end
    return T.type
end

# `key` identifies the plan among those being compiled
function _compile_forward_plan(
        key::_Key, tt::TypeRef, @nospecialize(mask::_Mask), sci::StructuredIRCode,
        mi::Union{Nothing,MethodInstance}, R::TypeRef, config::SIRGradConfig, world::UInt,
        in_progress::_InProgress, emissions::_EmissionCounts = nothing,
        index::_AnalysisIndex = _analysis_index(sci),
        unchecked::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(); splice::Bool = false)
    _check_index(index, sci)
    types = _params_from(tt.type, 1)
    n = length(types)
    R.type === Union{} && (R = TypeRef(Any))
    R = TypeRef(_widen_tuple_type(R))
    D = TypeRef(forward_tangent_type(R.type, config.width))
    flags = _flags(mask)
    tangent_types = _map_types(
        i -> flags[i] ? forward_tangent_type(types[i].type, config.width) : Nothing, 1:n)
    closure_types = vcat(TypeList[Tuple{}], types, tangent_types, TypeList[Bool])
    C = TypeRef(_forward_closure_type(types, mask, R.type, config.width))
    _put!(in_progress, key, C)

    m = mi isa MethodInstance ? mi.def : nothing
    isva = m isa Method && m.isva
    n_fixed = m isa Method && m.isva ? Int(m.nargs) - 1 : n
    active_args = Bool[i <= n_fixed ? flags[i] : any(@view flags[i:end])
                       for i in 1:length(sci.argtypes)]
    sci_types = _map_types(widen_type, sci.argtypes)
    lost = _lost_derivatives(sci, active_args, (), index.dead, sci_types, index.types;
        mutated_args = _written_through_bits(sci, sci_types, index.types, config, world))
    b = FwdBuilder(emissions, sci.entry, 0, 0, TypeMap(), closure_types, index,
        sci_types, _read_only_allocations(index), lost,
        _maybe_undef_values(index), Set{IRKey}(), R, config, world, in_progress,
        BitSet(i for i in eachindex(active_args) if active_args[i]), nothing,
        config.width == 1 ? _loop_sums(index) : Set{Int}(), Int[], unchecked, false)
    entry = Block()
    e = FwdEnv()
    for i in 1:n_fixed
        e.vals[Argument(i)] = Operand(Argument(i + 1))
        d = Argument(i + 1 + n)
        if _emitted_type(b, Operand(d)).type !== Nothing
            _mark_materialized!(b, d)
            _set_tangent!(b, e, Operand(Argument(i)), Operand(d))
        end
    end
    if isva
        rest = (n_fixed + 1):n
        va = Argument(n_fixed + 1)
        e.vals[va] = Operand(_emit!(b, entry,
            Expr(:call, Core.tuple, Any[Argument(i + 1) for i in rest]...), TypeRef(Tuple{_raw_types(types[rest])...})))
        if any(i -> tangent_types[i].type !== Nothing, rest)
            _set_tangent!(b,
                e,
                Operand(va),
                Operand(_emit!(b, entry,
                    Expr(:call, Core.tuple, Any[Argument(i + 1 + n) for i in rest]...),
                    TypeRef(Tuple{_raw_types(tangent_types[rest])...}))))
        end
    end
    _forward_block!(b, e, sci.entry, entry, nothing)
    rec = pop!(in_progress, key)
    # Only code with such a call pays for this analysis. The code of a derivative is much longer, and is not looked at.
    if b.dynamic && isempty(unchecked) && !_is_derivative_code(types[1])
        found = _unchecked_writes(sci, index, b.active, sci_types, config, world)
        if !isempty(found)
            plan = FuncRef(_compile_forward_plan(key, tt, mask, sci, mi, R, config, world,
                in_progress, emissions, index, found))
            # The plans of the functions that call this one again hold this cell
            rec isa _RecursiveClosure &&
                Core.setfield!(rec, :closure, (plan.f::ForwardADPlan).closure)
            return plan.f::ForwardADPlan
        end
    end

    sci_fwd = StructuredIRCode(Any[_raw_types(b.arg_types)...], Any[], entry, b.next_ssa)
    _prune_ad!(sci_fwd)
    if splice && rec isa TypeRef && _can_splice(entry)
        return _InlineBody(entry, b.dynamic)
    end
    # Forcing a wider return type than Julia infers can leave the opaque
    # closure interpreted. Recursive calls and opaque caches need the exact
    # signature promised before emission. Otherwise, inference may narrow the
    # return, including unions, while keeping each primal/tangent pair together.
    narrow = mi !== nothing && rec isa TypeRef && !Base.isconcretetype(R.type)
    mc = make_misty_closure(
        lower_to_ir(_reorder_sums(sci_fwd, b.tangent_sums), config.verify_ir);
        verify = config.verify_ir,
        narrow_return = narrow, world = world, do_compile = _runs_on_host(b.config),
        rettype = Tuple{
            R.type,D.type})
    register_closure_source!(mc.oc, sci_fwd)
    _check_strict(mc, "forward plan", tt)
    closure = _construct(
        _FromFields(), _ForwardClosure{typeof(mc.oc)}, mc.oc)::_ForwardClosure
    rec isa _RecursiveClosure && Core.setfield!(rec, :closure, closure)
    tangent_mc = _derivative_closure(
        sci_fwd, FuncRef(mc), R, true, config, world, b.tangent_sums)
    tangent_closure = FuncRef(_construct(
        _FromFields(), typeof(closure), _closure(tangent_mc.f::MistyClosure)))
    return _construct(_FromFields(), ForwardADPlan{typeof(closure),typeof(mask),()},
        tt, world, mask, config, closure, tangent_closure.f, mc, R,
        Val(()), b.dynamic)::ForwardADPlan
end

function _fwd_cache_key(tt::TypeRef, world::UInt)
    F = TypeRef(_params(tt.type)[1])
    if F.type isa Type && F.type <: _ForwardClosure
        return tt.type
    end
    f = F.type isa DataType && isdefined(F.type, :instance) ? FuncRef(F.type.instance) :
        FuncRef(nothing)
    # Julia has a single method instance of `threading_run`, whatever the type of the loop
    (f.f isa Core.Builtin || f.f === Threads.threading_run) && return tt.type
    try
        return resolve_method_instance(tt.type, world)
    catch
        return tt.type
    end
end

"""
    get_or_compile_forward_plan(tt, mask, config; world) -> ForwardADPlan

Cached [`compile_forward_plan`](@ref).
"""
function get_or_compile_forward_plan(
        @nospecialize(tt::Type{<:Tuple}), @nospecialize(mask::_Mask), config::SIRGradConfig;
        world::UInt = get_world_counter(), in_progress::_InProgress = _InProgress(), splice::Bool = false)
    key = _Key((_fwd_cache_key(TypeRef(tt), world), mask, config))
    notes = _RULE_NOTES[]
    notes === nothing || return _noted_plan(notes, key, TypeRef(tt), world) do
        _compile_and_store_forward_plan(
            key, tt, mask, config, world, in_progress)
    end::ForwardADPlan
    cached = _cached_plan(_FWD_PLAN_CACHE, key, world)
    cached === nothing || return cached::ForwardADPlan
    if splice
        cached = _cached_plan(_FWD_PLAN_CACHE, _Key((:splice, key)), world)
        cached === nothing || return cached::_InlineBody
    end
    return _compile_and_store_forward_plan(
        key, tt, mask, config, world, in_progress, splice)
end
function _compile_and_store_forward_plan(
        key::_Key, @nospecialize(tt::Type{<:Tuple}), @nospecialize(mask::_Mask),
        config::SIRGradConfig, world::UInt, in_progress::_InProgress,
        splice::Bool = false)::Union{ForwardADPlan,_InlineBody}
    cis = Core.CodeInstance[]
    plan = @_collect_cis cis compile_forward_plan(
        tt, mask, config; world = world, in_progress = in_progress, splice)
    # A standalone call or a bounds-sensitive caller still needs the full plan.
    plan isa _InlineBody && (key = _Key((:splice, key)))
    _store_plan!(_FWD_PLAN_CACHE, key, plan, world, cis)
    _propagate_cis!(cis)
    return plan
end

# The plan of the function that the user differentiates: the writes into constant memory are looked for from there, as
# the function that writes and the one that reads may be different
function _checked_forward_plan(
        @nospecialize(tt::Type{<:Tuple}), @nospecialize(mask::_Mask),
        config::SIRGradConfig; world::UInt = get_world_counter())
    modules = _user_modules()
    push!(modules, _module_of_function(TypeRef(_params(tt)[1])))
    plan = try
        get_or_compile_forward_plan(tt, mask, config; world)
    finally
        pop!(modules)
    end
    key = _Key((tt, mask, config, plan.world_age, world))
    lock(() -> key in _CHECKED_FORWARD_PLANS, _PLAN_CACHE_LOCK) && return plan
    sci, _, _, config = _capture_forward(TypeRef(tt), config, world)
    flags, arg_types = _flags(mask), _map_types(widen_type, sci.argtypes)
    # The last argument holds the variable arguments
    active = BitSet(i for i in eachindex(flags) if flags[i] && i <= length(arg_types))
    any(@view flags[length(arg_types):end]) && push!(active, length(arg_types))
    _check_forward_writes(sci, active, arg_types, config, world)
    lock(() -> push!(_CHECKED_FORWARD_PLANS, key), _PLAN_CACHE_LOCK)
    return plan
end
const _CHECKED_FORWARD_PLANS = Set{_Key}()

# The checked plan, with the arguments that the function modifies: a call must give them back as they were, since a
# gradient or a Jacobian evaluates the function several times with the same ones
function _entry_plan(@nospecialize(tt::Type{<:Tuple}), @nospecialize(mask::_Mask),
        config::SIRGradConfig; world::UInt = get_world_counter())
    plan = _checked_forward_plan(tt, mask, config; world)
    modified = _modified_inputs(TypeRef(tt), mask, config, world)
    isempty(modified) && return plan
    return _construct(ForwardADPlan, plan.tt, plan.world_age, plan.mask, plan.config,
        plan.closure, plan.tangent_closure, plan.mc, plan.ret_type,
        Val((modified...,)), plan.dynamic)::ForwardADPlan
end
# In doubt, an argument is taken for modified: this only costs a copy
function _modified_inputs(tt::TypeRef, @nospecialize(mask::_Mask), config::SIRGradConfig,
        world::UInt)::Vector{Int}
    types, flags = _params_from(tt.type, 1), _flags(mask)
    any(i -> flags[i] && _is_memory_arg(types[i]), eachindex(flags)) || return Int[]
    _is_effect_free_call(types, config, world) && return Int[]
    summary = _memory_summary(tt, config, world, false, false)
    modified = BitSet(Int(x.id) for x in summary.maybe if x.kind == _SITE_ARG)
    for a in summary.accesses
        # A proven read is a write of LAPACK or BLAS
        (a.write || a.proven) && a.site.kind == _SITE_ARG && push!(modified, Int(a.site.id))
    end
    return Int[i for i in modified if i <= length(flags) && flags[i]]
end
