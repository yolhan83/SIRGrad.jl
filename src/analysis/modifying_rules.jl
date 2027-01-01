#=============================================================================
 Rules of ChainRules for functions that modify their arguments

 The format of ChainRules has no place for a modified argument. Packages write such rules all the same (`bias_act!` of
 NNlib, `tensorcontract!` of TensorOperations): they are right for `y = f!(x)` when the code only uses `y`, as if `x` had
 been given away. In reverse mode, SIRGrad keeps such a rule for the calls where this holds, and differentiates the code
 of the function for the others. In forward mode, the rule runs once for each direction, and the arguments get their
 first values back in between (`chainrule_forward_restored`).
=============================================================================#

# Positions of the arguments that a function is proven to write into, 0 for the function itself: by its code, or by the
# functions of LAPACK and BLAS that it calls. What another foreign library does is unknown.
function _modified_arguments(
        f::FuncRef, argtypes::TypeRef, config::SIRGradConfig, world::UInt)::Vector{Int}
    types = _type_list(argtypes.type)
    F = TypeRef(Core.Typeof(f.f))
    _is_memory_arg(F) || any(_is_memory_arg, types) || return Int[]
    tt = TypeRef(Tuple{F.type,_raw_types(types)...})
    Base.isdispatchtuple(tt.type) || return Int[]
    found = Int[]
    for a in _memory_summary(tt, config, world).accesses
        a.proven && a.site.kind == _SITE_ARG && push!(found, Int(a.site.id) - 1)
    end
    return sort!(unique!(found))
end

# Whether a function may write into an argument, or call code that may: what is not proven counts
function _may_modify_arguments(
        f::FuncRef, argtypes::TypeRef, config::SIRGradConfig, world::UInt)::Bool
    tt = _call_signature(f, argtypes)
    Base.isdispatchtuple(tt.type) || return true
    summary = _memory_summary(tt, config, world)
    summary.known && isempty(summary.dynamic) || return true
    any(s -> s.kind == _SITE_ARG, summary.maybe) && return true
    return any(
        a -> (a.write || a.proven) && a.site.kind == _SITE_ARG, summary.accesses)
end

# Same as `_modified_arguments` for a call that takes a rule of ChainRules in reverse mode. ChainRules.jl itself only has such rules for `rand!`,
# `randn!` and `randexp!`, which SIRGrad replaces before (`_random_fill!`), and for arrays without derivative.
function _modified_by_rule(
        f::FuncRef, argtypes::TypeRef, config::SIRGradConfig, world::UInt)::Vector{Int}
    is_imported_chainrule(f, argtypes) ||
        has_chainrule(f, argtypes, config; user_only = true) || return Int[]
    return _modified_arguments(f, argtypes, config, world)
end

function _call_signature(f::FuncRef, argtypes::TypeRef)
    TypeRef(Tuple{
        Core.Typeof(f.f),_raw_types(_type_list(argtypes.type))...})
end

# The configuration in which the calls of `f` with these arguments do not take their rule
function _without_rule(f::FuncRef, argtypes::TypeRef, config::SIRGradConfig)
    config.chainrules_warn && _warn_rule(f, argtypes, config.forward, false)
    return _derived_config(config;
        ignored_rules = TypeRef(Union{
            config.ignored_rules.type,_call_signature(f, argtypes).type}))
end

# A rule needs exclusive access only for writes to differentiable memory.
# Retain the full write summary for constant-write checks and primal restoration.
# Follow a known field through local immutable construction to its actual input.
function _constant_destination(T::TypeRef, path::UInt, x::Operand,
        block::Union{Block,Nothing}, activities::Vector{ActivityKind}, aliased::Bool)::Bool
    if !aliased && _raw(x) isa Argument
        i = _id(x)
        checkbounds(Bool, activities, i) && activities[i] == ACT_CONST && return true
    end
    _inactive(T.type) && return true
    path == 0 && return false
    i = Int(path & 0xffff)
    T.type isa DataType && isconcretetype(T.type) &&
        !(T.type <: Union{AbstractArray,Core.GenericMemory,Core.GenericMemoryRef}) &&
        1 <= i <= fieldcount(T.type) || return false
    field = Operand(nothing)
    if block !== nothing && _raw(x) isa SSAValue && !ismutabletype(T.type)
        j = findfirst(==(_id(x)), block.body.ssa_idxes)
        if j !== nothing
            stmt = _statement(block.body.stmts[j])
            if stmt isa Expr && stmt.head === :new && i < length(stmt.args)
                field = Operand(stmt.args[i + 1])
            else
                call = _extract_call(stmt)
                call.fn.f === Core.tuple && i <= length(call.args) && (field = call.args[i])
            end
        end
    end
    return _constant_destination(TypeRef(fieldtype(T.type, i)), path >> 16,
        field, block, activities, aliased)
end

function _only_constant_writes(f::FuncRef, argtypes::TypeRef, k::Int, x::Operand,
        block::Union{Block,Nothing}, activities::Vector{ActivityKind},
        config::SIRGradConfig, world::UInt)::Bool
    k > 0 || return false
    T = TypeRef(_params(argtypes.type)[k])
    found = false
    for a in _memory_summary(_call_signature(f, argtypes), config, world).accesses
        a.proven && a.site.kind == _SITE_ARG && a.site.id == k + 1 || continue
        found = true
        _constant_destination(T, _field_bits(a.site.path), x, block, activities,
            config.aliased) || return false
    end
    return found
end

# The function differentiated belongs to nobody that could give its arguments away
function _without_own_rule(
        f::FuncRef, argtypes::TypeRef, activities::Vector{ActivityKind},
        config::SIRGradConfig, world::UInt)::SIRGradConfig
    (f.f === nothing || f.f isa Core.Builtin) && return config
    resolve_call_rule(f, argtypes, config) === :chainrule || return config
    for k in _modified_by_rule(f, argtypes, config, world)
        _only_constant_writes(f, argtypes, k, Operand(Argument(k + 1)), nothing,
            activities, config, world) || return _without_rule(f, argtypes, config)
    end
    return config
end

# A rule creates a separate shadow for its result. If it returns an argument
# (possibly inside a field), a later write through either name breaks that model.
# Record the shared sites at the call's position, including local allocations.
function _watch_rule_storage!(watch::_RuleWatch, s::_MemoryFlow,
        call::CallParts, T::TypeRef, out::_Value)
    s.recording[] || watch.nested || return nothing
    args = _called_values(call.fn, call.callee, call.args)
    types = _map_types(a -> _operand_type(s, a).type, args)
    sub = _memory_summary(TypeRef(_tuple_type(types)), s.config, s.world,
        false, true, !watch.direct)
    if !watch.direct
        isempty(sub.rules) && return nothing
        s.recording[] && append!(watch.rules, sub.rules)
    end
    function mark(x::_Site)
        s.recording[] || return
        push!(watch.sites,
            _MemoryAccess(false, s.current[], x, BitSet(), Set{_Site}(),
                s.order[], copy(s.loops), copy(s.arms), false, false))
    end
    function shared(x::_Site, path::UInt)
        x.kind == _SITE_ARG && x.id <= length(args) || return
        a = args[Int(x.id)]
        _is_memory_arg(_operand_type(s, a)) || return
        source = _value(s, a)
        fields = _field_bits(x.path)
        storage = source.sites
        for shift in (0, 16, 32)
            field = (fields >> shift) & 0xffff
            field == 0 && break
            storage = _fields(s, storage, field)
        end
        for y in _reach(s, storage)
            mark(y)
        end
        # The runtime check only compares arrays passed directly.
        watch.direct && !watch.nested && T.type <: AbstractArray &&
            _operand_type(s, a).type <: AbstractArray && return
        result = _Site(_SITE_LOCAL, UInt(s.current[]), path)
        mark(result)
        # Keep the shared sites visible to subsequent rules and callers.
        watch.nested || return
        if path == 0
            union!(out.sites, storage)
        else
            _store!(s, result, BitSet(), storage)
        end
    end
    for x in sub.returned
        shared(x, UInt(0))
    end
    for (path, inner) in sub.fields, x in inner
        shared(x, path)
    end
    return nothing
end

function _written_after_rule(flow::_MemorySummary, sites::Vector{_MemoryAccess},
        types::TypeMap, activities::Vector{ActivityKind}, aliased::Bool)
    for w in flow.accesses
        w.write || continue
        for r in sites
            w.site.kind == r.site.kind || continue
            (w.site.id == r.site.id || aliased && w.site.kind == _SITE_ARG) || continue
            _overlap(w.site.path, r.site.path) && _may_follow(w, r) || continue
            # A field may hold both a shared vector and a private inactive cache.
            if w.site.kind == _SITE_LOCAL && w.site.id == r.idx
                _constant_destination(TypeRef(types[r.idx]), _field_bits(w.site.path),
                    Operand(nothing), nothing, activities, aliased) && continue
            end
            return true
        end
    end
    return false
end

function _without_unsafe_rules(sci::StructuredIRCode, arg_types::TypeList,
        index::_AnalysisIndex, activities::Vector{ActivityKind},
        config::SIRGradConfig, world::UInt)::SIRGradConfig
    # Dropping one rule exposes the aliases in its body to subsequent calls.
    # Repeat only when the set of ignored signatures grows.
    active = BitSet(i for i in eachindex(activities) if activities[i] != ACT_CONST)
    while true
        watch = Dict{Int,_RuleWatch}()
        previous = config.ignored_rules
        config = _without_unsafe_rules(
            sci.entry, sci.entry, arg_types, index.types, activities, config, world, watch)
        isempty(watch) && return config
        flow = _memory_flow(sci.entry, index, arg_types, config, world, true, active; watch)
        for w in values(watch)
            _written_after_rule(flow, w.sites, index.types, activities, config.aliased) ||
                continue
            for (fn, types) in w.rules
                config = _without_rule(fn, types, config)
            end
        end
        previous.type === config.ignored_rules.type && return config
    end
end
function _without_unsafe_rules(block::Block, entry::Block, arg_types::TypeList,
        ssa_types::TypeMap, activities::Vector{ActivityKind},
        config::SIRGradConfig, world::UInt, watch::Dict{Int,_RuleWatch}, nested::Bool = false)::SIRGradConfig
    for (at, inst) in enumerate(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                config = _without_unsafe_rules(
                    b, entry, arg_types, ssa_types, activities, config, world, watch, nested)
            end
            continue
        end
        (; fn, args) = _extract_call(stmt)
        (fn.f === nothing || fn.f isa Core.Builtin || fn.f isa Core.IntrinsicFunction ||
         isempty(args)) && continue
        types = _map_types(a -> _orig_type(a, arg_types, ssa_types).type, args)
        (all(T -> T.type isa Type, types) && any(_is_memory_arg, types)) || continue
        argtypes = TypeRef(_tuple_type(types))
        rule = resolve_call_rule(fn, argtypes, config)
        if rule === :recurse && _is_memory_arg(_result_type(inst)) &&
           !_is_alias_call(fn, args) && !_is_alloc_fn(fn) && !_has_known_targets(fn)
            watch[inst.ssa_idx] = _RuleWatch(false, nested, _RuleTarget[], _MemoryAccess[])
        end
        rule === :chainrule || continue
        is_safe = true
        modified = _modified_by_rule(fn, argtypes, config, world)
        for k in modified
            k != 0 &&
                _only_constant_writes(fn, argtypes, k, args[k], block,
                    activities, config, world) && continue
            is_safe = is_safe && k != 0 &&
                      _is_given_away(
                          block, at, entry, args[k], arg_types, ssa_types, config, world)
        end
        if !is_safe
            config = _without_rule(fn, argtypes, config)
        elseif !_is_zero_copy_view_fn(fn) && _is_memory_arg(_result_type(inst))
            # A mutating rule may return its destination. If every input is
            # given away, only the returned array can still be used, even in a loop.
            if !isempty(modified) && _result_type(inst).type <: AbstractArray
                exclusive = true
                for a in args
                    exclusive = exclusive &&
                                _is_given_away(block, at, entry, a, arg_types, ssa_types,
                        config, world)
                end
                exclusive && continue
            end
            watch[inst.ssa_idx] = _RuleWatch(
                true, nested, _RuleTarget[(fn, argtypes)], _MemoryAccess[])
        end
    end
    return config
end

# Number of statements that only write into the array `key` (`fill!(y, 0)`, `y[i] = v`), among the first of the block
function _count_fills(block::Block, before::Int, key::IRKey, entry::Block)::Int
    n = 0
    for (k, inst) in enumerate(instructions(block))
        k < before || break
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                n += _count_fills(b, typemax(Int), key, entry)
            end
            continue
        end
        (; fn, args) = _extract_call(stmt)
        _among(fn.f, (fill!, setindex!, copyto!, Base.Broadcast.materialize!)) || continue
        !isempty(args) && _ir_key(args[1]) === key &&
            _count_uses(entry, _ssa_key(inst.ssa_idx)) == 0 && (n += 1)
    end
    return n
end

# Whether `a`, used by the statement `at` of the block, is a new object, made in this block, that nothing else uses. It may
# have been filled before: SIRGrad saves what the call overwrites.
function _is_given_away(
        block::Block, at::Int, entry::Block, a::Operand, arg_types::TypeList,
        ssa_types::TypeMap, config::SIRGradConfig, world::UInt)::Bool
    _is_memory_arg(_orig_type(a, arg_types, ssa_types)) || return true
    key = _ir_key(a)
    key !== nothing && _is_ssa_key(key) || return false
    uses = _count_uses(entry, key)
    uses == 1 || uses == 1 + _count_fills(block, at, key, entry) || return false
    k = findfirst(==(key.id), block.body.ssa_idxes)
    k === nothing && return false
    stmt = _statement(block.body.stmts[k])
    given(x) = _is_given_away(block, k, entry, x, arg_types, ssa_types, config, world)
    stmt isa PiNode && return given(Operand(stmt.val))
    stmt isa Expr || return false
    stmt.head === :new && return all(given, _operands(stmt.args[2:end]))
    (; fn, callee, args) = _extract_call(stmt)
    fn.f === nothing && return false
    (fn.f === Core.memorynew || _is_alloc_fn(fn) && fn.f !== Core.tuple) && return true
    (fn.f === Core.tuple || _is_alias_call(fn, args)) && return all(given, args)
    (fn.f isa Core.Builtin || fn.f isa Core.IntrinsicFunction ||
     _has_known_targets(fn)) && return false
    types = _map_types(x -> _orig_type(x, arg_types, ssa_types).type, args)
    all(T -> T.type isa Type, types) || return false
    argtypes = TypeRef(_tuple_type(types))
    # What an array of arrays or a dictionary holds, or an array that is only converted, is not new
    (_is_dict_read(fn) || fn.f === convert ||
     fn.f === getindex && !isempty(types) &&
                          _is_memory_arg(TypeRef(_eltype(types[1].type)))) && return false
    # The rules of SIRGrad return new arrays
    resolve_call_rule(fn, argtypes, config) === :primitive && return true
    callees = _called_values(fn, callee, args)
    returned = _call_params(_call_signature(fn, argtypes), config, world).returned
    return checkbounds(Bool, callees, returned) && all(given, callees[returned])
end
