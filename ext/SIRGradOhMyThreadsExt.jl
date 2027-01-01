#=============================================================================
 OhMyThreads

 The rules of `tmapreduce`, `tmap`, `tmap!` and `tforeach`. The other functions of the same kind (`treduce`, `treducemap`,
 `tcollect`, `tmap` with a type, and the macro `@tasks`) call them.

 The tasks are those of OhMyThreads, started by it with the scheduler of the program, and each of them works on the elements that
 it would have had. In forward mode it computes the values and the derivatives together. In reverse mode, the forward pass of
 each chunk has a tape of its own, and the chunks are reversed at the same time too:
 - each element of the arrays belongs to one chunk, which adds to its shadow directly;
 - all the chunks read what the function captures: each one adds to a private copy of its shadow, and the copies are summed
   after the tasks;
 - when the function writes in what it captures, or uses `threadid()`, or when two chunks may use the same memory (the same
   vector twice in the array, views that overlap), the chunks are reversed one after the other.
 `f` and `op` run once, whatever the derivative asked.
=============================================================================#
module SIRGradOhMyThreadsExt

using SIRGrad
using LinearAlgebra: Adjoint, Transpose
using OhMyThreads: OhMyThreads, tmap, tmap!, tmapreduce, tforeach, Scheduler,
                   SerialScheduler,
                   DynamicScheduler, StaticScheduler, GreedyScheduler, WithTaskIndex
using SIRGrad: ReverseConfig, SIRGradConfig, CalledRecord, ACT_CONST, ACT_ACTIVE,
               ACT_DUPLICATED,
               by_value, must_restore, result_shadow, called_plan, record_call, replay_call,
               argument_activity, passed_shadow, private_shadow, add_shadow!, add_cotangent,
               called_effects, called_derivative, full_tangent, full_tangents, directions,
               from_directions,
               make_shadow, is_inactive_type, needs_structural_read, zero_tangent,
               SimilarCall

const OMT = OhMyThreads.Implementation
const _Internals = OMT.ChunkSplitters.Internals
# Ranges of indices, and views of an array
const _IndexChunks = Union{
    _Internals.IndexChunks,_Internals.Enumerate{<:_Internals.IndexChunks}}
const _ViewChunks = _Internals.ViewChunks{<:AbstractArray}
const _Chunks = Union{_IndexChunks,_ViewChunks}
const _Input = Union{AbstractArray,_Chunks}
const _Parallel = Union{typeof(tmap),typeof(tmap!),typeof(tmapreduce),typeof(tforeach)}

#=
 The calls. `Core.kwcall(kw, tmap, f, A)` is the call with keyword arguments: the other arguments come after two more.
=#

struct _Call{G,K<:NamedTuple,A<:Tuple}
    g::G
    kw::K
    args::A
    offset::Int
end
_call(g::_Parallel, args::Tuple) = _Call(g, (;), args, 0)
_call(::typeof(Core.kwcall), args::Tuple) = _Call(args[2], args[1], args[3:end], 2)
_own(c::_Call, xs::Tuple) = xs[(c.offset + 1):end]

const _MapArgs = Tuple{Any,_Input,Vararg{AbstractArray}}
const _FillArgs = Tuple{Any,AbstractArray,AbstractArray,Vararg{AbstractArray}}
const _ReduceArgs = Tuple{Any,Any,_Input,Vararg{AbstractArray}}
const _KW = NamedTuple
const _Signatures = (
    (typeof(tmap), _MapArgs, Tuple{_KW,typeof(tmap),Any,_Input,Vararg{AbstractArray}}),
    (typeof(tforeach), _MapArgs,
        Tuple{_KW,typeof(tforeach),Any,_Input,Vararg{AbstractArray}}),
    (typeof(tmap!), _FillArgs,
        Tuple{_KW,typeof(tmap!),Any,AbstractArray,AbstractArray,Vararg{AbstractArray}}),
    (typeof(tmapreduce), _ReduceArgs,
        Tuple{_KW,typeof(tmapreduce),Any,Any,_Input,Vararg{AbstractArray}}))

# What the tasks run: ordinary functions, which SIRGrad differentiates. `task` is the number of the task, for `WithTaskIndex`.
# Typed 1- and 2-array methods avoid `Base.map(g, ::SubArray)` falling through `collect(Generator)` and avoid `Vararg` +
# inner `map(x -> x[k], xs)` closures that otherwise push loop-invariant array/view headers onto the tape every iteration.
function _map_widen(g::G, out::Vector{T}, start::Int, y, x) where {G,T}
    U = Base.promote_typejoin(T, typeof(y))
    res = Vector{U}(undef, length(out))
    for j in 1:(start - 1)
        @inbounds res[j] = out[j]
    end
    @inbounds res[start] = y
    for k in (start + 1):length(out)
        yk = g(@inbounds x[k])
        yk isa U || return _map_widen(g, res, k, yk, x)
        @inbounds res[k] = yk
    end
    return res
end
function _map_widen(g::G, out::Vector{T}, start::Int, y, x1, x2) where {G,T}
    U = Base.promote_typejoin(T, typeof(y))
    res = Vector{U}(undef, length(out))
    for j in 1:(start - 1)
        @inbounds res[j] = out[j]
    end
    @inbounds res[start] = y
    for k in (start + 1):length(out)
        yk = g(@inbounds(x1[k]), @inbounds(x2[k]))
        yk isa U || return _map_widen(g, res, k, yk, x1, x2)
        @inbounds res[k] = yk
    end
    return res
end
function _map_chunk(task::Int, f::F, x::AbstractVector) where {F}
    g = _in_task(f, task)
    (isempty(x) || Base.has_offset_axes(x)) && return map(g, x)
    n = length(x)
    y1 = g(@inbounds x[1])
    T = typeof(y1)
    out = Vector{T}(undef, n)
    @inbounds out[1] = y1
    for k in 2:n
        y = g(@inbounds x[k])
        y isa T || return _map_widen(g, out, k, y, x)
        @inbounds out[k] = y
    end
    return out
end
function _map_chunk(task::Int, f::F, x1::AbstractVector, x2::AbstractVector) where {F}
    g = _in_task(f, task)
    (isempty(x1) || isempty(x2) || Base.has_offset_axes(x1) || Base.has_offset_axes(x2)) &&
        return map(g, x1, x2)
    n = min(length(x1), length(x2))
    y1 = g(@inbounds(x1[1]), @inbounds(x2[1]))
    T = typeof(y1)
    out = Vector{T}(undef, n)
    @inbounds out[1] = y1
    for k in 2:n
        y = g(@inbounds(x1[k]), @inbounds(x2[k]))
        y isa T || return _map_widen(g, out, k, y, x1, x2)
        @inbounds out[k] = y
    end
    return out
end
_map_chunk(task::Int, f::F, xs::Vararg{Any,N}) where {F,N} = map(_in_task(f, task), xs...)
function _reduce_chunk(task::Int, f::F, op::O, xs::Vararg{Any,N}) where {F,O,N}
    return mapreduce(_in_task(f, task), op, xs...)
end
function _reduce_chunk_from(
        task::Int, f::F, op::O, init, xs::Vararg{Any,N}) where {F,O,N}
    return mapreduce(_in_task(f, task), op, xs...; init)
end
function _fill_chunk!(task::Int, f::F, out, x) where {F}
    g = _in_task(f, task)
    for k in 1:min(length(out), length(x))
        out[k] = g(x[k])
    end
    return nothing
end
function _fill_chunk!(task::Int, f::F, out, x1, x2) where {F}
    g = _in_task(f, task)
    for k in 1:min(length(out), length(x1), length(x2))
        out[k] = g(x1[k], x2[k])
    end
    return nothing
end
function _fill_chunk!(task::Int, f::F, out, xs::Vararg{Any,N}) where {F,N}
    g = _in_task(f, task)
    for k in 1:min(length(out), map(length, xs)...)
        out[k] = g(map(x -> x[k], xs)...)
    end
    return nothing
end
function _foreach_chunk(task::Int, f::F, x) where {F}
    g = _in_task(f, task)
    for k in 1:length(x)
        g(x[k])
    end
    return nothing
end
function _foreach_chunk(task::Int, f::F, x1, x2) where {F}
    g = _in_task(f, task)
    for k in 1:min(length(x1), length(x2))
        g(x1[k], x2[k])
    end
    return nothing
end
function _foreach_chunk(task::Int, f::F, xs::Vararg{Any,N}) where {F,N}
    g = _in_task(f, task)
    for k in 1:min(map(length, xs)...)
        g(map(x -> x[k], xs)...)
    end
    return nothing
end
struct _InTask{F} <: Function
    f::F
    task::Int
end
@inline (g::_InTask)(xs::Vararg{Any,N}) where {N} = g.f(g.task, xs...)
@inline _in_task(f, task::Int) = f
@inline _in_task(f::WithTaskIndex, task::Int) = _InTask(f.f, task)
_combine(::Int, op::O, parts) where {O} = reduce(op, parts)
_combine_from(::Int, op::O, init, parts) where {O} = reduce(op, parts; init)

# What these functions modify depends on `f`
_vector(::Type{A}) where {A} = Vector{eltype(A)}
_vector(::Type{A}) where {A<:_Chunks} = Vector{_element_type(A)}
function _element_type(::Type{<:_Internals.IndexChunks{T,C,S}}) where {T,C,S}
    S === OMT.Consecutive ?
    UnitRange{Int} :
    StepRange{Int,Int}
end
_element_type(::Type{<:_Internals.Enumerate{A}}) where {A} = Tuple{Int,_element_type(A)}
function _element_type(::Type{<:_Internals.ViewChunks{T,C,S}}) where {T,C,S}
    I = S === OMT.Consecutive ? UnitRange{Int} : StepRange{Int,Int}
    return Base.promote_op(view, T, I)
end
_code(::Type{typeof(tmap)}, F, As...) = Tuple{typeof(_map_chunk),Int,F,map(_vector, As)...}
function _code(::Type{typeof(tforeach)}, F, As...)
    return Tuple{typeof(_foreach_chunk),Int,F,map(_vector, As)...}
end
function _code(::Type{typeof(tmap!)}, F, Out, As...)
    Tuple{
        typeof(_fill_chunk!),Int,F,Out,map(_vector, As)...}
end
function _code(::Type{typeof(tmapreduce)}, F, Op, As...)
    Tuple{
        typeof(_reduce_chunk),Int,F,Op,map(_vector, As)...}
end
for (G, Args, KwArgs) in _Signatures
    @eval function SIRGrad.behaves_like(::$G, ::Type{T}) where {T<:$Args}
        return SimilarCall(_code($G, T.parameters...), 0, eachindex(T.parameters)...)
    end
    @eval function SIRGrad.behaves_like(::typeof(Core.kwcall), ::Type{T}) where {T<:$KwArgs}
        ps = T.parameters[3:end]
        return SimilarCall(_code($G, ps...), 0, (eachindex(ps) .+ 2)...)
    end
end

#=
 The chunks
=#

function _scheduler(kw::NamedTuple)::Scheduler
    given = get(kw, :scheduler, OMT.NotGiven())
    others = Base.structdiff(kw, NamedTuple{(:scheduler, :init, :outputtype)})
    return OMT._scheduler_from_userinput(given; others...)
end
_has_init(kw::NamedTuple) = haskey(kw, :init) && !(kw.init isa OMT.NotGiven)

# `parts`: the positions of the elements of each chunk, `nothing` for a loop in the calling task. `single`: OhMyThreads gives
# one element to each task.
struct _Split
    parts::Union{Nothing,Vector{Any}}
    single::Bool
    scheduler::Scheduler          # starts one task per chunk
end
function _split(s::Scheduler, A::_Input)::_Split
    (s isa SerialScheduler || !OMT.has_multiple_chunks(s, A)) &&
        return _Split(nothing, false, s)
    n = length(A)
    if A isa _Chunks ||
       s isa Union{DynamicScheduler,StaticScheduler,GreedyScheduler} &&
       !OMT.chunking_enabled(s)
        return _Split(Any[k:k for k in 1:n], true, _one_task_each(s))
    end
    # The schedulers with teams of tasks choose their chunks themselves
    parts = OMT.chunking_enabled(s) ? OMT._index_chunks(s, 1:n) :
            OhMyThreads.index_chunks(1:n; n = min(n, _team_chunks(s)))
    return _Split(Any[p for p in parts], false, _one_task_each(s))
end
function _one_task_each(s::DynamicScheduler)
    DynamicScheduler(;
        threadpool = OMT.get_threadpool(s), chunking = false)
end
_one_task_each(::StaticScheduler) = StaticScheduler(; chunking = false)
_one_task_each(s::GreedyScheduler) = GreedyScheduler(; ntasks = s.ntasks, chunking = false)
_one_task_each(s::Scheduler) = s
_team_chunks(::Scheduler) = Threads.nthreads()

# `work(task, i)`, where `task` is the number that `WithTaskIndex` gives
function _run_tasks(work::F, split::_Split, n::Int) where {F}
    split.parts === nothing || n == 1 ? foreach(i -> work(i, i), 1:n) :
    tforeach(WithTaskIndex(work), 1:n; scheduler = split.scheduler)
    return nothing
end

# The errors of OhMyThreads
function _check(c::_Call, scheduler::Scheduler, fs::Tuple, As::Tuple)
    if c.g === tmap && (scheduler isa GreedyScheduler ||
        OMT.chunking_enabled(scheduler) && OMT.has_chunksplit(scheduler) &&
        !(OMT.chunksplit(scheduler) isa OMT.Consecutive))
        c.g(c.args...; c.kw...)
    end
    scheduler isa SerialScheduler && return nothing
    length(As) > 1 && OMT.check_all_have_same_indices(As)
    OMT.throw_if_boxed_captures(fs...)
    return nothing
end

#=
 The arrays, with their shadows. Every function here works on one lane, or on all of them (see `called_functions.jl`).
=#

# Arrays that a chunk can view. The elements of `eachcol(X)`, or of a vector of vectors, share the memory of their shadows with
# the array itself.
function _elements(A::_Input, active::Bool)
    A isa _Chunks && return collect(A)
    A isa Union{Array,AbstractRange} && !(active && A isa AbstractRange) && return A
    active && eltype(A) <: Number &&
        !(A isa Union{AbstractRange,SIRGrad.PartialMatrix} || isbits(A)) && return A
    return collect(A)
end
_shadow_elements(::_IndexChunks, _) = nothing
function _shadow_elements(A::_ViewChunks, dA)
    dA === nothing ? nothing :
    map(v -> view(_collection(dA), parentindices(v)...), collect(A))
end
_collection(dA::Base.RefValue) = dA[].collection
_collection(dA) = dA.collection
function _shadow_elements(A, dA)
    dA === nothing && return nothing
    dA isa Array || eltype(A) <: Number ? dA : [dA[i] for i in eachindex(dA)]
end
function _part(A, part)
    (A === nothing || part === nothing) && return A
    A isa AbstractRange && return A[part]
    return view(_from_one(A), part)
end
# Positions start from 1, whatever the axes
_from_one(A::AbstractArray) = Base.has_offset_axes(A) ? reshape(A, length(A)) : A

struct _Arrays{A<:Tuple,D<:Tuple}
    values::A         # one tuple per lane
    shadows::D
    apart::Bool       # two positions of an array never use the same memory of its shadow
end
function _arrays(As::Tuple, dAs::Tuple)
    active = map((A, d) -> !(d === nothing || A isa _IndexChunks), As[1], dAs[1])
    # The tangent of a chunk of `x` is that of `x`
    values = map(As) do lane
        map(lane, As[1], active) do A, first, d
            A === nothing || first isa _IndexChunks && A !== first ? nothing :
            _elements(A, d)
        end
    end
    return _Arrays(values, map(dAs) do lane
            map(_shadow_elements, As[1], lane)
        end, all(_apart, dAs[1]))
end
_parts(lanes::Tuple, part) = map(lane -> map(A -> _part(A, part), lane), lanes)

#=
 Memory that several chunks use. Two of them must not add to the same derivative at the same time, and a private copy of a
 shadow must not hide what the chunk writes in the same memory through another argument.
=#

# Whether two positions of an array always have different memory, from its type alone
_apart(::Union{Nothing,_IndexChunks}) = true
_apart(::AbstractArray) = false
_apart(::Array{T}) where {T} = isbitstype(T) || Base.isbitsunion(T)
function _apart(A::Union{Adjoint,Transpose,Base.ReshapedArray,PermutedDimsArray,Slices})
    _apart(parent(A))
end
function _apart(A::SubArray)
    _apart(parent(A)) && all(
        i -> i isa Union{Integer,AbstractRange}, parentindices(A))
end
_apart(A::Base.RefValue) = _apart(A[])
_apart(A::_ViewChunks) = _apart(A.collection)

# The memory that a value reaches, as intervals of addresses with the number of their owner
struct _Zone
    first::UInt
    last::UInt
    owner::Int
end
function _zones!(zones::Vector{_Zone}, seen::IdDict{Any,Nothing}, x, owner::Int)
    (x isa Union{Type,Module,Symbol,String} || isbits(x)) && return nothing
    if ismutable(x)
        haskey(seen, x) && return nothing
        seen[x] = nothing
    end
    if x isa Union{Array,Memory}
        isempty(x) && return nothing
        _zone!(zones, pointer(x), sizeof(x), owner)
        eltype(x) <: Union{Type,Module,Symbol,String} || isbitstype(eltype(x)) ||
            Base.isbitsunion(eltype(x)) || _zones_inside!(zones, seen, x, owner)
    elseif x isa SubArray && x isa StridedArray && parent(x) isa Array
        isempty(x) && return nothing
        spans = map((n, s) -> (n - 1) * s * Base.elsize(x), size(x), strides(x))
        start = pointer(x) + sum(d -> min(d, 0), spans; init = 0)
        _zone!(zones, start, sum(abs, spans; init = 0) + Base.elsize(x), owner)
        isbitstype(eltype(x)) || Base.isbitsunion(eltype(x)) ||
            _zones_inside!(zones, seen, x, owner)
    else
        ismutable(x) && _zone!(zones, pointer_from_objref(x), sizeof(x), owner)
        for k in 1:nfields(x)
            isdefined(x, k) && _zones!(zones, seen, getfield(x, k), owner)
        end
    end
    return nothing
end
function _zones_inside!(zones, seen, A, owner::Int)
    for k in eachindex(A)
        isassigned(A, k) && _zones!(zones, seen, A[k], owner)
    end
end
function _zone!(zones, start::Ptr, bytes::Int, owner::Int)
    bytes > 0 && push!(zones, _Zone(UInt(start), UInt(start) + UInt(bytes - 1), owner))
    return nothing
end
"Whether two of the values may use the same memory."
function _overlap(xs)::Bool
    zones = _Zone[]
    GC.@preserve xs begin
        for (owner, x) in enumerate(xs)
            _zones!(zones, IdDict{Any,Nothing}(), x, owner)
        end
    end
    sort!(zones; by = z -> z.first)
    # The zone that ends last among those seen, and the one that ends last among those of the other owners
    last, other = _Zone(0, 0, 0), _Zone(0, 0, 0)
    for z in zones
        rival = z.owner == last.owner ? other : last
        rival.owner != 0 && rival.last >= z.first && return true
        if z.owner == last.owner
            z.last > last.last && (last = z)
        elseif z.last > last.last
            last, other = z, last
        elseif z.last > other.last
            other = z
        end
    end
    return false
end
function _chunks_overlap(arrays::_Arrays, parts)::Bool
    parts === nothing && return false
    given = unique(objectid, Any[d for d in arrays.shadows[1] if d !== nothing])
    length(given) > 1 && _overlap(given) && return true
    arrays.apart && return false
    return _overlap(Any[_parts(arrays.shadows[1:1], part)[1] for part in parts])
end

#=
 Reverse mode: tape pool and unpacked `tforeach` helpers
=#

# Recycled per-chunk tapes for plain reverse mode (`outer === nothing`), avoiding repeated stack growth across calls.
const _TAPE_POOL_LOCK = ReentrantLock()
const _TAPE_POOL = Dict{DataType,Vector{Any}}()

function _acquire_tapes(::Type{T}, n::Int)::Vector{T} where {T}
    out = Vector{T}(undef, n)
    taken = 0
    lock(_TAPE_POOL_LOCK) do
        pool = get(_TAPE_POOL, T, nothing)
        if pool !== nothing
            while taken < n && !isempty(pool)
                taken += 1
                @inbounds out[taken] = pop!(pool)::T
            end
        end
    end
    for i in (taken + 1):n
        @inbounds out[i] = SIRGrad._empty_tape(T)
    end
    return out
end
function _release_tapes!(tapes::Vector{T}) where {T}
    for t in tapes
        SIRGrad.reset!(t)
    end
    cap = 2 * Threads.nthreads()
    lock(_TAPE_POOL_LOCK) do
        pool = get!(() -> Any[], _TAPE_POOL, T)
        for t in tapes
            length(pool) < cap || break
            push!(pool, t)
        end
    end
    return nothing
end
function _record_pooled(plan::SIRGrad.CompiledADPlan, tape, f, xs::Tuple, shadows::Tuple)
    y = SIRGrad._call_ad(plan.fwds_mc, tape, f, xs..., nothing, shadows...)
    return CalledRecord((tape,), (xs,), (shadows,), (y,))
end

# Fixed-arity closure unpacking for `tforeach`: passing captured fields as ordinary arguments lets SROA eliminate the
# closure inside the loop (avoiding loop-invariant vector pushes onto the tape) and lets `SIRGrad._shared_shadows` prove
# when the reverse pass can run in parallel.
const _MAX_UNPACKED_FIELDS = 8
for K in 1:_MAX_UNPACKED_FIELDS
    vs = [Symbol(:v, i) for i in 1:K]
    @eval @generated _reconstruct(::Type{F}, $(vs...)) where {F} = Expr(
        :new, F, $(QuoteNode.(vs)...))
    # Arguments 1..3 are `(_foreach_unpacked, ::Type{F}, part)`, so captured fields start at argument 4, matching the
    # layout expected by `SIRGrad._shared_shadows`.
    @eval function _foreach_unpacked(::Type{F}, part, $(vs...)) where {F}
        f = _reconstruct(F, $(vs...))
        for k in 1:length(part)
            f(@inbounds part[k])
        end
        return nothing
    end
end

const _SHARING_CACHE_LOCK = ReentrantLock()
const _SHARING_CACHE = Dict{Any,Union{Nothing,Vector{Symbol}}}()

function _clear_omt_caches!()
    lock(() -> empty!(_TAPE_POOL), _TAPE_POOL_LOCK)
    lock(() -> empty!(_SHARING_CACHE), _SHARING_CACHE_LOCK)
    return nothing
end
__init__() = SIRGrad._register_cache_clearer!(_clear_omt_caches!)

function _cached_shared_shadows(plan::SIRGrad.CompiledADPlan)::Union{Nothing,Vector{Symbol}}
    key = (plan.mi, plan.world_age, plan.activities, plan.has_overwrites, plan.config)
    hit = lock(() -> get(_SHARING_CACHE, key, missing), _SHARING_CACHE_LOCK)
    hit === missing || return hit
    kinds = SIRGrad._shared_shadows(
        plan.sci, collect(plan.activities), plan.has_overwrites, plan.config,
        plan.world_age)
    lock(() -> (_SHARING_CACHE[key] = kinds), _SHARING_CACHE_LOCK)
    return kinds
end

struct _UnpackedForeachRun{T<:SIRGrad.Tape}
    split::_Split
    plan::Any
    F::DataType
    fields::Tuple
    dfields::Tuple
    kinds::Union{Nothing,Vector{Symbol}}   # per captured field (`:none`, `:shared`, `:private`), or `nothing` for serial
    tapes::Vector{T}
    parts::Vector{Any}
    orders::Vector{Int}
end

function _may_run_parallel(
        kinds::Vector{Symbol}, dfields::Tuple, tapes::Vector{T})::Bool where {T<:SIRGrad.Tape}
    copied = 0
    shared = 0
    for k in eachindex(kinds)
        d = dfields[k]
        d isa Array || continue
        if kinds[k] === :private
            copied += length(d)
        elseif kinds[k] === :shared
            shared += length(d)
        end
    end
    return SIRGrad._parallel_reverse_worthwhile(copied, shared, tapes, 1, length(tapes))
end

function _try_unpacked_foreach(
        config::ReverseConfig, split::_Split, f, df, act::ActivityKind, A)
    (split.parts === nothing || split.single) && return nothing
    (f isa WithTaskIndex || ismutable(f)) && return nothing
    F = typeof(f)
    K = nfields(f)
    (1 <= K <= _MAX_UNPACKED_FIELDS) || return nothing
    (act == ACT_DUPLICATED && df !== nothing && typeof(df) === F) || return nothing
    for k in 1:K
        (isdefined(f, k) && isdefined(df, k)) || return nothing
    end
    fields = ntuple(k -> getfield(f, k), K)
    dfields = ntuple(k -> getfield(df, k), K)
    field_acts = ntuple(K) do k
        v, dv = fields[k], dfields[k]
        is_inactive_type(Core.Typeof(v)) && return ACT_CONST
        c = SIRGrad.classify_type(Core.Typeof(v))
        c == ACT_DUPLICATED ? ACT_DUPLICATED : ACT_ACTIVE
    end
    for a in field_acts
        (a === ACT_CONST || a === ACT_DUPLICATED) || return nothing
    end
    passed_dfields = ntuple(
        k -> field_acts[k] == ACT_CONST ? nothing :
             passed_shadow(dfields[k], ACT_DUPLICATED),
        K)
    parts = split.parts
    sample_part = _part(A, parts[1])
    sample_args = (F, sample_part, fields...)
    effects = called_effects(
        config, Tuple{typeof(_foreach_unpacked),map(Core.Typeof, sample_args)...})
    # Check aliasing against the whole input `A` (not just `parts[1]`), since a later chunk could share memory with a capture.
    aliased = _overlap(Any[A, fields...])
    plan = called_plan(config, _foreach_unpacked, sample_args,
        (ACT_CONST, ACT_CONST, ACT_CONST, field_acts...);
        aliased, restore = must_restore(config))
    raw_kinds = effects.in_turn ? nothing : _cached_shared_shadows(plan)
    fkinds = if raw_kinds === nothing
        nothing
    else
        active_shadows = Any[passed_dfields[k]
                             for k in 1:K if passed_dfields[k] !== nothing]
        _overlap(active_shadows) ? nothing : raw_kinds
    end
    n = length(parts)
    T = SIRGrad._first_argument(plan.fwds_mc)
    tapes = _acquire_tapes(T, n)
    chunk_parts = Vector{Any}(undef, n)
    orders = Vector{Int}(undef, n)
    started = Threads.Atomic{Int}(0)
    fwds = plan.fwds_mc
    _run_tasks(split, n) do _, c
        part = _part(A, parts[c])
        chunk_parts[c] = part
        orders[c] = Threads.atomic_add!(started, 1)
        SIRGrad._call_ad(fwds, tapes[c], _foreach_unpacked, F, part, fields...,
            nothing, nothing, nothing, passed_dfields...)
        nothing
    end
    return _UnpackedForeachRun(
        split, plan, F, fields, passed_dfields, fkinds, tapes, chunk_parts, orders)
end

function _add_into!(dx::Array{T}, src::Array{T}) where {T}
    @inbounds @simd for idx in eachindex(dx)
        dx[idx] += src[idx]
    end
    return nothing
end
function _add_range!(dx::Array{T}, src::Array{T}, part::UnitRange{Int}) where {T}
    @inbounds @simd for idx in part
        dx[idx] += src[idx]
    end
    return nothing
end

function _replay_unpacked!(run::_UnpackedForeachRun)
    n = length(run.tapes)
    rev = run.plan.rev_mc
    F, fields, dfields = run.F, run.fields, run.dfields
    kinds = run.kinds
    if kinds !== nothing && n > 1 && _may_run_parallel(kinds, dfields, run.tapes)
        K = length(dfields)
        has_private = any(==(:private), kinds)
        if !has_private
            _run_tasks(run.split, n) do _, c
                SIRGrad._call_ad(rev, run.tapes[c], nothing, _foreach_unpacked,
                    F, run.parts[c], fields...,
                    nothing, nothing, nothing, dfields...)
                nothing
            end
        else
            # Group chunks into at most `threadpoolsize()` deterministic workers so private shadow copies are bounded by
            # the thread count (matching `Threads.@threads`) even when the user requests many chunks (`nchunks >> nthreads`).
            ngroups = min(n, max(1, Threads.threadpoolsize()))
            copies = Vector{typeof(dfields)}(undef, ngroups)
            _run_tasks(run.split, ngroups) do _, g
                g_dfields = if g == ngroups
                    dfields
                else
                    ntuple(K) do k
                        kinds[k] === :private ?
                        fill!(similar(dfields[k]), zero(eltype(dfields[k]))) : dfields[k]
                    end
                end
                copies[g] = g_dfields
                lo = div((g - 1) * n, ngroups) + 1
                hi = div(g * n, ngroups)
                for c in hi:-1:lo
                    SIRGrad._call_ad(rev, run.tapes[c], nothing, _foreach_unpacked,
                        F, run.parts[c], fields...,
                        nothing, nothing, nothing, g_dfields...)
                end
                nothing
            end
            for k in 1:K
                kinds[k] === :private || continue
                dx = dfields[k]
                len = length(dx)
                if len > SIRGrad._SMALL_COPY
                    _run_tasks(run.split, ngroups) do _, g
                        part = (div((g - 1) * len, ngroups) + 1):div(g * len, ngroups)
                        for j in (ngroups - 1):-1:1
                            _add_range!(dx, copies[j][k], part)
                        end
                        nothing
                    end
                else
                    for j in (ngroups - 1):-1:1
                        _add_into!(dx, copies[j][k])
                    end
                end
            end
        end
    else
        perm = sortperm(run.orders; rev = true)
        for c in perm
            SIRGrad._call_ad(rev, run.tapes[c], nothing, _foreach_unpacked,
                F, run.parts[c], fields...,
                nothing, nothing, nothing, dfields...)
        end
    end
    _release_tapes!(run.tapes)
    return nothing
end

#=
 Reverse mode: the forward pass
=#

# The shadows of what the functions capture, for the chunks that use them in turn
struct _Slot
    id::Int
    shadows::Tuple         # one tuple per lane
end
mutable struct _Slots
    const lock::ReentrantLock
    const new::Any         # makes the shadows of a slot
    const free::Vector{_Slot}
    const all::Vector{_Slot}
end
_Slots(new) = _Slots(ReentrantLock(), new, _Slot[], _Slot[])
function _take!(s::_Slots)::_Slot
    slot = lock(() -> isempty(s.free) ? nothing : pop!(s.free), s.lock)
    slot === nothing || return slot
    shadows = s.new()
    return lock(s.lock) do
        push!(s.all, _Slot(length(s.all) + 1, shadows))[end]
    end
end
_give_back!(s::_Slots, slot::_Slot) = (lock(() -> push!(s.free, slot), s.lock); nothing)

struct _Chunk
    record::CalledRecord
    slot::Int
    task::Task
    order::Int
end

# The chunks of one call
struct _Run
    outer::Union{Nothing,SIRGradConfig}
    split::_Split
    code::Any                             # the function that the chunks run
    plan::Any
    common::Tuple                         # what all the chunks receive (functions, `init`), one tuple per lane
    activities::Tuple
    slots::_Slots
    private::Bool                         # the slots hold private shadows
    in_turn::Bool
    chunks::Vector{_Chunk}
end

# `common`, `dcommon`: the functions, and the values, that all the chunks receive, with their shadows. `arrays`: those that
# they share out.
function _record(outer, config::ReverseConfig, split::_Split, code, common::Tuple,
        dcommon::Tuple, acts::Tuple, arrays::_Arrays)::_Run
    parts = split.parts
    xs = (
        1, common[1]...,
        _parts(arrays.values[1:1], parts === nothing ? nothing : parts[1])[1]...)
    array_acts = map(d -> d === nothing ? ACT_CONST : ACT_DUPLICATED, arrays.shadows[1])
    effects = called_effects(config, Tuple{typeof(code),map(Core.Typeof, xs)...})
    m = length(acts)
    writes_elements = any(>(m + 1), effects.written)
    # The chunk may read through what `f` captures what it has just written in an element, or the other way
    through = writes_elements && _overlap(Any[dcommon[1], arrays.shadows[1]])
    writes = through || any(k -> k + 1 in effects.written, 1:m)
    aliased = if isempty(effects.written)
        false
    elseif writes
        true
    else
        _overlap(Any[common[1]..., arrays.values[1]...])
    end
    plan = called_plan(
        config, code, xs, (ACT_CONST, ACT_CONST, acts..., array_acts...);
        aliased, restore = must_restore(config))
    # What `f` writes must reach the shadow that the program uses
    slots = _Slots(writes ?
                   () -> map(lane -> map(passed_shadow, lane, acts), dcommon) :
                   () -> map(_ -> map(private_shadow, common[1], acts), dcommon))
    n = parts === nothing ? 1 : length(parts)
    # One slot per chunk: the reverse passes are then independent, and the sums always rounded in the same way. With one task per
    # element there may be too many of them: the tasks take the slots that others have left.
    split.single || for c in 1:n
        push!(slots.all, _Slot(c, slots.new()))
    end
    chunks = Vector{_Chunk}(undef, n)
    started = Threads.Atomic{Int}(0)
    pooled_tapes = outer === nothing ?
                   _acquire_tapes(SIRGrad._first_argument(plan.fwds_mc), n) : nothing
    _run_tasks(split, n) do task, c
        part = parts === nothing ? nothing : parts[c]
        slot = split.single ? _take!(slots) : slots.all[c]
        order = Threads.atomic_add!(started, 1)
        first_x = ntuple(lane -> (lane == 1 ? task : nothing,), length(common))
        first_dx = map(_ -> (nothing,), common)
        record = if pooled_tapes === nothing
            record_call(outer, plan, code,
                _join(first_x, common, _parts(arrays.values, part)),
                _join(first_dx, slot.shadows, _parts(arrays.shadows, part)))
        else
            _record_pooled(plan, pooled_tapes[c], code,
                (task, common[1]..., _parts(arrays.values, part)[1]...),
                (nothing, slot.shadows[1]..., _parts(arrays.shadows, part)[1]...))
        end
        chunks[c] = _Chunk(record, slot.id, current_task(), order)
        split.single && _give_back!(slots, slot)
        nothing
    end
    return _Run(outer, split, code, plan, common, acts, slots, !writes,
        writes || effects.in_turn || _chunks_overlap(arrays, parts), chunks)
end
_join(lanes::Tuple...) = map((xs...) -> foldl((x, y) -> (x..., y...), xs), lanes...)
_results(run::_Run, lane::Int) = Any[c.record.ys[lane] for c in run.chunks]

# The chunks that share a task or a slot use the same memory in turn, in the forward pass: their reverse passes follow each other,
# from the last one
function _groups(run::_Run)::Vector{Vector{Int}}
    n = length(run.chunks)
    group = collect(1:n)
    find(i) = (
    while group[i] != i
        i = group[i] = group[group[i]]
    end;
    i)
    owners = IdDict{Any,Int}()
    for (i, c) in enumerate(run.chunks), owner in (c.task, c.slot)
        j = get!(owners, run.in_turn ? :all : owner, i)
        group[find(i)] = find(j)
    end
    members = Dict{Int,Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], members, find(i)), i)
    end
    groups = [members[k] for k in sort!(collect(keys(members)))]
    foreach(g -> sort!(g; by = i -> -run.chunks[i].order), groups)
    return groups
end

# `seed(c)`: the cotangents of the result of the chunk `c`, one per lane. `dcommon` receives the derivative of what the chunks
# capture. Gives the cotangents of the common arguments passed by value, one tuple per lane.
function _replay!(run::_Run, dcommon::Tuple, seed::F) where {F}
    m = length(run.activities)
    totals = Vector{Any}(undef, length(run.chunks))
    groups = _groups(run)
    _run_tasks(run.split, length(groups)) do _, g
        for i in groups[g]
            grads = replay_call(
                run.outer, run.plan, run.code, run.chunks[i].record, seed(i))
            totals[i] = map(
                lane -> lane === nothing ? ntuple(_ -> nothing, m) : lane[2:(m + 1)], grads)
        end
        nothing
    end
    if run.outer === nothing && !isempty(run.chunks)
        _release_tapes!([c.record.tapes[1] for c in run.chunks])
    end
    if run.private
        for slot in run.slots.all, (dxs, own) in zip(dcommon, slot.shadows)
            foreach(add_shadow!, dxs, own, run.activities)
        end
    end
    # Always in the same order: the sums are rounded in the same way at each execution
    return foldl((a, b) -> map((x, y) -> map(add_cotangent, x, y), a, b), totals)
end

#=
 Reverse mode: the rules
=#

# One call of a rule: what the reverse needs
mutable struct _Recorded
    const run::Union{Nothing,_Run,_UnpackedForeachRun}
    const reduced::Union{Nothing,_Run}    # the reduction of the results of the chunks
    const shadows::Tuple                  # those of the arguments, one tuple per lane (see `_shadows_of_values`)
end
SIRGrad.EnzymeCore.EnzymeRules.inactive_type(::Type{_Recorded}) = true

function _acts(config::ReverseConfig, c::_Call, ks, dargs::Tuple)
    Tuple(argument_activity(
              by_value(
                  config, k + c.offset),
              c.args[k], dargs[k])
    for k in ks)
end
_pick(lanes::Tuple, ks) = map(lane -> Tuple(lane[k] for k in ks), lanes)
function _result_shadows(config::ReverseConfig, ys::Tuple)
    map(_ -> result_shadow(config, ys[1]), ys)
end

# An array without memory of its own, such as a `SVector`, is passed by value, and the shadow of a matrix that only stores a part
# of its entries, such as a `Symmetric`, cannot receive one entry: the chunks add to an ordinary array made for them
function _is_value_array(config::ReverseConfig, c::_Call, k::Int)
    by_value(config, k + c.offset) &&
        c.args[k] isa AbstractArray
end
_is_partial(c::_Call, k::Int, dA) = dA !== nothing && c.args[k] isa SIRGrad.PartialMatrix
function _shadows_of_values(config::ReverseConfig, c::_Call, shadows::Tuple)
    return map(shadows) do lane
        ntuple(length(lane)) do k
            _is_value_array(config, c, k) || _is_partial(c, k, shadows[1][k]) ?
            zeros(eltype(c.args[k]), size(c.args[k])) : lane[k]
        end
    end
end

# Result, its shadow (one per lane), and what the reverse needs
function _forward_pass(outer, config::ReverseConfig, f, args::Tuple, shadows::Tuple)
    c = _call(f, args[1])
    own = map(a -> _own(c, a), args)
    down = _shadows_of_values(config, c, map(a -> _own(c, a), shadows))
    kws = c.offset == 0 ? map(_ -> (;), args) : map(first, args)
    return _forward_pass(c.g, outer, config, c, own, down, kws)
end

function _forward_pass(::typeof(tmap), outer, config, c::_Call, args, shadows, kws)
    ks = 2:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (c.args[1],), As[1])
    split = isempty(As[1][1]) ? _Split(nothing, false, scheduler) :
            _split(scheduler, As[1][1])
    run = _record(outer, config, split, _map_chunk, _pick(args, 1:1), _pick(shadows, 1:1),
        _acts(config, c, 1:1, shadows[1]), _arrays(As, dAs))
    ys = ntuple(length(args)) do lane
        parts = _results(run, lane)
        split.parts === nothing && return parts[1]
        any(isnothing, parts) && return nothing
        y = reduce(vcat, identity.(parts))
        As[1][1] isa _Chunks ? y : reshape(y, size(As[1][1])...)
    end
    return ys, _result_shadows(config, ys), _Recorded(run, nothing, shadows)
end
function _reverse_pass(::typeof(tmap), config, c::_Call, kept::_Recorded, dys, args,
        shadows)
    run = kept.run::_Run
    first_of = cumsum([0; map(length, _results(run, 1))])
    totals = _replay!(run,
        _pick(shadows, 1:1),
        i -> map(dys) do dy
            dy === nothing ? nothing :
            run.split.parts === nothing ? dy :
            vec(dy)[(first_of[i] + 1):first_of[i + 1]]
        end)
    return map(t -> (t..., map(_ -> nothing, c.args[2:end])...), totals), nothing
end

function _forward_pass(::typeof(tforeach), outer, config, c::_Call, args, shadows, kws)
    ks = 2:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (c.args[1],), As[1])
    split = isempty(As[1][1]) ? _Split(nothing, false, scheduler) :
            _split(scheduler, As[1][1])
    arrays = _arrays(As, dAs)
    acts = _acts(config, c, 1:1, shadows[1])
    unpacked = if outer === nothing && length(As[1]) == 1 &&
                  arrays.shadows[1][1] === nothing
        _try_unpacked_foreach(config, split, c.args[1], shadows[1][1], acts[1],
            arrays.values[1][1])
    else
        nothing
    end
    run = unpacked !== nothing ? unpacked :
          _record(outer, config, split, _foreach_chunk, _pick(args, 1:1),
        _pick(shadows, 1:1), acts, arrays)
    none = map(_ -> nothing, args)
    return none, none, _Recorded(run, nothing, shadows)
end
function _forward_pass(::typeof(tmap!), outer, config, c::_Call, args, shadows, kws)
    ks = 3:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    outs, douts = map(a -> a[2], args), map(a -> a[2], shadows)
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (c.args[1],), (outs[1], As[1]...))
    split = isempty(outs[1]) ? _Split(nothing, false, scheduler) :
            _split(scheduler, eachindex(outs[1]))
    arrays = _arrays(As, dAs)
    arrays = _Arrays(map((o, a) -> (o, a...), outs, arrays.values),
        map((o, a) -> (o, a...), douts, arrays.shadows), arrays.apart && _apart(douts[1]))
    run = _record(outer, config, split, _fill_chunk!, _pick(args, 1:1),
        _pick(shadows, 1:1), _acts(config, c, 1:1, shadows[1]), arrays)
    return outs, douts, _Recorded(run, nothing, shadows)
end
function _reverse_pass(::Union{typeof(tmap!),typeof(tforeach)}, config, c::_Call,
        kept::_Recorded, dys, args, shadows)
    if kept.run isa _UnpackedForeachRun
        _replay_unpacked!(kept.run)
        return map(_ -> ntuple(_ -> nothing, length(c.args)), dys), nothing
    end
    totals = _replay!(kept.run::_Run, _pick(shadows, 1:1), _ -> map(_ -> nothing, dys))
    return map(t -> (t..., map(_ -> nothing, c.args[2:end])...), totals), nothing
end

function _forward_pass(::typeof(tmapreduce), outer, config, c::_Call, args, shadows, kws)
    ks = 3:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    scheduler = _scheduler(c.kw)
    if isempty(As[1][1])
        y = c.g(c.args...; c.kw...)
        ys = (y, ntuple(k -> _init_lane(kws[k + 1]), length(args) - 1)...)
        return ys, _result_shadows(config, ys), _Recorded(nothing, nothing, shadows)
    end
    _check(c, scheduler, c.args[1:2], As[1])
    split = _split(scheduler, As[1][1])
    # As OhMyThreads: `init` starts the reduction of each chunk, or that of their results
    given = _has_init(c.kw)
    alone = split.parts === nothing
    in_chunks = given && (alone || !split.single && !(scheduler isa GreedyScheduler))
    inits = map(kw -> (_init_lane(kw),), kws)
    init_act = given && c.offset == 2 && by_value(config, 1) ? ACT_ACTIVE : ACT_CONST
    acts = _acts(config, c, 1:2, shadows[1])
    common, dcommon = _pick(args, 1:2), _pick(shadows, 1:2)
    none = map(_ -> (nothing,), args)
    run = in_chunks ?
          _record(outer, config, split, _reduce_chunk_from, _join(common, inits),
        _join(dcommon, none), (acts..., init_act), _arrays(As, dAs)) :
          _record(
        outer, config, split, _reduce_chunk, common, dcommon, acts, _arrays(As, dAs))
    alone && return _reduced(config, c, run, nothing, run, shadows)
    results = ntuple(length(args)) do lane
        parts = _results(run, lane)
        all(isnothing, parts) ? (nothing,) : (identity.(parts),)
    end
    dresults = map(
        _ -> (is_inactive_type(typeof(results[1][1])) ? nothing :
              make_shadow(results[1][1]),),
        args)
    serial = _Split(nothing, false, SerialScheduler())
    op, dop = _pick(args, 2:2), _pick(shadows, 2:2)
    reduced = given && !in_chunks ?
              _record(outer, config, serial, _combine_from, _join(op, inits),
        _join(dop, none), (acts[2], init_act), _Arrays(results, dresults, true)) :
              _record(
        outer, config, serial, _combine, op, dop, (acts[2],), _Arrays(
            results, dresults, true))
    return _reduced(config, c, run, reduced, reduced, shadows)
end
function _reduced(config, c::_Call, run::_Run, reduced, last::_Run, shadows::Tuple)
    ys = last.chunks[1].record.ys
    haskey(c.kw, :outputtype) && Core.typeassert(ys[1], c.kw.outputtype)
    # The shadow of the result is added to that of the reduction by the reverse pass
    return ys, _result_shadows(config, ys), _Recorded(run, reduced, shadows)
end
_init_lane(kw) = kw === nothing || !haskey(kw, :init) ? nothing : kw.init
function _reverse_pass(::typeof(tmapreduce), config, c::_Call, kept::_Recorded, dys, args,
        shadows)
    others = map(_ -> nothing, c.args[3:end])
    # The result was `init`
    kept.run === nothing && return map(_ -> (nothing, nothing, others...), dys), dys
    run = kept.run::_Run
    if kept.reduced === nothing
        totals = _replay!(run, _pick(shadows, 1:2), _ -> dys)
        return map(t -> (t[1:2]..., others...), totals),
        map(t -> get(t, 3, nothing), totals)
    end
    last = _replay!(kept.reduced, _pick(shadows, 2:2), _ -> dys)
    dresults = map(s -> s[end], kept.reduced.chunks[1].record.shadows)
    totals = _replay!(run, _pick(shadows, 1:2),
        i -> map(d -> d === nothing ? nothing : d[i], dresults))
    grads = map((t, l) -> (t[1], add_cotangent(t[2], l[1]), others...), totals, last)
    inits = map(
        (t, l) -> add_cotangent(get(t, 3, nothing), get(l, 2, nothing)), totals, last)
    return grads, inits
end

# The cotangents of all the arguments, one tuple per lane. `init` is a part of the keyword arguments.
function _backward_pass(
        config::ReverseConfig, f, dys::Tuple, kept::_Recorded, args::Tuple, shadows::Tuple)
    c = _call(f, args[1])
    given = map(a -> _own(c, a), shadows)
    grads, inits = _reverse_pass(
        c.g, config, c, kept, dys, map(a -> _own(c, a), args), kept.shadows)
    grads = map(grads, kept.shadows, given) do lane, ds, dxs
        ntuple(length(lane)) do k
            _is_partial(c, k, given[1][k]) && dxs[k] !== nothing &&
                SIRGrad.accumulate_natural!(dxs[k], ds[k])
            _is_value_array(config, c, k) ? typeof(c.args[k])(Tuple(ds[k])) : lane[k]
        end
    end
    c.offset == 0 && return grads
    return ntuple(length(grads)) do lane
        d = inits === nothing ? nothing : inits[lane]
        kw = by_value(config, 1) && d !== nothing ? merge(c.kw, (; init = d)) : nothing
        (kw, nothing, grads[lane]...)
    end
end

for (G, Args, KwArgs) in _Signatures, (F, A) in ((G, Args), (typeof(Core.kwcall), KwArgs))
    @eval function SIRGrad.augmented_rule(
            config::ReverseConfig, f::$F, args::$A, shadows::Tuple)
        ys, dys, kept = _forward_pass(nothing, config, f, (args,), (shadows,))
        return ys[1], dys[1], kept
    end
    @eval function SIRGrad.reverse_rule(
            config::ReverseConfig, f::$F, dy, kept::_Recorded, args::$A, shadows::Tuple)
        return _backward_pass(config, f, (dy,), kept, (args,), (shadows,))[1]
    end
    # Forward mode around the reverse mode
    @eval function SIRGrad.forward_rule(
            outer::SIRGradConfig, ::typeof(SIRGrad.augmented_rule),
            xs::Tuple{ReverseConfig,$F,$A,Tuple}, dxs::Tuple)
        config, f, args, shadows = xs
        ys, dys, kept = _forward_pass(outer, config, f, _lanes(outer, args, dxs[3]),
            _lanes(outer, shadows, dxs[4]))
        lanes = map((a, b) -> (a, b, nothing), Base.tail(ys), Base.tail(dys))
        return (ys[1], dys[1], kept), _result_tangent(outer, lanes)
    end
    @eval function SIRGrad.forward_rule(
            outer::SIRGradConfig, ::typeof(SIRGrad.reverse_rule),
            xs::Tuple{ReverseConfig,$F,Any,_Recorded,$A,Tuple}, dxs::Tuple)
        config, f, dy, kept, args, shadows = xs
        ddy = full_tangents(outer, (dy,), (dxs[3],))[1]
        grads = _backward_pass(config, f, (dy, directions(outer, ddy)...), kept,
            _lanes(outer, args, dxs[5]), _lanes(outer, shadows, dxs[6]))
        return grads[1], _result_tangent(outer, Base.tail(grads))
    end
end
# A tuple of arguments, then its tuple of tangents in each direction
function _lanes(outer::SIRGradConfig, xs::Tuple, dxs)
    dxs === nothing && return (xs, ntuple(_ -> map(_ -> nothing, xs), outer.width)...)
    parts = outer.width == 1 || !(dxs isa SIRGrad.TangentBatch) ? dxs :
            ntuple(k -> from_directions(outer, map(lane -> lane[k], dxs.vals)), length(xs))
    ds = map(d -> directions(outer, d), full_tangents(outer, xs, Tuple(parts)))
    return (xs, ntuple(b -> map(d -> d[b], ds), outer.width)...)
end
function _result_tangent(outer::SIRGradConfig, lanes::Tuple)
    ntuple(
        k -> from_directions(outer, map(lane -> lane[k], lanes)), length(lanes[1]))
end

#=
 Forward mode: OhMyThreads does its work on arrays that give each element with its tangent
=#

# In place of an array that has a tangent. OhMyThreads chooses what it reads, when, and by the indices or by `iterate`.
struct _Pairs{N,R,A<:AbstractArray{<:Any,N},D} <: AbstractArray{Any,N}
    read::R
    values::A
    tangents::D
end
Base.size(p::_Pairs) = size(p.values)
Base.axes(p::_Pairs) = axes(p.values)
Base.IndexStyle(::Type{<:_Pairs{<:Any,<:Any,A}}) where {A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(p::_Pairs, I::Int...) = p.read(
    p.values, p.tangents, I...)
@inline Base.iterate(p::_Pairs, state...) = _next(p.read, p.values, p.tangents, state...)

# The tangent of most arrays holds those of their elements, in the same order
struct _Stored end
Base.@propagate_inbounds (::_Stored)(A, d, I::Int...) = (A[I...], _entry(d, I...))
Base.@propagate_inbounds _entry(d, I::Int...) = d[I...]
Base.@propagate_inbounds function _entry(d::SIRGrad.TangentBatch, I::Int...)
    SIRGrad.TangentBatch(map(A -> A[I...], d.vals))
end
@inline function _next(::_Stored, A, d, state...)
    next = iterate(A, map(first, state)...)
    next === nothing && return nothing
    dy, dstate = _next_entry(d, map(last, state)...)
    return (next[1], dy), (next[2], dstate)
end
@inline _next_entry(d, state...) = iterate(d, state...)::Tuple
@inline function _next_entry(d::SIRGrad.TangentBatch, states...)
    nexts = map((A, state...) -> iterate(A, state...)::Tuple, d.vals, states...)
    return SIRGrad.TangentBatch(map(first, nexts)), map(last, nexts)
end

# One that computes its elements, as `a[i]^2`, has a tangent of another form: the read is differentiated as in any code. `N` indices.
struct _Differentiated{N,D}
    config::SIRGradConfig
    derivative::D
end
@inline function (r::_Differentiated{N})(A, d, I::Vararg{Int,N}) where {N}
    y, dy = r.derivative((A, I...), (d, map(_ -> nothing, I)...))
    return (y, full_tangent(r.config, y, dy))
end
function (r::_Differentiated)(A, d, I::Int...)
    y, dy = SIRGrad.forward_call(
        r.config, getindex, nothing, (A, I...), (d, map(_ -> nothing, I)...))
    return (y, full_tangent(r.config, y, dy))
end
function _next(r::_Differentiated, A, d, state...)
    next, dnext = SIRGrad.forward_call(r.config, iterate, nothing,
        (A, map(first, state)...), (d, map(last, state)...))
    next === nothing && return nothing
    (y, s), ds = next,
    map(d -> d === nothing ? (nothing, nothing) : Tuple(d),
        directions(r.config, dnext))
    dy, dstate = map(k -> from_directions(r.config, map(d -> d[k], ds)), (1, 2))
    return (y, full_tangent(r.config, y, dy)), (s, full_tangent(r.config, s, dstate))
end
# Known by their type, without looking for their methods
const _StoredArray = Union{StridedArray,Adjoint{<:Any,<:StridedArray},
    Transpose{<:Any,<:StridedArray}}
function _read(config::SIRGradConfig, A)
    (A isa _StoredArray || !needs_structural_read(typeof(A))) && return _Stored()
    N = IndexStyle(A) isa IndexLinear ? 1 : ndims(A)
    derivative = called_derivative(config, getindex, nothing,
        Tuple{typeof(A),ntuple(_ -> Int, N)...}, (true, ntuple(_ -> false, N)...))
    return _Differentiated{N,typeof(derivative)}(config, derivative)
end

# The collection of `chunks(A)`: a view of it is that of `A`, with that of its tangent
struct _PairOfViews{A,D} <: AbstractVector{Any}
    values::A
    tangents::D
end
Base.size(p::_PairOfViews) = (length(p.values),)
Base.axes(p::_PairOfViews) = (eachindex(IndexLinear(), p.values),)
function Base.view(p::_PairOfViews, part::AbstractRange{Int})
    (
        view(p.values, part), _view(p.tangents, part))
end
_view(d, part) = view(d, part)
function _view(d::SIRGrad.TangentBatch, part)
    SIRGrad.TangentBatch(map(A -> view(A, part), d.vals))
end

# An array without tangent is given as it is
function _pairs(config::SIRGradConfig, A, d)
    (d === nothing || A isa _IndexChunks) && return A
    return _with_pairs(config, A, d)
end
_with_pairs(config::SIRGradConfig, A::AbstractArray, d) = _Pairs(_read(config, A), A, d)
function _with_pairs(
        config::SIRGradConfig, c::_Internals.ViewChunks{T,C,S}, d) where {T,C,S}
    views = _PairOfViews(
        c.collection, from_directions(config, map(_collection, directions(config, d))))
    return _Internals.ViewChunks{typeof(views),C,S}(views, c.n, c.size)
end

# The function that OhMyThreads calls on these elements. `f` is there for its check of the captured variables.
struct _OnPairs{F,D,M<:Tuple,G} <: Function
    f::F
    derivative::D
    paired::M
    finish::G
end
@inline (g::_OnPairs)(xs::Vararg{Any,N}) where {N} = g.finish(g.derivative(
    map(_value, xs, g.paired), map(_tangent, xs, g.paired)))
@inline _value(x, ::Val{P}) where {P} = P ? x[1] : x
@inline _tangent(x, ::Val{P}) where {P} = P ? x[2] : nothing
function _on_pairs(config::SIRGradConfig, f, df, As::Tuple, pairs::Tuple, finish = identity)
    paired = map((A, p) -> p !== A, As, pairs)
    types = map(A -> eltype(A isa _Chunks ? collect(A) : A), As)
    f isa WithTaskIndex && return WithTaskIndex(_OnPairs(f.f,
        called_derivative(
            config, f.f, _inner_tangent(df), Tuple{Int,types...}, (false, paired...)),
        map(Val, (false, paired...)), finish))
    return _OnPairs(f, called_derivative(config, f, df, Tuple{types...}, paired),
        map(Val, paired), finish)
end
_inner_tangent(::Nothing) = nothing
_inner_tangent(df::WithTaskIndex) = df.f
function _inner_tangent(df::SIRGrad.TangentBatch)
    SIRGrad.TangentBatch(map(_inner_tangent, df.vals))
end

_direction(config::SIRGradConfig, x, d) = d
function _direction(config::SIRGradConfig, x, ::Nothing)
    is_inactive_type(typeof(x)) && return nothing
    return config.width == 1 ? zero_tangent(x) :
           SIRGrad.zero_tangent_batch(Val(config.width), x)
end

function _pushforward(::typeof(tmap), config, c::_Call, args, dargs, dkw)
    As = args[2:end]
    if isempty(As[1])
        y = c.g(args...; c.kw...)
        return y, _direction(config, y, nothing)
    end
    pairs = map((A, d) -> _pairs(config, A, d), As, dargs[2:end])
    ys = tmap(_on_pairs(config, args[1], dargs[1], As, pairs), pairs...; c.kw...)
    y = map(first, ys)
    is_inactive_type(typeof(y)) && return y, nothing
    all(p -> p[2] === nothing, ys) && return y, nothing
    ds = ntuple(config.width) do b
        map(p -> directions(config, _direction(config, p[1], p[2]))[b], ys)
    end
    return y, from_directions(config, ds)
end
# The array that `tmap!` fills
struct _Output{N,A<:AbstractArray{<:Any,N},D<:Tuple} <: AbstractArray{Any,N}
    config::SIRGradConfig
    values::A
    tangents::D         # one per direction
end
Base.size(o::_Output) = size(o.values)
Base.axes(o::_Output) = axes(o.values)
Base.IndexStyle(::Type{<:_Output{<:Any,A}}) where {A} = IndexStyle(A)
Base.@propagate_inbounds function Base.setindex!(o::_Output, pair::Tuple, I::Int...)
    y, dy = pair
    o.values[I...] = y
    ds = directions(o.config, _direction(o.config, y, dy))
    map(o.tangents, ds) do dout, d
        dout === nothing ? dy === nothing || SIRGrad._check_const_write(d) :
        d === nothing || (dout[I...] = d)
        nothing
    end
    return o
end
function _pushforward(::typeof(tmap!), config, c::_Call, args, dargs, dkw)
    out, As = args[2], args[3:end]
    pairs = map((A, d) -> _pairs(config, A, d), As, dargs[3:end])
    tmap!(_on_pairs(config, args[1], dargs[1], As, pairs),
        _Output(config, out, directions(config, dargs[2])), pairs...; c.kw...)
    return out, dargs[2]
end
function _pushforward(::typeof(tforeach), config, c::_Call, args, dargs, dkw)
    As = args[2:end]
    pairs = map((A, d) -> _pairs(config, A, d), As, dargs[2:end])
    tforeach(_on_pairs(config, args[1], dargs[1], As, pairs), pairs...; c.kw...)
    return nothing, nothing
end
function _pushforward(::typeof(tmapreduce), config, c::_Call, args, dargs, dkw)
    f, op, As = args[1], args[2], args[3:end]
    init, dinit = _init_lane(c.kw), dkw
    if isempty(As[1])
        return c.g(args...; c.kw...), dinit
    end
    pairs = map((A, d) -> _pairs(config, A, d), As, dargs[3:end])
    # The reduction keeps one type: a tangent that is always there
    complete(p) = (p[1], _direction(config, p[1], p[2]))
    kw = Base.structdiff(c.kw, NamedTuple{(:init, :outputtype)})
    _has_init(c.kw) &&
        (kw = (; kw..., init = (init, _direction(config, init, dinit))))
    y, dy = tmapreduce(_on_pairs(config, f, dargs[1], As, pairs, complete),
        _Reduction(config, op, dargs[2]), pairs...; kw...)
    haskey(c.kw, :outputtype) && Core.typeassert(y, c.kw.outputtype)
    return y, dy
end
struct _Reduction{O,D}
    config::SIRGradConfig
    op::O
    dop::D
end
@inline (r::_Reduction)((a, da)::Tuple, (b, db)::Tuple) = _reduce_pair(
    r, r.op, a, da, b, db)
const _Sum = Union{typeof(+),typeof(Base.add_sum)}
@inline function _reduce_pair(::_Reduction, ::_Sum, a::T, da::D, b::T,
        db::D) where {
        T<:AbstractFloat,D<:AbstractFloat}
    return (a + b, da + db)
end
@inline function _reduce_pair(::_Reduction, ::_Sum, a::T, da::D, b::T,
        db::D) where {
        T<:AbstractFloat,D<:SIRGrad.TangentBatch{<:Any,<:AbstractFloat}}
    return (a + b, SIRGrad.TangentBatch(map(+, da.vals, db.vals)))
end
function _reduce_pair(r::_Reduction, op, a, da, b, db)
    y, dy = SIRGrad.forward_call(r.config, op, r.dop, (a, b), (da, db))
    return (y, _direction(r.config, y, dy))
end

for (G, Args, KwArgs) in _Signatures
    @eval function SIRGrad.forward_rule(config::SIRGradConfig, g::$G, xs::$Args, dxs::Tuple)
        return _pushforward(
            g, config, _call(g, xs), xs, full_tangents(config, xs, dxs), nothing)
    end
    @eval function SIRGrad.forward_rule(
            config::SIRGradConfig, g::typeof(Core.kwcall), xs::$KwArgs, dxs::Tuple)
        c = _call(g, xs)
        ds = full_tangents(config, xs, dxs)
        dinit = ds[1] === nothing || !_has_init(c.kw) ? nothing :
                from_directions(config, map(d -> d.init, directions(config, ds[1])))
        return _pushforward(c.g, config, c, c.args, ds[3:end], dinit)
    end
end

end
