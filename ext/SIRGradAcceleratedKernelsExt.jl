module SIRGradAcceleratedKernelsExt
import SIRGrad as SG
import AcceleratedKernels as AK
import KernelAbstractions as KA
import KernelInterface as KI
using SIRGrad: ReverseConfig, SIRGradConfig, AbstractGPUArray

const Vec = AbstractGPUArray{<:Union{Float32,Float64},1}
const Ind = AbstractGPUArray{<:Integer,1}
const Ranks = AbstractVector{<:Integer}

# AK still plans the operation. Only launches and device copies need a tape.
struct Recording{B,C} <: KA.Backend
    base::B
    cfg::C
    shadows::IdDict{Any,Any}
    launches::Vector{Any}
end
struct ForwardRecording{B,C} <: KA.Backend
    base::B
    cfg::C
    tangents::IdDict{Any,Any}
    last_dst::Base.RefValue{Any}
end
const WrappedBackend = Union{Recording,ForwardRecording}
KA.allocate(b::WrappedBackend, T::Type, dims::Tuple) = KA.allocate(b.base, T, dims)
AK.tuning(h, b::WrappedBackend, T) = AK.tuning(h, b.base, T)
KI.sub_group_sizes(b::WrappedBackend) = KI.sub_group_sizes(b.base)
KI.supports_linear_subgroups(b::WrappedBackend) = KI.supports_linear_subgroups(b.base)
KI.supports_shuffle(b::WrappedBackend, ::Type{T}) where {T} = KI.supports_shuffle(b.base, T)
KA.supports_atomics(b::WrappedBackend) = KA.supports_atomics(b.base)

function KA.construct(b::Recording, s::KA._Size, r::KA._Size, f; kwargs...)
    kernel = KA.construct(b.base, s, r, f; kwargs...)
    return function (xs...; kw...)
        args = (values(kw), kernel, xs...)
        sh = (nothing, nothing, map(x -> shadow(b, x), xs)...)
        all(isnothing, sh) && return kernel(xs...; kw...)
        record!(b, Core.kwcall, args, sh)
        return nothing
    end
end
shadow(b, x) = get(b.shadows, x, nothing)
function shadow(b, x::Function)
    haskey(b.shadows, x) && return b.shadows[x]
    SG.is_inactive_type(typeof(x)) && return nothing
    d = SG._zero_field(x, b.shadows)
    return SG.classify_type(typeof(x)) == SG.ACT_MIXED ? Ref(d) : d
end
function shadow(b, x::AbstractArray)
    SG.is_inactive_type(typeof(x)) && return nothing
    get!(b.shadows, x) do
        x isa SubArray ? view(shadow(b, parent(x)), parentindices(x)...) :
        fill!(similar(x), SG._zero_bits(eltype(x)))
    end
end
function AK.copyto_on!(dst::AbstractGPUArray, src::AbstractGPUArray, b::Recording)
    return record!(b, copyto!, (dst, src), (shadow(b, dst), shadow(b, src)))
end
function record!(b, f, args, sh)
    c = SG._reverse_config(false, fill(false, length(args)), f === copyto!, b.cfg.ad)
    y, _, tape = SG.augmented_rule(c, f, args, sh)
    push!(b.launches, (c, f, tape, args, sh))
    return y
end

function KA.construct(b::ForwardRecording, s::KA._Size, r::KA._Size, f; kwargs...)
    kernel = KA.construct(b.base, s, r, f; kwargs...)
    return function (xs...; kw...)
        dxs = map(x -> tangent(b, x), xs)
        all(isnothing, dxs) && return kernel(xs...; kw...)
        if length(xs) == 10 && xs[6] isa AK.Unfinished && length(xs[2]) == 1
            b.last_dst[] = dxs[2]
        end
        SG.forward_rule(b.cfg, Core.kwcall, (values(kw), KA.launch_tuple, kernel, xs),
            (nothing, nothing, nothing, dxs))
        return nothing
    end
end
tangent(b::ForwardRecording, x) = get(b.tangents, x, nothing)
function tangent(b::ForwardRecording, x::Function)
    haskey(b.tangents, x) && return b.tangents[x]
    SG.is_inactive_type(typeof(x)) && return nothing
    ds = ntuple(i -> tangent(b, getfield(x, i)), fieldcount(typeof(x)))
    all(isnothing, ds)::Bool && return nothing
    return SG.from_directions(b.cfg,
        ntuple(b.cfg.width) do k
            SG.StructTangent{typeof(x)}(
                map(d -> d === nothing ? nothing : SG.directions(b.cfg, d)[k], ds))
        end)
end
function tangent(b::ForwardRecording, x::AbstractArray)
    SG.is_inactive_type(typeof(x)) && return nothing
    get!(b.tangents, x) do
        if x isa SubArray
            dp = tangent(b, parent(x))
            dp === nothing && return nothing
            SG.from_directions(
                b.cfg, map(d -> view(d, parentindices(x)...), SG.directions(b.cfg, dp)))
        else
            SG.from_directions(b.cfg,
                ntuple(_ -> fill!(similar(x), SG._zero_bits(eltype(x))), b.cfg.width))
        end
    end
end
function AK.copyto_on!(dst::AbstractGPUArray, src::AbstractGPUArray, b::ForwardRecording)
    copyto!(dst, src)
    ddst, dsrc = tangent(b, dst), tangent(b, src)
    ddst === nothing && return dst
    for (dd, ds) in zip(SG.directions(b.cfg, ddst), SG.directions(b.cfg, dsrc))
        ds === nothing ? fill!(dd, zero(eltype(dd))) : copyto!(dd, ds)
    end
    return dst
end

const Decision = Union{typeof(AK.writes_packed),typeof(AK.allocates_on_backend),
    typeof(AK.mapreduce_setup)}
const SetupKw = Tuple{NamedTuple,typeof(AK.mapreduce_setup),Vararg}
SG.is_opaque(::Decision, ::Type{<:Tuple}) = true
SG.is_opaque(::typeof(Core.kwcall), ::Type{<:SetupKw}) = true
function SG.reverse_rule(::ReverseConfig, ::Decision, dy, saved, args::Tuple, sh::Tuple)
    map(_ -> nothing, args)
end
function SG.reverse_rule(
        ::ReverseConfig, ::typeof(Core.kwcall), dy, saved, args::SetupKw, sh::Tuple)
    map(_ -> nothing, args)
end
SG.forward_rule(::SIRGradConfig, f::Decision, args::Tuple, ::Tuple) = (f(args...), nothing)
function SG.forward_rule(::SIRGradConfig, ::typeof(Core.kwcall), args::SetupKw, ::Tuple)
    return (Core.kwcall(args...), nothing)
end
const Predicate = Union{typeof(AK.count),typeof(AK.any),typeof(AK.all),typeof(AK.findall)}
const Scalar = Union{typeof(AK.sum),typeof(AK.prod),typeof(AK.minimum),typeof(AK.maximum),
    typeof(AK.mapreduce),typeof(AK.reduce)}
# An index collection has no device of its own. Its mapper may carry the active arrays.
const IndexSource = Union{AbstractRange{<:Integer},CartesianIndices,LinearIndices}
const DimPos = Tuple{Any,Any,AbstractGPUArray,Union{AbstractGPUArray,IndexSource}}
const BackendMap = Tuple{NamedTuple{(:backend,),<:Tuple{KA.Backend}},
    typeof(AK.mapreduce),Any,Any,Union{IndexSource,Vec}}

# Index Cartesian domains directly. Reshaping them for a linear view can introduce
# 128-bit multiply-high operations that are unavailable on some devices.
struct FlatIndices{N,R<:CartesianIndices{N}} <: AbstractVector{CartesianIndex{N}}
    indices::R
end
Base.IndexStyle(::Type{<:FlatIndices}) = IndexLinear()
Base.size(r::FlatIndices) = (length(r.indices),)
Base.@propagate_inbounds Base.getindex(r::FlatIndices, i::Int) = r.indices[i]

function _seed_kw_rev!(arrays::IdDict{Any,Any}, kw::NamedTuple, dkw)
    for k in keys(kw)
        v = getfield(kw, k)
        if v isa AbstractGPUArray
            arrays[v] = dkw === nothing ? nothing : getfield(dkw, k)
        end
    end
    return arrays
end
function _seed_kw_fwd!(cfg::SIRGradConfig, arrays::IdDict{Any,Any}, kw::NamedTuple, dkw)
    dkw === nothing && return arrays
    dkws = SG.directions(cfg, dkw)
    for k in keys(kw)
        v = getfield(kw, k)
        ds = map(d -> d === nothing ? nothing : getfield(d, k), dkws)
        all(isnothing, ds)::Bool && continue
        if v isa AbstractGPUArray
            arrays[v] = SG.from_directions(cfg, ds)
        else
            throw(ArgumentError("Active scalar keyword arguments in AK operations are unsupported"))
        end
    end
    return arrays
end

function record_operation(cfg, f, args, sh, dest)
    op_f = f === Core.kwcall ? args[2] : f
    has_items = f === Core.kwcall && op_f === AK.findall && haskey(args[1], :items)
    if (op_f isa Predicate && !has_items) || op_f === AK.sortperm || op_f === AK.sortperm!
        saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
        return f(args...), nothing, (nothing, saved)
    end
    explicit = f === Core.kwcall && args isa BackendMap
    if f === Core.kwcall && !explicit && SG.by_value(cfg, 1)
        throw(ArgumentError("Active scalar keyword arguments in AK operations are unsupported"))
    end
    mapper = op_f === AK.mapreduce || op_f === AK.mapreducedim! ?
             (f === Core.kwcall ? 3 : 1) : 0
    arrays = IdDict{Any,Any}()
    f === Core.kwcall && !explicit && _seed_kw_rev!(arrays, args[1], sh[1])
    for (i, (a, d)) in enumerate(zip(args, sh))
        if i == mapper
            # Reuse the caller's shadow, including shared arrays captured by the mapper.
            if SG.by_value(cfg, i) || !(d === nothing || d isa typeof(a))
                throw(ArgumentError("AK.mapreduce does not support active scalar captures"))
            end
            arrays[a] = d
        elseif a isa AbstractGPUArray
            arrays[a] = d
        elseif !(f === Core.kwcall && i == 1) && (SG.by_value(cfg, i) || d !== nothing)
            throw(ArgumentError("Active non-array arguments are unsupported by this AK adapter"))
        end
    end
    backend = explicit ? args[1].backend :
              AK.get_backend(first(a for a in keys(arrays) if a isa AbstractGPUArray))
    AK.runs_threads(backend) && throw(ArgumentError("Expected an AK device backend"))
    b = Recording(backend, cfg, arrays, Any[])
    saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
    if explicit
        src = args[5]
        linear = src isa CartesianIndices && ndims(src) > 1 ? FlatIndices(src) : src
        y = AK.mapreduce(args[3], args[4], linear; backend = b)
    elseif op_f === AK.sort
        src = f === Core.kwcall ? args[3] : args[1]
        kw = f === Core.kwcall ? args[1] : (;)
        y = similar(src)
        AK.copyto_on!(y, src, b)
        AK.sort!(y; kw..., backend = b)
    elseif f === Core.kwcall
        y = args[2](args[3:end]...; args[1]..., backend = b)
    else
        y = f(args...; backend = b)
    end
    return y, shadow(b, y), (b, saved)
end
function back(f, dy, (b, saved), args, dest)
    if b !== nothing
        if f isa Scalar || (f === Core.kwcall && args isa BackendMap)
            # The scalar comes from the final pass's one-element destination.
            isempty(b.launches) && throw(ArgumentError("AK reduced on the host"))
            _, _, _, xs, ds = last(b.launches)
            length(xs) == 12 && xs[8] isa AK.Unfinished && length(xs[4]) == 1 ||
                throw(ArgumentError("Unexpected AK reduction finish"))
            T = eltype(ds[4])
            fill!(ds[4], T <: AK.Optional ? T(dy, false) : dy)
        end
        for (c, g, tape, xs, ds) in Iterators.reverse(b.launches)
            SG.reverse_rule(c, g, nothing, tape, xs, ds)
        end
    end
    saved === nothing || copyto!(args[dest], saved)
    return map(_ -> nothing, args)
end

function _scalar_tangent(cfg::SIRGradConfig, dst)
    dst === nothing && throw(ArgumentError("AK reduced on the host"))
    return SG.from_directions(cfg,
        map(d -> begin
                v = Array(d)[]
                v isa AK.Optional ? v.value : v
            end, SG.directions(cfg, dst)))
end
function forward_operation(cfg::SIRGradConfig, f, args, dargs)
    op_f = f === Core.kwcall ? args[2] : f
    has_items = f === Core.kwcall && op_f === AK.findall && haskey(args[1], :items)
    if (op_f isa Predicate && !has_items) || op_f === AK.sortperm || op_f === AK.sortperm!
        return f(args...), nothing
    end
    explicit = f === Core.kwcall && args isa BackendMap
    mapper = op_f === AK.mapreduce || op_f === AK.mapreducedim! ?
             (f === Core.kwcall ? 3 : 1) : 0
    arrays = IdDict{Any,Any}()
    f === Core.kwcall && !explicit && _seed_kw_fwd!(cfg, arrays, args[1], dargs[1])
    for (i, (a, d)) in enumerate(zip(args, dargs))
        if i == mapper || a isa AbstractGPUArray
            arrays[a] = d
        elseif !(f === Core.kwcall && i == 1) && d !== nothing
            throw(ArgumentError("Active non-array arguments are unsupported by this AK adapter"))
        end
    end
    backend = explicit ? args[1].backend :
              AK.get_backend(first(a for a in keys(arrays) if a isa AbstractGPUArray))
    AK.runs_threads(backend) && throw(ArgumentError("Expected an AK device backend"))
    b = ForwardRecording(backend, cfg, arrays, Ref{Any}(nothing))
    if explicit
        src = args[5]
        linear = src isa CartesianIndices && ndims(src) > 1 ? FlatIndices(src) : src
        y = AK.mapreduce(args[3], args[4], linear; backend = b)
    elseif op_f === AK.sort
        src = f === Core.kwcall ? args[3] : args[1]
        kw = f === Core.kwcall ? args[1] : (;)
        y = similar(src)
        AK.copyto_on!(y, src, b)
        AK.sort!(y; kw..., backend = b)
    elseif f === Core.kwcall
        y = args[2](args[3:end]...; args[1]..., backend = b)
    else
        y = f(args...; backend = b)
    end
    if f isa Scalar || explicit
        return y, _scalar_tangent(cfg, b.last_dst[])
    end
    return y, tangent(b, y)
end

# Positional-only entries (reductions with kwargs go through `AK.mapreduce_run` below).
for (F, A, i) in (
    (Union{typeof(AK.sum),typeof(AK.prod),typeof(AK.minimum),typeof(AK.maximum)},
        Tuple{Vec}, 0),
    (typeof(AK.reduce), Tuple{Any,Vec}, 0),
    (typeof(AK.mapreduce), Tuple{Any,Any,Vec}, 0),
    (typeof(Core.kwcall), BackendMap, 0))
    @eval begin
        SG.is_opaque(::$F, ::Type{<:$A}) = true
        SG.modifies(::$F, ::Type{<:$A}) = $(i == 0 ? () : (i,))
        SG.augmented_rule(c::ReverseConfig, f::$F, args::$A, sh::Tuple) = record_operation(
            c, f, args, sh, $i)
        SG.reverse_rule(::ReverseConfig, f::$F, dy, tape, args::$A, sh::Tuple) = back(
            f, dy, tape, args, $i)
        SG.forward_rule(c::SIRGradConfig, f::$F, args::$A, dargs::Tuple) = forward_operation(
            c, f, args, dargs)
    end
end

# Operations registered both positionally and with any `NamedTuple` of keyword arguments.
for (F, A, i) in (
    (Predicate, Tuple{Any,AbstractGPUArray}, 0),
    (typeof(AK.findall), Tuple{AbstractGPUArray{Bool}}, 0),
    (Union{typeof(AK.cumsum),typeof(AK.cumprod),typeof(AK.sort),typeof(AK.sortperm)},
        Tuple{AbstractGPUArray}, 0),
    (typeof(AK.sort!), Tuple{AbstractGPUArray}, 1),
    (typeof(AK.sortperm!), Tuple{AbstractGPUArray{<:Integer},AbstractGPUArray}, 1),
    (typeof(AK.select), Tuple{Vec,Ranks}, 0),
    (typeof(AK.select!), Tuple{Vec,Vec,Ranks}, 1),
    (typeof(AK.accumulate), Tuple{Any,AbstractGPUArray}, 0),
    (typeof(AK.accumulate!), Tuple{Any,AbstractGPUArray,AbstractGPUArray}, 2),
    (typeof(AK.mapreducedim!), DimPos, 3))
    KwA = Tuple{NamedTuple,F,A.parameters...}
    kwi = i == 0 ? 0 : i + 2
    @eval begin
        SG.is_opaque(::$F, ::Type{<:$A}) = true
        SG.modifies(::$F, ::Type{<:$A}) = $(i == 0 ? () : (i,))
        SG.augmented_rule(c::ReverseConfig, f::$F, args::$A, sh::Tuple) = record_operation(
            c, f, args, sh, $i)
        SG.reverse_rule(::ReverseConfig, f::$F, dy, tape, args::$A, sh::Tuple) = back(
            f, dy, tape, args, $i)
        SG.forward_rule(c::SIRGradConfig, f::$F, args::$A, dargs::Tuple) = forward_operation(
            c, f, args, dargs)
        SG.is_opaque(::typeof(Core.kwcall), ::Type{<:$KwA}) = true
        SG.modifies(::typeof(Core.kwcall), ::Type{<:$KwA}) = $(kwi == 0 ? () : (kwi,))
        SG.augmented_rule(
        c::ReverseConfig, f::typeof(Core.kwcall), args::$KwA, sh::Tuple) = record_operation(
            c, f, args, sh, $kwi)
        SG.reverse_rule(
        ::ReverseConfig, f::typeof(Core.kwcall), dy, tape, args::$KwA, sh::Tuple) = back(
            f, dy, tape, args, $kwi)
        SG.forward_rule(
        c::SIRGradConfig, f::typeof(Core.kwcall), args::$KwA, dargs::Tuple) = forward_operation(
            c, f, args, dargs)
    end
end

# AK's device plan is already resolved here, including when dims is dynamic.
const DeviceSetup = NamedTuple{N,<:Tuple{AK.Plan{B,AK.BlockReduce,S},Vararg}} where {N,B,S}
const RunArgs = Tuple{Any,Any,
    Union{AbstractGPUArray,IndexSource,Base.Broadcast.Broadcasted},
    DeviceSetup,Any,NamedTuple}
const Run = typeof(AK.mapreduce_run)
SG.is_opaque(::Run, ::Type{<:RunArgs}) = true
SG.is_inactive_type(::Type{AK.BlockReduce}) = true

struct _BCMap{F,G,A<:Tuple} <: Function
    f::F
    g::G
    args::A
end
SG.Adapt.@adapt_structure _BCMap
Base.@propagate_inbounds _bc_elem(a::AbstractArray, i::Int) = a[length(a) == 1 ? 1 : i]
Base.@propagate_inbounds _bc_elem(a::AbstractArray, i::CartesianIndex) = a[Base.Broadcast.newindex(
    a, i)]
Base.@propagate_inbounds _bc_elem(a, i) = a
Base.@propagate_inbounds (m::_BCMap)(i) = m.f(m.g(map(a -> _bc_elem(a, i), m.args)...))

function _bc_index(bc::Base.Broadcast.Broadcasted, dim::Bool)
    return ndims(bc) == 1 ? Base.OneTo(length(bc)) :
           (dim ? LinearIndices(axes(bc)) : FlatIndices(CartesianIndices(axes(bc))))
end
function _bc_rev_shadow(m::_BCMap, f, sh1, src, sh3)
    dleaves = sh3 === nothing ? nothing : SG._flatten_bc_shadows(sh3, src)
    sh1 === nothing && (dleaves === nothing || all(isnothing, dleaves)::Bool) &&
        return nothing
    ds = dleaves === nothing ? map(_ -> nothing, m.args) : dleaves
    leaf_sh = map(
        (a, d) -> d === nothing ?
                  (a isa AbstractGPUArray ?
                   fill!(similar(a), SG._zero_bits(eltype(a))) : a) : d,
        m.args, ds)
    return _BCMap(sh1 === nothing ? f : sh1, m.g, leaf_sh)
end
_bc_leaf_args(::Nothing) = nothing
_bc_leaf_args(d::SG.StructTangent) = d.fields[3]
_bc_leaf_args(d::Base.Broadcast.Broadcasted) = d.args
_bc_leaf_args(d::SG._BCShadow) = d.args
_fwd_bc_leaves(::Nothing, ::Tuple{}) = ()
_fwd_bc_leaves(::Tuple{}, ::Tuple{}) = ()
function _fwd_bc_leaves(::Nothing, args::Tuple)
    a = args[1]
    head = a isa Base.Broadcast.Broadcasted ? _fwd_bc_leaves(nothing, a.args) : (nothing,)
    return (head..., _fwd_bc_leaves(nothing, Base.tail(args))...)
end
function _fwd_bc_leaves(ds::Tuple, args::Tuple)
    a, d = args[1], ds[1]
    head = a isa Base.Broadcast.Broadcasted ? _fwd_bc_leaves(_bc_leaf_args(d), a.args) :
           (d,)
    return (head..., _fwd_bc_leaves(Base.tail(ds), Base.tail(args))...)
end
function _bc_fwd_tangent(c::SIRGradConfig, m::_BCMap, d1, src, d3)
    d1 === nothing && d3 === nothing && return nothing
    d1s = SG.directions(c, d1)
    leaves = _fwd_bc_leaves(_bc_leaf_args(d3), src.args)
    leaf_dirs = map(d -> SG.directions(c, d), leaves)
    return SG.from_directions(c,
        ntuple(c.width) do k
            SG.StructTangent{typeof(m)}((d1s[k], nothing, map(ld -> ld[k], leaf_dirs)))
        end)
end

# Optional has a trailing flag. Atomic additions skip it but must include it in the stride.
function SG._is_summable(::Type{AK.Optional{T,F}}) where {T,F}
    S = SG._part_type(T)
    return F <: Integer && S !== nothing && sizeof(AK.Optional{T,F}) % sizeof(S) == 0
end
@inline function SG.atomic_add!(a::SG.KernelArray{AK.Optional{T,F}}, x, i::Int) where {T,F}
    parts = SG._parts(x)
    isempty(parts) && return nothing
    S = typeof(parts[1])
    stride = sizeof(AK.Optional{T,F}) ÷ sizeof(S)
    return SG._add_parts!(reinterpret(S, a.data), parts, (i - 1) * stride)
end

function _seed_fields!(seen::IdDict{Any,Any}, x, dx)
    dx === nothing && return seen
    seen[x] = dx
    x isa AbstractGPUArray && return seen
    T = typeof(x)
    dx isa T || return seen
    for i in 1:fieldcount(T)
        _seed_fields!(seen, getfield(x, i), getfield(dx, i))
    end
    return seen
end

finish(op, init, partial) = AK.finish(op, init, nothing, 0, partial)
function SG.augmented_rule(c::ReverseConfig, ::Run, args::RunArgs, sh::Tuple)
    f, op, src, s, init, bufs = args
    dim = haskey(s, :rdims)
    dim && SG.by_value(c, 5) && throw(ArgumentError("Active init with dims is unsupported"))
    Base.issingletontype(typeof(op)) && !SG.by_value(c, 1) &&
        (sh[1] === nothing || sh[1] isa typeof(f)) ||
        throw(ArgumentError("Expected a stateless operator and no active scalar captures"))
    p = s.plan
    if src isa Base.Broadcast.Broadcasted
        bc = Base.Broadcast.flatten(src)
        m = _BCMap(f, bc.f, bc.args)
        dm = _bc_rev_shadow(m, f, sh[1], src, sh[3])
        idx = _bc_index(bc, dim)
        seen = _seed_fields!(IdDict{Any,Any}(), m, dm)
        b = Recording(p.backend, c, seen, Any[])
        plan = AK.Plan(b, p.alg, p.sizes)
        y = AK.mapreduce_run(m, op, idx, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    else
        seen = _seed_fields!(IdDict{Any,Any}(src => sh[3]), f, sh[1])
        b = Recording(p.backend, c, seen, Any[])
        plan = AK.Plan(b, p.alg, p.sizes)
        y = AK.mapreduce_run(f, op, src, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    end
    dim && return y, shadow(b, y), (b, nothing)
    isempty(b.launches) && throw(ArgumentError("AK reduced on the host"))
    _, _, _, xs, ds = last(b.launches)
    length(xs) == 12 && xs[8] isa AK.Unfinished && length(xs[4]) == 1 ||
        throw(ArgumentError("Unexpected AK reduction finish"))
    # Differentiate the host finish separately so init participates exactly once.
    inputs = (op, init, y)
    activity = SG.is_inactive_type(typeof(init)) ? SG.ACT_CONST : SG.ACT_ACTIVE
    call = SG.called_plan(
        c, finish, inputs, (SG.ACT_CONST, SG.ACT_CONST, activity, SG.ACT_ACTIVE))
    rec = SG.record_call(nothing, call, finish, (inputs,), ((nothing, nothing, nothing),))
    return rec.ys[1], nothing, (b, (ds[4], call, rec))
end
function SG.reverse_rule(c::ReverseConfig, f::Run, dy, (b, host), args::RunArgs, sh::Tuple)
    di = nothing
    if host !== nothing
        dst, call, rec = host
        _, di, dp = only(SG.replay_call(nothing, call, finish, rec, (dy,)))
        T = eltype(dst)
        fill!(dst, T <: AK.Optional ? T(dp, false) : dp)
    end
    back(f, dy, (b, nothing), args, 0)
    return (nothing, nothing, nothing, nothing, SG.by_value(c, 5) ? di : nothing, nothing)
end
function SG.forward_rule(c::SIRGradConfig, ::Run, args::RunArgs, dargs::Tuple)
    f, op, src, s, init, bufs = args
    dim = haskey(s, :rdims)
    dim && dargs[5] !== nothing &&
        throw(ArgumentError("Active init with dims is unsupported"))
    p = s.plan
    if src isa Base.Broadcast.Broadcasted
        bc = Base.Broadcast.flatten(src)
        m = _BCMap(f, bc.f, bc.args)
        dm = _bc_fwd_tangent(c, m, dargs[1], src, dargs[3])
        idx = _bc_index(bc, dim)
        b = ForwardRecording(p.backend, c, IdDict{Any,Any}(m => dm), Ref{Any}(nothing))
        plan = AK.Plan(b, p.alg, p.sizes)
        y = AK.mapreduce_run(m, op, idx, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    else
        b = ForwardRecording(
            p.backend, c, IdDict{Any,Any}(f => dargs[1], src => dargs[3]), Ref{Any}(nothing))
        plan = AK.Plan(b, p.alg, p.sizes)
        y = AK.mapreduce_run(f, op, src, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    end
    dim && return y, tangent(b, y)
    dp = _scalar_tangent(c, b.last_dst[])
    return SG.forward_call(c, finish, nothing, (op, init, y), (nothing, dargs[5], dp))
end
end
