module SIRGradAcceleratedKernelsExt
import SIRGrad as SG
import AcceleratedKernels as AK
import KernelAbstractions as KA
import KernelInterface as KI
using SIRGrad: ReverseConfig, SIRGradConfig, AbstractGPUArray

const Vec = AbstractGPUArray{<:Union{Float32,Float64},1}
const Ranks = AbstractVector{<:Integer}

# Some kernels of AK read several numbers at once, from an address. In a kernel that is differentiated, this address is an array and a
# position: the device still reads them with the `vload` of AK, and the reverse pass adds to the same elements.
struct Address{A<:SG.KernelArray}
    array::A
    position::Int
end
@inline Base.pointer(a::SG.KernelArray, i::Integer) = Address(a, i % Int)
@inline AK.vload(w::Val, p::Address) = SG.load_packed(p.array, w, p.position)
@inline SG.load_packed(a::SG.KernelArray, w::Val, i::Int) = AK.vload(w, pointer(a.data, i))
const Packed = Tuple{SG.KernelArray,Val,Int}
function SG.augmented_rule(::ReverseConfig, f::typeof(SG.load_packed), xs::Packed, ::Tuple)
    return f(xs...), nothing, nothing
end
@inline function SG.reverse_rule(::ReverseConfig, ::typeof(SG.load_packed), dy, _,
        (_, _, i)::Packed, (da, _, _)::Tuple)
    da === nothing || dy === nothing ||
        ntuple(k -> SG.atomic_add!(da, dy[k].value, i + k - 1), Val(length(dy)))
    return (nothing, nothing, nothing)
end
@inline function SG.forward_rule(f::typeof(SG.load_packed), (a, w, i)::Packed, dxs::Tuple)
    return f(a, w, i), dxs[1] === nothing ? nothing : f(dxs[1], w, i)
end
# The values are read once, whatever the number of directions
@inline function SG.forward_rule(
        ::Val{B}, f::typeof(SG.load_packed), (a, w, i)::Packed, dxs::Tuple) where {B}
    y = f(a, w, i)
    dxs[1] === nothing && return y, nothing
    return y, SG.TangentBatch(ntuple(b -> f(dxs[1].vals[b], w, i), Val(B)))
end

#=============================================================================
 Plan-only backend and differentiable trace of AK kernel steps

 AK's host planner allocates temporary GPU buffers and constructs a short
 sequence of KernelAbstractions launches (and copies). Recording those steps
 into concrete `_AKLaunch` / `_AKCopy` nodes separates AK's host planning
 (and its `IdDict` buffer-identity wiring) from kernel execution:
 - Forward mode executes each step through `KA.launch_tuple` / `copyto!`,
   closing `F, FF, FFF, ...` via the closed KA launch rules.
 - Reverse mode executes each step through `augmented_rule` / `reverse_rule`
   on `Core.kwcall` (storing `KernelKept`s), closing `R, FR, FFR, FFFR, ...`
   via the closed kernel tape rules.
=============================================================================#

struct _AKLaunch{KW<:NamedTuple,K<:KA.Kernel,XS<:Tuple}
    kw::KW
    kernel::K
    xs::XS
end
struct _AKCopy{D,S}
    dst::D
    src::S
end
struct _AKShadowLaunch{SH<:Tuple}
    sh::SH
end
struct _AKShadowCopy{D,S}
    ddst::D
    dsrc::S
end
struct _AKTrace{O,D}
    steps::Vector{Any}
    out::O
    last_dst::D
end
struct _AKShadowTrace{O,D}
    steps::Vector{Any}
    out::O
    last_dst::D
end
# Integer-only metadata describing where the active mapper/broadcast appears in each step
struct _AKRevMeta
    active_flags::Vector{Vector{Bool}}
    mapper_paths::Vector{Vector{Tuple{Int,Tuple{Vararg{Int}}}}}
    has_mapper::Bool
    is_scalar::Bool
end
SG.EnzymeCore.EnzymeRules.inactive_type(::Type{_AKRevMeta}) = true

struct _PlanBackend{B} <: KA.Backend
    base::B
    steps::Vector{Any}
    last_dst::Base.RefValue{Any}
    eager_inactive::Bool
    input_arrays::Base.IdSet{Any}
end
function _PlanBackend(base, eager_inactive::Bool = false,
        input_arrays::Base.IdSet{Any} = Base.IdSet{Any}())
    return _PlanBackend(base, Any[], Ref{Any}(nothing), eager_inactive, input_arrays)
end
function _collect_input_arrays!(set::Base.IdSet{Any}, x)
    if x isa AbstractGPUArray
        push!(set, x)
        return set
    end
    _is_leaf(x) && return set
    if x isa Tuple || x isa NamedTuple
        for v in values(x)
            _collect_input_arrays!(set, v)
        end
        return set
    end
    if x isa AbstractArray
        p = parent(x)
        p === x || _collect_input_arrays!(set, p)
        return set
    end
    for i in 1:nfields(x)
        isdefined(x, i) && _collect_input_arrays!(set, getfield(x, i))
    end
    return set
end
function KA.allocate(b::_PlanBackend, ::Type{T}, dims::Tuple) where {T}
    KA.allocate(b.base, T, dims)
end
AK.tuning(h, b::_PlanBackend, T) = AK.tuning(h, b.base, T)
# KernelInterface 0.4 gives one width, and has no choice of it
@static if isdefined(KI, :sub_group_sizes)
    KI.sub_group_sizes(b::_PlanBackend) = KI.sub_group_sizes(b.base)
else
    KI.sub_group_size(b::_PlanBackend) = KI.sub_group_size(b.base)
end
KI.supports_linear_subgroups(b::_PlanBackend) = KI.supports_linear_subgroups(b.base)
KI.supports_shuffle(b::_PlanBackend, ::Type{T}) where {T} = KI.supports_shuffle(b.base, T)
KA.supports_atomics(b::_PlanBackend) = KA.supports_atomics(b.base)
# `copyto!` would copy without the tape: the copies of AK have to be kernels, as the rest
AK.copies_by_kernel(::_PlanBackend, src) = true

function KA.construct(b::_PlanBackend, s::KA._Size, r::KA._Size, f; kwargs...)
    kernel = KA.construct(b.base, s, r, f; kwargs...)
    return function (xs...; kw...)
        if b.eager_inactive &&
           all(
            a -> !(a isa AbstractGPUArray) || SG.is_inactive_type(eltype(a)) ||
                     a in b.input_arrays,
            xs)::Bool
            KA.launch_tuple(kernel, xs; kw...)
            return nothing
        end
        if length(xs) == 10 && xs[6] isa AK.Unfinished && length(xs[2]) == 1
            b.last_dst[] = xs[2]
        end
        push!(b.steps, _AKLaunch(values(kw), kernel, xs))
        return nothing
    end
end
function AK.copyto_on!(dst::AbstractGPUArray, src::AbstractGPUArray, b::_PlanBackend)
    push!(b.steps, _AKCopy(dst, src))
    return dst
end

# Scalar readback and seeding on the 1-element reduction destination
function _ak_read_scalar(dst)
    dst === nothing && throw(ArgumentError("AK reduced on the host"))
    v = Array(dst)[]
    return v isa AK.Optional ? v.value : v
end
function _ak_seed_dst!(dst, dy)
    dst === nothing && throw(ArgumentError("AK reduced on the host"))
    T = eltype(dst)
    fill!(dst, T <: AK.Optional ? T(dy, false) : dy)
    return nothing
end

const Decision = Union{typeof(AK.writes_packed),typeof(AK.allocates_on_backend),
    typeof(AK.mapreduce_setup)}
const SetupKw = Tuple{NamedTuple,typeof(AK.mapreduce_setup),Vararg}
SG.is_opaque(::Decision, ::Type{<:Tuple}) = true
SG.is_opaque(::typeof(Core.kwcall), ::Type{<:SetupKw}) = true
SG.is_opaque(::typeof(AK.scratch_buffers), ::Type{<:Tuple}) = true
_ak_zero_bufs(a::AbstractGPUArray) = _ak_zero_gpu(a)
_ak_zero_bufs(nt::NamedTuple) = map(_ak_zero_bufs, nt)
_ak_zero_bufs(x) = x
function SG.augmented_rule(::ReverseConfig, ::typeof(AK.scratch_buffers), args::Tuple,
        ::Tuple)
    y = AK.scratch_buffers(args...)
    return (y, _ak_zero_bufs(y), nothing)
end
function SG.reverse_rule(::ReverseConfig, ::typeof(AK.scratch_buffers), dy, saved,
        args::Tuple, ::Tuple)
    return map(_ -> nothing, args)
end
function SG.forward_rule(::typeof(AK.scratch_buffers), args::Tuple, ::Tuple)
    y = AK.scratch_buffers(args...)
    return (y, _ak_zero_bufs(y))
end
function SG.forward_rule(::Val{B}, ::typeof(AK.scratch_buffers), args::Tuple,
        ::Tuple) where {B}
    y = AK.scratch_buffers(args...)
    return (y, SG.TangentBatch(ntuple(_ -> _ak_zero_bufs(y), Val(B))))
end
function SG.reverse_rule(::ReverseConfig, ::Decision, dy, saved, args::Tuple, sh::Tuple)
    map(_ -> nothing, args)
end
function SG.reverse_rule(
        ::ReverseConfig, ::typeof(Core.kwcall), dy, saved, args::SetupKw, sh::Tuple)
    map(_ -> nothing, args)
end
SG.forward_rule(f::Decision, args::Tuple, ::Tuple) = (f(args...), nothing)
SG.forward_rule(::Val, f::Decision, args::Tuple, ::Tuple) = (f(args...), nothing)
function SG.forward_rule(::typeof(Core.kwcall), args::SetupKw, ::Tuple)
    (Core.kwcall(args...), nothing)
end
function SG.forward_rule(::Val, ::typeof(Core.kwcall), args::SetupKw, ::Tuple)
    return (Core.kwcall(args...), nothing)
end

const Predicate = Union{typeof(AK.count),typeof(AK.any),typeof(AK.all),typeof(AK.findall)}
const Scalar = Union{typeof(AK.sum),typeof(AK.prod),typeof(AK.minimum),typeof(AK.maximum),
    typeof(AK.mapreduce),typeof(AK.reduce)}
# An index collection has no device of its own. Its mapper may carry the active arrays.
const IndexSource = Union{AbstractRange{<:Integer},CartesianIndices,LinearIndices}
const DimPos = Tuple{Any,Any,AbstractGPUArray,
    Union{AbstractArray,Base.Broadcast.Broadcasted}}
const BackendMap = Tuple{NamedTuple{(:backend,),<:Tuple{KA.Backend}},
    typeof(AK.mapreduce),Any,Any,Union{IndexSource,Vec}}

# Index Cartesian domains directly. Reshaping them for a linear view can introduce
# 128-bit multiply-high operations that are unavailable on some devices.
struct FlatIndices{N,R<:CartesianIndices{N}} <: AbstractArray{CartesianIndex{N},N}
    indices::R
end
Base.IndexStyle(::Type{<:FlatIndices}) = IndexLinear()
Base.size(r::FlatIndices) = size(r.indices)
Base.@propagate_inbounds Base.getindex(r::FlatIndices, i::Int) = r.indices[i]

# Broadcast mapper wrapper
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

# By row and column: an argument of a broadcast may be smaller than it, and a linear index would read outside of it
function _bc_index(bc)
    ndims(bc) == 1 ? Base.OneTo(length(bc)) :
    FlatIndices(CartesianIndices(axes(bc)))
end
function _bc_map(f, src::Base.Broadcast.Broadcasted)
    bc = Base.Broadcast.flatten(src)
    return _BCMap(f, bc.f, bc.args)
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

#=============================================================================
 Helper utilities for seeding, mapping traces, and collecting mapper paths
=============================================================================#

function _ak_zero_gpu(a::AbstractGPUArray{E}) where {E}
    SG.is_inactive_type(E) ? a :
    fill!(similar(a), SG._zero_bits(E))
end
SG.zero_component(x::AbstractGPUArray{AK.Optional{T,F}}) where {T,F} = _ak_zero_gpu(x)
_is_leaf(x) = x isa Union{AbstractGPUArray,Number} || SG.is_inactive_type(typeof(x))

function _is_inactive_op(f, args, op_f)
    has_items = f === Core.kwcall && op_f === AK.findall && haskey(args[1], :items)
    return (op_f isa Predicate && !has_items) || op_f === AK.sortperm ||
           op_f === AK.sortperm!
end
function _mapper_index(f, op_f)
    op_f === AK.mapreduce || op_f === AK.mapreducedim! ?
    (f === Core.kwcall ? 3 : 1) : 0
end
function _source_index(f, op_f, args)
    op_f === AK.mapreducedim! || return 0
    i = f === Core.kwcall ? 6 : 4
    return args[i] isa Base.Broadcast.Broadcasted ? i : 0
end
function _find_gpu_backend(x)
    x isa AbstractGPUArray && return AK.get_backend(x)
    _is_leaf(x) && return nothing
    if x isa Tuple || x isa NamedTuple
        for v in values(x)
            b = _find_gpu_backend(v)
            b === nothing || return b
        end
        return nothing
    end
    if x isa AbstractArray
        p = parent(x)
        return p === x ? nothing : _find_gpu_backend(p)
    end
    for i in 1:nfields(x)
        isdefined(x, i) || continue
        b = _find_gpu_backend(getfield(x, i))
        b === nothing || return b
    end
    return nothing
end
function _device_backend(explicit::Bool, args)
    backend = if explicit
        args[1].backend
    else
        b = _find_gpu_backend(args)
        b === nothing && throw(ArgumentError("Expected an AK device backend"))
        b
    end
    AK.runs_threads(backend) && throw(ArgumentError("Expected an AK device backend"))
    return backend
end

# Plan a scalar reduction without executing AK's host readback (`@allowscalar(last_dst[1])`):
# passing `dst = @view(partials[end:end])` and `init = AK.Unfinished()` records the exact same
# device pass(es) and returns `dst` immediately without any GPU->CPU synchronization.
function _plan_scalar_mapreduce(f, op, src, s, bufs, b::_PlanBackend)
    A = AK.unval(s.A)
    alg = s.plan.alg
    AK.with_flag_layout(s.seed, bufs, AK.reduce_tuning, b, A) do seed, bufs
        partials = get(bufs, :partials, nothing)
        if alg isa AK.BlockReduce && partials !== nothing && !isempty(partials) &&
           length(src) > 1 && length(src) >= alg.switch_below
            dst = @view partials[end:end]
            b.last_dst[] = dst
            AK.mapreduce_1d_gpu(
                f, op, src, b;
                init = AK.Unfinished(), seed,
                block_size = alg.block_size, items_per_thread = alg.items_per_thread,
                max_blocks = AK.tuning(AK.reduce_tuning, b, A).target_blocks,
                partials, switch_below = alg.switch_below,
                commutative = s.commutative, dst)
            return nothing
        end
        AK.mapreduce_whole(f, op, src, b, alg, A; init = AK.NoInit(), seed,
            empty = s.empty, partials, commutative = s.commutative)
        return nothing
    end
    return nothing
end
function _plan_scalar_op(mapf, op, src, empty_fn, b::_PlanBackend)
    src1 = AK.one_based(src)
    s = AK.mapreduce_setup(mapf, op, src1, b, AK.NoInit(), nothing, nothing, :, AK.Auto();
        empty = empty_fn)
    bufs = AK.scratch_buffers(s.plan, nothing, src1)
    return _plan_scalar_mapreduce(mapf, op, AK.kernel_source(src1, b), s, bufs, b)
end
function _run_ak(f, args, op_f, explicit::Bool, b::_PlanBackend)
    if explicit
        src = args[5]
        linear = src isa CartesianIndices && ndims(src) > 1 ? FlatIndices(src) : src
        return _plan_scalar_op(args[3], args[4], linear, nothing, b)
    elseif f === AK.sum
        return _plan_scalar_op(identity, Base.add_sum, args[1], zero, b)
    elseif f === AK.prod
        return _plan_scalar_op(identity, Base.mul_prod, args[1], one, b)
    elseif f === AK.minimum
        return _plan_scalar_op(identity, min, args[1], nothing, b)
    elseif f === AK.maximum
        return _plan_scalar_op(identity, max, args[1], nothing, b)
    elseif f === AK.reduce
        return _plan_scalar_op(identity, args[1], args[2], nothing, b)
    elseif f === AK.mapreduce
        return _plan_scalar_op(args[1], args[2], args[3], nothing, b)
    elseif op_f === AK.sort
        src = f === Core.kwcall ? args[3] : args[1]
        kw = f === Core.kwcall ? args[1] : (;)
        y = similar(src)
        AK.copyto_on!(y, src, b)
        AK.sort!(y; kw..., backend = b)
        return y
    elseif f === Core.kwcall
        return args[2](args[3:end]...; args[1]..., backend = b)
    else
        return f(args...; backend = b)
    end
end

# Forward-mode deep mapper: maps any value in a trace to a value of the EXACT same type
# carrying the seeded input tangents and freshly allocated zero temp GPU arrays.
function _map_fwd_value(x::T, mapping::IdDict{Any,Any}) where {T}
    haskey(mapping, x) && return mapping[x]::T
    SG.is_inactive_type(T) && return x
    if x isa AbstractGPUArray
        dx = _ak_zero_gpu(x)
        mapping[x] = dx
        return dx::T
    elseif x isa Number
        return zero(x)::T
    elseif x isa Tuple
        return map(v -> _map_fwd_value(v, mapping), x)::T
    elseif x isa NamedTuple
        return NamedTuple{keys(x)}(map(v -> _map_fwd_value(v, mapping), values(x)))::T
    end
    return _rebuild_fwd_struct(x, mapping)::T
end
@generated function _rebuild_fwd_struct(x::T, mapping::IdDict{Any,Any}) where {T}
    isstructtype(T) || return :(x)
    n = fieldcount(T)
    n == 0 && return :(x)
    args = [:(_map_fwd_value(getfield(x, $i), mapping)) for i in 1:n]
    return Expr(:new, T, args...)
end
function _map_fwd_step(s::_AKLaunch, mapping::IdDict{Any,Any})
    return _AKLaunch(s.kw, s.kernel, _map_fwd_value(s.xs, mapping))
end
function _map_fwd_step(s::_AKCopy, mapping::IdDict{Any,Any})
    return _AKCopy(_map_fwd_value(s.dst, mapping), _map_fwd_value(s.src, mapping))
end
function _map_fwd_trace(trace::_AKTrace{O,D}, mapping::IdDict{Any,Any}) where {O,D}
    dsteps = Any[_map_fwd_step(s, mapping) for s in trace.steps]
    dout = trace.out === nothing ? nothing : _map_fwd_value(trace.out, mapping)
    dlast = trace.last_dst === nothing ? nothing : _map_fwd_value(trace.last_dst, mapping)
    return _AKTrace{O,D}(dsteps, dout, dlast)
end

SG.zero_component(s::_AKLaunch) = _map_fwd_step(s, IdDict{Any,Any}())
SG.zero_component(s::_AKCopy) = _map_fwd_step(s, IdDict{Any,Any}())
SG.zero_component(t::_AKTrace) = _map_fwd_trace(t, IdDict{Any,Any}())
SG._zero_shared(t::_AKTrace, ::IdDict{Any,Any}) = SG.zero_component(t)
function SG.zero_component(s::_AKShadowLaunch)
    return _AKShadowLaunch(_map_fwd_value(s.sh, IdDict{Any,Any}()))
end
function SG.zero_component(s::_AKShadowCopy)
    return _AKShadowCopy(
        s.ddst === nothing ? nothing : _ak_zero_gpu(s.ddst),
        s.dsrc === nothing ? nothing : _ak_zero_gpu(s.dsrc))
end
function SG.zero_component(t::_AKShadowTrace{O,D}) where {O,D}
    mapping = IdDict{Any,Any}()
    dsteps = Any[s isa _AKShadowLaunch ?
                 _AKShadowLaunch(_map_fwd_value(s.sh, mapping)) :
                 _AKShadowCopy(
                     s.ddst === nothing ? nothing : _map_fwd_value(s.ddst, mapping),
                     s.dsrc === nothing ? nothing : _map_fwd_value(s.dsrc, mapping))
                 for s in t.steps]
    dout = t.out === nothing ? nothing : _map_fwd_value(t.out, mapping)
    dlast = t.last_dst === nothing ? nothing : _map_fwd_value(t.last_dst, mapping)
    return _AKShadowTrace{O,D}(dsteps, dout, dlast)
end
SG._zero_shared(t::_AKShadowTrace, ::IdDict{Any,Any}) = SG.zero_component(t)

# Seed `mapping` from an input array and its tangent/shadow (walking wrapper parents)
function _seed_array!(mapping::IdDict{Any,Any}, x::AbstractArray, dx)
    mapping[x] = dx
    x isa AbstractGPUArray && return nothing
    p = parent(x)
    p === x && return nothing
    return _seed_array!(mapping, p, dx === nothing ? nothing : parent(dx))
end
# Never insert `Number` or pure-bits scalar values into `seen::IdDict{Any,Any}`:
# egal scalars (e.g. captured `a = 2.0` and `init = 2.0`) would collide in `IdDict`!
function _seed_fields!(seen::IdDict{Any,Any}, x, dx, top::Bool = true)
    dx === nothing && return seen
    if x isa AbstractGPUArray
        seen[x] = dx
        return seen
    end
    x isa Number && return seen
    T = typeof(x)
    (top || !isbitstype(T)) && (seen[x] = dx)
    dx isa Union{T,Tuple,NamedTuple} || return seen
    for i in 1:fieldcount(T)
        _seed_fields!(seen, getfield(x, i), getfield(dx, i), false)
    end
    return seen
end

function _bc_fwd_component(m::_BCMap, d1, src, d3)
    f_t = SG.to_component(m.f, d1)
    if d3 === nothing
        return _BCMap(f_t, SG.zero_component(m.g), map(SG.zero_component, m.args))
    end
    d = Base.Broadcast.flatten(SG.to_component(src, d3))
    return _BCMap(f_t, SG.to_component(m.g, d.f), map(SG.to_component, m.args, d.args))
end
SG.is_opaque(::typeof(_bc_fwd_component), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_bc_fwd_component), xs::Tuple, dxs::Tuple)
    m, d1, src, d3 = xs
    y = _bc_fwd_component(m, d1, src, d3)
    dxs[2] === nothing && dxs[4] === nothing && return y, nothing
    return y, _bc_fwd_component(m, dxs[2], src, dxs[4])
end
function SG.forward_rule(w::Val{B}, ::typeof(_bc_fwd_component), xs::Tuple,
        dxs::Tuple) where {B}
    m, d1, src, d3 = xs
    y = _bc_fwd_component(m, d1, src, d3)
    dxs[2] === nothing && dxs[4] === nothing && return y, nothing
    return y,
    SG.TangentBatch(ntuple(
        b -> _bc_fwd_component(
            m, _lane_val(w, d1, dxs[2], b), src, _lane_val(w, d3, dxs[4], b)),
        Val(B)))
end

function _seed_fwd_mapping!(mapping::IdDict{Any,Any}, f, args, dargs, m_override,
        explicit::Bool, mapper::Int, source::Int)
    if f === Core.kwcall && !explicit && dargs[1] !== nothing
        kw, dkw = args[1], SG.to_component(args[1], dargs[1])
        for k in keys(kw)
            v, dv = getfield(kw, k), getfield(dkw, k)
            if v isa AbstractGPUArray
                mapping[v] = dv
            elseif !SG.is_inactive_type(typeof(v)) && !SG._is_zero_tangent(dv)
                throw(ArgumentError("Active scalar keyword arguments in AK operations are unsupported"))
            end
        end
    end
    if source != 0 && m_override !== nothing
        dm = _bc_fwd_component(m_override, dargs[mapper], args[source], dargs[source])
        mapping[m_override] = dm
        _seed_fields!(mapping, m_override, dm)
    end
    for (i, (a, d)) in enumerate(zip(args, dargs))
        source != 0 && i in (mapper, source) && continue
        if i == mapper
            da = SG.to_component(a, d)
            mapping[a] = da
            _seed_fields!(mapping, a, da)
        elseif a isa AbstractArray && !(a isa IndexSource)
            da = d === nothing ? _map_fwd_value(a, IdDict{Any,Any}()) :
                 SG.to_component(a, d)
            _seed_array!(mapping, a, da)
        elseif !(f === Core.kwcall && i == 1) && d !== nothing &&
               !SG.is_inactive_type(typeof(a)) && !SG._is_zero_tangent(d)
            throw(ArgumentError("Active non-array arguments are unsupported by this AK adapter"))
        end
    end
    return mapping
end

# Extract lane `b` from a batch tangent (supporting `Nothing`, `TangentBatch`, and lazy `StructTangent`)
@inline _lane_val(::SIRGradConfig, x, ::Nothing, ::Int) = nothing
@inline function _lane_val(cfg::SIRGradConfig, x, dx, b::Int)
    return SG.directions(cfg, SG.full_tangent(cfg, x, dx))[b]
end
@inline _lane_val(::Val, x, ::Nothing, ::Int) = nothing
@inline function _lane_val(w::Val{B}, x, dx, b::Int) where {B}
    return SG.to_tangent_batch(w, x, dx).vals[b]
end
@inline function _lane_tuple(cfg::SIRGradConfig, args::Tuple, dargs::Tuple, b::Int)
    return map((x, d) -> _lane_val(cfg, x, d, b), args, dargs)
end

#=============================================================================
 Self-closing higher-order AK tower (`F^n` and `F^n R`)

 All AK operations and `AK.mapreduce_run` execute their recorded `_AKLaunch`
 steps through KA's `_gpu_fwd_launch` / `_gpu_aug_tree` / `_gpu_rev_tree`,
 keeping every host `ForwardADPlan` concretely typed (`open == []`,
 `untyped == []`) and reaching a strict rule fixed point across all orders.
=============================================================================#

_ka_ext() = Base.get_extension(SG, :SIRGradKernelAbstractionsExt)

function _ak_prepare_inputs(f, args, source::Int, mapper::Int)
    source == 0 && return args, nothing
    m = _bc_map(args[mapper], args[source])
    inputs = Base.setindex(Base.setindex(args, m, mapper), _bc_index(args[source]), source)
    return inputs, m
end

function _ak_plan_op(f, args::Tuple)
    op_f = f === Core.kwcall ? args[2] : f
    explicit = f === Core.kwcall && args isa BackendMap
    mapper, source = _mapper_index(f, op_f), _source_index(f, op_f, args)
    inputs, m = _ak_prepare_inputs(f, args, source, mapper)
    eager = op_f === AK.findall
    in_set = eager ? _collect_input_arrays!(Base.IdSet{Any}(), inputs) : Base.IdSet{Any}()
    b = _PlanBackend(_device_backend(explicit, args), eager, in_set)
    y = _run_ak(f, inputs, op_f, explicit, b)
    is_scalar = f isa Scalar || explicit
    return _AKTrace(b.steps, is_scalar ? nothing : y, b.last_dst[]), m
end

function _ak_tangent_op(trace::_AKTrace, m, f, args::Tuple, dargs)
    dargs === nothing && return SG.zero_component(trace)
    op_f = f === Core.kwcall ? args[2] : f
    explicit = f === Core.kwcall && args isa BackendMap
    mapper, source = _mapper_index(f, op_f), _source_index(f, op_f, args)
    mapping = IdDict{Any,Any}()
    _seed_fwd_mapping!(mapping, f, args, dargs, m, explicit, mapper, source)
    return _map_fwd_trace(trace, mapping)
end

function _ak_exec_fwd_tree(base_cfg::SIRGradConfig, trace_tree)
    steps0 = SG._tree_primal(trace_tree).steps
    ka = _ka_ext()
    for i in eachindex(steps0)
        s0 = steps0[i]
        if s0 isa _AKLaunch
            launch_tree = SG._map_dual_tree(trace_tree) do tr, _
                st = tr.steps[i]
                (st.kernel.f, st.xs)
            end
            SG._gpu_fwd_launch(
                ka._KALauncher(s0.kernel, s0.kw),
                SG._dual_to_launch_tree(base_cfg, launch_tree))
        else
            SG._foreach_dual_tree(trace_tree) do tr
                st = tr.steps[i]
                copyto!(st.dst, st.src)
            end
        end
    end
    return nothing
end

# Concrete return-type helpers for AK operations
@inline _ak_op_val_type(f::Union{typeof(AK.sum),typeof(AK.prod),typeof(AK.minimum),
typeof(AK.maximum)}, args::Tuple{Vec}, ::Val{0}) = eltype(args[1])
@inline _ak_op_val_type(f, args::Tuple, ::Val{0}) = Base.promote_op(f, map(typeof, args)...)
@inline _ak_op_val_type(f, args::Tuple, ::Val{D}) where {D} = typeof(args[D])
@inline _ak_op_ret(f, args::Tuple, d::Val) = SG._RetType{_ak_op_val_type(f, args, d)}()

@inline function _ak_is_scalar_op(f, args::Tuple)
    return f isa Scalar || (f === Core.kwcall && args isa BackendMap)
end
@inline function _ak_op_aug_ret(f, args::Tuple, sh::Tuple, d::Val{D}) where {D}
    Y = _ak_op_val_type(f, args, d)
    op_f = f === Core.kwcall ? args[2] : f
    if _ak_is_scalar_op(f, args) || _is_inactive_op(f, args, op_f)
        return SG._RetType{Tuple{Y,Nothing,SG.KernelKept}}()
    elseif D != 0
        return SG._RetType{Tuple{Y,typeof(sh[D]),SG.KernelKept}}()
    else
        return SG._RetType{Tuple{Y,Y,SG.KernelKept}}()
    end
end

@inline function _ak_op_grads_ret(
        c::ReverseConfig, f, args::NTuple{N,Any}, sh::Tuple) where {N}
    op_f = f === Core.kwcall ? args[2] : f
    if _is_inactive_op(f, args, op_f)
        sample = ntuple(_ -> nothing, Val(N))
        return SG._RetType{typeof(sample)}()
    end
    mapper = _mapper_index(f, op_f)
    source = _source_index(f, op_f, args)
    sample = ntuple(Val(N)) do k
        if k == mapper
            (SG.by_value(c, k) || sh[k] isa Ref) ? SG._rgrad_part(args[k], nothing) :
            nothing
        elseif k == source
            (sh[k] isa SG._BCShadow) ? nothing :
            ((sh[k] !== nothing || SG.by_value(c, k)) &&
             SG.classify_type(typeof(args[k])) in (SG.ACT_MIXED, SG.ACT_ACTIVE)) ?
            SG._rgrad_part(args[k], nothing) : nothing
        else
            nothing
        end
    end
    return SG._RetType{typeof(sample)}()
end

# Self-closing forward tower for registered AK ops
function _ak_fwd_op_run(f, tree, ::SG._RetType{R})::R where {R}
    args0 = SG._tree_primal(tree)
    op_f = f === Core.kwcall ? args0[2] : f
    if _is_inactive_op(f, args0, op_f)
        y0 = f(args0...)
        res_tree = SG._map_dual_tree((_, is_p) -> is_p ? y0 : SG.zero_component(y0), tree)
        return SG._unpack_result(res_tree)::R
    end
    trace0, m = _ak_plan_op(f, args0)
    trace_tree = SG._map_dual_tree(tree) do a, is_p
        is_p ? trace0 : _ak_tangent_op(trace0, m, f, args0, a)
    end
    _ak_exec_fwd_tree(SIRGradConfig(forward = true), trace_tree)
    is_scalar = _ak_is_scalar_op(f, args0)
    res_tree = SG._map_dual_tree(trace_tree) do tr, _
        is_scalar ? _ak_read_scalar(tr.last_dst) : tr.out
    end
    return SG._unpack_result(res_tree)::R
end
SG.is_opaque(::typeof(_ak_fwd_op_run), ::Type{<:Tuple}) = true
SG.modifies(::typeof(_ak_fwd_op_run)) = (2,)
@inline function SG.forward_rule(
        ::typeof(_ak_fwd_op_run), xs::Tuple{Any,Any,Any}, dxs::Tuple)
    f, tree, ret = xs
    return _ak_fwd_op_run(
        f, SG._dual_node(Val(1), tree, SG._norm_tan(Val(1), tree, dxs[2])),
        SG._dual_ret(Val(1), ret))
end
@inline function SG.forward_rule(
        w::Val{B}, ::typeof(_ak_fwd_op_run), xs::Tuple{Any,Any,Any},
        dxs::Tuple) where {B}
    f, tree, ret = xs
    return _ak_fwd_op_run(
        f, SG._dual_node(w, tree, SG._norm_tan(w, tree, dxs[2])), SG._dual_ret(w, ret))
end

#=============================================================================
 Reverse-mode shadow trace, mapper path extraction, and closed replay
=============================================================================#

function _seed_kw_rev!(arrays::IdDict{Any,Any}, kw::NamedTuple, dkw)
    for k in keys(kw)
        v = getfield(kw, k)
        if v isa AbstractGPUArray
            arrays[v] = dkw === nothing ? nothing : getfield(dkw, k)
        end
    end
    return arrays
end
function _seed_function!(shadows::IdDict{Any,Any}, f, df, value::Bool)
    if value || df === nothing
        shadows[f] = nothing
    elseif df isa Ref
        _seed_fields!(shadows, f, df[])
        shadows[f] = df
    else
        _seed_fields!(shadows, f, df)
    end
    return nothing
end
function _bc_function_shadow(g, src, sh3)
    SG.is_inactive_type(typeof(g)) && return g
    seen = IdDict{Any,Any}()
    _seed_bc_functions!(seen, src, sh3)
    return SG._zero_field(g, seen)
end
function _seed_bc_functions!(seen, bc::Base.Broadcast.Broadcasted, sh)
    hasproperty(sh, :f) && _seed_fields!(seen, bc.f, sh.f)
    args = SG._bc_shadow_args(sh)
    args === nothing ||
        foreach((a, d) -> _seed_bc_functions!(seen, a, d), bc.args, args)
    return nothing
end
_seed_bc_functions!(seen, a, d) = nothing
function _bc_rev_shadow(m::_BCMap, f, sh1, src, sh3, active::Bool)
    active || return nothing
    dleaves = sh3 === nothing ? nothing : SG._flatten_bc_shadows(sh3, src)
    ds = dleaves === nothing ? map(_ -> nothing, m.args) : dleaves
    leaf_sh = map(
        (a, d) -> d === nothing || a isa Number ?
                  (a isa AbstractArray ?
                   fill!(similar(a), SG._zero_bits(eltype(a))) : a) : d,
        m.args, ds)
    return _BCMap(sh1 === nothing ? f : sh1 isa Ref ? sh1[] : sh1,
        _bc_function_shadow(m.g, src, sh3), leaf_sh)
end

function _map_rev_value(x, shadows::IdDict{Any,Any})
    haskey(shadows, x) && return shadows[x]
    act = SG.classify_type(typeof(x))
    act in (SG.ACT_CONST, SG.ACT_ACTIVE) && return nothing
    x isa AbstractGPUArray && return (shadows[x] = _ak_zero_gpu(x))
    d = SG._zero_field(x, shadows)
    return act == SG.ACT_MIXED ? Ref(d) : d
end

# Find all paths (arg_idx, (field_idx...)) where `target` sits inside `xs::Tuple`
function _find_target_paths!(out::Vector{Tuple{Int,Tuple{Vararg{Int}}}}, x, target,
        arg_idx::Int, path::Tuple{Vararg{Int}})
    if x === target
        push!(out, (arg_idx, path))
        return nothing
    end
    _is_leaf(x) && return nothing
    for i in 1:nfields(x)
        isdefined(x, i) || continue
        _find_target_paths!(out, getfield(x, i), target, arg_idx, (path..., i))
    end
    return nothing
end
function _has_target(x, target)
    x === target && return true
    _is_leaf(x) && return false
    return any(i -> isdefined(x, i) && _has_target(getfield(x, i), target), 1:nfields(x))
end

function _build_shadow_trace(trace::_AKTrace, shadows::IdDict{Any,Any}, target,
        track_target::Bool, is_scalar::Bool)
    n = length(trace.steps)
    sh_steps = Vector{Any}(undef, n)
    active_flags = Vector{Vector{Bool}}(undef, n)
    mapper_paths = Vector{Vector{Tuple{Int,Tuple{Vararg{Int}}}}}(undef, n)
    for i in 1:n
        s = trace.steps[i]
        if s isa _AKLaunch
            sh_xs = map(x -> _map_rev_value(x, shadows), s.xs)
            flags = Bool[false, false,
                map((x, d) -> d === nothing && track_target && _has_target(x, target),
                    s.xs, sh_xs)...]
            paths = Tuple{Int,Tuple{Vararg{Int}}}[]
            if track_target
                for k in eachindex(s.xs)
                    _find_target_paths!(paths, s.xs[k], target, k + 2, ())
                end
            end
            sh_steps[i] = _AKShadowLaunch(sh_xs)
            active_flags[i] = flags
            mapper_paths[i] = paths
        else
            sc = s::_AKCopy
            sh_steps[i] = _AKShadowCopy(
                _map_rev_value(sc.dst, shadows), _map_rev_value(sc.src, shadows))
            active_flags[i] = Bool[]
            mapper_paths[i] = Tuple{Int,Tuple{Vararg{Int}}}[]
        end
    end
    sh_out = trace.out === nothing ? nothing : _map_rev_value(trace.out, shadows)
    sh_last = trace.last_dst === nothing ? nothing : _map_rev_value(trace.last_dst, shadows)
    meta = _AKRevMeta(active_flags, mapper_paths, track_target, is_scalar)
    return _AKShadowTrace(sh_steps, sh_out, sh_last), meta
end

function _ak_shadow_op(cfg::ReverseConfig, trace::_AKTrace, m, f, args::Tuple, sh)
    sh === nothing && return SG.zero_component(_ak_shadow_op(cfg, trace, m, f, args,
        map(_ -> nothing, args))[1]),
    nothing
    op_f = f === Core.kwcall ? args[2] : f
    explicit = f === Core.kwcall && args isa BackendMap
    if f === Core.kwcall && !explicit && SG.by_value(cfg, 1)
        throw(ArgumentError("Active scalar keyword arguments in AK operations are unsupported"))
    end
    mapper, source = _mapper_index(f, op_f), _source_index(f, op_f, args)
    shadows = IdDict{Any,Any}()
    f === Core.kwcall && !explicit && _seed_kw_rev!(shadows, args[1], sh[1])
    target = nothing
    track_target = false
    if source != 0 && m !== nothing
        active = SG.by_value(cfg, mapper) || SG.by_value(cfg, source) ||
                 sh[mapper] !== nothing || sh[source] !== nothing
        dm = _bc_rev_shadow(m, args[mapper], sh[mapper], args[source], sh[source], active)
        mixed = SG.classify_type(typeof(m)) == SG.ACT_MIXED
        _seed_function!(shadows, m, dm === nothing || !mixed ? dm : Ref(dm), false)
        target = m
        track_target = active &&
                       (SG.classify_type(typeof(m)) in (SG.ACT_ACTIVE, SG.ACT_MIXED))
    end
    for (i, (a, d)) in enumerate(zip(args, sh))
        source != 0 && i in (mapper, source) && continue
        if i == mapper
            bv = SG.by_value(cfg, i)
            _seed_function!(shadows, a, d, bv)
            target = a
            track_target = bv || d isa Ref
        elseif a isa AbstractArray && !(a isa IndexSource)
            _seed_array!(shadows, a, d)
        elseif !(f === Core.kwcall && i == 1) && (SG.by_value(cfg, i) || d !== nothing)
            throw(ArgumentError("Active non-array arguments are unsupported by this AK adapter"))
        end
    end
    is_scalar = f isa Scalar || explicit
    return _build_shadow_trace(trace, shadows, target, track_target, is_scalar)
end

function _ak_aug_step(cfg::ReverseConfig, s::_AKLaunch, sh::_AKShadowLaunch,
        flags::Vector{Bool})
    if all(isnothing, sh.sh)::Bool && !any(flags)
        KA.launch_tuple(s.kernel, s.xs; s.kw...)
        return SG.KernelKept(nothing)
    end
    c = SG._reverse_config(false, flags, false, cfg.ad)
    _, _, kept = SG.augmented_rule(
        c, Core.kwcall, (s.kw, s.kernel, s.xs...), (nothing, nothing, sh.sh...))
    return kept::SG.KernelKept
end
function _ak_aug_step(::ReverseConfig, s::_AKCopy, ::_AKShadowCopy, ::Vector{Bool})
    copyto!(s.dst, s.src)
    return SG.KernelKept(nothing)
end

function _follow_path(g, path::Tuple{Vararg{Int}})
    v = g
    for idx in path
        v === nothing && return nothing
        v = getfield(v, idx)
    end
    return v
end

function _ak_rev_step(cfg::ReverseConfig, kept::SG.KernelKept, s::_AKLaunch,
        sh::_AKShadowLaunch, flags::Vector{Bool}, paths::Vector{Tuple{
            Int,Tuple{Vararg{Int}}}})
    if all(isnothing, sh.sh)::Bool && !any(flags)
        return nothing
    end
    c = SG._reverse_config(false, flags, false, cfg.ad)
    grads = SG.reverse_rule(
        c, Core.kwcall, nothing, kept, (s.kw, s.kernel, s.xs...),
        (nothing, nothing, sh.sh...))
    acc = nothing
    for (arg_idx, path) in paths
        g = _follow_path(grads[arg_idx], path)
        g === nothing || (acc = SG.add_cotangent(acc, g))
    end
    return acc
end
function _ak_rev_step(::ReverseConfig, ::SG.KernelKept, ::_AKCopy, sh::_AKShadowCopy,
        ::Vector{Bool}, ::Vector{Tuple{Int,Tuple{Vararg{Int}}}})
    if sh.ddst !== nothing && sh.dsrc !== nothing
        SG.accumulate_tangent!(sh.dsrc, sh.ddst)
        fill!(sh.ddst, SG._zero_bits(eltype(sh.ddst)))
    end
    return nothing
end

function _ak_run_aug_steps(cfg::ReverseConfig, steps::Vector{Any}, sh_steps::Vector{Any},
        meta::_AKRevMeta)
    n = length(steps)
    kepts = Vector{SG.KernelKept}(undef, n)
    for i in 1:n
        kepts[i] = _ak_aug_step(cfg, steps[i], sh_steps[i], meta.active_flags[i])
    end
    return kepts
end
function _ak_run_rev_steps(cfg::ReverseConfig, kepts::Vector{SG.KernelKept},
        steps::Vector{Any}, sh_steps::Vector{Any}, meta::_AKRevMeta)
    acc = nothing
    for i in length(steps):-1:1
        g = _ak_rev_step(
            cfg, kepts[i], steps[i], sh_steps[i], meta.active_flags[i], meta.mapper_paths[i])
        g === nothing || (acc = SG.add_cotangent(acc, g))
    end
    return acc
end

# Execute AK augmented/reverse steps across a `_DualNode` tree via KA's closed kernel tower.
function _ak_exec_aug_tree(cfg::ReverseConfig, trace_tree, sh_tree, meta::_AKRevMeta)
    steps0 = SG._tree_primal(trace_tree).steps
    sh_steps0 = SG._tree_primal(sh_tree).steps
    n = length(steps0)
    ka_op = _ka_ext()._KERNEL_OP
    kepts_tree = SG._map_dual_tree((_, _) -> Vector{SG.KernelKept}(undef, n), trace_tree)
    for i in 1:n
        s0 = steps0[i]
        flags = meta.active_flags[i]
        if s0 isa _AKLaunch
            if all(isnothing, sh_steps0[i].sh)::Bool && !any(flags)
                KA.launch_tuple(s0.kernel, s0.xs; s0.kw...)
                SG._foreach_dual_tree(ks -> (ks[i] = SG.KernelKept(nothing)), kepts_tree)
            else
                c_step = SG._reverse_config(false, flags, false, cfg.ad)
                arg_tree = SG._zip_dual_tree(trace_tree, sh_tree) do tr, sht
                    st, shst = tr.steps[i], sht.steps[i]
                    ((s0.kw, st.kernel, st.xs...), (nothing, nothing, shst.sh...))
                end
                kept_i_tree = SG._gpu_aug_tree(ka_op, c_step, arg_tree)
                SG._zip_dual_tree((ks, k) -> (ks[i] = k; nothing), kepts_tree, kept_i_tree)
            end
        else
            SG._foreach_dual_tree(trace_tree) do tr
                st = tr.steps[i]
                copyto!(st.dst, st.src)
            end
            SG._foreach_dual_tree(ks -> (ks[i] = SG.KernelKept(nothing)), kepts_tree)
        end
    end
    return kepts_tree
end

function _ak_exec_rev_tree(cfg::ReverseConfig, rec_tree, meta::_AKRevMeta)
    rec0 = SG._tree_primal(rec_tree)
    steps0 = rec0.trace.steps
    sh_steps0 = rec0.sh_trace.steps
    ka_op = _ka_ext()._KERNEL_OP
    acc_tree = SG._map_dual_tree((_, _) -> nothing, rec_tree)
    for i in length(steps0):-1:1
        s0 = steps0[i]
        flags = meta.active_flags[i]
        paths = meta.mapper_paths[i]
        if s0 isa _AKLaunch
            all(isnothing, sh_steps0[i].sh)::Bool && !any(flags) && continue
            c_step = SG._reverse_config(false, flags, false, cfg.ad)
            rev_tree = SG._map_dual_tree(rec_tree) do rec, _
                st, shst = rec.trace.steps[i], rec.sh_trace.steps[i]
                (rec.kepts[i], (s0.kw, st.kernel, st.xs...), (nothing, nothing, shst.sh...))
            end
            grads_i_tree = SG._gpu_rev_tree(ka_op, c_step, rev_tree)
            acc_tree = SG._zip_dual_tree(acc_tree, grads_i_tree) do acc, grads
                for (arg_idx, path) in paths
                    g = _follow_path(grads[arg_idx], path)
                    g === nothing || (acc = SG.add_cotangent(acc, g))
                end
                acc
            end
        else
            SG._foreach_dual_tree(rec_tree) do rec
                shst = rec.sh_trace.steps[i]
                if shst.ddst !== nothing && shst.dsrc !== nothing
                    SG.accumulate_tangent!(shst.dsrc, shst.ddst)
                    fill!(shst.ddst, SG._zero_bits(eltype(shst.ddst)))
                end
            end
        end
    end
    return acc_tree
end

function _source_numbers!(g, src, sh3, value::Bool)
    if sh3 isa SG._BCShadow
        g === nothing && return nothing
        for (d, x) in zip(SG._flatten_bc_shadows(sh3, src), getfield(g, 3))
            d isa Ref && x !== nothing && (d[] = SG.add_cotangent(d[], x))
        end
        return nothing
    end
    (sh3 !== nothing || value) &&
        SG.classify_type(typeof(src)) in (SG.ACT_MIXED, SG.ACT_ACTIVE) || return nothing
    zero = SG._rgrad_part(src, nothing)
    g === nothing && return zero
    any(a -> a isa Base.Broadcast.Broadcasted, src.args) && throw(ArgumentError(
        "SIRGrad cannot give back the derivative of the numbers of nested broadcasts that AcceleratedKernels reduces"))
    return SG.add_cotangent(zero,
        (style = nothing, f = getfield(g, 2), args = getfield(g, 3), axes = nothing))
end
function _numbers_of(value::Bool, g, f, df)
    value || df isa Ref || return nothing
    zero = SG._rgrad_part(f, nothing)
    return SG.add_cotangent(zero, g)::typeof(zero)
end

struct _AKRecord{T<:_AKTrace,ST<:_AKShadowTrace,S,M}
    trace::T
    sh_trace::ST
    meta::_AKRevMeta
    kepts::Vector{SG.KernelKept}
    saved::S
    m::M
end
function SG.zero_component(r::_AKRecord)
    return _AKRecord(SG.zero_component(r.trace), SG.zero_component(r.sh_trace), r.meta,
        SG.KernelKept[SG.KernelKept(nothing) for _ in r.kepts],
        r.saved === nothing ? nothing : SG.zero_component(r.saved),
        r.m === nothing ? nothing : SG.zero_component(r.m))
end

function _ak_replay_record(c::ReverseConfig, f, dy, rec::_AKRecord, args::Tuple, sh::Tuple,
        dest::Int)
    rec.meta.is_scalar && _ak_seed_dst!(rec.sh_trace.last_dst, dy)
    acc = _ak_run_rev_steps(c, rec.kepts, rec.trace.steps, rec.sh_trace.steps, rec.meta)
    rec.saved === nothing || copyto!(args[dest], rec.saved)
    op_f = f === Core.kwcall ? args[2] : f
    mapper = _mapper_index(f, op_f)
    source = rec.m === nothing ? 0 : _source_index(f, op_f, args)
    f_grad = rec.m isa _BCMap ? (acc === nothing ? nothing : getfield(acc, 1)) : acc
    dsrc = source == 0 ? nothing :
           _source_numbers!(acc, args[source], sh[source], SG.by_value(c, source))
    return ntuple(Val(length(args))) do k
        k == mapper ? _numbers_of(SG.by_value(c, k), f_grad, args[k], sh[k]) :
        k == source ? dsrc : nothing
    end
end

function record_operation(cfg::ReverseConfig, f, args::Tuple, sh::Tuple, dest::Int)
    op_f = f === Core.kwcall ? args[2] : f
    if _is_inactive_op(f, args, op_f)
        saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
        return f(args...), nothing, SG._wrap_kept(saved)
    end
    trace, m = _ak_plan_op(f, args)
    sh_trace, meta = _ak_shadow_op(cfg, trace, m, f, args, sh)
    saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
    kepts = _ak_run_aug_steps(cfg, trace.steps, sh_trace.steps, meta)
    y = meta.is_scalar ? _ak_read_scalar(trace.last_dst) : trace.out
    dy = meta.is_scalar ? nothing : sh_trace.out
    rec = _AKRecord(trace, sh_trace, meta, kepts, saved, m)
    return y, dy, SG._wrap_kept(rec)
end

function replay_operation(c::ReverseConfig, f, dy, kept::SG.KernelKept, args::Tuple,
        sh::Tuple, dest::Int)
    rec = SG._unwrap_kept(kept)
    if rec isa _AKRecord
        return _ak_replay_record(c, f, dy, rec, args, sh, dest)
    end
    rec === nothing || copyto!(args[dest], rec)
    return map(_ -> nothing, args)
end

# Self-closing augmented & reverse towers for registered AK ops
function _ak_aug_op_run(f, ::Val{Dest}, cfg::ReverseConfig, tree,
        ::SG._RetType{R})::R where {Dest,R}
    args0, sh0 = SG._tree_primal(tree)
    op_f = f === Core.kwcall ? args0[2] : f
    if _is_inactive_op(f, args0, op_f)
        y0 = f(args0...)
        res_tree = SG._map_dual_tree(tree) do (a, _), is_p
            saved = Dest != 0 && SG.must_restore(cfg) ?
                    (is_p ? copy(a[Dest]) :
                     (a === nothing || a[Dest] === nothing ?
                      SG.zero_component(args0[Dest]) : copy(a[Dest]))) : nothing
            (is_p ? y0 : SG.zero_component(y0), nothing, SG._wrap_kept(saved))
        end
        return SG._unpack_result(res_tree)::R
    end
    trace0, m = _ak_plan_op(f, args0)
    sh_trace0, meta = _ak_shadow_op(cfg, trace0, m, f, args0, sh0)
    trace_tree = SG._map_dual_tree(tree) do (a, _), is_p
        is_p ? trace0 : _ak_tangent_op(trace0, m, f, args0, a)
    end
    sh_tree = SG._map_dual_tree(tree) do (_, s), is_p
        is_p ? sh_trace0 :
        (s === nothing ? SG.zero_component(sh_trace0) :
         _ak_shadow_op(cfg, trace0, m, f, args0, s)[1])
    end
    saved_tree = SG._map_dual_tree(tree) do (a, _), is_p
        Dest != 0 && SG.must_restore(cfg) ?
        (is_p ? copy(a[Dest]) :
         (a === nothing || a[Dest] === nothing ?
          SG.zero_component(args0[Dest]) : copy(a[Dest]))) : nothing
    end
    kepts_tree = _ak_exec_aug_tree(cfg, trace_tree, sh_tree, meta)
    res_tree = SG._zip_dual_tree(
        SG._zip_dual_tree(tuple, trace_tree, sh_tree),
        SG._zip_dual_tree(tuple, kepts_tree, saved_tree)) do (tr, sht), (ks, sv)
        y = meta.is_scalar ? _ak_read_scalar(tr.last_dst) : tr.out
        dy = meta.is_scalar ? nothing : sht.out
        rec = _AKRecord(tr, sht, meta, ks, sv, m)
        (y, dy, SG._wrap_kept(rec))
    end
    return SG._unpack_result(res_tree)::R
end
SG.is_opaque(::typeof(_ak_aug_op_run), ::Type{<:Tuple}) = true
SG.modifies(::typeof(_ak_aug_op_run)) = (4,)
@inline function SG.forward_rule(::typeof(_ak_aug_op_run), xs::Tuple{Any,Any,Any,Any,Any},
        dxs::Tuple)
    f, dest, cfg, tree, ret = xs
    return _ak_aug_op_run(
        f, dest, cfg, SG._dual_node(Val(1), tree, SG._norm_tan(Val(1), tree, dxs[4])),
        SG._dual_ret(Val(1), ret))
end
@inline function SG.forward_rule(w::Val{B}, ::typeof(_ak_aug_op_run),
        xs::Tuple{Any,Any,Any,Any,Any}, dxs::Tuple) where {B}
    f, dest, cfg, tree, ret = xs
    return _ak_aug_op_run(
        f, dest, cfg, SG._dual_node(w, tree, SG._norm_tan(w, tree, dxs[4])),
        SG._dual_ret(w, ret))
end

function _ak_rev_op_run(f, ::Val{Dest}, cfg::ReverseConfig, tree,
        ::SG._RetType{R})::R where {Dest,R}
    dy0, kept0, args0, sh0 = SG._tree_primal(tree)
    rec0 = SG._unwrap_kept(kept0)
    res = if !(rec0 isa _AKRecord)
        if rec0 !== nothing && Dest != 0
            SG._foreach_dual_tree(tree) do (_, k, a, _)
                sv = SG._unwrap_kept(k)
                sv === nothing || a === nothing || a[Dest] === nothing ||
                    copyto!(a[Dest], sv)
            end
        end
        none = map(_ -> nothing, args0)
        SG._unpack_result(SG._map_dual_tree((_, _) -> none, tree))
    else
        rec_tree = SG._map_dual_tree(tree) do (dy, k, _, _), is_p
            rec = is_p ? rec0 : SG._kept_tangent(rec0, k)
            if rec0.meta.is_scalar
                _ak_seed_dst!(rec.sh_trace.last_dst,
                    dy === nothing ? SG.zero_component(dy0) : dy)
            end
            rec
        end
        acc_tree = _ak_exec_rev_tree(cfg, rec_tree, rec0.meta)
        if rec0.saved !== nothing && Dest != 0
            SG._zip_dual_tree(rec_tree, tree) do rec, (_, _, a, _)
                a === nothing || a[Dest] === nothing || copyto!(a[Dest], rec.saved)
                nothing
            end
        end
        op_f = f === Core.kwcall ? args0[2] : f
        mapper = _mapper_index(f, op_f)
        source = rec0.m === nothing ? 0 : _source_index(f, op_f, args0)
        grads_tree = SG._zip_dual_tree(acc_tree, tree) do acc, (_, _, a, s)
            s_eff = s === nothing ? sh0 : s
            f_grad = rec0.m isa _BCMap ? (acc === nothing ? nothing : getfield(acc, 1)) :
                     acc
            dsrc = source == 0 ? nothing :
                   _source_numbers!(
                acc, args0[source], s_eff[source], SG.by_value(cfg, source))
            ntuple(Val(length(args0))) do k
                k == mapper ? _numbers_of(SG.by_value(cfg, k), f_grad, args0[k], s_eff[k]) :
                k == source ? dsrc : nothing
            end
        end
        SG._unpack_result(grads_tree)
    end
    return res::R
end
SG.is_opaque(::typeof(_ak_rev_op_run), ::Type{<:Tuple}) = true
SG.modifies(::typeof(_ak_rev_op_run)) = (4,)
@inline function SG.forward_rule(::typeof(_ak_rev_op_run), xs::Tuple{Any,Any,Any,Any,Any},
        dxs::Tuple)
    f, dest, cfg, tree, ret = xs
    return _ak_rev_op_run(
        f, dest, cfg, SG._dual_node(Val(1), tree, SG._norm_tan(Val(1), tree, dxs[4])),
        SG._dual_ret(Val(1), ret))
end
@inline function SG.forward_rule(w::Val{B}, ::typeof(_ak_rev_op_run),
        xs::Tuple{Any,Any,Any,Any,Any}, dxs::Tuple) where {B}
    f, dest, cfg, tree, ret = xs
    return _ak_rev_op_run(
        f, dest, cfg, SG._dual_node(w, tree, SG._norm_tan(w, tree, dxs[4])),
        SG._dual_ret(w, ret))
end

@inline function _ak_fwd_kw(
        config::SIRGradConfig, f, args::Tuple, dargs::Tuple, ::Val{I}) where {I}
    if config.width == 1
        tree = SG._dual_node(Val(1), args, SG._norm_tan_tuple(Val(1), args, dargs))
        return _ak_fwd_op_run(f, tree, SG._dual_ret(Val(1), _ak_op_ret(f, args, Val(I))))
    end
    w = Val(config.width)
    tree = SG._dual_node(w, args, SG._norm_tan_tuple(w, args, dargs))
    return _ak_fwd_op_run(f, tree, SG._dual_ret(w, _ak_op_ret(f, args, Val(I))))
end

function _register_ak(F, A, i::Int)
    fwd_defs = if F === typeof(Core.kwcall)
        quote
            @inline function SG.forward_rule(
                    config::SIRGradConfig, f::$F, args::$A, dargs::Tuple)
                return _ak_fwd_kw(config, f, args, dargs, Val($i))
            end
        end
    else
        quote
            @inline function SG.forward_rule(f::$F, args::$A, dargs::Tuple)
                tree = SG._dual_node(Val(1), args, SG._norm_tan_tuple(Val(1), args, dargs))
                return _ak_fwd_op_run(
                    f, tree, SG._dual_ret(Val(1), _ak_op_ret(f, args, Val($i))))
            end
            @inline function SG.forward_rule(
                    w::Val{B}, f::$F, args::$A, dargs::Tuple) where {B}
                tree = SG._dual_node(w, args, SG._norm_tan_tuple(w, args, dargs))
                return _ak_fwd_op_run(
                    f, tree, SG._dual_ret(w, _ak_op_ret(f, args, Val($i))))
            end
        end
    end
    @eval begin
        SG.is_opaque(::$F, ::Type{<:$A}) = true
        SG.modifies(::$F, ::Type{<:$A}) = $(i == 0 ? () : (i,))
        function SG.augmented_rule(c::ReverseConfig, f::$F, args::$A, sh::Tuple)
            ret = _ak_op_aug_ret(f, args, sh, Val($i))
            return _typed_record_op(c, f, args, sh, $i, ret)
        end
        function SG.reverse_rule(c::ReverseConfig, f::$F, dy, kept::SG.KernelKept,
                args::$A, sh::Tuple)
            ret = _ak_op_grads_ret(c, f, args, sh)
            return _typed_replay_op(c, f, dy, kept, args, sh, $i, ret)
        end
        $fwd_defs
        SG.is_opaque(::typeof(SG.augmented_rule),
        ::Type{<:Tuple{ReverseConfig,$F,$A,Tuple}}) = true
        SG.modifies(::typeof(SG.augmented_rule),
        ::Type{<:Tuple{ReverseConfig,$F,$A,Tuple}}) = (3, 4)
        SG.is_opaque(::typeof(SG.reverse_rule),
        ::Type{<:Tuple{ReverseConfig,$F,Any,SG.KernelKept,$A,Tuple}}) = true
        SG.modifies(::typeof(SG.reverse_rule),
        ::Type{<:Tuple{ReverseConfig,$F,Any,SG.KernelKept,$A,Tuple}}) = (4, 5, 6)
        @inline function SG.forward_rule(::typeof(SG.augmented_rule),
                xs::Tuple{ReverseConfig,$F,$A,Tuple}, dxs::Tuple)
            tree = SG._dual_node(Val(1), (xs[3], xs[4]),
                SG._norm_tan_tuple(Val(1), (xs[3], xs[4]), (dxs[3], dxs[4])))
            return _ak_aug_op_run(xs[2], Val($i), xs[1], tree,
                SG._dual_ret(Val(1), _ak_op_aug_ret(xs[2], xs[3], xs[4], Val($i))))
        end
        @inline function SG.forward_rule(w::Val{B}, ::typeof(SG.augmented_rule),
                xs::Tuple{ReverseConfig,$F,$A,Tuple}, dxs::Tuple) where {B}
            tree = SG._dual_node(w, (xs[3], xs[4]),
                SG._norm_tan_tuple(w, (xs[3], xs[4]), (dxs[3], dxs[4])))
            return _ak_aug_op_run(xs[2], Val($i), xs[1], tree,
                SG._dual_ret(w, _ak_op_aug_ret(xs[2], xs[3], xs[4], Val($i))))
        end
        @inline function SG.forward_rule(::typeof(SG.reverse_rule),
                xs::Tuple{ReverseConfig,$F,Any,SG.KernelKept,$A,Tuple}, dxs::Tuple)
            quad = (xs[3], xs[4], xs[5], xs[6])
            dquad = (dxs[3], dxs[4], dxs[5], dxs[6])
            tree = SG._dual_node(Val(1), quad, SG._norm_tan_tuple(Val(1), quad, dquad))
            return _ak_rev_op_run(xs[2], Val($i), xs[1], tree,
                SG._dual_ret(Val(1), _ak_op_grads_ret(xs[1], xs[2], xs[5], xs[6])))
        end
        @inline function SG.forward_rule(w::Val{B}, ::typeof(SG.reverse_rule),
                xs::Tuple{ReverseConfig,$F,Any,SG.KernelKept,$A,Tuple}, dxs::Tuple) where {B}
            quad = (xs[3], xs[4], xs[5], xs[6])
            dquad = (dxs[3], dxs[4], dxs[5], dxs[6])
            tree = SG._dual_node(w, quad, SG._norm_tan_tuple(w, quad, dquad))
            return _ak_rev_op_run(xs[2], Val($i), xs[1], tree,
                SG._dual_ret(w, _ak_op_grads_ret(xs[1], xs[2], xs[5], xs[6])))
        end
    end
end
function _typed_record_op(c, f, args, sh, i, ::SG._RetType{R}) where {R}
    record_operation(
        c, f, args, sh, i)::R
end
function _typed_replay_op(c, f, dy, kept, args, sh, i, ::SG._RetType{R}) where {R}
    replay_operation(
        c, f, dy, kept, args, sh, i)::R
end

# Positional-only entries (reductions with kwargs go through `AK.mapreduce_run` below).
for (F, A, i) in (
    (Union{typeof(AK.sum),typeof(AK.prod),typeof(AK.minimum),typeof(AK.maximum)},
        Tuple{Vec}, 0),
    (typeof(AK.reduce), Tuple{Any,Vec}, 0),
    (typeof(AK.mapreduce), Tuple{Any,Any,Vec}, 0),
    (typeof(Core.kwcall), BackendMap, 0))
    _register_ak(F, A, i)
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
    _register_ak(F, A, i)
    _register_ak(
        typeof(Core.kwcall), Tuple{NamedTuple,F,A.parameters...}, i == 0 ? 0 : i + 2)
end

#=============================================================================
 `AK.mapreduce_run` (device plan already resolved, including dynamic dims)
=============================================================================#

const DeviceSetup = NamedTuple{N,<:Tuple{AK.Plan{B,AK.BlockReduce,S},Vararg}} where {N,B,S}
const RunArgs = Tuple{Any,Any,
    Union{AbstractArray,Base.Broadcast.Broadcasted},DeviceSetup,Any,NamedTuple}
const Run = typeof(AK.mapreduce_run)
SG.is_opaque(::Run, ::Type{<:RunArgs}) = true
SG.is_inactive_type(::Type{AK.BlockReduce}) = true

finish(op, init, partial) = AK.finish(op, init, nothing, 0, partial)

function _ak_plan_run(f, op, src, s, init, bufs)
    p = s.plan
    dim = haskey(s, :rdims)
    b = _PlanBackend(p.backend)
    plan = AK.Plan(b, p.alg, p.sizes)
    if src isa Base.Broadcast.Broadcasted
        m = _bc_map(f, src)
        x = _bc_index(src)
        if dim
            y = AK.mapreduce_run(m, op, x, (; s..., plan), init, bufs)
            return _AKTrace(b.steps, y, b.last_dst[]), m
        end
        _plan_scalar_mapreduce(m, op, x, (; s..., plan), bufs, b)
        return _AKTrace(b.steps, nothing, b.last_dst[]), m
    end
    if dim
        y = AK.mapreduce_run(f, op, src, (; s..., plan), init, bufs)
        return _AKTrace(b.steps, y, b.last_dst[]), nothing
    end
    _plan_scalar_mapreduce(f, op, src, (; s..., plan), bufs, b)
    return _AKTrace(b.steps, nothing, b.last_dst[]), nothing
end

function _ak_tangent_run(trace::_AKTrace, m, f, src, df, dsrc)
    mapping = IdDict{Any,Any}()
    if src isa Base.Broadcast.Broadcasted && m !== nothing
        dm = _bc_fwd_component(m, df, src, dsrc)
        mapping[m] = dm
        _seed_fields!(mapping, m, dm)
    else
        df_c = SG.to_component(f, df)
        mapping[f] = df_c
        _seed_fields!(mapping, f, df_c)
        dsrc_c = dsrc === nothing ? _map_fwd_value(src, IdDict{Any,Any}()) :
                 SG.to_component(src, dsrc)
        _seed_array!(mapping, src, dsrc_c)
    end
    return _map_fwd_trace(trace, mapping)
end

function _ak_shadow_run(cfg::ReverseConfig, trace::_AKTrace, m, f, src, df, dsrc, dim::Bool)
    shadows = IdDict{Any,Any}()
    if src isa Base.Broadcast.Broadcasted && m !== nothing
        active = SG.by_value(cfg, 1) || SG.by_value(cfg, 3) ||
                 df !== nothing || dsrc !== nothing
        dm = _bc_rev_shadow(m, f, df, src, dsrc, active)
        mixed = SG.classify_type(typeof(m)) == SG.ACT_MIXED
        _seed_function!(shadows, m, dm === nothing || !mixed ? dm : Ref(dm), false)
        target = m
        track_target = active &&
                       (SG.classify_type(typeof(m)) in (SG.ACT_ACTIVE, SG.ACT_MIXED))
    else
        _seed_array!(shadows, src, dsrc)
        bv = SG.by_value(cfg, 1)
        _seed_function!(shadows, f, df, bv)
        target = f
        track_target = bv || df isa Ref
    end
    return _build_shadow_trace(trace, shadows, target, track_target, !dim)
end

@inline function _ak_mr_val_type(args::RunArgs)
    s = args[4]
    if !haskey(s, :rdims)
        return AK.unval(s.A)
    end
    return Base.promote_op(
        KA.allocate, typeof(s.plan.backend), Type{AK.unval(s.R)}, typeof(s.dst_sizes))
end
@inline _ak_mr_ret(args::RunArgs) = SG._RetType{_ak_mr_val_type(args)}()
@inline function _ak_mr_aug_ret(args::RunArgs)
    Y = _ak_mr_val_type(args)
    return haskey(args[4], :rdims) ? SG._RetType{Tuple{Y,Y,SG.KernelKept}}() :
           SG._RetType{Tuple{Y,Nothing,SG.KernelKept}}()
end
@inline function _ak_mr_grads_ret(c::ReverseConfig, args::RunArgs, sh::Tuple)
    df = (SG.by_value(c, 1) || sh[1] isa Ref) ? SG._rgrad_part(args[1], nothing) : nothing
    dsrc = if args[3] isa Base.Broadcast.Broadcasted && !(sh[3] isa SG._BCShadow) &&
              (sh[3] !== nothing || SG.by_value(c, 3)) &&
              SG.classify_type(typeof(args[3])) in (SG.ACT_MIXED, SG.ACT_ACTIVE)
        SG._rgrad_part(args[3], nothing)
    else
        nothing
    end
    di = SG.by_value(c, 5) ? SG.zero_rgrad(typeof(args[5])) : nothing
    return SG._RetType{typeof((df, nothing, dsrc, nothing, di, nothing))}()
end

# Recursively evaluate a `Core.OpaqueClosure` across a `_DualNode` tree of arbitrary depth
# by peeling one forward-mode level at a time via `SG._plan_of_opaque`.
function _opaque_leaf_args(oc, xs::Tuple, tan, ::Val{W}, ::Val{Mask}) where {W,Mask}
    N = length(xs)
    dxs = ntuple(Val(N)) do k
        if !Mask[k + 1]
            nothing
        elseif W == 1
            d = tan === nothing ? nothing : tan[k]
            d === nothing ? SG.zero_tangent(xs[k]) : SG.to_tangent(xs[k], d)
        else
            SG.TangentBatch(ntuple(Val(W)) do b
                tb = tan === nothing ? nothing : tan[b]
                d = tb === nothing ? nothing : tb[k]
                d === nothing ? SG.zero_tangent(xs[k]) : SG.to_tangent(xs[k], d)
            end)
        end
    end
    return (oc, xs..., nothing, dxs..., true)
end
function _zip_opaque_tree(oc, val_tree::SG._DualNode{W0}, tan_tree,
        w::Val{W}, mask::Val{Mask}) where {W0,W,Mask}
    if W == 1
        tan_val = tan_tree isa SG._DualNode ? tan_tree.val : nothing
        tan_tan = tan_tree isa SG._DualNode ? tan_tree.tan : SG._NO_TAN
    else
        tan_val = ntuple(
            b -> tan_tree[b] isa SG._DualNode ? tan_tree[b].val : nothing, Val(W))
        tan_tan = ntuple(
            b -> tan_tree[b] isa SG._DualNode ? tan_tree[b].tan : SG._NO_TAN, Val(W))
    end
    v = _zip_opaque_tree(oc, val_tree.val, tan_val, w, mask)
    vt = val_tree.tan
    if vt === SG._NO_TAN
        return SG._DualNode{W0}(v, SG._NO_TAN)
    elseif W0 == 1
        lt = W == 1 ? (tan_tan === SG._NO_TAN ? nothing : tan_tan) :
             ntuple(b -> tan_tan[b] === SG._NO_TAN ? nothing : tan_tan[b], Val(W))
        return SG._DualNode{1}(v, _zip_opaque_tree(oc, vt, lt, w, mask))
    else
        lanes = ntuple(Val(W0)) do lane
            lt = W == 1 ? (tan_tan === SG._NO_TAN ? nothing : tan_tan.vals[lane]) :
                 ntuple(
                b -> tan_tan[b] === SG._NO_TAN ? nothing : tan_tan[b].vals[lane], Val(W))
            _zip_opaque_tree(oc, vt.vals[lane], lt, w, mask)
        end
        return SG._DualNode{W0}(v, SG.TangentBatch(lanes))
    end
end
function _zip_opaque_tree(oc, xs::Tuple, tan, w::Val{W}, mask::Val{Mask}) where {W,Mask}
    return _opaque_leaf_args(oc, xs, tan, w, mask)
end
function _run_opaque_tree(oc::Core.OpaqueClosure, arg_tree::SG._DualNode{W}) where {W}
    if arg_tree.tan === SG._NO_TAN
        return SG._DualNode{W}(_run_opaque_tree(oc, arg_tree.val), SG._NO_TAN)
    end
    xs0 = SG._tree_primal(arg_tree.val)::Tuple
    mask = (false, ntuple(k -> !SG._is_fwd_inactive(typeof(xs0[k])), Val(length(xs0)))...)
    plan = SG._plan_of_opaque(oc, mask, SIRGradConfig(forward = true, width = W),
        SG.TypeRef(typeof(xs0)))
    oc_fwd = SG._opaque_closure(plan)
    tan_arg = W == 1 ? arg_tree.tan : arg_tree.tan.vals
    next_tree = _zip_opaque_tree(oc, arg_tree.val, tan_arg, Val(W), Val(mask))
    res_tree = _run_opaque_tree(oc_fwd, next_tree)
    _, dy0 = SG._tree_primal(res_tree)
    y_val = SG._map_dual_tree((p, _) -> p[1], res_tree)
    if dy0 === nothing
        return SG._DualNode{W}(y_val, SG._NO_TAN)
    elseif W == 1
        return SG._DualNode{1}(y_val, SG._map_dual_tree((p, _) -> p[2], res_tree))
    else
        lanes = ntuple(
            b -> SG._map_dual_tree((p, _) -> p[2].vals[b], res_tree), Val(W))
        return SG._DualNode{W}(y_val, SG.TangentBatch(lanes))
    end
end
_run_opaque_tree(oc::Core.OpaqueClosure, xs::Tuple) = oc(xs...)
_run_opaque_tree(::Core.OpaqueClosure, ::SG._NoTan) = SG._NO_TAN

struct _AKRunRecord{T<:_AKTrace,ST<:_AKShadowTrace,M,H}
    trace::T
    sh_trace::ST
    meta::_AKRevMeta
    kepts::Vector{SG.KernelKept}
    m::M
    host::H
end
function _zero_host_entry(h)
    h === nothing && return nothing
    call, tape, init, partial, y = h
    return (call, SG._empty_tape(typeof(tape)), SG.zero_component(init),
        SG.zero_component(partial), SG.zero_component(y))
end
function SG.zero_component(r::_AKRunRecord)
    return _AKRunRecord(SG.zero_component(r.trace), SG.zero_component(r.sh_trace), r.meta,
        SG.KernelKept[SG.KernelKept(nothing) for _ in r.kepts],
        r.m === nothing ? nothing : SG.zero_component(r.m),
        _zero_host_entry(r.host))
end

function _ak_record_run(c::ReverseConfig, args::RunArgs, sh::Tuple)
    f, op, src, s, init, bufs = args
    dim = haskey(s, :rdims)
    dim && SG.by_value(c, 5) && throw(ArgumentError("Active init with dims is unsupported"))
    Base.issingletontype(typeof(op)) ||
        throw(ArgumentError("Expected a stateless reduction operator"))
    trace, m = _ak_plan_run(f, op, src, s, init, bufs)
    sh_trace, meta = _ak_shadow_run(c, trace, m, f, src, sh[1], sh[3], dim)
    kepts = _ak_run_aug_steps(c, trace.steps, sh_trace.steps, meta)
    if dim
        rec = _AKRunRecord(trace, sh_trace, meta, kepts, m, nothing)
        return trace.out, sh_trace.out, SG._wrap_kept(rec)
    end
    partial = _ak_read_scalar(trace.last_dst)
    if init isa AK.NoInit
        rec = _AKRunRecord(trace, sh_trace, meta, kepts, m, nothing)
        return partial, nothing, SG._wrap_kept(rec)
    end
    inputs = (op, init, partial)
    activity = SG.is_inactive_type(typeof(init)) ? SG.ACT_CONST : SG.ACT_ACTIVE
    call = SG.called_plan(
        c, finish, inputs, (SG.ACT_CONST, SG.ACT_CONST, activity, SG.ACT_ACTIVE))
    tape = SG._empty_tape(SG._first_argument(call.fwds_mc))
    y = call.fwds_mc.oc(tape, finish, op, init, partial, nothing, nothing, nothing, nothing)
    rec = _AKRunRecord(trace, sh_trace, meta, kepts, m, (call, tape, init, partial, y))
    return y, nothing, SG._wrap_kept(rec)
end
function _ak_replay_run(c::ReverseConfig, dy, rec::_AKRunRecord, args::RunArgs, sh::Tuple)
    di = nothing
    if !haskey(args[4], :rdims)
        if rec.host === nothing
            _ak_seed_dst!(rec.sh_trace.last_dst, dy)
        else
            call, tape, init, partial, y = rec.host
            seed = SG._seed_of(call, call.rev_mc, y, dy)
            g = call.rev_mc.oc(tape, seed, finish, args[2], init, partial,
                nothing, nothing, nothing, nothing)
            di = g === nothing ? nothing : g[3]
            dp = g === nothing ? nothing : g[4]
            _ak_seed_dst!(rec.sh_trace.last_dst,
                dp === nothing ? SG.zero_component(partial) : dp)
        end
    end
    acc = _ak_run_rev_steps(c, rec.kepts, rec.trace.steps, rec.sh_trace.steps, rec.meta)
    dsrc = rec.m isa _BCMap ?
           _source_numbers!(acc, args[3], sh[3], SG.by_value(c, 3)) : nothing
    f_grad = rec.m isa _BCMap ? (acc === nothing ? nothing : getfield(acc, 1)) : acc
    df = _numbers_of(SG.by_value(c, 1), f_grad, args[1], sh[1])
    return (df, nothing, dsrc, nothing, SG.by_value(c, 5) ? di : nothing, nothing)
end

_typed_record_mr(c, args, sh, ::SG._RetType{R}) where {R} = _ak_record_run(c, args, sh)::R
function _typed_replay_mr(c, dy, kept, args, sh, ::SG._RetType{R}) where {R}
    _ak_replay_run(
        c, dy, SG._unwrap_kept(kept)::_AKRunRecord, args, sh)::R
end

function SG.augmented_rule(c::ReverseConfig, ::Run, args::RunArgs, sh::Tuple)
    return _typed_record_mr(c, args, sh, _ak_mr_aug_ret(args))
end
function SG.reverse_rule(
        c::ReverseConfig, ::Run, dy, kept::SG.KernelKept, args::RunArgs, sh::Tuple)
    return _typed_replay_mr(c, dy, kept, args, sh, _ak_mr_grads_ret(c, args, sh))
end

# Self-closing device forward tower for `AK.mapreduce_run` (returns `out` for dims or `partial` for scalar)
function _ak_fwd_mr_device(tree, ::SG._RetType{R})::R where {R}
    args0 = SG._tree_primal(tree)
    f0, op, src0, s, init0, bufs = args0
    dim = haskey(s, :rdims)
    SG._foreach_dual_tree(tree) do a
        a === nothing && return nothing
        a === args0 && return nothing
        dim && a[5] !== nothing && !SG.is_inactive_type(typeof(a[5])) &&
            !SG._is_zero_tangent(a[5]) &&
            throw(ArgumentError("Active init with dims is unsupported"))
        a[2] !== nothing && !SG.is_inactive_type(typeof(a[2])) &&
            !SG._is_zero_tangent(a[2]) &&
            throw(ArgumentError("Active reduction operators are unsupported by this AK adapter"))
        return nothing
    end
    trace0, m = _ak_plan_run(f0, op, src0, s, init0, bufs)
    trace_tree = SG._map_dual_tree(tree) do a, is_p
        is_p ? trace0 :
        (a === nothing ? SG.zero_component(trace0) :
         _ak_tangent_run(trace0, m, f0, src0, a[1], a[3]))
    end
    _ak_exec_fwd_tree(SIRGradConfig(forward = true), trace_tree)
    res_tree = if dim
        SG._map_dual_tree((tr, _) -> tr.out, trace_tree)
    else
        SG._map_dual_tree((tr, _) -> _ak_read_scalar(tr.last_dst), trace_tree)
    end
    return SG._unpack_result(res_tree)::R
end
SG.is_opaque(::typeof(_ak_fwd_mr_device), ::Type{<:Tuple}) = true
SG.modifies(::typeof(_ak_fwd_mr_device)) = (1,)
@inline function SG.forward_rule(::typeof(_ak_fwd_mr_device), xs::Tuple{Any,Any},
        dxs::Tuple)
    tree, ret = xs
    return _ak_fwd_mr_device(
        SG._dual_node(Val(1), tree, SG._norm_tan(Val(1), tree, dxs[1])),
        SG._dual_ret(Val(1), ret))
end
@inline function SG.forward_rule(
        w::Val{B}, ::typeof(_ak_fwd_mr_device), xs::Tuple{Any,Any},
        dxs::Tuple) where {B}
    tree, ret = xs
    return _ak_fwd_mr_device(
        SG._dual_node(w, tree, SG._norm_tan(w, tree, dxs[1])), SG._dual_ret(w, ret))
end

# Differentiate host `finish(op, init, partial)` generically via SIRGrad's closed `_forward_plan`.
@inline function _ak_fwd_finish(::Val{W}, op, init, partial, dinit, dpartial) where {W}
    di = dinit === nothing ? nothing :
         (W == 1 ? SG.to_tangent(init, dinit) : SG.to_tangent_batch(Val(W), init, dinit))
    dp = dpartial === nothing ? nothing :
         (W == 1 ? SG.to_tangent(partial, dpartial) :
          SG.to_tangent_batch(Val(W), partial, dpartial))
    di === nothing && dp === nothing && return (finish(op, init, partial), nothing)
    tt = Tuple{typeof(finish),typeof(op),typeof(init),typeof(partial)}
    mask = (false, false, di !== nothing, dp !== nothing)
    plan = SG._forward_plan(tt, mask, SIRGradConfig(forward = true, width = W))
    return plan.closure(finish, op, init, partial, nothing, nothing, di, dp)
end

@inline function SG.forward_rule(::Run, args::RunArgs, dargs::Tuple)
    tree = SG._dual_node(Val(1), args, SG._norm_tan_tuple(Val(1), args, dargs))
    res = _ak_fwd_mr_device(tree, SG._dual_ret(Val(1), _ak_mr_ret(args)))
    (haskey(args[4], :rdims) || args[5] isa AK.NoInit) && return res
    return _ak_fwd_finish(Val(1), args[2], args[5], res[1], dargs[5], res[2])
end
@inline function SG.forward_rule(w::Val{B}, ::Run, args::RunArgs, dargs::Tuple) where {B}
    tree = SG._dual_node(w, args, SG._norm_tan_tuple(w, args, dargs))
    res = _ak_fwd_mr_device(tree, SG._dual_ret(w, _ak_mr_ret(args)))
    (haskey(args[4], :rdims) || args[5] isa AK.NoInit) && return res
    return _ak_fwd_finish(w, args[2], args[5], res[1], dargs[5], res[2])
end

# Self-closing augmented & reverse towers for `AK.mapreduce_run`
function _ak_aug_mr_run(cfg::ReverseConfig, tree, ::SG._RetType{R})::R where {R}
    args0, sh0 = SG._tree_primal(tree)
    f0, op, src0, s, init0, bufs = args0
    dim = haskey(s, :rdims)
    dim && SG.by_value(cfg, 5) &&
        throw(ArgumentError("Active init with dims is unsupported"))
    Base.issingletontype(typeof(op)) ||
        throw(ArgumentError("Expected a stateless reduction operator"))
    trace0, m = _ak_plan_run(f0, op, src0, s, init0, bufs)
    sh_trace0, meta = _ak_shadow_run(cfg, trace0, m, f0, src0, sh0[1], sh0[3], dim)
    trace_tree = SG._map_dual_tree(tree) do (a, _), is_p
        is_p ? trace0 :
        (a === nothing ? SG.zero_component(trace0) :
         _ak_tangent_run(trace0, m, f0, src0, a[1], a[3]))
    end
    sh_tree = SG._map_dual_tree(tree) do (_, sh), is_p
        is_p ? sh_trace0 :
        (sh === nothing ? SG.zero_component(sh_trace0) :
         _ak_shadow_run(cfg, trace0, m, f0, src0, sh[1], sh[3], dim)[1])
    end
    kepts_tree = _ak_exec_aug_tree(cfg, trace_tree, sh_tree, meta)
    if dim
        res_tree = SG._zip_dual_tree(
            SG._zip_dual_tree(tuple, trace_tree, sh_tree), kepts_tree) do (tr, sht), ks
            rec = _AKRunRecord(tr, sht, meta, ks, m, nothing)
            (tr.out, sht.out, SG._wrap_kept(rec))
        end
        return SG._unpack_result(res_tree)::R
    end
    partial_tree = SG._map_dual_tree((tr, _) -> _ak_read_scalar(tr.last_dst), trace_tree)
    if init0 isa AK.NoInit
        res_tree = SG._zip_dual_tree(
            SG._zip_dual_tree(tuple, trace_tree, sh_tree),
            SG._zip_dual_tree(tuple, kepts_tree, partial_tree)) do (tr, sht), (ks, y)
            rec = _AKRunRecord(tr, sht, meta, ks, m, nothing)
            (y, nothing, SG._wrap_kept(rec))
        end
        return SG._unpack_result(res_tree)::R
    end
    partial0 = SG._tree_primal(partial_tree)
    activity = SG.is_inactive_type(typeof(init0)) ? SG.ACT_CONST : SG.ACT_ACTIVE
    call = SG.called_plan(cfg, finish, (op, init0, partial0),
        (SG.ACT_CONST, SG.ACT_CONST, activity, SG.ACT_ACTIVE))
    T_tape = SG._first_argument(call.fwds_mc)
    tapes_tree = SG._map_dual_tree((_, _) -> SG._empty_tape(T_tape), trace_tree)
    init_tree = SG._map_dual_tree(tree) do (a, _), is_p
        is_p ? init0 : (a === nothing || a[5] === nothing ? SG.zero_component(init0) : a[5])
    end
    fwds_args = SG._zip_dual_tree(
        tapes_tree, SG._zip_dual_tree(tuple, init_tree, partial_tree)) do tape, (i_v, p_v)
        (tape, finish, op, i_v, p_v, nothing, nothing, nothing, nothing)
    end
    y_tree = _run_opaque_tree(call.fwds_mc.oc, fwds_args)
    host_tree = SG._zip_dual_tree(
        SG._zip_dual_tree(tuple, tapes_tree, y_tree),
        SG._zip_dual_tree(tuple, init_tree, partial_tree)) do (tape, y), (i_v, p_v)
        (call, tape, i_v, p_v, y)
    end
    res_tree = SG._zip_dual_tree(
        SG._zip_dual_tree(tuple, trace_tree, sh_tree),
        SG._zip_dual_tree(
            tuple, SG._zip_dual_tree(tuple, kepts_tree, host_tree), y_tree)) do (tr, sht),
    ((ks, h), y)
        rec = _AKRunRecord(tr, sht, meta, ks, m, h)
        (y, nothing, SG._wrap_kept(rec))
    end
    return SG._unpack_result(res_tree)::R
end
SG.is_opaque(::typeof(_ak_aug_mr_run), ::Type{<:Tuple}) = true
SG.modifies(::typeof(_ak_aug_mr_run)) = (2,)
@inline function SG.forward_rule(
        ::typeof(_ak_aug_mr_run), xs::Tuple{Any,Any,Any}, dxs::Tuple)
    cfg, tree, ret = xs
    return _ak_aug_mr_run(
        cfg, SG._dual_node(Val(1), tree, SG._norm_tan(Val(1), tree, dxs[2])),
        SG._dual_ret(Val(1), ret))
end
@inline function SG.forward_rule(
        w::Val{B}, ::typeof(_ak_aug_mr_run), xs::Tuple{Any,Any,Any},
        dxs::Tuple) where {B}
    cfg, tree, ret = xs
    return _ak_aug_mr_run(
        cfg, SG._dual_node(w, tree, SG._norm_tan(w, tree, dxs[2])), SG._dual_ret(w, ret))
end

function _ak_rev_mr_run(cfg::ReverseConfig, tree, ::SG._RetType{R})::R where {R}
    dy0, kept0, args0, sh0 = SG._tree_primal(tree)
    rec0 = SG._unwrap_kept(kept0)::_AKRunRecord
    op = args0[2]
    dim = haskey(args0[4], :rdims)
    rec_tree = SG._map_dual_tree(tree) do (_, k, _, _), is_p
        is_p ? rec0 : SG._kept_tangent(rec0, k)
    end
    di_tree = if dim
        SG._map_dual_tree((_, _) -> nothing, tree)
    elseif rec0.host === nothing
        SG._zip_dual_tree(rec_tree, tree) do rec, (dy, _, _, _)
            _ak_seed_dst!(rec.sh_trace.last_dst,
                dy === nothing ? SG.zero_component(dy0) : dy)
            nothing
        end
    else
        call = rec0.host[1]
        rev_args = SG._zip_dual_tree(rec_tree, tree) do rec, (dy, _, _, _)
            _, tape, i_v, p_v, y_v = rec.host
            d = dy === nothing ? SG.zero_component(dy0) : dy
            seed = SG._seed_of(call, call.rev_mc, y_v, d)
            (tape, seed, finish, op, i_v, p_v, nothing, nothing, nothing, nothing)
        end
        host_grads = _run_opaque_tree(call.rev_mc.oc, rev_args)
        SG._zip_dual_tree(rec_tree, host_grads) do rec, g
            dp = g === nothing ? nothing : g[4]
            _ak_seed_dst!(rec.sh_trace.last_dst,
                dp === nothing ? SG.zero_component(rec.host[4]) : dp)
            g === nothing ? nothing : g[3]
        end
    end
    acc_tree = _ak_exec_rev_tree(cfg, rec_tree, rec0.meta)
    grads_tree = SG._zip_dual_tree(
        SG._zip_dual_tree(tuple, acc_tree, di_tree), tree) do (acc, di), (_, _, _, s)
        s_eff = s === nothing ? sh0 : s
        dsrc = rec0.m isa _BCMap ?
               _source_numbers!(acc, args0[3], s_eff[3], SG.by_value(cfg, 3)) : nothing
        f_grad = rec0.m isa _BCMap ? (acc === nothing ? nothing : getfield(acc, 1)) : acc
        df = _numbers_of(SG.by_value(cfg, 1), f_grad, args0[1], s_eff[1])
        (df, nothing, dsrc, nothing, SG.by_value(cfg, 5) ? di : nothing, nothing)
    end
    return SG._unpack_result(grads_tree)::R
end
SG.is_opaque(::typeof(_ak_rev_mr_run), ::Type{<:Tuple}) = true
SG.modifies(::typeof(_ak_rev_mr_run)) = (2,)
@inline function SG.forward_rule(
        ::typeof(_ak_rev_mr_run), xs::Tuple{Any,Any,Any}, dxs::Tuple)
    cfg, tree, ret = xs
    return _ak_rev_mr_run(
        cfg, SG._dual_node(Val(1), tree, SG._norm_tan(Val(1), tree, dxs[2])),
        SG._dual_ret(Val(1), ret))
end
@inline function SG.forward_rule(
        w::Val{B}, ::typeof(_ak_rev_mr_run), xs::Tuple{Any,Any,Any},
        dxs::Tuple) where {B}
    cfg, tree, ret = xs
    return _ak_rev_mr_run(
        cfg, SG._dual_node(w, tree, SG._norm_tan(w, tree, dxs[2])), SG._dual_ret(w, ret))
end

function SG.is_opaque(::typeof(SG.augmented_rule),
        ::Type{<:Tuple{ReverseConfig,Run,RunArgs,Tuple}})
    true
end
function SG.modifies(::typeof(SG.augmented_rule),
        ::Type{<:Tuple{ReverseConfig,Run,RunArgs,Tuple}})
    (3, 4)
end
function SG.is_opaque(::typeof(SG.reverse_rule),
        ::Type{<:Tuple{ReverseConfig,Run,Any,SG.KernelKept,RunArgs,Tuple}})
    true
end
function SG.modifies(::typeof(SG.reverse_rule),
        ::Type{<:Tuple{ReverseConfig,Run,Any,SG.KernelKept,RunArgs,Tuple}})
    (4, 5, 6)
end
@inline function SG.forward_rule(::typeof(SG.augmented_rule),
        xs::Tuple{ReverseConfig,Run,RunArgs,Tuple}, dxs::Tuple)
    tree = SG._dual_node(Val(1), (xs[3], xs[4]),
        SG._norm_tan_tuple(Val(1), (xs[3], xs[4]), (dxs[3], dxs[4])))
    return _ak_aug_mr_run(xs[1], tree, SG._dual_ret(Val(1), _ak_mr_aug_ret(xs[3])))
end
@inline function SG.forward_rule(w::Val{B}, ::typeof(SG.augmented_rule),
        xs::Tuple{ReverseConfig,Run,RunArgs,Tuple}, dxs::Tuple) where {B}
    tree = SG._dual_node(w, (xs[3], xs[4]),
        SG._norm_tan_tuple(w, (xs[3], xs[4]), (dxs[3], dxs[4])))
    return _ak_aug_mr_run(xs[1], tree, SG._dual_ret(w, _ak_mr_aug_ret(xs[3])))
end
@inline function SG.forward_rule(::typeof(SG.reverse_rule),
        xs::Tuple{ReverseConfig,Run,Any,SG.KernelKept,RunArgs,Tuple}, dxs::Tuple)
    quad = (xs[3], xs[4], xs[5], xs[6])
    dquad = (dxs[3], dxs[4], dxs[5], dxs[6])
    tree = SG._dual_node(Val(1), quad, SG._norm_tan_tuple(Val(1), quad, dquad))
    return _ak_rev_mr_run(
        xs[1], tree, SG._dual_ret(Val(1), _ak_mr_grads_ret(xs[1], xs[5], xs[6])))
end
@inline function SG.forward_rule(w::Val{B}, ::typeof(SG.reverse_rule),
        xs::Tuple{ReverseConfig,Run,Any,SG.KernelKept,RunArgs,Tuple}, dxs::Tuple) where {B}
    quad = (xs[3], xs[4], xs[5], xs[6])
    dquad = (dxs[3], dxs[4], dxs[5], dxs[6])
    tree = SG._dual_node(w, quad, SG._norm_tan_tuple(w, quad, dquad))
    return _ak_rev_mr_run(
        xs[1], tree, SG._dual_ret(w, _ak_mr_grads_ret(xs[1], xs[5], xs[6])))
end

end
