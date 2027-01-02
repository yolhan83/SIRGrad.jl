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
    a = KA.allocate(b.base, T, dims)
    isbitstype(T) && fill!(a, SG._zero_bits(T))
    return a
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
           all(a -> !(a isa AbstractGPUArray) || SG.is_inactive_type(eltype(a)) ||
                    a in b.input_arrays, xs)::Bool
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

# Primitive step execution (differentiated directly through KA launch / copyto! rules)
function _ak_exec_step(s::_AKLaunch)
    KA.launch_tuple(s.kernel, s.xs; s.kw...)
    return nothing
end
function _ak_exec_step(s::_AKCopy)
    copyto!(s.dst, s.src)
    return nothing
end

# Scalar readback and seeding on the 1-element reduction destination
function _ak_read_scalar(dst)
    dst === nothing && throw(ArgumentError("AK reduced on the host"))
    v = Array(dst)[]
    return v isa AK.Optional ? v.value : v
end
SG.is_opaque(::typeof(_ak_read_scalar), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_read_scalar), xs::Tuple{Any}, dxs::Tuple)
    y = _ak_read_scalar(xs[1])
    return y, dxs[1] === nothing ? nothing : _ak_read_scalar(dxs[1])
end
function SG.forward_rule(::Val{B}, ::typeof(_ak_read_scalar), xs::Tuple{Any},
        dxs::Tuple) where {B}
    y = _ak_read_scalar(xs[1])
    dxs[1] === nothing && return y, nothing
    return y, SG.TangentBatch(ntuple(b -> _ak_read_scalar(dxs[1].vals[b]), Val(B)))
end

function _ak_seed_dst!(dst, dy)
    dst === nothing && throw(ArgumentError("AK reduced on the host"))
    T = eltype(dst)
    fill!(dst, T <: AK.Optional ? T(dy, false) : dy)
    return nothing
end
SG.is_opaque(::typeof(_ak_seed_dst!), ::Type{<:Tuple}) = true
SG.modifies(::typeof(_ak_seed_dst!)) = (1,)
function SG.forward_rule(::typeof(_ak_seed_dst!), xs::Tuple{Any,Any}, dxs::Tuple)
    _ak_seed_dst!(xs[1], xs[2])
    if dxs[1] !== nothing
        ddy = dxs[2] === nothing ? zero(xs[2]) : dxs[2]
        _ak_seed_dst!(dxs[1], ddy)
    end
    return nothing, nothing
end
function SG.forward_rule(::Val{B}, ::typeof(_ak_seed_dst!), xs::Tuple{Any,Any},
        dxs::Tuple) where {B}
    _ak_seed_dst!(xs[1], xs[2])
    if dxs[1] !== nothing
        for b in 1:B
            ddy = dxs[2] === nothing ? zero(xs[2]) : dxs[2].vals[b]
            _ak_seed_dst!(dxs[1].vals[b], ddy)
        end
    end
    return nothing, nothing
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

_ak_zero_gpu(a::AbstractGPUArray{E}) where {E} = SG.is_inactive_type(E) ? a :
                                                 fill!(similar(a), SG._zero_bits(E))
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

function _run_ak(f, args, op_f, explicit::Bool, b::_PlanBackend)
    if explicit
        src = args[5]
        linear = src isa CartesianIndices && ndims(src) > 1 ? FlatIndices(src) : src
        return AK.mapreduce(args[3], args[4], linear; backend = b)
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
function _seed_fields!(seen::IdDict{Any,Any}, x, dx)
    dx === nothing && return seen
    seen[x] = dx
    x isa AbstractGPUArray && return seen
    T = typeof(x)
    dx isa Union{T,Tuple,NamedTuple} || return seen
    for i in 1:fieldcount(T)
        _seed_fields!(seen, getfield(x, i), getfield(dx, i))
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
            da = d === nothing ? _map_fwd_value(a, IdDict{Any,Any}()) : SG.to_component(a, d)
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
 Forward-mode planning and closed tangent propagation
=============================================================================#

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

function _ak_tangent_op(trace::_AKTrace, m, f, args::Tuple, dargs::Tuple)
    op_f = f === Core.kwcall ? args[2] : f
    explicit = f === Core.kwcall && args isa BackendMap
    mapper, source = _mapper_index(f, op_f), _source_index(f, op_f, args)
    mapping = IdDict{Any,Any}()
    _seed_fwd_mapping!(mapping, f, args, dargs, m, explicit, mapper, source)
    return _map_fwd_trace(trace, mapping)
end
SG.is_opaque(::typeof(_ak_tangent_op), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_tangent_op), xs::Tuple, dxs::Tuple)
    trace, m, f, args, dargs = xs
    y = _ak_tangent_op(trace, m, f, args, dargs)
    dxs[5] === nothing && return y, nothing
    return y, _ak_tangent_op(trace, m, f, args, SG.to_tangent(dargs, dxs[5]))
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_tangent_op), xs::Tuple,
        dxs::Tuple) where {B}
    trace, m, f, args, dargs = xs
    y = _ak_tangent_op(trace, m, f, args, dargs)
    dxs[5] === nothing && return y, nothing
    lanes = SG.to_tangent_batch(w, dargs, dxs[5]).vals
    return y, SG.TangentBatch(ntuple(b -> _ak_tangent_op(trace, m, f, args, lanes[b]), Val(B)))
end

SG.is_opaque(::typeof(_ak_plan_op), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_plan_op), xs::Tuple{Any,Tuple}, dxs::Tuple)
    trace, m = _ak_plan_op(xs[1], xs[2])
    dxs[2] === nothing && return (trace, m), nothing
    dargs = SG.to_tangent(xs[2], dxs[2])
    dtrace = _ak_tangent_op(trace, m, xs[1], xs[2], dargs)
    dm = m === nothing ? nothing :
         _bc_fwd_component(m, dargs[_mapper_index(xs[1], xs[1] === Core.kwcall ? xs[2][2] : xs[1])],
        xs[2][_source_index(xs[1], xs[1] === Core.kwcall ? xs[2][2] : xs[1], xs[2])],
        dargs[_source_index(xs[1], xs[1] === Core.kwcall ? xs[2][2] : xs[1], xs[2])])
    return (trace, m), (dtrace, dm)
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_plan_op), xs::Tuple{Any,Tuple},
        dxs::Tuple) where {B}
    trace, m = _ak_plan_op(xs[1], xs[2])
    dxs[2] === nothing && return (trace, m), nothing
    lanes = SG.to_tangent_batch(w, xs[2], dxs[2]).vals
    op_f = xs[1] === Core.kwcall ? xs[2][2] : xs[1]
    mapper, source = _mapper_index(xs[1], op_f), _source_index(xs[1], op_f, xs[2])
    return (trace, m),
    SG.TangentBatch(ntuple(B) do b
        dargs = lanes[b]
        dtrace = _ak_tangent_op(trace, m, xs[1], xs[2], dargs)
        dm = m === nothing ? nothing :
             _bc_fwd_component(m, dargs[mapper], xs[2][source], dargs[source])
        (dtrace, dm)
    end)
end

function _ak_tangent_op_cfg(cfg::SIRGradConfig, trace::_AKTrace, m, f, args::Tuple,
        dargs::Tuple)
    cfg.width == 1 && return _ak_tangent_op(trace, m, f, args, dargs)
    return SG.from_directions(cfg,
        ntuple(b -> _ak_tangent_op(trace, m, f, args, _lane_tuple(cfg, args, dargs, b)),
            cfg.width))
end
SG.is_opaque(::typeof(_ak_tangent_op_cfg), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_tangent_op_cfg), xs::Tuple, dxs::Tuple)
    cfg, trace, m, f, args, dargs = xs
    y = _ak_tangent_op_cfg(cfg, trace, m, f, args, dargs)
    dxs[6] === nothing && return y, nothing
    return y, _ak_tangent_op_cfg(cfg, trace, m, f, args, SG.to_tangent(dargs, dxs[6]))
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_tangent_op_cfg), xs::Tuple,
        dxs::Tuple) where {B}
    cfg, trace, m, f, args, dargs = xs
    y = _ak_tangent_op_cfg(cfg, trace, m, f, args, dargs)
    dxs[6] === nothing && return y, nothing
    lanes = SG.to_tangent_batch(w, dargs, dxs[6]).vals
    return y,
    SG.TangentBatch(ntuple(b -> _ak_tangent_op_cfg(cfg, trace, m, f, args, lanes[b]), Val(B)))
end

function _ak_step_tangent(cfg::SIRGradConfig, dtrace, i::Int)
    cfg.width == 1 && return dtrace.steps[i]
    return SG.from_directions(cfg, map(dt -> dt.steps[i], SG.directions(cfg, dtrace)))
end
function _ak_out_tangent(cfg::SIRGradConfig, dtrace)
    cfg.width == 1 && return dtrace.out
    return SG.from_directions(cfg, map(dt -> dt.out, SG.directions(cfg, dtrace)))
end
function _ak_scalar_tangent(cfg::SIRGradConfig, dtrace)
    cfg.width == 1 && return _ak_read_scalar(dtrace.last_dst)
    return SG.from_directions(
        cfg, map(dt -> _ak_read_scalar(dt.last_dst), SG.directions(cfg, dtrace)))
end

function _ak_run_fwd_steps(cfg::SIRGradConfig, steps::Vector{Any}, dtrace)
    for i in eachindex(steps)
        ds = _ak_step_tangent(cfg, dtrace, i)
        SG.forward_call(cfg, _ak_exec_step, nothing, (steps[i],), (ds,))
    end
    return nothing
end

function forward_operation(cfg::SIRGradConfig, f, args, dargs)
    op_f = f === Core.kwcall ? args[2] : f
    _is_inactive_op(f, args, op_f) && return f(args...), nothing
    explicit = f === Core.kwcall && args isa BackendMap
    trace, m = _ak_plan_op(f, args)
    dtrace = _ak_tangent_op_cfg(cfg, trace, m, f, args, dargs)
    _ak_run_fwd_steps(cfg, trace.steps, dtrace)
    if f isa Scalar || explicit
        return _ak_read_scalar(trace.last_dst), _ak_scalar_tangent(cfg, dtrace)
    end
    return trace.out, _ak_out_tangent(cfg, dtrace)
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

function _ak_shadow_op(cfg::ReverseConfig, trace::_AKTrace, m, f, args::Tuple, sh::Tuple)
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
        track_target = active && (SG.classify_type(typeof(m)) in (SG.ACT_ACTIVE, SG.ACT_MIXED))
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
SG.is_opaque(::typeof(_ak_shadow_op), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_shadow_op), xs::Tuple, dxs::Tuple)
    cfg, trace, m, f, args, sh = xs
    sh_trace, meta = _ak_shadow_op(cfg, trace, m, f, args, sh)
    dxs[6] === nothing && return (sh_trace, meta), nothing
    dsh = SG.to_tangent(sh, dxs[6])
    dsh_trace, _ = _ak_shadow_op(cfg, trace, m, f, args, dsh)
    return (sh_trace, meta), (dsh_trace, nothing)
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_shadow_op), xs::Tuple,
        dxs::Tuple) where {B}
    cfg, trace, m, f, args, sh = xs
    sh_trace, meta = _ak_shadow_op(cfg, trace, m, f, args, sh)
    dxs[6] === nothing && return (sh_trace, meta), nothing
    lanes = SG.to_tangent_batch(w, sh, dxs[6]).vals
    return (sh_trace, meta),
    SG.TangentBatch(ntuple(b -> (_ak_shadow_op(cfg, trace, m, f, args, lanes[b])[1], nothing),
        Val(B)))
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
        sh::_AKShadowLaunch, flags::Vector{Bool}, paths::Vector{Tuple{Int,Tuple{Vararg{Int}}}})
    if all(isnothing, sh.sh)::Bool && !any(flags)
        return nothing
    end
    c = SG._reverse_config(false, flags, false, cfg.ad)
    grads = SG.reverse_rule(
        c, Core.kwcall, nothing, kept, (s.kw, s.kernel, s.xs...), (nothing, nothing, sh.sh...))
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

function _register_ak(F, A, i::Int)
    @eval begin
        SG.is_opaque(::$F, ::Type{<:$A}) = true
        SG.modifies(::$F, ::Type{<:$A}) = $(i == 0 ? () : (i,))
        SG.augmented_rule(c::ReverseConfig, f::$F, args::$A, sh::Tuple) = record_operation(
            c, f, args, sh, $i)
        SG.reverse_rule(c::ReverseConfig, f::$F, dy, kept::SG.KernelKept, args::$A,
            sh::Tuple) = replay_operation(c, f, dy, kept, args, sh, $i)
        SG.forward_rule(c::SIRGradConfig, f::$F, args::$A, dargs::Tuple) = forward_operation(
            c, f, args, dargs)
    end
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
        y = AK.mapreduce_run(m, op, x, (; s..., plan), dim ? init : AK.NoInit(), bufs)
        return _AKTrace(b.steps, dim ? y : nothing, b.last_dst[]), m
    end
    y = AK.mapreduce_run(f, op, src, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    return _AKTrace(b.steps, dim ? y : nothing, b.last_dst[]), nothing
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
SG.is_opaque(::typeof(_ak_tangent_run), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_tangent_run), xs::Tuple, dxs::Tuple)
    trace, m, f, src, df, dsrc = xs
    y = _ak_tangent_run(trace, m, f, src, df, dsrc)
    dxs[5] === nothing && dxs[6] === nothing && return y, nothing
    return y, _ak_tangent_run(trace, m, f, src, dxs[5], dxs[6])
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_tangent_run), xs::Tuple,
        dxs::Tuple) where {B}
    trace, m, f, src, df, dsrc = xs
    y = _ak_tangent_run(trace, m, f, src, df, dsrc)
    dxs[5] === nothing && dxs[6] === nothing && return y, nothing
    return y,
    SG.TangentBatch(ntuple(B) do b
        _ak_tangent_run(
            trace, m, f, src, _lane_val(w, df, dxs[5], b), _lane_val(w, dsrc, dxs[6], b))
    end)
end

SG.is_opaque(::typeof(_ak_plan_run), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_plan_run), xs::Tuple, dxs::Tuple)
    f, op, src, s, init, bufs = xs
    trace, m = _ak_plan_run(f, op, src, s, init, bufs)
    dxs[1] === nothing && dxs[3] === nothing && return (trace, m), nothing
    dtrace = _ak_tangent_run(trace, m, f, src, dxs[1], dxs[3])
    dm = m === nothing ? nothing : _bc_fwd_component(m, dxs[1], src, dxs[3])
    return (trace, m), (dtrace, dm)
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_plan_run), xs::Tuple,
        dxs::Tuple) where {B}
    f, op, src, s, init, bufs = xs
    trace, m = _ak_plan_run(f, op, src, s, init, bufs)
    dxs[1] === nothing && dxs[3] === nothing && return (trace, m), nothing
    d1s = dxs[1] === nothing ? ntuple(_ -> nothing, Val(B)) :
          SG.to_tangent_batch(w, f, dxs[1]).vals
    d3s = dxs[3] === nothing ? ntuple(_ -> nothing, Val(B)) :
          SG.to_tangent_batch(w, src, dxs[3]).vals
    return (trace, m),
    SG.TangentBatch(ntuple(B) do b
        dtrace = _ak_tangent_run(trace, m, f, src, d1s[b], d3s[b])
        dm = m === nothing ? nothing : _bc_fwd_component(m, d1s[b], src, d3s[b])
        (dtrace, dm)
    end)
end

function _ak_tangent_run_cfg(cfg::SIRGradConfig, trace::_AKTrace, m, f, src, df, dsrc)
    cfg.width == 1 && return _ak_tangent_run(trace, m, f, src, df, dsrc)
    return SG.from_directions(cfg,
        ntuple(
            b -> _ak_tangent_run(
                trace, m, f, src, _lane_val(cfg, f, df, b), _lane_val(cfg, src, dsrc, b)),
            cfg.width))
end
SG.is_opaque(::typeof(_ak_tangent_run_cfg), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_tangent_run_cfg), xs::Tuple, dxs::Tuple)
    cfg, trace, m, f, src, df, dsrc = xs
    y = _ak_tangent_run_cfg(cfg, trace, m, f, src, df, dsrc)
    dxs[6] === nothing && dxs[7] === nothing && return y, nothing
    return y, _ak_tangent_run_cfg(cfg, trace, m, f, src, dxs[6], dxs[7])
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_tangent_run_cfg), xs::Tuple,
        dxs::Tuple) where {B}
    cfg, trace, m, f, src, df, dsrc = xs
    y = _ak_tangent_run_cfg(cfg, trace, m, f, src, df, dsrc)
    dxs[6] === nothing && dxs[7] === nothing && return y, nothing
    return y,
    SG.TangentBatch(ntuple(B) do b
        _ak_tangent_run_cfg(cfg, trace, m, f, src, _lane_val(w, df, dxs[6], b),
            _lane_val(w, dsrc, dxs[7], b))
    end)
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
        track_target = active && (SG.classify_type(typeof(m)) in (SG.ACT_ACTIVE, SG.ACT_MIXED))
    else
        _seed_array!(shadows, src, dsrc)
        bv = SG.by_value(cfg, 1)
        _seed_function!(shadows, f, df, bv)
        target = f
        track_target = bv || df isa Ref
    end
    return _build_shadow_trace(trace, shadows, target, track_target, !dim)
end
SG.is_opaque(::typeof(_ak_shadow_run), ::Type{<:Tuple}) = true
function SG.forward_rule(::typeof(_ak_shadow_run), xs::Tuple, dxs::Tuple)
    cfg, trace, m, f, src, df, dsrc, dim = xs
    sh_trace, meta = _ak_shadow_run(cfg, trace, m, f, src, df, dsrc, dim)
    dxs[6] === nothing && dxs[7] === nothing && return (sh_trace, meta), nothing
    dsh_trace, _ = _ak_shadow_run(cfg, trace, m, f, src, dxs[6], dxs[7], dim)
    return (sh_trace, meta), (dsh_trace, nothing)
end
function SG.forward_rule(w::Val{B}, ::typeof(_ak_shadow_run), xs::Tuple,
        dxs::Tuple) where {B}
    cfg, trace, m, f, src, df, dsrc, dim = xs
    sh_trace, meta = _ak_shadow_run(cfg, trace, m, f, src, df, dsrc, dim)
    dxs[6] === nothing && dxs[7] === nothing && return (sh_trace, meta), nothing
    return (sh_trace, meta),
    SG.TangentBatch(ntuple(B) do b
        (_ak_shadow_run(cfg, trace, m, f, src, _lane_val(w, df, dxs[6], b),
            _lane_val(w, dsrc, dxs[7], b), dim)[1], nothing)
    end)
end

struct _AKRunRecord{T<:_AKTrace,ST<:_AKShadowTrace,M,H}
    trace::T
    sh_trace::ST
    meta::_AKRevMeta
    kepts::Vector{SG.KernelKept}
    m::M
    host::H
end

function SG.augmented_rule(c::ReverseConfig, ::Run, args::RunArgs, sh::Tuple)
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
    # Differentiate the host finish separately so init participates exactly once.
    inputs = (op, init, partial)
    activity = SG.is_inactive_type(typeof(init)) ? SG.ACT_CONST : SG.ACT_ACTIVE
    call = SG.called_plan(
        c, finish, inputs, (SG.ACT_CONST, SG.ACT_CONST, activity, SG.ACT_ACTIVE))
    hrec = SG.record_call(nothing, call, finish, (inputs,), ((nothing, nothing, nothing),))
    rec = _AKRunRecord(trace, sh_trace, meta, kepts, m, (call, hrec))
    return hrec.ys[1], nothing, SG._wrap_kept(rec)
end

function _ak_replay_run(c::ReverseConfig, dy, rec::_AKRunRecord, args::RunArgs, sh::Tuple)
    di = nothing
    if rec.host !== nothing
        call, hrec = rec.host
        _, di, dp = only(SG.replay_call(nothing, call, finish, hrec, (dy,)))
        _ak_seed_dst!(rec.sh_trace.last_dst, dp)
    end
    acc = _ak_run_rev_steps(c, rec.kepts, rec.trace.steps, rec.sh_trace.steps, rec.meta)
    dsrc = rec.m isa _BCMap ?
           _source_numbers!(acc, args[3], sh[3], SG.by_value(c, 3)) : nothing
    f_grad = rec.m isa _BCMap ? (acc === nothing ? nothing : getfield(acc, 1)) : acc
    df = _numbers_of(SG.by_value(c, 1), f_grad, args[1], sh[1])
    return (df, nothing, dsrc, nothing, SG.by_value(c, 5) ? di : nothing, nothing)
end

function SG.reverse_rule(
        c::ReverseConfig, ::Run, dy, kept::SG.KernelKept, args::RunArgs, sh::Tuple)
    rec = SG._unwrap_kept(kept)::_AKRunRecord
    return _ak_replay_run(c, dy, rec, args, sh)
end

function SG.forward_rule(c::SIRGradConfig, ::Run, args::RunArgs, dargs::Tuple)
    f, op, src, s, init, bufs = args
    dim = haskey(s, :rdims)
    dim && dargs[5] !== nothing &&
        throw(ArgumentError("Active init with dims is unsupported"))
    dargs[2] !== nothing &&
        throw(ArgumentError("Active reduction operators are unsupported by this AK adapter"))
    trace, m = _ak_plan_run(f, op, src, s, init, bufs)
    dtrace = _ak_tangent_run_cfg(c, trace, m, f, src, dargs[1], dargs[3])
    _ak_run_fwd_steps(c, trace.steps, dtrace)
    dim && return trace.out, _ak_out_tangent(c, dtrace)
    partial = _ak_read_scalar(trace.last_dst)
    dp = _ak_scalar_tangent(c, dtrace)
    return SG.forward_call(c, finish, nothing, (op, init, partial), (nothing, dargs[5], dp))
end

end
