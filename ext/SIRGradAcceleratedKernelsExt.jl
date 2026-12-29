module SIRGradAcceleratedKernelsExt
import SIRGrad as SG
import AcceleratedKernels as AK
import KernelAbstractions as KA
import KernelInterface as KI
using SIRGrad: ReverseConfig, AbstractGPUArray

const Vec = AbstractGPUArray{<:Union{Float32,Float64},1}
const Ind = AbstractGPUArray{<:Integer,1}
const Ranks = AbstractVector{<:Integer}
const Op = Union{typeof(+),typeof(*),typeof(min),typeof(max)}

# AK still plans the operation. Only launches and device copies need a tape.
struct Recording{B,C} <: KA.Backend
    base::B
    cfg::C
    shadows::IdDict{Any,Any}
    launches::Vector{Any}
end
KA.allocate(b::Recording, T::Type, dims::Tuple) = KA.allocate(b.base, T, dims)
AK.tuning(h, b::Recording, T) = AK.tuning(h, b.base, T)
KI.sub_group_sizes(b::Recording) = KI.sub_group_sizes(b.base)
KI.supports_linear_subgroups(b::Recording) = KI.supports_linear_subgroups(b.base)
KI.supports_shuffle(b::Recording, ::Type{T}) where {T} = KI.supports_shuffle(b.base, T)
KA.supports_atomics(b::Recording) = KA.supports_atomics(b.base)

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
    SG.is_inactive_type(typeof(x)) ? nothing : SG._zero_field(x, b.shadows)
end
function shadow(b, x::AbstractArray)
    SG.is_inactive_type(typeof(x)) && return nothing
    get!(b.shadows, x) do
        x isa SubArray ? view(shadow(b, parent(x)), parentindices(x)...) :
        fill!(similar(x), SG._zero_bits(eltype(x)))
    end
end
function AK.copyto_on!(dst::Vec, src::Vec, b::Recording)
    return record!(b, copyto!, (dst, src), (shadow(b, dst), shadow(b, src)))
end
function record!(b, f, args, sh)
    c = SG._reverse_config(false, fill(false, length(args)), f === copyto!, b.cfg.ad)
    y, _, tape = SG.augmented_rule(c, f, args, sh)
    push!(b.launches, (c, f, tape, args, sh))
    return y
end

const Decision = Union{typeof(AK.writes_packed),typeof(AK.allocates_on_backend)}
SG.is_opaque(::Decision, ::Type{<:Tuple}) = true
function SG.reverse_rule(::ReverseConfig, ::Decision, dy, saved, args::Tuple, sh::Tuple)
    map(_ -> nothing, args)
end
const Predicate = Union{typeof(AK.count),typeof(AK.any),typeof(AK.all),typeof(AK.findall)}
const Scalar = Union{typeof(AK.sum),typeof(AK.prod),typeof(AK.minimum),typeof(AK.maximum),
    typeof(AK.mapreduce),typeof(AK.reduce)}
const Items = Tuple{NamedTuple{(:items,),<:Tuple{Vec}},typeof(AK.findall),Any,Vec}
# An index collection has no device of its own. Its mapper may carry the active arrays.
const IndexSource = Union{AbstractRange{<:Integer},CartesianIndices,LinearIndices}
const Dim = Tuple{NamedTuple,typeof(AK.mapreducedim!),Any,Any,
    AbstractGPUArray,Union{AbstractGPUArray,IndexSource}}
const DimPos = Tuple{Any,Any,AbstractGPUArray,Union{AbstractGPUArray,IndexSource}}
const BackendMap = Tuple{NamedTuple{(:backend,),<:Tuple{KA.Backend}},
    typeof(AK.mapreduce),Any,Op,Union{IndexSource,Vec}}

# Index Cartesian domains directly. Reshaping them for a linear view can introduce
# 128-bit multiply-high operations that are unavailable on some devices.
struct FlatIndices{N,R<:CartesianIndices{N}} <: AbstractVector{CartesianIndex{N}}
    indices::R
end
Base.IndexStyle(::Type{<:FlatIndices}) = IndexLinear()
Base.size(r::FlatIndices) = (length(r.indices),)
Base.@propagate_inbounds Base.getindex(r::FlatIndices, i::Int) = r.indices[i]

function record_operation(cfg, f, args, sh, dest)
    if f isa Predicate || f === AK.sortperm || f === AK.sortperm!
        saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
        return f(args...), nothing, (nothing, saved)
    end
    explicit = f === Core.kwcall && args isa BackendMap
    dimkw = f === Core.kwcall && args isa Dim
    dimkw && SG.by_value(cfg, 1) &&
        throw(ArgumentError("Active keyword arguments in AK.mapreducedim! are unsupported"))
    mapper = explicit || dimkw ? 3 : f === AK.mapreduce || f === AK.mapreducedim! ? 1 : 0
    arrays = IdDict{Any,Any}()
    for (i, (a, d)) in enumerate(zip(args, sh))
        if i == mapper
            # Reuse the caller's shadow, including shared arrays captured by the mapper.
            if SG.by_value(cfg, i) || !(d === nothing || d isa typeof(a))
                throw(ArgumentError("AK.mapreduce does not support active scalar captures"))
            end
            arrays[a] = d
        elseif a isa Function && !Base.issingletontype(typeof(a))
            throw(ArgumentError("Only stateless functions are supported by this AK adapter"))
        elseif a isa AbstractGPUArray
            arrays[a] = d
        end
    end
    backend = explicit ? args[1].backend :
              AK.get_backend(first(a for a in args if a isa AbstractGPUArray))
    AK.runs_threads(backend) && throw(ArgumentError("Expected an AK device backend"))
    b = Recording(backend, cfg, arrays, Any[])
    saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
    if explicit
        src = args[5]
        linear = src isa CartesianIndices && ndims(src) > 1 ? FlatIndices(src) : src
        y = AK.mapreduce(args[3], args[4], linear; backend = b)
    elseif f === Core.kwcall
        args isa Items &&
            (arrays[args[1].items] = sh[1] === nothing ? nothing : sh[1].items)
        y = args[2](args[3:end]...; args[1]..., backend = b)
    elseif f === AK.sort
        y = similar(args[1])
        AK.copyto_on!(y, args[1], b)
        AK.sort!(y; backend = b)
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
            fill!(ds[4], dy)
        end
        for (c, g, tape, xs, ds) in Iterators.reverse(b.launches)
            SG.reverse_rule(c, g, nothing, tape, xs, ds)
        end
    end
    saved === nothing || copyto!(args[dest], saved)
    return map(_ -> nothing, args)
end

# One entry per supported signature. Positions of mutated arguments are one-based.
for (F, A, i) in (
    (Predicate, Tuple{Any,Vec}, 0),
    (
        Union{typeof(AK.sum),typeof(AK.prod),typeof(AK.minimum),typeof(AK.maximum),
            typeof(AK.cumsum),typeof(AK.cumprod),typeof(AK.sort),typeof(AK.sortperm)},
        Tuple{Vec},
        0),
    (typeof(AK.sort!), Tuple{Vec}, 1),
    (typeof(AK.sortperm!), Tuple{Ind,Vec}, 1),
    (typeof(AK.select), Tuple{Vec,Ranks}, 0),
    (typeof(AK.select!), Tuple{Vec,Vec,Ranks}, 1),
    (Union{typeof(AK.accumulate),typeof(AK.reduce)}, Tuple{Op,Vec}, 0),
    (typeof(AK.accumulate!), Tuple{Op,Vec,Vec}, 2),
    (typeof(AK.mapreduce), Tuple{Any,Op,Vec}, 0),
    (typeof(Core.kwcall), BackendMap, 0),
    (typeof(AK.mapreducedim!), DimPos, 3),
    (typeof(Core.kwcall), Dim, 5),
    (typeof(Core.kwcall), Items, 0))
    @eval begin
        SG.is_opaque(::$F, ::Type{<:$A}) = true
        SG.modifies(::$F, ::Type{<:$A}) = $(i == 0 ? () : (i,))
        SG.augmented_rule(c::ReverseConfig, f::$F, args::$A, sh::Tuple) = record_operation(
            c, f, args, sh, $i)
        SG.reverse_rule(::ReverseConfig, f::$F, dy, tape, args::$A, sh::Tuple) = back(
            f, dy, tape, args, $i)
    end
end

# AK's device plan is already resolved here, including when dims is dynamic.
const DeviceSetup = NamedTuple{N,<:Tuple{AK.Plan{B,AK.BlockReduce,S},Vararg}} where {N,B,S}
const RunArgs = Tuple{Any,Any,Union{AbstractGPUArray,IndexSource},
    DeviceSetup,Any,NamedTuple}
const Run = typeof(AK.mapreduce_run)
SG.is_opaque(::Run, ::Type{<:RunArgs}) = true
SG.is_inactive_type(::Type{AK.BlockReduce}) = true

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

finish(op, init, partial) = AK.finish(op, init, nothing, 0, partial)
function SG.augmented_rule(c::ReverseConfig, ::Run, args::RunArgs, sh::Tuple)
    f, op, src, s, init, bufs = args
    dim = haskey(s, :rdims)
    dim && SG.by_value(c, 5) && throw(ArgumentError("Active init with dims is unsupported"))
    Base.issingletontype(typeof(op)) && !SG.by_value(c, 1) &&
        (sh[1] === nothing || sh[1] isa typeof(f)) ||
        throw(ArgumentError("Expected a stateless operator and no active scalar captures"))
    p = s.plan
    b = Recording(p.backend, c, IdDict{Any,Any}(f => sh[1], src => sh[3]), Any[])
    plan = AK.Plan(b, p.alg, p.sizes)
    y = AK.mapreduce_run(f, op, src, (; s..., plan), dim ? init : AK.NoInit(), bufs)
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
end
