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
shadow(b, x) = nothing
function shadow(b, x::Function)
    haskey(b.shadows, x) && return b.shadows[x]
    SG.is_inactive_type(typeof(x)) ? nothing : SG._zero_field(x, b.shadows)
end
function shadow(b, x::AbstractArray)
    SG.is_inactive_type(typeof(x)) && return nothing
    get!(b.shadows, x) do
        x isa SubArray ? view(shadow(b, parent(x)), parentindices(x)...) : zero(x)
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
const Items = Tuple{NamedTuple{(:items,),<:Tuple{Vec}},typeof(AK.findall),Function,Vec}
const Dim = Tuple{
    NamedTuple{(:overwrite,),Tuple{Bool}},typeof(AK.mapreducedim!),Function,Op,Vec,Vec}

# An index collection has no device of its own. Its mapper may carry the active arrays.
const IndexSource = Union{AbstractRange{<:Integer},CartesianIndices,LinearIndices}
const BackendMap = Tuple{NamedTuple{(:backend,),<:Tuple{KA.Backend}},
    typeof(AK.mapreduce),Function,Op,Union{IndexSource,Vec}}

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
    mapper = explicit ? 3 : f === AK.mapreduce ? 1 : 0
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
        elseif a isa Vec
            arrays[a] = d
        end
    end
    backend = explicit ? args[1].backend :
              AK.get_backend(first(a for a in args if a isa Vec))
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
    (Predicate, Tuple{Function,Vec}, 0),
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
    (typeof(AK.mapreduce), Tuple{Function,Op,Vec}, 0),
    (typeof(Core.kwcall), BackendMap, 0),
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
end
