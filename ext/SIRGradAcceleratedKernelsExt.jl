module SIRGradAcceleratedKernelsExt
import SIRGrad as SG
import AcceleratedKernels as AK
import KernelAbstractions as KA
import KernelInterface as KI
using SIRGrad: ReverseConfig, SIRGradConfig, AbstractGPUArray

const Vec = AbstractGPUArray{<:Union{Float32,Float64},1}
const Ranks = AbstractVector{<:Integer}

struct ForwardRecording{B,C} <: KA.Backend
    base::B
    cfg::C
    tangents::IdDict{Any,Any}
    last_dst::Base.RefValue{Any}
end
# The device passes own the outer derivatives of their tapes. The host keeps the correspondence
# between arrays and directions, including the shadows that the reverse kernels write.
struct _Outer
    forward::ForwardRecording
    numbers::Tuple
    inputs::Tuple
    saved::Tuple
end
struct _Kept
    data::Tuple
end
SG.EnzymeCore.EnzymeRules.inactive_type(::Type{_Kept}) = true

# AK still plans the operation. Only launches and device copies need a tape. `numbers` has the functions that hold numbers with a
# derivative, as `a` in `t -> a * t`, with the cotangent of these numbers.
struct Recording{B,C} <: KA.Backend
    base::B
    cfg::C
    shadows::IdDict{Any,Any}
    numbers::IdDict{Any,Any}
    launches::Vector{Any}
    outer::Union{Nothing,_Outer}
end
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
const WrappedBackend = Union{Recording,ForwardRecording}
KA.allocate(b::WrappedBackend, T::Type, dims::Tuple) = KA.allocate(b.base, T, dims)
AK.tuning(h, b::WrappedBackend, T) = AK.tuning(h, b.base, T)
# KernelInterface 0.4 gives one width, and has no choice of it
@static if isdefined(KI, :sub_group_sizes)
    KI.sub_group_sizes(b::WrappedBackend) = KI.sub_group_sizes(b.base)
else
    KI.sub_group_size(b::WrappedBackend) = KI.sub_group_size(b.base)
end
KI.supports_linear_subgroups(b::WrappedBackend) = KI.supports_linear_subgroups(b.base)
KI.supports_shuffle(b::WrappedBackend, ::Type{T}) where {T} = KI.supports_shuffle(b.base, T)
KA.supports_atomics(b::WrappedBackend) = KA.supports_atomics(b.base)

function KA.construct(b::Recording, s::KA._Size, r::KA._Size, f; kwargs...)
    kernel = KA.construct(b.base, s, r, f; kwargs...)
    return function (xs...; kw...)
        args = (values(kw), kernel, xs...)
        sh = (nothing, nothing, map(x -> shadow(b, x), xs)...)
        value = Bool[false, false,
            map((x, d) -> d === nothing && has_numbers(b, x), xs, sh[3:end])...]
        all(isnothing, sh) && !any(value) && return kernel(xs...; kw...)
        record!(b, Core.kwcall, args, sh, value)
        return nothing
    end
end
# AK puts what it receives in objects of its own, such as `vec(A)`, or a function that calls that of the user: whatever they are, the
# derivatives are those of what they hold.
has_numbers(b::Recording, x) = has_numbers(b.numbers, x)
function has_numbers(numbers, x)
    haskey(numbers, x) && return true
    _is_leaf(x) && return false
    return any(i -> has_numbers(numbers, getfield(x, i)), 1:nfields(x))
end
_is_leaf(x) = x isa Union{AbstractGPUArray,Number} || SG.is_inactive_type(typeof(x))
function shadow(b, x)
    haskey(b.shadows, x) && return b.shadows[x]
    act = SG.classify_type(typeof(x))
    # A kernel takes by value an object that only holds numbers: those that AK makes itself are constants
    act in (SG.ACT_CONST, SG.ACT_ACTIVE) && return nothing
    x isa AbstractGPUArray &&
        return b.shadows[x] = fill!(similar(x), SG._zero_bits(eltype(x)))
    d = SG._zero_field(x, b.shadows)
    return act == SG.ACT_MIXED ? Ref(d) : d
end

# The function `f` of the user, as an argument of a kernel: its numbers are passed by value, and the kernel gives back their cotangent.
# Its arrays have a shadow, in a `Ref` when it holds numbers too.
function _seed_function!(shadows::IdDict, numbers::IdDict, f, df, value::Bool)
    if value || df === nothing
        shadows[f] = nothing
    elseif df isa Ref
        _seed_fields!(shadows, f, df[])
        shadows[f] = df
    else
        _seed_fields!(shadows, f, df)
    end
    (value || df isa Ref) && (numbers[f] = nothing)
    return nothing
end
function _add_numbers!(numbers, x, g)
    (g === nothing || !has_numbers(numbers, x)) && return nothing
    if haskey(numbers, x)
        numbers[x] = SG.add_cotangent(numbers[x], g)
    else
        foreach(i -> _add_numbers!(numbers, getfield(x, i), getfield(g, i)), 1:nfields(x))
    end
    return nothing
end
# The cotangent of the numbers of `f`, as the rules give it
function _numbers_of(value::Bool, numbers, f::F, df) where {F}
    value || df isa Ref || return nothing
    zero = SG._rgrad_part(f, nothing)
    return SG.add_cotangent(zero, get(numbers, f, nothing))::typeof(zero)
end
# `copyto!` would copy without the tape: the copies of AK have to be kernels, as the rest
AK.copies_by_kernel(::Recording, src) = true
function record!(b, f, args, sh, value = fill(false, length(args)))
    c = SG._reverse_config(false, value, false, b.cfg.ad)
    if b.outer !== nothing
        for ns in b.outer.numbers, x in keys(b.numbers)
            get!(ns, x, nothing)
        end
    end
    if b.outer === nothing
        y, _, tape = SG.augmented_rule(c, f, args, sh)
        tangents = nothing
    else
        t = b.outer.forward
        parts(xs) = (nothing, nothing, map(x -> tangent(t, x), xs[3:end])...)
        tangents = (parts(args), parts(sh))
        (y, _, tape), _ = SG.forward_rule(t.cfg, SG.augmented_rule, (c, f, args, sh),
            (nothing, nothing, tangents...))
        if length(args) == 12 && args[8] isa AK.Unfinished && length(args[4]) == 1
            t.last_dst[] = tangents[1][4]
        end
    end
    push!(b.launches, (c, f, tape, args, sh, tangents))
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
function tangent(b::ForwardRecording, x)
    haskey(b.tangents, x) && return b.tangents[x]
    SG.is_inactive_type(typeof(x)) && return nothing
    x isa AbstractGPUArray && return b.tangents[x] = SG.from_directions(b.cfg,
        ntuple(_ -> fill!(similar(x), SG._zero_bits(eltype(x))), b.cfg.width))
    _is_leaf(x) && return nothing
    ds = ntuple(i -> tangent(b, getfield(x, i)), nfields(x))
    all(isnothing, ds)::Bool && return nothing
    return SG.from_directions(b.cfg,
        ntuple(b.cfg.width) do k
            x isa AbstractArray ? _array_tangent(b, x, k) :
            SG.StructTangent{typeof(x)}(
                map(d -> d === nothing ? nothing : SG.directions(b.cfg, d)[k], ds))
        end)
end
# The same wrapper around the tangents of the arrays, which are known here
function _array_tangent(b::ForwardRecording, x::AbstractArray, k::Int)
    known = IdDict{Any,Any}(a => SG.directions(b.cfg, d)[k]
    for (a, d) in b.tangents if a isa AbstractGPUArray && d !== nothing)
    return SG._zero_field(x, known)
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

function _is_inactive_op(f, args, op_f)
    has_items = f === Core.kwcall && op_f === AK.findall && haskey(args[1], :items)
    return (op_f isa Predicate && !has_items) || op_f === AK.sortperm ||
           op_f === AK.sortperm!
end
function _mapper_index(f, op_f)
    op_f === AK.mapreduce || op_f === AK.mapreducedim! ?
    (f === Core.kwcall ? 3 : 1) : 0
end
# The position of a broadcast that is reduced, which the kernels read through the indices of its elements
function _source_index(f, op_f, args)
    op_f === AK.mapreducedim! || return 0
    i = f === Core.kwcall ? 6 : 4
    return args[i] isa Base.Broadcast.Broadcasted ? i : 0
end
function _device_backend(explicit::Bool, args, arrays::IdDict{Any,Any})
    backend = explicit ? args[1].backend :
              AK.get_backend(first(a for a in keys(arrays) if a isa AbstractGPUArray))
    AK.runs_threads(backend) && throw(ArgumentError("Expected an AK device backend"))
    return backend
end
function _run_ak(f, args, op_f, explicit::Bool, b::WrappedBackend)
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
function _reduction_dst(b::Recording)
    isempty(b.launches) && throw(ArgumentError("AK reduced on the host"))
    _, _, _, xs, ds, _ = last(b.launches)
    length(xs) == 12 && xs[8] isa AK.Unfinished && length(xs[4]) == 1 ||
        throw(ArgumentError("Unexpected AK reduction finish"))
    return ds[4]
end

function record_operation(cfg, f, args, sh, dest, outer = nothing)
    op_f = f === Core.kwcall ? args[2] : f
    if _is_inactive_op(f, args, op_f)
        saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
        return f(args...), nothing, _Kept((nothing, saved, nothing))
    end
    explicit = f === Core.kwcall && args isa BackendMap
    if f === Core.kwcall && !explicit && SG.by_value(cfg, 1)
        throw(ArgumentError("Active scalar keyword arguments in AK operations are unsupported"))
    end
    mapper, source = _mapper_index(f, op_f), _source_index(f, op_f, args)
    arrays, numbers = IdDict{Any,Any}(), IdDict{Any,Any}()
    f === Core.kwcall && !explicit && _seed_kw_rev!(arrays, args[1], sh[1])
    inputs, m = args, nothing
    if source != 0
        m, x = _seed_source!(arrays, numbers, args[mapper], sh[mapper], args[source],
            sh[source], SG.by_value(cfg, mapper), SG.by_value(cfg, source))
        inputs = Base.setindex(Base.setindex(args, m, mapper), x, source)
    end
    for (i, (a, d)) in enumerate(zip(args, sh))
        source != 0 && i in (mapper, source) && continue
        if i == mapper
            # Reuse the caller's shadow, including shared arrays captured by the mapper.
            _seed_function!(arrays, numbers, a, d, SG.by_value(cfg, i))
        elseif a isa AbstractArray && !(a isa IndexSource)
            _seed_array!(arrays, a, d)
        elseif !(f === Core.kwcall && i == 1) && (SG.by_value(cfg, i) || d !== nothing)
            throw(ArgumentError("Active non-array arguments are unsupported by this AK adapter"))
        end
    end
    b = Recording(
        _device_backend(explicit, args, arrays), cfg, arrays, numbers, Any[], outer)
    saved = dest != 0 && SG.must_restore(cfg) ? copy(args[dest]) : nothing
    y = _run_ak(f, inputs, op_f, explicit, b)
    return y, shadow(b, y), _Kept((b, saved, m))
end
function back(c, f, dy, tape, args, sh, dest, ddy = nothing)
    b, saved, m = tape.data
    _replay!(f, dy, b, args, ddy)
    i = m === nothing ? 0 : _source_index(f, f === Core.kwcall ? args[2] : f, args)
    dsrc = i == 0 ? nothing :
           _source_numbers!(b, m, args[i], sh[i], SG.by_value(c, i))
    saved === nothing || copyto!(args[dest], saved)
    if saved !== nothing && b !== nothing && b.outer !== nothing
        t = b.outer.forward
        for (d, old) in zip(SG.directions(t.cfg, tangent(t, args[dest])), b.outer.saved)
            old === nothing || copyto!(d, old)
        end
    end
    mapper = _mapper_index(f, f === Core.kwcall ? args[2] : f)
    function result(numbers)
        ntuple(Val(length(args))) do k
            k == mapper ? _numbers_of(SG.by_value(c, k), numbers, args[k], sh[k]) :
            k == i ? dsrc : nothing
        end
    end
    b === nothing && return map(_ -> nothing, args), nothing
    return result(b.numbers), _grad_tangents(b, result)
end

function _grad_tangents(b, result)
    b.outer === nothing && return nothing
    lanes = map(result, b.outer.numbers)
    return map((ds...) -> SG.from_directions(b.outer.forward.cfg, ds), lanes...)
end

function _seed!(b, dst, dy, ddy)
    T = eltype(dst)
    seed(d) = T <: AK.Optional ? T(d, false) : d
    fill!(dst, seed(dy))
    b.outer === nothing && return
    t = b.outer.forward
    for (a, v) in zip(SG.directions(t.cfg, tangent(t, dst)), SG.directions(t.cfg, ddy))
        fill!(a, seed(v === nothing ? zero(dy) : v))
    end
end

function _replay!(f, dy, b, args, ddy)
    if b !== nothing
        if f isa Scalar || (f === Core.kwcall && args isa BackendMap)
            # The scalar comes from the final pass's one-element destination.
            _seed!(b, _reduction_dst(b), dy, ddy)
        end
        for (c, g, tape, xs, ds, tangents) in Iterators.reverse(b.launches)
            if tangents === nothing
                grads = SG.reverse_rule(c, g, nothing, tape, xs, ds)
            else
                cfg = b.outer.forward.cfg
                grads, dgrads = SG.forward_rule(cfg, SG.reverse_rule,
                    (c, g, nothing, tape, xs, ds), (
                        nothing, nothing, nothing, nothing, tangents...))
                if dgrads !== nothing
                    for (x, dg) in zip(xs, dgrads)
                        foreach((ns, d) -> _add_numbers!(ns, x, d),
                            b.outer.numbers, SG.directions(cfg, dg))
                    end
                end
            end
            foreach((x, dx) -> _add_numbers!(b.numbers, x, dx), xs, grads)
        end
    end
    return nothing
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
    _is_inactive_op(f, args, op_f) && return f(args...), nothing
    explicit = f === Core.kwcall && args isa BackendMap
    mapper, source = _mapper_index(f, op_f), _source_index(f, op_f, args)
    arrays = IdDict{Any,Any}()
    f === Core.kwcall && !explicit && _seed_kw_fwd!(cfg, arrays, args[1], dargs[1])
    inputs = args
    if source != 0
        m = _bc_map(args[mapper], args[source])
        arrays[m] = _bc_fwd_tangent(cfg, m, dargs[mapper], args[source], dargs[source])
        inputs = Base.setindex(
            Base.setindex(args, m, mapper), _bc_index(args[source]), source)
    end
    for (i, (a, d)) in enumerate(zip(args, dargs))
        source != 0 && i in (mapper, source) && continue
        if i == mapper
            arrays[a] = d
        elseif a isa AbstractArray && !(a isa IndexSource)
            _seed_array!(arrays, a, d, x -> _parent_tangent(cfg, x))
        elseif !(f === Core.kwcall && i == 1) && d !== nothing
            throw(ArgumentError("Active non-array arguments are unsupported by this AK adapter"))
        end
    end
    b = ForwardRecording(
        _device_backend(explicit, args, arrays), cfg, arrays, Ref{Any}(nothing))
    y = _run_ak(f, inputs, op_f, explicit, b)
    if f isa Scalar || explicit
        return y, _scalar_tangent(cfg, b.last_dst[])
    end
    return y, tangent(b, y)
end

function _outer(cfg, args, sh, dxs, mapper, dest)
    # A broadcast is folded into the mapper before launch. Its leaves must keep their
    # individual directions, which cannot be recovered from the array arguments alone.
    any(x -> x isa Base.Broadcast.Broadcasted, args) && throw(ArgumentError(
        "SIRGrad forward-over-reverse does not support a lazy broadcast as an AcceleratedKernels source"))
    ts = IdDict{Any,Any}()
    inputs = SG.argument_tangents(cfg, args, dxs[3])
    shadows = SG.argument_tangents(cfg, sh, dxs[4])
    for (xs, ds) in ((args, inputs), (sh, shadows))
        for (k, (x, d)) in enumerate(zip(xs, ds))
            if x isa AbstractArray && !(x isa IndexSource)
                _seed_array!(ts, x, d, z -> _parent_tangent(cfg, z))
            elseif k == 1 && x isa NamedTuple && d !== nothing
                # Only buffers are shared with the kernels. The reverse rule checks scalar keywords.
                for name in keys(x)
                    a = getfield(x, name)
                    a isa AbstractGPUArray || continue
                    ts[a] = SG.from_directions(
                        cfg, map(v -> getfield(v, name), SG.directions(cfg, d)))
                end
            elseif k == mapper && x !== nothing
                ts[x] = d
            end
        end
    end
    saved = dest == 0 ? () :
            map(x -> x === nothing ? nothing : copy(x), SG.directions(cfg, inputs[dest]))
    return _Outer(ForwardRecording(nothing, cfg, ts, Ref{Any}(nothing)),
        ntuple(_ -> IdDict{Any,Any}(), cfg.width), inputs, saved)
end
function _with_tangents(o, res)
    y, sh, kept = res
    b = kept.data[1]
    b === nothing && return res, nothing
    t = o.forward
    dy = y isa Number ? _scalar_tangent(t.cfg, t.last_dst[]) : tangent(t, y)
    return res, (dy, tangent(t, sh), nothing)
end

function _register_ak(F, A, i::Int)
    @eval begin
        SG.is_opaque(::$F, ::Type{<:$A}) = true
        SG.modifies(::$F, ::Type{<:$A}) = $(i == 0 ? () : (i,))
        SG.augmented_rule(c::ReverseConfig, f::$F, args::$A, sh::Tuple) = record_operation(
            c, f, args, sh, $i)
        function SG.reverse_rule(c::ReverseConfig, f::$F, dy, tape, args::$A, sh::Tuple)
            return first(back(c, f, dy, tape, args, sh, $i))
        end
        function SG.forward_rule(cfg::SIRGradConfig, ::typeof(SG.augmented_rule),
                xs::Tuple{ReverseConfig,$F,$A,Tuple}, dxs::Tuple)
            c, f, args, sh = xs
            outer = _outer(
                cfg, args, sh, dxs, _mapper_index(f, f === Core.kwcall ? args[2] : f),
                SG.must_restore(c) ? $i : 0)
            return _with_tangents(outer, record_operation(c, f, args, sh, $i, outer))
        end
        function SG.forward_rule(cfg::SIRGradConfig, ::typeof(SG.reverse_rule),
                xs::Tuple{ReverseConfig,$F,Any,_Kept,$A,Tuple}, dxs::Tuple)
            return back(xs..., $i, dxs[3])
        end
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

# AK's device plan is already resolved here, including when dims is dynamic: whatever its wrappers, the array is on the device.
const DeviceSetup = NamedTuple{N,<:Tuple{AK.Plan{B,AK.BlockReduce,S},Vararg}} where {N,B,S}
const RunArgs = Tuple{Any,Any,
    Union{AbstractArray,Base.Broadcast.Broadcasted},DeviceSetup,Any,NamedTuple}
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

# By row and column: an argument of a broadcast may be smaller than it, and a linear index would read outside of it
function _bc_index(bc)
    ndims(bc) == 1 ? Base.OneTo(length(bc)) :
    FlatIndices(CartesianIndices(axes(bc)))
end
function _bc_map(f, src::Base.Broadcast.Broadcasted)
    bc = Base.Broadcast.flatten(src)
    return _BCMap(f, bc.f, bc.args)
end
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
# The arrays that the function of the broadcast holds keep the shadow that they have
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
# AK reads the memory of a wrapped array, as `transpose(A)`, through its parent: both have a shadow, or neither has one
function _seed_array!(shadows::IdDict, x::AbstractArray, dx, up = parent)
    shadows[x] = dx
    x isa AbstractGPUArray && return nothing
    p = parent(x)
    p === x && return nothing
    return _seed_array!(shadows, p, dx === nothing ? nothing : up(dx), up)
end
function _parent_tangent(c::SIRGradConfig, d)
    SG.from_directions(c, map(parent, SG.directions(c, d)))
end
# What the kernels receive for the function `f` and the source `src`, whose shadows are registered
function _seed_source!(
        shadows::IdDict, numbers::IdDict, f, df, src, dsrc, value::Bool, src_value::Bool)
    if !(src isa Base.Broadcast.Broadcasted)
        _seed_array!(shadows, src, dsrc)
        _seed_function!(shadows, numbers, f, df, value)
        return f, src
    end
    m = _bc_map(f, src)
    active = value || src_value || df !== nothing || dsrc !== nothing
    dm = _bc_rev_shadow(m, f, df, src, dsrc, active)
    mixed = SG.classify_type(typeof(m)) == SG.ACT_MIXED
    _seed_function!(
        shadows, numbers, m, dm === nothing || !mixed ? dm : Ref(dm), false)
    return m, _bc_index(src)
end
# The cotangent of the numbers of `m` goes to the function of the user, and to the broadcast. The rules of the broadcasts keep that of its
# numbers in a `Ref`. Otherwise it is returned, as for any object that holds numbers.
function _source_numbers!(b::Recording, m::_BCMap, src, sh3, value::Bool)
    g = get(b.numbers, m, nothing)
    g === nothing ||
        (b.numbers[m.f] = SG.add_cotangent(get(b.numbers, m.f, nothing), getfield(g, 1)))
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
function _bc_fwd_tangent(c::SIRGradConfig, m::_BCMap, d1, src, d3)
    d1 === nothing && d3 === nothing && return nothing
    d1s, d3s = SG.directions(c, d1), SG.directions(c, SG.full_tangent(c, src, d3))
    active(x, d) = SG.is_inactive_type(typeof(x)) ? nothing : d
    return SG.from_directions(c,
        ntuple(c.width) do k
            d3s[k] === nothing &&
                return SG.StructTangent{typeof(m)}((d1s[k], nothing, nothing))
            # Flattened as the broadcast: its function may hold numbers and arrays with a derivative
            d = Base.Broadcast.flatten(d3s[k])
            SG.StructTangent{typeof(m)}((
                d1s[k], active(m.g, d.f), map(active, m.args, d.args)))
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
    # A `NamedTuple` has the shadows of the fields that have one
    dx isa Union{T,Tuple,NamedTuple} || return seen
    for i in 1:fieldcount(T)
        _seed_fields!(seen, getfield(x, i), getfield(dx, i))
    end
    return seen
end

finish(op, init, partial) = AK.finish(op, init, nothing, 0, partial)
function _record_run(c, args, sh, outer)
    f, op, src, s, init, bufs = args
    dim = haskey(s, :rdims)
    dim && SG.by_value(c, 5) && throw(ArgumentError("Active init with dims is unsupported"))
    Base.issingletontype(typeof(op)) ||
        throw(ArgumentError("Expected a stateless reduction operator"))
    shadows, numbers = IdDict{Any,Any}(), IdDict{Any,Any}()
    b = Recording(s.plan.backend, c, shadows, numbers, Any[], outer)
    p = s.plan
    plan = AK.Plan(b, p.alg, p.sizes)
    m, x = _seed_source!(
        shadows, numbers, f, sh[1], src, sh[3], SG.by_value(c, 1), SG.by_value(c, 3))
    y = AK.mapreduce_run(m, op, x, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    if dim
        result = (y, shadow(b, y), _Kept((b, m, nothing)))
        return outer === nothing ? (result, nothing) : _with_tangents(outer, result)
    end
    dst = _reduction_dst(b)
    # Differentiate the host finish separately so init participates exactly once.
    inputs = (op, init, y)
    activity = SG.is_inactive_type(typeof(init)) ? SG.ACT_CONST : SG.ACT_ACTIVE
    call = SG.called_plan(
        c, finish, inputs, (SG.ACT_CONST, SG.ACT_CONST, activity, SG.ACT_ACTIVE))
    cfg = outer === nothing ? nothing : outer.forward.cfg
    lanes = if outer === nothing
        (inputs,)
    else
        dp = _scalar_tangent(cfg, outer.forward.last_dst[])
        ds = map((di, d) -> (nothing, di, d),
            SG.directions(cfg, outer.inputs[5]), SG.directions(cfg, dp))
        (inputs, ds...)
    end
    rec = SG.record_call(
        cfg, call, finish, lanes, map(_ -> (nothing, nothing, nothing), lanes))
    result = (rec.ys[1], nothing, _Kept((b, m, (dst, call, rec))))
    return result,
    cfg === nothing ? nothing :
    (SG.from_directions(cfg, Base.tail(rec.ys)), nothing, nothing)
end
function _back_run(c, f, dy, kept, args, sh, ddy)
    b, m, host = kept.data
    di = ddi = nothing
    if host !== nothing
        dst, call, rec = host
        cfg = b.outer === nothing ? nothing : b.outer.forward.cfg
        seeds = cfg === nothing ? (dy,) : (dy, SG.directions(cfg, ddy)...)
        lanes = SG.replay_call(cfg, call, finish, rec, seeds)
        _, di, dp = lanes[1]
        ddp = cfg === nothing ? nothing :
              SG.from_directions(cfg, map(last, Base.tail(lanes)))
        ddi = cfg === nothing ? nothing :
              SG.from_directions(cfg, map(a -> a[2], Base.tail(lanes)))
        _seed!(b, dst, dp, ddp)
    end
    _replay!(f, dy, b, args, ddy)
    dsrc = m isa _BCMap ?
           _source_numbers!(b, m, args[3], sh[3], SG.by_value(c, 3)) : nothing
    df(ns) = _numbers_of(SG.by_value(c, 1), ns, args[1], sh[1])
    grads = (
        df(b.numbers), nothing, dsrc, nothing, SG.by_value(c, 5) ? di : nothing, nothing)
    b.outer === nothing && return grads, nothing
    ddf = SG.from_directions(b.outer.forward.cfg, map(df, b.outer.numbers))
    return grads,
    (ddf, nothing, nothing, nothing, SG.by_value(c, 5) ? ddi : nothing, nothing)
end
function SG.augmented_rule(c::ReverseConfig, ::Run, args::RunArgs, sh::Tuple)
    first(_record_run(c, args, sh, nothing))
end
function SG.reverse_rule(
        c::ReverseConfig, f::Run, dy, kept::_Kept, args::RunArgs, sh::Tuple)
    first(_back_run(c, f, dy, kept, args, sh, nothing))
end
function SG.forward_rule(cfg::SIRGradConfig, ::typeof(SG.augmented_rule),
        xs::Tuple{ReverseConfig,Run,RunArgs,Tuple}, dxs::Tuple)
    c, _, args, sh = xs
    return _record_run(c, args, sh, _outer(cfg, args, sh, dxs, 1, 0))
end
function SG.forward_rule(::SIRGradConfig, ::typeof(SG.reverse_rule),
        xs::Tuple{ReverseConfig,Run,Any,_Kept,RunArgs,Tuple}, dxs::Tuple)
    return _back_run(xs..., dxs[3])
end
function SG.forward_rule(c::SIRGradConfig, ::Run, args::RunArgs, dargs::Tuple)
    f, op, src, s, init, bufs = args
    dim = haskey(s, :rdims)
    dim && dargs[5] !== nothing &&
        throw(ArgumentError("Active init with dims is unsupported"))
    dargs[2] !== nothing &&
        throw(ArgumentError("Active reduction operators are unsupported by this AK adapter"))
    p = s.plan
    if src isa Base.Broadcast.Broadcasted
        m = _bc_map(f, src)
        dm = _bc_fwd_tangent(c, m, dargs[1], src, dargs[3])
        idx = _bc_index(src)
        b = ForwardRecording(p.backend, c, IdDict{Any,Any}(m => dm), Ref{Any}(nothing))
        plan = AK.Plan(b, p.alg, p.sizes)
        y = AK.mapreduce_run(m, op, idx, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    else
        tangents = IdDict{Any,Any}(f => dargs[1])
        _seed_array!(tangents, src, dargs[3], x -> _parent_tangent(c, x))
        b = ForwardRecording(p.backend, c, tangents, Ref{Any}(nothing))
        plan = AK.Plan(b, p.alg, p.sizes)
        y = AK.mapreduce_run(f, op, src, (; s..., plan), dim ? init : AK.NoInit(), bufs)
    end
    dim && return y, tangent(b, y)
    dp = _scalar_tangent(c, b.last_dst[])
    return SG.forward_call(c, finish, nothing, (op, init, y), (nothing, dargs[5], dp))
end
end
