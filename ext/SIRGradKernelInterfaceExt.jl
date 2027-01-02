#=============================================================================
 KernelInterface

 Every kernel is launched by `KI.call_kernel`, whatever its back end. The rule of this function launches another kernel in its
 place, which computes the values and their derivatives together, with the same groups. The back end compiles it as any
 kernel: nothing here depends on it (see `src/compiler/kernels.jl`).
=============================================================================#
module SIRGradKernelInterfaceExt

using SIRGrad
import KernelInterface as KI
import Atomix
using SIRGrad: SIRGradConfig, ReverseConfig, @kernel_rules, KernelArray, by_value,
               record_kernel,
               SimilarCall, @kernel_table, _unknown,
               kernel_arrays,
               kernel_derivative, ForwardKernel, argument_tangents, full_tangent,
               directions, from_directions, zero_tangent, accumulate_tangent,
               hold_types, kernel_memory, new_memory, new_tangents, KernelWithMemory,
               wrapped_tangent,
               call_with_memory

# What the host knows of the functions of the device
@kernel_table DEVICE
# The methods that a kernel of `backend` has: those of this table, then those of its device
function _methods(backend)
    SIRGrad.kernel_methods(
        Core.MethodTable[DEVICE, SIRGrad.device_tables(backend)...])
end
for f in (:get_local_id, :get_local_size, :get_group_id, :get_num_groups)
    @eval Base.Experimental.@overlay DEVICE @noinline KI.$f(::Type{T}) where {T} = _unknown(@NamedTuple{
        x::T, y::T, z::T})
end
for f in (:get_sub_group_size, :get_max_sub_group_size, :get_num_sub_groups,
    :get_sub_group_id, :get_sub_group_local_id)
    @eval Base.Experimental.@overlay DEVICE @noinline KI.$f(::Type{T}) where {T} = _unknown(T)
end
Base.Experimental.@overlay DEVICE @noinline function KI._print(args...)
    SIRGrad._UNKNOWN[] = 2
    return nothing
end
# The items of a sub-group run these functions together. The reductions and the scans have their code in KernelInterface, made of
# shuffles: it is differentiated as any other, for any operation. Only the sum has a rule, which costs much less.
const _SHUFFLES = (KI.shfl, KI.shfl_down, KI.shfl_up, KI.shfl_xor)
const _Shuffle = Union{map(typeof, _SHUFFLES)...}
for f in _SHUFFLES
    @eval Base.Experimental.@overlay DEVICE @noinline function KI.$(nameof(f))(
            x::T, n::Integer) where {T}
        SIRGrad._UNKNOWN[] = 2
        return _unknown(T)
    end
    @eval Base.Experimental.@overlay DEVICE @noinline function KI.$(nameof(f))(
            x::T, n::Integer, width::Integer) where {T}
        SIRGrad._UNKNOWN[] = 2
        return _unknown(T)
    end
end
for (f, T) in ((:sub_group_any, Bool), (:sub_group_all, Bool), (:sub_group_ballot, UInt64))
    @eval Base.Experimental.@overlay DEVICE @noinline function KI.$f(x::Bool)
        SIRGrad._UNKNOWN[] = 2
        return _unknown($T)
    end
end

const _OfSubGroup = Union{
    _Shuffle,map(typeof,
        (KI.sub_group_reduce, KI.sub_group_any, KI.sub_group_all, KI.sub_group_ballot,
            KI.get_sub_group_size, KI.get_max_sub_group_size, KI.get_num_sub_groups,
            KI.get_sub_group_id, KI.get_sub_group_local_id))...}
_is_of_sub_group(f) = f isa _OfSubGroup
SIRGrad.depends_on_groups(::_OfSubGroup) = true
const _Position = Union{map(typeof,
    (KI.get_local_id, KI.get_local_size, KI.get_group_id, KI.get_num_groups,
        KI.get_global_id, KI.get_global_size, KI.get_sub_group_size, KI.get_max_sub_group_size,
        KI.get_num_sub_groups, KI.get_sub_group_id, KI.get_sub_group_local_id,
        SIRGrad.device_item, SIRGrad.device_group))...}
SIRGrad.is_of_the_item(::_Position) = true

@inline function SIRGrad.forward_rule(
        f::_Shuffle, xs::Tuple{Any,Vararg{Integer}}, dxs::Tuple)
    return f(xs...), dxs[1] === nothing ? nothing : f(dxs[1], Base.tail(xs)...)
end
@inline function SIRGrad.forward_rule(
        ::Val{B}, f::_Shuffle, xs::Tuple{Any,Vararg{Integer}}, dxs::Tuple) where {B}
    y = f(xs...)
    dxs[1] === nothing && return y, nothing
    return y, TangentBatch(ntuple(b -> f(dxs[1].vals[b], Base.tail(xs)...), Val(B)))
end
function SIRGrad.augmented_rule(::ReverseConfig, f::_Shuffle,
        xs::Tuple{Any,Vararg{Integer}}, dxs::Tuple)
    return f(xs...), nothing, nothing
end
# Each item adds the derivatives of those that read its value
@inline function SIRGrad.reverse_rule(config::ReverseConfig, f::_Shuffle, dy, kept,
        xs::Tuple{Any,Vararg{Integer}}, dxs::Tuple)
    args = Base.tail(xs)
    none = map(_ -> nothing, args)
    dy === nothing || !by_value(config, 1) && return (nothing, none...)
    return (_from_readers(f, dy, args...), none...)
end
@inline _add_if(condition::Bool, total, d) = condition ? accumulate_tangent(total, d) :
                                             total
@inline _lane() = KI.get_sub_group_local_id(Int32)
@inline _exists(lane::Int32) = Int32(1) <= lane <= KI.get_sub_group_size(Int32)
# The place of an item among the `width` that exchange values, from 0
@inline _segment(width::Integer) = (_lane() - Int32(1)) & (width % Int32 - Int32(1)),
width % Int32
@inline _segment() = _lane() - Int32(1), KI.get_max_sub_group_size(Int32)
# The one at the distance `offset`, on the other side, and the item itself when it had no neighbour to read
@inline function _from_readers(
        ::typeof(KI.shfl_down), dy, offset::Integer, width::Integer...)
    place, n = _segment(width...)
    d = KI.shfl_up(dy, offset, width...)
    total = _add_if(offset <= place, zero_tangent(dy), d)
    return _add_if(offset >= n - place, total, dy)
end
@inline function _from_readers(::typeof(KI.shfl_up), dy, offset::Integer, width::Integer...)
    place, n = _segment(width...)
    d = KI.shfl_down(dy, offset, width...)
    reader = offset < n - place && _exists(_lane() + offset % Int32)
    total = _add_if(reader, zero_tangent(dy), d)
    return _add_if(offset > place, total, dy)
end
@inline function _from_readers(::typeof(KI.shfl_xor), dy, mask::Integer, width::Integer...)
    d = KI.shfl_xor(dy, mask, width...)
    reader = ((_lane() - Int32(1)) ⊻ (mask % Int32)) + Int32(1)
    return _add_if(_exists(reader), zero_tangent(dy), d)
end
# Any item may have read this one, and several of them: they are looked at one after the other. Only the items of a segment may run this
# together.
@inline function _from_readers(::typeof(KI.shfl), dy, lane::Integer, width::Integer...)
    place, n = _segment(width...)
    first = _lane() - place
    sent = (KI.shuffle_source(KI.shfl, lane, width...) % Int32, dy)
    total = zero_tangent(dy)
    for k in Int32(1):n
        read, d = KI.shfl(sent, k, width...)
        # A lane without item gives any value
        total = _add_if(_exists(first + k - Int32(1)) && read == _lane(), total, d)
    end
    return total
end

# The sum of a sub-group: its derivative is the sum of the derivatives, in both modes
const _Sum = Tuple{typeof(+),Any,Vararg{Integer}}
Base.Experimental.@overlay DEVICE @noinline function KI.sub_group_reduce(
        ::typeof(+), x::T, width::Integer...) where {T}
    SIRGrad._UNKNOWN[] = 2
    return _unknown(T)
end
@inline function SIRGrad.forward_rule(::typeof(KI.sub_group_reduce), xs::_Sum, dxs::Tuple)
    y = KI.sub_group_reduce(xs...)
    dxs[2] === nothing && return y, nothing
    return y, KI.sub_group_reduce(+, dxs[2], xs[3:end]...)
end
@inline function SIRGrad.forward_rule(
        ::Val{B}, ::typeof(KI.sub_group_reduce), xs::_Sum, dxs::Tuple) where {B}
    y = KI.sub_group_reduce(xs...)
    dxs[2] === nothing && return y, nothing
    return y,
    TangentBatch(ntuple(
        b -> KI.sub_group_reduce(+, dxs[2].vals[b], xs[3:end]...), Val(B)))
end
function SIRGrad.augmented_rule(
        ::ReverseConfig, ::typeof(KI.sub_group_reduce), xs::_Sum, dxs::Tuple)
    return KI.sub_group_reduce(xs...), nothing, nothing
end
@inline function SIRGrad.reverse_rule(
        config::ReverseConfig, ::typeof(KI.sub_group_reduce), dy, kept, xs::_Sum, dxs::Tuple)
    none = map(_ -> nothing, xs[3:end])
    dy === nothing || !by_value(config, 2) && return (nothing, nothing, none...)
    return (nothing, KI.sub_group_reduce(+, dy, xs[3:end]...), none...)
end

# See `src/compiler/kernel_memory.jl`
for f in (:barrier, :sub_group_barrier)
    @eval Base.Experimental.@overlay DEVICE @inline KI.$f(args...) = SIRGrad.kernel_barrier(
        KI.$f, args...)
end
Base.Experimental.@overlay DEVICE @inline KI.localmemory(::Type{T}, ::Val{S}) where {T,S} = SIRGrad.local_array(
    T, Val((S...,)))
@inline function SIRGrad.device_item()
    i, n = KI.get_global_id(), KI.get_global_size()
    return i.x + (i.y - 1) * n.x + (i.z - 1) * n.x * n.y
end
@inline function SIRGrad.device_group()
    i, n = KI.get_group_id(), KI.get_num_groups()
    return i.x + (i.y - 1) * n.x + (i.z - 1) * n.x * n.y
end

# Atomic operations on the elements of an array
const _Element{T} = Atomix.IndexableRef{<:KernelArray{T}}
_on_device(ref) = Atomix.IndexableRef(ref.data.data, ref.indices)
@inline Atomix.modify!(ref::_Element, op::O, x, order) where {O} = Atomix.modify!(
    _on_device(ref), op, x, order)
@inline Atomix.get(ref::_Element, order) = Atomix.get(_on_device(ref), order)
@inline Atomix.set!(ref::_Element, x, order) = Atomix.set!(_on_device(ref), x, order)
@inline Atomix.replace!(ref::_Element, old, new, success, failure) = Atomix.replace!(
    _on_device(ref), old, new, success, failure)
Base.Experimental.@overlay DEVICE @noinline function Atomix.modify!(
        ref::_Element{T}, op::O, x, order) where {T,O}
    SIRGrad._UNKNOWN[] = 2
    return _unknown(Pair{T,T})
end
Base.Experimental.@overlay DEVICE @noinline function Atomix.get(
        ref::_Element{T}, order) where {T}
    return _unknown(T)
end
Base.Experimental.@overlay DEVICE @noinline function Atomix.set!(ref::_Element, x, order)
    SIRGrad._UNKNOWN[] = 2
    return nothing
end
Base.Experimental.@overlay DEVICE @noinline function Atomix.replace!(
        ref::_Element{T}, old, new, success, failure) where {T}
    SIRGrad._UNKNOWN[] = 2
    return _unknown(@NamedTuple{old::T, success::Bool})
end

# `@atomic y[i] += x`, or `-=`. `@atomic` gives the old and the new value.
const _Linear = Union{typeof(+),typeof(-)}
@inline _atomic_tangent!(dref, op, ::Nothing, order) = _atomic_tangent!(
    dref, op, zero(eltype(dref)), order)
@inline _atomic_tangent!(dref, op, dx, order) = Atomix.modify!(dref, op, dx, order)
@inline function SIRGrad.forward_rule(::typeof(Atomix.modify!),
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple)
    y = Atomix.modify!(xs...)
    return y, dxs[1] === nothing ? nothing :
    _atomic_tangent!(dxs[1], xs[2], dxs[3], xs[4])
end
@inline function SIRGrad.forward_rule(::Val{B}, ::typeof(Atomix.modify!),
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple) where {B}
    y = Atomix.modify!(xs...)
    dxs[1] === nothing && return y, nothing
    return y,
    TangentBatch(ntuple(
        b -> _atomic_tangent!(dxs[1].vals[b], xs[2],
            dxs[3] === nothing ? nothing : dxs[3].vals[b], xs[4]),
        Val(B)))
end
SIRGrad.modifies(::typeof(Atomix.modify!)) = (1,)

# What a kernel cannot do yet: print, and an atomic operation that is not a sum
function _is_unsupported(@nospecialize(call))
    F = fieldtype(call, 1)
    F === typeof(KI._print) && return true
    F in (typeof(Atomix.modify!), typeof(Atomix.get), typeof(Atomix.set!),
        typeof(Atomix.replace!)) || return false
    ref = fieldtype(call, 2)
    ref <: _Element && !SIRGrad.is_inactive_type(eltype(ref)) || return false
    return !(F === typeof(Atomix.modify!) && fieldtype(call, 3) <: _Linear)
end

function SIRGrad.device_derivative(
        config::SIRGradConfig, backend, signature::Type{<:Tuple}, active::Tuple)
    return kernel_derivative(config, _methods(backend), _is_unsupported, signature, active)
end

#=
 The function of a compiled kernel. A back end keeps it in its own object, as given in `source`, or in `f`.
=#

function _callable_field(::Type{K}) where {K}
    hasfield(K, :source) ? :source : hasfield(K, :f) ? :f : nothing
end
function _callable(kernel::KI.Kernel)
    field = _callable_field(typeof(kernel.kern))
    field === nothing && throw(ArgumentError(
        "SIRGrad cannot differentiate a kernel of the back end $(kernel.backend): its function is not found in a `$(typeof(kernel.kern))`."))
    return getfield(kernel.kern, field)
end
# A kernel has a derivative through the arrays that its function captures
function SIRGrad.is_inactive_type(::Type{KI.Kernel{B,K}}) where {B,K}
    field = _callable_field(K)
    return field === nothing || SIRGrad.is_inactive_type(fieldtype(K, field))
end

SIRGrad.is_opaque(::typeof(KI.kernel_function), ::Type{<:Tuple}) = true
function SIRGrad.is_opaque(::typeof(Core.kwcall),
        ::Type{<:Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}})
    return true
end
# The tangent of a kernel is the kernel of the tangent of its function
function _compile(config::SIRGradConfig, kw::NamedTuple, xs::Tuple, df)
    backend, f, rest... = xs
    kernel = KI.kernel_function(backend, f, rest...; kw...)
    SIRGrad.is_inactive_type(typeof(kernel)) && return kernel, nothing
    ds = map(directions(config, full_tangent(config, f, df))) do d
        KI.kernel_function(backend, d === nothing ? zero_tangent(f) : d, rest...; kw...)
    end
    return kernel, from_directions(config, ds)
end
function SIRGrad.forward_rule(
        config::SIRGradConfig, ::typeof(KI.kernel_function), xs::Tuple, dxs::Tuple)
    return _compile(config, (;), xs, dxs[2])
end
function SIRGrad.forward_rule(config::SIRGradConfig, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}, dxs::Tuple)
    return _compile(config, xs[1], xs[3:end], dxs[4])
end

function _launch(config::SIRGradConfig, kw::NamedTuple, kernel::KI.Kernel, args::Tuple,
        dkernel, dargs)
    df = dkernel === nothing ? nothing :
         from_directions(config,
        map(d -> d === nothing ? nothing : _callable(d),
            directions(config, full_tangent(config, kernel, dkernel))))
    return _start_derivative(
        config, kernel, kw, _options(config, kernel, args), _callable(kernel), df, args, dargs)
end
function _start_derivative(
        config::SIRGradConfig, kernel::KI.Kernel, kw::NamedTuple, options::NamedTuple, f, df,
        args::Tuple, dargs)
    launcher = _KILauncher(kernel, kw, options)
    tan = SIRGrad._pack_launch_tan(config, f, args, df, dargs)
    SIRGrad._gpu_fwd_launch(launcher, SIRGrad._LaunchNode(config, (f, args), tan))
    return nothing, nothing
end
# KernelInterface 0.4 has no choice of width
const _WIDTHS = isdefined(KI, :sub_group_sizes) ? KI.sub_group_sizes : Returns(())
# The width of the sub-groups that was asked for a kernel. A compiled kernel does not tell it, but the same kernel compiled again is the
# one that KernelInterface keeps.
function _options(config::SIRGradConfig, kernel::KI.Kernel, args::Tuple)
    backend, f = kernel.backend, _callable(kernel)
    held, _, xs = hold_types(f, nothing, args)
    SIRGrad.calls_any(
        config, _methods(backend), _is_of_sub_group, _signature(backend, (held, xs...))) ||
        return (;)
    types = Tuple{map(x -> Core.Typeof(KI.argconvert(backend, x)), args)...}
    KI.kernel_function(backend, f, types) === kernel && return (;)
    for sub_group_size in _WIDTHS(backend)
        KI.kernel_function(backend, f, types; sub_group_size) === kernel &&
            return (; sub_group_size)
    end
    throw(ArgumentError(
        "SIRGrad does not know how the kernel `$f` was compiled: its items work in sub-groups, whose width is not known. Give only the keyword argument `sub_group_size` to `KI.kernel_function`."))
end
# Runs `f(args...)` on the device, with the groups of `kernel`, which may depend on them
function _start(kernel::KI.Kernel, kw::NamedTuple, options::NamedTuple, f, args::Tuple)
    backend = kernel.backend
    compiled = KI.kernel_function(
        backend, f, Tuple{map(x -> typeof(KI.argconvert(backend, x)), args)...}; options...)
    groups, items = _geometry(kernel, compiled, kw)
    others = Base.structdiff(kw, _Geometry)
    KI.call_kernel(compiled, args; numgroups = groups, workgroupsize = items, others...)
    return nothing
end
# The derivative of a derivative: the same launch, without reading the code of the back end that compiles it
function SIRGrad.forward_rule(
        config::SIRGradConfig, ::typeof(_start), xs::Tuple, dxs::Tuple)
    kernel, kw, options, f, args = xs
    return _start_derivative(
        config, kernel, kw, options, f, full_tangent(config, f, dxs[4]), args, dxs[5])
end
SIRGrad.modifies(::typeof(_start)) = (4, 5)
SIRGrad.is_opaque(::typeof(_start), ::Type{<:Tuple}) = true
function _derivative(config::SIRGradConfig, backend, xs::Tuple, dxs::Tuple)
    return SIRGrad.device_derivative(
        config, backend, _signature(backend, xs), map(!isnothing, dxs))
end
function _memory(config::SIRGradConfig, backend, xs::Tuple)
    return kernel_memory(config, _methods(backend), _signature(backend, xs))
end
function _signature(backend, xs::Tuple)
    Tuple{map(
        x -> Core.Typeof(kernel_arrays(KI.argconvert(backend, x))), xs)...}
end
function _geometry(kernel::KI.Kernel, compiled::KI.Kernel, kw::NamedTuple)
    groups, items = KI.launch_geometry(
        kernel, get(kw, :numgroups, ()), get(kw, :workgroupsize, ()),
        get(kw, :ndrange, ()), get(kw, :max_work_group_size, typemax(Int)))
    limit = KI.max_work_group_size(compiled)
    prod(items) <= limit || throw(ArgumentError(
        "the derivative of this kernel can only be launched with groups of $limit items, not $(prod(items)): give a smaller `workgroupsize`."))
    return groups, items
end
const _Geometry = NamedTuple{(:numgroups, :workgroupsize, :ndrange, :max_work_group_size)}
const _Launch = Tuple{KI.Kernel,Tuple}
const _KwLaunch = Tuple{NamedTuple,typeof(KI.call_kernel),KI.Kernel,Tuple}
function SIRGrad.forward_rule(
        config::SIRGradConfig, ::typeof(KI.call_kernel), xs::_Launch, dxs::Tuple)
    return _launch(config, (;), xs..., dxs...)
end
function SIRGrad.forward_rule(
        config::SIRGradConfig, ::typeof(Core.kwcall), xs::_KwLaunch, dxs::Tuple)
    return _launch(config, xs[1], xs[3], xs[4], dxs[3], dxs[4])
end
# What a launch writes: the arrays of its arguments, and those that the function captures
SIRGrad.modifies(::typeof(KI.call_kernel)) = (1, 2)
SIRGrad.modifies(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = (3, 4)
SIRGrad.is_opaque(::typeof(KI.call_kernel), ::Type{<:_Launch}) = true
SIRGrad.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = true

# The functions of a launch that have no derivative. Their code asks the back end, and is not read.
for f in (KI.argument_types, KI.get_backend, KI.synchronize,
    _derivative, _memory, _geometry, _options, _signature)
    @eval SIRGrad.forward_rule(::typeof($f), xs::Tuple, dxs::Tuple) = ($f(xs...), nothing)
    @eval SIRGrad.is_opaque(::typeof($f), ::Type{<:Tuple}) = true
    @eval function SIRGrad.reverse_rule(
            ::ReverseConfig, ::typeof($f), dy, kept, args::Tuple, shadows::Tuple)
        return map(_ -> nothing, args)
    end
end

#=
 Reverse mode. The rule is on the call of the kernel itself, `kernel(args...; kw...)`: it receives the shadow of each argument.
=#

# The function of a kernel, and its shadow, are found in the kernel and in its shadow
function SIRGrad.classify_type(::Type{KI.Kernel{B,K}}) where {B,K}
    return SIRGrad.is_inactive_type(KI.Kernel{B,K}) ? ACT_CONST : ACT_DUPLICATED
end
function _compile_reverse(kw::NamedTuple, xs::Tuple, by_value::Bool, df)
    kernel = KI.kernel_function(xs...; kw...)
    SIRGrad.is_inactive_type(typeof(kernel)) && return kernel, nothing, nothing
    df === nothing && !by_value && return kernel, zero_kernel(kernel, kw, xs), nothing
    SIRGrad.classify_type(typeof(xs[2])) == ACT_DUPLICATED || throw(ArgumentError(
        "SIRGrad reverse mode cannot differentiate a kernel whose function captures a number that depends on the differentiated arguments. Pass this number as an argument of the kernel."))
    return kernel, KI.kernel_function(xs[1], df, xs[3:end]...; kw...), nothing
end
# The function captures arrays, of which none has a derivative
function zero_kernel(kernel, kw, xs)
    KI.kernel_function(
        xs[1], SIRGrad.make_shadow(xs[2]), xs[3:end]...; kw...)
end
# The kernel holds the arrays that its function captures: what it writes is seen through them
struct _Holder{F}
    f::F
end
function SIRGrad.behaves_like(::typeof(KI.kernel_function), T::Type{<:Tuple})
    SimilarCall(
        Tuple{Type{_Holder},fieldtype(T, 2)}, 2)
end
function SIRGrad.behaves_like(::typeof(Core.kwcall),
        T::Type{<:Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}})
    return SimilarCall(Tuple{Type{_Holder},fieldtype(T, 4)}, 4)
end
const _KwCompile = Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}
function SIRGrad.augmented_rule(config::ReverseConfig, ::typeof(KI.kernel_function),
        xs::Tuple, dxs::Tuple)
    return _compile_reverse((;), xs, by_value(config, 2), dxs[2])
end
function SIRGrad.augmented_rule(
        config::ReverseConfig, ::typeof(Core.kwcall), xs::_KwCompile, dxs::Tuple)
    return _compile_reverse(xs[1], xs[3:end], by_value(config, 4), dxs[4])
end
function SIRGrad.reverse_rule(::ReverseConfig, ::typeof(KI.kernel_function), dy, kept,
        xs::Tuple, dxs::Tuple)
    return map(_ -> nothing, xs)
end
function SIRGrad.reverse_rule(::ReverseConfig, ::typeof(Core.kwcall), dy, kept,
        xs::_KwCompile, dxs::Tuple)
    return map(_ -> nothing, xs)
end

function SIRGrad.device_passes(config::ReverseConfig, backend, signature::Type{<:Tuple},
        activities::Tuple; aliased::Bool = true)
    return SIRGrad.kernel_passes(
        config, _methods(backend), _is_unsupported, signature, activities; aliased)
end
@inline function SIRGrad.device_overflow!(counts, i::Int)
    Atomix.set!(Atomix.IndexableRef(counts, (i,)), Int32(1), Atomix.monotonic)
    return nothing
end
@inline function SIRGrad.device_atomic_add!(a, x, i::Int)
    Atomix.modify!(Atomix.IndexableRef(a, (i,)), +, x, Atomix.monotonic)
    return nothing
end
Base.Experimental.@overlay DEVICE @noinline function SIRGrad.atomic_add!(
        a::KernelArray, x, i::Int)
    SIRGrad._UNKNOWN[] = 2
    return nothing
end

# `y[i] += x`: the derivative of `y[i]` is also that of `x`. The old and the new value may be used too.
function SIRGrad.augmented_rule(::ReverseConfig, ::typeof(Atomix.modify!),
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple)
    return Atomix.modify!(xs...), nothing, nothing
end
@inline function SIRGrad.reverse_rule(
        config::ReverseConfig, ::typeof(Atomix.modify!), dy, kept,
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple)
    dref = dxs[1]
    dref === nothing && return map(_ -> nothing, xs)
    a, i = dref.data, dref.indices
    dnew = @inbounds a[i...]
    if dy !== nothing
        dnew += dy.second
        SIRGrad.atomic_add!(a, dy.first + dy.second, SIRGrad._linear_index(a, i...))
    end
    return (nothing, nothing, by_value(config, 3) ? xs[2](dnew) : nothing, nothing)
end

# What runs on the device: the passes receive the number of the item
struct ItemPass{P}
    pass::P
end
SIRGrad.Adapt.@adapt_structure ItemPass
Base.nameof(k::ItemPass) = nameof(k.pass)
@inline function (k::ItemPass)(args::Vararg{Any,N}) where {N}
    return k.pass((), SIRGrad.device_item(), args...)
end

const _KwCall = Tuple{NamedTuple,KI.Kernel,Vararg}
struct _KILauncher{K,KW,O}
    kernel::K
    kw::KW
    options::O
end
SIRGrad.EnzymeCore.EnzymeRules.inactive_type(::Type{<:_KILauncher}) = true
@inline function (l::_KILauncher)(pass, xs::Tuple)
    return _start(l.kernel, l.kw, l.options, ItemPass(pass), xs)
end
SIRGrad._wrap_pass(::_KILauncher, pass) = ItemPass(pass)
function SIRGrad._launch_device_kernel(l::_KILauncher, f, args::Tuple)
    return _start(l.kernel, l.kw, l.options, f, args)
end
function SIRGrad._prepare_forward_step(l::_KILauncher, config::SIRGradConfig, f0, df0,
        args0::Tuple, dargs0::Tuple)
    ds = argument_tangents(config, args0, dargs0)
    has_types = any(x -> x isa Type, args0)::Bool
    f, df, args = hold_types(f0, df0, args0, config)
    backend = l.kernel.backend
    sites, _ = _memory(config, backend, (f, args...))
    primal_arrays, primal_darrays = nothing, nothing
    if !isempty(sites)
        groups, items = map(prod, _geometry(l.kernel, l.kernel, l.kw))
        primal_arrays = new_memory(
            (E, n) -> SIRGrad.device_array(backend, E, n), sites, groups * items, groups)
        primal_darrays = new_tangents(config, primal_arrays)
        args, ds = (args..., primal_arrays), (ds..., primal_darrays)
        f, df = KernelWithMemory(f), wrapped_tangent(KernelWithMemory, config, df)
    end
    deriv = _derivative(config, backend, (f, args...), (df, ds...))
    plan = SIRGrad._ForwardStepPlan(
        deriv, f0, args0, df, ds, has_types, primal_arrays, primal_darrays, identity)
    return l, plan, (ForwardKernel(deriv, f, df), (args, ds))
end
function _reverse_call(config::ReverseConfig, args::Tuple, shadows::Tuple)
    kernel = args[2]
    return SIRGrad.kernel_call(
        _KILauncher(kernel, args[1], (;)), kernel.backend, _callable, config, args, shadows)
end
function _record_setup(config::ReverseConfig, args::Tuple, call)
    kw, kernel = args[1], args[2]
    groups, items = _geometry(kernel, kernel, kw)
    any(iszero, groups) && return nothing
    sites, _ = _memory(config.ad, kernel.backend, (call.f, call.xs...))
    options = _options(config.ad, kernel, args[3:end])
    call = SIRGrad.with_launch(call, _KILauncher(kernel, kw, options))
    call = call_with_memory(call, sites, prod(groups) * prod(items), prod(groups))
    xs = (call.f, call.xs...)
    passes = SIRGrad.device_passes(
        config, kernel.backend, _signature(kernel.backend, xs),
        (
            call.df === nothing ? ACT_CONST : ACT_DUPLICATED, call.activities...);
        aliased = SIRGrad._may_alias(xs))
    return call, passes, prod(groups) * prod(items), 0
end
function SIRGrad.device_array(backend::KI.Backend, E::Type, n::Int)
    KI.allocate(
        backend, E, (max(n, 1),))
end
@kernel_rules _KwCall _reverse_call _record_setup _callable
function SIRGrad.modifies(::typeof(Core.kwcall), T::Type{<:_KwCall})
    ntuple(
        k -> k + 1, fieldcount(T) - 1)
end
SIRGrad.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwCall}) = true
# The forward pass records what the reverse pass needs of the arrays that the kernel writes
SIRGrad.reads_back(::typeof(Core.kwcall), ::Type{<:_KwCall}) = false

end
