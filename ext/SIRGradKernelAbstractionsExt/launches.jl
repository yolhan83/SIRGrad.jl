#=============================================================================
 KernelAbstractions

 A kernel of `@kernel` is an ordinary function too, that receives the place of its item in a context. Its launch hides types
 from the compiler on purpose, to save compilation time: the rule is on the whole launch, instead of `KI.call_kernel` (see
 `SIRGradKernelInterfaceExt.jl`).
=============================================================================#
# KernelAbstractions has rules of `EnzymeRules` for its launches, which need the compiler of Enzyme
SIRGrad._is_ignored_rule(::KA.Kernel, @nospecialize(argtypes)) = true
# A kernel has a derivative through what its function captures. The size of its groups, in its type, may not be known.
function SIRGrad.is_inactive_type(::Type{T}) where {T<:KA.Kernel}
    T === Union{} && return true
    # The same kernel with two sizes of groups, chosen by a branch
    T isa Union && return SIRGrad.is_inactive_type(T.a) && SIRGrad.is_inactive_type(T.b)
    F = Base.unwrap_unionall(T).parameters[4]
    return F isa Type && SIRGrad.is_inactive_type(F)
end

# `@private`, a memory of each item, only exists here: see `src/compiler/kernel_memory.jl`
const _KernelInterfaceExt = Base.get_extension(SIRGrad, :SIRGradKernelInterfaceExt)
Base.Experimental.@overlay _KernelInterfaceExt.DEVICE @inline function KA.Scratchpad(
        ctx, ::Type{T}, ::Val{S}) where {T,S}
    return SIRGrad.private_array(T, Val((S...,)))
end
function _memory(config::SIRGradConfig, kernel::KA.Kernel, context, args::Tuple)
    return kernel_memory(
        config, _KernelInterfaceExt._methods(KA.backend(kernel)),
        _signature(kernel, context, args))
end
# The keyword arguments of a launch with the groups of the kernel itself: those of its derivative must be the same when its
# items wait for each other. KernelAbstractions gives to a kernel without a size of groups the size that it finds the best.
function _with_groups(kernel::KA.Kernel, kw::NamedTuple, context, args::Tuple)
    KA.workgroupsize(kernel) <: KA.NDIteration.DynamicSize &&
        get(kw, :workgroupsize, nothing) === nothing || return kw
    backend, range = KA.backend(kernel), KA.ndrange(context)
    _, types = KA.prepare_arguments(backend, kernel.f, context, args)
    compiled = KI.kernel_function(backend, kernel.f, types)
    size = KI.launch_configuration(compiled; nitems = length(range)).workgroupsize
    size = KA.launch_workgroupsize(backend, context.launch, size, Base.size(range))
    return merge(kw, (; workgroupsize = size))
end
# How many items and groups run, with those that complete the last groups
function _counts(context)
    space = KA.__iterspace(context)
    groups = length(KA.NDIteration.blocks(space))
    return groups * length(KA.NDIteration.workitems(space)), groups
end

# The kernel launched. A launch may tell in the type of the context that no item is out of the range: the derivative is made
# once, for the context that checks.
struct ContextKernel{K}
    kernel::K
end
SIRGrad.Adapt.@adapt_structure ContextKernel
Base.nameof(k::ContextKernel) = nameof(k.kernel)
@inline function (k::ContextKernel)(ctx, args::Tuple, dargs::Tuple)
    # KernelAbstractions asks which arguments are `@Const`
    ctx isa KA.ConstArgs && return nothing
    return k.kernel((_checked(ctx), args...), (nothing, dargs...))
end
@inline _checked(ctx::KA.CompilerMetadata{N,KA.DynamicCheck}) where {N} = ctx
@inline function _checked(ctx::KA.CompilerMetadata{N}) where {N}
    KA.CompilerMetadata{N,KA.DynamicCheck}(
        ctx.ndrange, ctx.iterspace; ctx.launch, ctx.subgroups)
end

function _launch(
        config::SIRGradConfig, kw::NamedTuple, kernel::KA.Kernel, args::Tuple, dkernel, dargs)
    f = kernel.f
    df = dkernel === nothing ? nothing :
         from_directions(
        config, map(d -> d === nothing ? nothing : d.f,
            directions(config, SIRGrad.full_tangent(config, kernel, dkernel))))
    launcher = _KALauncher(kernel, kw)
    tan = SIRGrad._pack_launch_tan(config, f, args, df, dargs)
    SIRGrad._gpu_fwd_launch(launcher, SIRGrad._LaunchNode(config, (f, args), tan))
    return nothing, nothing
end
# The arguments of a launch, followed by the memory that the kernel makes
function _with_memory(
        config::SIRGradConfig, kw::NamedTuple, kernel::KA.Kernel, args::Tuple, df, ds::Tuple)
    unchanged = (kernel.f, args, df, ds, kw)
    context = _context(kernel, kw)
    context === nothing && return unchanged
    sites, uses_groups = _memory(config, kernel, context, args)
    uses_groups || return unchanged
    kw = _with_groups(kernel, kw, context, args)
    isempty(sites) && return kernel.f, args, df, ds, kw
    backend = KA.backend(kernel)
    arrays = new_memory((E, n) -> SIRGrad.device_array(backend, E, n), sites,
        _counts(_context(kernel, kw)::KA.CompilerMetadata)...)
    return KernelWithMemory(kernel.f), (args..., arrays),
    wrapped_tangent(KernelWithMemory, config, df), (ds..., new_tangents(config, arrays)), kw
end
function _derivative(
        config::SIRGradConfig, kw::NamedTuple, kernel::KA.Kernel, args::Tuple, dxs::Tuple)
    context = _context(kernel, kw)
    context === nothing && return nothing
    return SIRGrad.device_derivative(
        config, KA.backend(kernel), _signature(kernel, context, args), map(!isnothing, dxs))
end
# The context of a launch, `nothing` when no item is asked
function _context(kernel::KA.Kernel, kw::NamedTuple)
    skip, ndrange, workgroupsize, space = KA.launch_setup(
        kernel, get(kw, :ndrange, nothing), get(kw, :workgroupsize, nothing))
    skip && return nothing
    return _checked(KA.mkcontext(
        kernel, ndrange, space, KA.select_launch(kernel, workgroupsize, space)))
end
function _signature(kernel::KA.Kernel, context, args::Tuple)
    on_device(x) = Core.Typeof(kernel_arrays(KI.argconvert(KA.backend(kernel), x)))
    return Tuple{on_device(kernel.f),on_device(context),map(on_device, args)...}
end
# Without derivative
for f in (_derivative, _context, _memory, _with_groups, _counts, _signature)
    @eval SIRGrad.forward_rule(::typeof($f), xs::Tuple, dxs::Tuple) = ($f(xs...), nothing)
    @eval SIRGrad.is_opaque(::typeof($f), ::Type{<:Tuple}) = true
end
const _Launch = Tuple{KA.Kernel,Tuple}
const _KwLaunch = Tuple{NamedTuple,typeof(KA.launch_tuple),KA.Kernel,Tuple}
function SIRGrad.forward_rule(
        config::SIRGradConfig, ::typeof(KA.launch_tuple), xs::_Launch, dxs::Tuple)
    return _launch(config, (;), xs..., dxs...)
end
function SIRGrad.forward_rule(
        config::SIRGradConfig, ::typeof(Core.kwcall), xs::_KwLaunch, dxs::Tuple)
    return _launch(config, xs[1], xs[3], xs[4], dxs[3], dxs[4])
end
# What a launch writes: the arrays of its arguments, and those that the function captures
SIRGrad.modifies(::typeof(KA.launch_tuple)) = (1, 2)
SIRGrad.modifies(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = (3, 4)
SIRGrad.is_opaque(::typeof(KA.launch_tuple), ::Type{<:_Launch}) = true
SIRGrad.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = true

#=
 Reverse mode. The rule is on the call of the kernel itself, `kernel(args...; kw...)`: it receives the shadow of each argument.
=#

# The items that complete the last group run too: others may wait for them, or `unsafe_indices=true` lets them work. The code of
# KernelAbstractions checks which items are in the range, when it must.
struct ContextPass{P}
    pass::P
end
SIRGrad.Adapt.@adapt_structure ContextPass
Base.nameof(k::ContextPass) = nameof(k.pass)
@inline function (k::ContextPass)(ctx, args::Vararg{Any,N}) where {N}
    ctx isa KA.ConstArgs && return nothing
    return k.pass((_checked(ctx),), SIRGrad.device_item(), args...)
end

const _KwCall = Tuple{NamedTuple,KA.Kernel,Vararg}
struct _KALauncher{K,KW}
    kernel::K
    kw::KW
end
SIRGrad.EnzymeCore.EnzymeRules.inactive_type(::Type{<:_KALauncher}) = true
@inline function (l::_KALauncher)(pass, xs::Tuple)
    KA.launch_tuple(similar(l.kernel, ContextPass(pass)), xs; l.kw...)
    return nothing
end
SIRGrad._wrap_pass(::_KALauncher, pass) = ContextPass(pass)
function SIRGrad._launch_device_kernel(l::_KALauncher, f, args::Tuple)
    KA.launch_tuple(similar(l.kernel, f), args; l.kw...)
    return nothing
end
function SIRGrad._prepare_forward_step(l::_KALauncher, config::SIRGradConfig, f0, df0,
        args0::Tuple, dargs0::Tuple)
    ds = argument_tangents(config, args0, dargs0)
    has_types = any(x -> x isa Type, args0)::Bool
    f, df, args = hold_types(f0, df0, args0, config)
    kernel = similar(l.kernel, f)
    kw = l.kw
    context = _context(kernel, kw)
    context === nothing && return nothing
    sites, uses_groups = _memory(config, kernel, context, args)
    primal_arrays, primal_darrays = nothing, nothing
    if uses_groups
        kw = _with_groups(kernel, kw, context, args)
        if !isempty(sites)
            backend = KA.backend(kernel)
            primal_arrays = new_memory(
                (E, n) -> SIRGrad.device_array(backend, E, n), sites,
                _counts(_context(kernel, kw)::KA.CompilerMetadata)...)
            primal_darrays = new_tangents(config, primal_arrays)
            f = KernelWithMemory(f)
            args = (args..., primal_arrays)
            df = wrapped_tangent(KernelWithMemory, config, df)
            ds = (ds..., primal_darrays)
        end
    end
    kernel = similar(kernel, f)
    deriv = _derivative(config, kw, kernel, args, (df, nothing, ds...))
    deriv === nothing && return nothing
    plan = SIRGrad._ForwardStepPlan(
        deriv, f0, args0, df, ds, has_types, primal_arrays, primal_darrays, ContextKernel)
    return _KALauncher(kernel, kw), plan,
    (ContextKernel(ForwardKernel(deriv, f, df)), (args, ds))
end
_ka_callable(k) = k.f
function _reverse_call(config::ReverseConfig, args::Tuple, shadows::Tuple)
    shadows[2] isa Union{Nothing,KA.Kernel} && !by_value(config, 2) || throw(ArgumentError(
        "SIRGrad reverse mode cannot differentiate a kernel whose function captures a number that depends on the differentiated arguments. Pass this number as an argument of the kernel."))
    kernel = args[2]
    return SIRGrad.kernel_call(
        _KALauncher(kernel, args[1]), KA.backend(kernel), _ka_callable, config, args, shadows)
end
function _record_setup(config::ReverseConfig, args::Tuple, call)
    kw, kernel = args[1], args[2]
    context = _context(kernel, kw)
    context === nothing && return nothing
    kernel = similar(kernel, call.f)
    sites, _ = _memory(config.ad, kernel, context, call.xs)
    # The two passes have the same groups: the second one computes again what depends on them
    kw_groups = _with_groups(kernel, kw, context, call.xs)
    if kw_groups !== kw
        kw = kw_groups
        context = _context(kernel, kw)::KA.CompilerMetadata
    end
    items, groups = _counts(context)
    call = call_with_memory(
        with_launch(call, _KALauncher(kernel, kw)), sites, items, groups)
    passes = SIRGrad.device_passes(
        config, KA.backend(kernel), _signature(similar(kernel, call.f), context, call.xs),
        (call.df === nothing ? ACT_CONST : ACT_DUPLICATED, ACT_CONST, call.activities...);
        aliased = SIRGrad._may_alias((call.f, call.xs...)))
    return call, passes, items, 1
end
@kernel_rules _KwCall _reverse_call _record_setup _ka_callable
function SIRGrad.modifies(::typeof(Core.kwcall), T::Type{<:_KwCall})
    ntuple(
        k -> k + 1, fieldcount(T) - 1)
end
SIRGrad.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwCall}) = true
SIRGrad.reads_back(::typeof(Core.kwcall), ::Type{<:_KwCall}) = false
