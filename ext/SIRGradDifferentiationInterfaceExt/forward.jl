#=============================================================================
 Forward Mode: f(x, contexts...) and f!(y, x, contexts...)
=============================================================================#

DI.check_available(::SIRGrad.AutoSIRGradForward) = true
DI.inplace_support(::SIRGrad.AutoSIRGradForward) = DI.InPlaceSupported()
DI.pushforward_performance(::SIRGrad.AutoSIRGradForward) = DI.PushforwardFast()

const _DEFAULT_CHUNKSIZE = SIRGrad._AUTO_FORWARD_LIMIT

function DI.pick_batchsize(backend::SIRGrad.AutoSIRGradForward, N::Integer)
    n = Int(N)
    B = if backend.chunksize === nothing
        DI.reasonable_batchsize(n, _DEFAULT_CHUNKSIZE)
    else
        n == 0 ? 1 : max(1, min(Int(backend.chunksize), n))
    end
    return DI.BatchSizeSettings(B, n)
end

function DI.threshold_batchsize(backend::SIRGrad.AutoSIRGradForward, B::Integer)
    backend.chunksize === nothing && return backend
    return SIRGrad.AutoSIRGradForward(
        backend.chainrules_fallback, max(1, min(Int(backend.chunksize), Int(B))),
        backend.enzyme_rules, backend.chainrules_warn, backend.boxes_warn)
end

# DI's generic gradient uses a pullback with one pushforward per coordinate.
# Reuse B dense basis vectors across batches, keeping scratch space linear in n.
struct SIRGradForwardGradientPrep{SIG,P,S<:Tuple} <: DI.GradientPrep{SIG}
    _sig::Val{SIG}
    pushforward_prep::P
    seeds::S
    # Offset of the batch whose seeds are set, or -1: a call that threw leaves them set. No `try`/`finally`, which
    # SIRGrad cannot differentiate (forward over forward)
    pending::Base.RefValue{Int}
end

function DI.prepare_gradient_nokwarg(
        strict::Val, f::F, backend::SIRGrad.AutoSIRGradForward,
        x::Array{T}, contexts::Vararg{DI.Context,C}) where {F,T<:Union{Float32,Float64},C}
    sig = DI.signature(f, backend, x, contexts...; strict)
    settings = DI.pick_batchsize(backend, length(x))
    if backend.chunksize === nothing
        return _auto_gradient_prep(strict, sig, settings, f, backend, x, contexts)
    end
    return _gradient_prep(strict, sig, settings, f, backend, x, contexts)
end

# Only retry a failed preparation. No evaluations or seed writes are replayed.
function _auto_gradient_prep(strict, sig, settings, f::F, backend, x, contexts) where {F}
    remaining = nothing
    while true
        try
            return _gradient_prep(strict, sig, settings, f, backend, x, contexts)
        catch err
            err isa SIRGrad.EnzymeWidthError || rethrow()
            n = length(x)
            if remaining === nothing
                remaining = filter(w -> w <= n, err.available)
                sort!(remaining; by = w -> (cld(n, w), w))
            else
                intersect!(remaining, err.available)
            end
            isempty(remaining) && throw(ArgumentError(
                "No common automatic batch width for this gradient. " *
                sprint(showerror, err)))
            settings = DI.BatchSizeSettings(popfirst!(remaining), n)
        end
    end
end

function _gradient_prep(strict, sig, settings, f::F, backend, x, contexts) where {F}
    seeds = _gradient_seeds(settings, x)
    p = DI.prepare_pushforward_nokwarg(strict, f, backend, x, seeds, contexts...)
    return SIRGradForwardGradientPrep(sig, p, seeds, Ref(-1))
end

function _gradient_seeds(::DI.BatchSizeSettings{B}, x) where {B}
    ntuple(_ -> zeros(eltype(x), size(x)), Val(B))
end

# For a call with another size than that of the preparation, which keeps its own.
# Only allocates fresh zero seed buffers; mark inactive so forward mode sees no spurious dependency on `x`.
@noinline function _other_seeds(seeds::NTuple{B,A}, x)::NTuple{B,A} where {B,A}
    return ntuple(_ -> zeros(eltype(x), size(x)), Val(B))
end
EnzymeCore.EnzymeRules.inactive(::typeof(_other_seeds), args...) = nothing

function _set_seeds!(seeds::NTuple{B}, offset::Int, v) where {B}
    for i in 1:min(B, length(first(seeds)) - offset)
        seeds[i][offset + i] = v
    end
    return nothing
end

function _gradient_batch(f::F, p, backend, x, seeds::NTuple{B}, offset, ctx,
        pending::Base.RefValue{Int}) where {F,B}
    _set_seeds!(seeds, offset, one(eltype(x)))
    pending[] = offset
    r = DI.value_and_pushforward(f, p, backend, x, seeds, ctx...)
    _set_seeds!(seeds, offset, zero(eltype(x)))
    pending[] = -1
    return r
end

function _forward_gradient(
        f::F, dest, prep::SIRGradForwardGradientPrep,
        backend, x, ctx, ::Val{need_value} = Val(true)) where {F,need_value}
    DI.check_prep(f, prep, backend, x, ctx...)
    # Seeds left by a call that threw
    if prep.pending[] >= 0
        _set_seeds!(prep.seeds, prep.pending[], zero(eltype(x)))
        prep.pending[] = -1
    end
    seeds = axes(first(prep.seeds)) == axes(x) ? prep.seeds :
            _other_seeds(prep.seeds, x)
    dest === nothing || axes(dest) == axes(x) || throw(DimensionMismatch("gradient size"))
    if isempty(x)
        y = f(x, _unwrap_contexts(ctx...)...)
        return y, dest === nothing ? similar(x, typeof(y)) : dest
    end
    # Later batches still need the original point.
    if dest !== nothing && Base.mightalias(dest, x)
        x = copy(x)
    end
    p = prep.pushforward_prep
    B = length(seeds)
    tangent = _tangent_prep(p)
    y, dy = _gradient_batch(
        f, need_value ? p : tangent, backend, x, seeds, 0, ctx, prep.pending)
    grad = dest === nothing ? similar(x, typeof(first(dy))) : dest
    for i in 1:min(B, length(x))
        grad[i] = dy[i]
    end
    for offset in B:B:(length(x) - 1)
        _, batch = _gradient_batch(f, tangent, backend, x, seeds, offset, ctx, prep.pending)
        for i in 1:min(B, length(x) - offset)
            grad[offset + i] = batch[i]
        end
    end
    return y, grad
end

function DI.value_and_gradient(f::F, prep::SIRGradForwardGradientPrep,
        backend::SIRGrad.AutoSIRGradForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, nothing, prep, backend, x, ctx)
end
function DI.value_and_gradient!(f::F, grad, prep::SIRGradForwardGradientPrep,
        backend::SIRGrad.AutoSIRGradForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, grad, prep, backend, x, ctx)
end
function DI.gradient(f::F, prep::SIRGradForwardGradientPrep,
        backend::SIRGrad.AutoSIRGradForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, nothing, prep, backend, x, ctx, Val(false))[2]
end
function DI.gradient!(f::F, grad, prep::SIRGradForwardGradientPrep,
        backend::SIRGrad.AutoSIRGradForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, grad, prep, backend, x, ctx, Val(false))[2]
end

# Contexts which `f` may write into come with a tangent buffer, the others have no tangent
@inline _forward_context(c::DI.Context) = SIRGrad.EnzymeCore.Const(DI.unwrap(c))
@inline _forward_context(c::Union{DI.Cache,DI.ConstantOrCache}) = DI.unwrap(c)

# `f` may return one of its caches: the result must survive the next evaluation
@inline _detach(dy, ::Tuple{Vararg{Nothing}}) = dy
@inline _detach(dy, buffers::Tuple) = _copy_tangent(dy)
@inline _detach_batch(ty::NTuple{B}, ::Tuple{Vararg{Nothing}}) where {B} = ty
@inline _detach_batch(ty::NTuple{B}, buffers::Tuple) where {B} = map(_copy_tangent, ty)

struct SIRGradOneArgPushforwardPrep{SIG,W,P<:SIRGrad.ForwardADPrep} <:
       DI.PushforwardPrep{SIG}
    _sig::Val{SIG}
    fwdprep::P
end
function SIRGradOneArgPushforwardPrep(
        _sig::Val{SIG}, ::Val{W}, fwdprep::P) where {SIG,W,P<:SIRGrad.ForwardADPrep}
    return SIRGradOneArgPushforwardPrep{SIG,W,P}(_sig, fwdprep)
end

function DI.prepare_pushforward_nokwarg(
        strict::Val,
        f::F,
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    _sig = DI.signature(f, backend, x, tx, contexts...; strict)
    W = B == 0 ? 1 : B
    fwdprep = SIRGrad.prepare_pushforward(
        f, x, map(_forward_context, contexts)...; backend = backend, width = W)
    return SIRGradOneArgPushforwardPrep(_sig, Val(W), fwdprep)
end

@inline function _tangent_prep(p::SIRGradOneArgPushforwardPrep{SIG,W}) where {SIG,W}
    return SIRGradOneArgPushforwardPrep(p._sig, Val(W), SIRGrad._tangent_prep(p.fwdprep))
end

# For another number of directions than in the preparation, with or without the value as in it
function _other_width(
        prep::SIRGradOneArgPushforwardPrep, f::F, backend, x, ctx, B) where {F}
    new = SIRGrad.prepare_pushforward(f, x, ctx...; backend = backend, width = B)
    return SIRGrad._gives_value(prep.fwdprep.plan) ? new : SIRGrad._tangent_prep(new)
end

@inline function _pushforward_step(
        prep::SIRGradOneArgPushforwardPrep, f::F, x, dx, ctx::Tuple) where {F}
    y, dy = SIRGrad.value_and_pushforward(prep.fwdprep, f, x, dx, ctx...)
    return (y, _detach(dy, prep.fwdprep.context_tangents))
end

function DI.value_and_pushforward(
        f::F,
        prep::SIRGradOneArgPushforwardPrep{SIG,W},
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    B == 0 && return (f(x, _unwrap_contexts(contexts...)...), ())
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        y, dy = SIRGrad.value_and_pushforward(prep.fwdprep, f, x, tx[1], ctx...)
        return (y, (_detach(dy, prep.fwdprep.context_tangents),))
    elseif B == W
        y, ty = SIRGrad.value_and_pushforward_batch(prep.fwdprep, f, x, tx, ctx...)
        return (y, _detach_batch(ty, prep.fwdprep.context_tangents))
    elseif W == 1
        # The value comes last: when it is `x`, which `f` modifies, `x` keeps its final content
        tangent = _tangent_prep(prep)
        rest = map(dx -> _pushforward_step(tangent, f, x, dx, ctx)[2], Base.tail(tx))
        y, dy = _pushforward_step(prep, f, x, tx[1], ctx)
        return (y, (dy, rest...))
    else
        fwdprep = _other_width(prep, f, backend, x, ctx, B)
        if B == 1
            y, dy = SIRGrad.value_and_pushforward(fwdprep, f, x, tx[1], ctx...)
            return (y, (_detach(dy, fwdprep.context_tangents),))
        else
            y, ty = SIRGrad.value_and_pushforward_batch(fwdprep, f, x, tx, ctx...)
            return (y, _detach_batch(ty, fwdprep.context_tangents))
        end
    end
end

function DI.value_and_pushforward!(
        f::F,
        ty::NTuple{B},
        prep::SIRGradOneArgPushforwardPrep{SIG,W},
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    B == 0 && return (f(x, _unwrap_contexts(contexts...)...), ty)
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        y = SIRGrad.value_and_pushforward!(prep.fwdprep, ty[1], f, x, tx[1], ctx...)[1]
        return (y, ty)
    elseif B == W
        y, _ = SIRGrad.value_and_pushforward_batch!(prep.fwdprep, ty, f, x, tx, ctx...)
        return (y, ty)
    elseif W == 1
        SIRGrad._check_forward_buffers(ty, nothing, x, tx)
        # As above
        tangent = _tangent_prep(prep).fwdprep
        foreach(
            (dy, dx) -> SIRGrad.value_and_pushforward!(tangent, dy, f, x, dx, ctx...),
            Base.tail(ty), Base.tail(tx))
        y = SIRGrad.value_and_pushforward!(prep.fwdprep, ty[1], f, x, tx[1], ctx...)[1]
        return (y, ty)
    else
        fwdprep = _other_width(prep, f, backend, x, ctx, B)
        if B == 1
            y = SIRGrad.value_and_pushforward!(fwdprep, ty[1], f, x, tx[1], ctx...)[1]
            return (y, ty)
        else
            y, _ = SIRGrad.value_and_pushforward_batch!(fwdprep, ty, f, x, tx, ctx...)
            return (y, ty)
        end
    end
end

function DI.pushforward(
        f::F,
        prep::SIRGradOneArgPushforwardPrep,
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward(f, _tangent_prep(prep), backend, x, tx, contexts...)[2]
end

function DI.pushforward!(
        f::F,
        ty::NTuple,
        prep::SIRGradOneArgPushforwardPrep,
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward!(
        f, ty, _tangent_prep(prep), backend, x, tx, contexts...)[2]
end

struct SIRGradTwoArgPushforwardPrep{SIG,W,P<:SIRGrad.ForwardADPrep} <:
       DI.PushforwardPrep{SIG}
    _sig::Val{SIG}
    fwdprep::P
end
function SIRGradTwoArgPushforwardPrep(
        _sig::Val{SIG}, ::Val{W}, fwdprep::P) where {SIG,W,P<:SIRGrad.ForwardADPrep}
    return SIRGradTwoArgPushforwardPrep{SIG,W,P}(_sig, fwdprep)
end

function DI.prepare_pushforward_nokwarg(
        strict::Val,
        f!::F,
        y,
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    _sig = DI.signature(f!, y, backend, x, tx, contexts...; strict)
    W = B == 0 ? 1 : B
    fwdprep = SIRGrad.prepare_pushforward_inplace(
        f!, y, x, map(_forward_context, contexts)...; backend = backend, width = W)
    return SIRGradTwoArgPushforwardPrep(_sig, Val(W), fwdprep)
end

function DI.value_and_pushforward(
        f!::F,
        y,
        prep::SIRGradTwoArgPushforwardPrep{SIG,W},
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    if B == 0
        f!(y, x, _unwrap_contexts(contexts...)...)
        return (y, ())
    end
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        _, dy = SIRGrad.value_and_pushforward(prep.fwdprep, f!, y, x, tx[1], ctx...)
        return (y, (dy,))
    elseif B == W
        _, ty = SIRGrad.value_and_pushforward_batch(prep.fwdprep, f!, y, x, tx, ctx...)
        return (y, ty)
    elseif W == 1
        ty = map(
            dx -> SIRGrad.value_and_pushforward(prep.fwdprep, f!, y, x, dx, ctx...)[2], tx)
        return (y, ty)
    else
        fwdprep = SIRGrad.prepare_pushforward_inplace(
            f!, y, x, ctx...; backend = backend, width = B)
        if B == 1
            _, dy = SIRGrad.value_and_pushforward(fwdprep, f!, y, x, tx[1], ctx...)
            return (y, (dy,))
        else
            _, ty = SIRGrad.value_and_pushforward_batch(fwdprep, f!, y, x, tx, ctx...)
            return (y, ty)
        end
    end
end

function DI.value_and_pushforward!(
        f!::F,
        y,
        ty::NTuple{B},
        prep::SIRGradTwoArgPushforwardPrep{SIG,W},
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    if B == 0
        f!(y, x, _unwrap_contexts(contexts...)...)
        return (y, ty)
    end
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        SIRGrad.value_and_pushforward!(prep.fwdprep, ty[1], f!, y, x, tx[1], ctx...)
        return (y, ty)
    elseif B == W
        SIRGrad.value_and_pushforward_batch!(prep.fwdprep, ty, f!, y, x, tx, ctx...)
        return (y, ty)
    elseif W == 1
        SIRGrad._check_forward_buffers(ty, y, x, tx)
        foreach(
            (dy, dx) -> SIRGrad.value_and_pushforward!(
                prep.fwdprep, dy, f!, y, x, dx, ctx...),
            ty, tx)
        return (y, ty)
    else
        fwdprep = SIRGrad.prepare_pushforward_inplace(
            f!, y, x, ctx...; backend = backend, width = B)
        if B == 1
            SIRGrad.value_and_pushforward!(fwdprep, ty[1], f!, y, x, tx[1], ctx...)
            return (y, ty)
        else
            SIRGrad.value_and_pushforward_batch!(fwdprep, ty, f!, y, x, tx, ctx...)
            return (y, ty)
        end
    end
end

function DI.pushforward(
        f!::F,
        y,
        prep::SIRGradTwoArgPushforwardPrep,
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward(f!, y, prep, backend, x, tx, contexts...)[2]
end

function DI.pushforward!(
        f!::F,
        y,
        ty::NTuple,
        prep::SIRGradTwoArgPushforwardPrep,
        backend::SIRGrad.AutoSIRGradForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward!(f!, y, ty, prep, backend, x, tx, contexts...)[2]
end

#=============================================================================
 In-place Jacobian: DI's generic method copies each column twice, which costs more than a small function
=============================================================================#

# Columns of batch `a`. An ordinary array is written at once; anything else (no tangent, another array type) goes
# through the buffer of the preparation.
@inline function _set_columns!(
        jac, dys::NTuple{B,Any}, results::NTuple{B,Any}, a::Int, N::Int) where {B}
    for b in 1:B
        col = (a - 1) * B + b
        col > N && break # The last batch is filled with columns already written
        _set_column!(jac, dys[b], results[b], col)
    end
    return nothing
end
@inline function _set_column!(
        jac::Matrix{T}, dy::Array{T}, result, col::Int) where {T<:Base.IEEEFloat}
    length(dy) == length(result) && size(jac, 1) == length(dy) && col <= size(jac, 2) ||
        return _set_column_checked!(jac, dy, result, col)
    @inbounds @simd ivdep for i in 1:length(dy)
        jac[i, col] = dy[i]
    end
    return nothing
end
@inline _set_column!(jac, dy, result, col::Int) = _set_column_checked!(jac, dy, result, col)
@noinline function _set_column_checked!(jac, dy, result, col::Int)
    dy === result || SIRGrad._copy_tangent!(result, dy)
    copyto!(view(jac, :, col), vec(result))
    return nothing
end

# Without the copy in the buffers for an ordinary array. Otherwise as DI does: `pushforward` refuses an output without
# tangent (integers), while the buffers of `pushforward!` are filled with zeros.
@inline function _jacobian_lanes!(
        ::NTuple{B,Array{<:Base.IEEEFloat}}, f::F, prep, backend, x, seeds, ctx) where {B,F}
    return DI.pushforward(f, prep.pushforward_prep, backend, x, seeds, ctx...)
end
@inline function _jacobian_lanes!(
        results::Tuple, f::F, prep, backend, x, seeds, ctx) where {F}
    return DI.pushforward!(f, results, prep.pushforward_prep, backend, x, seeds, ctx...)
end

function DI.jacobian!(
        f::F, jac, prep::DI.PushforwardJacobianPrep, backend::SIRGrad.AutoSIRGradForward,
        x, contexts::Vararg{DI.Context,C}) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    for a in eachindex(prep.batched_seeds, prep.batched_results)
        dys = _jacobian_lanes!(
            prep.batched_results[a], f, prep, backend, x, prep.batched_seeds[a], contexts)
        _set_columns!(jac, dys, prep.batched_results[a], a, prep.batch_size_settings.N)
    end
    return jac
end
function DI.jacobian!(
        f!::F, y, jac, prep::DI.PushforwardJacobianPrep, backend::SIRGrad.AutoSIRGradForward,
        x, contexts::Vararg{DI.Context,C}) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    for a in eachindex(prep.batched_seeds, prep.batched_results)
        dys = prep.batched_results[a]
        DI.pushforward!(f!, y, dys, prep.pushforward_prep, backend,
            x, prep.batched_seeds[a], contexts...)
        _set_columns!(jac, dys, dys, a, prep.batch_size_settings.N)
    end
    return jac
end
