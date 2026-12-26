#=============================================================================
 Two-Arg Pullback: f!(y, x, contexts...)
=============================================================================#

struct SIRGradTwoArgPullbackPrep{SIG,P<:SIRGrad.ADPrep,DY} <: DI.PullbackPrep{SIG}
    _sig::Val{SIG}
    adprep::P
    y_buf::DY
end

function DI.prepare_pullback_nokwarg(
        strict::Val,
        f!::F,
        y,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    _sig = DI.signature(f!, y, backend, x, ty, contexts...; strict)
    ctx_vals = _unwrap_contexts(contexts...)
    ctx_acts = _context_activities(contexts...)
    x_act = SIRGrad._input_activity(x)
    acts = (SIRGrad.ACT_CONST, SIRGrad.ACT_DUPLICATED, x_act, ctx_acts...)
    cfg = SIRGrad._with_discarded_result(SIRGrad.SIRGradConfig(backend), true)
    adprep = SIRGrad.prepare_ad(f!, y, x, ctx_vals...; activities = acts, config = cfg)
    y_buf = SIRGrad.make_shadow(y)
    return SIRGradTwoArgPullbackPrep(_sig, adprep, y_buf)
end

function DI.value_and_pullback(
        f!::F,
        y,
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    f!(y, x, _unwrap_contexts(contexts...)...)
    return (y, ())
end

@inline function _run_twoarg_single!(
        adprep::SIRGrad.ADPrep, y_buf, dy, f!::F, y, x, ctx_vals::Tuple) where {F}
    plan = adprep.plan
    input = (f!, y, x, dy, ctx_vals...)
    buffers, tape = SIRGrad._reverse_workspace(adprep, input)
    SIRGrad.reset!(tape)
    shadows = SIRGrad._start_shadows!(plan, buffers, f!, y, x, ctx_vals...)
    SIRGrad._call_ad(plan.fwds_mc, tape, f!, y, x, ctx_vals..., shadows...)
    if plan.has_overwrites
        y_buf = SIRGrad._reverse_buffer(y_buf, input)
        # Prepared for another size
        SIRGrad._fits(y_buf, y) || (y_buf = _copy_tangent(y))
        _write_tangent!(y_buf, y)
    end
    _write_seed!(shadows[2], dy)
    rgrads = SIRGrad._call_ad(
        plan.rev_mc, tape, SIRGrad._fit_dret(plan.rev_mc, nothing),
        f!, y, x, ctx_vals..., shadows...)
    if plan.has_overwrites
        _write_tangent!(y, y_buf)
    end
    return rgrads, shadows
end

function DI.value_and_pullback(
        f!::F,
        y,
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    rgrads, shadows = _run_twoarg_single!(
        prep.adprep, prep.y_buf, ty[1], f!, y, x, ctx_vals)
    dx = SIRGrad._extract_arg_grad(rgrads[3], shadows[3], x)
    return (y, (dx,))
end

function DI.value_and_pullback(
        f!::F,
        y,
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    return _twoarg_batch!(prep, f!, y, x, ty, nothing, _unwrap_contexts(contexts...))
end

@inline _batch_gradient(::Nothing, i, grads, shadows, x) = SIRGrad._extract_arg_grad(
    grads[3], shadows[3], x)
@inline _batch_gradient(tx::Tuple, i, grads, shadows, x) = SIRGrad._store_grad!(
    tx[i], grads[3], shadows[3])

@inline function _replay_seed!(
        i, dy, tx, rev, tape, ptrs, shadows, f!::F, y, x, ctx) where {F}
    i > 1 && SIRGrad.restore_ptrs!(tape, ptrs)
    SIRGrad.zero_shadow!(shadows)
    _write_seed!(shadows[2], dy)
    grads = SIRGrad._call_ad(
        rev, tape, SIRGrad._fit_dret(rev, nothing), f!, y, x, ctx..., shadows...)
    return _batch_gradient(tx, i, grads, shadows, x)
end

@inline function _rerun_seed!(i, dy, tx, ad, buf, init, f!::F, y, x, ctx) where {F}
    i > 1 && _write_tangent!(y, init)
    grads, shadows = _run_twoarg_single!(ad, buf, dy, f!, y, x, ctx)
    return _batch_gradient(tx, i, grads, shadows, x)
end

@inline function _twoarg_batch!(prep, f!::F, y, x, ty, tx, ctx) where {F}
    ad = prep.adprep
    plan = ad.plan
    results = if SIRGrad._can_reverse_again(plan)
        buffers, tape = SIRGrad._reverse_workspace(ad, (f!, y, x, ty, ctx...))
        SIRGrad.reset!(tape)
        shadows = SIRGrad._start_shadows!(plan, buffers, f!, y, x, ctx...)
        SIRGrad._call_ad(plan.fwds_mc, tape, f!, y, x, ctx..., shadows...)
        ptrs = SIRGrad.checkpoint_ptrs(tape::Tape)
        SIRGrad._map_seeds(
            _replay_seed!, ty, tx, plan.rev_mc, tape, ptrs, shadows, f!, y, x, ctx)
    else
        SIRGrad._map_seeds(
            _rerun_seed!, ty, tx, ad, prep.y_buf, _copy_tangent(y), f!, y, x, ctx)
    end
    return (y, tx === nothing ? results : tx)
end

function DI.value_and_pullback!(
        f!::F,
        y,
        tx::Tuple{},
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    f!(y, x, _unwrap_contexts(contexts...)...)
    return (y, tx)
end

function DI.value_and_pullback!(
        f!::F,
        y,
        tx::NTuple{1},
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    rgrads, shadows = _run_twoarg_single!(
        prep.adprep, prep.y_buf, ty[1], f!, y, x, ctx_vals)
    SIRGrad._store_grad!(tx[1], rgrads[3], shadows[3])
    return (y, tx)
end

function DI.value_and_pullback!(
        f!::F,
        y,
        tx::NTuple{B},
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    return _twoarg_batch!(prep, f!, y, x, ty, tx, _unwrap_contexts(contexts...))
end

function DI.pullback(
        f!::F,
        y,
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pullback(f!, y, prep, backend, x, ty, contexts...)[2]
end

function DI.pullback!(
        f!::F,
        y,
        tx::NTuple,
        prep::SIRGradTwoArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pullback!(f!, y, tx, prep, backend, x, ty, contexts...)[2]
end
