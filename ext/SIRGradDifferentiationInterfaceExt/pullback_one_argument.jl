#=============================================================================
 One-Arg Pullback: f(x, contexts...)
=============================================================================#

struct SIRGradOneArgPullbackPrep{SIG,P<:SIRGrad.ADPrep,C<:Tuple,E} <: DI.PullbackPrep{SIG}
    _sig::Val{SIG}
    adprep::P
    ctx_kinds::C
    elements::Val{E}          # whether the seeds are those of the elements of an array that computes them
end
# The function that the preparation differentiates, with its seeds: DI takes them from `similar(y)`, which may not be an `Array`
@inline _differentiated(::SIRGradOneArgPullbackPrep{SIG,P,C,false}, f::F, ty) where {SIG,P,C,F} = (
    f, ty)
@inline _differentiated(::SIRGradOneArgPullbackPrep{SIG,P,C,true}, f::F, ty) where {SIG,P,C,F} = (
    SIRGrad._ElementsOf(f), map(t -> convert(Array, t), ty))

function DI.prepare_pullback_nokwarg(
        strict::Val,
        f::F,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    _sig = DI.signature(f, backend, x, ty, contexts...; strict)
    ctx_vals = _unwrap_contexts(contexts...)
    ctx_acts = _context_activities(contexts...)
    x_act = SIRGrad._input_activity(x)
    acts = (SIRGrad.ACT_CONST, x_act, ctx_acts...)
    cfg = SIRGrad.SIRGradConfig(backend)
    adprep = SIRGrad.prepare_ad(f, x, ctx_vals...; activities = acts, config = cfg)
    R = adprep.plan.ret_type
    if !isempty(ty) && ty[1] isa AbstractArray && !(ty[1] isa R.type) &&
       SIRGrad._computes_elements(R)
        of_elements = SIRGrad.prepare_ad(
            SIRGrad._ElementsOf(f), x, ctx_vals...; activities = acts, config = cfg)
        return SIRGradOneArgPullbackPrep(_sig, of_elements, ctx_acts, Val(true))
    end
    return SIRGradOneArgPullbackPrep(_sig, adprep, ctx_acts, Val(false))
end

function DI.value_and_pullback(
        f::F,
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    y = f(x, _unwrap_contexts(contexts...)...)
    return (y, ())
end

function DI.value_and_pullback(
        f::F,
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    g, seeds = _differentiated(prep, f, ty)
    y, rgrads, shadows = SIRGrad._execute_prepared!(
        Val(true), ad.plan.fwds_mc, ad, seeds[1], g, x, ctx_vals...)
    dx = SIRGrad._extract_arg_grad(rgrads[2], shadows[2], x)
    return (y, (dx,))
end

function DI.value_and_pullback(
        f::F,
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    g, seeds = _differentiated(prep, f, ty)
    y, results = SIRGrad.execute_multi_pullback!(prep.adprep, seeds, g, x, ctx_vals...)
    tx = ntuple(Val(B)) do b
        rgrads_b, shadows_b = results[b]
        SIRGrad._extract_arg_grad(rgrads_b[2], shadows_b[2], x)
    end
    return (y, tx)
end

function DI.value_and_pullback!(
        f::F,
        tx::Tuple{},
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    y = f(x, _unwrap_contexts(contexts...)...)
    return (y, tx)
end

function DI.value_and_pullback!(
        f::F,
        tx::NTuple{1},
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    g, seeds = _differentiated(prep, f, ty)
    y, rgrads, shadows = SIRGrad._execute_prepared!(
        Val(true), ad.plan.fwds_mc, ad, seeds[1], g, x, ctx_vals...)
    SIRGrad._store_grad!(tx[1], rgrads[2], shadows[2])
    return (y, tx)
end

function DI.value_and_pullback!(
        f::F,
        tx::NTuple{B},
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    g, seeds = _differentiated(prep, f, ty)
    y, results = SIRGrad.execute_multi_pullback!(prep.adprep, seeds, g, x, ctx_vals...)
    ntuple(Val(B)) do b
        rgrads_b, shadows_b = results[b]
        SIRGrad._store_grad!(tx[b], rgrads_b[2], shadows_b[2])
    end
    return (y, tx)
end

# The cotangents without the value, whose content is then not kept: `(grads, shadows)` for each seed
@inline function _run_cotangents(
        ad::SIRGrad.ADPrep, ty::NTuple{1}, f::F, x, ctx::Tuple) where {F}
    _, grads, shadows = SIRGrad._execute_prepared!(
        Val(false), ad.plan.fwds_mc, ad, ty[1], f, x, ctx...)
    return ((grads, shadows),)
end
@inline function _run_cotangents(
        ad::SIRGrad.ADPrep, ty::NTuple{B,Any}, f::F, x, ctx::Tuple) where {B,F}
    return SIRGrad.execute_multi_pullback!(Val(false), ad, ty, f, x, ctx...)[2]
end

function DI.pullback(
        f::F,
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    g, seeds = _differentiated(prep, f, ty)
    results = _run_cotangents(prep.adprep, seeds, g, x, _unwrap_contexts(contexts...))
    return map(
        ((grads, shadows),) -> SIRGrad._extract_arg_grad(grads[2], shadows[2], x), results)
end

function DI.pullback!(
        f::F,
        tx::NTuple,
        prep::SIRGradOneArgPullbackPrep,
        backend::SIRGrad.AutoSIRGrad,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    g, seeds = _differentiated(prep, f, ty)
    results = _run_cotangents(prep.adprep, seeds, g, x, _unwrap_contexts(contexts...))
    foreach(
        (t, (grads, shadows)) -> SIRGrad._store_grad!(t, grads[2], shadows[2]), tx, results)
    return tx
end
