#=============================================================================
 Second Order
=============================================================================#

DI.inner_preparation_behavior(::SIRGrad.AutoSIRGradForward) = DI.PrepareInnerSimple()

# Preparing the inner backend is not differentiated, but its buffers get a tangent
for op in (:pushforward, :pullback, :derivative, :gradient, :jacobian)
    prepare = Symbol(:prepare_, op, :_nokwarg)
    @eval function SIRGrad.forward_rule(
            ::typeof(DI.$prepare), xs::Tuple{Val,Any,Vararg{Any}}, dxs::Tuple)
        prep = DI.$prepare(xs...)
        return (prep, SIRGrad.zero_tangent(prep))
    end
    @eval function SIRGrad.forward_rule(
            ::Val{B}, ::typeof(DI.$prepare), xs::Tuple{Val,Any,Vararg{Any}}, dxs::Tuple) where {B}
        prep = DI.$prepare(xs...)
        return (prep, SIRGrad.zero_tangent_batch(Val(B), prep))
    end
end

# The vectors of the standard basis are constant. On a GPU, they are filled by scalar indexing, inside a `try`.
for f in (:basis, :multibasis)
    @eval function SIRGrad.forward_rule(
            ::typeof(DI.$f), xs::Tuple{SIRGrad.AbstractGPUArray,Any}, dxs::Tuple)
        b = DI.$f(xs...)
        return (b, SIRGrad.zero_tangent(b))
    end
    @eval function SIRGrad.forward_rule(::Val{B}, ::typeof(DI.$f),
            xs::Tuple{SIRGrad.AbstractGPUArray,Any}, dxs::Tuple) where {B}
        b = DI.$f(xs...)
        return (b, SIRGrad.zero_tangent_batch(Val(B), b))
    end
end
