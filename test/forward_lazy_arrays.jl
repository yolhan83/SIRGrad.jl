# Forward mode of arrays that compute their elements when they are read. Included by `runtests.jl`.

module ForwardLazyArrays

using Test, LinearAlgebra, SIRGrad, ChainRulesCore
import DifferentiationInterface as DI, OhMyThreads as OMT

# The tangent of a `Squares(x)` holds the tangent of `x`: it is not an array of the tangents `2x * dx` of the elements
struct Squares{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    a::A
end
Base.size(s::Squares) = size(s.a)
Base.getindex(s::Squares{T,N}, i::Vararg{Int,N}) where {T,N} = s.a[i...]^2
# Without any memory: an `isbits` type, as the same array in a kernel
struct Powers{T} <: AbstractVector{T}
    a::T
    n::Int
end
Base.size(p::Powers) = (p.n,)
Base.getindex(p::Powers, i::Int) = p.a^i
# With a rule of its own, for one direction. The factor tells it from a differentiation of the code.
struct Ruled{T} <: AbstractVector{T}
    a::Vector{T}
end
Base.size(r::Ruled) = size(r.a)
Base.getindex(r::Ruled, i::Int) = r.a[i]^2
function SIRGrad.forward_rule(::typeof(sum), xs::Tuple{Ruled}, dxs::Tuple)
    (
        sum(abs2, xs[1].a), 20dot(xs[1].a, dxs[1].a))
end
total(r) = sum(r)
function ChainRulesCore.frule((_, dr), ::typeof(total), r::Ruled)
    (
        sum(abs2, r.a), 200dot(r.a, dr.a))
end

function loop(s)
    t = zero(eltype(s))
    for i in eachindex(s)
        t += s[i] * i
    end
    return t
end
const A = [0.3 0.7; 0.9 0.4]
const fwd = AutoSIRGradForward(; chainrules_warn = false)
const rev = AutoSIRGrad(; chainrules_warn = false)
# The same function of a plain array
squares(x) = x .^ 2

@testset "Arrays that compute their elements" begin
    v, M = [0.4, 1.2, 0.7], [0.3 0.7; 0.9 0.4]
    for (x, fs) in (
        v => (s -> s[2], loop, sum, s -> sum(sin, s), maximum, prod, norm,
            s -> sum(abs2, s[1:2]), s -> sum(abs2, collect(s)), s -> sum(abs2, Array(s)),
            s -> sum(sin.(s)), s -> sum(abs2, s .* 2), s -> sum(map(sin, s)), s -> dot(s, s),
            s -> sum(abs2, s + s), s -> sum(abs2, view(s, 1:2)), s -> sum(abs2, cumsum(s)), s -> +(s...),
            s -> sum(abs2, vcat(s, s)), s -> sum(abs2, copyto!(similar(s), s)),
            s -> sum(OMT.tmap(sin, s)), s -> OMT.tmapreduce(sin, +, s)),
        M => (s -> sum(abs2, sum(s; dims = 1)), s -> sum(abs2, A * s),
            s -> sum(abs2, transpose(s)), s -> sum(abs2, reshape(s, 4)), tr, det))
        for f in fs
            g = DI.gradient(f ∘ squares, fwd, x)
            @test DI.gradient(f ∘ Squares, fwd, x) ≈ g
            @test only(DI.pushforward(f ∘ Squares, fwd, x, (x,))) ≈ dot(g, x)
        end
    end
    for f in (sum, loop, s -> sum(abs2, collect(s))), inner in (fwd, rev)
        backend = DI.SecondOrder(fwd, inner)
        @test DI.hessian(f ∘ Squares, backend, v) ≈ DI.hessian(f ∘ squares, backend, v)
    end
    @test DI.derivative(a -> sum(abs2, Powers(a, 3) .* 2), fwd, 0.5) ≈
          DI.derivative(a -> 4sum(i -> a^2i, 1:3), fwd, 0.5)
end

# A rule that stores an object, or that receives such an array inside another one, does not read its elements
@testset "Such an array inside an object" begin
    v, M = [0.4, 1.2, 0.7], [0.3 0.7; 0.9 0.4]
    fs = (s -> sum(Dict(1 => s)[1]), s -> sum(deepcopy(s)), s -> sum(push!([s], s)[2]),
        s -> sum(insert!([s], 1, s)[1]), s -> sum(sum([s, s])),
        s -> sum(abs2, reduce(vcat, [s, s])), s -> sum(abs2, stack([s, s])),
        s -> (d = IdDict{Symbol,typeof(s)}(); d[:a] = s; sum(d[:a])))
    for f in fs, backend in (fwd, AutoSIRGradForward(; chainrules_fallback = false))
        @test DI.gradient(f ∘ Squares, backend, v) ≈ DI.gradient(f ∘ squares, backend, v)
    end
    # The result of the rule of ChainRules is such an array too
    f(s) = sum(abs2, PermutedDimsArray(s, (2, 1)) * A)
    @test DI.gradient(f ∘ Squares, fwd, M) ≈ DI.gradient(f ∘ squares, fwd, M)
end

@testset "A type that is only known at run time" begin
    M = [0.3 0.7; 0.9 0.4]
    for wrap in (adjoint, transpose, Symmetric), f in (tr, sum, s -> sum(abs2, s * A))
        for g in (f ∘ wrap, s -> f(Any[wrap(s)][1])::Float64)
            @test DI.gradient(g ∘ Squares, fwd, M) ≈ DI.gradient(g ∘ squares, fwd, M)
        end
    end
end

@testset "A rule for such an array knows the form of its tangent" begin
    v = [0.4, 1.2, 0.7]
    # In one direction and in several: a rule of SIRGrad for several directions does not replace it
    for (f, factor) in (sum => 20, total => 200)
        @test DI.gradient(f ∘ Ruled, fwd, v) ≈ factor * v
        @test only(DI.pushforward(f ∘ Ruled, fwd, v, (v,))) ≈ factor * dot(v, v)
    end
end

end
