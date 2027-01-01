# Lazy broadcasts, active-init reductions, and symmetric matrix functions.
module SilentLossBroadcastSymmetricTests
include("helpers/silent.jl")

@testset "The broadcast destination is also an input" begin
    for A in (Array,)
        x = A(Float32[1, 2, 3])
        y = A(Float32[5, 6, 7])
        dx = A(Float32[1, 1, 1])
        dy = A(Float32[2, 3, 4])
        bc = Base.Broadcast.broadcasted(*, x, y)
        # dx uses the original seed before the update of dy.
        result = SIRGrad._replace_seed!(dy, y, (dx, dy), bc)
        @test result === (dx, dy)
        @test Array(dx) == Float32[11, 19, 29]
        @test Array(dy) == Float32[2, 6, 12]

        twice = Base.Broadcast.broadcasted(*, y, y)
        @test SIRGrad._replace_seed!(dy, y, (dy, dy), twice) === nothing
        SIRGrad.gpu_materialize_inplace_rev!(
            dy, (dy, dy), y, nothing, twice, Val(false), Val(false))
        @test Array(dy) == Float32[20, 72, 168]
    end
    x = Float32[1, 2, 3]
    dx = Float32[2, 3, 4]
    rev = view(x, 3:-1:1)
    drev = view(dx, 3:-1:1)
    bc = Base.Broadcast.broadcasted(*, x, rev)
    @test SIRGrad._replace_seed!(dx, x, (nothing, drev), bc) === nothing
    @test SIRGrad._replace_seed!(dx, x, (dx, drev), bc) === nothing
    SIRGrad.gpu_materialize_inplace_rev!(
        dx, (dx, drev), x, nothing, bc, Val(false), Val(false))
    @test dx == Float32[18, 12, 6]
end

# A lazy broadcast that holds an active number, made elsewhere than where it is used
@noinline lazy_product(x) = Base.Broadcast.broadcasted(*, x[1], x)
@noinline of_lazy(bc) = Base.Broadcast.materialize(bc)
@noinline copy_of_lazy(bc) = copy(Base.Broadcast.instantiate(bc))
@noinline sum_of_lazy(bc) = sum(Base.Broadcast.instantiate(bc))
@noinline into_buffer(bc) = (y = zeros(3); y .= bc; y)
@testset "Lazy broadcast given to a function" begin
    for f in (
            x -> sum(abs2, of_lazy(lazy_product(x))), x -> sum_of_lazy(lazy_product(x))^2,
            x -> sum(abs2, copy_of_lazy(lazy_product(x))),
            x -> sum(abs2, into_buffer(lazy_product(x))),
            x -> sum(abs2, of_lazy(Base.Broadcast.broadcasted(+, lazy_product(x), x[2])))),
        b in (REV, FWD)

        @test check(f, b)
    end
end

@testset "Reductions of lazy broadcasts" begin
    b = AutoSIRGrad(; chainrules_fallback = false, enzyme_rules = false)
    bc = Base.Broadcast.broadcasted
    x = reshape(Float32.(1:6), 2, 3) ./ 4
    for A in (Array,)
        a = A(x)
        for (f, expected) in (
            (x -> sum(bc(abs2, x)), 2 .* x),
            (x -> mapreduce(abs2, +, bc(sin, x)), sin.(2 .* x)),
            (x -> sum(bc(*, x, bc(sin, x))), sin.(x) .+ x .* cos.(x)),
            (x -> maximum(bc(abs2, x)), 2 .* x .* (x .== maximum(x))),
            (
                x -> sum(sum(
                    Base.Broadcast.instantiate(bc(abs2, x)); dims = 1, init = 0.0f0)),
                2 .* x))
            @test Array(DI.gradient(f, b, a)) ≈ expected
        end
    end
    with_init(x) = sum(sum(Base.Broadcast.instantiate(bc(abs2, x)); dims = 1, init = x[1]))
    expected = 2 .* x
    expected[1] += size(x, 2)
    @test DI.gradient(with_init, b, x) ≈ expected
    @test DI.gradient(x -> prod(bc(identity, x)), b, Float32[2, 0, 3]) == Float32[0, 6, 0]
end

@testset "Reductions with an active init" begin
    for f in (x -> sum(x[2:3]; init = x[1]^2), x -> sum(sin, x[2:3]; init = x[1]^2),
            x -> maximum(x[2:3]; init = 10x[1]), x -> prod(x[2:3]; init = x[1]^2),
            x -> sum([1.0, 2.0]; init = x[1]^2),
            x -> abs2(sum(abs2, x[2:3]; init = complex(x[1], x[2]^2))),
            x -> abs2(prod(x[2:3]; init = complex(x[1], x[2]^2))),
            x -> (t = extrema(x[2:3]; init = (x[1], 10x[1])); t[1] * t[2])),
        b in (REV, FWD)

        @test check(f, b)
    end
    @test DI.derivative(t -> sum([1.0, 2.0]; init = t^2), FWD, 3.0) == 6
    # Numbers in another object
    pair(t) = SVector(t, t^2)
    objects = (x -> sum(abs2, mapreduce(pair, +, x; init = SVector(x[1], 2x[2]))),
        x -> sum(abs2, sum(pair, x; init = SVector(x[1], 0.0))),
        x -> sum(abs2, mapreduce(pair, +, x; init = SVector(1.0, 2.0))),
        x -> sum(abs2, mapreduce(t -> [t, t^2], +, x; init = [x[1], 0.0])),
        x -> sum(abs2,
            mapreduce(t -> (t, t^2, 1.0), (p, q) -> p .+ q, x;
                init = (x[1], x[2], 0.0))),
        x -> (r = mapreduce(t -> (a = t, b = t^2),
            (p, q) -> (a = p.a + q.a, b = p.b * q.b), x; init = (a = x[1], b = x[2]));
        r.a * r.b))
    for f in objects, b in (REV, FWD)
        @test check(f, b)
        @test first(DI.value_and_gradient(f, b, X)) === f(X)
    end
    @test check(
        x -> sum(
            sum, mapreduce(pair, +, reshape(x, 1, 3); dims = 2,
                init = SVector(x[1], 0.0))), FWD)
end

@testset "Views of a transpose" begin
    x = [1.0, 2.0, 3.0, 4.0]
    for f in (x -> sum(abs2, view(x', :, 2)), x -> sum(abs2, view(transpose(x), 1, :)),
            x -> sum(abs2, view(x', 1:2, 1)), x -> sum(abs2, view(view(x, 1:2, 1:2)', :, 2)),
            x -> sum(abs2, (view(x, :, 2)')'),
            x -> (B = x .* 1; view(B', :, 2)[1] = x[1, 1]^2; sum(abs2, B))),
        b in (REV, FWD)

        @test check(x -> f(reshape(x, 2, 2)), b, x)
    end
end

struct OneArray
    a::Vector{Float64}
end
mutable struct ArrayAndNumber
    a::Vector{Float64}
    s::Float64
    n::Int
end
@testset "Cotangents of tuples and structs" begin
    o = ones(3)
    pb(f, s) = only(DI.pullback(f, REV, X, (s,)))
    @test pb(x -> (2x, x .^ 2), (o, o)) ≈ 2 .+ 2X
    @test pb(x -> (x[1]^2, x[2:3]), (1.0, [1.0, 2.0])) ≈ [2X[1], 1, 2]
    @test pb(x -> (a = x .^ 2, b = x[1]), (a = o, b = 1.0)) ≈ 2X + [1, 0, 0]
    @test pb(x -> OneArray(2x), OneArray(o)) ≈ 2o
    @test pb(x -> ((x .^ 2,), x), ((o,), o)) ≈ 2X .+ 1
    f!(y, x) = (y.a .= 2 .* x; y.s = x[1]^2; nothing)
    dx = DI.pullback(f!, ArrayAndNumber(zeros(3), 0.0, 7), REV, X,
        (ArrayAndNumber(o, 1.0, 0),))
    @test only(dx) ≈ [2 + 2X[1], 2, 2]
end

@testset "Hessians at zeros and of unit triangular matrices" begin
    for b in (REV, DI.SecondOrder(FWD, REV))
        @test DI.hessian(prod, b, [0.0, 2.0, 3.0]) ≈ [0 3 2; 3 0 0; 2 0 0]
        @test DI.hessian(prod, b, [0.0, 0.0, 3.0]) ≈ [0 3 0; 3 0 0; 0 0 0]
        # Only the entry (2, 1) counts
        H = DI.hessian(
            x -> sum(abs2, UnitLowerTriangular(reshape(x, 2, 2)) * [1.0, 2.0]), b, ones(4))
        @test H ≈ Diagonal([0, 2, 0, 0])
    end
end

# The rules of a function must be followed in a broadcast and in a reduction as in a plain call
triple(x) = x^2
function ChainRulesCore.rrule(::typeof(triple), x::Float64)
    (triple(x),
        dy -> (ChainRulesCore.NoTangent(), 100dy))
end
ChainRulesCore.frule((_, dx), ::typeof(triple), x::Float64) = (triple(x), 100dx)
stopped(x) = 3x
EnzymeRules.inactive(::typeof(stopped), args...) = nothing
@testset "Rules of broadcast functions" begin
    c = fill(100.0, 3)
    for b in (REV, FWD)
        for f in (
            x -> sum(triple.(x)), x -> sum((t -> triple(t)).(x)), x -> sum(triple, x),
            x -> (y = zeros(3); y .= triple.(x); sum(y)), x -> sum(map(triple, x)),
            x -> sum(triple.(Diagonal(x))), x -> mapreduce(triple, +, x),
            x -> (y = zeros(3); map!(triple, y, x); sum(y)),
            x -> sum(sum(triple, reshape(x, 1, 3); dims = 2)))
            @test DI.gradient(f, b, X) ≈ c
        end
        @test DI.gradient(x -> maximum(triple, x), b, X) ≈ [0, 100, 0]
        @test DI.gradient(x -> sum(stopped.(x) .* x), b, X) ≈ 3X
        @test DI.gradient(
            x -> sum(ChainRulesCore.ignore_derivatives.(x) .* x), b, X) ≈ X
    end
end

# The eigenvectors of a symmetric matrix have no derivative when eigenvalues are equal, but its functions have one
@testset "Functions of a symmetric matrix" begin
    x, W = [0.6, 1.5, 2.0], [1.0 2 0; 0 3 1; 4 0 5]
    equal(x) = x * x' + 3I
    close(x) = x * x' + Diagonal([3, 3 + 1e-9, 3 + 1e-7])
    apart(x) = x * x' + Diagonal([1.0, 3.0, 6.0])
    scaled(f) = A -> f(A / 20)
    functions = (A -> A^2.5, A -> A^-0.5, A -> A^2.0, cbrt, scaled(exp), scaled(cos),
        scaled(tan), scaled(atan), scaled(tanh))
    # Julia 1.13 has no `abs` of a matrix
    hasmethod(abs, Tuple{Symmetric{Float64,Matrix{Float64}}}) &&
        (functions = (functions..., abs))
    for f in functions, matrix in (equal, close, apart), b in (REV, FWD)
        @test check(x -> sum(W .* f(Symmetric(matrix(x)))), b, x)
    end
    for b in (REV, FWD)
        @test check(x -> sum(W .* Symmetric(equal(x), :L)^2.5), b, x)
        @test check(x -> sum(W .* Hermitian(equal(x))^2.5), b, x)
        # The power too, also when it is an integer
        for p in (1.3, 2.0)
            @test check(x -> sum(W .* Symmetric(equal(x[1:3]))^x[4]), b, [x; p])
        end
    end
    # A complex result
    complex_functions = (x -> sum(abs2, Symmetric(x * x' - I)^2.5),
        x -> sum(W .* imag(Symmetric(x * x' - I)^2.5)),
        x -> sum(W .* imag(Hermitian(x * x' - I)^x[1])),
        x -> sum(W .* real(cis(Symmetric(equal(x) / 20)))),
        x -> abs2(sum((W .+ im) .* cis(Symmetric(equal(x) / 20)))))
    for f in complex_functions, b in (REV, FWD)
        @test check(f, b, x)
    end
    for f in (A -> A^2.5, cbrt, scaled(exp), scaled(cos)), matrix in (equal, apart)
        g = x -> sum(W .* f(Symmetric(matrix(x))))
        H = DI.hessian(g, DI.SecondOrder(FWD, REV), x)
        @test H ≈ DI.hessian(g, DI.SecondOrder(FWD, FWD), x)
        reference = map(1:3) do i
            h = 1e-5 .* (1:3 .== i)
            (DI.gradient(g, REV, x + h) - DI.gradient(g, REV, x - h)) / 2e-5
        end
        @test H≈reduce(hcat, reference) rtol=1e-5
    end
end

# The cotangents of elements that hold both a number and an array: each array of the shadow belongs to another value too, and
# was replaced by the sum instead of receiving it
@testset "Cotangent of a vector of tuples with an array" begin
    f(x) = [(x[i], x[1:i]) for i in 1:3]
    @test SIRGrad.pullback(f, [1.0, 2.0, 3.0], [(1.0, ones(i)) for i in 1:3]) ==
          [4.0, 3.0, 2.0]
end

end # module
