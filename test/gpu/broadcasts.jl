# Broadcasts, maps and reductions of functions of the user on arrays of a GPU, with their rules
module GPUBroadcastTests
include("../helpers/silent.jl")
using JLArrays

@testset "Fresh products and in-place broadcasts" begin
    b = AutoSIRGrad(; chainrules_fallback = false, enzyme_rules = false)
    function layers(W, h)
        for _ in 1:3
            y = similar(h)
            mul!(y, W, h)
            y .= max.(y, 0.0f0)
            h = y
        end
        return sum(abs2, h)
    end
    function reference(W, h)
        for _ in 1:3
            h = max.(W * h, 0.0f0)
        end
        return sum(abs2, h)
    end
    W = JLArray(Float32[1 -0.5; 0.25 1])
    h = DI.Constant(JLArray(Float32[2 -1; 0.5 3]))
    p = DI.prepare_gradient(layers, b, W, h)
    # The activation still needs the old primal. The initial mul! does not.
    slots = p.adprep.plan.tape_layout.slots
    @test count(s -> s.kind === :single_use_tape && s.eltype.type === typeof(W), slots) == 1
    for A in (W, -W, W)
        @test Array(DI.gradient(layers, p, b, A, h)) ≈
              Array(DI.gradient(reference, b, A, h))
    end

    # A previous use of the same buffer must still see the earlier values.
    function reuse(W, h)
        y = similar(h)
        mul!(y, W, h)
        a = sum(abs2, y)
        mul!(y, W, W)
        return a + sum(abs2, y)
    end
    expected(A, x) = sum(abs2, A * x) + sum(abs2, A * A)
    @test Array(DI.gradient(reuse, b, W, h)) ≈ Array(DI.gradient(expected, b, W, h))
end

@testset "The broadcast destination is also an input" begin
    for A in (JLArray,)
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
end

@testset "Reductions of lazy broadcasts" begin
    b = AutoSIRGrad(; chainrules_fallback = false, enzyme_rules = false)
    bc = Base.Broadcast.broadcasted
    x = reshape(Float32.(1:6), 2, 3) ./ 4
    for A in (JLArray,)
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
    a = JLArray(x)
    @test Array(DI.gradient(x -> sum(sum(bc(abs2, x); dims = 1)), b, a)) ≈ 2 .* x
    fdim(x) = sum(abs2, sum(bc(abs2, x); dims = 1))
    @test Array(DI.gradient(fdim, b, a)) ≈ 4 .* x .* sum(abs2, x; dims = 1)
    fmapped(x) = sum(mapreduce(abs2, +, bc(sin, x); dims = 2))
    @test Array(DI.gradient(fmapped, b, a)) ≈ sin.(2 .* x)
end

stopped(x) = 3x
EnzymeRules.inactive(::typeof(stopped), args...) = nothing

# Rules that differ from the derivative of the code, and between the two modes
of_mode(x) = x^2
function ChainRulesCore.rrule(::typeof(of_mode), x::Number)
    (of_mode(x), d -> (ChainRulesCore.NoTangent(), 10d))
end
ChainRulesCore.frule((_, d), ::typeof(of_mode), x::Number) = (of_mode(x), 20d)
by_code(x) = x^3
function ChainRulesCore.rrule(::typeof(by_code), x::Number)
    (by_code(x), d -> (ChainRulesCore.NoTangent(), 3x^2 * d))
end
only_reverse(x) = x^2
function ChainRulesCore.rrule(::typeof(only_reverse), x::Number)
    return (only_reverse(x), d -> (ChainRulesCore.NoTangent(), 3x * d))
end
by_enzyme(x) = x^2
function EnzymeRules.forward(
        c::EnzymeRules.FwdConfig, ::Const{typeof(by_enzyme)}, ::Type, x::Duplicated)
    d = 100x.dval
    return EnzymeRules.needs_primal(c) ? Duplicated(by_enzyme(x.val), d) : d
end
function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfig, ::Const{typeof(by_enzyme)}, ::Type, x::Active)
    return EnzymeRules.AugmentedReturn(by_enzyme(x.val), nothing, nothing)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(by_enzyme)}, d::Active, _, x::Active)
    return (100d.val,)
end
product(x, y) = x * y
function ChainRulesCore.rrule(::typeof(product), x::Number, y::Number)
    return (product(x, y), d -> (ChainRulesCore.NoTangent(), 7d, 5d))
end
function ChainRulesCore.frule((_, a, b), ::typeof(product), x::Number, y::Number)
    (
        product(x, y), 7a + 5b)
end
@testset "Functions of a broadcast on a GPU" begin
    x = Float32[0.6, 1.5, 2.0]
    c, k = JLArray(Float32[1, 2, 3]), JLArray(Int32[1, 2, 3])
    gradient(f, b) = Array(DI.gradient(f, b, JLArray(x)))
    a = 2.0f0
    square(t) = t^2
    @testset "$(typeof(b))" for b in (REV, FWD)
        slope = b === REV ? 10 : 20
        for f in (x -> sum(of_mode.(x)), x -> sum(of_mode, x), x -> sum(map(of_mode, x)),
            x -> (y = similar(x); y .= of_mode.(x); sum(y)),
            x -> (y = similar(x); map!(of_mode, y, x); sum(y)),
            x -> sum(sum(of_mode, x; dims = 1)), x -> mapreduce(of_mode, +, x))
            @test gradient(f, b) ≈ fill(slope, 3)
        end
        @test gradient(x -> maximum(of_mode, x), b) ≈ [0, 0, slope]
        @test gradient(x -> sum(only_reverse.(x)), b) ≈ (b === REV ? 3x : 2x)
        @test gradient(x -> sum(by_enzyme.(x)), b) ≈ fill(100, 3)
        @test gradient(x -> sum(stopped.(x) .* x), b) ≈ 3x
        @test gradient(x -> sum((t -> ChainRulesCore.ignore_derivatives(t) * t).(x)), b) ≈ x
        @test gradient(x -> sum((t -> t > 1 ? of_mode(t) : t).(x)), b) ≈ [1, slope, slope]
        @test gradient(x -> sum(sin.(x) .* of_mode.(2 .* x)), b) ≈
              @. cos(x) * 4x^2 + sin(x) * 2slope
        # A number that is active inside of the tree
        v = JLArray(x)
        for (f, expected) in ((t -> sum(of_mode.(v .* t)), slope * sum(x)),
            (t -> sum((z -> t * of_mode(z)).(v .* t)), 2slope * sum(x) + 4sum(abs2, x)),
            (t -> (y = v .* t; y .+= of_mode.(y .* t); sum(y)), (1 + 4slope) * sum(x)))
            @test DI.derivative(f, b, 2.0f0) ≈ expected
        end
        # Several arguments
        for (f, expected) in (
            (x -> sum(product.(x, c)), 7), (x -> sum(product.(x, x)), 12),
            (x -> sum(product.(x, 3.0f0)), 7), (x -> sum(product.(x, k)), 7),
            (x -> sum(map(product, x, x)), 12), (x -> sum(product.(x, sum(x))), 22))
            @test gradient(f, b) ≈ fill(expected, 3)
        end
        # Functions that capture a number, constant or not, with a rule or without
        for (g, dg) in ((of_mode, fill(slope, 3)), (square, 2x))
            for f in (x -> sum((t -> a * g(t)).(x)), x -> sum(t -> a * g(t), x),
                x -> (y = similar(x); y .= (t -> a * g(t)).(x); sum(y)),
                x -> mapreduce(t -> a * g(t), +, x))
                @test gradient(f, b) ≈ 2dg
            end
            @test gradient(x -> (s = sum(x); sum((t -> s * g(t)).(x))), b) ≈
                  sum(x) .* dg .+ sum(abs2, x)
            @test gradient(x -> (s = sum(x); sum(t -> s * g(t), x)), b) ≈
                  sum(x) .* dg .+ sum(abs2, x)
        end
        @test gradient(x -> maximum(square, x), b) ≈ [0, 0, 4]
        z = ComplexF32[1 + 2im, 3 - im]
        @test Array(DI.gradient(z -> sum(abs2, of_mode.(z)), REV, JLArray(z))) ≈
              20 .* z .^ 2
    end
    hvp(f, b) = Array(only(DI.hvp(
        f, DI.SecondOrder(FWD, b), JLArray(x), (JLArray(ones(Float32, 3)),))))
    @test hvp(x -> sum(of_mode.(x) .^ 2), REV) ≈ fill(2 * 10 * 20, 3)
    @test hvp(x -> sum(of_mode.(x) .^ 2), FWD) ≈ fill(2 * 20 * 20, 3)
    @test hvp(x -> sum(only_reverse.(x) .^ 2), REV) ≈ 18 .* x .^ 2
    # A third derivative
    cubic(b) = t -> DI.derivative(t -> sum((z -> a * by_code(z)).(JLArray(x) .* t)), b, t)
    second(b) = t -> DI.derivative(cubic(b), FWD, t)
    @test DI.derivative(second(REV), FWD, 1.0f0) ≈ 12sum(x .^ 3)
    @test Array(DI.hessian(
        x -> sum(of_mode.(x) .^ 2), DI.SecondOrder(FWD, REV), JLArray(x))) ≈
          400I(3)
end

@testset "A function with a state" begin
    x = [0.4, 0.9, 1.3]
    function reverse_is_right(f)
        y, dx = DI.value_and_gradient(f, REV, JLArray(x))
        return y ≈ Array(dx)' * x
    end
    # Linear: the derivative along `x` is the value. A forward gradient would draw other numbers for each entry.
    function forward_is_right(f)
        y, dy = DI.value_and_pushforward(f, FWD, JLArray(x), (JLArray(x),))
        return y ≈ only(dy)
    end
    # The fault of SIRGrad, not of the device: the derivative of `v -> v * rand()` is compiled for the CPU before the device sees
    # it. The code of `rand` is inlined there, so that the device cannot put its own in its place.
    @testset "random numbers in a broadcast" for f in (
        x -> sum((v -> v * rand()).(x)),
        x -> (y = similar(x); y .= (v -> v * rand()).(x); sum(y)))
        @test_broken reverse_is_right(f)
        @test_broken forward_is_right(f)
    end
    # Reverse mode differentiates the kernel of the reduction, with the functions of the device
    @testset "random numbers in a reduction" for f in (
        x -> sum(v -> v * rand(), x), x -> mapreduce(v -> v * rand(), +, x))
        @test reverse_is_right(f)
        @test_broken forward_is_right(f)
    end
end

@testset "New arrays" begin
    @testset "$new" for new in (similar, zero, x -> similar(x, 3), x -> typeof(x)(undef, 3)),
        backend in (REV, FWD)

        f(x) = (y = new(x); y .= 2 .* x; sum(abs2, y))
        @test Array(DI.gradient(f, backend, JLArray(X))) ≈ 8 .* X
    end
end

end # module
