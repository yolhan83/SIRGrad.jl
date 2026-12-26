# Third-order derivatives: R/F/R and F/F/R HVP and batched Hessians with active DI.Constant contexts.
module ThirdOrderNestedTests
include("helpers/second_order.jl")

@testset "Third order: R/F/R and F/F/R HVP and batched Hessians" begin
    u_lap(x, α) = sum(tanh.(α[1] .* x .+ α[2])) + 0.5 * dot(x, x) * α[3]
    x8 = collect(1.0:8.0) .* 0.1
    a3 = [0.3, -0.2, 0.5]
    v8 = ones(8)
    ref_lap = DI.gradient(
        α -> begin
            th = tanh.(α[1] .* x8 .+ α[2])
            sum((-2.0 .* th .* (1.0 .- th .^ 2) .* α[1]^2 .+ α[3]) .* v8)
        end, R, a3)
    bk_fr = SecondOrder(F, R)
    p_hvp = DI.prepare_hvp(u_lap, bk_fr, x8, (v8,), DI.Constant(a3))
    loss_hvp = α -> sum(only(DI.hvp(u_lap, p_hvp, bk_fr, x8, (v8,), DI.Constant(α))))
    @test DI.gradient(loss_hvp, R, a3)≈ref_lap rtol=1e-10
    @test DI.gradient(loss_hvp, F, a3)≈ref_lap rtol=1e-10

    for cs in (1, 4)
        bk_h = SecondOrder(AutoSIRGradForward(; chunksize = cs), R)
        p_h = DI.prepare_hessian(u_lap, bk_h, x8, DI.Constant(a3))
        loss_h = α -> tr(DI.hessian(u_lap, p_h, bk_h, x8, DI.Constant(α)))
        @test DI.gradient(loss_h, R, a3)≈ref_lap rtol=1e-10
    end
end

@testset "Fourth order: nested hessian with Cache(prep) and zero_shadow! forward rule" begin
    function foo(x)
        res = zero(eltype(x))
        for xi in x
            res += xi * sin(xi)
        end
        return res
    end
    foo2(x, prep) = sum(DI.hessian(foo, prep, R, x))
    x = Float32[0.3, 0.7, 1.1, 1.5]
    prep = DI.prepare_hessian(foo, R, x)
    g_ref = -3.0f0 .* sin.(x) .- x .* cos.(x)
    H_ref = Matrix(Diagonal(-4.0f0 .* cos.(x) .+ x .* sin.(x)))
    @test DI.gradient(foo2, R, x, DI.Cache(prep)) ≈ g_ref
    @test DI.hessian(foo2, SecondOrder(F, R), x, DI.Cache(prep)) ≈ H_ref
end
end # module
