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

@testset "Differentiating a cached Hessian twice" begin
    function energy(x)
        s = zero(eltype(x))
        for xi in x
            s += xi * sin(xi)
        end
        return s
    end
    loss(x, prep) = sum(DI.hessian(energy, prep, R, x))
    x = Float32[0.3, 0.7, 1.1, 1.5]
    prep = DI.prepare_hessian(energy, R, x)
    for y in (x, 2x, x)
        @test loss(y, prep) ≈ sum(2 .* cos.(y) .- y .* sin.(y))
        @test DI.gradient(loss, R, y, DI.Cache(prep)) ≈ -3 .* sin.(y) .- y .* cos.(y)
        H = Diagonal(-4 .* cos.(y) .+ y .* sin.(y))
        @test DI.hessian(loss, SecondOrder(F, R), y, DI.Cache(prep)) ≈ H
    end
end
end # module
