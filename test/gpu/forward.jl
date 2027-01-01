# Forward mode on arrays of a GPU: single directions, and batches
module GPUForwardTests

using SIRGrad, JLArrays, LinearAlgebra, Random, Test
import DifferentiationInterface as DI

function broadcasts(x)
    sum(sin.(x) .+ 2.0 .* x .* x) + sum(ifelse.(x .> 0.5, x, 0.1)) +
    sum(abs2, exp.(complex.(x, 1.0)))
end
array_output(x) = sin.(x) .* sum(x)

# GPU programs that allocate and fill their own buffers
gpu_similar(x) = (w = similar(x, 2, 2); w .= reshape(x, 2, 2); sum(w * w))
gpu_fill(x) = (w = fill!(similar(x), 2.0); w .*= x; sum(view(w, 2:3)))
function gpu_overwrite(x)
    w = zero(x)
    w .+= x .* x
    w[1:2] .= x[3:4]
    return sum(w .^ 2)
end
function gpu_loop(x)
    w = copy(x)
    for i in 1:3
        w .= w .* x .+ 1
    end
    return sum(w)
end
gpu_copyto(x) = (w = similar(x); copyto!(w, x); copyto!(w, 1, x, 3, 2); sum(w .^ 3))
gpu_mul(x) = sum(abs2, mul!(similar(x, 2), reshape(x, 2, 2), x[1:2]))

@testset "Forward mode" begin
    x = [0.3, 1.2, -0.7, 0.9]
    dx = [0.1, -0.4, 0.5, 1.0]
    for f in (gpu_similar, gpu_fill, gpu_overwrite, gpu_loop,
        gpu_copyto, gpu_mul, broadcasts, array_output,
        v -> sum(abs2, v) + maximum(v), v -> sum(v .* 2 .+ v[2:3]' * v[2:3]),
        v -> sum(sum(reshape(v, 2, 2); dims = 1) .^ 2), v -> dot(v, v) + norm(v),
        v -> (w = similar(v); w .= sin.(getindex.(Ref(v), 1:4)); sum(abs2, w)), v -> sum(map!(
            sin, similar(v), v)))
        ref = value_and_pushforward(f, x, dx)
        y, dy = value_and_pushforward(f, jl(x), jl(dx))
        @test Array(collect(y)) ≈ collect(ref[1])
        @test Array(collect(dy)) ≈ collect(ref[2])
    end
end

@testset "A function that modifies its argument" begin
    X = collect(range(0.1, 0.9; length = 20))
    loss(x) = (x .= x .^ 2; sum(x))
    x, dx = jl(copy(X)), jl(ones(20))
    prep = SIRGrad.prepare_pushforward(loss, copy(x))
    for _ in 1:2
        @test SIRGrad.pushforward(prep, loss, x, dx) ≈ 2sum(X)
    end
    @test Array(x) == X && Array(dx) == ones(20)
end

# GPU test functions (no scalar indexing)
gpu_broadcast(x) = sin.(x) .* exp.(x) .+ x .^ 2
gpu_matvec(x) = reshape(x, 2, 2) * x[1:2]
gpu_reduction(x) = sum(sin.(x) .* x) + dot(x, x)
gpu_inplace!(y, x) = (y .= sin.(x) .* sum(x) .+ x .^ 2; nothing)

@testset "Batches" begin
    rng = MersenneTwister(42)
    auto_backend = AutoSIRGradForward()
    x32 = Float32[0.3, 1.2, -0.7, 0.9]
    tx32 = ntuple(_ -> randn(rng, Float32, 4), 4)
    gx = jl(x32)
    gtx = map(jl, tx32)

    for f in (gpu_broadcast, gpu_matvec, gpu_reduction)
        ref_y, ref_ty = DI.value_and_pushforward(f, auto_backend, x32, tx32)
        gy, gty = DI.value_and_pushforward(f, auto_backend, gx, gtx)
        @test Array(collect(gy))≈collect(ref_y) rtol=1.0f-4 atol=1.0f-5
        @test length(gty) == 4
        for b in 1:4
            @test Array(collect(gty[b]))≈collect(ref_ty[b]) rtol=1.0f-4 atol=1.0f-5
        end
    end

    # 2-arg in-place on GPU
    gy_ip = jl(zeros(Float32, 4))
    gty_ip = ntuple(_ -> jl(zeros(Float32, 4)), 4)
    p_gip = DI.prepare_pushforward(gpu_inplace!, gy_ip, auto_backend, gx, gtx)
    DI.value_and_pushforward!(gpu_inplace!, gy_ip, gty_ip, p_gip, auto_backend, gx, gtx)
    ref_yip, ref_tyip = DI.value_and_pushforward(
        gpu_inplace!, zeros(Float32, 4), auto_backend, x32, tx32)
    @test Array(gy_ip)≈ref_yip rtol=1.0f-4 atol=1.0f-5
    for b in 1:4
        @test Array(gty_ip[b])≈ref_tyip[b] rtol=1.0f-4 atol=1.0f-5
    end

    # Batched Jacobian on GPU
    for f in (gpu_broadcast, gpu_matvec)
        J_cpu = DI.jacobian(f, auto_backend, x32)
        J_gpu = DI.jacobian(f, auto_backend, gx)
        @test Array(J_gpu)≈J_cpu rtol=1.0f-4 atol=1.0f-5
    end
end

end # module
