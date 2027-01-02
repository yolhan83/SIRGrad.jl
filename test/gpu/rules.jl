# Reverse mode on arrays of a GPU: reductions, linear algebra, indexing
module GPURulesTests

using SIRGrad, JLArrays, LinearAlgebra, FiniteDifferences, Test
using SIRGrad: make_shadow, zero_shadow!, value_and_gradient
import DifferentiationInterface as DI

const REV, FWD = AutoSIRGrad(chainrules_warn = false),
AutoSIRGradForward(chainrules_warn = false)
const BOTH = (REV, FWD)

function fd(f, x)
    map(eachindex(x)) do i
        a, b = copy(x), copy(x)
        a[i] += 1e-6
        b[i] -= 1e-6
        (f(a) - f(b)) / 2e-6
    end
end

@testset "Shadows" begin
    @test SIRGrad.classify_type(JLVector{Float32}) == SIRGrad.ACT_DUPLICATED
    # On the device, without scalar indexing
    xj = jl(Float32[1.0, 2.0, 3.0])
    dxj = @inferred make_shadow(xj)
    @test dxj isa JLVector{Float32}
    @test Array(dxj) == zeros(Float32, 3)
    @inferred zero_shadow!(dxj)
    @test !SIRGrad._is_mapreduce_redirectable(SIRGrad.TypeRef(JLArrays.JLArray{Float64,1}))
end

@testset "Broadcasts, reductions, products and indexing" begin
    # Fused broadcast out-of-place
    fb_gpu(x) = sum(sin.(x) .+ 2.0f0 .* x .* x)
    xg = jl(Float32[0.5, 1.0, 1.5, 2.0])
    yg, gg = value_and_gradient(fb_gpu, xg)
    @test gg isa JLVector{Float32}
    @test yg ≈ fb_gpu(xg)
    @test Array(gg)≈cos.(Array(xg)) .+ 4.0f0 .* Array(xg) rtol=1e-5

    # Broadcast with unbroadcasting (matrix .+ column vector)
    M_gpu = jl(Float32[1.0 2.0 3.0; 4.0 5.0 6.0])
    b_gpu = jl(Float32[0.5, -1.0])
    f_unb(b) = sum(sin.(M_gpu .+ b))
    yu, gu = value_and_gradient(f_unb, b_gpu)
    @test gu isa JLVector{Float32}
    @test Array(gu)≈vec(sum(cos.(Array(M_gpu) .+ Array(b_gpu)); dims = 2)) rtol=1e-5

    # In-place broadcast y .= ... and y .+= ...
    function f_bcast_ip!(y, x)
        y .= sin.(x) .+ 2.0f0 .* x
        return nothing
    end
    yg_ip = jl(zeros(Float32, 4))
    ty_gpu = (jl(Float32[1.0, 2.0, -1.0, 0.5]),)
    _, tx_gpu = DI.value_and_pullback(f_bcast_ip!, yg_ip, AutoSIRGrad(), xg, ty_gpu)
    @test tx_gpu[1] isa JLVector{Float32}
    @test Array(tx_gpu[1])≈Array(ty_gpu[1]) .* (cos.(Array(xg)) .+ 2.0f0) rtol=1e-5

    # GPU reductions: sum, prod, maximum (with ties!), minimum (with ties!)
    xp_gpu = jl(Float32[2.0, 3.0, 4.0])
    _, gp_gpu = value_and_gradient(prod, xp_gpu)
    @test gp_gpu isa JLVector{Float32}
    @test Array(gp_gpu)≈Float32[12.0, 8.0, 6.0] rtol=1e-5

    xt_gpu = jl(Float32[1.0, 5.0, 5.0, 2.0])
    _, gmax_gpu = value_and_gradient(maximum, xt_gpu)
    @test gmax_gpu isa JLVector{Float32}
    @test Array(gmax_gpu) ≈ Float32[0.0, 0.5, 0.5, 0.0]

    _, gmin_gpu = value_and_gradient(minimum, xt_gpu)
    @test gmin_gpu isa JLVector{Float32}
    @test Array(gmin_gpu) ≈ Float32[1.0, 0.0, 0.0, 0.0]

    # GPU LinearAlgebra: matmul, dot, norm, tr, det, logdet
    Ag = jl(Float32[3.0 0.5; 0.2 2.5])
    vg = jl(Float32[0.5, -1.5])
    f_gmv(x) = sum(Ag * x) + norm(x) + dot(x, x)
    ygmv, ggmv = value_and_gradient(f_gmv, vg)
    @test ggmv isa JLVector{Float32}
    gmv_fd = grad(
        central_fdm(5, 1), xv -> sum(Array(Ag) * xv) + norm(xv) +
                                 dot(xv, xv), Array(vg))[1]
    @test Array(ggmv)≈gmv_fd rtol=1e-4

    f_gtr(M) = tr(M) + sum(M * M)
    ygtr, ggtr = value_and_gradient(f_gtr, Ag)
    @test ggtr isa JLMatrix{Float32}
    gtr_fd = grad(central_fdm(5, 1), M -> tr(M) + sum(M * M), Array(Ag))[1]
    @test Array(ggtr)≈gtr_fd rtol=1e-4

    # GPU slicing & indirect gather with duplicate indices (gpu_scatter_add!)
    x_sl = jl(Float32[1.0, 2.0, 3.0, 4.0, 5.0])
    f_slice(x) = sum(x[2:4] .* x[2:4])
    _, gsl = value_and_gradient(f_slice, x_sl)
    @test gsl isa JLVector{Float32}
    @test Array(gsl) ≈ Float32[0.0, 4.0, 6.0, 8.0, 0.0]

    idx_gpu = jl(Int[2, 2, 4, 2])
    f_gather(x) = sum(x[idx_gpu])
    _, ggath = value_and_gradient(f_gather, x_sl)
    @test ggath isa JLVector{Float32}
    @test Array(ggath) ≈ Float32[0.0, 3.0, 0.0, 1.0, 0.0]
end

@testset "Scalar reads in a broadcast" begin
    # `getindex.(Ref(x), 1:n)` over a GPU array has no derivative in reverse mode: it throws
    by_index(x) = sum(sin.(getindex.(Ref(x), 1:length(x))))
    @test_throws "calar indexing" DI.gradient(by_index, REV, jl([1.0, 2.0]))
end

# The sizes choose the kernel of AcceleratedKernels: some of them read several numbers at once (see its extension)
@testset "Reductions along the first dimension, $T, $m rows" for T in (Float64, Float32),
    m in (3, 4, 8)

    x = T[sin(i * j) + i / 10 for i in 1:m, j in 1:3]
    softmax(x) = (e = exp.(x .- maximum(x; dims = 1)); e ./ sum(e; dims = 1))
    for f in (x -> sum(abs2, sum(x; dims = 1)), x -> sum(abs2, sum(sin, x; dims = 1)),
            x -> sum(abs2, maximum(x; dims = 1)), x -> sum(abs2, softmax(x))),
        b in BOTH

        @test Array(DI.gradient(f, b, JLArray(x))) ≈ DI.gradient(f, b, x)
    end
    # An operation that does not commute takes another kernel, which reads in the same way
    last_row(x) = sum(abs2, reduce((a, b) -> b, x; dims = 1, init = zero(T)))
    @test Array(DI.gradient(last_row, REV, JLArray(x))) ≈
          [(i == m) * 2x[i, j] for i in 1:m, j in 1:3]
end

@testset "Singular determinant, and a maximum reached twice" for b in BOTH
    A_sing = [1.0 2.0; 2.0 4.0]
    # JLArrays 0.5 cannot compute `det` itself, without any derivative: it gives the array to LAPACK
    @test_broken isapprox(
        Array(DI.gradient(det, b, JLArray(A_sing))), [4.0 -2.0; -2.0 1.0]; rtol = 1e-12)
    M_tie = [1.0 1.0; 0.0 0.0]
    @test Array(DI.gradient(maximum, b, JLArray(M_tie))) ≈ [0.5 0.5; 0.0 0.0]
end

@testset "Reductions along dimensions" begin
    X = [0.3 1.2; 0.7 0.5]
    @testset "$r, dims = $d" for r in (sum, prod, maximum, minimum), d in (1, (1, 2))
        h = x -> sum(abs2, r(x; dims = d))
        @test Array(DI.gradient(h, REV, jl(X))) ≈ DI.gradient(h, FWD, X)
    end
end

@testset "Forward over reverse through AcceleratedKernels" begin
    x = Float32[0.4, 1.2, 0.7]
    v = Float32[0.2, -0.5, 0.9]
    backend = DI.SecondOrder(FWD, REV)
    captured(x) = (a = sum(x); sum(t -> a * t, x))
    for (f, H) in ((x -> sum(sin, x), Diagonal(-sin.(x))),
        (captured, fill(2.0f0, 3, 3)),
        (x -> sum(abs2, sum(x; dims = 1)), fill(2.0f0, 3, 3)))
        @test Array(only(DI.hvp(f, backend, JLArray(x), (JLArray(v),)))) ≈ H * v
        @test Array(DI.hessian(f, backend, JLArray(x))) ≈ H
    end
end

@testset "Products with an adjoint or a transpose" begin
    A = [0.3 0.7 1.1; 0.9 0.4 1.3]
    v = [0.4, 1.2, 0.7]
    cases = Any[
        (A -> sum(sin, A * A'), A), (A -> sum(sin, A' * A), A),
        (A -> sum(sin, A * transpose(A)), A), (A -> sum(sin, (A * A') * A), A),
        (A -> sum(sin, (2 .* A)' * (A .^ 2)), A),
        (A -> sum(sin, (A .^ 2)' * (A * A')'), A),
        (v -> sum(sin, v * v'), v), (v -> sum(sin, v' * (v * v')), v)]
    for (f, x) in cases, backend in BOTH
        @test Array(DI.gradient(f, backend, JLArray(x))) ≈ DI.gradient(f, backend, x)
    end
end

# A kernel takes by value the numbers that a function holds, constant or not, and gives back their cotangent
@testset "Reductions of a function that holds numbers" begin
    x, M = [0.4, 1.2, 0.7], [0.3 0.7 1.1; 0.9 0.4 1.3]
    a = 2.0
    for (f, x) in ((x -> sum(t -> a * t^2, x), x), (x -> maximum(t -> a * t^2, x), x),
            (x -> (s = sum(x); sum(t -> s * t^2, x)), x),
            (x -> (s = sum(x); p = prod(x); sum(t -> s * t + p * t^2, x)), x),
            (x -> (s = sum(x); mapreduce(t -> s * t^2, +, x; init = 1.0)), x),
            (x -> (s = sum(x); sum(abs2, sum(t -> s * t^2, x; dims = 1))), M)),
        b in BOTH

        @test Array(DI.gradient(f, b, JLArray(x)))≈reshape(fd(f, x), size(x)) rtol=1e-6
    end
    # A number and an array
    f = x -> (s = sum(x); y = 2 .* x; sum(t -> s * t^2 * y[1], x))
    @test Array(DI.gradient(f, REV, JLArray(x)))≈fd(f, x) rtol=1e-6
end

# Some of them have no linear index: the kernels read them by row and column
@testset "Reductions of a wrapped array" begin
    M = [0.3 0.7 1.1; 0.9 0.4 1.3]
    for wrap in (adjoint, transpose, x -> view(x, 1:2, 2:3),
            x -> PermutedDimsArray(x, (2, 1)), x -> UpperTriangular(x * x'),
            x -> Symmetric(x * x')),
        b in BOTH

        f = x -> (s = sum(x); sum(t -> s * sin(t), wrap(x)))
        @test Array(DI.gradient(f, b, JLArray(M)))≈reshape(fd(f, M), size(M)) rtol=1e-6
    end
end

# A source that is not a plain array is read through its indices, also when an argument of a broadcast is smaller than the result
@testset "Reductions along dimensions of any source" begin
    M = [0.3 0.7 1.1; 0.9 0.4 1.3]
    for f in (x -> sum(abs2, x'; dims = 1), x -> sum(sin, x'; dims = 2),
            x -> sum(abs2, view(x, 1:2, 2:3); dims = 1),
            x -> sum(abs2, PermutedDimsArray(x, (2, 1)); dims = 2),
            x -> maximum(sin, x'; dims = 1),
            x -> (s = sum(x); sum(t -> s * t^2, x'; dims = 1))),
        b in BOTH

        g = x -> sum(f(x) .^ 3)
        @test Array(DI.gradient(g, b, JLArray(M)))≈reshape(fd(g, M), size(M)) rtol=1e-6
    end
    for (lazy, f) in (
            (x -> Base.broadcasted(*, x', x'), x -> x' .* x'),
            (x -> Base.broadcasted(*, x, sum(x; dims = 2)), x -> x .* sum(x; dims = 2)),
            (x -> Base.broadcasted(*, x, sum(x; dims = 1)), x -> x .* sum(x; dims = 1))),
        b in BOTH

        ref = reshape(fd(x -> sum(sum(f(x); dims = 1) .^ 3), M), size(M))
        @test Array(DI.gradient(
            x -> sum(sum(lazy(x); dims = 1) .^ 3), b, JLArray(M)))≈ref rtol=1e-6
    end
end

# The function is that of the broadcast itself, or is held by an object of AcceleratedKernels
@testset "Reductions of several arrays" begin
    x, M = [0.4, 1.2, 0.7], [0.3 0.7 1.1; 0.9 0.4 1.3]
    for (f, x) in ((x -> (s = sum(x); mapreduce((t, u) -> s * t * u, +, x, x)), x),
            (
                x -> (s = sum(x);
                sum(
                    abs2, mapreduce((t, u) -> s * t * u, +, x, x; dims = 1))),
                M),
            (x -> (y = 2 .* x; mapreduce((t, u) -> y[1] * t * u, +, x, x)), x),
            (x -> (s = sum(x); y = 2 .* x; mapreduce((t, u) -> s * y[2] * t * u, +, x, x)),
                x)),
        b in BOTH

        X = JLArray(x)
        @test Array(DI.gradient(f, b, X))≈reshape(fd(f, x), size(x)) rtol=1e-6
        @test Array(X) == x
    end
end

# The host reads the only element
@testset "Reductions of one element" begin
    x = [0.4, 1.2, 0.7]
    for f in (x -> sum(sin, x[2:2]), x -> maximum(abs2, x[2:2]), x -> prod(x[2:2]),
            x -> mapreduce(abs2, +, x[2:2]; init = 1.0)),
        b in BOTH

        @test Array(DI.gradient(f, b, JLArray(x)))≈fd(f, x) rtol=1e-6
    end
end

@testset "Indices" begin
    X = [1.0 2 3; 4 5 6]
    for inds in (
        (Bool[1, 0], :), (:, Bool[1, 0, 1]), (Bool[1 0 1; 0 1 0],), ([1, 1], 2),
        ([1, 1], [3, 3, 1]), (Bool[1, 0], [2, 2]), ([6, 1, 1],), ([6 1; 1 2],),
        (:, [3, 3]), (2:-1:1, [1, 1]), (Int[], :), (falses(2, 3),))
        f(x) = sum(abs2, x[inds...])
        @test vec(Array(DI.gradient(f, REV, JLArray(X))))≈vec(fd(f, X)) rtol=1e-6
    end
    # The size of the indices times that of the array would be 80 GB here
    long = JLArray(ones(100_000))
    idx = JLArray(repeat(1:50_000, 2))
    g = DI.gradient(x -> sum(abs2, x[idx]), REV, long)
    @test Array(g) == [fill(4.0, 50_000); zeros(50_000)]
    x = [0.3, 0.9, 1.4]
    cubes(i) = x -> sum(x[i] .^ 3)
    i = [2, 2, 3]
    for inner in BOTH
        H = DI.hessian(cubes(JLArray(i)), DI.SecondOrder(FWD, inner), JLArray(x))
        @test Array(H) ≈ [0 0 0; 0 12x[2] 0; 0 0 6x[3]]
    end
end

@testset "Concatenation with a number" begin
    x = [1.0, 2.0, 3.0]
    for f in (x -> sum(abs2, vcat(x[1:2], sum(x))),
        x -> sum(abs2, hcat(sum(x), permutedims(x))))
        @test Array(DI.gradient(f, REV, JLArray(x)))≈fd(f, x) rtol=1e-6
    end
end

end # module
