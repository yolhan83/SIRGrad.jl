# julia --project=benchmark benchmark/fastmath.jl
# Compare prepared derivatives of the same reduction, with and without @fastmath.
import DifferentiationInterface as DI
using SIRGrad, BenchmarkTools

function sum_squares(x)
    s = zero(eltype(x))
    @inbounds for i in eachindex(x)
        s += x[i] * x[i]
    end
    return s
end

@fastmath function fast_sum_squares(x)
    s = zero(eltype(x))
    @inbounds for i in eachindex(x)
        s += x[i] * x[i]
    end
    return s
end

function measure(f, x)
    rev, fwd = AutoSIRGrad(), AutoSIRGradForward()
    dx = (ones(eltype(x), length(x)),)
    g = similar(x)
    pg = DI.prepare_gradient(f, rev, x)
    pf = DI.prepare_pushforward(f, fwd, x, dx)
    @assert DI.gradient!(f, g, pg, rev, x) ≈ 2x
    @assert only(DI.pushforward(f, pf, fwd, x, dx)) ≈ 2sum(x)
    println(f, " ", eltype(x), " n=", length(x))
    @btime $f($x)
    @btime DI.pushforward($f, $pf, $fwd, $x, $dx)
    @btime DI.gradient!($f, $g, $pg, $rev, $x)
    return nothing
end

for T in (Float32, Float64), n in (256, 4096, 65536), f in (sum_squares, fast_sum_squares)
    measure(f, fill(T(0.75), n))
end
