# Standalone extension tests. Run with the deps in test/accelerated_kernels/Project.toml.
module TestAcceleratedKernels

using Test, SIRGrad, JLArrays
import AcceleratedKernels as AK, DifferentiationInterface as DI, GPUArrays
import Atomix, KernelAbstractions, KernelInterface

GPUArrays.allowscalar(false)
@test Base.get_extension(SIRGrad, :SIRGradAcceleratedKernelsExt) !== nothing
const rev = AutoSIRGrad(; chainrules_fallback = false, enzyme_rules = false)
const fwd = AutoSIRGradForward(; chainrules_fallback = false, enzyme_rules = false)
const u = Float32.(1:16) ./ 16
const v = Float32[8, 1, 14, 4, 11, 7, 6, 12, 16, 2, 9, 10, 5, 13, 3, 15] ./ 16
const x = JLArray(v)
@test !AK.runs_threads(AK.get_backend(x))
const wt = JLArray(u)
const grid = JLArray(u .+ 0.01f0)
const weights4 = JLArray(u[1:4])
const dir = JLArray(reverse(u))
weighted(a) = sum(a .* wt)

function check(n, f, d)
    @testset "$n" begin
        @test Array(DI.gradient(f, rev, copy(x))) ≈ d
        @test only(DI.pushforward(f, fwd, copy(x), (dir,))) ≈ sum(d .* reverse(u))
    end
end

amap(x) = AK.map(abs2, x)
amapbang(x) = AK.map!(abs2, similar(x), x)
function each(x)
    y = similar(x)
    AK.foreachindex(i -> (@inbounds y[i] = abs2(x[i])), x)
    y
end
asum(x) = AK.sum(x)
amr(x) = AK.mapreduce(abs2, +, x)
ared(x) = AK.reduce(+, x)
axesmap(x) = begin
    y = similar(x)
    AK.foraxes(i -> (@inbounds y[i] = abs2(x[i])), x, 1)
    y
end
check("sum", asum, ones(Float32, 16))
check("reduce", ared, ones(Float32, 16))
check("mapreduce", amr, 2v)
const device = KernelAbstractions.get_backend(x)
function cartesian_loss(a)
    indices = CartesianIndices(axes(a))
    return AK.mapreduce(i -> @inbounds(a[i]*a[i]), +, indices; backend = device)
end
check("CartesianIndices", cartesian_loss, 2v)
function inner_product(a, b)
    AK.mapreduce(i -> a[i] * b[i], +, Base.OneTo(length(a)); backend = device)
end
@test Array(DI.gradient(inner_product, rev, x, DI.Constant(wt))) ≈ u
linear_loss(a) = AK.mapreduce(i -> abs2(a[i]), +, LinearIndices(a); backend = device)
@test Array(DI.gradient(linear_loss, rev, x)) ≈ 2v
check(
    "strided range", a -> AK.mapreduce(i -> abs2(a[i]), +, 1:2:length(a); backend = device),
    2v .* isodd.(eachindex(v)))
check("explicit vector backend", a -> AK.mapreduce(abs2, +, a; backend = device), 2v)
for dims in ((8, 8), (3, 7, 5), (8201,))
    a = JLArray(randn(Float32, dims))
    @test Array(DI.gradient(cartesian_loss, rev, a)) ≈ 2Array(a)
end
pair(t) = (t, t * t)
combine(a, b) = (a[1] + b[1], a[2] + b[2])
function moments(x, ::Val{D}) where {D}
    AK.mapreduce(pair, combine, x; dims = D, init = (0.0f0, 0.0f0))
end
moment_score(t) = 2.0f0 * t[1] - 3.0f0 * t[2]
function active_initial(x)
    moment_score(AK.mapreduce(pair, combine, x; init = (sum(x), sum(abs2, x))))
end
function index_moments(x)
    indices = CartesianIndices(x)
    return moment_score(AK.mapreduce(i -> pair(x[i]), combine, indices;
        backend = device, init = (0.0f0, 0.0f0)))
end
@test Array(DI.gradient(active_initial, rev, x)) ≈ 4.0f0 .- 12.0f0 .* v
@test Array(DI.gradient(index_moments, rev, x)) ≈ 2.0f0 .- 6.0f0 .* v
energy(x, ::Val{D}) where {D} = sum(AK.mapreduce(abs2, +, x; dims = D))
@testset "mapreduce over dimensions" begin
    a = JLArray(reshape(Float32.(1:80) ./ 80, 8, 10))
    for d in (1, 2, (1, 2))
        dim = Val(d)
        @test Array(DI.gradient(z -> energy(z, dim), rev, a)) ≈ 2Array(a)
        f = z -> moments(z, dim)
        y = f(a)
        dy = fill!(similar(y), (2.0f0, -3.0f0))
        result, (g,) = DI.value_and_pullback(f, rev, a, (dy,))
        @test Array(result) == Array(y)
        @test Array(g) ≈ 2.0f0 .- 6.0f0 .* Array(a)
    end
end

check("mapreducedim!",
    x -> sum(AK.mapreducedim!(abs2, +, similar(x, 1), x; overwrite = true)), 2v)
check("prod", x -> AK.prod(1.0f0 .+ x), prod(1.0f0 .+ v) ./ (1.0f0 .+ v))
check("minimum", x -> AK.minimum(x), Float32.(v .== minimum(v)))
check("maximum", x -> AK.maximum(x), Float32.(v .== maximum(v)))
pred(z) = z > 0.52f0
check("count", x -> sum(x) * AK.count(pred, x), fill(Float32(count(pred, v)), 16))
check("any", x -> AK.any(pred, x) ? sum(x) : -sum(x), ones(Float32, 16))
check("all", x -> AK.all(pred, x) ? sum(x) : -sum(x), -ones(Float32, 16))
check("findall", x -> sum(x) * Float32(sum(AK.findall(pred, x))),
    fill(Float32(sum(findall(pred, v))), 16))
check("findall_items", x -> sum(AK.findall(pred, x; items = x)), Float32.(pred.(v)))
check("searchsortedfirst!", x -> sum(x .* AK.searchsortedfirst!(similar(x, Int), grid, x)),
    Float32.(searchsortedfirst.(Ref(u .+ 0.01f0), v)))
check("searchsortedlast!", x -> sum(x .* AK.searchsortedlast!(similar(x, Int), grid, x)),
    Float32.(searchsortedlast.(Ref(u .+ 0.01f0), v)))
check("reverse!", x -> weighted(AK.reverse!(copy(x))), reverse(u))
check("reverse!2", x -> weighted(AK.reverse!(similar(x), x)), reverse(u))
check("reverse", x -> weighted(AK.reverse(x)), reverse(u))
check("foreachindex", x -> weighted(each(x)), 2v .* u)
check("foraxes", x -> weighted(axesmap(x)), 2v .* u)
check("map", x -> weighted(amap(x)), 2v .* u)
check("map!", x -> weighted(amapbang(x)), 2v .* u)
check("accumulate", x -> weighted(AK.accumulate(+, x)), reverse(cumsum(reverse(u))))
check("accumulate!", x -> weighted(AK.accumulate!(+, similar(x), x)),
    reverse(cumsum(reverse(u))))
check("cumsum", x -> weighted(AK.cumsum(x)), reverse(cumsum(reverse(u))))
check(
    "cumprod", x -> weighted(AK.cumprod(x)), reverse(cumsum(reverse(u .* cumprod(v)))) ./ v)
p0 = sortperm(v)
d0 = u[invperm(p0)]
check("sort", x -> weighted(AK.sort(x)), d0)
check("sort!", x -> weighted(AK.sort!(copy(x))), d0)
check("sort_by_key!", x -> begin
        y = copy(x)
        AK.sort_by_key!(copy(x), y)
        weighted(y)
    end, d0)
check("sortperm", x -> sum(x .* AK.sortperm(x)), Float32.(p0))
check("sortperm!", x -> sum(x .* AK.sortperm!(similar(x, Int), x)), Float32.(p0))
const rk = [2, 5, 9, 15]
ds = zeros(Float32, 16)
ds[p0[rk]] = u[1:4]
check("select", x -> sum(AK.select(x, rk) .* weights4), ds)
check("select!", x -> sum(AK.select!(similar(x, 4), x, rk) .* weights4), ds)
check("select2", x -> sum(AK.select(x, 2:3)), Float32.(in.(1:16, Ref(p0[2:3]))))
check("sin", z -> AK.mapreduce(sin, +, z), cos.(v))
check("Base.count", z -> Float32(Base.count(!iszero, z)), zeros(Float32, 16))
check("Base.mapreduce init", z -> mapreduce(abs2, +, z; init = 1.0f0), 2v)
struct _SqFunctor end
(::_SqFunctor)(z) = z * z
check("functor mapreduce", z -> AK.mapreduce(_SqFunctor(), +, z), 2v)
@testset "AK.mapreducedim! signatures" begin
    @test Array(DI.gradient(
        z -> sum(AK.mapreducedim!(abs2, +, JLArray(Float32[10]), z)), rev, copy(x))) ≈ 2v
    @test Array(DI.gradient(
        z -> sum(AK.mapreducedim!(abs2, +, JLArray(Float32[10]), z; init = 1.0f0)),
        rev, copy(x))) ≈ 2v
    @test Array(DI.gradient(
        z -> sum(mapreduce(abs2, +, z; dims = 1, init = 1.0f0)), rev, copy(x))) ≈ 2v
    M = JLArray(reshape(v, 4, 4))
    @test Array(DI.gradient(
        A -> sum(mapreduce(abs2, +, A; dims = 2, init = 1.0f0)), rev, M)) ≈
          reshape(2v, 4, 4)
    r = JLArray(Float32[10])
    @test Array(DI.gradient(
        dst -> sum(AK.mapreducedim!(abs2, +, copy(dst), x)), rev, r)) ≈ Float32[1]
    @test Array(DI.gradient(
        dst -> sum(AK.mapreducedim!(abs2, +, copy(dst), x; init = 1.0f0)), rev, r)) ≈
          Float32[0]
    @test_throws ArgumentError DI.derivative(
        a -> sum(AK.mapreducedim!(abs2, +, JLArray(Float32[0]), x; init = a)), rev, 1.0f0)
    @test only(DI.pushforward(
        z -> sum(AK.mapreducedim!(abs2, +, JLArray(Float32[10]), z; init = 1.0f0)),
        fwd, copy(x), (dir,))) ≈ sum(2v .* reverse(u))
    @test_throws ArgumentError DI.derivative(
        a -> sum(AK.mapreducedim!(abs2, +, JLArray(Float32[0]), x; init = a)), fwd, 1.0f0)
end
@testset "AK batch forward" begin
    d2 = JLArray(u)
    t1, t2 = DI.pushforward(z -> AK.sum(z), fwd, copy(x), (dir, d2))
    @test t1 ≈ sum(reverse(u)) && t2 ≈ sum(u)
    t1, t2 = DI.pushforward(
        z -> AK.mapreduce(abs2, +, z; init = 1.0f0), fwd, copy(x), (dir, d2))
    @test t1 ≈ sum(2v .* reverse(u)) && t2 ≈ sum(2v .* u)
    t1, t2 = DI.pushforward(z -> sum(AK.cumsum(z)), fwd, copy(x), (dir, d2))
    @test t1 ≈ sum(Float32.(16:-1:1) .* reverse(u)) && t2 ≈ sum(Float32.(16:-1:1) .* u)
    t1, t2 = DI.pushforward(z -> sum(AK.sort(z)), fwd, copy(x), (dir, d2))
    @test t1 ≈ sum(reverse(u)) && t2 ≈ sum(u)
end
@testset "AK.mapreduce Broadcasted / multi-array" begin
    @test Array(DI.gradient(z -> AK.mapreduce(*, +, z, wt), rev, copy(x))) ≈ u
    @test Array(DI.gradient(z -> mapreduce(*, +, z, wt), rev, copy(x))) ≈ u
    @test only(DI.pushforward(z -> mapreduce(*, +, z, wt), fwd, copy(x), (dir,))) ≈
          sum(u .* reverse(u))
    @test only(DI.pushforward(z -> AK.mapreduce(*, +, z, wt), fwd, copy(x), (dir,))) ≈
          sum(u .* reverse(u))
    t1, t2 = DI.pushforward(z -> AK.mapreduce(*, +, z, wt), fwd, copy(x), (dir, wt))
    @test t1 ≈ sum(u .* reverse(u)) && t2 ≈ sum(u .* u)
    g1, g2 = SIRGrad.gradient(((a, b),) -> AK.mapreduce(*, +, a, b), (copy(x), copy(wt)))
    @test Array(g1) ≈ u && Array(g2) ≈ v
    M1 = JLArray(reshape(v, 4, 4))
    M2 = JLArray(reshape(u, 4, 4))
    @test Array(DI.gradient(A -> AK.mapreduce(*, +, A, M2), rev, copy(M1))) ≈
          reshape(u, 4, 4)
    @test Array(DI.gradient(
        A -> sum(AK.mapreduce(*, +, A, M2; dims = 1)), rev, copy(M1))) ≈ reshape(u, 4, 4)
    @test Array(DI.gradient(
        A -> sum(AK.mapreduce(*, +, A, M2; dims = 2)), rev, copy(M1))) ≈ reshape(u, 4, 4)
    gm1, gm2 = SIRGrad.gradient(
        ((a, b),) -> sum(AK.mapreduce(*, +, a, b; dims = 1)), (copy(M1), copy(M2)))
    @test Array(gm1) ≈ reshape(u, 4, 4) && Array(gm2) ≈ reshape(v, 4, 4)
    @test only(DI.pushforward(
        A -> sum(AK.mapreduce(*, +, A, M2; dims = 1)),
        fwd, copy(M1), (JLArray(ones(Float32, 4, 4)),))) ≈ sum(u)
    @test Array(DI.gradient(
        A -> sum(AK.mapreduce(
            i -> A[i]^2, +, LinearIndices(axes(A)); dims = 1, backend = AK.get_backend(A))),
        rev, copy(M1))) ≈ reshape(2v, 4, 4)
    @test only(DI.pushforward(
        A -> sum(AK.mapreduce(
            i -> A[i]^2, +, LinearIndices(axes(A)); dims = 1, backend = AK.get_backend(A))),
        fwd, copy(M1), (JLArray(ones(Float32, 4, 4)),))) ≈ sum(2v)
end
# AK reads several numbers at once when the number of rows allows it
@testset "Packed reads of $T, $m rows" for T in (Float32, Float64), m in (3, 4, 8)
    x = T[sin(i * j) + i / 10 for i in 1:m, j in 1:3]
    d = cos.(x) .* 2 .* sum(sin, x; dims = 1)
    f(x) = sum(abs2, AK.mapreduce(sin, +, x; init = zero(T), dims = 1))
    @test Array(DI.gradient(f, rev, JLArray(x))) ≈ d
    for chunksize in (1, 4)
        backend = AutoSIRGradForward(; chunksize, chainrules_fallback = false)
        @test Array(DI.gradient(f, backend, JLArray(x))) ≈ d
    end
end
@testset "Generic kwargs (sort, accumulate, boolean indexing)" begin
    p_rev = sortperm(v; rev = true)
    d_rev = u[invperm(p_rev)]
    @test Array(DI.gradient(z -> sum(sort(z; rev = true) .* wt), rev, copy(x))) ≈ d_rev
    @test only(DI.pushforward(z -> sum(sort(z; rev = true) .* wt), fwd, copy(x), (dir,))) ≈
          sum(d_rev .* reverse(u))
    M = JLArray(reshape(v, 4, 4))
    dM = JLArray(ones(Float32, 4, 4))
    @test Array(DI.gradient(A -> sum(sort(A; dims = 1)), rev, copy(M))) ≈
          ones(Float32, 4, 4)
    @test only(DI.pushforward(A -> sum(sort(A; dims = 1)), fwd, copy(M), (dM,))) ≈ 16.0f0
    @test Array(DI.gradient(A -> sum(accumulate(+, A; dims = 1)), rev, copy(M))) ≈
          Float32[4 4 4 4; 3 3 3 3; 2 2 2 2; 1 1 1 1]
    @test only(DI.pushforward(A -> sum(accumulate(+, A; dims = 1)), fwd, copy(M), (dM,))) ≈
          40.0f0
    @test Array(DI.gradient(A -> sum(cumsum(A; dims = 1)), rev, copy(M))) ≈
          Float32[4 4 4 4; 3 3 3 3; 2 2 2 2; 1 1 1 1]
    @test only(DI.pushforward(A -> sum(cumsum(A; dims = 1)), fwd, copy(M), (dM,))) ≈ 40.0f0
    @test Array(DI.gradient(z -> sum(cumsum(z)), rev, copy(x))) ≈ Float32.(16:-1:1)
    @test only(DI.pushforward(z -> sum(cumsum(z)), fwd, copy(x), (dir,))) ≈
          sum(Float32.(16:-1:1) .* reverse(u))
    Msmall = JLArray(Float32.(reshape(1:16, 4, 4)) ./ 10.0f0)
    ref_cp = DI.gradient(A -> sum(cumprod(A; dims = 1)), rev, Array(Msmall))
    @test Array(DI.gradient(A -> sum(cumprod(A; dims = 1)), rev, copy(Msmall))) ≈ ref_cp
    @test only(DI.pushforward(A -> sum(cumprod(A; dims = 1)), fwd, copy(Msmall), (dM,))) ≈
          sum(ref_cp)
    @test Array(DI.gradient(z -> sum(accumulate(+, z; init = 1.0f0)), rev, copy(x))) ≈
          Float32.(16:-1:1)
    @test only(DI.pushforward(
        z -> sum(accumulate(+, z; init = 1.0f0)), fwd, copy(x), (dir,))) ≈
          sum(Float32.(16:-1:1) .* reverse(u))
    mask = JLArray(v .> 0.5f0)
    # With the rule of ChainRules: in reverse mode, the code of GPUArrays has an `invoke` of a more general method, which SIRGrad refuses
    with_rules = AutoSIRGrad(; chainrules_warn = false, enzyme_rules = false)
    @test Array(DI.gradient(z -> sum(z[mask]), with_rules, copy(x))) ≈ Float32.(v .> 0.5f0)
    @test only(DI.pushforward(z -> sum(z[mask]), fwd, copy(x), (dir,))) ≈
          sum(Float32.(v .> 0.5f0) .* reverse(u))
    @test Array(DI.gradient(
        z -> sum(z) + Float32(length(findall(mask))), rev, copy(x))) ≈ ones(Float32, 16)
    @test Array(DI.gradient(z -> AK.reduce((a, b) -> a + b, z), rev, copy(x))) ≈
          ones(Float32, 16)
    @test Array(DI.gradient(z -> sum(AK.accumulate((a, b) -> a + b, z)), rev, copy(x))) ≈
          Float32.(16:-1:1)
    @test only(DI.pushforward(
        z -> sum(AK.accumulate((a, b) -> a + b, z)), fwd, copy(x), (dir,))) ≈
          sum(Float32.(16:-1:1) .* reverse(u))
end
check("repeat", z -> sum(AK.select(z, [2, 2, 2, 9])),
    Float32.(3 .* ((1:16) .== p0[2]) .+ ((1:16) .== p0[9])))
check("reuse", z -> sum(z) + AK.mapreduce(abs2, +, z) + sum(AK.cumsum(z)),
    ones(Float32, 16) + 2v + Float32.(16:-1:1))
check("sortrestore", z -> begin
        a = sum(abs2, z)
        y = AK.sort!(z)
        a + weighted(y)
    end, 2v + d0)
for n in (17, 4097, 8201)
    z = JLArray(rand(Float32, n))
    @test Array(DI.gradient(amr, rev, z)) ≈ 2Array(z)
end
for n in (257, 8193)
    z = JLArray(rand(Float32, n))
    @test Array(DI.gradient(z -> sum(AK.cumsum(z)), rev, z)) ≈ Float32.(n:-1:1)
end
end
