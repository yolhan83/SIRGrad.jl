# Forward mode of arrays that compute their elements when they are read. Included by `runtests.jl`.

module ForwardLazyArrays

using Test, LinearAlgebra, SIRGrad, ChainRulesCore, StaticArrays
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
# Every element reads the first number
struct First <: AbstractVector{Float64}
    a::Vector{Float64}
end
Base.size(f::First) = size(f.a)
Base.getindex(f::First, i::Int) = f.a[1]^2
# From the last element to the first one
struct Backwards <: AbstractVector{Float64}
    a::Vector{Float64}
end
Base.size(b::Backwards) = size(b.a)
Base.getindex(b::Backwards, i::Int) = b.a[i]^2
Base.iterate(b::Backwards, i = length(b)) = i < 1 ? nothing : (b[i], i - 1)
# From the smallest element to the largest one
struct Sorted <: AbstractVector{Float64}
    a::Vector{Float64}
end
Base.size(s::Sorted) = size(s.a)
Base.getindex(s::Sorted, i::Int) = s.a[i]
Base.setindex!(s::Sorted, v, i::Int) = (s.a[i] = v)
function Base.iterate(s::Sorted, (order, k) = (sortperm(s.a), 1))
    return k > length(order) ? nothing : (s.a[order[k]], (order, k + 1))
end
struct Mixed <: AbstractVector{Float64}
    a::Vector{Float64}
    b::Vector{Float64}
    c::Float64
end
Base.size(m::Mixed) = size(m.a)
Base.getindex(m::Mixed, i::Int) = m.a[i]^2 * m.b[i] + m.c
# Writable, with such an array in a field that `getindex` does not read
struct Buffer{T,A} <: AbstractVector{T}
    data::Vector{T}
    other::A
end
Base.size(b::Buffer) = size(b.data)
Base.getindex(b::Buffer, i::Int) = b.data[i]
Base.setindex!(b::Buffer, v, i::Int) = (b.data[i] = v)
# With a rule for one direction of a function that modifies it
struct Reversed <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(r::Reversed) = size(r.data)
Base.getindex(r::Reversed, i::Int) = r.data[i]
Base.setindex!(r::Reversed, v, i::Int) = (r.data[i] = v)
function SIRGrad.forward_rule(::typeof(reverse!), xs::Tuple{Reversed}, dxs::Tuple)
    reverse!(xs[1].data)
    dxs[1] === nothing || reverse!(dxs[1].data)
    return (xs[1], dxs[1])
end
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
            s -> dot(circshift(view(s, 1:3), 1), [1, 2, 3]),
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

@testset "The parent of a wrapper says whether its elements are computed" begin
    s = Squares(A)
    for wrap in (adjoint, transpose, Symmetric, x -> view(x, :, :),
        x -> reshape(x, 4), x -> PermutedDimsArray(x, (2, 1)), x -> transpose(view(x, :, :)))
        tt = SIRGrad.TypeRef(Tuple{typeof(wrap(s))})
        f = SIRGrad.FuncRef(sum)
        @test SIRGrad._is_computed_array_call(f, tt, Base.get_world_counter())
        @test !SIRGrad.needs_structural_read(typeof(wrap(A)))
    end
    # Reverse mode too: the parent cannot receive a derivative
    for wrap in (adjoint, transpose, x -> reshape(x, 4)), f in (sum, s -> sum(abs2, s))
        @test DI.gradient(f ∘ wrap ∘ Squares, rev, A) ≈ DI.gradient(f ∘ squares, rev, A)
    end
end

# The tangent of a `SVector` holds those of its elements: it keeps the rules of any array
@testset "An array stored by value" begin
    x, M = SVector(0.4, 1.2, 0.7), [2.0 0.3 0.1; 0.2 1.5 0.4; 0.1 0.2 1.8]
    config = SIRGrad.SIRGradConfig(forward = true)
    for a in (x, x * x', transpose(x), Diagonal(x))
        @test SIRGrad.resolve_forward_rule(
            SIRGrad.FuncRef(sum), Tuple{typeof(a)}, config) === :rule
        @test !SIRGrad.needs_structural_read(typeof(a))
    end
    for f in (x -> sum(abs2, M \ x), x -> sum(abs2, sum(x * x'; dims = 1)))
        @test DI.gradient(f, fwd, x) ≈ DI.gradient(f, fwd, Vector(x))
    end
end

@testset "A type that is only known at run time" begin
    M = [0.3 0.7; 0.9 0.4]
    for wrap in (adjoint, transpose, Symmetric), f in (tr, sum, s -> sum(abs2, s * A))
        for g in (f ∘ wrap, s -> f(Any[wrap(s)][1])::Float64)
            @test DI.gradient(g ∘ Squares, fwd, M) ≈ DI.gradient(g ∘ squares, fwd, M)
        end
    end
end

# A copy of its elements must not replace an argument that the function modifies, nor the function run once for each direction
@testset "An argument that the function modifies" begin
    v = [0.9, 0.4, 1.3]
    directions = ([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0])
    fill_buffer(f!) = x -> (b = Buffer(copy(x), Squares(x)); f!(b, x); sum(abs2, b.data))
    for (f, g) in (
        fill_buffer((b, x) -> OMT.tmap!(sin, b, x)) => x -> sum(abs2, sin.(x)),
        fill_buffer((b, x) -> OMT.tmap!(sin, b, b.other)) => x -> sum(abs2, sin.(x .^ 2)),
        fill_buffer((b, x) -> copyto!(b, b.other)) => x -> sum(abs2, x .^ 2),
        fill_buffer((b, x) -> b .= b.other .* x) => x -> sum(abs2, x .^ 3),
        (x -> reverse!(Reversed(copy(x)))[1]) => x -> x[3])
        for h in (f, x -> (Any[f][1])(x)::Float64), k in (1, 3)
            y, dys = DI.value_and_pushforward(h, fwd, v, directions[1:k])
            @test y ≈ g(v)
            @test collect(dys) ≈ DI.gradient(g, fwd, v)[1:k]
        end
    end
end

@testset "The elements are read when the program reads them" begin
    v = [2.0, 3.0]
    # The first write changes what the next ones read
    function overwritten(x)
        a = copy(x)
        OMT.tmap!(identity, a, First(a); scheduler = OMT.SerialScheduler())
        return sum(a)
    end
    splat(x) = -(Backwards(x)...)
    # OhMyThreads goes through the array with `iterate` when one task reads all of it, and with the indices in the other cases
    w = [1.0, 10.0]
    serial, one_chunk = OMT.SerialScheduler(), OMT.DynamicScheduler(; nchunks = 1)
    greedy = OMT.GreedyScheduler(; ntasks = 2)
    mapped(x) = first(OMT.tmap(identity, Backwards(x); scheduler = serial))
    chunked(x) = first(OMT.tmap(identity, Backwards(x); scheduler = one_chunk))
    reduced(x) = OMT.tmapreduce(identity, (a, b) -> a, Backwards(x); scheduler = serial)
    pairs_of(scheduler) = x -> OMT.tmapreduce(*, +, Backwards(x), w; scheduler)
    for (f, y, g) in ((overwritten, 20, [36, 0]), (splat, 5, [-4, 6]),
            (mapped, 9, [0, 6]), (chunked, 4, [4, 0]), (reduced, 9, [0, 6]),
            (pairs_of(serial), 49, [40, 6]), (pairs_of(one_chunk), 49, [40, 6]),
            (pairs_of(greedy), 49, [40, 6])),
        backend in (fwd, AutoSIRGradForward(; chunksize = 1))

        value, gradient = DI.value_and_gradient(f, backend, v)
        @test value ≈ y && gradient ≈ g
    end
end

# From the smallest element to the largest one: the order of a tangent is not that of the array
@testset "An `iterate` that depends on the values" begin
    v, w, serial = [3.0, 1.0, 2.0], [1.0, 10.0, 100.0], OMT.SerialScheduler()
    for f in (
        x -> dot(OMT.tmap(abs2, x; scheduler = serial), w), x -> dot(map(abs2, x), w),
        x -> OMT.tmapreduce(*, +, x, w; scheduler = serial), x -> dot(collect(x), w),
        x -> (r = Ref(0.0); OMT.tforeach(y -> (r[] = 2r[] + y), x; scheduler = serial); r[]),
        x -> ((a, b, c) -> a + 10b + 100c)(x...))
        y, g = DI.value_and_gradient(f ∘ Sorted, fwd, v)
        # `v[[2, 3, 1]]` is sorted
        @test y ≈ f(v[[2, 3, 1]])
        @test g ≈ DI.gradient(x -> f(x[[2, 3, 1]]), fwd, v)
    end
end

@testset "A function that returns an array that computes its elements" begin
    v, seed = [0.9, 0.4, 1.3], [1.0, 2.0, 3.0]
    # Each element reads all the fields
    fields(x) = Mixed(x, 2x, x[1])
    fields_of(x) = 2 .* x .^ 3 .+ x[1]
    unstable(x) = Any[Squares(x)][1]
    one_by_one = AutoSIRGradForward(; chunksize = 1)
    # Reverse mode cannot read one element of a view of such an array
    views = (
        transpose ∘ Squares => squares, (x -> view(Squares(x), 1:2)) => x -> x[1:2] .^ 2)
    others = (Squares => squares, fields => fields_of, Sorted => identity,
        (x -> Mixed(seed, seed, x[2])) => x -> seed .^ 3 .+ x[2])
    for (cases, backends) in ((views, (fwd, one_by_one)), (others, (fwd, one_by_one, rev))),
        (f, g) in cases

        J = DI.jacobian(g, fwd, v)
        for backend in backends
            @test DI.jacobian(f, backend, v) ≈ J
            y, K = DI.value_and_jacobian(f, backend, v)
            @test [y[i] for i in 1:length(y)] ≈ g(v) && K ≈ J
        end
        @test vec(only(DI.pushforward(f, fwd, v, (seed,)))) ≈ J * seed
    end
    @test DI.jacobian(unstable, fwd, v) ≈ DI.jacobian(squares, fwd, v)
    @test only(DI.pullback(Squares, rev, v, (seed,))) ≈ 2 .* v .* seed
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
