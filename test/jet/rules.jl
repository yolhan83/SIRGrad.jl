# The rules, which neither the compiler part above nor `test/static.jl` reads: they run with the differentiated code. Read from
# their signatures, they take any type, and dynamic calls are expected. With the types of the calls that SIRGrad emits, none
# are: a rule whose result has no concrete type gives the next order a code without types.
#
# These calls come from the code generated for the programs below, at the first orders.
module RuleChecks
using SIRGrad, LinearAlgebra
import DifferentiationInterface as DI
const S = SIRGrad

struct Pair2{T}
    a::T
    b::Vector{T}
end
function loop(x)
    s = zero(eltype(x))
    for i in eachindex(x)
        s += x[i]^4 * sin(x[1])
    end
    return s
end
broadcasts(x) = sum(sin.(x) .* exp.(x) .+ x .^ 2)
function branches(x)
    y = x[1]
    for v in x
        y = v > 0.5 ? y * v : y + sin(v)
    end
    return y^2
end
function objects(x)
    p = Pair2(x[1], x .^ 2)
    q = Pair2(p.a * 2, p.b .+ p.a)
    return sum(q.b) * q.a
end
network(x) = sum(abs2, tanh.(reshape(x[1:4], 2, 2) * x[3:4]))
function mutation(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = x[i]^2
    end
    push!(y, x[1])
    return sum(y)
end
function solve(x)
    A = [x[1]+3 x[2]; x[3] x[4]+3]
    return sum(A \ x[1:2]) + logdet(A)
end
reductions(x) = maximum(x) * prod(x) + norm(x) + dot(x, x)
arrays(x) = sum(abs2, vcat(x, 2x)) + sum(cumsum(x) .* reverse(x))

const X = [0.3, 0.7, 0.55, 0.9]
inside(f, b) = x -> sum(DI.gradient(f, b, x))
captured(f, prep, b) = x -> sum(DI.gradient(f, prep, b, x))

function differentiate_programs()
    F, R = AutoSIRGradForward(chunksize = 2), AutoSIRGrad()
    for f in (
        loop, broadcasts, branches, objects, network, mutation, solve, reductions, arrays)
        DI.gradient(f, R, X)
        DI.gradient(f, F, X)
        DI.gradient(inside(f, R), F, X)
        DI.gradient(inside(f, F), F, X)
    end
    # Third order, where the derivative of a call of a generated closure is itself differentiated
    for f in (loop, broadcasts, branches, objects)
        g = captured(f, DI.prepare_gradient(f, R, X), R)
        DI.gradient(captured(g, DI.prepare_gradient(g, F, X), F), F, X)
    end
    return nothing
end

# The calls of functions of SIRGrad in the code that it generated, with concrete types only
function emitted_calls()
    calls = Set{Any}()
    for sci in collect(values(S._CLOSURE_SOURCES))
        types = S._analysis_index(sci).types
        args = S._map_types(S.widen_type, sci.argtypes)
        S.IRStructurizer.walk(sci) do inst, _
            stmt = S._statement(inst)
            Meta.isexpr(stmt, :call) || return nothing
            call = S._extract_call(stmt)
            f = call.fn.f
            f isa Function && !(f isa Core.Builtin) && parentmodule(f) === S ||
                return nothing
            tt = Tuple{(S._orig_type(a, args, types).type for a in call.args)...}
            Base.isdispatchtuple(tt) && push!(calls, (f, tt))
            return nothing
        end
    end
    return calls
end

function is_closed(@nospecialize T)
    T === Union{} || isconcretetype(T) ||
        T isa Union && all(is_closed, Base.uniontypes(T))
end
# `forward_rule(sum)`, or `zero_tangent_batch`
function call_name(f, tt)
    f in (S.forward_rule, S.augmented_rule, S.reverse_rule) || return string(nameof(f))
    k = findfirst(T -> T <: Function || Base.isType(T), collect(tt.parameters))
    k === nothing && return string(nameof(f))
    T = tt.parameters[k]
    g = isdefined(T, :instance) ? nameof(T.instance) : T
    return string(nameof(f), "(", g, ")")
end
end # module
