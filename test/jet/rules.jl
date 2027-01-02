# The rules, which neither the compiler part above nor `test/static.jl` reads: they run with the differentiated code. Read from
# their signatures, they take any type, and dynamic calls are expected. With the types of the calls that SIRGrad emits, none
# are: a rule whose result has no concrete type gives the next order a code without types.
#
# These calls come from the code generated for the programs below, at the first orders.
module RuleChecks
using SIRGrad, LinearAlgebra, Test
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

# With the preparations made in the function: that of a forward gradient has no type known before it runs
function differentiate_inside()
    F, R = AutoSIRGradForward(chunksize = 2), AutoSIRGrad()
    for f in (
        loop, broadcasts, branches, objects, network, mutation, solve, reductions, arrays)
        DI.gradient(f, R, X)
        DI.gradient(f, F, X)
        DI.gradient(inside(f, R), F, X)
        DI.gradient(inside(f, F), F, X)
    end
    return nothing
end
# With the preparations made outside. At third order, the derivative of a call of a generated closure is itself differentiated.
function differentiate_captured()
    F, R = AutoSIRGradForward(chunksize = 2), AutoSIRGrad()
    for f in (loop, broadcasts, branches, objects, network, solve)
        g = captured(f, DI.prepare_gradient(f, R, X), R)
        DI.gradient(captured(g, DI.prepare_gradient(g, F, X), F), F, X)
    end
    return nothing
end

# `f` and its derivatives of higher order, one inside the other, with preparations made outside
function nested_derivatives(f, x, order::Int)
    F, R = AutoSIRGradForward(chunksize = 2), AutoSIRGrad()
    fs = Any[captured(f, DI.prepare_gradient(f, R, x), R)]
    while length(fs) < order - 1
        g = fs[end]
        push!(fs, captured(g, DI.prepare_gradient(g, F, x), F))
    end
    return fs
end

# Programs where reverse mode differentiates a derivative, and forward mode around them
function reverse_around()
    F, R = AutoSIRGradForward(chunksize = 2), AutoSIRGrad()
    rev = captured(loop, DI.prepare_gradient(loop, R, X), R)
    fwd = captured(loop, DI.prepare_gradient(loop, F, X), F)
    rev2 = captured(rev, DI.prepare_gradient(rev, R, X), R)
    scalar(g, b) = (p = DI.prepare_derivative(g, b, 0.7); x -> DI.derivative(g, p, b, x))
    frr = scalar(scalar(scalar(exp, R), R), F)
    return (() -> DI.gradient(fwd, R, X), () -> DI.gradient(rev, R, X),
        () -> DI.gradient(rev2, F, X), () -> DI.derivative(frr, F, 0.7))
end

# The calls of functions of SIRGrad in the code that it generated: those with concrete types, and the names of the others
function emitted_calls()
    calls, open = Set{Any}(), String[]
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
            Base.isdispatchtuple(tt) ? push!(calls, (f, tt)) : push!(open, call_name(f, tt))
            return nothing
        end
    end
    # In a fixed order: where inference stops in a recursion depends on what it has already inferred. The identifiers of the
    # static closures change at each run. Each key is only written once: some of these types are very long.
    found = collect(calls)
    keys = [replace(string(c), r"0x[0-9a-f]+" => "") for c in found]
    return found[sortperm(keys)], open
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

# In the code generated for a derivative, the calls of a method chosen at run time from an argument of unknown type
function untyped_calls(oc, sig)
    typed = applicable(Base.code_typed_opaque_closure, oc, sig) ?
            Base.code_typed_opaque_closure(oc, sig) : Base.code_typed_opaque_closure(oc)
    src = first(only(typed))
    found = String[]
    function type(a)
        a isa Core.SSAValue ? S.widen_type(src.ssavaluetypes[a.id]) :
        a isa Core.Argument && a.n > 1 ? fieldtype(sig, a.n - 1) : Union{}
    end
    for stmt in src.code
        Meta.isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        Meta.isexpr(stmt, :call) || continue
        f = S._resolve_gr_val(stmt.args[1])
        f isa Union{Core.Builtin,Core.IntrinsicFunction} && f !== invoke && continue
        any(a -> type(a) === Any, stmt.args[2:end]) && push!(found, string(f))
    end
    return found
end
function untyped_calls_of_plans()
    ocs = [S._opaque_closure(e.plan)
           for cache in (S._FWD_PLAN_CACHE, S._OPAQUE_PLAN_CACHE)
           for e in values(cache) if e.plan isa S.ForwardADPlan]
    @test length(ocs) > 1
    return reduce(
        vcat, [untyped_calls(oc, typeof(oc).parameters[1]) for oc in ocs]; init = String[])
end

# Shared CPU & GPU rule-closure verification across orders 2..5 (`F^k R`, `chunksize = 2`):
# checks numerical accuracy, zero open-typed emitted calls, zero untyped calls in generated
# forward plans, and strict rule fixed point (`setdiff(names, known) == ∅`) by order 5.
function check_rule_closure(f, x, expected; to_host = identity,
        order4_allowed = ["_plan_of_opaque"])
    F = AutoSIRGradForward(chunksize = 2)
    known = Set{String}()
    for (k, g) in enumerate(nested_derivatives(f, x, 5))
        order = k + 1
        S.clear_plan_cache!()
        empty!(S._CLOSURE_SOURCES)
        val = to_host(DI.gradient(g, F, x))
        @test val ≈ expected(order)
        calls, open = emitted_calls()
        names = Set(call_name(c...) for c in calls)
        @test open == String[]
        @test untyped_calls_of_plans() == String[]
        # The rule of a call of a closure, met at order 3, looks its plan up: its own derivative holds this call
        order == 4 && @test issubset(setdiff(names, known), order4_allowed)
        order == 5 && @test setdiff(names, known) == Set{String}()
        union!(known, names)
    end
    return known
end
end # module
