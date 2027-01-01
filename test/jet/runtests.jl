using Test
using JET
using SIRGrad
import ComponentArrays, DifferentiationInterface, OhMyThreads
include("extensions.jl")
include("rules.jl")

function _is_concrete_oc_call(r)
    r isa JET.RuntimeDispatchReport || return false
    tt = r.sig.tt
    tt isa DataType && length(tt.parameters) >= 1 || return false
    T = tt.parameters[1]
    return T <: Core.OpaqueClosure && isconcretetype(T)
end

function _non_oc_opt_reports(f, argtypes)
    res = JET.report_opt(f, argtypes; target_modules = (SIRGrad,))
    return filter(!_is_concrete_oc_call, JET.get_reports(res))
end

@testset "JET.jl Static Type Stability & Zero Dynamic Dispatch (Julia $VERSION)" begin
    # 1. Core runtime primitives & tape
    s = Stack{Float64}(8)
    JET.@test_call target_modules=(SIRGrad,) push_tape!(s, 1.5)
    JET.@test_opt target_modules=(SIRGrad,) push_tape!(s, 1.5)
    JET.@test_opt target_modules=(SIRGrad,) pop_tape!(s)
    JET.@test_opt target_modules=(SIRGrad,) reset!(s)

    layout = TapeLayout()
    SIRGrad.add_slot!(layout, SIRGrad.TypeRef(Float64), :value)
    SIRGrad.add_slot!(layout, SIRGrad.TypeRef(Int), :counter)
    tape = SIRGrad.allocate_tape(layout; initial_capacity = 8)
    JET.@test_opt target_modules=(SIRGrad,) reset!(tape)
    JET.@test_opt target_modules=(SIRGrad,) checkpoint_ptrs(tape)
    ptrs = checkpoint_ptrs(tape)
    JET.@test_opt target_modules=(SIRGrad,) restore_ptrs!(tape, ptrs)

    # 2. Shadows & accumulation
    v = randn(16)
    dv = make_shadow(v)
    JET.@test_opt target_modules=(SIRGrad,) zero_shadow!(dv)
    JET.@test_opt target_modules=(SIRGrad,) accumulate_tangent!(dv, v)
    JET.@test_opt target_modules=(SIRGrad,) accumulate_tangent(1.0, 2.0)

    # 3. Math primitives
    JET.@test_opt target_modules=(SIRGrad,) SIRGrad.prim_unary_rev(sin, 1.2, 1.0)
    JET.@test_opt target_modules=(SIRGrad,) SIRGrad.prim_binary_rev(*, 1.2, 3.4, 1.0)
    JET.@test_opt target_modules=(SIRGrad,) SIRGrad.prim_ternary_rev(
        muladd, 1.2, 3.4, 5.6, 1.0)

    # 4. Prepared AD hot paths (scalar, IfOp & ForOp vector)
    f_scalar(x::Float64) = sin(x) * x + exp(x)
    p_s = prepare_gradient(f_scalar, 1.5)
    JET.@test_call target_modules=(SIRGrad,) value_and_gradient(p_s, f_scalar, 1.5)
    @test isempty(_non_oc_opt_reports(
        value_and_gradient, (
            typeof(p_s), typeof(f_scalar), Float64)))
    @inferred value_and_gradient(p_s, f_scalar, 1.5)

    f_if(x::Float64) = x > 0.0 ? sin(x) * x : cos(x) + x * x
    p_if = prepare_gradient(f_if, 1.5)
    JET.@test_call target_modules=(SIRGrad,) value_and_gradient(p_if, f_if, 1.5)
    @test isempty(_non_oc_opt_reports(
        value_and_gradient, (
            typeof(p_if), typeof(f_if), Float64)))
    @inferred value_and_gradient(p_if, f_if, 1.5)

    function f_vec(x::Vector{Float64})
        s_acc = 0.0
        for i in 1:length(x)
            s_acc += x[i] * x[i] + sin(x[i])
        end
        return s_acc
    end
    xv = randn(32)
    gv = similar(xv)
    p_v = prepare_gradient(f_vec, xv)
    JET.@test_call target_modules=(SIRGrad,) value_and_gradient!(p_v, gv, f_vec, xv)
    @test isempty(_non_oc_opt_reports(
        value_and_gradient!, (typeof(p_v), typeof(gv), typeof(f_vec), typeof(xv))))
    @inferred value_and_gradient!(p_v, gv, f_vec, xv)

    # 5. Forward mode hot paths
    for (f, x, dx) in ((f_scalar, 1.5, 1.0), (f_if, 1.5, 1.0), (f_vec, xv, gv))
        p_f = prepare_pushforward(f, x)
        JET.@test_call target_modules=(SIRGrad,) value_and_pushforward(p_f, f, x, dx)
        @test isempty(_non_oc_opt_reports(
            value_and_pushforward, (typeof(p_f), typeof(f), typeof(x), typeof(dx))))
        @inferred value_and_pushforward(p_f, f, x, dx)
    end
end

# The compiler part handles operands, types and functions that are only known as `Any`: none of them may choose a method
# at run time. The few calls that must (rules and types of other packages, compiler of Julia, closures and plans) are
# all in the last section of `src/core/static.jl`.
@testset "The compiler part has no dynamic call" begin
    SC, Types, Config = SIRGrad.StructuredIRCode, SIRGrad.TypeList, SIRGrad.SIRGradConfig
    Activities = Tuple{Vararg{ActivityKind}}
    Mask = Tuple{Vararg{Bool}}
    @testset "$f" for (f, argtypes) in (
        (SIRGrad.analyze_structured_ir, Tuple{SC,Vector{ActivityKind}}),
        (SIRGrad.differentiate_structured_ir,
            Tuple{SC,SIRGrad.AnalysisResult,Vector{ActivityKind},Types,Types,Type,Config}),
        (SIRGrad.compile_ad_plan_by_type, Tuple{Type{<:Tuple},Activities,Config}),
        (SIRGrad.get_or_compile_plan_by_type, Tuple{Type{<:Tuple},Activities,Config}),
        (SIRGrad.compile_forward_plan, Tuple{Type{<:Tuple},Mask,Config}),
        (SIRGrad.get_or_compile_forward_plan, Tuple{Type{<:Tuple},Mask,Config}),
        (SIRGrad.should_block_inlining,
            Tuple{SIRGrad.SIRGradInterpreter,Core.MethodInstance}),
        (SIRGrad.lower_to_ir, Tuple{SC}))
        res = JET.report_opt(f, argtypes; target_modules = (SIRGrad,))
        @test isempty(JET.get_reports(res))
    end

    # JET does not follow `invokelatest`: it would hide a dynamic call anywhere else. The three calls of
    # `run_time_calls.jl` are those of `forward_call`, which runs with the differentiated code. Every spelling counts, also in the extension.
    latest = r"(invokelatest|_call_latest|invoke_in_world|_call_in_world\w*)\("
    counts = Dict{String,Int}()
    for dir in ("src", "ext"), (path, _, files) in walkdir(joinpath(pkgdir(SIRGrad), dir)),
        file in files

        endswith(file, ".jl") || continue
        full = joinpath(path, file)
        n = count(latest, read(full, String))
        n > 0 && (counts[replace(relpath(full, pkgdir(SIRGrad)), '\\' => '/')] = n)
    end
    # In `static.jl`, all of them are in the last section
    static = read(joinpath(pkgdir(SIRGrad), "src", "core", "static.jl"), String)
    @test !occursin(latest, first(split(static, "Boundary with open code")))
    # Both files are pinned: the boundary of `static.jl` must not grow silently either
    # (it was previously excluded from the count — audit §5.4, hole T1). The last six: `modifies`, `behaves_like`, `is_opaque`, `reads_back`, `is_of_the_item`, and the
    # calls that a kernel cannot make (`kernel_derivative`).
    @test counts == Dict(
        "src/forward/run_time_calls.jl" => 3, "src/core/static.jl" => 31)
end

# The two test sets above do not see the code that SIRGrad generates beyond the first order. A type lost there costs little by
# itself, but the derivative of this code no longer knows any type: each order makes it worse.
# In the code generated for a derivative, the calls of a method chosen at run time from an argument of unknown type
function untyped_calls(oc, sig)
    typed = applicable(Base.code_typed_opaque_closure, oc, sig) ?
            Base.code_typed_opaque_closure(oc, sig) : Base.code_typed_opaque_closure(oc)
    src = first(only(typed))
    found = String[]
    function type(a)
        a isa Core.SSAValue ? SIRGrad.widen_type(src.ssavaluetypes[a.id]) :
        a isa Core.Argument && a.n > 1 ? fieldtype(sig, a.n - 1) : Union{}
    end
    for stmt in src.code
        Meta.isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        Meta.isexpr(stmt, :call) || continue
        f = SIRGrad._resolve_gr_val(stmt.args[1])
        f isa Union{Core.Builtin,Core.IntrinsicFunction} && f !== invoke && continue
        any(a -> type(a) === Any, stmt.args[2:end]) && push!(found, string(f))
    end
    return found
end
_nested_loop(x) = (s = zero(eltype(x));
for i in eachindex(x)
    s += x[i]^4
end;
s)
_nested_gradient(x) = sum(DifferentiationInterface.gradient(_nested_loop, AutoSIRGrad(), x))
const _NESTED_X = [1.0, 2.0, 3.0]
const _PREP1 = DifferentiationInterface.prepare_gradient(
    _nested_loop, AutoSIRGrad(), _NESTED_X)
function _prepared_g1(x)
    sum(DifferentiationInterface.gradient(
        _nested_loop, _PREP1, AutoSIRGrad(), x))
end
const _PREP2 = DifferentiationInterface.prepare_gradient(
    _prepared_g1, AutoSIRGradForward(chunksize = 2), _NESTED_X)
function _prepared_g2(x)
    sum(DifferentiationInterface.gradient(
        _prepared_g1, _PREP2, AutoSIRGradForward(chunksize = 2), x))
end
_with_prep(f, prep, b) = x -> sum(DifferentiationInterface.gradient(f, prep, b, x))
function untyped_calls_of_plans()
    ocs = [SIRGrad._opaque_closure(e.plan)
           for cache in (SIRGrad._FWD_PLAN_CACHE, SIRGrad._OPAQUE_PLAN_CACHE)
           for e in values(cache) if e.plan isa SIRGrad.ForwardADPlan]
    @test length(ocs) > 1
    return reduce(vcat, [untyped_calls(oc, typeof(oc).parameters[1]) for oc in ocs])
end
@testset "The code of a derivative of higher order has no call without types" begin
    DI = DifferentiationInterface
    F, x = AutoSIRGradForward(chunksize = 2), _NESTED_X
    # The reverse mode prepared in the function: Julia does not see the type of its plan
    SIRGrad.clear_plan_cache!()
    @test DI.gradient(_nested_gradient, F, x) == 12 .* x .^ 2
    @test untyped_calls_of_plans() == String[]
    # Third order. A preparation in forward mode has the number of directions in its type, which depends on the length of
    # `x`: it is made outside.
    SIRGrad.clear_plan_cache!()
    @test DI.gradient(_prepared_g2, F, x) == 24 .* x
    @test untyped_calls_of_plans() == String[]
    # The same preparations, captured by closures
    c1 = _with_prep(_nested_loop, _PREP1, AutoSIRGrad())
    c2 = _with_prep(c1, DI.prepare_gradient(c1, F, x), F)
    SIRGrad.clear_plan_cache!()
    @test DI.gradient(c2, F, x) == 24 .* x
    @test untyped_calls_of_plans() == String[]
end

# A rule whose result has no concrete type: its plan is looked up when the program runs, and the type of a preparation holds
# that of the plan. The emission gives this type back (`_unpack_result!`).
const ABSTRACT_RULES = Set(["forward_rule(prepare_gradient_nokwarg)"])
const DYNAMIC_RULES = Set([
    # The same look-up of a plan
    "forward_rule(prepare_gradient_nokwarg)", "_call_opaque", "forward_rule(_call_opaque)",
    # The zero of a tape that holds factorizations: a function that goes through any object calls itself on types too deep for
    # inference. Its result has the type of the object.
    "zero_tangent_batch", "to_tangent_batch"])
@testset "The rules, with the types of the calls that SIRGrad emits" begin
    SIRGrad.clear_plan_cache!()
    empty!(SIRGrad._CLOSURE_SOURCES)
    RuleChecks.differentiate_captured()
    calls, open = RuleChecks.emitted_calls()
    @test open == String[]
    RuleChecks.differentiate_inside()
    calls = first(RuleChecks.emitted_calls())
    @test length(calls) > 1000
    abstract, dynamic = Set{String}(), Set{String}()
    for (f, tt) in calls
        name = RuleChecks.call_name(f, tt)
        RuleChecks.is_closed(Base.infer_return_type(f, tt)) || push!(abstract, name)
        isempty(JET.get_reports(JET.report_opt(f, tt; target_modules = (SIRGrad,)))) ||
            push!(dynamic, name)
    end
    # Included, and not equal: where inference stops depends on the version of Julia
    @test setdiff(abstract, ABSTRACT_RULES) == Set{String}()
    @test setdiff(dynamic, DYNAMIC_RULES) == Set{String}()
end

# Reverse mode around a derivative is not closed: `_run_opaque` looks up the plan of the closure that it runs, and the types of
# this plan and of its tape are only known when the program runs. What reads them has no types either. This list may only
# get shorter.
const REVERSE_OPEN_CALLS = Set([
    "augmented_rule(_run_opaque)", "reverse_rule(_run_opaque)", "_lanes_rule",
    "_plan_of_run", "_function_of", "forward_rule(_new_record)",
    "forward_rule(_called_record)", "forward_call", "_constant_tangents",
    "_check_constants", "_forward_return", "_forward_return_batch",
    "tangent_getfield", "tangent_getfield_batch", "to_tangent", "zero_tangent",
    # The shadows and the saved content of the preparation, which holds the tape
    "_as_shadow", "push_tape!", "pop_tape!", "forward_rule(push_tape!)",
    "_save_memory", "_restore_memory!",
    "augmented_rule(_reverse_buffer)"])
@testset "The rules, with reverse mode around a derivative" begin
    for run in RuleChecks.reverse_around()
        SIRGrad.clear_plan_cache!()
        empty!(SIRGrad._CLOSURE_SOURCES)
        run()
        calls, open = RuleChecks.emitted_calls()
        found = Set{String}(open)
        for (f, tt) in calls
            RuleChecks.is_closed(Base.infer_return_type(f, tt)) &&
                isempty(JET.get_reports(JET.report_opt(
                    f, tt; target_modules = (SIRGrad,)))) ||
                push!(found, RuleChecks.call_name(f, tt))
        end
        @test setdiff(found, REVERSE_OPEN_CALLS, DYNAMIC_RULES) == Set{String}()
    end
end

# What protects the orders that are not tested: the derivative of the code of an order only calls the rules of this code. A rule
# that calls another function, or a call whose types depend on the number of arguments (it doubles at each order, and
# Julia does not infer `f(xs...)` beyond 32), would show as a new name or a call without types.
@testset "The rules are closed: a new order needs no new rule" begin
    sixth_powers(x) = (s = zero(eltype(x));
    for i in eachindex(x)
        s += x[i]^6
    end;
    s)
    F, x = AutoSIRGradForward(chunksize = 2), [1.0, 2.0, 0.5]
    known = Set{String}()
    for (k, f) in enumerate(RuleChecks.nested_derivatives(sixth_powers, x, 5))
        order = k + 1
        SIRGrad.clear_plan_cache!()
        empty!(SIRGrad._CLOSURE_SOURCES)
        g = DifferentiationInterface.gradient(f, F, x)
        @test g ≈ prod((7 - order):6) .* x .^ (6 - order)
        calls, open = RuleChecks.emitted_calls()
        names = Set(RuleChecks.call_name(c...) for c in calls)
        @test open == String[]
        @test untyped_calls_of_plans() == String[]
        # The rule of a call of a closure, met at order 3, looks its plan up: its own derivative holds this call
        order == 4 && @test issubset(setdiff(names, known), ["_plan_of_opaque"])
        order == 5 && @test setdiff(names, known) == Set{String}()
        union!(known, names)
    end
end

# Those for kernels are checked in `test/kernels`
@testset "The extensions" begin
    @testset "$name" for (name, package) in (
        :SIRGradDifferentiationInterfaceExt => DifferentiationInterface,
        :SIRGradOhMyThreadsExt => OhMyThreads,
        :SIRGradComponentArraysExt => ComponentArrays)
        (; reports, checked) = extension_reports(name, package)
        foreach(r -> println(name, ": ", r), reports)
        @test checked > 0
        @test isempty(reports)
    end
end

# `target_modules = (SIRGrad,)` throughout this file scopes the reports to this package.
# IRStructurizer is a separate package (own uuid, own test suite) that manipulates the
# same open IR; dispatch inside it is delegated to its own tests rather than asserted
# here. Documented scope choice (audit §5.4), not an oversight.
