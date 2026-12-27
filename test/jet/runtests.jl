using Test
using JET
using SIRGrad
import ComponentArrays, DifferentiationInterface, OhMyThreads
include("extensions.jl")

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
        "src/forward/run_time_calls.jl" => 3, "src/core/static.jl" => 30)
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
