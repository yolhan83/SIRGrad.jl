# Compiler, IR, strict-check, and inference-dependency regressions.
module CompilerRegressionsTests
# Regression tests for all cases uncovered in the 2026-12-16 code audit (CODE_AUDIT.md)
using Test
using SIRGrad
using LinearAlgebra
using JLArrays
using FiniteDifferences
using ForwardDiff
using ChainRulesCore
using EnzymeCore
import DifferentiationInterface as DI

const _AUDIT_FDM = central_fdm(5, 1)
# These tests check rules of ChainRules on purpose: no warning for them
const _AUDIT_R = AutoSIRGrad(chainrules_warn = false)
const _AUDIT_F = AutoSIRGradForward(chainrules_warn = false)

# Module-level helpers for rule / name-shadowing / EnzymeRules / inactive_type tests
@noinline _audit_throw_dart(x) = x^3

struct _AuditMixed
    a::Float64
    v::Vector{Float64}
end
# Nested immutable structs: inference used to give up on the recursion over their fields
struct _AuditLeaf
    a::Float64
    n::Int
end
struct _AuditNest
    x::_AuditLeaf
    y::Tuple{_AuditLeaf,Float32}
end
struct _AuditBuffers
    v::Vector{Float64}
    leaf::_AuditLeaf
end
struct _AuditTwoBuffers
    v::Vector{Float64}
    w::Vector{Float64}
end
@noinline _audit_er_mixed(m::_AuditMixed) = m.a * sum(m.v)
function EnzymeCore.EnzymeRules.augmented_primal(
        ::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_audit_er_mixed)},
        ::Type{<:EnzymeCore.Active},
        m::EnzymeCore.MixedDuplicated{_AuditMixed}
)
    return EnzymeCore.EnzymeRules.AugmentedReturn(_audit_er_mixed(m.val), nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(
        ::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_audit_er_mixed)},
        dr::EnzymeCore.Active,
        ::Nothing,
        m::EnzymeCore.MixedDuplicated{_AuditMixed}
)
    da = dr.val * sum(m.val.v)
    m.dval[].v .+= dr.val * m.val.a
    m.dval[] = _AuditMixed(m.dval[].a + da, m.dval[].v)
    return (nothing,)
end

@noinline _audit_nested(m::_AuditBuffers, use_leaf::Bool) = (use_leaf ? m.leaf.a : 2.0) *
                                                            sum(m.v)

function EnzymeCore.EnzymeRules.augmented_primal(
        cfg::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_audit_nested)}, ::Type{<:EnzymeCore.Active},
        m::EnzymeCore.MixedDuplicated{_AuditBuffers}, use_leaf::EnzymeCore.Const{Bool})
    scale = use_leaf.val ? m.val.leaf.a : 2.0
    total = sum(m.val.v)
    y = EnzymeCore.EnzymeRules.needs_primal(cfg) ? scale * total : nothing
    return EnzymeCore.EnzymeRules.AugmentedReturn(y, nothing, (scale, total))
end
function EnzymeCore.EnzymeRules.reverse(
        ::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_audit_nested)}, dr::EnzymeCore.Active, tape,
        m::EnzymeCore.MixedDuplicated{_AuditBuffers}, use_leaf::EnzymeCore.Const{Bool})
    scale, total = tape
    m.dval[].v .+= dr.val * scale
    if use_leaf.val
        d = m.dval[]
        m.dval[] = _AuditBuffers(d.v, _AuditLeaf(d.leaf.a + dr.val * total, d.leaf.n))
    end
    return (nothing, nothing)
end

@testset "Concrete nested shadows for MixedDuplicated" begin
    u = [2.0, 3.0, 5.0]
    m = _AuditBuffers(u, _AuditLeaf(1.0, 7))
    sh = SIRGrad.extract_fshadow(m)
    d = @inferred SIRGrad._to_mixed_ref(m, sh)
    @test d[].leaf === _AuditLeaf(0.0, 7)
    @test d[].v === sh.v

    unused(x) = _audit_nested(_AuditBuffers(x, _AuditLeaf(1.0, 7)), false)
    used(x) = _audit_nested(_AuditBuffers(x, _AuditLeaf(x[1], 7)), true)
    @test SIRGrad.find_rules(_audit_nested, m, true).rules[1].source === :EnzymeRules
    @test DI.gradient(unused, _AUDIT_R, u) == fill(2.0, 3)
    @test DI.gradient(used, _AUDIT_R, u) == [12.0, 2.0, 2.0]
end

module _AuditShadowBase
using ChainRulesCore
for fn in (:length, :size, :getindex, :axes, :eltype, :iterate, :foo)
    @eval begin
        $fn(x::Float64) = 2x
        ChainRulesCore.rrule(::typeof($fn), x::Float64) = (
            2x, d -> (NoTangent(), 100.0 * d))
        ChainRulesCore.frule((_, dx), ::typeof($fn), x::Float64) = (2x, 100.0 * dx)
    end
end
end

struct _AuditPair
    a::Float64
    b::Float64
end
Base.getindex(p::_AuditPair, i::Int) = i == 1 ? p.a : p.b
function ChainRulesCore.rrule(::typeof(getindex), p::_AuditPair, i::Int)
    return (
        p[i], d -> (NoTangent(), Tangent{_AuditPair}(a = 100.0 * d, b = 0.0), NoTangent()))
end
function ChainRulesCore.frule((_, dp, _), ::typeof(getindex), p::_AuditPair, i::Int)
    return (p[i], 100.0 * dp.a)
end

_audit_bang!(x) = x^2
ChainRulesCore.rrule(::typeof(_audit_bang!), x) = (x^2, d -> (NoTangent(), 100.0 * d))
ChainRulesCore.frule((_, dx), ::typeof(_audit_bang!), x) = (x^2, 100.0 * dx)

module _AuditImportLib
using ChainRulesCore
q!(x) = x^2
ChainRulesCore.rrule(::typeof(q!), x) = (x^2, d -> (NoTangent(), 100.0 * d))
end
_audit_import_caller(x) = _AuditImportLib.q!(x) + 0.0

struct _AuditInactiveCfg
    a::Float64
end
EnzymeCore.EnzymeRules.inactive_type(::Type{_AuditInactiveCfg}) = true

@testset "Code Audit Regressions" begin
    w4 = [1.0, 2.0, 3.0, 4.0]
    x4 = [0.3, 0.5, 0.7, 0.9]

    function check_both(f, x; ref = nothing, second_order = false)
        r = ref === nothing ? FiniteDifferences.grad(_AUDIT_FDM, f, x)[1] : ref
        gr = DI.gradient(f, _AUDIT_R, x)
        gf = DI.gradient(f, _AUDIT_F, x)
        @test Array(gr)≈Array(r) rtol=1e-6 atol=1e-7
        @test Array(gf)≈Array(r) rtol=1e-6 atol=1e-7
        # Prepared twice at two different points
        pr = DI.prepare_gradient(f, _AUDIT_R, x)
        pf = DI.prepare_gradient(f, _AUDIT_F, x)
        @test Array(DI.gradient(f, pr, _AUDIT_R, x))≈Array(r) rtol=1e-6 atol=1e-7
        @test Array(DI.gradient(f, pf, _AUDIT_F, x))≈Array(r) rtol=1e-6 atol=1e-7
        x2 = x .+ 0.13
        r2 = ref === nothing ? FiniteDifferences.grad(_AUDIT_FDM, f, x2)[1] : nothing
        if r2 !== nothing
            @test Array(DI.gradient(f, pr, _AUDIT_R, x2))≈Array(r2) rtol=1e-6 atol=1e-7
            @test Array(DI.gradient(f, pf, _AUDIT_F, x2))≈Array(r2) rtol=1e-6 atol=1e-7
        end
        if second_order
            H_ref = ForwardDiff.hessian(f, x)
            @test DI.hessian(f, DI.SecondOrder(_AUDIT_F, _AUDIT_R), x)≈H_ref rtol=1e-5 atol=1e-6
            @test DI.hessian(f, DI.SecondOrder(_AUDIT_R, _AUDIT_F), x)≈H_ref rtol=1e-5 atol=1e-6
        end
    end

    @testset "1. Slice & array writes (setindex!)" begin
        check_both(x -> (a = copy(x); b = x[1:3]; a[2:4] = b; sum(a .* w4)),
            x4; second_order = true)
        check_both(
            x -> (a = copy(x); a[2:4] = a[1:3]; sum(a .* w4)), x4; second_order = true)
        check_both(x -> (a = copy(x); a[2:4] = a[1:3] .* 2; sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); a[2:4] = 2 .* view(a, 1:3); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); a[[1, 3]] = x[1:2] .* 3; sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); a[[1, 1, 3]] = x[1:3] .* 2; sum(a .* w4)), x4)
        check_both(
            x -> (a = copy(x); a[[true, false, true, false]] = x[1:2] .* 3; sum(a .* w4)),
            x4)
        check_both(x -> (a = zeros(4); a[:] = x .* 3; sum(a .* w4)), x4)
        check_both(x -> (a = zeros(4); v = view(a, 1:4); v[:] = x .* 3; sum(a .* w4)), x4)
        check_both(
            x -> (A = copy(reshape(x, 2, 2));
            A[:, 2] = A[:, 1] .* 2;
            sum(A .*
                [1.0 2; 3 4])), x4)
        check_both(
            x -> (A = zeros(2, 2); A[1, :] = x[1:2]; sum(A .* [1.0 2; 3 4])), x4)
        check_both(
            x -> (A = zeros(2, 4);
            A[:, 1] = x[1:2];
            for j in 2:4
                A[:, j] = A[:, j - 1] .* x[3]
            end;
            sum(A)), x4)
    end

    @testset "2. Overlapping views, broadcast, copyto!, mul!" begin
        check_both(
            x -> (a = copy(x); @views(a[2:4].=a[1:3] .^ 2); sum(a .* w4)), x4; second_order = true)
        check_both(x -> (a = copy(x); @views(a[1:3].=a[2:4] .* x[1]); sum(a .* w4)), x4)
        check_both(
            x -> (a = copy(x); copyto!(view(a, 2:4), view(a, 1:3)); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); copyto!(a, 2, x, 1, 3); sum(a .* w4)), x4)
        check_both(
            x -> (a = copy(x);
            M = [1.0 2.0; 3.0 4.0];
            mul!(view(a, 3:4), M, view(a, 1:2));
            sum(a .* w4)), x4)
        check_both(
            x -> (u = copy(x);
            for _ in 1:3
                @views u[2:(end - 1)] .= u[2:(end - 1)] .+
                                         0.1 .* (u[1:(end - 2)] .- 2 .* u[2:(end - 1)] .+
                                          u[3:end])
            end;
            sum(abs2, u)), x4; second_order = true)
        # Unreduced seeds from a5.jl (8, 50, 97, 134)
        x8 = [0.35, 0.52, 0.71, 0.44, 0.63, 0.81, 0.49, 0.67]
        check_both(
            x -> (a = x[1:4] .* 1.0;
            b = x[5:8] .* 1.0;
            c = x[3] + 0.1;
            b = a .* b;
            @views a[2:4] .= b[1:3] .* c;
            c = a[1] * b[2];
            sum(a .* w4) + sum(abs2, b) + c^2), x8)
        check_both(
            x -> (a = x[1:4] .* 1.0;
            b = x[5:8] .* 1.0;
            c = dot(a, b) * 0.1;
            if c > 0.5
                a .= a .* 2
            else
                b .= b .+ a
            end;
            sum(a .* w4) + sum(abs2, b) + c^2), x8)
        check_both(
            x -> (a = x[1:4] .* 1.0;
            b = x[5:8] .* 1.0;
            M = reshape(x[1:4], 2, 2) .+ 0.2;
            c = x[3] + 0.1;
            @views M[:, 2] .= M[:, 1] .* c;
            a .+= b;
            w2 = reshape(a, 2, 2);
            M .= M .+ w2;
            sum(a .* w4) + sum(abs2, b) + sum(M .* [0.3 0.2; 0.7 0.1]) + c^2), x8)
        # Multi-cotangent pullback on overlapping views
        f_vec(x) = (a = copy(x); @views(a[2:4].=a[1:3] .^ 2); a)
        dy1, dy2 = [1.0, 2.0, 3.0, 4.0], [4.0, -1.0, 0.5, 2.0]
        _, (g1, g2) = DI.value_and_pullback(f_vec, _AUDIT_R, x4, (dy1, dy2))
        @test g1≈DI.gradient(x -> dot(f_vec(x), dy1), _AUDIT_F, x4) rtol=1e-6
        @test g2≈DI.gradient(x -> dot(f_vec(x), dy2), _AUDIT_F, x4) rtol=1e-6
    end

    @testset "3–7. throw prefix, EnzymeRules mixed struct, axpy!/axpby!/lmul!/rmul!, reduce(vcat), map(Union)" begin
        # Bug #3: @noinline function whose name starts with `throw`
        f_td(x) = (y = _audit_throw_dart(x); z = y * 2; z + x)
        @test DI.derivative(f_td, _AUDIT_R, 2.0) ≈ 25.0
        @test DI.derivative(f_td, _AUDIT_F, 2.0) ≈ 25.0

        # Bug #4: EnzymeRules with mixed struct (number + array)
        check_both(x -> _audit_er_mixed(_AuditMixed(x[1], x)), x4)

        # Bug #5: axpy!, axpby!, lmul!, rmul!
        check_both(
            x -> (a = copy(x); axpy!(2.0, x, a); sum(a .* w4)), x4; second_order = true)
        check_both(
            x -> (a = copy(x); axpy!(x[2], view(a, 1:3), view(a, 2:4)); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); axpby!(2.0, x, x[1], a); sum(a .* w4)),
            x4; second_order = true)
        check_both(
            x -> (a = copy(x); axpby!(x[1], view(a, 1:3), x[2], view(a, 2:4)); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); lmul!(x[2], a); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); rmul!(a, x[2]); sum(a .* w4)), x4)

        # Bug #6: reduce(vcat, ...) and stack
        check_both(x -> sum(abs2, reduce(vcat, [x[1:2], x[3:4]])), x4)
        check_both(x -> sum(abs2, stack([x[1:2], x[3:4]])), x4)

        # Keep the loop-carried offset even though it has no derivative.
        function offset_copy(x)
            y = zero(x)
            i = 1
            for part in (x[1:2], x[3:4])
                part[1] > 4 && break
                copyto!(y, i, part)
                i += length(part)
            end
            return sum(abs2, y)
        end
        @test DI.gradient(offset_copy, _AUDIT_R, x4) ≈ 2x4
        @test DI.gradient(offset_copy, _AUDIT_R, [1.0, 2.0, 5.0, 6.0]) ≈
              [2.0, 4.0, 0.0, 0.0]

        # Nested control flow in the dimension error must retain its primal operands.
        @test_throws DimensionMismatch DI.gradient(
            x -> sum(abs2, stack([x[1:1], x[2:3]])), _AUDIT_R, x4)

        # Bug #7: map with Union result (forward) & extrema (both)
        f_mapu(x) = sum(map(y -> y > 0.5 ? y : 1, x))
        @test DI.gradient(f_mapu, _AUDIT_F, [0.3, 0.7]) ≈ [0.0, 1.0]
        check_both(x -> (e = extrema(x); e[2] * 2 - e[1]), x4)
    end

    @testset "8–11. Scalar edge cases, singular det, ties" begin
        for b in (_AUDIT_R, _AUDIT_F)
            @test DI.derivative(y -> rem(1.0, y), b, 0.1) ≈ -9.0
            @test DI.derivative(y -> mod(1.0, y), b, 0.1) ≈ -9.0
            @test DI.derivative(y -> rem(-1.0, y), b, 0.1) ≈ 9.0
            @test DI.derivative(y -> mod(-1.0, y), b, 0.1) ≈ 10.0
            @test DI.derivative(y -> atan(y, 1e-200), b, 1e-200)≈0.5e200 rtol=1e-12
            @test DI.derivative(y -> 1e-250 / y, b, 1e-200)≈-1e150 rtol=1e-12
            @test DI.derivative(sqrt, b, 0.0) == Inf
            @test DI.gradient(x -> sum(sqrt.(x)), b, [0.0, 1.0]) == [Inf, 0.5]
            @test DI.gradient(x -> sum(sqrt.(x) .* 2 .+ 1), b, [0.0, 1.0]) == [Inf, 1.0]
            @test DI.derivative(x -> max(x, x), b, 1.0) == 1.0
            @test DI.gradient(x -> max(x[1], x[2]), b, [1.0, 1.0]) == [0.5, 0.5]
            @test DI.gradient(x -> min(x[1], x[2]), b, [1.0, 1.0]) == [0.5, 0.5]
            # Singular determinant & maximum ties on CPU and JLArray
            A_sing = [1.0 2.0; 2.0 4.0]
            @test DI.gradient(det, b, A_sing)≈[4.0 -2.0; -2.0 1.0] rtol=1e-12
            @test Array(DI.gradient(det, b, JLArray(A_sing)))≈[4.0 -2.0; -2.0 1.0] rtol=1e-12
            M_tie = [1.0 1.0; 0.0 0.0]
            @test DI.gradient(maximum, b, M_tie) ≈ [0.5 0.5; 0.0 0.0]
            @test Array(DI.gradient(maximum, b, JLArray(M_tie))) ≈ [0.5 0.5; 0.0 0.0]
        end
    end

    @testset "Rules by function identity, @import_chainrule, inactive_type, const pullback" begin
        for fn in (
            _AuditShadowBase.length, _AuditShadowBase.size, _AuditShadowBase.getindex,
            _AuditShadowBase.axes, _AuditShadowBase.eltype, _AuditShadowBase.iterate,
            _AuditShadowBase.foo)
            @test DI.derivative(x -> fn(x) + 0.0, _AUDIT_R, 3.0) == 100.0
            @test DI.derivative(x -> fn(x) + 0.0, _AUDIT_F, 3.0) == 100.0
        end
        @test DI.derivative(x -> _AuditPair(x, 2.0)[1], _AUDIT_R, 3.0) == 100.0
        @test DI.derivative(x -> _AuditPair(x, 2.0)[1], _AUDIT_F, 3.0) == 100.0
        @test DI.derivative(x -> _audit_bang!(x), _AUDIT_R, 3.0) == 100.0
        @test DI.derivative(x -> _audit_bang!(x), _AUDIT_F, 3.0) == 100.0

        # @import_chainrule after a first gradient with chainrules_fallback=false
        b_no_cr = AutoSIRGrad(; chainrules_fallback = false)
        @test DI.derivative(_audit_import_caller, b_no_cr, 3.0) ≈ 6.0
        @eval @import_chainrule _AuditImportLib.q!
        @test Base.invokelatest(DI.derivative, _audit_import_caller, b_no_cr, 3.0) == 100.0

        # EnzymeRules.inactive_type on a concrete user struct
        @test SIRGrad.is_inactive_type(_AuditInactiveCfg)
        @test SIRGrad._is_fwd_inactive(_AuditInactiveCfg)
        @test SIRGrad.classify_type(_AuditInactiveCfg) == ACT_CONST

        # Native value_and_pullback on a constant-result function with context
        f_const(x, c) = 1.0
        p_const = SIRGrad.prepare_pullback(f_const, [1.0, 2.0], [3.0, 4.0])
        y_c, g_c = SIRGrad.value_and_pullback(p_const, f_const, [1.0, 2.0], 1.0, [3.0, 4.0])
        @test y_c == 1.0
        @test g_c == [0.0, 0.0]
    end

    @testset "Fused broadcast single-pass reverse & 8-factor loop" begin
        f_bc8(xs) = sum(@. sin(xs[1]) * cos(xs[2]) * cos(xs[3]) * cos(xs[4]) *
                           cos(xs[5]) * cos(xs[6]) * cos(xs[7]) * cos(xs[8]))
        xs = ntuple(k -> collect(range(0.1 * k, step = 0.01, length = 32)), 8)
        yr, gr = SIRGrad.value_and_gradient(f_bc8, xs)
        @test yr ≈ f_bc8(xs)
        for k in 1:8
            @test gr[k]≈DI.gradient(v -> f_bc8(Base.setindex(xs, v, k)), _AUDIT_F, xs[k]) rtol=1e-10
        end

        function f_lp8(xs)
            s = 0.0
            for i in eachindex(xs[1])
                p = sin(xs[1][i])
                p *= cos(xs[2][i])
                p *= cos(xs[3][i])
                p *= cos(xs[4][i])
                p *= cos(xs[5][i])
                p *= cos(xs[6][i])
                p *= cos(xs[7][i])
                p *= cos(xs[8][i])
                s += p
            end
            return s
        end
        plp = SIRGrad.prepare_gradient(f_lp8, xs)
        ylp, glp = SIRGrad.value_and_gradient(plp, f_lp8, xs)
        @test ylp ≈ f_lp8(xs)
        for k in 1:8
            @test glp[k]≈gr[k] rtol=1e-10
        end
        function _alloc_exec(p, f::F, xs_arg) where {F}
            SIRGrad.execute_ad!(p, 1.0, f, xs_arg)
            return @allocated SIRGrad.execute_ad!(p, 1.0, f, xs_arg)
        end
        # Coverage instrumentation adds allocations; check only without --code-coverage.
        @test _alloc_exec(plp, f_lp8, xs)==0 skip=Base.JLOptions().code_coverage != 0
    end

    @testset "Unified scalar table, Float32 accuracy, and world-age cache" begin
        # Unary functions unified across reverse and forward
        for fn in (sinpi, cospi, tanpi, rad2deg, deg2rad)
            ref_d = _AUDIT_FDM(fn, 0.37)
            ref_g = FiniteDifferences.grad(_AUDIT_FDM, v -> sum(fn.(v)), [0.23, 0.41])[1]
            for b in (_AUDIT_R, _AUDIT_F)
                @test DI.derivative(fn, b, 0.37)≈ref_d rtol=1e-8
                @test DI.gradient(v -> sum(fn.(v)), b, [0.23, 0.41])≈ref_g rtol=1e-8
            end
        end

        # Float32 summation accuracy on 10^6 elements (blocked iterative summation)
        X32 = fill(Float32(0.5), 10^6)
        for f32 in (
            x -> mapreduce(abs2, +, x),
            x -> sum(sum(x; dims = 1)),
            x -> (c = x[1]; sum(y -> y * c, x))
        )
            v_ad, _ = DI.value_and_gradient(f32, _AUDIT_R, X32)
            v_ref = f32(X32)
            @test abs(v_ad - v_ref) / abs(v_ref) < 2e-6
        end

        # Smart world-age cache: unrelated definitions keep plan valid and cache size stable
        k_cache(x) = sum(sin.(x) .* x)
        xc = [0.2, 0.4, 0.6, 0.8]
        p_cache = SIRGrad.prepare_gradient(k_cache, xc)
        sz_before = SIRGrad.plan_cache_size()
        @eval _audit_unrelated_fn_1() = 1
        @test Base.invokelatest(SIRGrad.is_plan_valid, p_cache.plan)
        g_after = Base.invokelatest(DI.gradient, k_cache, AutoSIRGrad(), xc)
        @test g_after ≈ ForwardDiff.gradient(k_cache, xc)
        @test SIRGrad.plan_cache_size() == sz_before
    end

    @testset "Static typing of shadows and of the compiler maps" begin
        leaf = _AuditLeaf(1.0, 2)
        nest = _AuditNest(leaf, (leaf, 3.0f0))
        @test @inferred(SIRGrad.zero_rgrad(_AuditLeaf)) isa Any
        @test @inferred(SIRGrad.zero_rgrad(_AuditNest)) isa Any
        buf = _AuditBuffers([1.0, 2.0], leaf)
        dbuf = @inferred SIRGrad.make_shadow(buf)
        @test dbuf.v == [0.0, 0.0] && dbuf.v !== buf.v
        dbuf.v .= 1
        @inferred SIRGrad.zero_shadow!(dbuf)
        @test dbuf.v == [0.0, 0.0]

        # Only a struct that may hold the same array twice pays for an `IdDict`
        @test !SIRGrad._may_share(_AuditBuffers)
        @test SIRGrad._may_share(_AuditTwoBuffers)
        shadow_bytes(x) = (SIRGrad.make_shadow(x); @allocated SIRGrad.make_shadow(x))
        zeros_bytes(v) = (zero(v); @allocated zero(v))
        @test shadow_bytes(buf)<=zeros_bytes(buf.v) + 2 * sizeof(_AuditBuffers) skip=Base.JLOptions().code_coverage !=
                                                                                     0
        v = [1.0, 2.0]
        d2 = @inferred SIRGrad.make_shadow(_AuditTwoBuffers(v, v))
        @test d2.v === d2.w

        # A location in an array keeps its offset, in new memory
        ref = Core.memoryrefnew(Core.memoryrefnew([1.0, 2.0, 3.0].ref.mem), 2, false)
        dref = @inferred SIRGrad.make_shadow(ref)
        @test Core.memoryrefoffset(dref) == 2
        @test dref.mem !== ref.mem && all(iszero, dref.mem) && ref.mem[2] == 2.0

        # A shadow used again starts from zero, also inside immutable values
        for (f, x) in (
            (b -> sum(abs2, b.v) + sum(b.v .* b.w),
                _AuditTwoBuffers([1.0, 2.0], [3.0, 4.0])),
            (b -> sum(abs2, b[].v) * b[].w[1],
                Ref(_AuditTwoBuffers([1.0, 2.0], [3.0, 4.0]))),
            (b -> b[][1] * b[][2], Ref((2.0, 3.0)))
        )
            p = SIRGrad.prepare_gradient(f, x)
            g1, g2 = (repr(SIRGrad.value_and_gradient(p, f, x)[2]) for _ in 1:2)
            @test g1 == g2
        end

        # Maps of the compiler: constants are never keys
        S, B, A = SIRGrad.SSAValue, SIRGrad.BlockArgument, SIRGrad.Argument
        m = SIRGrad.IRMap{Any}()
        m[S(1)] = :ssa
        m[B(1, Int)] = :barg
        m[A(1)] = :arg
        @test (m[S(1)], m[B(1, Int)], m[A(1)]) == (:ssa, :barg, :arg)
        @test get(m, 1, nothing) === nothing
        @test get(m, S(2), :none) === :none
        @test_throws MethodError m[1]=2
        c = copy(m)
        c[S(2)] = 0
        @test !haskey(m, S(2))
        @test @inferred(Union{Nothing,SIRGrad.IRKey}, SIRGrad._ir_key(S(1))) ==
              SIRGrad._ssa_key(1)
    end
end

# A `return` inside an `if` that other code follows: the reverse pass must not reverse that code when the function has
# returned before it, and the forward mode must keep its derivatives (`Pkg.test` checks the bounds, which gives
# `to_tangent` this shape: see the matrix of tests)
@noinline _audit_next(x, i) = i > length(x) - 1 ? nothing : (x[i], i + 1)
@noinline function _audit_early(x, y)
    if x isa Tuple
        if y isa Tuple
            return y[1] * x[1]
        end
    end
    s = x === nothing ? 0.0 : x[1]^2
    return s
end
function _audit_early_caller(x)
    _audit_early(
        _audit_next(x, round(Int, x[3])), _audit_next(x, round(Int, x[4]))) + x[1]
end

@testset "Return from inside an if followed by other code" begin
    T = Union{Nothing,Tuple{Float64,Int}}
    _, sci, _ = SIRGrad.capture_structured_ir_by_type(
        Tuple{typeof(_audit_early),T,T}, SIRGrad.SIRGradConfig())
    @test SIRGrad.IRStructurizer.validate_terminators(sci)
    @test !SIRGrad._needs_return_lift(sci)
    # Both arguments may be `nothing`, and the result of `_audit_next` unused
    for (x3, x4, g) in ((1.0, 2.0, [2.2, 0.3, 0.0, 0.0]), (1.0, 9.0, [1.6, 0.0, 0.0, 0.0]),
        (9.0, 1.0, [1.0, 0.0, 0.0, 0.0]), (9.0, 9.0, [1.0, 0.0, 0.0, 0.0]))
        X = [0.3, 1.2, x3, x4]
        @test DI.gradient(_audit_early_caller, AutoSIRGrad(), X) ≈ g
        @test DI.gradient(_audit_early_caller, AutoSIRGradForward(), X) ≈ g
    end
end

# A return at the end of nested `if`s, with nothing after it, is left as it is: its lifted form gave wrong hessians of
# `A \ b` for a matrix that is not square, in reverse over forward
@testset "Return that ends nested ifs" begin
    tt = Tuple{
        typeof(SIRGrad.forward_rule),typeof(\),Tuple{Matrix{Float64},Vector{Float64}},
        Tuple{Matrix{Float64},Vector{Float64}}}
    _, sci, _ = SIRGrad.capture_structured_ir_by_type(tt, SIRGrad.SIRGradConfig())
    @test !SIRGrad._needs_return_lift(sci)
    f(x) = (y = reshape(x, 4, 2) \ [1.0, 2, 3, 4]; sum(abs2, y) + sum(sin, y))
    x = vec(Float64[3 0.5; -0.2 3; 0.4 0.1; 0.3 -0.7])
    H = DI.hessian(f, DI.SecondOrder(AutoSIRGradForward(), AutoSIRGrad()), x)
    @test DI.hessian(f, DI.SecondOrder(AutoSIRGrad(), AutoSIRGradForward()), x)≈H rtol=1e-8
end

# `[a b; c d]` of numbers is written as a loop: the rule of ChainRules for `hvcat` catches exceptions

# A change to a callee must invalidate the parent even when its own method
# and signature did not change.
_dependency_child(x::Real) = x * x
_dependency_parent(v) = _dependency_child(v[1]) + v[2]

@testset "Inference dependencies and generated adjoints" begin
    x = [2.0, 3.0]
    p = SIRGrad.prepare_gradient(_dependency_parent, x)
    @test SIRGrad.gradient(p, _dependency_parent, x) == [4.0, 1.0]
    @test SIRGrad.is_plan_valid(p.plan)
    @eval _dependency_child(x::Float64) = x * x * x
    @test !Base.invokelatest(SIRGrad.is_plan_valid, p.plan)
    @test Base.invokelatest(SIRGrad.gradient, _dependency_parent, x) == [12.0, 1.0]

    for (T, k, expected) in ((Tuple{Float64,Float64}, 2, (0.0, 3.0)),
        (NamedTuple{(:a, :b),Tuple{Float64,Float64}}, :b, (a = 0.0, b = 3.0)))
        v = SIRGrad.accum_field_tangent(nothing, Val(k), 3.0, T)
        @test v === expected
        @test SIRGrad.accum_field_tangent(v, Val(k), 0.0, T) === expected
    end
    loss(v) = sum(sin.(v) .* v .+ v)
    @test SIRGrad.gradient(loss, x) ≈ sin.(x) .+ x .* cos.(x) .+ 1
end

# The strict check of the generated code (`SIRGRAD_STRICT`): nothing for a stable plan, the dynamic calls of an unstable
# one, and an error in `error` mode
_audit_stable(x) = sum(abs2, sin.(x) .* x)
_audit_unstable(x) = (r = Ref{Any}(x[1]); r[] * x[2])

@testset "Strict check of the generated code" begin
    x = [0.3, 1.2, 0.7]
    p = SIRGrad.prepare_gradient(_audit_stable, x)
    @test isempty(SIRGrad.strict_report(p.plan.fwds_mc.oc))
    @test isempty(SIRGrad.strict_report(p.plan.rev_mc.oc))
    q = SIRGrad.prepare_gradient(_audit_unstable, x)
    @test any(startswith("dynamic call"), SIRGrad.strict_report(q.plan.rev_mc.oc))
    read_any = Base.Experimental.@opaque (x::Vector{Any}) -> x[1]
    @test any(startswith("Any value"), SIRGrad.strict_report(read_any))
    mktempdir() do dir
        path = joinpath(dir, "strict.tsv")
        withenv("SIRGRAD_STRICT" => "report", "SIRGRAD_STRICT_REPORT" => path) do
            SIRGrad.check_strict(read_any, "read", Tuple{Vector{Any}})
            @test occursin("read\tTuple{Vector{Any}}\tAny value", read(path, String))
        end
    end
    withenv("SIRGRAD_STRICT" => "error") do
        @test_throws "is not static" SIRGrad.check_strict(
            q.plan.rev_mc.oc, "reverse plan", Tuple{
                typeof(_audit_unstable),Vector{Float64}})
    end
    withenv("SIRGRAD_STRICT" => nothing) do
        @test SIRGrad.check_strict(q.plan.rev_mc.oc, "reverse plan", Any) === nothing
    end
    # Batched forward mode, with a value of type `Union{Float64, Int64}`: the tangents of its directions have the
    # same concrete type
    mixed(x) = (t = (x[1], 2, 3, x[2]);
    s = 0.0;
    for i in 1:4
        s += t[i] * i
    end;
    s)
    r = SIRGrad.prepare_pushforward(mixed, [0.3, 0.7]; width = 2)
    @test isempty(filter(
        !startswith("Any value"), SIRGrad.strict_report(r.plan.closure.oc)))
    @test DI.gradient(mixed, AutoSIRGradForward(chunksize = 2), [0.3, 0.7]) ≈ [1.0, 4.0]
    @test_throws "different types" SIRGrad.TangentBatch((1.0, 2))
    # Second order: calls whose arguments have a small `Union` type use one plan for each concrete signature
    split(f, Ts...) = (F = SIRGrad.TypeRef(typeof(f));
    ts = SIRGrad.TypeList(Ts);
    SIRGrad._is_split_call(F, ts, Base.get_world_counter()) ?
    Set(s.type for s in SIRGrad._split_signatures(F, ts)) : nothing)
    @test split(*, Union{Int,Float64}, Float64) ==
          Set([Tuple{typeof(*),Int,Float64}, Tuple{typeof(*),Float64,Float64}])
    @test split(sin, Real) === nothing
    # A signature without method is an error only if it is met
    @test split(sin, Union{Nothing,Float64}) === nothing
    # The reverse pass for a Dict passes the union itself to _union_cotangent.
    U = Union{Nothing,Float64}
    sig = Val(Tuple{typeof(SIRGrad._union_cotangent),Type{U},Float64})
    @test SIRGrad._split_matches((SIRGrad._union_cotangent, U, 1.0), sig)
    @test !SIRGrad._split_matches((SIRGrad._union_cotangent, Union{Nothing,Int}, 1.0), sig)

    # A second forward pass through the mixed tuple access used by hvcat.
    cfg = SIRGrad._with_width(SIRGrad.SIRGradConfig(AutoSIRGradForward()), 2)
    T = Tuple{Float64,Int,Int,Float64,Float64,Int}
    tt = Tuple{typeof(SIRGrad.tangent_getfield_batch),Val{2},
        Float64,SIRGrad.TangentBatch{2,T},Int,Bool}
    plan = SIRGrad.get_or_compile_forward_plan(
        tt, (false, false, true, true, false, false), cfg)
    @test isempty(filter(!startswith("Any value"), SIRGrad.strict_report(plan.closure.oc)))
    FF = DI.SecondOrder(AutoSIRGradForward(), AutoSIRGradForward())
    in_union(x) = (v = Union{Float64,Int}[x[1], 2, x[2]]; sum(y * x[1] for y in v))
    @test DI.hessian(in_union, FF, [0.3, 0.7]) ≈ [2.0 1.0; 1.0 0.0]
end

# A constructor can leave several trailing fields uninitialized, even though
# another constructor initializes them all.
struct _PrefixFields{T}
    a::T
    b::T
    c::T
    _PrefixFields(a::T) where {T} = new{T}(a)
    _PrefixFields(a::T, b::T) where {T} = new{T}(a, b)
    _PrefixFields(a::T, b::T, c::T) where {T} = new{T}(a, b, c)
end

struct _PrefixMeta{T}
    a::T
    b::Tuple{Int,Int}
    c::Tuple{Int,Int}
    _PrefixMeta(a::T) where {T} = new{T}(a)
    _PrefixMeta(a::T, b::Tuple{Int,Int}, c::Tuple{Int,Int}) where {T} = new{T}(a, b, c)
end

struct _PrefixArray{T,N,A,M} <: AbstractArray{T,N}
    data::A
    meta::M
    function _PrefixArray(data::AbstractArray{T,N}, meta::M) where {T,N,M}
        return new{T,N,typeof(data),M}(data, meta)
    end
end
Base.size(a::_PrefixArray) = size(a.data)
Base.getindex(a::_PrefixArray, I...) = a.data[I...]
Base.IndexStyle(::Type{<:_PrefixArray}) = IndexLinear()

@testset "Immutable structs with optional trailing fields" begin
    v = [1.0, 2.0]
    for init in (SIRGrad.make_shadow, SIRGrad.zero_tangent)
        @test init(_PrefixFields(1.0, 2.0, 3.0)) === _PrefixFields(0.0, 0.0, 0.0)
        meta = init(_PrefixMeta(1.0, (2, 3), (4, 5)))
        @test meta === _PrefixMeta(0.0, (2, 3), (4, 5))
        for x in (_PrefixFields(v), _PrefixFields(v, v), _PrefixFields(v, v, v))
            dx = init(x)
            @test dx isa typeof(x)
            @test dx.a !== v && all(iszero, dx.a)
            for i in 2:3
                @test isdefined(dx, i) == isdefined(x, i)
                if isdefined(x, i)
                    @test getfield(dx, i) === dx.a
                end
            end
        end
    end
    loss(x) = sum(_PrefixArray(reshape(x, 20, 20), _PrefixMeta(0.0, (7, 7), (7, 7))))
    backend = AutoSIRGrad(chainrules_fallback = false, enzyme_rules = false)
    @test DI.gradient(loss, backend, ones(400)) == ones(400)
end

struct _RangeBox{T}
    y::Vector{Float64}
    ranges::T
end
mutable struct _RangeCell{T}
    r::T
end
const _RANGE_GRID = range(0.0, 1.0; length = 5)
@noinline _range_box(r, y) = _RangeBox(y, (r,))
@noinline _range_cell(r) = _RangeCell(r)
@noinline _range_read(c) = c.r[2]
@noinline function _range_replace!(c, r)
    c.r = r
    return nothing
end
_range_value(b) = b.y[1] * b.ranges[1][2]
_range_grid(x) = range(x[2], x[3]; length = 5)
function _range_reassign(x)
    a = _range_cell(_range_grid(x))
    b = a
    s = _range_read(a)
    _range_replace!(b, range(x[1], x[2]; length = 5))
    return s + 3 * _range_read(a)
end
function _range_loop(x)
    c = _range_cell(_range_grid(x))
    s = 0.0
    for i in 1:4
        s += _range_read(c)
        _range_replace!(c, iseven(i) ? _range_grid(x) : range(x[1], x[2]; length = 5))
    end
    return s
end

@testset "Floating-point range shadows across calls and mutations" begin
    x = [2.0, 3.0, 5.0]
    for fallback in (false, true)
        backend = AutoSIRGrad(chainrules_fallback = fallback, enzyme_rules = false,
            chainrules_warn = false, boxes_warn = false)
        for (f, expected) in (
            (y -> _range_value(_range_box(_RANGE_GRID, y)), [0.25, 0.0, 0.0]),
            (y -> _range_value(_range_box(_range_grid(y), y)), [3.5, 1.5, 0.5]),
            (y -> _range_value(_range_box(LinRange(y[2], y[3], 5), y)), [3.5, 1.5, 0.5]),
            (y -> _range_grid(y)[2], [0.0, 0.75, 0.25]),
            (y -> step(_range_grid(y)), [0.0, -0.25, 0.25]),
            (_range_reassign, [2.25, 1.5, 0.25]),
            (_range_loop, [1.5, 2.0, 0.5]))
            prep = DI.prepare_gradient(f, backend, x)
            @test DI.gradient(f, prep, backend, x) ≈ expected
            @test DI.gradient(f, prep, backend, x) ≈ expected
        end
    end
end

struct _BorderValue{T,I}
    active::T
    inactive::I
end
mutable struct _BorderWrapper{T}
    data::Vector{Float64}
    border::T
end
@noinline function _copy_border!(w::_BorderWrapper, x)
    w.data[1] = x * w.border.active
    return w
end
function _border_loss(x)
    w = _BorderWrapper([0.0, 0.0], _BorderValue(x, 42))
    _copy_border!(w, 2.0)
    _copy_border!(w, 3.0)
    return w.data[1]
end
@testset "Active immutable fields with inactive components in mutable storage" begin
    backend = AutoSIRGrad(chainrules_fallback = false, enzyme_rules = false)
    @test DI.gradient(_border_loss, backend, 2.0) == 3.0
end

# A writable array may have immutable, differentiable fields outside its storage.
struct _FieldArray{A,M} <: AbstractVector{Float64}
    data::A
    meta::M
end
Base.IndexStyle(::Type{<:_FieldArray}) = IndexLinear()
Base.size(a::_FieldArray) = size(a.data)
Base.getindex(a::_FieldArray, i::Int) = a.data[i]
Base.setindex!(a::_FieldArray, v, i::Int) = (a.data[i] = v; a)

@noinline function _write_scaled!(a::_FieldArray, v)
    a[1] = v * a.meta.active
    return a[1]
end
function _field_array_loss(x)
    a = _FieldArray(zeros(2), (active = x, flag = 42))
    return _write_scaled!(a, 2.0) + _write_scaled!(a, 3.0)
end
function _field_array_alias(x)
    a = _FieldArray(x, (active = x[2], flag = 42))
    before = sum(abs2, x)
    left = _write_scaled!(a, 2.0)
    between = sum(abs2, x)
    return before + left + between + _write_scaled!(a, 3.0)
end

@testset "Immutable arrays share storage and return field cotangents" begin
    backend = AutoSIRGrad(chainrules_fallback = false, enzyme_rules = false)
    @test DI.gradient(_field_array_loss, backend, 2.0) == 5.0
    x = [1.0, 2.0]
    prep = DI.prepare_gradient(_field_array_alias, backend, x)
    for _ in 1:2
        # x[1]^2 + 6x[2]^2 + 5x[2]
        @test DI.gradient(_field_array_alias, prep, backend, x) == [2.0, 29.0]
        @test x == [1.0, 2.0]
    end
end

@noinline _splice_square(x) = x * x
_splice_twice(x) = _splice_square(x) + _splice_square(x + 1)
@noinline _recursive_product(x, n) = n == 0 ? x : x * _recursive_product(x, n - 1)
_splice_recursive(x) = _recursive_product(x, 3)

@testset "Forward children, standalone calls and recursive backedges" begin
    b = AutoSIRGradForward()
    tt = Tuple{typeof(_splice_square),Float64}
    cfg = SIRGrad.SIRGradConfig(b)
    mask = (false, true)
    body = SIRGrad.get_or_compile_forward_plan(tt, mask, cfg; splice = true)
    @test body isa SIRGrad._InlineBody
    @test DI.derivative(_splice_twice, b, 2.0) == 10.0
    plan = SIRGrad.get_or_compile_forward_plan(tt, mask, cfg)
    @test plan isa SIRGrad.ForwardADPlan
    @test plan.closure(_splice_square, 2.0, nothing, 1.0) == (4.0, 4.0)
    @test DI.derivative(_splice_recursive, b, 2.0) == 32.0
end

_nested_square(x) = sum(abs2, x)
# Without the value of the activities, as Julia first infers a function
_prepare_open(f, args, acts, cfg) = SIRGrad._prepare_reverse(f, args, acts, cfg)

function _code_instances(mi)
    cis = Core.CodeInstance[]
    isdefined(mi, :cache) || return cis
    push!(cis, mi.cache)
    while isdefined(cis[end], :next)
        push!(cis, cis[end].next)
    end
    return cis
end

@testset "A nested preparation does not infer the compiler" begin
    world = Base.get_world_counter()
    interp = SIRGrad.SIRGradInterpreter(SIRGrad.SIRGradConfig(AutoSIRGradForward()); world)
    A = SIRGrad.ActivityKind
    tt = Tuple{typeof(_prepare_open),typeof(_nested_square),Tuple{Vector{Float64}},
        Tuple{A,A},SIRGrad.SIRGradConfig}
    _, R = SIRGrad._infer_ir(interp, SIRGrad.resolve_method_instance(tt, world))
    @test R.type <: SIRGrad.ADPrep
    owner = SIRGrad.CC.cache_owner(interp)
    function inferred(f)
        mis = [mi for m in methods(f) for mi in Base.specializations(m)]
        return any(mi -> any(ci -> ci.owner === owner, _code_instances(mi)), mis)
    end
    @test inferred(SIRGrad._prepare_reverse)
    @test !inferred(SIRGrad._compile_and_store_plan)
    @test !inferred(SIRGrad.differentiate_structured_ir)
end

struct _WideObject{T}
    a::T
    b::Vector{T}
    n::Int
end
_read_stack(t) = SIRGrad.get_stack(t, Val(2))
_read_field(o) = o.b

# The derivative of a read is the same read of the tangent: at each order, no tuple holds the whole object
@testset "Reads of a part of an object at a higher order" begin
    B = SIRGrad.TangentBatch
    read(d, n) = SIRGrad._lane_field(d, Val(n), Val(:a))
    @test read(_WideObject(1.0, [2.0], 3), 0) === 1.0
    o = B((_WideObject(1.0, [2.0], 3), _WideObject(4.0, [5.0], 6)))
    @test read(o, 1) === B((1.0, 4.0))
    @test read(B((o, o)), 2) === B((B((1.0, 4.0)), B((1.0, 4.0))))
    # A conversion is linear too
    f = Val(Core.Intrinsics.fptrunc)
    lanes = B((B((1.0, 2.0)), B((3.0, 4.0))))
    @test (@inferred SIRGrad._lane_convert(lanes, Val(2), f, Float32)) ===
          B((B((1.0f0, 2.0f0)), B((3.0f0, 4.0f0))))
    nested = (1.0, (lanes, (2, (3.0, lanes))))
    zeros2 = B((B((0.0, 0.0)), B((0.0, 0.0))))
    @test (@inferred SIRGrad.zero_component(nested)) === (0.0, (zeros2, (2, (0.0, zeros2))))

    cfg = SIRGrad._with_width(SIRGrad.SIRGradConfig(AutoSIRGradForward()), 2)
    tape = SIRGrad.Tape((SIRGrad.Stack{Float64}(), SIRGrad.Stack{Vector{Float64}}()))
    object = _WideObject(1.0, [2.0], 3)
    for (f, x, part) in (
        (_read_stack, tape, t -> t.stacks[2]), (_read_field, object, o -> o.b))
        X = typeof(x)
        plan = SIRGrad.get_or_compile_forward_plan(Tuple{typeof(f),X}, (false, true), cfg)
        dx = B((deepcopy(x), deepcopy(x)))
        y, dy = plan.closure(f, x, nothing, dx)
        @test y === part(x)
        @test all(b -> dy.vals[b] === part(dx.vals[b]), 1:2)
        c = plan.closure
        outer = SIRGrad.get_or_compile_forward_plan(
            Tuple{typeof(c),typeof(f),X,Nothing,B{2,X}}, (false, false, true, false, true), cfg)
        ddx = B((deepcopy(dx), deepcopy(dx)))
        r, dr = outer.closure(c, f, x, nothing, dx, nothing, nothing, dx, nothing, ddx)
        @test r[1] === part(x) && r[2].vals[2] === part(dx.vals[2])
        for b in 1:2
            @test dr.vals[b][1] === part(dx.vals[b])
            @test all(k -> dr.vals[b][2].vals[k] === part(ddx.vals[b].vals[k]), 1:2)
        end
        code = string(SIRGrad.closure_source(SIRGrad._opaque_closure(outer)))
        @test !occursin("forward_rule", code) && !occursin("tangent_getfield_batch", code)
    end
end

# Each generated closure has a type of its own: what holds one must not have a constructor compiled for it
@testset "Structures that hold a generated closure" begin
    plan = SIRGrad.get_or_compile_forward_plan(
        Tuple{typeof(_splice_square),Float64}, (false, true),
        SIRGrad.SIRGradConfig(AutoSIRGradForward()))
    oc = SIRGrad._opaque_closure(plan)
    C = SIRGrad._ForwardClosure{typeof(oc)}
    @test SIRGrad._construct(SIRGrad._FromFields(), C, oc) === plan.closure
    @test_throws TypeError SIRGrad._construct(SIRGrad._FromFields(), C, 1.0)
end

_all_cumsum(x) = sum(abs2, cumsum(reshape(x, 2, 3, 2); dims = 2))
_all_cumprod(x) = sum(abs2, cumprod(reshape(x, 2, 3, 2); dims = 2))
_squares(x) = sum(abs2, x) * x[1]
_squares_of_view(x) = sum(abs2, view(x, 2:5)) * x[1]

@testset "Rules whose result, or loops, had no type" begin
    A = reshape(1.0:24.0, 2, 3, 4)
    for dims in 1:5
        s = size(A)
        expected = dims > 3 ? (24, 1, 1) :
                   (prod(s[1:(dims - 1)]), s[dims], prod(s[(dims + 1):end]))
        @test @inferred(SIRGrad._split_sizes(A, dims)) == expected
    end
    x = collect(range(0.3, 1.4; length = 12))
    F, R = AutoSIRGradForward(chunksize = 3), AutoSIRGrad()
    for f in (_all_cumsum, _all_cumprod, _squares, _squares_of_view)
        reference = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, R, x) ≈ reference
        @test DI.gradient(f, F, x) ≈ reference
        @test DI.hessian(f, DI.SecondOrder(F, R), x) ≈ ForwardDiff.hessian(f, x)
    end
    for T in (Float32, Float64)
        v, dv = T[1, 2, 3], T[1, 0, 2]
        @test SIRGrad.forward_rule(sum, (abs2, v), (nothing, dv)) === (T(14), T(14))
        @test SIRGrad.forward_rule(sum, (abs2, v), (nothing, nothing)) === (T(14), nothing)
    end
    # The parts of a value that share memory still share it in its zero
    v = [1.0, 2.0]
    nested = ((a = v, n = 1), (((v,), 2.0), Ref(v)), "text", :symbol)
    z = @inferred SIRGrad._zero_shared(nested)
    @test z[1].a == [0.0, 0.0] && z[1].n == 1 && z[2][1][2] === 0.0
    @test z[1].a === z[2][1][1][1] === z[2][2][] && z[1].a !== v
    @test z[3:4] == ("text", :symbol)
end

end # module
