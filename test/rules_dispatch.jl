# Rule dispatch, EnzymeRules/ChainRules priorities, ComponentArrays, and hvcat.
module RulesDispatchTests
using Test
using SIRGrad
using LinearAlgebra
using FiniteDifferences
using ForwardDiff
using ChainRulesCore
using EnzymeCore
import DifferentiationInterface as DI

const _AUDIT_FDM = central_fdm(5, 1)
# These tests check rules of ChainRules on purpose: no warning for them
const _AUDIT_R = AutoSIRGrad(chainrules_warn = false)
const _AUDIT_F = AutoSIRGradForward(chainrules_warn = false)

@testset "hvcat of numbers" begin
    F, R = AutoSIRGradForward(), AutoSIRGrad()
    x = [0.7, 1.3]
    for f in (x -> det([x[1] 1.0; 2.0 x[2]]), x -> sum([x[1] 2; 3 x[2]; x[2] 1] * x))
        g = FiniteDifferences.grad(_AUDIT_FDM, f, x)[1]
        H = FiniteDifferences.jacobian(_AUDIT_FDM, y -> DI.gradient(f, R, y), x)[1]
        @test DI.gradient(f, R, x) ≈ g
        @test DI.gradient(f, F, x) ≈ g
        for b in (DI.SecondOrder(F, R), DI.SecondOrder(R, F), DI.SecondOrder(F, F))
            @test DI.hessian(f, b, x)≈H rtol=1e-6
        end
    end
    @test_throws DimensionMismatch SIRGrad._hvcat_loop((2, 1), 1.0, 2.0, 3.0)
end

# A rule of `EnzymeRules` may modify the arrays that it receives (`Duplicated`): the reverse of the code before the call
# needs their old values. A rule of ChainRules may not (as in Zygote); it may modify arrays of its own.
_audit_clear(y) = (a = y[1]; fill!(y, 0.0); 0.0 * a)
_audit_sum_sq(y) = (z = similar(y); z .= y .^ 2; sum(z))
function EnzymeCore.EnzymeRules.augmented_primal(
        config, ::EnzymeCore.Const{typeof(_audit_clear)},
        ::Type{<:EnzymeCore.Active}, y::EnzymeCore.Duplicated)
    r = _audit_clear(y.val)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        EnzymeCore.EnzymeRules.needs_primal(config) ? r : nothing, nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof(_audit_clear)},
        dret::EnzymeCore.Active, tape, y::EnzymeCore.Duplicated)
    fill!(y.dval, 0.0)
    return (nothing,)
end
function ChainRulesCore.rrule(::typeof(_audit_sum_sq), y)
    return _audit_sum_sq(y), d -> (NoTangent(), 2d .* y)
end

@testset "Rule for a function that modifies its argument" begin
    x = [1.0, 2.0, 3.0]
    @test DI.gradient(
        x -> (y = copy(x); s = sum(y .^ 2); s + _audit_clear(y)), AutoSIRGrad(), x) ≈
          2x
    @test DI.gradient(x -> sum(x) + _audit_sum_sq(x), _AUDIT_R, x) ≈ 1 .+ 2x
end

# `enzyme_rules = false`: the rules of `EnzymeRules` of other packages are ignored, and the code is differentiated
_audit_twice(x) = 2x
function EnzymeCore.EnzymeRules.augmented_primal(
        config, ::EnzymeCore.Const{typeof(_audit_twice)},
        ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        EnzymeCore.EnzymeRules.needs_primal(config) ? 2x.val : nothing, nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof(_audit_twice)},
        dret::EnzymeCore.Active, tape, x::EnzymeCore.Active)
    return (5 * dret.val,)     # wrong on purpose: tells whether the rule was used
end
function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof(_audit_twice)},
        ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated)
    return EnzymeCore.Duplicated(2x.val, 5x.dval)
end

@testset "enzyme_rules = false" begin
    f(x) = sum(abs2, x) + _audit_twice(x[1])
    x = [1.0, 2.0]
    @test DI.gradient(f, AutoSIRGrad(), x) ≈ [7.0, 4.0]
    @test DI.gradient(f, AutoSIRGrad(; enzyme_rules = false), x) ≈ [4.0, 4.0]
    @test DI.gradient(f, AutoSIRGradForward(), x) ≈ [7.0, 4.0]
    @test DI.gradient(f, AutoSIRGradForward(; enzyme_rules = false), x) ≈ [4.0, 4.0]
    # The rules of SIRGrad itself stay
    @test DI.gradient(
        x -> sum(abs2, [3.0 1.0; 1.0 2.0] \ x), AutoSIRGrad(; enzyme_rules = false), x) ≈
          DI.gradient(x -> sum(abs2, [3.0 1.0; 1.0 2.0] \ x), AutoSIRGrad(), x)
end

# Which rule is used: `@import_chainrule` before `EnzymeRules`, `@ignore_rules` for none. Each rule is wrong on purpose
# (the function is `2x`): the derivative tells which one is used.
for (name, k_enzyme, k_chain) in (
    (:_audit_rule_e, 5, 7), (:_audit_rule_i, 5, 7), (:_audit_rule_n, 5, 7))
    @eval begin
        $name(x) = 2x
        function EnzymeCore.EnzymeRules.augmented_primal(config,
                ::EnzymeCore.Const{typeof($name)}, ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active)
            return EnzymeCore.EnzymeRules.AugmentedReturn(
                EnzymeCore.EnzymeRules.needs_primal(config) ? 2x.val : nothing, nothing, nothing)
        end
        function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof($name)},
                dret::EnzymeCore.Active, tape, x::EnzymeCore.Active)
            return ($k_enzyme * dret.val,)
        end
        function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof($name)},
                ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated)
            return EnzymeCore.Duplicated(2x.val, $k_enzyme * x.dval)
        end
        ChainRulesCore.rrule(::typeof($name), x::Float64) = (
            2x, d -> (NoTangent(), $k_chain * d))
        ChainRulesCore.frule((_, dx), ::typeof($name), x::Float64) = (2x, $k_chain * dx)
    end
end
SIRGrad.@import_chainrule _audit_rule_i
SIRGrad.@ignore_rules _audit_rule_n

@testset "Rule priority: @import_chainrule, @ignore_rules" begin
    for (f, k) in ((_audit_rule_e, 5), (_audit_rule_i, 7), (_audit_rule_n, 2))
        g(x) = f(x[1]) + x[2]^2
        x = [1.0, 2.0]
        @test DI.gradient(g, AutoSIRGrad(), x) ≈ [k, 4.0]
        @test DI.gradient(g, AutoSIRGradForward(), x) ≈ [k, 4.0]
    end
    @test SIRGrad.ignores_rules(
        SIRGrad.FuncRef(_audit_rule_n), SIRGrad.TypeRef(Tuple{Float64}))
    @test !SIRGrad.ignores_rules(
        SIRGrad.FuncRef(_audit_rule_i), SIRGrad.TypeRef(Tuple{Float64}))
end

# Structs whose constructor checks or changes its fields: a cotangent, built field by field, must not go through it
struct _CheckedPair
    p::Tuple{Float64,Float64}
    k::Float64
    _CheckedPair(p, k) = (p[1] > 0 || error("negative"); new(p, min(k, 1.0)))
end
struct _CheckedArray
    v::Vector{Float64}
    k::Float64
    _CheckedArray(v, k) = (k > 0 || error("negative"); new(v, k))
end
@noinline _read_checked(b::_CheckedPair) = b.k * b.p[1] - 3b.p[2]
@noinline _read_checked(b::_CheckedArray) = b.k * sum(b.v)
function ChainRulesCore.rrule(::typeof(_read_checked), b::_CheckedPair)
    T = Tuple{Float64,Float64}
    return _read_checked(b),
    d -> (ChainRulesCore.NoTangent(),
        ChainRulesCore.Tangent{_CheckedPair}(;
            p = ChainRulesCore.Tangent{T}(d * b.k, -3d), k = d * b.p[1]))
end
function ChainRulesCore.rrule(::typeof(_read_checked), b::_CheckedArray)
    return _read_checked(b),
    d -> (ChainRulesCore.NoTangent(),
        ChainRulesCore.Tangent{_CheckedArray}(;
            v = fill(d * b.k, length(b.v)), k = d * sum(b.v)))
end
_checked_pair(x) = _read_checked(_CheckedPair((x[1], x[2]), x[3]))
_checked_array(x) = _read_checked(_CheckedArray(x[1:2], x[3]))
@testset "Rules for structs with a constructor of their own" begin
    R = AutoSIRGrad(chainrules_warn = false)
    @test DI.gradient(_checked_pair, R, [2.0, 3.0, -0.5]) == [-0.5, -3, 2]
    @test DI.gradient(_checked_pair, R, [5.0, 3.0, 0.5]) == [0.5, -3, 5]
    @test DI.gradient(_checked_array, R, [-2.0, -3.0, 0.5]) == [0.5, 0.5, -5]
end

struct _OrderedEndpoints
    a::Float64
    b::Float64
    function _OrderedEndpoints(a, b)
        a < b || throw(DomainError((a, b)))
        return new(a, b)
    end
end

@testset "Cotangents are independent of primal ordering" begin
    endpoints = _OrderedEndpoints(0.0, 1.0)
    d = ChainRulesCore.Tangent{_OrderedEndpoints}(; a = 2.0, b = -2.0)
    dx = SIRGrad._active_tangent_to_value(endpoints, d)
    @test (dx.a, dx.b) == (2.0, -2.0)
end

for (name, widths) in ((:_audit_four, (4,)), (:_audit_eight, (8,)), (:_audit_both, (4, 8)))
    @eval $name(x) = x^2
    for w in widths
        @eval function EnzymeCore.EnzymeRules.forward(
                ::EnzymeCore.EnzymeRules.FwdConfig{A,B,$w},
                ::EnzymeCore.Const{typeof($name)}, ::Type{<:EnzymeCore.BatchDuplicated},
                x::EnzymeCore.BatchDuplicated{Float64,$w}) where {A,B}
            return EnzymeCore.BatchDuplicated(x.val^2, map(d -> $w * d, x.dval))
        end
    end
end

@testset "Automatic gradient width respects all rules" begin
    auto = AutoSIRGradForward()
    fixed = AutoSIRGradForward(chunksize = 12)
    loss(z) = _audit_both(sum(z))
    common(z) = _audit_four(z[1]) + _audit_both(z[end])
    conflict(z) = _audit_four(z[1]) + _audit_eight(z[end])
    for (n, w) in ((6, 4), (12, 8), (17, 8))
        x = ones(n)
        p = DI.prepare_gradient(loss, auto, x)
        @test length(p.seeds) == w
        @test DI.gradient(loss, p, auto, x) == fill(w, n)
        @test DI.gradient(loss, p, auto, -x) == fill(w, n)
    end
    x = ones(12)
    @test DI.pick_batchsize(auto, 12) === DI.pick_batchsize(fixed, 12)
    @test_throws SIRGrad.EnzymeWidthError DI.prepare_gradient(loss, fixed, x)
    @test DI.gradient(loss, AutoSIRGradForward(chunksize = 4), x) == fill(4, 12)
    @test DI.gradient(common, auto, x) == [4; zeros(10); 4]
    @test_throws "No common automatic batch width" DI.prepare_gradient(conflict, auto, x)
    @test_throws SIRGrad.EnzymeWidthError DI.pushforward(loss, auto, x, (x, x))
end

@noinline _audit_noinline_constant(x) = x * x
function EnzymeCore.EnzymeRules.inactive_noinl(
        ::typeof(_audit_noinline_constant), ::Float64)
    nothing
end

@inline _audit_width_two(x) = x * x
function EnzymeCore.EnzymeRules.forward(
        ::EnzymeCore.EnzymeRules.FwdConfig{A,B,2},
        ::EnzymeCore.Const{typeof(_audit_width_two)},
        ::Type{<:EnzymeCore.BatchDuplicated},
        x::EnzymeCore.BatchDuplicated{Float64,2}) where {A,B}
    return EnzymeCore.BatchDuplicated(x.val^2, map(d -> 23d, x.dval))
end

@inline _audit_lane(x) = x * x
function EnzymeCore.EnzymeRules.forward(
        ::EnzymeCore.EnzymeRules.FwdConfig{A,B,1},
        ::EnzymeCore.Const{typeof(_audit_lane)}, ::Type{<:EnzymeCore.Duplicated},
        x::EnzymeCore.Duplicated{Float64}) where {A,B}
    return EnzymeCore.Duplicated(x.val^2, 13 * x.dval)
end

@noinline _audit_writes(x) = (x[1] += 1; x[1])
function EnzymeCore.EnzymeRules.forward(
        config, ::EnzymeCore.Const{typeof(_audit_writes)},
        ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated{Vector{Float64}})
    return EnzymeCore.Duplicated(_audit_writes(x.val), x.dval[1])
end

@testset "EnzymeRules inlining and width" begin
    x = [3.0]
    dirs = ([1.0], [2.0])
    f(z) = _audit_width_two(z[1])
    g(z) = _audit_noinline_constant(z[1]) + z[1]
    b = AutoSIRGradForward()
    @test_throws SIRGrad.EnzymeWidthError DI.pushforward(f, b, x, (dirs[1],))
    @test DI.pushforward(f, b, x, dirs) == (23.0, 46.0)
    @test_throws SIRGrad.EnzymeWidthError DI.pushforward(f, b, x, (dirs..., x))
    @test DI.pushforward(f, AutoSIRGradForward(enzyme_rules = false), x, dirs) ==
          (6.0, 12.0)
    @test DI.pushforward(g, b, x, dirs) == (1.0, 2.0)
    @test DI.gradient(g, AutoSIRGrad(), x) == [1.0]
    h(z) = _audit_lane(z[1])
    p = @test_logs (:warn, r"width 2.*scalar rule") DI.prepare_pushforward(h, b, x, dirs)
    @test_logs begin
        @test DI.pushforward(h, p, b, x, dirs) == (13.0, 26.0)
        @test DI.pushforward(h, p, b, x, reverse(dirs)) == (26.0, 13.0)
    end
    @test_throws ArgumentError DI.pushforward(_audit_writes, b, x, dirs)
    @test x == [3.0]
end

# A rule of `EnzymeRules` reads `overwritten(config)`: one entry for the function and for each argument, as in Enzyme
_audit_ow(x, y) = x * y
function EnzymeCore.EnzymeRules.augmented_primal(
        config, ::EnzymeCore.Const{typeof(_audit_ow)},
        ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active, y::EnzymeCore.Active)
    length(EnzymeCore.EnzymeRules.overwritten(config)) == 3 || error("overwritten")
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        EnzymeCore.EnzymeRules.needs_primal(config) ? x.val * y.val : nothing, nothing,
        EnzymeCore.EnzymeRules.overwritten(config)[2] ? x.val : nothing)
end
function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof(_audit_ow)},
        dret::EnzymeCore.Active, tape, x::EnzymeCore.Active, y::EnzymeCore.Active)
    return (y.val * dret.val, x.val * dret.val)
end
@testset "overwritten(config) for a rule of EnzymeRules" begin
    @test DI.gradient(x -> _audit_ow(x[1], x[2]), AutoSIRGrad(), [3.0, 2.0]) ≈ [2.0, 3.0]
end

# Deliberately distinct factors reveal which rule ran (scalar, batch or Julia body).
for (name, declared) in ((:_audit_kw_on, true), (:_audit_kw_off, false))
    @eval begin
        $name(x; scale = 1.0, offset = 0, shift = 0) = scale * x + offset + shift
        function EnzymeCore.EnzymeRules.augmented_primal(
                config, ::EnzymeCore.Const{typeof($name)},
                ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active; scale = 1.0)
            return EnzymeCore.EnzymeRules.AugmentedReturn(
                EnzymeCore.EnzymeRules.needs_primal(config) ? scale * x.val : nothing,
                nothing, nothing)
        end
        function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof($name)},
                dret::EnzymeCore.Active, tape, x::EnzymeCore.Active; scale = 1.0)
            return (100 * scale * dret.val,)
        end
        function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof($name)},
                ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated; scale = 1.0, shift = 0)
            return EnzymeCore.Duplicated(scale * x.val + shift, 100 * scale * x.dval)
        end
        $declared && (function EnzymeCore.EnzymeRules.inactive_kwarg(
                ::typeof($name), args...; kwargs...)
            nothing
        end)
    end
end

function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof(_audit_kw_off)},
        ::Type{<:EnzymeCore.BatchDuplicated}, x::EnzymeCore.BatchDuplicated; scale = 1.0)
    return EnzymeCore.BatchDuplicated(scale * x.val, map(d -> 200 * scale * d, x.dval))
end

@testset "EnzymeRules keyword dispatch" begin
    x = [3.0, 1.0]
    for b in (AutoSIRGrad(), AutoSIRGradForward())
        @test DI.gradient(x -> _audit_kw_on(x[1]; scale = 2.0) + x[2], b, x) ≈ [200.0, 1.0]
        @test DI.gradient(x -> _audit_kw_off(x[1]; scale = 2.0) + x[2], b, x) ≈ [2.0, 1.0]
        @test DI.gradient(x -> _audit_kw_off(x[1]; scale = x[2]), b, x) ≈ [1.0, 3.0]
        @test DI.gradient(x -> _audit_kw_off(x[1]; offset = 2), b, x) ≈ [1.0, 0.0]
    end
    dirs = ([1.0, 1.0], [2.0, 4.0])
    b = AutoSIRGradForward()
    @test DI.gradient(x -> _audit_kw_off(x[1]; scale = 2), AutoSIRGrad(), x) == [200.0, 0.0]
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = 2), b, x, (dirs[1],)) == (200.0,)
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = 2, shift = 3), b, x, dirs) ==
          (200.0, 400.0)
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = 2), b, x, dirs) == (400.0, 800.0)
    @test DI.pushforward(x -> _audit_kw_on(x[1]; scale = 2), b, x, dirs) == (200.0, 400.0)
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = x[2]), b, x, dirs) == (4.0, 14.0)
    for backend in (
        AutoSIRGrad(; enzyme_rules = false), AutoSIRGradForward(; enzyme_rules = false))
        @test DI.gradient(x -> _audit_kw_off(x[1]; scale = 2), backend, x) ≈ [2.0, 0.0]
    end
end

# Rules of the form that `Enzyme.@import_rrule` writes: every annotation is a type variable, and the rule gives a shadow in a `Ref`
# whenever the configuration asks for one. The factor 10 tells that the rule is used.
import EnzymeCore.EnzymeRules
_audit_imported(x::Float64) = x^2
_audit_imported(x::Vector{Float64}) = x .^ 2
function EnzymeRules.augmented_primal(config, f::FA, ::Type{R}, x::AN;
        kwargs...) where {R,FA<:EnzymeCore.Annotation{<:typeof(_audit_imported)},
        AN<:EnzymeCore.Annotation{<:Union{Float64,Vector{Float64}}}}
    y = f.val(x.val)
    shadow = !EnzymeRules.needs_shadow(config) ? nothing :
             y isa Number ? Ref(zero(y)) : zero(y)
    tape = (shadow, copy(x.val))
    return EnzymeRules.augmented_rule_return_type(config, R){typeof(tape)}(y, shadow, tape)
end
function EnzymeRules.reverse(config, ::FA, d::EnzymeCore.Active, tape, x::AN;
        kwargs...) where {FA<:EnzymeCore.Annotation{<:typeof(_audit_imported)},
        AN<:EnzymeCore.Annotation{Float64}}
    return (x isa EnzymeCore.Active ? 20 * tape[2] * d.val : nothing,)
end
function EnzymeRules.reverse(config, ::FA, ::Type{<:EnzymeCore.Duplicated}, tape, x::AN;
        kwargs...) where {FA<:EnzymeCore.Annotation{<:typeof(_audit_imported)},
        AN<:EnzymeCore.Annotation{Vector{Float64}}}
    x isa EnzymeCore.Const || (x.dval .+= 20 .* tape[2] .* tape[1])
    return (nothing,)
end

@testset "EnzymeRules made by a macro" begin
    x = [0.5, 0.7]
    for (f, expected) in ((x -> _audit_imported(x[1]), [10.0, 0.0]),
        (x -> sum(_audit_imported(x)), 20x), (x -> sum(_audit_imported.(x)), 20x),
        (x -> _audit_imported(x[1]) * _audit_imported(3.0), [90.0, 0.0]))
        @test DI.gradient(f, AutoSIRGrad(), x) ≈ expected
    end
    rule = find_rules(_audit_imported, 0.5).rules[1]
    @test rule.source === :EnzymeRules && rule.used
end

const _audit_copy_calls = Ref(0)
function _audit_bulk_copy(x)
    y = similar(x)
    return unsafe_copyto!(y, 1, x, 1, length(x))
end
function ChainRulesCore.rrule(::typeof(_audit_bulk_copy), x::Vector{Float64})
    _audit_copy_calls[] += 1
    return _audit_bulk_copy(x), dy -> (NoTangent(), unthunk(dy))
end

@testset "Bulk copies retain values without sharing numeric storage" begin
    function write_after_copy(x)
        y = _audit_bulk_copy(x)
        x[1] = x[2]
        return sum(y) + x[1]
    end
    _audit_copy_calls[] = 0
    @test DI.gradient(write_after_copy, _AUDIT_R, [1.0, 2.0]) == [1.0, 2.0]
    @test _audit_copy_calls[] == 1
end

# Rules that compute in another precision, or in real numbers: their pullback does not take the cotangent of the call, and the code
# of the function is differentiated
@noinline _wider_rule(x) = x * x
@noinline _real_rule(x) = complex(x * x, zero(x))
function ChainRulesCore.rrule(::typeof(_wider_rule), x::Float32)
    return Float64(x * x), (dy::Float64) -> (NoTangent(), Float32(2x * dy))
end
function ChainRulesCore.rrule(::typeof(_real_rule), x::Float64)
    return x * x, (dy::Float64) -> (NoTangent(), 2x * dy)
end
@testset "rrule whose result is another type of number" begin
    backend = AutoSIRGrad(; chainrules_warn = false)
    @test DI.gradient(x -> 2.0f0 * _wider_rule(x[1]), backend, Float32[3]) == Float32[12]
    @test DI.gradient(x -> real((2.0 + 1.0im) * _real_rule(x[1])), backend, [3.0]) == [12]
end

# The result of an `rrule` that shares the memory of an argument, and in which the code writes later: the rule does not
# see the write. An explicit error, which names `@ignore_rules`; with it, the code of the function is differentiated.
_audit_first2(x) = view(x, 1:2)
function ChainRulesCore.rrule(::typeof(_audit_first2), x)
    pb(dy) = (NoTangent(), [unthunk(dy); zeros(length(x) - 2)])
    return _audit_first2(x), pb
end
_audit_fresh2(x) = x[1:2]
function ChainRulesCore.rrule(::typeof(_audit_fresh2), x)
    pb(dy) = (NoTangent(), [unthunk(dy); zeros(length(x) - 2)])
    return _audit_fresh2(x), pb
end
_audit_view_write(x) = (w = copy(x); _audit_first2(w)[1] = x[3] * 3; sum(w .^ 2))

@testset "rrule whose result shares the memory of an argument" begin
    x = [0.7, 1.3, -0.4]
    # Read only: the rule applies
    @test DI.gradient(x -> sum(_audit_first2(x) .^ 2), _AUDIT_R, x) ≈ [1.4, 2.6, 0.0]
    # The same view, but the write is through the original array.
    function write_source(x)
        v = _audit_first2(x)
        x[1] = x[3]
        return sum(v)
    end
    @test DI.gradient(write_source, _AUDIT_R, copy(x)) == [0.0, 1.0, 1.0]
    # A new array, in which the code writes: the rule applies
    @test DI.gradient(
        x -> (y = _audit_fresh2(x); y[1] = x[3]; sum(y .^ 2)), _AUDIT_R, x) ≈
          [0.0, 2.6, -0.8]
    err = try
        DI.gradient(_audit_view_write, _AUDIT_R, x)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("@ignore_rules", err.msg) &&
          occursin("_audit_first2", err.msg)
    SIRGrad.@ignore_rules _audit_first2(::Vector{Float64})
    @test DI.gradient(_audit_view_write, AutoSIRGrad(), x) ≈ [0.0, 2.6, 20 * -0.4]
end

# ComponentArrays: its rules for ChainRules, written for Zygote, do not see a write in the array; the extension of
# SIRGrad ignores them, and the code is differentiated
using ComponentArrays: ComponentArrays, ComponentVector, getdata
const _AUDIT_U = ComponentVector(a = 0.7, b = [1.3, -0.4], c = (d = 0.5, e = [0.2, 0.9]))
const _AUDIT_W = [1.0 0.5; -0.3 2.0]
const _AUDIT_CA = [
    "fields" => u -> u.a * sum(u.b) + u.c.d^2 * u.c.e[2],
    "matrix times a field" => u -> sum(_AUDIT_W * u.b .+ u.c.e) * u.a,
    "write in a field" => u -> (w = copy(u); w.b[1] = w.a * 3; w.c.d = u.b[2]; sum(w .^ 2)),
    "write in the data" => u -> (w = copy(u); getdata(w)[1] = u.b[2] * 3; sum(w .^ 2)),
    "similar" => u -> (w = similar(u); w .= 2 .* u; w.a * sum(w.c.e))
]

@testset "ComponentArrays" begin
    FR = DI.SecondOrder(AutoSIRGradForward(), AutoSIRGrad())
    @testset "$name" for (name, f) in _AUDIT_CA
        g = grad(central_fdm(5, 1), f, _AUDIT_U)[1]
        @test DI.gradient(f, AutoSIRGrad(), _AUDIT_U) ≈ g
        @test DI.gradient(f, AutoSIRGradForward(), _AUDIT_U) ≈ g
        @test DI.hessian(f, FR, _AUDIT_U) ≈
              jacobian(
            central_fdm(5, 1), v -> DI.gradient(f, AutoSIRGradForward(), v), _AUDIT_U)[1]
    end
end

# A rule of ChainRules of another package, taken without `@import_chainrule`: one warning, which names
# `@ignore_rules`; none with `chainrules_warn = false` or for a rule named with `@import_chainrule`
_audit_warn_sq(x) = x^2
function ChainRulesCore.rrule(::typeof(_audit_warn_sq), x)
    (_audit_warn_sq(x), dy -> (NoTangent(), 2x * dy))
end
ChainRulesCore.frule((_, dx), ::typeof(_audit_warn_sq), x) = (_audit_warn_sq(x), 2x * dx)
_audit_warn_imp(x) = x^2
function ChainRulesCore.rrule(::typeof(_audit_warn_imp), x)
    (_audit_warn_imp(x), dy -> (NoTangent(), 2x * dy))
end
SIRGrad.@import_chainrule _audit_warn_imp(::Float64)

@testset "Warning for a rule of ChainRules" begin
    x = [3.0, 1.0]
    f = x -> _audit_warn_sq(x[1]) + x[2]
    @test_logs (:warn, r"@ignore_rules .*_audit_warn_sq\(::Float64\)") DI.gradient(
        f, AutoSIRGrad(), x)
    @test_logs (:warn, r"`frule` of `.*_audit_warn_sq") DI.gradient(
        f, AutoSIRGradForward(), x)
    g = x -> _audit_warn_sq(x[1]) * x[2]
    @test_logs DI.gradient(g, AutoSIRGrad(chainrules_warn = false), x)
    @test_logs DI.gradient(x -> _audit_warn_imp(x[1]), AutoSIRGrad(), x)
end

# Forward mode: a reduction with `dims` and an `init` of the type of the numbers (NNlib for `softmax`), or with an
# operator of `FastMath`
@testset "Reduction with dims and init in forward mode" begin
    x = collect(range(-1.3, 1.7; length = 12))
    fs = [x -> sum(maximum(reshape(x, 3, 4); dims = 1, init = -Inf) .^ 2),
        x -> sum(Base.FastMath.@fastmath maximum(reshape(x, 3, 4); dims = 2)),
        x -> sum(sum(reshape(x, 3, 4) .^ 2; dims = 1, init = 0.0))]
    for f in fs, b in (AutoSIRGradForward(), AutoSIRGradForward(chunksize = 3))
        @test DI.gradient(f, b, x) ≈ grad(central_fdm(5, 1), f, x)[1]
    end
end

struct MixedConstructor{T}
    u::Vector{T}
    scale::T
end

@inline MixedConstructor(u::Vector{T}, scale::T, ::Val{true}) where {T} = MixedConstructor{T}(
    u, scale)
@noinline MixedConstructor(u::Vector{T}, scale::T, ::Val{false}) where {T} = MixedConstructor{T}(
    u, scale)

struct ConstructorWrapper{T}
    inner::MixedConstructor{T}
end

const constructor_pullbacks = Ref(0)
function ChainRulesCore.rrule(
        ::Type{MixedConstructor}, u::Vector{T}, scale::T, flag::Val) where {T}
    function pb(dy)
        constructor_pullbacks[] += 1
        d = ChainRulesCore.unthunk(dy)
        return (NoTangent(), d.u, d.scale, NoTangent())
    end
    return MixedConstructor(u, scale, flag), pb
end

function constructor_loss(u, flag)
    o = ConstructorWrapper(MixedConstructor(u, 2.0, flag))
    return sum(o.inner.u) * o.inner.scale
end

@testset "Constructor rrules with mixed results survive inlining" begin
    backend = AutoSIRGrad(chainrules_warn = false, enzyme_rules = false)
    for flag in (Val(true), Val(false))
        constructor_pullbacks[] = 0
        g = DI.gradient(constructor_loss, backend, ones(5), DI.Constant(flag))
        @test g == fill(2.0, 5)
        @test constructor_pullbacks[] == 1
    end
end

function _write_input(x, flag)
    b = MixedConstructor(x, 2.0, flag)
    x[1] = x[2]
    return sum(b.u) * b.scale
end
function _write_field(x, flag)
    b = MixedConstructor(x, 2.0, flag)
    b.u[1] = x[2]
    return sum(x) * b.scale
end
function _write_local(x, flag)
    u = copy(x)
    b = MixedConstructor(u, 2.0, flag)
    u[1] = u[2]
    return sum(b.u) * b.scale
end
function _write_before(x, flag)
    x[1] = x[2]
    b = MixedConstructor(x, 2.0, flag)
    return sum(b.u) * b.scale
end

@testset "Writes through either name of a constructor's shared storage" begin
    b = AutoSIRGrad(chainrules_warn = false, enzyme_rules = false)
    for flag in (Val(true), Val(false))
        for f in (_write_input, _write_field, _write_local, _write_before)
            constructor_pullbacks[] = 0
            @test DI.gradient(f, b, [1.0, 3.0], DI.Constant(flag)) == [0.0, 4.0]
            @test constructor_pullbacks[] == Int(f === _write_before)
        end
    end
end

# The same storage may pass through several rule boundaries before the write.
@noinline _wrapped(x) = MixedConstructor(x, 2.0, Val(true))
@noinline _relay(x) = _wrapped(x)
@noinline _unpacked(x) = _wrapped(x).u
_rewrap(b) = MixedConstructor{Float64}(b.u, b.scale)
_extract(b) = b.u

function ChainRulesCore.rrule(::typeof(_rewrap), b::MixedConstructor)
    function pb(d)
        constructor_pullbacks[] += 1
        return (NoTangent(), unthunk(d))
    end
    return _rewrap(b), pb
end
function ChainRulesCore.rrule(::typeof(_extract), b::MixedConstructor)
    function pb(d)
        constructor_pullbacks[] += 1
        return (NoTangent(), Tangent{typeof(b)}(; u = unthunk(d)))
    end
    return _extract(b), pb
end

@noinline _relay_rules(x) = _rewrap(MixedConstructor(x, 2.0, Val(true)))
@testset "Shared storage across calls and successive rules" begin
    paths = (_unpacked, x -> _relay(x).u, x -> _relay_rules(x).u,
        x -> _rewrap(MixedConstructor(x, 2.0, Val(true))).u,
        x -> _extract(MixedConstructor{Float64}(x, 2.0)),
        x -> _extract(MixedConstructor(x, 2.0, Val(true))))
    for path in paths
        constructor_pullbacks[] = 0
        @test DI.gradient(x -> sum(path(x)), _AUDIT_R, [1.0, 3.0]) == [1.0, 1.0]
        @test constructor_pullbacks[] > 0
        for through_result in (false, true)
            function loss(x)
                u = copy(x)
                y = path(u)
                dest = through_result ? y : u
                dest[1] = 2 * x[2]
                return sum(y) + 3 * sum(u)
            end
            @test DI.gradient(loss, _AUDIT_R, [1.0, 3.0]) == [0.0, 12.0]
        end
    end
end

# A pullback may give back the same mixed cotangent it received, or
# represent the same fields in the primal type.
_copy_fields(b) = MixedConstructor{Float64}(copy(b.u), b.scale)
function ChainRulesCore.rrule(::typeof(_copy_fields), b::MixedConstructor)
    function pb(d)
        constructor_pullbacks[] += 1
        t = unthunk(d)
        return (NoTangent(), MixedConstructor{Float64}(t.u, t.scale))
    end
    return _copy_fields(b), pb
end
@testset "Mixed pullbacks preserve both parts of the cotangent" begin
    for f in (_rewrap, _copy_fields)
        function mixed_loss(x)
            b = f(MixedConstructor(x, x[1], Val(true)))
            return sum(b.u) * b.scale
        end
        constructor_pullbacks[] = 0
        @test DI.gradient(mixed_loss, _AUDIT_R, [2.0, 3.0]) == [7.0, 2.0]
        @test constructor_pullbacks[] == 2
    end
end

@testset "Two rules using the same input" begin
    function siblings(x)
        u = copy(x)
        b = _rewrap(MixedConstructor(u, 2.0, Val(true)))
        a = MixedConstructor(u, 2.0, Val(true))
        a.u[1] = x[2]
        return sum(abs2, b.u) + sum(abs2, u)
    end
    @test DI.gradient(siblings, _AUDIT_R, [1.0, 3.0]) == [0.0, 24.0]
end

struct _SharedFields
    data::Vector{Float64}
    index::Base.RefValue{Int}
end
struct _SharedResult
    fields::_SharedFields
    scale::Float64
end
_shared_result(x) = _SharedResult(_SharedFields(x, Ref(0)), 2.0)
function ChainRulesCore.rrule(::typeof(_shared_result), x)
    function pb(d)
        constructor_pullbacks[] += 1
        return (NoTangent(), unthunk(d).fields.data)
    end
    return _shared_result(x), pb
end
function _write_index(x)
    b = _shared_result(x)
    b.fields.index[] = 1
    return sum(b.fields.data) * b.scale
end
function _write_nested(x)
    b = _shared_result(x)
    b.fields.data[1] = x[2]
    return sum(x) * b.scale
end

@testset "Shared data and a private cache in the same field" begin
    constructor_pullbacks[] = 0
    @test DI.gradient(_write_index, _AUDIT_R, [1.0, 3.0]) == [2.0, 2.0]
    @test constructor_pullbacks[] == 1
    constructor_pullbacks[] = 0
    @test DI.gradient(_write_nested, _AUDIT_R, [1.0, 3.0]) == [0.0, 4.0]
    @test constructor_pullbacks[] == 0
end

struct _RuleProperties
    flag::Bool
    weight::Float64
end
_rule_weight(p::_RuleProperties) = p.weight
function ChainRulesCore.rrule(::typeof(_rule_weight), p::_RuleProperties)
    return _rule_weight(p), dy -> (NoTangent(), _RuleProperties(false, dy))
end

@testset "Primal-shaped rule result with inactive fields" begin
    loss(x) = _rule_weight(_RuleProperties(true, x[1])) * x[2]
    @test DI.gradient(loss, _AUDIT_R, [2.0, 3.0]) == [3.0, 2.0]
    C = @NamedTuple{cache::@NamedTuple{data::Nothing}, weight::Float64}
    @test SIRGrad._to_cotangent(C, (nothing, 2.0)) ===
          (cache = (data = nothing,), weight = 2.0)
end

const _cache_calls = Ref(0)
struct _CachedInput{C}
    u::Vector{Float64}
    cache::C
end
_rule_pair(u, t) = (u, t)
function ChainRulesCore.rrule(::typeof(_rule_pair), u, t)
    return _rule_pair(u, t), dy -> (NoTangent(), dy[1], dy[2])
end
function _cached_sum(d::_CachedInput)
    d.cache.index[] = 42
    return 2sum(d.u)
end
function ChainRulesCore.rrule(::typeof(_cached_sum), d::_CachedInput)
    function pb(dy)
        _cache_calls[] += 1
        return (NoTangent(), Tangent{typeof(d)}(; u = fill(2dy, length(d.u))))
    end
    return _cached_sum(d), pb
end
function _cached_loss(u, t)
    v, grid = _rule_pair(u, t)
    return _cached_sum(_CachedInput(v, (grid = grid, index = Ref(0))))
end

function _store_sum(x, buffer)
    buffer[1] = 3.0
    return sum(x)
end
function ChainRulesCore.rrule(::typeof(_store_sum), x, buffer)
    function pb(dy)
        _cache_calls[] += 1
        return (NoTangent(), fill(dy, length(x)), ZeroTangent())
    end
    return _store_sum(x, buffer), pb
end
_store_loss(x, buffer) = dot(x, buffer) + _store_sum(x, buffer)
_active_store_loss(x) = _store_sum(x, x) + sum(x)
function _active_write(x, buffer)
    buffer[1] = x[1]
    return sum(x)
end
function ChainRulesCore.rrule(::typeof(_active_write), x, buffer)
    return _active_write(x, buffer), dy -> (NoTangent(), fill(dy, length(x)), ZeroTangent())
end
_lost_write(x, buffer) = _active_write(x, buffer) + buffer[1]

@testset "ChainRules writes respect the activity of the destination" begin
    x = [1.0, 2.0]
    for enabled in (true, false)
        b = AutoSIRGrad(chainrules_fallback = enabled, enzyme_rules = false,
            chainrules_warn = false)
        _cache_calls[] = 0
        @test DI.gradient(_cached_loss, b, x, DI.Constant([0.0, 1.0])) == [2.0, 2.0]
        @test _cache_calls[] == Int(enabled)
        _cache_calls[] = 0
        @test DI.gradient(_store_loss, b, x, DI.Constant([5.0, 6.0])) == [6.0, 7.0]
        @test _cache_calls[] == Int(enabled)
        _cache_calls[] = 0
        @test DI.gradient(_active_store_loss, b, copy(x)) == [0.0, 2.0]
        @test _cache_calls[] == 0
        @test_throws ArgumentError DI.gradient(_lost_write, b, x, DI.Constant(zeros(2)))
    end
end

@testset "Structured constructors preserve backing storage" begin
    A = [1.0 2.0; 3.0 4.0]
    for W in (UpperTriangular, LowerTriangular, UnitUpperTriangular,
        UnitLowerTriangular, Symmetric, Hermitian)
        f = x -> sum(abs2, parent(Base.@noinline W(x)))
        @test DI.gradient(f, _AUDIT_R, A) == 2A
        @test DI.gradient(f, _AUDIT_F, A) == 2A
    end
end

# A rule that receives a broadcast whose function holds a number
struct _Scaled{T} <: Function
    s::T
end
(f::_Scaled)(t, u) = f.s * t * u
_reduced(bc) = sum(copy(bc))
const _ReducedArgs = Tuple{Base.Broadcast.Broadcasted}
SIRGrad.is_opaque(::typeof(_reduced), ::Type{<:_ReducedArgs}) = true
function SIRGrad.augmented_rule(
        ::SIRGrad.ReverseConfig, ::typeof(_reduced), (bc,)::_ReducedArgs, ::Tuple)
    (
        _reduced(bc), nothing, nothing)
end
function SIRGrad.reverse_rule(
        ::SIRGrad.ReverseConfig, ::typeof(_reduced), dy, kept, (bc,)::_ReducedArgs, (dbc,)::Tuple)
    (a, b), (da, db) = bc.args, dbc.args
    da .+= dy * bc.f.s .* b
    db .+= dy * bc.f.s .* a
    df = typeof(bc.f)(dy * sum(a .* b))
    return ((style = nothing, f = df, args = (nothing, nothing), axes = nothing),)
end
@testset "The numbers that a broadcast holds" begin
    x = [0.4, 1.2, 0.7]
    f(x) = _reduced(Base.broadcasted(_Scaled(sum(x)), x, x))
    @test DI.gradient(f, _AUDIT_R, x) ≈ sum(abs2, x) .+ 2sum(x) .* x
end

end # module
