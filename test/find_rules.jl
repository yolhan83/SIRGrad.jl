# `find_rules`: the rules of a call, and those that a derivative takes
using Test
using SIRGrad
using ChainRulesCore
using LinearAlgebra
import EnzymeCore
import EnzymeCore.EnzymeRules
import DifferentiationInterface as DI

_fr_chain(x::Float64) = x^3
function ChainRulesCore.rrule(::typeof(_fr_chain), x::Float64)
    return _fr_chain(x), d -> (NoTangent(), 3d * x^2)
end
_fr_both(x::Float64) = x^3
ChainRulesCore.rrule(::typeof(_fr_both), x::Float64) = (x^3, d -> (NoTangent(), 3d * x^2))
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_fr_both)}, ::Type, x::EnzymeCore.Annotation{Float64})
    y = EnzymeRules.needs_primal(config) ? _fr_both(x.val) : nothing
    return EnzymeRules.AugmentedReturn(y, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_fr_both)}, d::EnzymeCore.Active, tape,
        x::EnzymeCore.Annotation{Float64})
    return (3d.val * x.val^2,)
end
# A wrong rule for a function that has one in SIRGrad, on a type of this file
struct _FrVector <: AbstractVector{Float64}
    v::Vector{Float64}
end
Base.size(x::_FrVector) = size(x.v)
Base.getindex(x::_FrVector, i::Int) = x.v[i]
Base.setindex!(x::_FrVector, a, i::Int) = (x.v[i] = a)
# A structural tangent needs a rule that knows the fields of the read-only array.
struct _FrReadOnly <: AbstractVector{Float64}
    v::Vector{Float64}
end
Base.size(x::_FrReadOnly) = size(x.v)
Base.getindex(x::_FrReadOnly, i::Int) = x.v[i]
function EnzymeRules.forward(
        ::EnzymeRules.FwdConfig, ::EnzymeCore.Const{typeof(sum)}, ::Type,
        x::EnzymeCore.Annotation{_FrVector}; dims = :)
    error("the rule of EnzymeRules is used")
end
const _fr_reads = Ref(0)
function EnzymeRules.forward(
        ::EnzymeRules.FwdConfig, ::EnzymeCore.Const{typeof(sum)}, ::Type,
        x::EnzymeCore.Annotation{_FrReadOnly}; dims = :)
    _fr_reads[] += 1
    y = sum(x.val.v; dims)
    tangent(d) = sum(d.v; dims)
    return x isa EnzymeCore.BatchDuplicated ?
           EnzymeCore.BatchDuplicated(y, map(tangent, x.dval)) :
           EnzymeCore.Duplicated(y, tangent(x.dval))
end
_fr_imported(x::Float64) = _fr_both(x)
ChainRulesCore.rrule(::typeof(_fr_imported), x::Float64) = rrule(_fr_both, x)
SIRGrad.@import_chainrule _fr_imported(::Float64)
_fr_ignored(x::Float64) = x^2
ChainRulesCore.rrule(::typeof(_fr_ignored), x::Float64) = (x^2, d -> (NoTangent(), 2d * x))
SIRGrad.@ignore_rules _fr_ignored(::Float64)
_fr_forward(x::Float64) = x^2
ChainRulesCore.frule((_, d), ::typeof(_fr_forward), x::Float64) = (x^2, 2x * d)

@noinline _fr_inner(x) = _fr_chain(x[1]) + sum(abs2, x)
@noinline _fr_middle(x) = _fr_inner(x) * _fr_both(x[2])
_fr_outer(x) = _fr_middle(x) + sin(x[1]) + _fr_inner(2 .* x)
_fr_power(x, n) = n == 0 ? sum(x) : _fr_power(x .* x, n - 1)

_fr_sources(c) = [r.source for r in c.rules]
_fr_show(c) = sprint(show, MIME"text/plain"(), c)
function _fr_all(c, found = SIRGrad.CallRules[])
    push!(found, c)
    foreach(d -> _fr_all(d, found), c.calls)
    return found
end

@testset "The rules of a call" begin
    forward = AutoSIRGradForward()
    for (f, backend, sources) in (
        (_fr_chain, AutoSIRGrad(), [:ChainRules]), (_fr_chain, forward, [:code]),
        (_fr_forward, AutoSIRGrad(), [:code]), (_fr_forward, forward, [:ChainRules]),
        (_fr_both, AutoSIRGrad(), [:EnzymeRules, :ChainRules]),
        (_fr_both, AutoSIRGrad(enzyme_rules = false), [:ChainRules]),
        (_fr_both, AutoSIRGrad(chainrules_fallback = false), [:EnzymeRules]),
        (sin, AutoSIRGrad(chainrules_fallback = false), [:SIRGrad]),
        (sin, AutoSIRGradForward(chainrules_fallback = false), [:SIRGrad]),
        # A rule imported by its name is used all the same
        (_fr_imported, AutoSIRGrad(chainrules_fallback = false), [:ChainRules]),
        (_fr_imported, AutoSIRGrad(), [:ChainRules]),
        (_fr_ignored, AutoSIRGrad(), [:code, :ChainRules]),
        (_fr_power, AutoSIRGrad(), [:code]),
        (sin, AutoSIRGrad(), [:SIRGrad, :ChainRules]), (
            sin, forward, [:SIRGrad, :ChainRules]))
        args = f === _fr_power ? ([1.0], 2) : (0.5,)
        c = find_rules(f, args...; backend)
        @test _fr_sources(c) == sources
        @test [r.used for r in c.rules] == [true; falses(length(sources) - 1)]
        @test isempty(c.calls)
    end
    # The methods, to go to the rule
    chain, enzyme = find_rules(_fr_chain, 0.5).rules[1], find_rules(_fr_both, 0.5).rules[1]
    @test chain.method === which(rrule, (typeof(_fr_chain), Float64))
    @test enzyme.method.module === @__MODULE__
    @test find_rules(println, 0.5).rules[1].source === :inactive
    @test_throws MethodError find_rules(_fr_chain, "a")
    @test find_rules(sin, 0.5; backend = forward).mode === :forward
    @test occursin("1. EnzymeRules", _fr_show(find_rules(_fr_both, 0.5)))
    @test occursin("2. ChainRules", _fr_show(find_rules(_fr_both, 0.5)))
end

# SIRGrad replaces some calls by its own functions before it looks for a rule: both reports must agree. They do not for a function
# that Julia inlines and that has a rule of ChainRules, such as `sort`: the rule is only used when it is differentiated itself.
@testset "One call, and the same call in some code" begin
    A, v = [2.0 0.3; 0.4 1.7], [0.5, 0.7]
    for backend in (AutoSIRGrad(), AutoSIRGradForward()),
        (f, args...) in ((\, A, v), (*, A, A), (*, A, v), (sum, v), (sum, sin, v),
            (norm, v), (det, A), (inv, A), (maximum, v), (dot, v, v), (sin, 0.5),
            (_fr_both, 0.5), (_fr_ignored, 0.5))

        used = find_rules(f, args...; backend).rules[1].source
        c = find_rules((xs...) -> f(xs...), args...; backend, recursive = true,
            hide_sirgrad = false)
        # Not there: it was replaced, or inlined when it has no rule in this mode
        found = filter(d -> d.f === f, c.calls)
        @test used ===
              (isempty(found) ? (f in (_fr_ignored, _fr_both) ? :code : :SIRGrad) :
               found[1].rules[1].source)
    end
end

@testset "Only compatible SIRGrad rules take priority over EnzymeRules" begin
    x, backend = [1.0, 2.0], AutoSIRGradForward()
    for c in (find_rules(sum, _FrVector(x); backend),
        find_rules(Core.kwcall, (; dims = 1), sum, _FrVector(x); backend))
        @test _fr_sources(c)[1:2] == [:SIRGrad, :EnzymeRules]
    end
    @test DI.gradient(x -> 2sum(_FrVector(x)), backend, x) == [2, 2]
    @test DI.gradient(x -> 2sum(_FrVector(x); dims = 1)[1], backend, x) == [2, 2]
    for c in (find_rules(sum, _FrReadOnly(x); backend),
        find_rules(Core.kwcall, (; dims = 1), sum, _FrReadOnly(x); backend))
        @test _fr_sources(c)[1] == :EnzymeRules && !(:SIRGrad in _fr_sources(c))
    end
    for f in (x -> 2sum(_FrReadOnly(x)), x -> 2sum(_FrReadOnly(x); dims = 1)[1]),
        k in (1, 2)

        _fr_reads[] = 0
        @test DI.gradient(f, AutoSIRGradForward(; chunksize = k), x) == [2, 2]
        @test _fr_reads[] == 2 ÷ k
    end
    # The same abstract call site can receive a different array at run time.
    dynamic_sum(a) = sum(Any[a][1])::Float64
    _fr_reads[] = 0
    @test DI.gradient(dynamic_sum, backend, x) == [1, 1]
    @test _fr_reads[] == 0
    @test DI.gradient(dynamic_sum ∘ _FrReadOnly, backend, x) == [1, 1]
    @test _fr_reads[] == 1
end

@testset "The rules that a derivative takes" begin
    x = [0.5, 0.7]
    c = find_rules(_fr_outer, x; recursive = true)
    @test c.f === _fr_outer && _fr_sources(c) == [:code]
    middle = only(filter(d -> d.f === _fr_middle, c.calls))
    @test Set(d.f for d in middle.calls) == Set([_fr_inner, _fr_both])
    @test only(filter(d -> d.f === _fr_both, middle.calls)).rules[1].source === :EnzymeRules
    inner = only(filter(d -> d.f === _fr_inner, c.calls))
    @test inner.calls[1].f === _fr_chain && _fr_sources(inner.calls[1]) == [:ChainRules]
    # A plan is described once
    @test inner.calls === only(filter(d -> d.f === _fr_inner, middle.calls)).calls
    @test count("shown above", _fr_show(c)) == 1

    # A call is hidden when SIRGrad has the only rule: `sin` has another one
    own(d) = _fr_sources(d) == [:SIRGrad]
    whole = find_rules(_fr_outer, x; recursive = true, hide_sirgrad = false)
    @test !any(own, _fr_all(c)) && any(own, _fr_all(whole))
    @test any(d -> d.f === sin, c.calls)
    @test c.hidden == count(own, whole.calls) && whole.hidden == 0
    @test occursin("only a rule of SIRGrad", _fr_show(c))
    @test !occursin("only a rule of SIRGrad", _fr_show(whole))

    # The report does not depend on what was compiled before, nor changes the derivatives
    g = DI.gradient(_fr_outer, AutoSIRGrad(chainrules_warn = false), x)
    @test _fr_show(find_rules(_fr_outer, x; recursive = true)) == _fr_show(c)
    @test DI.gradient(_fr_outer, AutoSIRGrad(chainrules_warn = false), x) == g
    @test SIRGrad._RULE_NOTES[] === nothing

    # The lines are aligned, short enough for a terminal, and the same with and without colors
    c = find_rules(x -> sum(_fr_chain.(x .* 2)) + _fr_outer(x), x; recursive = true)
    text = _fr_show(c)
    tree = filter(l -> occursin("─ ", l), split(text, '\n'))
    @test length(tree) > 5
    @test allequal(textwidth(first(split(l, r"(?<=·) "))) for l in tree)
    @test all(l -> textwidth(l) <= 110, tree)
    @test !any(endswith(' '), split(text, '\n'))
    @test occursin("_fr_chain.(…)", text) && !occursin("Broadcasted{", text)
    colored = sprint(show, MIME"text/plain"(), c; context = :color => true)
    @test colored != text && replace(colored, r"\e\[[0-9;]*m" => "") == text

    # Forward mode, with a function that calls itself
    c = find_rules(_fr_power, x, 2; recursive = true, backend = AutoSIRGradForward())
    @test any(d -> d.f === _fr_power, c.calls)
    # A broadcast follows the rule of its function, and keywords are shown as such
    c = find_rules(x -> sum(_fr_chain.(x); dims = 1)[1], x; recursive = true)
    @test any(d -> d.f === _fr_chain && d.rules[1].source === :ChainRules, _fr_all(c))
    c = find_rules(Core.kwcall, (; dims = 1), sum, x)
    @test startswith(_fr_show(c), "sum(::Vector{Float64}; dims), reverse mode")
    @test last(_fr_sources(c)) === :ChainRules
    # What cannot be differentiated says so, as the derivative does
    @test_throws ArgumentError find_rules(_fr_power, x, 2; recursive = true)
    @test SIRGrad._RULE_NOTES[] === nothing
end

# Save only what has already been flushed, including on an unsuccessful compilation.
struct _FrTrace <: IO
    buffer::IOBuffer
    lines::Vector{String}
end
_FrTrace() = _FrTrace(IOBuffer(), String[])
Base.write(io::_FrTrace, b::UInt8) = write(io.buffer, b)
Base.unsafe_write(io::_FrTrace, p::Ptr{UInt8}, n::UInt) = Base.unsafe_write(io.buffer, p, n)
Base.flush(io::_FrTrace) = push!(io.lines, String(take!(io.buffer)))

@testset "Incremental rule trace" begin
    x = [0.5, 0.7]
    io = _FrTrace()
    plain = find_rules(_fr_outer, x; recursive = true, io)
    @test isempty(io.lines) && position(io.buffer) == 0
    traced = find_rules(_fr_outer, x; recursive = true, incremental = true, io)
    @test _fr_show(traced) == _fr_show(plain)
    @test startswith(first(io.lines), "→ _fr_outer(")
    @test startswith(last(io.lines), "← _fr_outer(")
    @test all(line -> count('\n', line) == 1 && endswith(line, '\n'), io.lines)
    @test any(startswith("  → _fr_middle("), io.lines)
    @test any(
        line -> occursin("✓ _fr_chain(", line) && occursin("ChainRules", line), io.lines)
    @test any(line -> occursin("↪ _fr_inner(", line), io.lines)

    io = _FrTrace()
    @test_throws ArgumentError find_rules(
        _fr_power, x, 2; recursive = true, incremental = true, io)
    @test startswith(first(io.lines), "→ _fr_power(")
    @test !any(startswith("← _fr_power("), io.lines)
    @test SIRGrad._RULE_NOTES[] === nothing && SIRGrad._RULE_IO[] === nothing

    io = _FrTrace()
    find_rules(_fr_power, x, 2; backend = AutoSIRGradForward(),
        recursive = true, incremental = true, io)
    @test startswith(first(io.lines), "→ _fr_power(")
    @test startswith(last(io.lines), "← _fr_power(")
    io = _FrTrace()
    find_rules(sin, 0.5; recursive = true, incremental = true, io)
    @test only(io.lines) == "✓ sin(::Float64)  SIRGrad\n"
end
