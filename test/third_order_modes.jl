# Third-order derivatives: all 8 mode combinations (FFF..RRR).
module ThirdOrderModesTests
include("helpers/second_order.jl")

const _ORD3_F = x -> x[1]^4 + x[2]^4
const _ORD3_X = [3.0, 2.0]
const _ORD3_P1_F = DI.prepare_gradient(_ORD3_F, F, _ORD3_X)
const _ORD3_P1_R = DI.prepare_gradient(_ORD3_F, R, _ORD3_X)
_ord3_g1_f(x) = sum(DI.gradient(_ORD3_F, _ORD3_P1_F, F, x))
_ord3_g1_r(x) = sum(DI.gradient(_ORD3_F, _ORD3_P1_R, R, x))
const _ORD3_P2_FF = DI.prepare_gradient(_ord3_g1_f, F, _ORD3_X)
const _ORD3_P2_FR = DI.prepare_gradient(_ord3_g1_r, F, _ORD3_X)
const _ORD3_P2_RF = DI.prepare_gradient(_ord3_g1_f, R, _ORD3_X)
const _ORD3_P2_RR = DI.prepare_gradient(_ord3_g1_r, R, _ORD3_X)
_ord3_g2_ff(x) = sum(DI.gradient(_ord3_g1_f, _ORD3_P2_FF, F, x))
_ord3_g2_fr(x) = sum(DI.gradient(_ord3_g1_r, _ORD3_P2_FR, F, x))
_ord3_g2_rf(x) = sum(DI.gradient(_ord3_g1_f, _ORD3_P2_RF, R, x))
_ord3_g2_rr(x) = sum(DI.gradient(_ord3_g1_r, _ORD3_P2_RR, R, x))

@testset "Third order: all 8 mode combinations" begin
    for (name, g2, b3) in (
        ("FFF", _ord3_g2_ff, F), ("FFR", _ord3_g2_fr, F),
        ("FRF", _ord3_g2_rf, F), ("FRR", _ord3_g2_rr, F),
        ("RFF", _ord3_g2_ff, R), ("RFR", _ord3_g2_fr, R),
        ("RRF", _ord3_g2_rf, R), ("RRR", _ord3_g2_rr, R))
        @testset "$name" begin
            @test DI.gradient(g2, b3, _ORD3_X) ≈ [72.0, 48.0]
        end
    end
end

# A fourth order differentiates twice the code that reads the tape
_ord4_g3(x) = sum(DI.gradient(_ord3_g2_fr, F, x))
@testset "Fourth order: forward over forward over forward over reverse" begin
    @test DI.gradient(_ord4_g3, F, _ORD3_X) ≈ [24.0, 24.0]
end

_nested(g, p, b) = x -> DI.derivative(g, p, b, x)
function _exp_derivative(modes)
    g = exp
    for c in reverse(modes[2:end])
        b = c == 'F' ? F : R
        g = _nested(g, DI.prepare_derivative(g, b, 0.7), b)
    end
    return DI.derivative(g, modes[1] == 'F' ? F : R, 0.7)
end
# Where forward mode runs around reverse over reverse, the tapes of the inner derivative are in a record: taken for a
# constant, it gives zero without an error
@testset "Fourth order around reverse mode: $modes" for modes in (
    "FFRR", "FRRR", "FRFR", "RFFR", "RRFF")
    @test _exp_derivative(modes) ≈ exp(0.7)
end

@testset "A record on a tape keeps its derivative at every order" begin
    plan = DI.prepare_derivative(exp, R, 0.7).adprep.plan
    function cube(x)
        tape = SIRGrad.Stack{SIRGrad._OpaqueRecord}()
        record = SIRGrad.CalledRecord((), ((x,),), ((nothing,),), (x^3,))
        SIRGrad.push_tape!(tape, SIRGrad._new_record(plan, record))
        return (SIRGrad._called_record(SIRGrad.pop_tape!(tape))::typeof(record)).ys[1]
    end
    first_order(x) = DI.derivative(cube, F, x)
    second_order(x) = DI.derivative(first_order, F, x)
    @test first_order(0.7) ≈ 3 * 0.7^2
    @test second_order(0.7) ≈ 6 * 0.7
    @test DI.derivative(second_order, F, 0.7) ≈ 6
end

@testset "Types without a fixed cotangent" begin
    # The number of fields is only known when the program runs
    @test SIRGrad.cotangent_type(Tuple{Vararg{Float64}}) === Any
    @test SIRGrad.cotangent_type(Tuple{Float64,Tuple}) === Tuple{Float64,Any}
    @test SIRGrad.is_inactive_type(SIRGrad.TypeRef)
end

struct _Node{T}
    left::T
    right::T
end
_nodes(leaf, depth) = foldl((x, _) -> _Node(x, x), 1:depth; init = leaf)
_pairs(leaf, depth) = foldl((x, _) -> (x, x), 1:depth; init = leaf)
_code_size(x) = x isa Expr ? 1 + sum(_code_size, x.args; init = 0) : 0
# The number of parts doubles at each level of these types
@testset "The code of a zero does not grow with the depth of a type" begin
    size_of(part, x) = _code_size(part(
        :(f(x)), SIRGrad.TypeRef(typeof(x)), Ref(SIRGrad._MAX_WRITTEN_PARTS)))
    for (part, nested) in (
        (SIRGrad._zero_shared_part, _nodes), (SIRGrad._zero_component_part, _pairs))
        @test size_of(part, nested(1.0, 12)) == size_of(part, nested(1.0, 8))
        @test size_of(part, nested(nothing, 12)) == size_of(part, nested(nothing, 1))
    end
    v = [1.0, 2.0]
    z = SIRGrad.zero_tangent((v, _nodes(v, 9), _nodes(nothing, 9)))
    @test z[1] == [0.0, 0.0] && v == [1.0, 2.0]
    # What the value shares, its zero shares too, also beyond the parts that are written
    leaves(x) = x isa _Node ? vcat(leaves(x.left), leaves(x.right)) : Any[x]
    @test all(x -> x === z[1], leaves(z[2]))
    @test z[3] === _nodes(nothing, 9)
end
end # module
