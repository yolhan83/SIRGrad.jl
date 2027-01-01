#=============================================================================
 Linear systems on a device

 A device solves them with a library of its own, whose code cannot be differentiated. The rule of ChainRules.jl for `A \ B` fails there,
 without SIRGrad too: it divides on the right (`/`), which these libraries do not do (`rulesets/Base/arraymath.jl`, in ChainRules 1.74.17).
=============================================================================#

const _DeviceNumber = Union{Base.IEEEFloat,Complex{<:Base.IEEEFloat}}
const _DeviceMatrix = AbstractGPUArray{<:_DeviceNumber,2}
const _DeviceSystem = Tuple{
    Union{_DeviceMatrix,Adjoint{<:Any,<:_DeviceMatrix},Transpose{<:Any,<:_DeviceMatrix}},
    AbstractGPUArray{<:_DeviceNumber}}

keep(::ReverseConfig, ::typeof(\), X, ::_DeviceSystem) = X
# With `X = A⁺ B`, the cotangent of `B` is `Y = A⁺ᴴ dX` and that of `A` is `-Y Xᴴ`. When `A` is not square, `A` also
# acts through the residual `B - A X` (more rows than columns) or through the part of `dX` outside of the image of
# `Aᴴ` (more columns), as in `_solve_matrix_rev!` on the CPU. `\` applies `A⁺` and `A⁺ᴴ`.
function reverse_rule(
        ::ReverseConfig, ::typeof(\), dX, X, (A, B)::_DeviceSystem, (dA, dB)::Tuple)
    dA === nothing && dB === nothing && return (nothing, nothing)
    Y = adjoint(A) \ dX
    m, n = size(A)
    if m > n
        _check_full_rank(adjoint(A), Y, dX)
        dA === nothing || _add_outer!(dA, B .- A * X, A \ Y)
    elseif m < n
        _check_full_rank(A, X, B)
        dA === nothing || _add_outer!(dA, adjoint(A) \ X, dX .- adjoint(A) * Y)
    end
    dB === nothing || (dB .+= Y)
    dA === nothing || _add_outer!(dA, Y, X, -one(eltype(dA)))
    return (nothing, nothing)
end

# dA += α U Vᴴ
_as_columns(U::AbstractVector) = reshape(U, :, 1)
_as_columns(U::AbstractMatrix) = U
function _add_outer!(dA::AbstractGPUArray, U, V, α = one(eltype(dA)))
    LinearAlgebra.mul!(
        dA, _as_columns(U), adjoint(_as_columns(V)), α, one(eltype(dA)))
    return nothing
end
# The shadow of `Pᴴ` and that of `Pᵀ` are wrappers of that of `P`
_add_outer!(dA::Adjoint, U, V, α = one(eltype(dA))) = _add_outer!(
    parent(dA), V, U, conj(α))
function _add_outer!(dA::Transpose, U, V, α = one(eltype(dA)))
    _add_outer!(
        parent(dA), conj(V), conj(U), α)
end
# A wide matrix has full rank only if `W Z = C` has a solution for any `C`. The derivative of `A \ B` does not exist
# otherwise, and the CPU rule throws the same error.
function _check_full_rank(W, Z, C)
    r = LinearAlgebra.norm(W * Z .- C)
    scale = LinearAlgebra.norm(W) * LinearAlgebra.norm(Z) + LinearAlgebra.norm(C)
    r <= sqrt(eps(typeof(r))) * scale || _throw_rank_deficient()
    return nothing
end
