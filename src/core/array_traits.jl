#=============================================================================
 Array storage and structure traits (single source of truth for CPU vs GPU)

 `AbstractGPUArray <: DenseArray <: StridedArray` in GPUArraysCore.jl, so a
 `StridedArray` signature alone cannot separate CPU strided arrays from GPU
 arrays. `StorageKind` resolves this statically at compile time via Holy traits
 (runtime) and matching type-closed `TypeRef` predicates (compiler / JET).
=============================================================================#

"""
    StorageKind

Compile-time trait describing where an array's elements live and what access
patterns are valid:
- [`HostStrided`](@ref): 1-based CPU strided memory (BLAS/LAPACK and `@simd` loops safe).
- [`HostArray`](@ref): generic CPU `AbstractArray` (scalar indexing safe, arbitrary axes).
- [`DeviceArray`](@ref): GPU/accelerator array or wrapper (zero scalar indexing, zero CPU LAPACK).
- [`ValueArray`](@ref): immutable `isbits` array without backing memory (e.g. `SVector`, `AbstractRange`).
"""
abstract type StorageKind end
struct HostStrided <: StorageKind end
struct HostArray <: StorageKind end
struct DeviceArray <: StorageKind end
struct ValueArray <: StorageKind end

"""
    StructureKind

Compile-time trait orthogonal to [`StorageKind`](@ref), separating full dense/general
storage ([`FullStructure`](@ref)) from partial-storage matrices ([`PartialStructure`](@ref):
`Diagonal`, `Symmetric`, `Hermitian`, triangular, banded, sparse) whose shadows hold
structural cotangents while rules produce natural cotangents.
"""
abstract type StructureKind end
struct FullStructure <: StructureKind end
struct PartialStructure <: StructureKind end

const _StridedSubIndex = Tuple{Vararg{Union{
    Integer,Base.Slice{Base.OneTo{Int}},Base.OneTo{Int},UnitRange{Int},StepRange{Int,Int}}}}

@inline _downgrade_strided(::HostStrided) = HostArray()
@inline _downgrade_strided(k::StorageKind) = k

"""
    storage_kind(x) -> StorageKind
    storage_kind(::Type{T}) -> StorageKind

Return the [`StorageKind`](@ref) of array (or factorization) `x` or type `T`.
Fully constant-folded at compile time.
"""
@inline storage_kind(x) = storage_kind(typeof(x))
@inline storage_kind(::Type{<:Array}) = HostStrided()
@inline storage_kind(::Type{<:AbstractGPUArray}) = DeviceArray()
# Kernel arrays run inside device kernels where scalar element loads/stores are valid
# and CPU BLAS/LAPACK is not.
@inline storage_kind(::Type{<:Union{KernelArray,KernelSlice}}) = HostArray()
@inline storage_kind(::Type{<:AbstractRange}) = ValueArray()

@inline function storage_kind(::Type{<:SubArray{T,N,P,I}}) where {T,N,P,I}
    k = storage_kind(P)
    return I <: _StridedSubIndex ? k : _downgrade_strided(k)
end
@inline storage_kind(::Type{<:Base.ReshapedArray{T,N,P}}) where {T,N,P} = storage_kind(P)
@inline storage_kind(::Type{<:Base.ReinterpretArray{T,N,S,P}}) where {T,N,S,P} = storage_kind(
    P)
@inline storage_kind(::Type{<:LinearAlgebra.Transpose{T,P}}) where {T,P} = storage_kind(P)
@inline storage_kind(::Type{<:LinearAlgebra.Adjoint{T,P}}) where {T,P} = storage_kind(P)
@inline storage_kind(
::Type{<:PermutedDimsArray{T,N,perm,iperm,P}}) where {T,N,perm,iperm,P} = _downgrade_strided(
    storage_kind(P))
@inline storage_kind(::Type{<:Diagonal{T,P}}) where {T,P} = _downgrade_strided(storage_kind(
    P))
@inline storage_kind(::Type{<:Symmetric{T,P}}) where {T,P} = _downgrade_strided(storage_kind(
    P))
@inline storage_kind(::Type{<:Hermitian{T,P}}) where {T,P} = _downgrade_strided(storage_kind(
    P))
for W in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
    @eval @inline storage_kind(::Type{<:$W{T,P}}) where {T,P} = _downgrade_strided(
        storage_kind(P))
end
@inline storage_kind(::Type{<:SymTridiagonal{T,P}}) where {T,P} = _downgrade_strided(
    storage_kind(P))
@inline storage_kind(::Type{<:Tridiagonal{T,P}}) where {T,P} = _downgrade_strided(
    storage_kind(P))
@inline storage_kind(::Type{<:Bidiagonal{T,P}}) where {T,P} = _downgrade_strided(
    storage_kind(P))
@inline storage_kind(::Type{<:LinearAlgebra.LU{T,P}}) where {T,P} = storage_kind(P)
@inline storage_kind(::Type{<:LinearAlgebra.Cholesky{T,P}}) where {T,P} = storage_kind(P)
@inline storage_kind(::Type{<:LinearAlgebra.CholeskyPivoted{T,P}}) where {T,P} = storage_kind(
    P)
@inline storage_kind(::Type{<:LinearAlgebra.QR{T,P}}) where {T,P} = storage_kind(P)
@inline storage_kind(::Type{<:LinearAlgebra.QRCompactWY{T,P}}) where {T,P} = storage_kind(P)
@inline storage_kind(::Type{<:LinearAlgebra.QRPivoted{T,P}}) where {T,P} = storage_kind(P)
@inline storage_kind(
::Type{<:LinearAlgebra.AdjointFactorization{T,F}}) where {T,F} = storage_kind(F)
@inline storage_kind(
::Type{<:LinearAlgebra.TransposeFactorization{T,F}}) where {T,F} = storage_kind(F)

# Pure recursive helper called from `@generated _fallback_array_storage_kind` so nested
# custom wrappers never recurse through `storage_kind` across generator world-age boundaries.
function _is_device_array_fallback(@nospecialize(T))::Bool
    T isa Type || return false
    T === Union{} && return false
    if T isa Union
        return _is_device_array_fallback(T.a) || _is_device_array_fallback(T.b)
    end
    U = Base.unwrap_unionall(T)
    U isa DataType || return false
    U <: AbstractGPUArray && return true
    U <: Array && return false
    U <: AnyGPUArray && return true
    if U <: AbstractArray
        E = _eltype(U)
        for p in U.parameters
            p isa Type && p !== E && _is_device_array_fallback(p) && return true
        end
    elseif U <: LinearAlgebra.Factorization
        for p in U.parameters
            p isa Type && _is_device_array_fallback(p) && return true
        end
    end
    return false
end

@inline @generated function _fallback_array_storage_kind(::Type{T}) where {T<:AbstractArray}
    _is_value_array(T) && !_wraps_memory(T) && return :(ValueArray())
    _is_device_array_fallback(T) && return :(DeviceArray())
    return :(HostArray())
end
@inline storage_kind(::Type{T}) where {T<:AbstractArray} = _fallback_array_storage_kind(T)
@inline storage_kind(::Type) = ValueArray()

@inline _storage_rank(::ValueArray) = 0
@inline _storage_rank(::HostStrided) = 1
@inline _storage_rank(::HostArray) = 2
@inline _storage_rank(::DeviceArray) = 3
@inline combine_storage(a::StorageKind) = a
@inline combine_storage(a::StorageKind, b::StorageKind) = _storage_rank(a) >=
                                                          _storage_rank(b) ? a : b
@inline combine_storage(
a::StorageKind, b::StorageKind, c::StorageKind, rest::StorageKind...) = combine_storage(
    combine_storage(a, b), c, rest...)

@inline is_device_array(x)::Bool = storage_kind(typeof(x)) isa DeviceArray
@inline is_host_strided(x)::Bool = storage_kind(typeof(x)) isa HostStrided
@inline is_gpu_array(x)::Bool = is_device_array(x)

#=============================================================================
 Compile-time TypeRef predicates (type-closed, zero dynamic dispatch for JET)
=============================================================================#

"""
    is_device_array_type(T::TypeRef)::Bool

Compile-time predicate returning `true` when `T` itself is a GPU/device array
(or wrapper/factorization backed by one), excluding non-array containers such as
`Tuple`, `NamedTuple`, `Ref`, or `Broadcasted`.
"""
function is_device_array_type(T::TypeRef)::Bool
    T.type isa Type || return false
    T.type === Union{} && return false
    if T.type isa Union
        return is_device_array_type(TypeRef(T.type.a)) ||
               is_device_array_type(TypeRef(T.type.b))
    end
    U = TypeRef(Base.unwrap_unionall(T.type))
    U.type isa DataType || return false
    U.type <: AbstractGPUArray && return true
    U.type <: Array && return false
    U.type <: AnyGPUArray && return true
    if U.type <: AbstractArray
        E = TypeRef(_eltype(U.type))
        for p in _type_params(U)
            p.type === E.type && continue
            is_device_array_type(p) && return true
        end
        return false
    end
    if U.type <: LinearAlgebra.Factorization
        for p in _type_params(U)
            is_device_array_type(p) && return true
        end
    end
    return false
end

"""
    has_device_type(T::TypeRef)::Bool

Compile-time predicate returning `true` if `T` is a GPU/device array (see
[`is_device_array_type`](@ref)) or a `Broadcasted` / `Ref` / `Tuple` / `NamedTuple` /
`Union` containing one.
"""
function has_device_type(T::TypeRef)::Bool
    T.type isa Type || return false
    T.type === Union{} && return false
    if T.type isa Union
        return has_device_type(TypeRef(T.type.a)) || has_device_type(TypeRef(T.type.b))
    end
    is_device_array_type(T) && return true
    U = TypeRef(Base.unwrap_unionall(T.type))
    U.type isa DataType || return false
    if U.type <: Union{Base.Broadcast.Broadcasted,Ref,Tuple,NamedTuple}
        for p in _type_params(U)
            has_device_type(p) && return true
        end
    end
    return false
end

"""
    is_gpu_array_type(T::TypeRef)::Bool

Alias for [`has_device_type`](@ref).
"""
@inline is_gpu_array_type(T::TypeRef)::Bool = has_device_type(T)

function _is_kernel_array_type(T::TypeRef)::Bool
    T.type isa Type || return false
    T.type === Union{} && return false
    if T.type isa Union
        return _is_kernel_array_type(TypeRef(T.type.a)) ||
               _is_kernel_array_type(TypeRef(T.type.b))
    end
    U = TypeRef(Base.unwrap_unionall(T.type))
    U.type isa DataType || return false
    U.type <: Union{KernelArray,KernelSlice} && return true
    U.type <: Array && return false
    if U.type <: AbstractArray
        E = TypeRef(_eltype(U.type))
        for p in _type_params(U)
            p.type === E.type && continue
            _is_kernel_array_type(p) && return true
        end
    end
    return false
end

"""
    is_host_strided_type(T::TypeRef)::Bool

Compile-time predicate returning `true` when `T` is a CPU `StridedArray` (or an
`Adjoint`/`Transpose` of one) guaranteed not to be a GPU array or `KernelArray`.
Safe for CPU BLAS/LAPACK rules and `@simd` 1-based loops.
"""
function is_host_strided_type(T::TypeRef)::Bool
    T.type isa Type || return false
    T.type === Union{} && return false
    U = TypeRef(Base.unwrap_unionall(T.type))
    U.type isa DataType || return false
    has_device_type(U) && return false
    _is_kernel_array_type(U) && return false
    if U.type <: StridedArray
        return true
    elseif U.type <: Union{LinearAlgebra.Adjoint,LinearAlgebra.Transpose}
        params = _type_params(U)
        return length(params) >= 2 && is_host_strided_type(params[2])
    end
    return false
end

"""
    has_host_strided_parent(T::TypeRef)::Bool

Return `true` when `T` is a CPU strided array, or a `Symmetric`/`Hermitian`/
`AbstractTriangular`/`Factorization` backed by a CPU strided array (never GPU).
"""
function has_host_strided_parent(T::TypeRef)::Bool
    T.type isa Type || return false
    T.type === Union{} && return false
    U = TypeRef(Base.unwrap_unionall(T.type))
    U.type isa DataType || return false
    has_device_type(U) && return false
    _is_kernel_array_type(U) && return false
    if U.type <: StridedArray
        return true
    elseif U.type <: Union{LinearAlgebra.Adjoint,LinearAlgebra.Transpose,
        Symmetric,Hermitian,LinearAlgebra.AbstractTriangular,
        LinearAlgebra.LU,LinearAlgebra.Cholesky,LinearAlgebra.CholeskyPivoted,
        LinearAlgebra.QR,LinearAlgebra.QRCompactWY,LinearAlgebra.QRPivoted,
        LinearAlgebra.AdjointFactorization,LinearAlgebra.TransposeFactorization}
        params = _type_params(U)
        return length(params) >= 2 && has_host_strided_parent(params[2])
    end
    return false
end
