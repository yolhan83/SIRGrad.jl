module ArrayTraitsTests

using Test
using LinearAlgebra
using SparseArrays
using StaticArrays
using JLArrays
import GPUArrays
import DifferentiationInterface as DI
using SIRGrad

GPUArrays.allowscalar(false)

struct _OffsetVec{T,A<:AbstractVector{T}} <: AbstractVector{T}
    parent::A
    offset::Int
end
Base.size(a::_OffsetVec) = size(a.parent)
function Base.axes(a::_OffsetVec)
    ((firstindex(a.parent) + a.offset):(lastindex(a.parent) + a.offset),)
end
Base.getindex(a::_OffsetVec, i::Int) = a.parent[i - a.offset]
Base.setindex!(a::_OffsetVec, v, i::Int) = (a.parent[i - a.offset] = v; a)

# Custom wrapper whose first type parameter is the parent array, not eltype
struct _ParentFirstVec{A<:AbstractVector{Float32}} <: AbstractVector{Float32}
    parent::A
end
Base.size(a::_ParentFirstVec) = size(a.parent)
Base.getindex(a::_ParentFirstVec, i::Int) = a.parent[i]
Base.setindex!(a::_ParentFirstVec, v, i::Int) = (a.parent[i] = v; a)
Base.Array(a::_ParentFirstVec) = Array(a.parent)

# Custom array wrapper backed by a Factorization
struct _FactorView{F<:LinearAlgebra.Factorization{Float32}} <: AbstractMatrix{Float32}
    factor::F
end
Base.size(a::_FactorView) = size(a.factor)
Base.getindex(a::_FactorView, i::Int, j::Int) = a.factor[i, j]

const _REV = AutoSIRGrad(; chainrules_fallback = false, enzyme_rules = false)
const _FWD = AutoSIRGradForward(; chainrules_fallback = false, enzyme_rules = false)

@testset "Array traits: StorageKind, StructureKind, and TypeRef predicates" begin
    A_cpu = randn(Float32, 4, 4)
    v_cpu = randn(Float32, 4)
    A_gpu = JLArray(A_cpu)
    v_gpu = JLArray(v_cpu)
    # SPD matrix for Cholesky / logdet
    P_cpu = A_cpu' * A_cpu + 4.0f0 * I
    P_gpu = JLArray(P_cpu)

    # HostStrided: Array and strided 1-based CPU wrappers
    @test SIRGrad.storage_kind(A_cpu) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(view(A_cpu, 1:2, 2:4)) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(reshape(A_cpu, 16)) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(reinterpret(Float32, A_cpu)) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(transpose(A_cpu)) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(adjoint(A_cpu)) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(lu(A_cpu)) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(adjoint(lu(A_cpu))) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(transpose(lu(A_cpu))) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(cholesky(P_cpu)) === SIRGrad.HostStrided()
    @test SIRGrad.storage_kind(qr(A_cpu)) === SIRGrad.HostStrided()

    # Non-strided CPU wrappers downgrade HostStrided -> HostArray
    @test SIRGrad.storage_kind(view(A_cpu, [1, 3, 2], :)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(PermutedDimsArray(A_cpu, (2, 1))) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(Diagonal(v_cpu)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(Symmetric(P_cpu)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(Hermitian(P_cpu)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(UpperTriangular(A_cpu)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(LowerTriangular(A_cpu)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(SymTridiagonal(v_cpu, v_cpu[1:3])) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(Tridiagonal(v_cpu[1:3], v_cpu, v_cpu[1:3])) ===
          SIRGrad.HostArray()
    @test SIRGrad.storage_kind(Bidiagonal(v_cpu, v_cpu[1:3], :U)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(sparse(A_cpu)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(_OffsetVec(v_cpu, 1)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(_OffsetVec(_OffsetVec(v_cpu, 1), 2)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(_ParentFirstVec(v_cpu)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(_ParentFirstVec(_ParentFirstVec(v_cpu))) ===
          SIRGrad.HostArray()
    @test SIRGrad.storage_kind(_FactorView(cholesky(P_cpu))) === SIRGrad.HostArray()
    gpu_chol = Cholesky(P_gpu, 'U', 0)
    @test SIRGrad.storage_kind(_FactorView(gpu_chol)) === SIRGrad.DeviceArray()
    @test SIRGrad.is_device_array_type(SIRGrad.TypeRef(typeof(_FactorView(gpu_chol))))

    # DeviceArray: AbstractGPUArray and ALL wrappers
    gpu_wrappers = (
        A_gpu,
        view(A_gpu, 1:2, 2:4),
        view(A_gpu, [1, 3, 2], :),
        reshape(A_gpu, 16),
        reinterpret(Float32, A_gpu),
        transpose(A_gpu),
        adjoint(A_gpu),
        PermutedDimsArray(A_gpu, (2, 1)),
        Diagonal(v_gpu),
        Symmetric(P_gpu),
        Hermitian(P_gpu),
        UpperTriangular(A_gpu),
        LowerTriangular(A_gpu),
        UnitUpperTriangular(A_gpu),
        UnitLowerTriangular(A_gpu),
        SymTridiagonal(v_gpu, JLArray(v_cpu[1:3])),
        Tridiagonal(JLArray(v_cpu[1:3]), v_gpu, JLArray(v_cpu[1:3])),
        Bidiagonal(v_gpu, JLArray(v_cpu[1:3]), :U),
        _OffsetVec(v_gpu, 1),
        _OffsetVec(_OffsetVec(v_gpu, 1), 2),
        _OffsetVec(view(_OffsetVec(v_gpu, 0), 1:2), 1),
        _ParentFirstVec(v_gpu),
        _ParentFirstVec(_ParentFirstVec(v_gpu))
    )
    for w in gpu_wrappers
        T = SIRGrad.TypeRef(typeof(w))
        @test SIRGrad.storage_kind(w) === SIRGrad.DeviceArray()
        @test SIRGrad.is_device_array(w)
        @test SIRGrad.is_gpu_array(w)
        @test SIRGrad.has_device_type(T)
        @test !SIRGrad.is_host_strided(w)
        @test !SIRGrad.is_host_strided_type(T)
        @test !SIRGrad.has_host_strided_parent(T)
    end

    # CPU strided vs GPU in TypeRef predicates
    @test SIRGrad.is_host_strided_type(SIRGrad.TypeRef(typeof(A_cpu)))
    @test SIRGrad.is_host_strided_type(SIRGrad.TypeRef(typeof(view(A_cpu, 1:2, 1:2))))
    @test SIRGrad.is_host_strided_type(SIRGrad.TypeRef(typeof(transpose(A_cpu))))
    @test SIRGrad.has_host_strided_parent(SIRGrad.TypeRef(typeof(Symmetric(P_cpu))))
    @test SIRGrad.has_host_strided_parent(SIRGrad.TypeRef(typeof(UpperTriangular(A_cpu))))
    @test SIRGrad.has_host_strided_parent(SIRGrad.TypeRef(typeof(lu(A_cpu))))
    @test SIRGrad.has_host_strided_parent(SIRGrad.TypeRef(typeof(adjoint(lu(A_cpu)))))
    @test SIRGrad.has_host_strided_parent(SIRGrad.TypeRef(typeof(transpose(lu(A_cpu)))))
    @test !SIRGrad.is_host_strided_type(SIRGrad.TypeRef(typeof(_OffsetVec(v_cpu, 1))))

    # Containers & Unions in has_device_type (no false positive on CPU Vector{JLVector})
    @test !SIRGrad.has_device_type(SIRGrad.TypeRef(Vector{typeof(v_gpu)}))
    @test !SIRGrad.has_device_type(
        SIRGrad.TypeRef(typeof(view([v_gpu, v_gpu], 1:1))))
    @test SIRGrad.has_device_type(SIRGrad.TypeRef(Union{Nothing,typeof(v_gpu)}))
    @test SIRGrad.has_device_type(SIRGrad.TypeRef(Tuple{Float32,typeof(v_gpu)}))
    @test SIRGrad.has_device_type(SIRGrad.TypeRef(Ref{typeof(v_gpu)}))
    bc_gpu = Base.Broadcast.broadcasted(sin, v_gpu)
    @test SIRGrad.has_device_type(SIRGrad.TypeRef(typeof(bc_gpu)))

    # ValueArray vs KernelArray (isbits memory wrapper must NOT be a ValueArray)
    sv = SVector{3,Float64}(1.0, 2.0, 3.0)
    @test SIRGrad.storage_kind(sv) === SIRGrad.ValueArray()
    @test SIRGrad._is_value_array(typeof(sv))
    @test SIRGrad.storage_kind(1:5) === SIRGrad.ValueArray()
    ka = SIRGrad.KernelArray(A_cpu)
    @test SIRGrad.storage_kind(ka) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(transpose(ka)) === SIRGrad.HostArray()
    @test SIRGrad.storage_kind(view(ka, 1:2, 1:2)) === SIRGrad.HostArray()
    @test !SIRGrad.is_host_strided_type(SIRGrad.TypeRef(typeof(ka)))

    # Orthogonal StructureKind (e.g. Symmetric(::JLMatrix) is DeviceArray + PartialStructure)
    @test SIRGrad.structure_kind(A_cpu) === SIRGrad.FullStructure()
    @test SIRGrad.structure_kind(A_gpu) === SIRGrad.FullStructure()
    @test SIRGrad.structure_kind(Symmetric(P_gpu)) === SIRGrad.PartialStructure()
    @test SIRGrad.structure_kind(Diagonal(v_gpu)) === SIRGrad.PartialStructure()
    @test SIRGrad.structure_kind(sparse(A_cpu)) === SIRGrad.PartialStructure()

    # combine_storage ordering: ValueArray < HostStrided < HostArray < DeviceArray
    @test SIRGrad.combine_storage(SIRGrad.HostStrided(), SIRGrad.DeviceArray()) ===
          SIRGrad.DeviceArray()
    @test SIRGrad.combine_storage(SIRGrad.HostStrided(), SIRGrad.HostArray()) ===
          SIRGrad.HostArray()
    @test SIRGrad.combine_storage(SIRGrad.ValueArray(), SIRGrad.HostStrided()) ===
          SIRGrad.HostStrided()
end

@testset "Core shadow and cotangent fixes" begin
    # zero_shadow! on banded matrices
    for M in (
        SymTridiagonal(Float64[1, 2, 3], Float64[4, 5]),
        Tridiagonal(Float64[1, 2], Float64[3, 4, 5], Float64[6, 7]),
        Bidiagonal(Float64[1, 2, 3], Float64[4, 5], :U)
    )
        z = SIRGrad.zero_shadow!(deepcopy(M))
        @test iszero(Matrix(z))
    end

    # accumulate_tangent! between host SubArray and device SubArray / custom GPU wrapper (zero scalar indexing)
    dst_cpu = zeros(Float32, 6)
    src_gpu = JLArray(Float32[10, 20, 30, 40, 50, 60])
    SIRGrad.accumulate_tangent!(view(dst_cpu, 2:5), view(src_gpu, 2:5))
    @test dst_cpu == Float32[0, 20, 30, 40, 50, 0]
    dst_cpu2 = zeros(Float32, 6)
    SIRGrad.accumulate_tangent!(dst_cpu2, _ParentFirstVec(src_gpu))
    @test dst_cpu2 == Float32[10, 20, 30, 40, 50, 60]
end

@testset "GPU wrapper and StridedArray boundary regressions (allowscalar=false)" begin
    # 1. logdet / inv / cholesky / eigen on GPU must NOT be hijacked by host-only StridedArray rules
    A0 = Float32[4.0 0.5 0.1; 0.5 3.0 0.2; 0.1 0.2 2.5]
    A_gpu = JLArray(A0)
    @test SIRGrad.resolve_call_rule(
        SIRGrad.FuncRef(logdet), SIRGrad.TypeRef(Tuple{typeof(A_gpu)}),
        SIRGrad.SIRGradConfig(; chainrules_fallback = false, enzyme_rules = false)) ===
          :rule
    # Host-only forward LAPACK rules must not match GPU arrays
    fwd_cfg = SIRGrad.SIRGradConfig(; forward = true, chainrules_fallback = false,
        enzyme_rules = false)
    @test SIRGrad.resolve_forward_rule(
        SIRGrad.FuncRef(lu), Tuple{typeof(A_gpu)}, fwd_cfg) === :recurse
    @test SIRGrad.resolve_forward_rule(
        SIRGrad.FuncRef(cholesky), Tuple{typeof(A_gpu)}, fwd_cfg) === :recurse
    @test SIRGrad.resolve_forward_rule(
        SIRGrad.FuncRef(eigen), Tuple{typeof(Symmetric(A_gpu))}, fwd_cfg) === :recurse
    @test SIRGrad.resolve_forward_rule(
        SIRGrad.FuncRef(svdvals), Tuple{typeof(A_gpu)}, fwd_cfg) === :recurse
    # Host-only CPU versions still resolve to their rules
    @test SIRGrad.resolve_forward_rule(
        SIRGrad.FuncRef(lu), Tuple{typeof(A0)}, fwd_cfg) === :rule
    @test SIRGrad.resolve_forward_rule(
        SIRGrad.FuncRef(cholesky), Tuple{typeof(A0)}, fwd_cfg) === :rule
    @test SIRGrad.resolve_forward_rule(
        SIRGrad.FuncRef(eigen), Tuple{typeof(Symmetric(A0))}, fwd_cfg) === :rule

    # 2. Aliased axpy! (3-arg on views & 5-arg) and axpby! on GPU views (reverse, forward, batch)
    # Use identical overlapping slices so sequential CPU BLAS and parallel GPU execution share the same primal semantics.
    function f_axpy_view(x)
        y = copy(x)
        v = view(y, 2:5)
        LinearAlgebra.axpy!(2.0f0, v, v)
        return sum(abs2, y)
    end
    function f_axpy5(x)
        y = copy(x)
        LinearAlgebra.axpy!(2.0f0, y, 2:5, y, 2:5)
        return sum(abs2, y)
    end
    function f_axpby_view(x)
        y = copy(x)
        v = view(y, 2:5)
        LinearAlgebra.axpby!(2.0f0, v, 0.5f0, v)
        return sum(abs2, y)
    end
    x0 = Float32[1, 2, 3, 4, 5, 6]
    dx0 = Float32[0.5, -0.25, 0.75, 0.1, -0.2, 0.3]
    dx1 = Float32[-0.1, 0.4, 0.2, -0.5, 0.6, -0.3]
    x_gpu = JLArray(x0)
    dx_gpu = JLArray(dx0)
    dx1_gpu = JLArray(dx1)
    for f in (f_axpy_view, f_axpby_view)
        @test Array(DI.gradient(f, _REV, x_gpu))≈DI.gradient(f, _REV, x0) rtol=1.0f-4
        @test only(DI.pushforward(
            f, _FWD, x_gpu, (dx_gpu,)))≈
        only(DI.pushforward(f, _FWD, x0, (dx0,))) rtol=1.0f-4
        @test collect(DI.pushforward(f, _FWD, x_gpu,
            (dx_gpu, dx1_gpu)))≈
        collect(DI.pushforward(f, _FWD, x0, (dx0, dx1))) rtol=1.0f-4
    end
    # 5-arg axpy! creates SubArray views internally; verify forward and batched forward stay GPU-safe
    @test only(DI.pushforward(
        f_axpy5, _FWD, x_gpu, (dx_gpu,)))≈
    only(DI.pushforward(f_axpy5, _FWD, x0, (dx0,))) rtol=1.0f-4
    @test collect(DI.pushforward(f_axpy5, _FWD, x_gpu,
        (dx_gpu, dx1_gpu)))≈
    collect(DI.pushforward(f_axpy5, _FWD, x0, (dx0, dx1))) rtol=1.0f-4

    # 3. lmul! / rmul! on GPU in reverse mode
    function f_scale(x)
        y = copy(x)
        LinearAlgebra.lmul!(3.0f0, y)
        LinearAlgebra.rmul!(y, 0.5f0)
        return sum(abs2, y)
    end
    @test Array(DI.gradient(f_scale, _REV, x_gpu))≈DI.gradient(f_scale, _REV, x0) rtol=1.0f-4

    # 4. Batched forward mul! (3-arg & 5-arg) with B >= 4, length >= 16 on GPU
    # (must NOT enter CPU GEMM _pack_cols fast-path)
    M0 = randn(Float32, 16, 16)
    v0 = randn(Float32, 16)
    M_gpu = JLArray(M0)
    v_gpu = JLArray(v0)
    dirs_cpu = ntuple(_ -> randn(Float32, 16), 4)
    dirs_gpu = map(JLArray, dirs_cpu)
    f_mul3(v) = (c = similar(v, 16); mul!(c, M_gpu, v); sum(abs2, c))
    f_mul3_cpu(v) = (c = similar(v, 16); mul!(c, M0, v); sum(abs2, c))
    f_mul5(v) = (c = fill!(similar(v, 16), 1.0f0);
    mul!(c, M_gpu, v, 2.0f0, 0.5f0);
    sum(
        abs2, c))
    f_mul5_cpu(v) = (c = fill!(similar(v, 16), 1.0f0);
    mul!(c, M0, v, 2.0f0, 0.5f0);
    sum(
        abs2, c))
    @test collect(DI.pushforward(f_mul3, _FWD, v_gpu,
        dirs_gpu))≈
    collect(DI.pushforward(f_mul3_cpu, _FWD, v0, dirs_cpu)) rtol=1.0f-4
    @test collect(DI.pushforward(f_mul5, _FWD, v_gpu,
        dirs_gpu))≈
    collect(DI.pushforward(f_mul5_cpu, _FWD, v0, dirs_cpu)) rtol=1.0f-4

    # 5. Fused broadcast reverse and tr on GPU views/transposes (must not trigger scalar loops)
    f_bc_view(v) = sum(sin.(v) .+ cos.(v))
    f_bc_trans(A) = sum(sin.(transpose(A)) .+ 2.0f0 .* A)
    @test Array(DI.gradient(f_bc_view, _REV,
        view(A_gpu, 1:2, 1:2)))≈
    DI.gradient(f_bc_view, _REV, view(A0, 1:2, 1:2)) rtol=1.0f-4
    @test Array(DI.gradient(f_bc_trans, _REV, A_gpu))≈DI.gradient(f_bc_trans, _REV, A0) rtol=1.0f-4
    f_tr_view(A) = tr(view(A, 1:2, 1:2)) + tr(transpose(A))
    @test Array(DI.gradient(f_tr_view, _REV, A_gpu))≈DI.gradient(f_tr_view, _REV, A0) rtol=1.0f-4

    # 6. Indirect getindex gather on GPU view
    idx_gpu = JLArray([1, 2, 1, 3])
    idx_cpu = [1, 2, 1, 3]
    f_gather_gpu(x) = sum(view(x, 2:5)[idx_gpu] .^ 2)
    f_gather_cpu(x) = sum(view(x, 2:5)[idx_cpu] .^ 2)
    @test Array(DI.gradient(f_gather_gpu, _REV, x_gpu))≈
    DI.gradient(f_gather_cpu, _REV, x0) rtol=1.0f-4
end

end
