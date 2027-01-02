# Closure of GPU kernel and array rules across differentiation orders (KI -> KA -> AK -> GPUArrays).
#
# Mirrors `"The rules are closed: a new order needs no new rule"` in `test/jet/runtests.jl`:
# verifies the structural induction invariants (metadata inactivity, compiler-entry opacity,
# bounded device arity, runtime/static constant-check parity) and the order 2..5 fixed point
# (`setdiff(names, known) == ∅` by order 5) across KernelInterface, KernelAbstractions,
# AcceleratedKernels, and GPUArrays (`JLArray`).
module GPUClosureTests

using SIRGrad, LinearAlgebra, Test
using JLArrays: JLArray
import AcceleratedKernels as AK
import DifferentiationInterface as DI
import KernelInterface as KI
using KernelAbstractions: @kernel, @index, @Const, @private, @localmem, @synchronize,
                          @atomic

const FWD = AutoSIRGradForward()
const FWD2 = AutoSIRGradForward(chunksize = 2)
const REV = AutoSIRGrad()

function _emitted_sirgrad_names()
    names = Set{String}()
    for sci in collect(values(SIRGrad._CLOSURE_SOURCES))
        types = SIRGrad._analysis_index(sci).types
        args = SIRGrad._map_types(SIRGrad.widen_type, sci.argtypes)
        SIRGrad.IRStructurizer.walk(sci) do inst, _
            stmt = SIRGrad._statement(inst)
            Meta.isexpr(stmt, :call) || return nothing
            call = SIRGrad._extract_call(stmt)
            f = call.fn.f
            f isa Function && !(f isa Core.Builtin) && parentmodule(f) === SIRGrad ||
                return nothing
            if f in (SIRGrad.forward_rule, SIRGrad.augmented_rule, SIRGrad.reverse_rule)
                tt = Tuple{(SIRGrad._orig_type(a, args, types).type for a in call.args)...}
                k = findfirst(T -> T <: Function || Base.isType(T), collect(tt.parameters))
                if k !== nothing
                    T = tt.parameters[k]
                    g = isdefined(T, :instance) ? nameof(T.instance) : T
                    push!(names, string(nameof(f), "(", g, ")"))
                    return nothing
                end
            end
            push!(names, string(nameof(f)))
            return nothing
        end
    end
    return names
end

function _max_static_arity()
    isempty(SIRGrad._STATIC_SRCS) && return 0
    return maximum(length(src.slotnames) - 1 for src in values(SIRGrad._STATIC_SRCS))
end

_captured_grad(f, prep, b) = z -> sum(DI.gradient(f, prep, b, z))

# Kernels used across KI and KA closure tests
function ki_pow6!(y, x)
    i = KI.get_global_id().x
    if i <= length(y)
        @inbounds y[i] = x[i]^6
    end
    return nothing
end
function ki_loop_pow!(y, x, a)
    i = KI.get_global_id().x
    if i <= length(y)
        s = @inbounds x[i]
        for _ in 1:3
            s = s * x[i] + a * 0.1
        end
        @inbounds y[i] = s
    end
    return nothing
end
function ki_local_pow!(y, x)
    i, l = KI.get_global_id().x, KI.get_local_id().x
    t = KI.localmemory(Float64, Val((4,)))
    @inbounds t[l] = x[i]^3
    KI.barrier()
    @inbounds y[i] = t[5 - l] * x[i]^2
    return nothing
end

@kernel function ka_pow6!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = x[i]^6
end
@kernel function ka_loop_atomic!(y, @Const(x), a)
    i = @index(Global)
    p = @private eltype(y) (1,)
    @inbounds p[1] = x[i]
    for _ in 1:3
        @inbounds p[1] = p[1] * x[i] + a * 0.1
    end
    @inbounds @atomic y[1] += p[1]
end
@kernel function ka_local!(y, @Const(x))
    i, l = @index(Global, Linear), @index(Local, Linear)
    t = @localmem eltype(x) (4,)
    @inbounds t[l] = x[i]^3
    @synchronize
    @inbounds y[i] = t[5 - l] * x[i]^2
end

@testset "1. Structural closure invariants (compiler boundary & metadata)" begin
    # Metadata and compiler types are inactive in both modes
    for T in (SIRGrad._KernelPasses, SIRGrad._CapacityHint, SIRGrad._MemorySite,
        SIRGrad.KernelMethods, SIRGrad._DeviceTarget, SIRGrad._PoolToken,
        SIRGrad._BackendAllocator)
        @test SIRGrad.is_inactive_type(T)
        @test SIRGrad._is_fwd_inactive(T)
    end
    # Extension metadata wrappers are inactive too
    ki_ext = Base.get_extension(SIRGrad, :SIRGradKernelInterfaceExt)
    ka_ext = Base.get_extension(SIRGrad, :SIRGradKernelAbstractionsExt)
    ak_ext = Base.get_extension(SIRGrad, :SIRGradAcceleratedKernelsExt)
    @test SIRGrad.is_inactive_type(ki_ext._KILauncher)
    @test SIRGrad.is_inactive_type(ka_ext._KALauncher)
    @test SIRGrad.is_inactive_type(ak_ext._AKRevMeta)

    # KernelKept: inactive in reverse mode, active with concrete self-tangent in forward mode
    @test SIRGrad.is_inactive_type(SIRGrad.KernelKept)
    @test !SIRGrad._is_fwd_inactive(SIRGrad.KernelKept)
    @test SIRGrad.forward_tangent_type(SIRGrad.KernelKept) === SIRGrad.KernelKept
    @test SIRGrad.forward_tangent_type(SIRGrad.KernelKept, 2) ===
          SIRGrad.TangentBatch{2,SIRGrad.KernelKept}

    # GPU compiler entries and pool/counting helpers are opaque (including kwcall)
    for f in (SIRGrad.kernel_derivative, SIRGrad.kernel_passes, SIRGrad.kernel_memory,
        SIRGrad.calls_any, SIRGrad.device_derivative, SIRGrad.device_passes,
        SIRGrad.device_tables)
        @test SIRGrad.is_opaque(f, Tuple{})
        @test SIRGrad.is_opaque(Core.kwcall, Tuple{NamedTuple,typeof(f)})
    end
    for f in (SIRGrad._acquire_tape, SIRGrad._acquire_memory, SIRGrad._count_capacities,
        SIRGrad._read_hint, SIRGrad._overflowed, SIRGrad._release_record!)
        @test SIRGrad.is_opaque(f, Tuple{})
    end

    # Runtime `_has_parts` matches static `_reachable_objects` on Julia compiler objects (`kron` regression)
    m = first(methods(Pair))
    @test !SIRGrad._has_parts(m)
    @test !SIRGrad._has_parts(Base)
    @test !SIRGrad._has_parts(Float64)
end

@testset "2. KernelInterface closure (F..FFF, R..FFFFR fixed point)" begin
    x_cpu = [0.5, 1.0, 1.5]
    xA = JLArray(x_cpu)
    f_ki(z) = (y = fill!(similar(z), 0);
    KI.@launch KI.get_backend(y) ndrange=length(y) ki_pow6!(y, z);
    sum(y))

    # Forward-over-Forward: F, FF, FFF
    s6 = sum(x_cpu .^ 6)
    f_t(t) = f_ki(t .* xA)
    g1F(t) = DI.derivative(f_t, FWD, t)
    g2F(t) = DI.derivative(g1F, FWD, t)
    g3F(t) = DI.derivative(g2F, FWD, t)
    @test g1F(1.0) ≈ 6 * s6
    @test g2F(1.0) ≈ 30 * s6
    @test g3F(1.0) ≈ 120 * s6

    # Order 2..5 Forward-over-Reverse fixed point (chunksize = 2)
    fs = Any[_captured_grad(f_ki, DI.prepare_gradient(f_ki, REV, xA), REV)]
    for _ in 1:3
        g = fs[end]
        push!(fs, _captured_grad(g, DI.prepare_gradient(g, FWD2, xA), FWD2))
    end
    known = Set{String}()
    for (k, g) in enumerate(fs)
        order = k + 1
        SIRGrad.clear_plan_cache!()
        empty!(SIRGrad._CLOSURE_SOURCES)
        val = Array(DI.gradient(g, FWD2, xA))
        @test val ≈ prod((7 - order):6) .* x_cpu .^ (6 - order)
        names = _emitted_sirgrad_names()
        order == 4 && @test issubset(setdiff(names, known), ["_plan_of_opaque"])
        order == 5 && @test setdiff(names, known) == Set{String}()
        @test _max_static_arity() < SIRGrad._STATIC_MAX_ARGS
        union!(known, names)
    end

    # Loops + by-value scalar arg, and localmemory + barrier at order 3 (FFR vs FFF)
    x4 = JLArray([0.5, 1.0, 1.5, 2.0])
    f_loop(z) = (y = fill!(similar(z), 0);
    a = sum(z);
    KI.@launch KI.get_backend(y) ndrange=length(y) ki_loop_pow!(y, z, a);
    sum(y))
    f_local(z) = (y = fill!(similar(z), 0);
    KI.@launch KI.get_backend(y) numgroups=1 workgroupsize=4 ki_local_pow!(y, z);
    sum(y))
    for fn in (f_loop, f_local)
        ft(t) = fn(t .* x4)
        ref3 = DI.derivative(
            t -> DI.derivative(u -> DI.derivative(ft, FWD, u), FWD, t), FWD, 1.0)
        got3 = DI.derivative(
            t -> DI.derivative(u -> DI.derivative(ft, REV, u), FWD, t), FWD, 1.0)
        @test got3 ≈ ref3
    end
end

@testset "3. KernelAbstractions closure (F..FFF, R..FFFFR fixed point)" begin
    x_cpu = [0.5, 1.0, 1.5]
    xA = JLArray(x_cpu)
    f_ka(z) = (y = fill!(similar(z), 0);
    ka_pow6!(KI.get_backend(y))(y, z; ndrange = length(y));
    sum(y))

    # Forward-over-Forward: F, FF, FFF
    s6 = sum(x_cpu .^ 6)
    f_t(t) = f_ka(t .* xA)
    g1F(t) = DI.derivative(f_t, FWD, t)
    g2F(t) = DI.derivative(g1F, FWD, t)
    g3F(t) = DI.derivative(g2F, FWD, t)
    @test g1F(1.0) ≈ 6 * s6
    @test g2F(1.0) ≈ 30 * s6
    @test g3F(1.0) ≈ 120 * s6

    # Order 2..5 Forward-over-Reverse fixed point (chunksize = 2)
    fs = Any[_captured_grad(f_ka, DI.prepare_gradient(f_ka, REV, xA), REV)]
    for _ in 1:3
        g = fs[end]
        push!(fs, _captured_grad(g, DI.prepare_gradient(g, FWD2, xA), FWD2))
    end
    known = Set{String}()
    for (k, g) in enumerate(fs)
        order = k + 1
        SIRGrad.clear_plan_cache!()
        empty!(SIRGrad._CLOSURE_SOURCES)
        val = Array(DI.gradient(g, FWD2, xA))
        @test val ≈ prod((7 - order):6) .* x_cpu .^ (6 - order)
        names = _emitted_sirgrad_names()
        order == 4 && @test issubset(setdiff(names, known), ["_plan_of_opaque"])
        order == 5 && @test setdiff(names, known) == Set{String}()
        @test _max_static_arity() < SIRGrad._STATIC_MAX_ARGS
        union!(known, names)
    end

    # @private + @atomic + loop + scalar arg, and @localmem + @synchronize at order 3 (FFR vs FFF)
    x4 = JLArray([0.5, 1.0, 1.5, 2.0])
    f_ka_loop(z) = (y = fill!(similar(z, 1), 0);
    a = sum(z);
    ka_loop_atomic!(KI.get_backend(y))(y, z, a; ndrange = length(z));
    sum(y))
    f_ka_local(z) = (y = fill!(similar(z), 0);
    ka_local!(KI.get_backend(y), 4)(y, z; ndrange = length(y));
    sum(y))
    for fn in (f_ka_loop, f_ka_local)
        ft(t) = fn(t .* x4)
        ref3 = DI.derivative(
            t -> DI.derivative(u -> DI.derivative(ft, FWD, u), FWD, t), FWD, 1.0)
        got3 = DI.derivative(
            t -> DI.derivative(u -> DI.derivative(ft, REV, u), FWD, t), FWD, 1.0)
        @test got3 ≈ ref3
    end
end

@testset "4. AcceleratedKernels & GPUArrays closure (F, FF, FFF, R, FR, FFR)" begin
    x_cpu = [0.5, 1.0, 1.5, 2.0]
    xA = JLArray(x_cpu)
    idx_cpu = [2, 2, 4, 1]
    idxA = JLArray(idx_cpu)

    cases = (
        ("AK.sum(x.^4)", z -> AK.sum(z .^ 4), z -> sum(z .^ 4)),
        ("AK.mapreduce(t->t^4, +, x)", z -> AK.mapreduce(t -> t^4, +, z),
            z -> sum(t -> t^4, z)),
        ("AK.sum(AK.cumsum(x).^2)", z -> AK.sum(AK.cumsum(z) .^ 2),
            z -> sum(cumsum(z) .^ 2)),
        ("sum(t -> sum(x) * t^3, x)", z -> (s = sum(z); sum(t -> s * t^3, z)),
            z -> (s = sum(z); sum(t -> s * t^3, z))),
        ("sum(abs2, sum(reshape(x,2,2); dims=1))",
            z -> sum(abs2, sum(reshape(z, 2, 2); dims = 1)),
            z -> sum(abs2, sum(reshape(z, 2, 2); dims = 1))),
        ("kron(A, A)", z -> (A = reshape(z, 2, 2); sum(abs2, kron(A, A))),
            z -> (A = reshape(z, 2, 2); sum(abs2, kron(A, A)))),
        ("matmul A * adjoint(A)", z -> (A = reshape(z, 2, 2); sum(sin, A * adjoint(A))),
            z -> (A = reshape(z, 2, 2); sum(sin, A * adjoint(A)))),
        ("indirect indexing x[idx].^3", z -> sum(z[idxA] .^ 3),
            z -> sum(z[idx_cpu] .^ 3)),
        ("dot + norm + vcat",
            z -> dot(z, z) + norm(z)^3 + sum(abs2, vcat(z, 2 .* z)),
            z -> dot(z, z) + norm(z)^3 + sum(abs2, vcat(z, 2 .* z))),
    )
    @testset "$name" for (name, f_gpu, f_cpu) in cases
        fg(t) = f_gpu(t .* xA)
        fc(t) = f_cpu(t .* x_cpu)
        ref1 = DI.derivative(fc, FWD, 1.0)
        ref2 = DI.derivative(t -> DI.derivative(fc, FWD, t), FWD, 1.0)
        ref3 = DI.derivative(
            t -> DI.derivative(u -> DI.derivative(fc, FWD, u), FWD, t), FWD, 1.0)
        @test DI.derivative(fg, FWD, 1.0) ≈ ref1
        @test DI.derivative(t -> DI.derivative(fg, FWD, t), FWD, 1.0) ≈ ref2
        @test DI.derivative(
            t -> DI.derivative(u -> DI.derivative(fg, FWD, u), FWD, t), FWD, 1.0) ≈ ref3
        @test DI.derivative(fg, REV, 1.0) ≈ ref1
        @test DI.derivative(t -> DI.derivative(fg, REV, t), FWD, 1.0) ≈ ref2
        @test DI.derivative(
            t -> DI.derivative(u -> DI.derivative(fg, REV, u), FWD, t), FWD, 1.0) ≈ ref3
    end
end

end # module
