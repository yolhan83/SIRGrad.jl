# Closure of GPU kernel and array rules across differentiation orders (KI -> KA -> AK -> GPUArrays).
#
# Shares `RuleChecks.check_rule_closure` with `"The rules are closed: a new order needs no new rule"`
# in `test/jet/runtests.jl`: verifies the structural induction invariants (metadata inactivity,
# compiler-entry opacity, bounded device arity, runtime/static constant-check parity) and the
# full CPU-grade order 2..5 closure check (`open == []`, `untyped_calls_of_plans() == []`, and
# strict fixed point `setdiff(names, known) == ∅` by order 5) across KernelInterface,
# KernelAbstractions, AcceleratedKernels, and GPUArrays (`JLArray`).
module GPUClosureTests

using SIRGrad, LinearAlgebra, Test
using JLArrays: JLArray
import AcceleratedKernels as AK
import DifferentiationInterface as DI
import KernelInterface as KI
using KernelAbstractions: @kernel, @index, @Const, @private, @localmem, @synchronize,
                          @atomic

include("../jet/rules.jl")

const FWD = AutoSIRGradForward()
const FWD2 = AutoSIRGradForward(chunksize = 2)
const REV = AutoSIRGrad()

function _max_static_arity()
    isempty(SIRGrad._STATIC_SRCS) && return 0
    return maximum(length(src.slotnames) - 1 for src in values(SIRGrad._STATIC_SRCS))
end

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

@noinline _rev3_foo(x) = x^3
SIRGrad.ChainRulesCore.frule((_, dx), ::typeof(_rev3_foo), x) = (_rev3_foo(x), 100.0 * dx)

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

    # Order 2..5 Forward-over-Reverse closure (shared CPU check: open==[], untyped==[], new==∅)
    RuleChecks.check_rule_closure(
        f_ki, xA, order -> prod((7 - order):6) .* x_cpu .^ (6 - order); to_host = Array)
    @test _max_static_arity() < SIRGrad._STATIC_MAX_ARGS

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

    # Order 2..5 Forward-over-Reverse closure (shared CPU check: open==[], untyped==[], new==∅)
    RuleChecks.check_rule_closure(
        f_ka, xA, order -> prod((7 - order):6) .* x_cpu .^ (6 - order); to_host = Array)
    @test _max_static_arity() < SIRGrad._STATIC_MAX_ARGS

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

@testset "4. AcceleratedKernels & GPUArrays closure (F..FFF, R..FFFFR fixed point)" begin
    # Order 2..5 Forward-over-Reverse closure on AK (`AK.mapreduce`)
    x3_cpu = [0.5, 1.0, 1.5]
    x3A = JLArray(x3_cpu)
    f_ak_pow6(z) = AK.mapreduce(t -> t^6, +, z)
    RuleChecks.check_rule_closure(
        f_ak_pow6, x3A, order -> prod((7 - order):6) .* x3_cpu .^ (6 - order);
        to_host = Array)
    @test _max_static_arity() < SIRGrad._STATIC_MAX_ARGS

    # Order 2..5 Forward-over-Reverse closure on GPUArrays (`reshape` + `mul!` + `sum`)
    xm_cpu = [0.5, 0.25, 0.75, 1.0]
    xmA = JLArray(xm_cpu)
    function f_gpu_mat6(z)
        A = reshape(z, 2, 2)
        B = A * A
        return sum((B * B) * B)
    end
    refs_mat6 = [DI.gradient(g, FWD2, xm_cpu)
                 for g in RuleChecks.nested_derivatives(f_gpu_mat6, xm_cpu, 5)]
    RuleChecks.check_rule_closure(
        f_gpu_mat6, xmA, order -> refs_mat6[order - 1];
        to_host = Array, order4_allowed = [
            "_plan_of_opaque", "forward_rule(_gpu_fwd_launch)"])
    @test _max_static_arity() < SIRGrad._STATIC_MAX_ARGS

    # Regression for P1 (Review 1): captured scalar egal (`===`) to `init` must not collide in `IdDict`
    x_eq_cpu = reshape([0.5, 0.5, 0.5, 0.5], 2, 2)  # sum(x) == 2.0 == init
    x_eqA = JLArray(x_eq_cpu)
    f_eq_gpu(z) = (a = sum(z); sum(AK.mapreduce(t -> a * t^2, +, z; init = 2.0, dims = 1)))
    f_eq_cpu(z) = (a = sum(z); sum(mapreduce(t -> a * t^2, +, z; init = 2.0, dims = 1)))
    g_eq_ref = DI.gradient(f_eq_cpu, REV, x_eq_cpu)
    @test Array(DI.gradient(f_eq_gpu, REV, x_eqA)) ≈ g_eq_ref
    @test Array(DI.gradient(f_eq_gpu, FWD, x_eqA)) ≈ g_eq_ref
    @test Array(DI.gradient(f_eq_gpu, FWD2, x_eqA)) ≈ g_eq_ref

    # Regression for P1 (Review 2): generic host `finish(op, init, partial)` closure across arbitrary ops (`max`, `*`, custom)
    x_init_cpu = [0.3, 1.2, 0.7]
    v_init_cpu = [1.0, 2.0, 3.0]
    x_initA, v_initA = JLArray(x_init_cpu), JLArray(v_init_cpu)
    B2 = DI.SecondOrder(FWD, REV)
    f_max_init(z) = AK.mapreduce(abs2, max, z; init = 0.0)
    @test Array(only(DI.hvp(f_max_init, B2, x_initA, (v_initA,)))) ≈ [0.0, 4.0, 0.0]
    @test Array(DI.hessian(f_max_init, B2, x_initA)) ≈
          [0.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 0.0]
    for (fg, fc) in (
        (z -> AK.mapreduce(t -> t^3, max, z; init = 0.1 * sum(z)),
            z -> mapreduce(t -> t^3, max, z; init = 0.1 * sum(z))),
        (z -> AK.mapreduce(t -> 1.0 + 0.2 * t^2, *, z; init = 1.0 + sum(z)),
            z -> mapreduce(t -> 1.0 + 0.2 * t^2, *, z; init = 1.0 + sum(z))),
        (
            z -> (p = AK.mapreduce(
                t -> (t^2, t^3), (a, b) -> (a[1] + b[1], a[2] + b[2]), z;
                init = (sum(z), 1.0));
            p[1] + 2.0 * p[2]),
            z -> (p = mapreduce(t -> (t^2, t^3), (a, b) -> (a[1] + b[1], a[2] + b[2]), z;
                init = (sum(z), 1.0));
            p[1] + 2.0 * p[2])))
        @test Array(only(DI.hvp(fg, B2, x_initA, (v_initA,)))) ≈
              only(DI.hvp(fc, B2, x_init_cpu, (v_init_cpu,)))
        @test Array(DI.hessian(fg, B2, x_initA)) ≈ DI.hessian(fc, B2, x_init_cpu)
    end

    # Regression for P1 (Review 3): AK forward & higher-order paths must propagate user `SIRGradConfig`
    # (e.g. `chainrules_fallback = false`, `chainrules_warn = false`) instead of using defaults.
    f_rev3(z) = AK.mapreduce(_rev3_foo, +, z)
    f_rev3_init(z) = AK.mapreduce(_rev3_foo, +, z; init = 1.0)
    fwd_no_cr = AutoSIRGradForward(chainrules_fallback = false)
    fwd_no_cr2 = AutoSIRGradForward(chainrules_fallback = false, chunksize = 2)
    fwd_cr = AutoSIRGradForward(chainrules_fallback = true, chainrules_warn = false)
    fwd_cr2 = AutoSIRGradForward(
        chainrules_fallback = true, chainrules_warn = false, chunksize = 2)
    @test Array(DI.gradient(f_rev3, fwd_no_cr, x_initA)) ≈ 3 .* x_init_cpu .^ 2
    @test Array(DI.gradient(f_rev3, fwd_no_cr2, x_initA)) ≈ 3 .* x_init_cpu .^ 2
    @test Array(DI.gradient(f_rev3, fwd_cr, x_initA)) ≈ fill(100.0, 3)
    @test Array(DI.gradient(f_rev3, fwd_cr2, x_initA)) ≈ fill(100.0, 3)
    @test Array(DI.gradient(f_rev3_init, fwd_no_cr, x_initA)) ≈ 3 .* x_init_cpu .^ 2
    @test Array(DI.gradient(f_rev3_init, fwd_cr, x_initA)) ≈ fill(100.0, 3)
    b2_no_cr = DI.SecondOrder(fwd_no_cr, AutoSIRGrad(chainrules_fallback = false))
    @test Array(only(DI.hvp(f_rev3, b2_no_cr, x_initA, (v_initA,)))) ≈
          (6 .* x_init_cpu) .* v_init_cpu
    @test Array(only(DI.hvp(f_rev3_init, b2_no_cr, x_initA, (v_initA,)))) ≈
          (6 .* x_init_cpu) .* v_init_cpu
    # Regression for P1 (Review 4): Forward-over-Forward (`FF`) through `Base.Broadcast.materialize`
    # must preserve `chainrules_fallback = false` and `chainrules_warn = false` with zero warnings.
    fwd_no_cr_silent = AutoSIRGradForward(
        chainrules_fallback = false, chainrules_warn = false, chunksize = 2)
    h_ff_ref = [6*x_init_cpu[1] 0.0 0.0; 0.0 6*x_init_cpu[2] 0.0; 0.0 0.0 6*x_init_cpu[3]]
    h_ff = @test_logs DI.hessian(
        f_rev3, DI.SecondOrder(fwd_no_cr_silent, fwd_no_cr_silent), x_initA)
    @test Array(h_ff) ≈ h_ff_ref
    h_ff_init = @test_logs DI.hessian(
        f_rev3_init, DI.SecondOrder(fwd_no_cr_silent, fwd_no_cr_silent), x_initA)
    @test Array(h_ff_init) ≈ h_ff_ref

    x_cpu = [0.5, 1.0, 1.5, 2.0]
    xA = JLArray(x_cpu)
    idx_cpu = [2, 2, 4, 1]
    idxA = JLArray(idx_cpu)

    cases = (
        ("AK.sum(x.^4)", z -> AK.sum(z .^ 4), z -> sum(z .^ 4)),
        ("AK.mapreduce(t->t^4, +, x)", z -> AK.mapreduce(t -> t^4, +, z),
            z -> sum(t -> t^4, z)),
        ("AK.mapreduce(t->t^4, max, x; init=0.0)",
            z -> AK.mapreduce(t -> t^4, max, z; init = 0.0),
            z -> mapreduce(t -> t^4, max, z; init = 0.0)),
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
            z -> dot(z, z) + norm(z)^3 + sum(abs2, vcat(z, 2 .* z)))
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
