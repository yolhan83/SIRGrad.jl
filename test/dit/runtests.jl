# The official scenarios of DifferentiationInterfaceTest, in both modes.
#
#     julia --project=test/dit test/dit/runtests.jl
#
# An environment of its own, as `test/jet` and `test/kernels`: DifferentiationInterfaceTest 0.11 refuses JLArrays 0.4 and later, and
# SIRGrad needs a GPUArrays that older ones do not accept.
module DITTests

using SIRGrad, Test
import DifferentiationInterface as DI
import DifferentiationInterfaceTest as DIT
using DifferentiationInterface: SecondOrder

# DifferentiationInterfaceTest 0.11.0 calls `gradient_and_hvp`, which DifferentiationInterface 0.7.22 deprecates, at
# each test of `hvp`: only these warnings are dropped (DifferentiationInterfaceTest no longer calls it on its `main`)
import Base.CoreLogging as CL
struct DropOldHVP{L<:CL.AbstractLogger} <: CL.AbstractLogger
    logger::L
end
CL.min_enabled_level(l::DropOldHVP) = CL.min_enabled_level(l.logger)
CL.shouldlog(l::DropOldHVP, args...) = CL.shouldlog(l.logger, args...)
CL.catch_exceptions(l::DropOldHVP) = CL.catch_exceptions(l.logger)
function CL.handle_message(l::DropOldHVP, level, message, args...; kwargs...)
    m = string(message)
    occursin("deprecated", m) && occursin("gradient_and_hvp", m) && return nothing
    return CL.handle_message(l.logger, level, message, args...; kwargs...)
end
CL.global_logger(DropOldHVP(CL.global_logger()))

const F, R = AutoSIRGradForward(), AutoSIRGrad()

# The scenarios on arrays of a GPU come from an extension of DifferentiationInterfaceTest for JLArrays, which cannot be installed here:
# there is no `gpu_scenarios` without it. When DifferentiationInterfaceTest accepts JLArrays 0.5, add it to this environment: these tests
# are then no longer broken.
function gpu_scenarios_pass(backend; excluded, keep = Returns(true))
    DIT.test_differentiation(
        backend, filter(keep, DIT.gpu_scenarios()); excluded, logging = false)
    return true
end

@testset "Reverse mode, first order" begin
    DIT.test_differentiation(
        R, DIT.default_scenarios(); excluded = DIT.SECOND_ORDER, logging = false)
    # `getindex.(Ref(x), 1:n)` over a GPU array has no derivative in reverse mode: it throws
    reads_by_index(s) = s.f in (DIT.mat_to_vec!, DIT.mat_to_mat!)
    # Julia 1.14: `stack`, with which DifferentiationInterface builds a Jacobian, reads a `JLArray` by index
    excluded = VERSION >= v"1.14-" ? [DIT.SECOND_ORDER; :jacobian] : DIT.SECOND_ORDER
    @test_broken gpu_scenarios_pass(R; excluded, keep = !reads_by_index)
end

@testset "Forward mode" begin
    # The second order is forward over forward
    excluded = [:pullback]
    DIT.test_differentiation(F, DIT.default_scenarios(); excluded, logging = false)
    @test_broken gpu_scenarios_pass(F; excluded)
    DIT.test_differentiation(AutoSIRGradForward(; chunksize = 4), DIT.default_scenarios();
        excluded = DIT.SECOND_ORDER, logging = false)
end

@testset "Second order" begin
    DIT.test_differentiation([R, SecondOrder(R, F)], DIT.default_scenarios();
        excluded = DIT.FIRST_ORDER, logging = false)
    @test_broken gpu_scenarios_pass(
        [SecondOrder(F, R), SecondOrder(R, F), F]; excluded = DIT.FIRST_ORDER)
end

end # module
