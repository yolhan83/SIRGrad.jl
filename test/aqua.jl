module AquaTests

using Aqua, SIRGrad, Test
import OhMyThreads
import DifferentiationInterface, ComponentArrays

@testset "Aqua" begin
    Aqua.test_all(SIRGrad)
    ext = Base.get_extension(SIRGrad, :SIRGradDifferentiationInterfaceExt)
    # The extension only adds methods for the types of SIRGrad, rules, and `static_prep` for the preparations of
    # DifferentiationInterface
    own = [SIRGrad.AutoSIRGrad, SIRGrad.AutoSIRGradForward, SIRGrad.forward_rule,
        SIRGrad.static_prep]
    Aqua.test_piracies(ext; treat_as_own = own)
    # Each of them is needed
    for T in own
        @test !isempty(Aqua.Piracy.hunt(ext; treat_as_own = filter(!=(T), own)))
    end
    Aqua.test_ambiguities(ext)
    # The extension for ComponentArrays only names functions with `@ignore_rules`, a predicate of SIRGrad
    ca = Base.get_extension(SIRGrad, :SIRGradComponentArraysExt)
    Aqua.test_piracies(ca; treat_as_own = [SIRGrad._is_ignored_rule])
    @test !isempty(Aqua.Piracy.hunt(ca))
    # The extension for OhMyThreads only adds rules, for its functions
    omt = Base.get_extension(SIRGrad, :SIRGradOhMyThreadsExt)
    Aqua.test_piracies(omt;
        treat_as_own = [
            SIRGrad.augmented_rule, SIRGrad.reverse_rule, SIRGrad.forward_rule, SIRGrad.behaves_like,
            SIRGrad.reads_elements])
    Aqua.test_ambiguities(omt)
end

end # module
