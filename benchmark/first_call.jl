# Lines of the "First call" table of docs/src/index.md, in a fresh process each:
# julia --project=benchmark benchmark/first_call.jl <reverse|forward|hessian> [mooncake enzyme]
# The packages after the mode are loaded after SIRGrad.
using SIRGrad
import DifferentiationInterface as DI
for p in ARGS[2:end]
    p == "mooncake" ? (@eval import Mooncake) : (@eval import Enzyme)
end
f(x) = sum(sin.(x) .+ x .* x)
g(x) = sum(abs2, x .* cos.(x)) + x[1] * x[2]
x = randn(10)
mode = ARGS[1]
backend = mode == "reverse" ? AutoSIRGrad() :
          mode == "forward" ? AutoSIRGradForward() :
          DI.SecondOrder(AutoSIRGradForward(), AutoSIRGrad())
op(h) = mode == "hessian" ? DI.hessian(h, backend, x) : DI.gradient(h, backend, x)
t1 = @elapsed op(f)
t2 = @elapsed op(g)
println("$mode $(ARGS[2:end]) first=$(round(t1; digits = 2)) s other=$(round(t2; digits = 2)) s")
