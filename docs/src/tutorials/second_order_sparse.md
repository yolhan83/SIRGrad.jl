# Second order and sparsity

```@setup so
using SIRGrad
import DifferentiationInterface as DI
import ForwardDiff, ADTypes
```

## Hessians

With `AutoSIRGrad()`, second derivatives are those of the forward mode over the reverse mode.

```@example so
f(x) = sum(x .^ 3) + x[1] * x[2]
x = [1.0, 2.0, 3.0]
DI.hessian(f, AutoSIRGrad(), x)
```

A product with a vector does not build the matrix:

```@example so
DI.hvp(f, AutoSIRGrad(), x, ([1.0, 0.0, 0.0],))
```

## Combinations

`DI.SecondOrder(outer, inner)` chooses the two backends.

| Outer | Inner | |
| :--- | :--- | :--- |
| `AutoSIRGradForward()` | `AutoSIRGrad()` | default of `AutoSIRGrad()`, batched columns for Hessians and fast HVP |
| `AutoSIRGradForward()` | `AutoSIRGradForward()` | for few inputs |
| `AutoSIRGrad()` | `AutoSIRGradForward()` | supported |
| `AutoForwardDiff()` | `AutoSIRGrad()` | alternative when the function accepts dual numbers |
| `AutoSIRGrad()` | `AutoForwardDiff()` | supported |
| Enzyme or Mooncake | SIRGrad | fails with an error of these packages |
| SIRGrad | Enzyme or Mooncake | refused with an error |
| `AutoSIRGrad()` | `AutoSIRGrad()` | supported (except `@threads` and OhMyThreads); `AutoSIRGrad()` alone (`SecondOrder(AutoSIRGradForward(), AutoSIRGrad())`) is usually faster for Hessians and HVPs |

```@example so
DI.hessian(f, DI.SecondOrder(ADTypes.AutoForwardDiff(), AutoSIRGrad()), x)
```

`AutoSIRGradForward()` propagates several directions per pass (chunks of up to 12 by default, configurable via
`AutoSIRGradForward(; chunksize = ...)`), so `AutoSIRGrad()` alone computes whole Hessians at comparable speed to
`AutoForwardDiff()` over `AutoSIRGrad()` on loops and BLAS workloads, without requiring the function to accept dual
numbers.

When differentiating a forward-mode Jacobian or Hessian through an outer reverse pass (for example, the gradient with
respect to parameters of a Laplacian or Hessian trace), use `AutoSIRGradForward(; chunksize = 1)` (or single-direction
`DI.hvp` calls) and keep the inner preparation in a `const` binding: differentiating a wide `TangentBatch` in reverse
mode inflates compile time and tape size without improving runtime.

## Sparse matrices

`AutoSparse` finds which entries may differ from zero, and computes several columns at once.

```@example so
using SparseConnectivityTracer, SparseMatrixColorings
import ADTypes

backend = ADTypes.AutoSparse(AutoSIRGrad(); sparsity_detector = TracerSparsityDetector(),
    coloring_algorithm = GreedyColoringAlgorithm())
g(x) = sum(abs2, diff(x))
DI.hessian(g, backend, collect(1.0:6.0))
```
