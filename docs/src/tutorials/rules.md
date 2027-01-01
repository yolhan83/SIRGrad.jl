# Rules

A rule gives the derivative of a function instead of its code. Most code needs none: SIRGrad differentiates loops,
branches, mutation, structs and linear algebra itself. A rule is for code that SIRGrad cannot differentiate (a call to C,
a `try` that catches an error), or whose derivative is simpler or faster written by hand.

SIRGrad reads the rules of two formats, the same ones that other backends read:

| Format | Reverse mode | Forward mode | May modify its arguments |
| :--- | :--- | :--- | :--- |
| `EnzymeRules` (EnzymeCore) | `augmented_primal` and `reverse` | `forward` | yes |
| `ChainRulesCore` | `rrule` | `frule` | [not in reverse mode](@ref modifying_chainrules) |

A package that already has rules for Enzyme or Zygote works with SIRGrad without any change.

## Which rule is used

For each call, SIRGrad takes the first of these that exists:

1. **Inactive**: the function is marked with `EnzymeRules.inactive`, or has no derivative (`println`, `string`...).
2. **The rules of SIRGrad** for numbers, arrays, broadcasts and linear algebra. They cannot be replaced. Those for the
   functions of a package (OhMyThreads) give way to a rule named with [`@import_chainrule`](@ref).
3. **An `rrule` or `frule` named with [`@import_chainrule`](@ref).**
4. **`EnzymeRules`**: `augmented_primal` and `reverse`, or `forward`.
5. **`ChainRulesCore`**: `rrule` or `frule`. One that always returns `nothing` for these types, as with
   `ChainRulesCore.@opt_out`, does not count.
6. **No rule**: the code of the function is differentiated.

A function named with [`@ignore_rules`](@ref) skips 3, 4 and 5: its code is differentiated.

The `rrule`s of ChainRules.jl itself are only used for the code of LinearAlgebra: for the functions of Base,
differentiating their code is faster. The rules of other packages and your own are always used.

A broadcast or a reduction (`g.(x)`, `sum(g, x)`) follows the rules of `g`, and of the functions that `g` calls. It then
calls `g` for one element at a time, which is slower than the broadcast of a function without rule. On a GPU it stays a
broadcast: the rule of `g` must then be code that the GPU can run.

A rule defined after a first derivative is taken into account: the derivatives already compiled are compiled again.

## See which rules are used

[`find_rules`](@ref) gives the rules that exist for a call, without running it. The first one is the one that SIRGrad uses:

```@example find
using SIRGrad, ChainRulesCore, LinearAlgebra
find_rules(sin, 1.0)
```

Here SIRGrad has its own rule, and the one of ChainRules is not used. With `recursive = true`, `find_rules` follows the code of the
function, and shows the rule taken for each call:

```@example find
@noinline cube(x) = x^3
ChainRulesCore.rrule(::typeof(cube), x::Float64) = cube(x), dy -> (NoTangent(), 3dy * x^2)

@noinline energy(x) = norm(x) + cube(x[1])
loss(x) = energy(x) * sin(x[2])
find_rules(loss, [1.0, 2.0]; recursive = true)
```

- **"its code"**: no rule, SIRGrad differentiates the code of the function, whose calls are below it.
- **`ChainRules` or `EnzymeRules`**: followed by the package and the line where the rule is written.
- **"no derivative"**: the function is marked as inactive.
- A name such as `_broadcast_loop` is the loop of SIRGrad that replaces a broadcast or a reduction.
- The calls for which SIRGrad has the only rule are hidden: `hide_sirgrad = false` shows them.
- A small function that Julia inlines does not appear, but the calls that it makes do. The rules of ChainRules.jl for such a function
  (`sort`, `cat`) are used when it is differentiated itself, not inside other code.

If compilation stalls or fails, follow its progress with the same call:

```julia
find_rules(loss, [1.0, 2.0]; recursive = true, incremental = true)
```

Each line goes to `stderr` immediately. Pass `io = stream` to redirect it. An arrow `→` starts a plan,
`←` marks its successful completion, and `↪` reuses a plan already compiled during this report.
A check mark `✓` shows the rule selected for a call. Look for an unmatched `→` to locate the
last unfinished compilation. The trace includes internal rules before filtering. The returned
report still respects `hide_sirgrad`.

This derivative uses the rule of `cube`. To differentiate its code instead, ignore the rule, and check:

```@example find
SIRGrad.@ignore_rules cube(::Float64)
find_rules(cube, 1.0)
```

| You see | You want | What to do |
| :--- | :--- | :--- |
| `ChainRules` or `EnzymeRules` | the code of the function | [`@ignore_rules`](@ref) |
| `EnzymeRules`, or the rule of SIRGrad for a function of a package | the rule of ChainRules | [`@import_chainrule`](@ref) |
| "its code", and an error or a slow derivative | a rule | write one, as below |
| rules of other packages that you never want | none of them | `AutoSIRGrad(chainrules_fallback = false, enzyme_rules = false)` |

!!! note "A rule of `EnzymeRules` never replaces that of SIRGrad"
    When both exist, as for `sin`, `*` or `sum`, SIRGrad uses its own, and there is no option to change it. This is on purpose:
    broadcasts, GPU arrays and second derivatives rely on these rules, and loading a package that defines rules for the same
    functions must not change them. For a function of your own, or of a package that SIRGrad has no rule for, the rule of
    `EnzymeRules` is used.

`find_rules` takes the `backend` of the derivative, and leaves out the rules that its options turn off. The two modes do not have the
same rules: `backend = AutoSIRGradForward()` gives those of the forward mode.

## ChainRules

```@example rules
using SIRGrad, ChainRulesCore
import DifferentiationInterface as DI

c_sin(x::Float64) = ccall(:sin, Float64, (Float64,), x)

function ChainRulesCore.rrule(::typeof(c_sin), x::Float64)
    c_sin_pullback(dy) = (NoTangent(), dy * cos(x))
    return c_sin(x), c_sin_pullback
end

DI.derivative(x -> c_sin(x)^2, AutoSIRGrad(), 0.5)
```

Forward mode uses `frule`:

```@example rules
ChainRulesCore.frule((_, dx), ::typeof(c_sin), x::Float64) = (c_sin(x), cos(x) * dx)
DI.derivative(x -> c_sin(x)^2, AutoSIRGradForward(), 0.5)
```

### [Functions that modify their arguments](@id modifying_chainrules)

**An `rrule` should not modify its arguments**, as in Zygote: nothing in its format says so. A function may modify arrays of its own:

```julia
function sum_of_squares(x)          # an `rrule` is fine: `y` is its own array
    y = similar(x)
    y .= x .^ 2
    return sum(y)
end

function square!(y, x)              # no `rrule`: it modifies its argument `y`
    y .= x .^ 2
    return y
end
```

For a function like `square!`, write no rule (SIRGrad differentiates it), a rule of `EnzymeRules` (next section), or an
`rrule` for a version that does not modify its arguments, such as `square(x) = square!(similar(x), x)`, and call that
one.

Some packages have such rules all the same. In reverse mode, SIRGrad uses them only where they are right, when nothing
else uses the modified argument:

```julia
z = act!(y); sum(z)                        # only `z` is used: the `rrule` of `act!` is used
s = sum(abs2, y); z = act!(y); s + sum(z)  # `y` is used elsewhere: SIRGrad differentiates the code of `act!`
```

In the second case, a warning says that the rule is not used. `SIRGrad.@ignore_rules act!(::T)` or
`chainrules_warn = false` removes it. In forward mode, an `frule` may modify its arguments, and must then update their
derivatives too: SIRGrad gives it the first values again for each direction.

SIRGrad reads the code of the function to find what it modifies, and knows BLAS and LAPACK. It cannot see what another C
library writes: such a function needs a rule of `EnzymeRules`.

An `rrule` can return an argument or a struct containing it when the shared memory is only read.
A later write through either name can make the derivatives disagree, because the rule has a separate
shadow for its result. When SIRGrad identifies such a write through an argument or a field of a
structured result, it differentiates the function body instead. For array results written directly,
SIRGrad also checks for shared storage at runtime and can raise an error naming the rule.
Use `SIRGrad.@ignore_rules` to differentiate the body or write an `EnzymeRules` rule that preserves
the sharing between shadows. SIRGrad ignores the rules of ComponentArrays itself,
which are written for Zygote.

A write to a constant argument or an inactive cache field does not by itself
disqualify an `rrule`. SIRGrad still checks for active values written into constant
memory and read back later. If the destination cannot be identified as inactive,
the usual restrictions on mutation apply.

### Structured results

SIRGrad differentiates the constructors of symmetric, Hermitian, symmetric
tridiagonal and triangular wrappers structurally. For example,
`sum(abs2, parent(UpperTriangular(A)))` depends on the entire backing matrix.
A triangular cotangent alone cannot communicate the lower triangle.

For other types, a ChainRules rule must support the way its result is used.
If a wrapper hides part of its storage and the loss reads that storage directly,
a rule for the mathematical value can silently drop derivatives. Use
`@ignore_rules` to differentiate the body in that case.

### When the types of a rule are not those of the call

A rule may give a result, or a derivative, whose type is not the one that the call needs. SIRGrad looks at these types before the
program runs, for every `rrule` and `frule`:

1. the types are right: the rule is used;
2. they can be converted, as a `Float64` into a `Float32`: the rule is used, and SIRGrad converts them;
3. otherwise the rule is left, and SIRGrad differentiates the code of the function.

Here `scaled_pair` returns a tuple. The rule accidentally returns a vector with the same two numbers, which cannot be converted into
a tuple.

```@example mismatched_rule
using SIRGrad, ChainRulesCore
import DifferentiationInterface as DI

scaled_pair(x) = (x[1], 2 * x[2])
function ChainRulesCore.rrule(::typeof(scaled_pair), x::Vector{Float64})
    pullback(dy) = (NoTangent(), [dy[1], 2 * dy[2]])
    return [x[1], 2 * x[2]], pullback  # Wrong result type
end

function loss(x)
    a, b = scaled_pair(x)
    return a * b
end

DI.gradient(loss, AutoSIRGrad(), [3.0, 4.0])
```

The loss is `2 * x[1] * x[2]`: this is the right gradient, from the code of `scaled_pair`. If you own the rule, change its last line to
`return scaled_pair(x), pullback` for SIRGrad to use it. [`find_rules`](@ref) shows which rules a program uses.

When Julia does not find the types of a rule, SIRGrad uses it. What can be converted still is when the program runs, and the rest
throws an error.

## EnzymeRules

These may modify their arguments: an argument given as `Duplicated` holds its value and its derivative, and the rule
may write into both. This suits the functions that modify arrays.

```@example rules
using EnzymeCore
import EnzymeCore.EnzymeRules

function cube!(y, x)
    y .= x .^ 3
    return nothing
end

function EnzymeRules.augmented_primal(::EnzymeRules.RevConfig, ::Const{typeof(cube!)}, ::Type{<:Const},
        y::Duplicated, x::Duplicated)
    cube!(y.val, x.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, copy(x.val))
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(cube!)}, ::Type{<:Const}, x_old,
        y::Duplicated, x::Duplicated)
    x.dval .+= 3 .* x_old .^ 2 .* y.dval
    y.dval .= 0   # `y` was overwritten
    return (nothing, nothing)
end

function total(x)
    y = similar(x)
    cube!(y, x)
    return sum(y)
end
DI.gradient(total, AutoSIRGrad(), [1.0, 2.0])
```

The rule saves in its tape (third field of `AugmentedReturn`) what its `reverse` needs: here `x`, which the code after
the call may modify. The arrays that the rule overwrites and that the code before the call has read are saved by
SIRGrad itself.

The configuration of the rule tells what it must keep: `needs_primal`, `needs_shadow`, `width`, and `overwritten`,
one entry for the function and for each argument. SIRGrad gives `true` for every argument in `overwritten`: the rule
keeps what it reads in its `reverse`. `needs_shadow` is `true` when the result is `Duplicated`, such as an array, and `false` for a
number. The rules made by `Enzyme.@import_rrule` and `Enzyme.@import_frule` are
rules of `EnzymeRules`, used as such.

SIRGrad passes keywords unchanged to `forward` or to both `augmented_primal` and `reverse`.
The corresponding methods must accept the keyword names, explicitly or through `kwargs...`.
For example, `f(x; size = (8, 8), align_corners = true)` needs no extra declaration because the
integer tuple and the boolean cannot carry derivatives.

A batched pushforward first looks for a `BatchDuplicated` method that accepts the requested
width and keywords. If only a scalar method matches, SIRGrad checks whether Julia can prove
that repeating it has no side effects. If so, preparation emits a warning and SIRGrad applies
the method once per direction. If that check fails or the rule supports only other widths,
SIRGrad reports an error for an explicit batch. A tuple of directions passed to
`DI.pushforward` always specifies the width.

For a dense gradient, `AutoSIRGradForward()` lets SIRGrad choose the width. If a rule requires
a different width, preparation retries with compatible widths up to 12 and at most the input
length. It prefers fewer passes, then fewer unused directions. For example, with 12 inputs
and methods for widths 4 and 8, SIRGrad chooses 8 and pads the last four directions with zeros.
If the rules have no common width, preparation fails. Setting `chunksize = 12` explicitly
disables this automatic retry.

For potentially active keywords such as `scale = 2.0`, SIRGrad differentiates the Julia body by default,
even when the value is a literal. Only if **all** keywords can safely be treated as constants, declare

```julia
EnzymeRules.inactive_kwarg(::typeof(f), args...; kwargs...) = nothing
```

This declaration also suppresses derivatives through expressions such as `scale = x[2]`.

Some external rules call `EnzymeCore.make_zero` on arrays. Load Enzyme.jl for its implementation.

The rules written with `EnzymeRules.@easy_rule` are read like the others, but they only work when Enzyme.jl is loaded:
the code that they run (`EnzymeRules.multiply_fwd_into` and `multiply_rev_into`) is defined in Enzyme.jl, not in
EnzymeCore. Without Enzyme.jl, a call with such a rule fails with a `MethodError`. For SIRGrad alone, write the rule
with `augmented_primal` and `reverse`, or as an `rrule`.

## Functions and types without derivative

```@example rules
log_step(x) = (println("x = ", x); nothing)
EnzymeRules.inactive(::typeof(log_step), args...) = nothing
nothing # hide
```

Concrete structs with no differentiable content can be marked with `EnzymeRules.inactive_type(::Type{MyType}) = true`.
Both are always respected, whatever the options below.

## Choosing the rules

### A warning for the rules of ChainRules

When SIRGrad takes an `rrule` or an `frule` of another package without [`@import_chainrule`](@ref), it warns once for
each function and types of arguments: SIRGrad may differentiate the code of the function, which is often faster. Try
`SIRGrad.@ignore_rules f(::T)`. To keep the rule without the warning, name it with `SIRGrad.@import_chainrule f(::T)`,
or pass `chainrules_warn = false` to the backend:

```julia
AutoSIRGrad(chainrules_warn = false)
AutoSIRGradForward(chainrules_warn = false)
```

The rules of ChainRules.jl itself, used in the code of LinearAlgebra, give no warning.

### For a function: `@import_chainrule` and `@ignore_rules`

When a function has rules in both formats, SIRGrad takes the one of `EnzymeRules`. [`@import_chainrule`](@ref) makes it
take the `rrule` (and the `frule`, if there is one) instead:

```julia
SIRGrad.@import_chainrule MyPkg.f                           # every method of `f`
SIRGrad.@import_chainrule MyPkg.f(::AbstractArray, ::Real)  # these argument types only
```

[`@ignore_rules`](@ref) makes SIRGrad differentiate the code of the function, whatever rules it has:

```julia
SIRGrad.@ignore_rules MyPkg.g
```

### For a package that has rules for other backends

A package chooses what SIRGrad uses in an extension, loaded only with SIRGrad. Its `Project.toml`:

```toml
[weakdeps]
SIRGrad = "92d21c81-0b52-4009-8238-f3f47393780a"

[extensions]
MyPkgSIRGradExt = "SIRGrad"
```

and `ext/MyPkgSIRGradExt.jl`:

```julia
module MyPkgSIRGradExt
using MyPkg, SIRGrad
SIRGrad.@import_chainrule MyPkg.f    # its `rrule`, rather than its rule of `EnzymeRules`
SIRGrad.@ignore_rules MyPkg.g        # no rule: SIRGrad differentiates the code of `g`
end
```

Enzyme and Zygote still use the rules of the package as before.

| For SIRGrad, the package wants | It writes |
| :--- | :--- |
| its rule of `EnzymeRules` | nothing |
| its `rrule`, rather than its rule of `EnzymeRules` | `@import_chainrule f` |
| no rule: the code is differentiated | `@ignore_rules f` |

### For a whole derivative: options of the backend

```julia
AutoSIRGrad(; chainrules_fallback = false)   # no `rrule`, except those named with `@import_chainrule`
AutoSIRGrad(; enzyme_rules = false)          # no rule of `EnzymeRules` from other packages
AutoSIRGradForward(; chainrules_fallback = false, enzyme_rules = false)
```

The rules of SIRGrad and `EnzymeRules.inactive` stay. With `DI.SecondOrder` or a Hessian, the options of each backend
apply to its own pass.

## Rules that differentiate their arguments

An `rrule` that takes a [`SIRGradRuleConfig`](@ref) may call `rrule_via_ad`, which comes back to SIRGrad.
