# Developer guide

This page complements [Architecture](@ref) with a code-level map of `SIRGrad.jl`, the workflow for making changes, and the internal invariants every contributor needs to know.

## Core contract

SIRGrad follows one overriding rule: **return a correct derivative or throw a clear error; never return a silently wrong derivative.**

- **Preserve primal semantics.** Differentiation must not silently change the primal's return value, type, axes, side effects, evaluation count, `NaN`/`Inf`/signed-zero behavior, or exception state.
- **Refuse early and explicitly.** Validate before emitting code, mutating inputs, modifying a tape, or storing into a cache. Prefer an explicit `ArgumentError` naming the function, signature, and limitation over an internal `MethodError`.
- **Keep rules general.** A minimal working example reveals a class of problems; implement the general rule or a tight guard with a safe fallback instead of special-casing benchmarks.
- **Optimize after correctness.** Work in order: contract → correctness → targeted tests → inference (`JET` / `test/static.jl`) → allocations → benchmarks.

## Codebase architecture

### Include layering (`src/SIRGrad.jl`)

`src/SIRGrad.jl` loads the package in ordered layers. Keep new files in their layer; some later layers build constant dispatch tables or generate fixed-arity methods from earlier definitions:

1. **Core (`src/core/`)**: types, static-compiler wrappers, placeholders, `KernelArray`, type activity, shadows, shadow-shape validation, cotangents, tape, plan cache, and rule-tracing notes.
2. **Compiler front-end (`src/compiler/`)**: `compiler_compat.jl`, `interpreter.jl`, `opaque_functions.jl`, `boxes.jl`, `early_returns.jl`, `array_loops.jl`.
3. **Static analysis (`src/analysis/`)**: `dependencies.jl` through `analyze.jl`.
4. **Reverse-mode rules (`src/rules/`)**: `rule_system.jl`, `resolution.jl`, `scalar_rules.jl`, `primitives.jl`, `elementwise.jl`, `restored_memory.jl`, `chainrules.jl`, `enzyme_rules.jl`, `import_chainrule.jl`, `array_primitives.jl`, and `arrays/*`.
5. **Reverse-mode compiler and API (`src/reverse/`)**: `run_time.jl` through `api.jl`.
6. **Forward and batched rules (`src/rules/forward/`, `src/rules/batch/`)**.
7. **Shared rules and loop replacements (`src/rules/`)**: `rule_functions.jl`, `broadcast_once.jl`, `vector_changes.jl`, `sparse_writes.jl`, `loops.jl`, linear algebra/spectral/QR/solve rules, `dict_rules.jl`, `float_parts.jl`, `batch/reverse_code.jl`.
8. **Passes referencing layer-7 helpers (`src/compiler/`, `src/analysis/`)**: `call_rewrites.jl`, `derived_functions.jl`, `base_calls.jl`, `thread_loops.jl`, then `effects.jl`, `foreign_calls.jl`, `constant_writes.jl`, `modifying_rules.jl`, `overwritten_globals.jl`. (`call_rewrites.jl` builds `const _REWRITTEN` and `const _LOOPED` at include time.)
9. **Forward-mode compiler and API (`src/forward/`)**, plus `rules/called_functions.jl` and `rules/opaque_calls.jl`.
10. **Lowering (`src/compiler/`)**: `liveness.jl`, `const _STATIC_MAX_ARGS = 64`, `kernel_memory.jl`, `static_closure.jl`, `kernels.jl`, `kernel_tape.jl`, `strict.jl`. (`static_closure.jl` and `kernel_memory.jl` generate fixed-arity methods up to `_STATIC_MAX_ARGS`.)
11. **Tail**: `export`, `find_rules.jl`, `clear_caches.jl`, `extension_interface.jl`, `docstrings.jl`, `compiler_entries.jl` (marks compiler entry points `EnzymeRules.inactive`), and `precompile.jl` (runs `_Workload` and finishes with `clear_plan_cache!()`).

### Core (`src/core/`)

| File | Responsibility |
| :--- | :--- |
| `types.jl` | `ActivityKind`, `Mixed`, `TangentBatch{B,T}`, `AutoSIRGrad`, `AutoSIRGradForward`, `Revolve`, `SIRGradConfig` (17 immutable fields included in cache keys), `TypeRef`, `FuncRef`, `Operand`, `IRKey`, `IRMap`, `Stack`, `Tape`, `TapeLayout`, `CompiledADPlan`, `ADPrep`, `SIRGradRevConfig`, `SIRGradRuleConfig`. |
| `static.jl` | `TypeList`, `TypeMap`, `_Key` (identity equality/hashing), `close_type`, `@generated _with_function` (zero-dispatch identity lookup over closed function tuples), and the centralized open-world `invokelatest` / `invoke_in_world` boundary. |
| `placeholder.jl` | `_placeholder` / `_arbitrary_value`: valid minimal values for unassigned branch/loop variables (respecting `datatype_min_ninitialized`). |
| `kernel_array.jl` | `KernelArray`, `KernelSlice`, `load_packed` (several elements read at once), `kernel_arrays`, `kernel_barrier`, `depends_on_groups`, `is_of_the_item`. |
| `type_activity.jl` | `is_inactive_type`, `classify_type`, `join_activity`, `_is_value_array` (immutable `isbits` arrays like `SVector` not wrapping memory → `ACT_ACTIVE`), `_wraps_memory`, `_is_recursive_type`, `_mixed_storage`. |
| `array_traits.jl` | Single source of truth for CPU vs. GPU array classification: `StorageKind` (`HostStrided`, `HostArray`, `DeviceArray`, `ValueArray`), `StructureKind` (`FullStructure`, `PartialStructure`), `storage_kind`, `combine_storage`, `is_device_array`, `is_host_strided`, and type-closed compile-time `TypeRef` predicates (`has_device_type`, `is_host_strided_type`, `has_host_strided_parent`). |
| `shadows.jl` | `make_shadow`, `zero_shadow!`, `zero_shadow_numbers!`, `_FieldStore` (structural shadow when a mutable field's shadow type differs from its primal type), `MixedCotangent`, `make_shadow_for_view`, `_may_share`. |
| `shadow_form.jl` | `_fits(sh, x)`: validates cached shadow sizes, definedness, `Dict` layout, and aliasing graph (fast zero-alloc tuple check up to 8 objects, else open-addressed `_ObjectPairs`). |
| `cotangents.jl` | `zero_rgrad`, `accumulate_tangent`, `accumulate_tangent!`, `reconstruct_mixed_tangent`, and structural vs. natural cotangent conversion (`PartialMatrix`, `accumulate_natural!`, `_natural`, `_structural`). |
| `tape.jl` | `push_tape!`, `pop_tape!`, `peek_tape`, `sizehint_tape!`, `_acquire_shadow!` (`_ScratchArray` pool), bulk counted-loop indexing (`_advance_tape!`, `_retreat_tape!`, `_store_entry!`, `_load_entry`), `_Interleaved`, `reset!`, `checkpoint_ptrs`, `restore_ptrs!`. |
| `cache.jl` | `_PLAN_CACHE_LOCK`, `_PLAN_CACHE`, `_CLOSURE_SOURCES`, `_DERIVATIVE_CALLS`, `_scan_rule_world`, `_entry_is_valid`, and `CodeInstance` dependency propagation (`@_collect_cis`). |
| `rule_notes.jl` | `ScopedValue`s powering `find_rules(...; recursive = true)` and rule tracing. |

### Compiler front-end and lowering (`src/compiler/`)

- **`compiler_compat.jl`**: Isolates Julia 1.13 vs. 1.14 internals (`Core.BindingPartition` vs. `GlobalRef`, `Expr(:(=), GlobalRef, val)` ↔ `Core.setglobal!(..., :release)`, `:invoke_modify` stripping, `lower_to_ir`, `make_misty_closure`).
- **`interpreter.jl`**: `SIRGradInterpreter <: Compiler.AbstractInterpreter` with `SIRGradCacheOwner` (partitioned by mode, options, rule world, box types, overlay). Blocks inlining of primitives and rules (`should_block_inlining`), forces inlining of `@threads` bodies and device helpers with local memory/barriers, and captures `StructuredIRCode` via pinned `Ref` entry points (`_IR_METHOD`, `_DEPENDENCY_METHOD`, `_STRUCT_METHOD`).
- **Pre-AD IR rewrites**:
  - `opaque_functions.jl`: wraps known `Core.OpaqueClosure` callees in `_OpaqueFunction{id,O}` so caching distinguishes closures by code.
  - `boxes.jl`: recovers types of `Core.Box` variables (up to 8 rounds, 3 union members) into `config.boxes` and emits user diagnostics (`boxes_warn`).
  - `early_returns.jl`: lifts `ReturnNode`/`BreakOp`/`ContinueOp` inside non-tail `IfOp`s into `YieldOp` flags so forward and reverse tape operations stay synchronized.
  - `array_loops.jl`: rewrites `for v in arr` loops into counted `ForOp`s (`_count_array_loops!`) and hoists loop-invariant expressions (`_hoist_invariants!`).
  - `call_rewrites.jl`, `base_calls.jl`, `derived_functions.jl`, `thread_loops.jl`: rewrite recognized Base calls, broadcasts, reductions, splats, and `Threads.threading_run` into structured loops, `_Derived` elementwise wrappers, or `_run_loop`.
- **Lowering and targets**:
  - `liveness.jl`: `_prune_ad!` eliminates dead carries/outputs/statements while preserving side effects and tape ops; `_derivative_closure` builds primal-dropped `gradient_mc` / `tangent_closure`.
  - `static_closure.jl`: `static_prep` turns `Core.OpaqueClosure`s into `_StaticClosure{ID,A,R}` singletons backed by `@generated` code for `juliac --trim=safe`, rejecting dynamic dispatch and unsupported captures up front.
  - `strict.jl`: opt-in IR verifier controlled by `ENV["SIRGRAD_STRICT"]` (`warn`, `error`, `report`).
  - `kernels.jl`, `kernel_memory.jl`, `kernel_tape.jl`: `@kernel_table` overlay tables, device local/private memory slicing, forward-mode `kernel_derivative`, and reverse-mode `kernel_passes` / `record_kernel` (static `_SingleRecord` for loop-free stacks, speculative atomic capacity hint with rollback on overflow for looped kernels, bounded task-local workspace pools).

### Static analysis (`src/analysis/`)

`analyze_structured_ir` (`analyze.jl`) runs on a `StructuredIRCode` and its immutable `_AnalysisIndex` (`dependencies.jl`, shared with forward mode):

1. **Interprocedural call effects (`effects.jl`)**: `collect_call_effects` computes `mutated_args`, `returned_args`, and `closed_args`, falling back conservatively on indirect calls, unknown `foreigncall`/`llvmcall`, and recursion.
2. **Memory roots (`memory_roots.jl`)**: `_MemoryRoots` (using the monotone `_ForwardFact` worklist in `dataflow.jl`) maps each SSA and `BlockArgument` to reachable `IRKey` roots and links readers/writers across aliases.
3. **Forward activity and backward usefulness (`activity.jl`)**: `_Activities` propagates `ActivityKind`; `_check_new_opaque_closures` rejects active captures in `:new_opaque_closure`; `_Usefulness` walks backward from returns and useful mutations and downgrades dead values to `ACT_CONST`.
4. **Recorded values (`recorded_values.jl`)**: identifies primal values required by reverse rules.
5. **Overwrite analysis (`overwrites.jl`)**: orders reads and writes (respecting mutually exclusive `IfOp` branches and enclosing loops) to mark mutations that must be restored (`statements`, `constants`, `restored_targets`) and aliased call arguments (`aliased_calls`).
6. **Compile-time soundness guards**:
   - `foreign_calls.jl`: `_check_lost_derivatives` rejects unknown `foreigncall`, `llvmcall`, atomic updates, `Task` creation, `task_local_storage`, `reinterpret` writes, `bitcast` to floats, and (in reverse) raw pointers, hidden dynamic calls, and activity-hiding abstract types (`Channel`, `AbstractLock`).
   - `constant_writes.jl`: `_MemoryFlow` / `_check_constant_writes` / `_check_forward_writes` reject active writes into unshadowed memory (`DI.Constant`, captures, globals, task memory) that can be read later or escape.
   - `overwritten_globals.jl`: saves and restores the final state of mutated globals that were read by an earlier reverse step.
   - `modifying_rules.jl`: automatically disables a `ChainRules.rrule` when it mutates a non-constant argument or returns an alias that is mutated afterwards.

### Reverse mode (`src/reverse/`)

`compile_ad_plan_by_type` (`compile.jl`) captures, rewrites, analyzes, calls `differentiate_structured_ir` (`transform.jl`), lowers to `fwds_mc` / `rev_mc` / `gradient_mc`, and caches a `CompiledADPlan`.

- **Calling conventions**:
  - `fwds_mc(tape, f, a1..aN, s1..sN) -> y`
  - `rev_mc(tape, dret, f, a1..aN, s1..sN) -> Tuple{g1..gN}`
- **Forward & reverse emission**: `forward_pass.jl`, `reverse_pass.jl`, `control_flow.jl`, `shadow_flow.jl`, `builder.jl`, `statements.jl`, `strategies.jl`, `call_support.jl`, `value_types.jl`, `run_time.jl`.
  - A single `TapeLayout` is shared between `_forward_pass` and `_reverse_pass`; push/pop order is strictly LIFO per block and iteration.
  - Counted `ForOp` loops with constant integer step convert per-iteration `push_tape!`/`pop_tape!` into bulk `_advance_tape!`/`_store_entry!` and `_retreat_tape!`/`_load_entry` (`_index_tape!` / `_index_pops!` in `builder.jl`). Iterations are counted in `Int`, whatever the integers of the loop, whose index keeps its type (`_to_count`, `_to_index`).
- **Rematerialization and checkpointing**: `primal_needs.jl`, `recomputed_values.jl` (up to 32 cheap ops / 4 divisions per recorded value), `rematerialization.jl`, `kernel_values.jl` (aggressive rematerialization for device kernels), `checkpointing.jl` (binomial `Revolve` schedule via `checkpoint_ptrs`/`restore_ptrs!`).
- **Multithreading**: `threads.jl` and `thread_sharing.jl` allocate one sub-tape per thread, reject unsynchronized locks/atomics/`OncePerThread`, classify captured shadows as `:shared` (proven disjoint per-element ownership), `:private` (read-only, privatized and reduced in deterministic order), or `:unknown` (sequential reverse in inverse launch order).
- **Execution (`execute.jl`, `prepare.jl`, `api.jl`)**: `ADPrep` owns reusable `shadows` and `tape`; `_start_shadows!` checks `_fits` and zeroes shadows; `execute_multi_pullback!` replays a single forward pass via `checkpoint_ptrs`/`restore_ptrs!` when `_can_reverse_again(plan)` holds (`!has_overwrites` and no `:sub_tape`/`:single_use_tape`).

### Forward mode (`src/forward/`)

Forward mode compiles a single tape-free `OpaqueClosure` wrapped in `_ForwardClosure`:

```text
oc(f, x1, ..., xn, df, dx1, ..., dxn, true) -> (y, dy)
```

- **Single vs. batched (`width == B`)**: `forward_tangent_type(T, width)` is `Nothing`, `T`, or `TangentBatch{B,T}`. Within a block, `StructTangent` and tuples containing `nothing` stay lazy until materialized at control-flow/call boundaries (`to_tangent` / `to_tangent_batch`).
- **Key modules**: `plans.jl`, `compile.jl`, `emission.jl`, `statements.jl`, `control_flow.jl` (carries expand to `[vals..., active tangents..., defined::Bool flags...]`), `calls.jl` (intrinsics, builtins, rules, small-plan splicing up to 16 straight-line ops, union-splitting up to 4 signatures, dynamic `forward_call` fallback), `call_rewrites.jl`, `opaque_closures.jl` (lock-free 1-slot `_OpaqueFastCache`), `run_time_calls.jl`, `tangent_sums.jl` (`fadd reassoc` in width-1 `ForOp` loops), `threads.jl`, `nested.jl`, `api.jl`.
- **Higher-order AD (`nested.jl`, `opaque_closures.jl`, `rules/opaque_calls.jl`)**: `SIRGradInterpreter` folds `_reverse_plan`, `_forward_plan`, and `_entry_forward_plan` into `CC.Const(plan)` with `_PlanDependencies` invalidation edges. Forward rules exist for all reverse-pass primitives (`Tape`/`Stack`, `make_shadow`, `_save_memory`, `_restore_memory!`, `_record_tasks!`/`_replay_tasks!`, `_run_opaque`) including `_Interleaved` batch tape layout, enabling `F/R`, `F/F`, `R/F`, and `R/R`. When their arguments are not constants, `_looked_up_plan` only gives the type of the plan: inference never enters the compiler of SIRGrad. The tangent of a read of a part of an object (`get_stack`, `_return_shadow`, `_lane_field`, `_reverse_buffer`) is the same read of the tangent (`_forward_linear_read!`), so that no tuple holds whole tapes at higher orders.

### Rules (`src/rules/` and `src/find_rules.jl`)

- **Core interface (`rule_system.jl`)**: `ReverseConfig{Result,Args,Restore}` (`by_value`, `result_by_value`, `must_restore`), `keep`, `augmented_rule`, `reverse_rule`, `result_shadow`, `forward_rule`, `modifies`, `reads_back`, `is_opaque`, `behaves_like` (`SimilarCall`).
- **Single source of scalar truth (`scalar_rules.jl`, `primitives.jl`, `elementwise.jl`)**: shared scalar derivatives, `_singular_product`, and `_Derived` precompiled partial-derivative closures used by both modes and fused CPU/GPU broadcasts.
- **Resolution priority**:
  - *Reverse (`resolution.jl`)*: `:inactive` → `:rule` (SIRGrad/extension/GPU; overridden by `@import_chainrule` on non-GPU) → `:enzyme` on `Core.kwcall` → *(for immutable arrays / struct numbers: only `@import_chainrule`, `:enzyme`, or `:recurse`)* → `:primitive` → `@ignore_rules` (`:recurse`) → `@import_chainrule` → `:enzyme` → `:chainrule` fallback → `:recurse`.
  - *Forward (`forward/resolution.jl`)*: `:inactive` → `:enzyme` on `Core.kwcall` → `:rule` (`has_forward_rule`) → *(when `config.reverse_rules`: transposed reverse rule)* → `@ignore_rules` → `@import_chainrule` → `:enzyme` → `:chainrule` → `:recurse`.
- **Structural array tangents**: `_is_computed_array_call` guards generic element rules in both modes. Reverse mode also leaves them out for value arrays such as `SVector`, which have no shadow to write in (`_is_immutable_array_call`). The check follows the parent of the standard wrappers, which define `setindex!` even when their parent computes its elements. An array of a package with its own `iterate` counts too, since rules read the elements in the order of the indices. `has_rule` and `has_forward_rule` leave out the rules of SIRGrad that read elements, and keep those of packages and those that handle the array as an object. Then `_structural_rule` checks explicit ChainRules imports and EnzymeRules before recursing. Forward also accepts user-defined `frule` methods when fallback is enabled. A configured rule that reads elements must differentiate the reads when `needs_structural_read` holds. The OhMyThreads extension lets the scheduler choose between indexing and iteration.
- **Results that compute their elements**: when a function returns such an array, `pushforward`, `pullback` and `jacobian` give or take the derivatives of its elements (`_elements`). The preparation makes this choice.
- **Domain rules**: `array_primitives.jl`, `arrays/*` (CPU fused single-pass broadcast reverse, GPU broadcasts/reductions/indexing/linalg/structure), `factorization_rules.jl`, `solve_rules.jl`, `qr_rules.jl`, `spectral_rules.jl`, `spectral_functions.jl` (Daleckii-Krein), `dict_rules.jl`, `vector_changes.jl`, `sparse_writes.jl`, `loops.jl`, `broadcast_once.jl`, `base_functions.jl`, `float_parts.jl`, `called_functions.jl`, `opaque_calls.jl`, `forward/*`, `batch/*`, `chainrules.jl`, `enzyme_rules.jl`.

### Package extensions (`ext/`) and `src/extension_interface.jl`

| Extension | Weakdeps | Owns |
| :--- | :--- | :--- |
| `SIRGradDifferentiationInterfaceExt` | `DifferentiationInterface` | `AutoSIRGrad` / `AutoSIRGradForward` DI preparations, contexts, batch sizing, object forward gradients, second-order hooks, `static_prep` over `DI.Prep`, precompile workload. |
| `SIRGradKernelInterfaceExt` | `KernelInterface`, `Atomix` | `@kernel_table DEVICE` overlays, device intrinsics/shuffles/reductions/atomics, forward & reverse `KI.Kernel` launch rules. |
| `SIRGradKernelAbstractionsExt` | `KernelAbstractions` (≥ 0.10.9), `KernelInterface`, `Atomix` | `KA.@kernel` launch differentiation, `@private` `Scratchpad` overlay, `DynamicCheck` normalization, fixed workgroup sizing. |
| `SIRGradAcceleratedKernelsExt` | `AcceleratedKernels`, `KernelAbstractions`, `KernelInterface`, `Atomix` | `_PlanBackend <: KA.Backend` adapter given to AK in the place of the back end: AK chooses its kernels, and each launch and `copyto_on!` runs with its derivatives when AK asks for it. Also the rule of its packed reads (`vload`). |
| `SIRGradOhMyThreadsExt` | `OhMyThreads` | Forward, reverse, and forward-over-reverse rules for `tmap`/`tmap!`/`tmapreduce`/`tforeach` with chunk-overlap detection and deterministic reduction order. |
| `SIRGradComponentArraysExt` | `ComponentArrays` | `@ignore_rules` declarations so SIRGrad differentiates `ComponentArray` operations directly instead of Zygote-oriented ChainRules. |

All non-exported `SIRGrad` symbols used by `ext/` must be listed in `SIRGrad._EXTENSION_INTERFACE` (`src/extension_interface.jl`). `test/contracts.jl` scans `ext/` and enforces exact set equality.

## How to work in SIRGrad

### Adding a rule

1. **Read-only reverse rule**: implement `keep(cfg::ReverseConfig, ::typeof(f), y, args)` (copy anything that may be mutated before the reverse pass) and `reverse_rule(cfg::ReverseConfig, ::typeof(f), dy, kept, args, shadows)` (accumulate into non-`nothing` `shadows[k]` and return cotangents where `by_value(cfg, k)` is true, `nothing` otherwise).
2. **Mutating reverse rule**: declare `modifies(::typeof(f)) = (positions...)` (or `(f, argtypes)`), optionally `reads_back(f, argtypes) = false`, and implement `augmented_rule(cfg, ::typeof(f), args, shadows) -> (y, dy, kept)` plus `reverse_rule` restoring mutated arguments when `must_restore(cfg, k)` is true.
3. **Higher-order / opaque effects**: declare `behaves_like(f, argtypes) = SimilarCall(...)` if `f` invokes a callback argument, or `is_opaque(f, argtypes) = true` if its body cannot be analyzed (the rule then owns constant-write validation).
4. **Forward rule**: implement `forward_rule(::typeof(f), xs::Tuple{...}, dxs::Tuple) -> (y, dy)`. If `f` mutates arguments or should avoid `B` primal evaluations, **also** implement `forward_rule(::Val{B}, ::typeof(f), xs, dxs)`. Use `forward_rule(config::SIRGradConfig, ...)` with `called_derivative` for higher-order callbacks.
5. **Avoid altering Base dispatch globally**: when rewriting a `Base` call, route `rewrite_calls!` / `_rewrite_forward_calls!` to an internal helper (`_my_op`) and attach rules to the helper.

### Adding a cache

Every global cache has a single owner file that defines `_clear_<name>!()` and registers it in `clear_plan_cache!()` (`src/clear_caches.jl`). Currently there are 11 registered clear hooks (`_clear_plans!`, `_clear_call_effects!`, `_clear_called_effects!`, `_clear_memory_summaries!`, `_clear_forward_plans!`, `_clear_opaque_plans!`, `_clear_opaque_codes!`, `_clear_forward_rules!`, `_clear_static_closures!`, `_clear_device_code!`, `_clear_known_kernels!`).

- **Cache keys** must include every option that changes generated code (`config`, `world`, activities/mask, rule world).
- **Lock order**: `_PLAN_CACHE_LOCK` may acquire `_STATIC_LOCK` (e.g. during `clear_plan_cache!()`); never acquire `_PLAN_CACHE_LOCK` while holding `_STATIC_LOCK`. Keep user reflection (e.g. `number_types`) outside `_PLAN_CACHE_LOCK`.
- **Never reuse monotonic IDs**: `_LAST_OPAQUE_ID` and `_STATIC_SRCS` are intentionally not reset by `clear_plan_cache!()` because live `_OpaqueFunction{id}` / `_StaticClosure{ID}` types may still reference them.

### Running tests and quality checks

Use Julia 1.14 (`+beta+opt` via `juliaup`) for fast local iteration; re-run affected tests on Julia 1.13 whenever changing compiler internals or fixing 1.13-specific failures.

```bash
# Single test file (from test/groups.jl)
julia +beta+opt --project=test test/runtests.jl contracts.jl

# Multiple files in parallel (bounds checking enabled, per-file logs)
julia +beta+opt test/files.jl jobs=8 contracts reverse solve_linear_first_order

# Full CI groups in parallel
julia +beta+opt test/parallel.jl 1 6

# Specialized environments and checks
julia +beta+opt --project=test test/aqua.jl
julia +beta+opt --project=test test/static.jl
julia +beta+opt --project=test/jet test/jet/runtests.jl
julia +beta+opt --project=test/kernels test/kernels/runtests.jl
julia +beta+opt --project=test test/runtests.jl juliac
```

When adding a new test file, register it in `test/groups.jl` (aiming for ≤ 80 s per file). `check_ci_groups()` verifies that `.github/workflows/ReusableTest.yml` lists the same group numbers as `GROUPS`.

For extra runtime IR diagnostics on generated closures, set `SIRGRAD_STRICT=warn`, `error`, or `report` (with optional `SIRGRAD_STRICT_REPORT=/path/to/file`).

### Formatting, linting, and CI

- **Julia formatting**: pinned to **`JuliaFormatter@1.0.62`** (`.JuliaFormatter.toml`, `style = "sciml"`, `indent = 4`, `margin = 92`). Do **not** format with JuliaFormatter v2, which produces different output and fails CI.
- **Pre-commit (`Lint.yml`)**: runs `julia-formatter` (`v1.0.62`), `markdownlint-fix`, `yamlfmt`, `yamllint`, `check-toml`/`json`/`yaml`, `file-contents-sorter` on `.JuliaFormatter.toml`, LF line endings, and `lychee` link checking.
- **CI workflows**:
  - `TestOnPRs.yml`: runs all 8 groups + `jet` + `kernels` on Julia `pre`, plus `DI integration` (Julia `1.13.0`), `JET`, `Static`, and `Aqua` on Julia `1.13`.
  - `Test.yml`: on pushes to `main`/tags, runs `ReusableTest.yml` on Julia `1.13` (with Codecov) and `pre`, plus `juliac --trim=safe` binaries.
  - `Docs.yml`: runs doctests and `docs/make.jl` on Julia `1.13`.
  - `Benchmark.yml`: runs `AirspeedVelocity.jl` and `benchmark/check.jl` on PRs touching `src/`, `ext/`, `benchmark/`, or `Project.toml`.

## Things to know (invariants and gotchas)

### Static compiler boundary (`src/core/static.jl`, `test/static.jl`, `test/jet`)

- Compiler code must stay type-closed and free of unintended dynamic dispatch. Never store raw `Type`, `Function`, or `Any` in compiler structs when `TypeRef`, `FuncRef`, `Operand`, `TypeList`, `TypeMap`, or `_Key` is appropriate.
- Dispatch over closed sets of functions uses `@generated _with_function` (comparing by `===`) rather than runtime dispatch.
- Every open-world call (`invokelatest`, `invoke_in_world`, etc.) lives at the bottom of `src/core/static.jl` (or `src/forward/run_time_calls.jl`). `test/jet/runtests.jl` pins their exact counts per file and checks zero dynamic dispatch on all compiler entry points. It also reads the rules (`test/jet/rules.jl`), with the concrete types of the calls that SIRGrad emits: a rule whose result has no concrete type gives the next order a code without types. Fix the rule rather than add an exception.

### Julia 1.13 / 1.14 and `Core.OpaqueClosure` quirks

- **Non-singleton `Tape` and `_ForwardClosure`**: `Tape` holds a dummy `_unboxed::Bool` field and `_ForwardClosure` appends a trailing `true` argument to work around Julia 1.13 ABI miscompilations of `OpaqueClosure`s with no unboxed arguments.
- **Global bindings on 1.14**: `IRStructurizer.copy` would deep-copy non-`isbits` `Core.BindingPartition` literals; `_preserve_partition_identity` keeps mutable globals as `GlobalRef` through differentiation, and `_lower_global_assignments!` converts `Expr(:(=), GlobalRef, val)` to `Core.setglobal!(..., :release)` because 1.14 OC inference rejects direct `GlobalRef` assignment.
- **Eager `OpaqueClosure` compilation**: `make_misty_closure` checks `_oc_return_consistent` and falls back to `do_compile = false` when an eagerly compiled non-concrete OC disagrees with its return-type parameter. `liveness.jl` (`_rebuild_zero_capture`) avoids bare unreferenced constant-zero captures that allocate on hot paths.
- **Pinned compiler entry points**: `interpreter.jl` invokes `_IR_METHOD[]`, `_DEPENDENCY_METHOD[]`, and `_STRUCT_METHOD[]` via `Ref`s to avoid constant-propagation loops and isolate AD from optimizer invalidations.
- **`WhileOp` invariant**: `IRStructurizer` matches `before.args` and `after.args` positionally; `ConditionOp` must forward `before.args` in exact identity order (`_check_while_loops` in `compiler_compat.jl` and `liveness.jl`).

### World-age and invalidation

- `_scan_rule_world` tracks the maximum `primary_world` across all 19 rule/predicate functions.
- `_entry_is_valid` checks `rule_world <= entry.world <= world`, checks `min_world <= world <= max_world` on every collected `CodeInstance`, and re-verifies `_only_method` when `world > entry.world` to catch method shadowing that does not invalidate `invoke`-callable CIs.

### Memory, aliasing, and cotangents

- **Zeroing order**: never zero an object and return it as if it still held the old value. `_clean_shadow!` runs *after* reversing the defining statement (`zero_shadow!` for `:shadow_alloc`, `zero_shadow_numbers!` for `:shadow_struct` to avoid wiping referenced shadows, nothing for `:shadow_alias`).
- **Overlapping buffers**: in-place reverse rules restore `saved` before reading overlapping views and copy before zeroing when `_root_parent(ddst) === _root_parent(dsrc)`. Forward in-place entry points validate `_check_forward_buffers` before `reset_tangent`.
- **Structural vs. natural cotangents**: shadows of `PartialMatrix` types (`Symmetric`, `Hermitian`, `Diagonal`, triangular, tridiagonal, sparse) store derivatives w.r.t. *stored* entries; rules produce *natural* cotangents. Convert at boundaries with `accumulate_natural!`, `_natural`, and `_structural`. `_UnitTriangular` tangents carry `0` (not `1`) on the logical diagonal.
- **Possibly `#undef` values**: forward mode tracks definedness explicitly via `_DefFlag` in `FwdEnv.defined` and guards `to_tangent` with `_emit_guarded_to_tangent!`; reverse mode uses `_UNASSIGNED` to distinguish `#undef` from an assigned `nothing`.

### Numerical and dispatch pitfalls

- **Guarding `0 * Inf` without breaking second derivatives**: `_singular_product(J, d)` only suppresses `J * d` when `d == 0 && !isfinite(J)`. When `J` is finite, keep `J * d` so differentiating a second time w.r.t. `d` yields `J` rather than `0`. Remember that `ifelse` evaluates both branches; neutralize singular coefficients before multiplying (e.g. `x^p` at `p == 0`).
- **`Bool <: Integer`**: boolean masks (`AbstractArray{Bool}`) must always be dispatched before integer index paths.
- **Compile-time parameters & constprop**: encode compile-time configuration in types (`Val(B)`, `Val(Mask)`, `Val(NeedSave)`) on hot paths; conversely, mutually recursive forward-compiler functions use `Base.@constprop :none` to prevent inference blow-up.
- **Broadcast argument cap**: broadcasts exceeding `_MAX_KERNEL_ARGS = 32` primal+tangent operands are automatically split by `_limit_args` / `_limit_args_batch`.
