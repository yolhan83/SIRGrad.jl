#=============================================================================
 Kernels in reverse mode

 The forward pass of a kernel and its reverse pass are two kernels, launched one after the other. What the first one records
 stays in the memory of the device: each stack of the tape is an array, with a column of entries for each item. A kernel cannot
 make an array longer, so the number of entries is known before the launch. Without a loop, each record is made at most once.
 With one, the forward pass first runs on copies of the arrays that it writes, and only counts.

 Items that read the same entry of an array add to the same entry of its shadow: these sums are atomic.
=============================================================================#

struct KernelStack{E,D<:AbstractVector{E},C<:Union{Nothing,AbstractVector}}
    data::D
    data_offset::Int      # 0-based element offset of this stack in its shared per-eltype `data` buffer
    count::C              # shared counts buffer (with optional overflow flag at end), or `nothing` for a single record
    count_offset::Int     # 0-based offset of this stack's `items` counters in `count`
    overflow::Int         # index of the overflow flag in `count`, or 0 when not checking overflow
    item::Int
    items::Int
    capacity::Int         # of each item. Entries beyond are counted (and flagged if `overflow != 0`), not written.
end
function KernelStack(data::D, count::C, count_offset::Int, overflow::Int,
        item::Int, items::Int, capacity::Int) where {E,D<:AbstractVector{E},C}
    return KernelStack{E,D,C}(data, 0, count, count_offset, overflow, item, items, capacity)
end
Adapt.@adapt_structure KernelStack

# Compact per-stack descriptors referencing a shared per-eltype buffer `B` in `KernelTape.buffers`.
struct _SingleSlot{B,C}
    data_offset::Int
end
struct _DynamicSlot{B}
    data_offset::Int
    slot::Int32
    capacity::Int32
end

# Shared tape header passed once per kernel launch; `_tape_of_item` rebuilds thread-local `KernelStack`s in registers.
struct KernelTape{S<:Tuple,B<:Tuple,C<:Union{Nothing,AbstractVector}}
    stacks::S
    buffers::B
    count::C
    items::Int
    overflow::Int
end
Adapt.@adapt_structure KernelTape

# The tapes of the calls of a function: they are used in the order of a stack, and follow each other in the same arrays
struct KernelSubtapes{S<:Tuple}
    stacks::S
end
Adapt.@adapt_structure KernelSubtapes

@inline _of_item(s::KernelStack, i::Int) = KernelStack(
    s.data, s.data_offset, s.count, s.count_offset, s.overflow, i, s.items, s.capacity)
@inline _of_item(s::_SingleSlot{B,C}, buffers::Tuple, count, items::Int, overflow::Int,
i::Int) where {B,C} = KernelStack(
    buffers[B], s.data_offset, nothing, 0, 0, i, items, C)
@inline _of_item(s::_DynamicSlot{B}, buffers::Tuple, count, items::Int, overflow::Int,
i::Int) where {B} = KernelStack(
    buffers[B], s.data_offset, count, Int(s.slot) * items, overflow, i, items, Int(s.capacity))
@inline _of_item(s::KernelSubtapes, buffers::Tuple, count, items::Int, overflow::Int,
i::Int) = KernelSubtapes(
    _map_tuple(x -> _of_item(x, buffers, count, items, overflow, i), s.stacks))
@inline _tape_of_item(t::KernelTape, i::Int) = Tape(
    _map_tuple(s -> _of_item(s, t.buffers, t.count, t.items, t.overflow, i), t.stacks))

@inline _stack_ptr(s::KernelStack)::Int = @inbounds s.count[s.count_offset + s.item] % Int
@inline _set_ptr!(s::KernelStack{E,D,C}, n::Int) where {E,D,C} = (@inbounds s.count[s.count_offset + s.item] = n %
                                                                                                               eltype(C);
nothing)
@inline _place(s::KernelStack, k::Int) = s.data_offset + (k - 1) * s.items + s.item
# All work-items signal the same flag. The host checks it only after the launch completes.
function device_overflow! end
@inline function _write_entry!(s::KernelStack{E}, k::Int, x) where {E}
    if k <= s.capacity
        @inbounds s.data[_place(s, k)] = convert(E, x)
    elseif s.overflow != 0
        device_overflow!(s.count, s.overflow)
    end
    return nothing
end
@inline function push_tape!(s::KernelStack, x)
    k = _stack_ptr(s) + 1
    _set_ptr!(s, k)
    return _write_entry!(s, k, x)
end
@inline function pop_tape!(s::KernelStack)
    k = _stack_ptr(s)
    _set_ptr!(s, k - 1)
    return @inbounds s.data[_place(s, k)]
end
# A single record: its place is known, and it is only read back where it was made
const _SingleRecord{E,D<:AbstractVector{E}} = KernelStack{E,D,Nothing}
@inline push_tape!(s::_SingleRecord{E}, x) where {E} = (@inbounds s.data[s.data_offset + s.item] = convert(
    E, x);
nothing)
@inline pop_tape!(s::_SingleRecord) = @inbounds s.data[s.data_offset + s.item]
@inline peek_tape(s::_SingleRecord) = @inbounds s.data[s.data_offset + s.item]
@inline peek_tape(s::KernelStack) = @inbounds s.data[_place(s, _stack_ptr(s))]
@inline sizehint_tape!(s::KernelStack, n::Int) = s
@inline function _advance_tape!(s::KernelStack, n::Int)::Int
    base = _stack_ptr(s)
    next = base + n
    _set_ptr!(s, next)
    next > s.capacity && s.overflow != 0 && device_overflow!(s.count, s.overflow)
    return base
end
@inline function _retreat_tape!(s::KernelStack, n::Int)::Int
    base = _stack_ptr(s) - n
    _set_ptr!(s, base)
    return base
end
@inline _tape_data(s::KernelStack) = s
@inline function _store_entry!(
        s::KernelStack, base::Int, lo::Int, iv::Int, st::Int, x)
    return _write_entry!(s, _entry_index(base, lo, iv, st), x)
end
@inline _load_entry(s::KernelStack, base::Int, n::Int, k::Int) = @inbounds s.data[_place(
    s, base + n - k)]

@inline _acquire_subtape!(s::KernelSubtapes, layout) = Tape(s.stacks)
@inline pop_tape!(s::KernelSubtapes) = Tape(s.stacks)
@inline sizehint_tape!(s::KernelSubtapes, n::Int) = s
@inline _advance_tape!(::KernelSubtapes, n::Int)::Int = 0
@inline _retreat_tape!(::KernelSubtapes, n::Int)::Int = 0
@inline _tape_data(s::KernelSubtapes) = s
@inline _load_entry(s::KernelSubtapes, base::Int, n::Int, k::Int) = Tape(s.stacks)

# Collect distinct stack element types, their total element counts, and the number of dynamic counter slots.
function _plan_kernel_tape!(::Type{Tape{S}}, items::Int, capacities, fixed_caps,
        eltypes::Vector{DataType}, totals::Vector{Int}, buf_idx::IdDict{Any,Int},
        nslots::Base.RefValue{Int}) where {S}
    for k in 1:fieldcount(S)
        E = eltype(fieldtype(fieldtype(S, k), :data))
        capacity = capacities === nothing ? nothing : capacities[k]
        fc = fixed_caps === nothing ? nothing : fixed_caps[k]
        if E <: Tape
            _plan_kernel_tape!(
                E, items, capacity, nothing, eltypes, totals, buf_idx, nslots)
        else
            isbitstype(E) || throw(ArgumentError(
                "SIRGrad cannot differentiate this kernel in reverse mode: a value of type `$E` cannot be kept on the device."))
            idx = get!(buf_idx, E) do
                push!(eltypes, E)
                push!(totals, 0)
                return length(eltypes)
            end
            if fc isa Int && fc <= 1
                totals[idx] += fc * items
            else
                n = capacity === nothing ? 0 : capacity::Int
                totals[idx] += n * items
                nslots[] += 1
            end
        end
    end
    return nothing
end

function _build_kernel_tape(::Type{Tape{S}}, items::Int, capacities, fixed_caps,
        buf_idx::IdDict{Any,Int}, offsets::Vector{Int}, slot::Base.RefValue{Int}) where {S}
    return ntuple(fieldcount(S)) do k
        E = eltype(fieldtype(fieldtype(S, k), :data))
        capacity = capacities === nothing ? nothing : capacities[k]
        fc = fixed_caps === nothing ? nothing : fixed_caps[k]
        E <: Tape && return KernelSubtapes(
            _build_kernel_tape(E, items, capacity, nothing, buf_idx, offsets, slot))
        idx = buf_idx[E]
        off = offsets[idx]
        if fc isa Int && fc <= 1
            offsets[idx] = off + fc * items
            return _SingleSlot{idx,fc}(off)
        end
        n = capacity === nothing ? 0 : capacity::Int
        offsets[idx] = off + n * items
        s = slot[]
        slot[] = s + 1
        return _DynamicSlot{idx}(off, Int32(s), Int32(n))
    end
end

"""
    kernel_tape(allocate, T, items, capacities, fixed_caps = nothing; check_overflow = false) -> (tape, counts)

The stacks of a tape of type `T` for the items of a launch, together with their shared `Int32` counter buffer (`nothing` if no stack
needs a counter). `allocate(E, n)` gives an array of the back end. All stacks sharing an element type share one device buffer.
Without `capacities` dynamic stacks only count. `fixed_caps`: per-stack static capacity (`Int` when recorded outside loops,
`nothing` otherwise). `check_overflow`: append a 1-element overflow flag to `counts`, set by the device if any dynamic entry
exceeds its capacity.
"""
function kernel_tape(allocate::F, ::Type{T}, items::Int, capacities,
        fixed_caps = nothing; check_overflow::Bool = false) where {F,T<:Tape}
    eltypes = DataType[]
    totals = Int[]
    buf_idx = IdDict{Any,Int}()
    nslots = Ref(0)
    _plan_kernel_tape!(T, items, capacities, fixed_caps, eltypes, totals, buf_idx, nslots)
    if nslots[] == 0
        counts = nothing
        overflow = 0
    else
        # One shared buffer + one fill! for all dynamic stacks avoids O(nslots) GPU allocations and launches.
        len = nslots[] * items + (check_overflow ? 1 : 0)
        counts = fill!(allocate(Int32, len), 0)
        overflow = check_overflow ? len : 0
    end
    buffers = ntuple(i -> allocate(eltypes[i], totals[i]), length(eltypes))
    slots = _build_kernel_tape(
        T, items, capacities, fixed_caps, buf_idx, zeros(Int, length(eltypes)), Ref(0))
    return KernelTape(slots, buffers, counts, items, overflow), counts
end

"The largest number of entries of an item, for each stack, computed in a single batched reduction."
function tape_counts(t::KernelTape, counts, items::Int)
    if counts === nothing || items == 0
        return _zero_counts(t.stacks)
    end
    nslots = length(counts) ÷ items
    maxima = Array(maximum(reshape(counts, items, nslots); dims = 1))
    return _unpack_counts(t.stacks, maxima)
end
_zero_counts(stacks::Tuple) = map(_zero_counts, stacks)
_zero_counts(s::KernelSubtapes) = _zero_counts(s.stacks)
_zero_counts(::_SingleSlot{B,C}) where {B,C} = C
_zero_counts(::_DynamicSlot) = 0
_unpack_counts(stacks::Tuple, maxima) = map(s -> _unpack_counts(s, maxima), stacks)
_unpack_counts(s::KernelSubtapes, maxima) = _unpack_counts(s.stacks, maxima)
_unpack_counts(::_SingleSlot{B,C}, maxima) where {B,C} = C
_unpack_counts(s::_DynamicSlot, maxima) = Int(maxima[Int(s.slot) + 1])
_overflowed(counts)::Bool = counts !== nothing && Array(@view counts[end:end])[1] != 0

# Collect every SSAValue id referenced inside an IR node
function _foreach_ssa(f, x)
    if x isa Core.SSAValue
        f(x.id)
    elseif x isa Expr
        for a in x.args
            _foreach_ssa(f, a)
        end
    elseif x isa Core.PhiNode
        for v in x.values
            v isa Core.SSAValue && f(v.id)
        end
    elseif x isa Core.GotoIfNot
        x.cond isa Core.SSAValue && f(x.cond.id)
    elseif x isa Core.ReturnNode && isdefined(x, :val)
        x.val isa Core.SSAValue && f(x.val.id)
    end
    return nothing
end

# Per-stack static capacities: `Int` when a stack is only pushed outside loops (never indexed or queried via `_stack_ptr`),
# `nothing` otherwise. Returns `(capacities, fixed_caps)` where `capacities` is a tuple of `Int`s if every stack is fixed,
# or `nothing` if at least one stack is dynamic.
function _tape_capacities(
        fwd::Core.CodeInfo, rev::Core.CodeInfo, ::Type{Tape{S}}) where {S}
    n = fieldcount(S)
    counts = zeros(Int, n)
    for k in 1:n
        eltype(fieldtype(fieldtype(S, k), :data)) <: Tape && (counts[k] = -1)
    end
    # Analyze forward pass: allow only `push_tape!` outside loops and `sizehint_tape!`
    fwd_stacks = Dict{Int,Int}()
    cfg = CC.compute_basic_blocks(fwd.code)
    for (i, x) in enumerate(fwd.code)
        if x isa Expr && x.head === :call
            f = _quoted(x.args[1])
            if f === get_stack
                fwd_stacks[i] = typeof(_quoted(x.args[3])).parameters[1]
                continue
            elseif f === push_tape! && length(x.args) >= 2 && x.args[2] isa Core.SSAValue &&
                   haskey(fwd_stacks, x.args[2].id)
                k = fwd_stacks[x.args[2].id]
                if counts[k] >= 0
                    if _is_in_loop(cfg, CC.block_for_inst(cfg, i))
                        counts[k] = -1
                    else
                        counts[k] += 1
                    end
                end
                # Still check remaining arguments in case another stack SSA escapes as the pushed value
                for j in 3:length(x.args)
                    _foreach_ssa(
                        id -> haskey(fwd_stacks, id) && (counts[fwd_stacks[id]] = -1),
                        x.args[j])
                end
                continue
            elseif f === sizehint_tape! && length(x.args) >= 2 &&
                   x.args[2] isa Core.SSAValue && haskey(fwd_stacks, x.args[2].id)
                continue
            end
        end
        _foreach_ssa(id -> haskey(fwd_stacks, id) && (counts[fwd_stacks[id]] = -1), x)
    end
    # Analyze reverse pass: `_SingleRecord` only supports `pop_tape!` and `peek_tape`
    rev_stacks = Dict{Int,Int}()
    for (i, x) in enumerate(rev.code)
        if x isa Expr && x.head === :call
            f = _quoted(x.args[1])
            if f === get_stack
                rev_stacks[i] = typeof(_quoted(x.args[3])).parameters[1]
                continue
            elseif (f === pop_tape! || f === peek_tape) && length(x.args) >= 2 &&
                   x.args[2] isa Core.SSAValue && haskey(rev_stacks, x.args[2].id)
                for j in 3:length(x.args)
                    _foreach_ssa(
                        id -> haskey(rev_stacks, id) && (counts[rev_stacks[id]] = -1),
                        x.args[j])
                end
                continue
            end
        end
        _foreach_ssa(id -> haskey(rev_stacks, id) && (counts[rev_stacks[id]] = -1), x)
    end
    fixed_caps = ntuple(k -> counts[k] >= 0 ? counts[k] : nothing, n)
    all_fixed = all(c -> c isa Int, fixed_caps)
    return (all_fixed ? fixed_caps : nothing), fixed_caps
end
# Whether the block `b` may run again after itself
function _is_in_loop(cfg::CC.CFG, b::Int)::Bool
    seen, work = BitSet(), copy(cfg.blocks[b].succs)
    while !isempty(work)
        k = pop!(work)
        k == b && return true
        k in seen && continue
        push!(seen, k)
        append!(work, cfg.blocks[k].succs)
    end
    return false
end

#=
 The passes, as they run on the device. `place` holds the context that the function of the kernel receives, if any.
=#

struct KernelForwardPass{P,F}
    pass::P
    f::F
end
Adapt.@adapt_structure KernelForwardPass
@inline function (k::KernelForwardPass)(
        place::Tuple, item::Int, stacks::KernelTape, xs::Tuple, df, dxs::Tuple)
    k.pass(_tape_of_item(stacks, item), kernel_arrays(k.f), place...,
        _map_tuple(kernel_arrays, xs)..., kernel_arrays(df), _map_tuple(
            _ -> nothing, place)...,
        _map_tuple(kernel_arrays, dxs)...)
    return nothing
end

struct KernelReversePass{P,F}
    pass::P
    f::F
end
Adapt.@adapt_structure KernelReversePass
@inline function (k::KernelReversePass)(place::Tuple, item::Int, stacks::KernelTape,
        xs::Tuple, df, dxs::Tuple, sums::Tuple)
    grads = k.pass(_tape_of_item(stacks, item), nothing, kernel_arrays(k.f), place...,
        _map_tuple(kernel_arrays, xs)..., kernel_arrays(df), _map_tuple(
            _ -> nothing, place)...,
        _map_tuple(kernel_arrays, dxs)...)
    _add_numbers!(sums, _without_first(Val(1 + length(place)), grads))
    return nothing
end
# What a profiler shows: the kernel of the program, and which part of its derivative runs
_label(f) = f isa Function ? string(nameof(f)) : string(nameof(typeof(f)))
_label(k::Union{KernelWithMemory,KernelWithTypes}) = _label(k.f)
Base.nameof(k::KernelForwardPass) = Symbol(_label(k.f), " (forward pass)")
Base.nameof(k::KernelReversePass) = Symbol(_label(k.f), " (reverse pass)")
Base.nameof(k::ForwardKernel) = Symbol(_label(k.f), " (derivative)")
@inline _without_first(::Val{N}, xs::Tuple) where {N} = ntuple(
    k -> xs[k + N], Val(fieldcount(typeof(xs)) - N))

# Atomic operations work on numbers of the processor: an element made of several is added part by part.
# Flatten struct fields at compile time without splatting so GPUCompiler never sees `_apply_iterate`.
function _collect_part_exprs!(out::Vector{Any}, expr, @nospecialize(T))
    if T <: Base.IEEEFloat
        push!(out, expr)
    elseif T <: Complex
        push!(out, :(real($expr)))
        push!(out, :(imag($expr)))
    elseif T === Nothing || T <: Integer
        return out
    elseif isstructtype(T)
        for i in 1:fieldcount(T)
            _collect_part_exprs!(out, :(getfield($expr, $i)), fieldtype(T, i))
        end
    end
    return out
end
@inline _parts(x::Base.IEEEFloat) = (x,)
@inline _parts(x::Complex) = (real(x), imag(x))
@inline _parts(::Union{Nothing,Integer}) = ()
@inline @generated function _parts(x::T) where {T}
    isstructtype(T) || return :(())
    exprs = Any[]
    _collect_part_exprs!(exprs, :x, T)
    return Expr(:tuple, exprs...)
end
# Whether an element of type `T` is only made of such numbers, all of one type
function _part_type(@nospecialize(T))
    T <: Base.IEEEFloat && return T
    isstructtype(T) && fieldcount(T) > 0 || return nothing
    Fs = map(_part_type, fieldtypes(T))
    return all(F -> F === Fs[1], Fs) ? Fs[1] : nothing
end
function _is_summable(@nospecialize(T))::Bool
    T <: Base.IEEEFloat && return true
    isbitstype(T) && isstructtype(T) && fieldcount(T) > 0 || return false
    F = _part_type(T)
    return F !== nothing && sizeof(T) % sizeof(F) == 0
end
# Emit `device_atomic_add!` calls using `fieldoffset(T, j)` in bytes so internal padding
# (e.g. SIMD-aligned fields) and `Nothing` cotangent leaves (inactive fields anywhere in the
# struct) always land at the exact memory slot.
function _emit_struct_adds!(stmts::Vector{Any}, data_sym::Symbol, expr,
        @nospecialize(T), @nospecialize(X), @nospecialize(F),
        base_sym::Symbol, byte_offset::Int)
    X === Nothing && return stmts
    sz = sizeof(F)
    if T <: Base.IEEEFloat
        byte_offset % sz == 0 ||
            error("SIRGrad internal error: unaligned field offset $byte_offset for `$F`")
        slot = byte_offset ÷ sz + 1
        push!(stmts,
            :(device_atomic_add!($data_sym, convert($T, $expr), $base_sym + $slot)))
    elseif T <: Complex
        byte_offset % sz == 0 ||
            error("SIRGrad internal error: unaligned field offset $byte_offset for `$F`")
        o1 = byte_offset ÷ sz + 1
        o2 = o1 + 1
        push!(stmts,
            :(device_atomic_add!($data_sym, convert($F, real($expr)), $base_sym + $o1)))
        push!(stmts,
            :(device_atomic_add!($data_sym, convert($F, imag($expr)), $base_sym + $o2)))
    elseif isstructtype(T)
        for j in 1:fieldcount(T)
            FT = fieldtype(T, j)
            FX = fieldtype(X, j)
            off = byte_offset + Int(fieldoffset(T, j))
            _emit_struct_adds!(
                stmts, data_sym, :(getfield($expr, $j)), FT, FX, F, base_sym, off)
        end
    end
    return stmts
end
@inline @generated function _atomic_add_struct!(
        raw_data, x::X, ::Type{T}, i::Int) where {X,T}
    F = _part_type(T)
    F === nothing && return :nothing
    stride = sizeof(T) ÷ sizeof(F)
    stmts = Any[
        :(data = reinterpret($F, raw_data)),
        :(base = (i - 1) * $stride)
    ]
    _emit_struct_adds!(stmts, :data, :x, T, X, F, :base, 0)
    return Expr(:block, stmts..., :nothing)
end
"""
    atomic_add!(a::KernelArray, x, i::Int)

`a[i] += x`, whatever the other items do. When `a` holds the parts of `x`, they are its first elements.
"""
@inline function atomic_add!(a::KernelArray{T}, x, i::Int) where {T}
    T <: Base.IEEEFloat && x isa Number && !(x isa Complex) &&
        return device_atomic_add!(a.data, convert(T, x), i)
    if T <: Base.IEEEFloat
        parts = _parts(x)
        return _add_parts!(a.data, parts, (i - 1) * length(parts))
    end
    return _atomic_add_struct!(a.data, x, T, i)
end
@inline atomic_add!(a::_SliceArray, x, i::Int) = atomic_add!(
    KernelArray(a.data.data), x, a.data.offset + i)
# Unroll part-by-part atomic adds with `@generated` so large isbits structs never hit
# Julia's recursive inlining limit inside GPUCompiler.
@inline @generated function _add_parts!(data, parts::Tuple, start::Int)
    N = fieldcount(parts)
    N == 0 && return :nothing
    stmts = [:(device_atomic_add!(data, convert(eltype(data), parts[$i]), start + $i))
             for i in 1:N]
    return Expr(:block, stmts..., :nothing)
end
"The atomic sum of a back end, for one number. Its method is in the extension for KernelInterface."
function device_atomic_add! end
modifies(::typeof(atomic_add!)) = (1,)
@inline function forward_rule(::typeof(atomic_add!), xs::Tuple, dxs::Tuple)
    atomic_add!(xs...)
    dxs[1] === nothing || dxs[2] === nothing || atomic_add!(dxs[1], dxs[2], xs[3])
    return nothing, nothing
end
@inline function forward_rule(
        ::Val{B}, ::typeof(atomic_add!), xs::Tuple, dxs::Tuple) where {B}
    atomic_add!(xs...)
    dxs[1] === nothing || dxs[2] === nothing ||
        ntuple(b -> atomic_add!(dxs[1].vals[b], dxs[2].vals[b], xs[3]), Val(B))
    return nothing, nothing
end

@inline prim_getindex_rev!(::KernelArray, ::Nothing, idx...) = nothing
@inline prim_getindex_rev!(dA::KernelArray, dy, idx...) = atomic_add!(
    dA, dy, _linear_index(dA, idx...))
@inline _linear_index(dA::KernelArray, i::Integer) = i % Int
@inline _linear_index(dA::KernelArray, i::CartesianIndex) = _linear_index(dA, Tuple(i)...)
@inline _linear_index(dA::KernelArray, idx::Union{Integer,CartesianIndex}...) = _linear_index(
    dA, Tuple(CartesianIndex(idx...))...)
@inline _linear_index(dA::KernelArray, idx::Integer...) = Base._sub2ind(
    size(dA), map(i -> i % Int, idx)...)

# The cotangents of the numbers given to a kernel: each item adds its own
@inline _add_numbers!(::Tuple{}, ::Tuple{}) = nothing
@inline function _add_numbers!(sums::Tuple, grads::Tuple)
    sums[1] === nothing || atomic_add!(kernel_arrays(sums[1]), _parts(grads[1]), 1)
    return _add_numbers!(Base.tail(sums), Base.tail(grads))
end
# `template` with the numbers of `v`
_with_numbers(::Nothing, ::Nothing) = nothing
_with_numbers(template, v) = _with_numbers(template, v, Ref(0))
_with_numbers(x::Base.IEEEFloat, v, i) = oftype(x, v[i[] += 1])
_with_numbers(x::Complex, v, i) = oftype(x, Complex(v[i[] += 1], v[i[] += 1]))
_with_numbers(x::Union{Nothing,Integer}, v, i) = x
@generated function _with_numbers(x::T, v, i) where {T}
    isstructtype(T) || return :x
    fields = [:(_with_numbers(getfield(x, $k), v, i)) for k in 1:fieldcount(T)]
    return T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, T, fields...)
end

#=
 On the host
=#

# Copies of the arrays of a value. Two references to one array give one copy.
struct _ArrayCopies{D<:IdDict}
    copies::D
end
_ArrayCopies() = _ArrayCopies(IdDict{Any,Any}())
_empty_copies() = _ArrayCopies()
is_opaque(::typeof(_empty_copies), ::Type{<:Tuple}) = true
forward_rule(::typeof(_empty_copies), ::Tuple{}, ::Tuple{}) = (_empty_copies(), _empty_copies())
function forward_rule(::Val{B}, ::typeof(_empty_copies), ::Tuple{}, ::Tuple{}) where {B}
    return _empty_copies(), TangentBatch(ntuple(_ -> _empty_copies(), Val(B)))
end
function Adapt.adapt_storage(c::_ArrayCopies, a::AbstractArray)
    isbits(a) ? a :
    get!(() -> copy(a), c.copies, a)
end
function _copy_back!(c::_ArrayCopies)
    for (a, old) in c.copies
        copyto!(a, old)
    end
    return nothing
end
zero_component(::_ArrayCopies) = _ArrayCopies()
_zero_shared(::_ArrayCopies, ::IdDict{Any,Any}) = _ArrayCopies()
reset_tangent(c::_ArrayCopies) = (empty!(c.copies); c)
_is_zero_tangent(c::_ArrayCopies) = isempty(c.copies)
is_opaque(::typeof(_copy_back!), ::Type{<:Tuple}) = true
modifies(::typeof(_copy_back!)) = (1,)
function forward_rule(::typeof(_copy_back!), xs::Tuple{_ArrayCopies}, dxs::Tuple)
    _copy_back!(xs[1])
    dxs[1] === nothing || _copy_back!(to_tangent(xs[1], dxs[1]))
    return nothing, nothing
end
function forward_rule(w::Val{B}, ::typeof(_copy_back!), xs::Tuple{_ArrayCopies},
        dxs::Tuple) where {B}
    _copy_back!(xs[1])
    dxs[1] === nothing ||
        foreach(_copy_back!, to_tangent_batch(w, xs[1], dxs[1]).vals)
    return nothing, nothing
end

# Lock-free speculative capacity hint shared across calls to the same `_KernelPasses`.
# Always verified at runtime via `_overflowed`; a stale or too-small hint safely falls back to counting.
mutable struct _CapacityHint{T}
    @atomic value::T
end
_CapacityHint() = _CapacityHint{Any}(nothing)
EnzymeCore.EnzymeRules.inactive_type(::Type{<:_CapacityHint}) = true

struct _KernelPasses{
    F<:_StaticClosure,R<:_StaticClosure,T<:Tape,C<:Union{Nothing,Tuple},FC<:Tuple,H<:_CapacityHint}
    forward::F
    reverse::R
    capacities::C
    fixed_caps::FC                                 # per-stack static capacity (`Int` or `nothing`)
    writes::Vector{Int}                            # positions among the function and its arguments
    hint::H
end
EnzymeCore.EnzymeRules.inactive_type(::Type{<:_KernelPasses}) = true
function _KernelPasses(forward::F, reverse::R, ::Type{T}, capacities::C, fixed_caps::FC,
        writes::Vector{Int}) where {F,R,T<:Tape,C,FC}
    hint = _CapacityHint()
    return _KernelPasses{F,R,T,C,FC,typeof(hint)}(
        forward, reverse, capacities, fixed_caps, writes, hint)
end
_tape_of(::_KernelPasses{F,R,T}) where {F,R,T} = T
_read_hint(passes::_KernelPasses) = @atomic passes.hint.value
EnzymeRules.inactive(::typeof(_read_hint), args...) = nothing
is_opaque(::typeof(_read_hint), ::Type{<:Tuple}) = true

"""
    kernel_passes(config, methods, unsupported, signature, activities)

The two passes of a kernel, as ordinary functions. The arguments are those of [`kernel_derivative`](@ref), with an activity for the
function and for each argument.
"""
function kernel_passes(
        config::ReverseConfig, methods::KernelMethods, unsupported::Function,
        signature::Type{<:Tuple}, activities::Tuple; aliased::Bool = true)::_KernelPasses
    return _cached_code((:reverse, signature, activities, config, methods, aliased)) do
        _kernel_passes(config, methods, unsupported, signature, activities, aliased)
    end
end
EnzymeRules.inactive(::typeof(kernel_passes), args...) = nothing
EnzymeRules.inactive_kwarg(::typeof(kernel_passes), args...; kwargs...) = nothing
is_opaque(::typeof(kernel_passes), ::Type{<:Tuple}) = true
is_opaque(
    ::typeof(Core.kwcall), ::Type{<:Tuple{NamedTuple,typeof(kernel_passes),Vararg}}) = true
function _kernel_passes(
        config::ReverseConfig, methods::KernelMethods, unsupported::Function,
        signature::Type{<:Tuple}, activities::Tuple, aliased::Bool)
    ad = _derived_config(_child_config(config.ad, aliased, false); overlay = methods)
    signature, target = _host_signature(signature)
    _check_kernel(ad, unsupported, signature)
    for (T, act) in zip(fieldtypes(signature), activities)
        act == ACT_CONST || _check_elements(T)
    end
    _check_lost_writes(TypeRef(signature), activities, ad)
    plan = get_or_compile_plan_by_type(signature, activities, ad)
    forward, reverse = _kernel_code(signature) do
        (_to_static_closure(plan.fwds_mc.oc, target),
            _to_static_closure(plan.rev_mc.oc, target))
    end
    T = _with_device_arrays(plan.tape_type.type, target)
    writes = _call_params(TypeRef(signature), ad, get_world_counter()).mutated
    capacities, fixed_caps = _tape_capacities(
        _static_source(forward), _static_source(reverse), T)
    return _KernelPasses(forward, reverse, T, capacities, fixed_caps, writes)
end
# A value that depends on an argument with a derivative, written in an array without one
function _check_lost_writes(signature::TypeRef, activities::Tuple, config::SIRGradConfig)
    active = BitSet(k for k in eachindex(activities) if activities[k] != ACT_CONST)
    for a in _memory_summary(signature, config, get_world_counter()).accesses
        a.write && a.site.kind == _SITE_ARG && !(Int(a.site.id) in active) &&
            !isdisjoint(a.deps, active) && _throw_lost_in_kernel()
    end
    return nothing
end
_static_source(::_StaticClosure{ID}) where {ID} = _STATIC_SRCS[ID]::Core.CodeInfo
function _check_elements(@nospecialize(T))
    T isa DataType || return nothing
    if T <: KernelArray
        E = eltype(T)
        is_inactive_type(E) || _is_summable(E) ||
            throw(ArgumentError(
                "SIRGrad cannot differentiate a kernel in reverse mode with an array of `$E`: its elements must be made of floating point numbers of one type."))
        return nothing
    end
    isstructtype(T) && Base.isconcretetype(T) && foreach(_check_elements, fieldtypes(T))
    return nothing
end

# Whether two arrays of these values may use the same memory
struct _Roots{V<:Vector}
    found::V
end
Adapt.adapt_storage(r::_Roots, a::AbstractArray) = (isbits(a) || push!(r.found, a); a)
function _may_alias(xs::Tuple)::Bool
    roots = _Roots(Any[])
    foreach(x -> Adapt.adapt(roots, x), xs)
    n = length(roots.found)
    return any(_may_share(roots.found[i], roots.found[j]) for i in 1:n for j in (i + 1):n)
end
function _may_share(a::AbstractArray, b::AbstractArray)::Bool
    (isempty(a) || isempty(b)) && return false
    p, q = map(x -> x isa DenseArray ? pointer(x) : nothing, (a, b))
    p isa Ptr && q isa Ptr &&
        return UInt(p) < UInt(q) + sizeof(b) && UInt(q) < UInt(p) + sizeof(a)
    # The pointers of a GPU are of another kind. Its arrays may tell which memory they use: by default, Julia only knows the object.
    tells(x) = Base.dataids(x) != (UInt(objectid(x)),)
    return !(tells(a) && tells(b)) || Base.mightalias(a, b)
end

"""
    KernelCall(launch, allocate, f, xs, df, dxs, activities)

A call of a kernel in reverse mode. `launch(pass, args)` runs `pass` for each item, with its number, and `allocate(E, n)` gives an
array of the back end. Higher-order forward mode differentiates `record_kernel` and `replay_kernel` directly through `launch`.
"""
struct KernelCall{L,A,F,X<:Tuple,DF,DX<:Tuple,K<:Tuple}
    launch::L
    allocate::A
    f::F
    xs::X
    df::DF
    dxs::DX
    activities::K
end
function with_launch(c::KernelCall, launch::L) where {L}
    return KernelCall(launch, c.allocate, c.f, c.xs, c.df, c.dxs, c.activities)
end
# The call `c` with the memory that the kernel makes.
function call_with_memory(
        c::KernelCall, sites::Vector{_MemorySite}, items::Int, groups::Int)
    isempty(sites) && return c
    xs, dxs = _acquire_memory(c.allocate, sites, items, groups)
    return _add_memory(c, xs, dxs)
end
function _add_memory(c::KernelCall, xs::Tuple, dxs::Tuple)
    return KernelCall(c.launch, c.allocate, KernelWithMemory(c.f), (c.xs..., xs),
        c.df === nothing ? nothing : KernelWithMemory(c.df), (c.dxs..., dxs),
        (c.activities..., ACT_DUPLICATED))
end
# The call `c` with the memory of the call `recorded`, and launched as it was
function _with_memory_of(c::KernelCall, recorded::KernelCall)
    c = with_launch(c, recorded.launch)
    recorded.f isa KernelWithMemory || return c
    return _add_memory(c, recorded.xs[end], recorded.dxs[end])
end
# Inactive metadata wrappers so forward mode never differentiates pool tokens or backend allocators
mutable struct _PoolToken
    key::Union{Nothing,_Key}
    counts::Constant
    _PoolToken(key::Union{Nothing,_Key}, counts::Constant) = new(key, counts)
    _PoolToken(key::Union{Nothing,_Key}, counts) = new(key, Constant(counts))
end
EnzymeCore.EnzymeRules.inactive_type(::Type{_PoolToken}) = true

struct _BackendAllocator{B}
    backend::B
end
EnzymeCore.EnzymeRules.inactive_type(::Type{<:_BackendAllocator}) = true
(a::_BackendAllocator)(E::Type, n::Int) = device_array(a.backend, E, n)

# Task-local pools of reusable GPU workspaces (`(stacks, counts_buf)` and `(mem_xs, mem_dxs)`).
# Task-local storage guarantees each pooled GPU buffer is only reused on the same task/stream (FIFO GPU ordering)
# with zero cross-thread contention. Bounded in size so varying launch sizes cannot grow memory unboundedly.
const _TAPE_POOL_KEY = :_sirgrad_kernel_tape_pool
const _MEM_POOL_KEY = :_sirgrad_kernel_mem_pool
const _MAX_POOLED_PER_KEY = 4
const _MAX_POOL_KEYS = 32

function _tape_pool()
    tls = task_local_storage()
    pool = get(tls, _TAPE_POOL_KEY, nothing)
    if pool === nothing
        pool = Dict{_Key,Vector{Tuple{KernelTape,Any}}}()
        tls[_TAPE_POOL_KEY] = pool
    end
    return pool::Dict{_Key,Vector{Tuple{KernelTape,Any}}}
end

function _memory_pool()
    tls = task_local_storage()
    pool = get(tls, _MEM_POOL_KEY, nothing)
    if pool === nothing
        pool = Dict{_Key,Vector{Tuple{Tuple,Tuple}}}()
        tls[_MEM_POOL_KEY] = pool
    end
    return pool::Dict{_Key,Vector{Tuple{Tuple,Tuple}}}
end

function _acquire_memory(
        allocate::F, sites::Vector{_MemorySite}, items::Int, groups::Int) where {F}
    eltypes = ntuple(k -> sites[k].type.type, length(sites))
    lengths = ntuple(
        k -> prod(sites[k].size) * (sites[k].of_item ? items : groups), length(sites))
    key = _Key((allocate, eltypes, lengths))
    pool = _memory_pool()
    bucket = get(pool, key, nothing)
    if bucket !== nothing && !isempty(bucket)
        xs, dxs = pop!(bucket)
        _zero_memory!(xs)
        _zero_memory!(dxs)
        return xs, dxs
    end
    xs = new_memory(allocate, sites, items, groups)
    return xs, new_shadows(xs)
end
is_opaque(::typeof(_acquire_memory), ::Type{<:Tuple}) = true
function forward_rule(::typeof(_acquire_memory), xs::Tuple, ::Tuple)
    mx, mdx = _acquire_memory(xs...)
    return (mx, mdx), (new_shadows(mx), new_shadows(mdx))
end
function forward_rule(::Val{B}, ::typeof(_acquire_memory), xs::Tuple, ::Tuple) where {B}
    mx, mdx = _acquire_memory(xs...)
    return (mx, mdx),
    (TangentBatch(ntuple(_ -> new_shadows(mx), Val(B))),
        TangentBatch(ntuple(_ -> new_shadows(mdx), Val(B))))
end

function _release_memory!(allocate, xs::Tuple, dxs::Tuple)
    key = _Key((allocate, map(eltype, xs), map(length, xs)))
    pool = _memory_pool()
    bucket = get(pool, key, nothing)
    if bucket === nothing
        length(pool) >= _MAX_POOL_KEYS && empty!(pool)
        pool[key] = Tuple{Tuple,Tuple}[(xs, dxs)]
    elseif length(bucket) < _MAX_POOLED_PER_KEY
        push!(bucket, (xs, dxs))
    end
    return nothing
end

_reset_stacks!(t::KernelTape) = (foreach(_reset_buffer!, t.buffers); nothing)
function _reset_buffer!(data::AbstractVector{E}) where {E}
    !is_inactive_type(E) && _is_summable(E) && fill!(data, _zero_bits(E))
    return nothing
end

function _acquire_tape(passes::_KernelPasses, allocate::F, items::Int, capacities,
        check_overflow::Bool) where {F}
    key = _Key((passes, items, capacities, check_overflow))
    pool = _tape_pool()
    bucket = get(pool, key, nothing)
    if bucket !== nothing && !isempty(bucket)
        pooled_stacks, pooled_counts = pop!(bucket)
        pooled_counts === nothing || fill!(pooled_counts, 0)
        return pooled_stacks, _PoolToken(key, pooled_counts)
    end
    stacks, counts_buf = kernel_tape(
        allocate, _tape_of(passes), items, capacities, passes.fixed_caps; check_overflow)
    return stacks, _PoolToken(key, counts_buf)
end
is_opaque(::typeof(_acquire_tape), ::Type{<:Tuple}) = true
function forward_rule(::typeof(_acquire_tape), xs::Tuple, ::Tuple)
    stacks, token = _acquire_tape(xs...)
    return (stacks, token), (_zero_stacks(stacks), nothing)
end
function forward_rule(::Val{B}, ::typeof(_acquire_tape), xs::Tuple, ::Tuple) where {B}
    stacks, token = _acquire_tape(xs...)
    return (stacks, token),
    (TangentBatch(ntuple(_ -> _zero_stacks(stacks), Val(B))), nothing)
end

function _release_tape!(key::Union{Nothing,_Key}, stacks::KernelTape, counts_buf)
    key === nothing && return nothing
    pool = _tape_pool()
    bucket = get(pool, key, nothing)
    if bucket === nothing
        length(pool) >= _MAX_POOL_KEYS && empty!(pool)
        pool[key] = Tuple{KernelTape,Any}[(stacks, counts_buf)]
    elseif length(bucket) < _MAX_POOLED_PER_KEY
        push!(bucket, (stacks, counts_buf))
    end
    return nothing
end

# What the reverse of a launch needs
struct KernelRecord{C<:KernelCall,P<:_KernelPasses,S<:KernelTape,W<:_ArrayCopies}
    call::C                # with the memory that the kernel makes, see `kernel_memory.jl`
    passes::P
    stacks::S
    written::W             # the old content of the arrays, if the program needs it again (empty otherwise)
    token::_PoolToken      # shared `Int32` counter buffer and pool key, returned to `_tape_pool()` after replay
end
function _release_record!(r::KernelRecord)
    pool_key = r.token.key
    if pool_key !== nothing
        r.token.key = nothing
        _release_tape!(pool_key, r.stacks, r.token.counts.value)
        r.call.f isa KernelWithMemory &&
            _release_memory!(r.call.allocate, r.call.xs[end], r.call.dxs[end])
    end
    return nothing
end
EnzymeRules.inactive(::typeof(_release_record!), args...) = nothing
is_opaque(::typeof(_release_record!), ::Type{<:Tuple}) = true

# Forward-mode tangent bridge for `KernelKept` (mirrors `_OpaqueRecord` in `opaque_calls.jl`):
# inactive in reverse mode, active in forward mode at any order with a 1-step fixed-point rule.
zero_component(::KernelKept) = KernelKept(nothing)
_zero_shared(::KernelKept, ::IdDict{Any,Any}) = KernelKept(nothing)
reset_tangent(::KernelKept) = KernelKept(nothing)
_is_zero_tangent(dk::KernelKept) = dk.record.value === nothing
_wrap_kept(record) = KernelKept(record)
_unwrap_kept(k::KernelKept) = k.record.value
function forward_rule(::typeof(_wrap_kept), xs::Tuple{Any}, dxs::Tuple{Any})
    r = _wrap_kept(xs[1])
    dxs[1] === nothing && return r, nothing
    return r, _wrap_kept(to_tangent(xs[1], dxs[1]))
end
function forward_rule(w::Val{B}, ::typeof(_wrap_kept), xs::Tuple{Any},
        dxs::Tuple{Any}) where {B}
    r = _wrap_kept(xs[1])
    dxs[1] === nothing && return r, nothing
    ds = to_tangent_batch(w, xs[1], dxs[1]).vals
    return r, TangentBatch(map(_wrap_kept, ds))
end
_kept_tangent(r, ::Nothing) = nothing
function _kept_tangent(r, dk::KernelKept)
    r === nothing && return nothing
    dr = _unwrap_kept(dk)
    return dr === nothing ? zero_tangent(r) : dr::typeof(r)
end
function forward_rule(::typeof(_unwrap_kept), xs::Tuple{KernelKept}, dxs::Tuple{Any})
    r = _unwrap_kept(xs[1])
    return r, _kept_tangent(r, dxs[1])
end
function forward_rule(::Val{B}, ::typeof(_unwrap_kept), xs::Tuple{KernelKept},
        dxs::Tuple{Any}) where {B}
    r = _unwrap_kept(xs[1])
    dxs[1] === nothing && return r, nothing
    return r, TangentBatch(map(dk -> _kept_tangent(r, dk), dxs[1].vals))
end

# Runs a pass through the ordinary differentiable launch primitive.
function _run_pass(c::KernelCall, pass, stacks::KernelTape, xs::Tuple, more::Tuple = ())
    return c.launch(pass, (stacks, xs, c.df, c.dxs, more...))
end

# The derivatives of what the stacks hold: other arrays of the same size, with the same counts
function _zero_stacks(t::KernelTape)
    KernelTape(
        t.stacks, map(_zero_buffer, t.buffers), t.count, t.items, 0)
end
function _zero_buffer(data::AbstractVector{E}) where {E}
    # The forward pass writes the tangent of an array of the device before the reverse pass reads it: it has no zero
    return is_inactive_type(E) ? data :
           _is_summable(E) ? fill!(similar(data), _zero_bits(E)) : similar(data)
end
zero_component(t::KernelTape) = _zero_stacks(t)
_zero_shared(t::KernelTape, ::IdDict{Any,Any}) = _zero_stacks(t)
reset_tangent(t::KernelTape) = (_reset_stacks!(t); t)
is_opaque(::typeof(_zero_stacks), ::Type{<:Tuple}) = true
function forward_rule(::typeof(_zero_stacks), xs::Tuple{KernelTape}, ::Tuple)
    return _zero_stacks(xs[1]), _zero_stacks(xs[1])
end
function forward_rule(::Val{B}, ::typeof(_zero_stacks), xs::Tuple{KernelTape},
        ::Tuple) where {B}
    return _zero_stacks(xs[1]), TangentBatch(ntuple(_ -> _zero_stacks(xs[1]), Val(B)))
end

"""
    kernel_activities(config, xs, dxs, first) -> Tuple

The activity of each argument of a kernel, the first being the argument `first` of the call.
"""
kernel_activities(config::ReverseConfig, xs::Tuple, dxs::Tuple, first::Int) = ntuple(
    k -> argument_activity(by_value(config, first + k - 1), xs[k], dxs[k]), length(xs))
EnzymeRules.inactive(::typeof(kernel_activities), args...) = nothing
is_opaque(::typeof(kernel_activities), ::Type{<:Tuple}) = true

"""
    record_kernel(call, config, passes, items, context = 0)::KernelRecord

Forward pass of a kernel for `items` items. `context` is the number of arguments that the function receives before those of the call.
"""
function _zero_memory!(arrays::Tuple)
    for a in arrays
        fill!(a, _zero_bits(eltype(a)))
    end
    return nothing
end
is_opaque(::typeof(_zero_memory!), ::Type{<:Tuple}) = true
modifies(::typeof(_zero_memory!)) = (1,)
function forward_rule(::typeof(_zero_memory!), xs::Tuple{Tuple}, dxs::Tuple)
    _zero_memory!(xs[1])
    dxs[1] === nothing || _zero_memory!(to_tangent(xs[1], dxs[1]))
    return nothing, nothing
end
function forward_rule(w::Val{B}, ::typeof(_zero_memory!), xs::Tuple{Tuple},
        dxs::Tuple) where {B}
    _zero_memory!(xs[1])
    dxs[1] === nothing || foreach(_zero_memory!, to_tangent_batch(w, xs[1], dxs[1]).vals)
    return nothing, nothing
end

function _copied_written(copies::_ArrayCopies, xs::Tuple, writes::Vector{Int}, context::Int)
    return ntuple(
        k -> (k + 1 + context in writes) ? Adapt.adapt(copies, xs[k]) : xs[k], length(xs))
end

function _save_written(c::KernelCall, config::ReverseConfig, writes::Vector{Int},
        context::Int, user_range, all_written::Bool)
    copies = _ArrayCopies()
    1 in writes && (all_written || must_restore(config, 2)) && Adapt.adapt(copies, c.f)
    for k in user_range
        (k + 1 + context in writes) && (all_written || must_restore(config, k + 2)) ||
            continue
        Adapt.adapt(copies, c.xs[k])
    end
    return copies
end
is_opaque(::typeof(_save_written), ::Type{<:Tuple}) = true
function forward_rule(::typeof(_save_written), xs::Tuple, dxs::Tuple)
    copies = _save_written(xs...)
    dxs[1] === nothing && return copies, nothing
    return copies, _save_written(to_tangent(xs[1], dxs[1]), Base.tail(xs)...)
end
function forward_rule(w::Val{B}, ::typeof(_save_written), xs::Tuple, dxs::Tuple) where {B}
    copies = _save_written(xs...)
    dxs[1] === nothing && return copies, nothing
    dcs = to_tangent_batch(w, xs[1], dxs[1]).vals
    return copies,
    TangentBatch(ntuple(b -> _save_written(dcs[b], Base.tail(xs)...), Val(B)))
end

function _filter_restore(backup::_ArrayCopies, c::KernelCall, config::ReverseConfig,
        writes::Vector{Int}, context::Int, user_range)
    needed = _ArrayCopies()
    must_restore(config) || return needed
    # Reuse already-copied buffers for the subset of arguments that `replay_kernel` must restore.
    roots = _Roots(Any[])
    1 in writes && must_restore(config, 2) && Adapt.adapt(roots, c.f)
    for k in user_range
        (k + 1 + context in writes) && must_restore(config, k + 2) || continue
        Adapt.adapt(roots, c.xs[k])
    end
    for a in roots.found
        if haskey(backup.copies, a)
            needed.copies[a] = backup.copies[a]
        end
    end
    return needed
end
is_opaque(::typeof(_filter_restore), ::Type{<:Tuple}) = true
function forward_rule(::typeof(_filter_restore), xs::Tuple, dxs::Tuple)
    needed = _filter_restore(xs...)
    (dxs[1] === nothing || dxs[2] === nothing) && return needed, nothing
    return needed,
    _filter_restore(to_tangent(xs[1], dxs[1]), to_tangent(xs[2], dxs[2]), xs[3:end]...)
end
function forward_rule(w::Val{B}, ::typeof(_filter_restore), xs::Tuple, dxs::Tuple) where {B}
    needed = _filter_restore(xs...)
    (dxs[1] === nothing || dxs[2] === nothing) && return needed, nothing
    dbs = to_tangent_batch(w, xs[1], dxs[1]).vals
    dcs = to_tangent_batch(w, xs[2], dxs[2]).vals
    return needed,
    TangentBatch(ntuple(b -> _filter_restore(dbs[b], dcs[b], xs[3:end]...), Val(B)))
end

# Counting pass for loop tape capacities: pure integer metadata, never differentiated.
function _count_capacities(
        c::KernelCall, passes::_KernelPasses, items::Int, context::Int)
    copies = _ArrayCopies()
    g = 1 in passes.writes ? Adapt.adapt(copies, c.f) : c.f
    counting, counting_buf = kernel_tape(
        c.allocate, _tape_of(passes), items, nothing, passes.fixed_caps)
    c.launch(KernelForwardPass(passes.forward, g),
        (counting, _copied_written(copies, c.xs, passes.writes, context), c.df, c.dxs))
    capacities = tape_counts(counting, counting_buf, items)
    @atomic passes.hint.value = capacities
    return capacities
end
EnzymeRules.inactive(::typeof(_count_capacities), args...) = nothing
is_opaque(::typeof(_count_capacities), ::Type{<:Tuple}) = true
_overflowed(token::_PoolToken)::Bool = _overflowed(token.counts.value)
EnzymeRules.inactive(::typeof(_overflowed), args...) = nothing
is_opaque(::typeof(_overflowed), ::Type{<:Tuple}) = true

function record_kernel(c::KernelCall, config::ReverseConfig, passes::_KernelPasses,
        items::Int, context::Int = 0)
    (; xs, allocate) = c
    has_memory = c.f isa KernelWithMemory
    user_range = has_memory ? (1:(length(xs) - 1)) : eachindex(xs)

    # Fast path for kernels with loops: try the last observed capacities speculatively in one pass.
    # Written arrays are backed up first so an overflow rolls back cleanly to the exact counting pass.
    if passes.capacities === nothing
        hint = _read_hint(passes)
        if hint !== nothing
            backup = _save_written(c, config, passes.writes, context, user_range, true)
            stacks, token = _acquire_tape(passes, allocate, items, hint, true)
            _run_pass(c, KernelForwardPass(passes.forward, c.f), stacks, xs)
            if !_overflowed(token)
                written = _filter_restore(
                    backup, c, config, passes.writes, context, user_range)
                return KernelRecord(c, passes, stacks, written, token)
            end
            # Speculative capacities were too small: restore all mutated state and fall back to counting.
            _copy_back!(backup)
            has_memory && _zero_memory!(xs[end])
        end
    end

    capacities = passes.capacities === nothing ?
                 _count_capacities(c, passes, items, context) : passes.capacities
    written = must_restore(config) ?
              _save_written(c, config, passes.writes, context, user_range, false) :
              _empty_copies()
    check_overflow = passes.capacities === nothing
    stacks, token = _acquire_tape(passes, allocate, items, capacities, check_overflow)
    _run_pass(c, KernelForwardPass(passes.forward, c.f), stacks, xs)
    check_overflow && _overflowed(token) &&
        throw(ArgumentError("SIRGrad cannot differentiate this kernel in reverse mode: the number of iterations of its loops changes \
            from one launch to the next."))
    return KernelRecord(c, passes, stacks, written, token)
end

function _grad_templates(xs::Tuple, activities::Tuple)
    return map(xs, activities) do x, act
        act == ACT_ACTIVE ? zero_rgrad(typeof(x)) :
        act == ACT_MIXED ? _rgrad_part(x, nothing) : nothing
    end
end
EnzymeRules.inactive(::typeof(_grad_templates), args...) = nothing
is_opaque(::typeof(_grad_templates), ::Type{<:Tuple}) = true

function _alloc_sums(allocate::F, templates::Tuple) where {F}
    return map(templates) do t
        parts = _parts(t)
        isempty(parts) ? nothing :
        fill!(allocate(promote_type(map(typeof, parts)...), length(parts)), 0)
    end
end
is_opaque(::typeof(_alloc_sums), ::Type{<:Tuple}) = true
function forward_rule(::typeof(_alloc_sums), xs::Tuple, ::Tuple)
    return _alloc_sums(xs...), _alloc_sums(xs...)
end
function forward_rule(::Val{B}, ::typeof(_alloc_sums), xs::Tuple, ::Tuple) where {B}
    return _alloc_sums(xs...), TangentBatch(ntuple(_ -> _alloc_sums(xs...), Val(B)))
end

_read_sum(t, ::Nothing) = t
_read_sum(t, s) = _with_numbers(t, Array(s))
is_opaque(::typeof(_read_sum), ::Type{<:Tuple}) = true
function forward_rule(::typeof(_read_sum), xs::Tuple{Any,Any}, dxs::Tuple)
    y = _read_sum(xs[1], xs[2])
    return y, dxs[2] === nothing ? nothing : _read_sum(xs[1], dxs[2])
end
function forward_rule(::Val{B}, ::typeof(_read_sum), xs::Tuple{Any,Any},
        dxs::Tuple) where {B}
    y = _read_sum(xs[1], xs[2])
    dxs[2] === nothing && return y, nothing
    return y, TangentBatch(ntuple(b -> _read_sum(xs[1], dxs[2].vals[b]), Val(B)))
end
_read_sums(templates::Tuple, sums::Tuple) = map(_read_sum, templates, sums)

"""
    replay_kernel(call, record) -> grads

Reverse pass: adds to the shadows, and gives the cotangent of the numbers of each argument.
"""
function replay_kernel(c::KernelCall, r::KernelRecord)
    c = _with_memory_of(c, r.call)
    templates = _grad_templates(c.xs, c.activities)
    sums = _alloc_sums(c.allocate, templates)
    pass = KernelReversePass(r.passes.reverse, c.f)
    _run_pass(c, pass, r.stacks, c.xs, (sums,))
    grads = _read_sums(templates, sums)
    _copy_back!(r.written)
    _release_record!(r)
    return grads
end

"""
    device_array(backend, E, n)

A new array of a back end, for `n` elements of type `E`. Its method is in the extension for KernelInterface.
"""
function device_array end

# The call `kwcall(kw, kernel, xs...)`. `callable(kernel)` is the function of a kernel, or its shadow in the shadow of a kernel.
function kernel_call(launch::L, backend, callable::C, config::ReverseConfig, args::Tuple,
        shadows::Tuple) where {L,C}
    f, df = callable(args[2]), shadows[2] === nothing ? nothing : callable(shadows[2])
    f, df, xs = hold_types(f, df, args[3:end])
    dxs = shadows[3:end]
    acts = kernel_activities(config, xs, dxs, 3)
    return KernelCall(launch, _BackendAllocator(backend), f, xs, df,
        map(passed_shadow, dxs, acts), acts)
end

# The gradients of the arguments of the call, with their types: the passes of a kernel are only known when the program runs
@inline function _call_gradients(
        config::ReverseConfig, args::NTuple{N,Any}, shadows::Tuple, grads) where {N}
    return ntuple(Val(N)) do k
        k <= 2 ? nothing :
        by_value(config, k) ? grads[k - 2]::typeof(zero_rgrad(typeof(args[k]))) :
        shadows[k] isa Base.RefValue ? grads[k - 2]::typeof(_rgrad_part(args[k], nothing)) :
        nothing
    end
end

"""
    @kernel_rules Args call record

The rules of `Core.kwcall` for the arguments `Args`, a kernel after its keyword arguments, in reverse mode.
`call(config, args, shadows)` gives the `KernelCall`, and `record(config, args, call)` its `KernelRecord`, `nothing` when no item is
asked. Higher-order forward mode differentiates `augmented_rule` and `reverse_rule` directly through the ordinary launch rules.
"""
macro kernel_rules(Args, call, record)
    A, call, record = esc(Args), esc(call), esc(record)
    return quote
        function SIRGrad.augmented_rule(
                config::ReverseConfig, ::typeof(Core.kwcall), args::$A, shadows::Tuple)
            return nothing, nothing,
            _wrap_kept($record(config, args, $call(config, args, shadows)))
        end
        function SIRGrad.reverse_rule(
                config::ReverseConfig, ::typeof(Core.kwcall), dy, kept::KernelKept,
                args::$A, shadows::Tuple)
            record = _unwrap_kept(kept)
            record === nothing && return map(_ -> nothing, args)
            grads = replay_kernel($call(config, args, shadows), record)
            return _call_gradients(config, args, shadows, grads)
        end
    end
end
