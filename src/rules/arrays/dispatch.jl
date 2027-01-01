#=============================================================================
 Reverse rules of broadcasts
=============================================================================#

"""
    _BCShadow{A<:Tuple}

Lightweight parallel shadow tree mirroring a `Base.Broadcast.Broadcasted` tree.
`_flatten_bc_shadows` flattens it in the exact same leaf order as `Base.Broadcast.flatten`.
"""
struct _BCShadow{A<:Tuple}
    args::A
end

@inline _bc_shadow_args(::Nothing) = nothing
@inline _bc_shadow_args(s::_BCShadow) = s.args
@inline _bc_shadow_args(s::Base.Broadcast.Broadcasted) = s.args
@inline _bc_shadow_args(s::NamedTuple{(:style, :f, :args, :axes)}) = s.args
@inline _bc_shadow_args(s::Tuple) = s
@inline _bc_shadow_args(s) = nothing

@inline _bc_leaf_shadow(a, ::Nothing) = nothing
@inline _bc_leaf_shadow(a::T, sh) where {T} = is_inactive_type(T) ? nothing : sh

@inline _flatten_bc_nothings(a::Base.Broadcast.Broadcasted) = _flatten_bc_guided(
    a.args, nothing)
@inline _flatten_bc_nothings(a) = (nothing,)

@inline _flatten_bc_leaf(a::Base.Broadcast.Broadcasted, sh) = _flatten_bc_guided(
    a.args, _bc_shadow_args(sh))
@inline _flatten_bc_leaf(a, sh) = (_bc_leaf_shadow(a, sh),)

@inline _flatten_bc_guided(::Tuple{}, ::Nothing) = ()
@inline _flatten_bc_guided(::Tuple{}, ::Tuple) = ()
@inline function _flatten_bc_guided(args::Tuple, ::Nothing)
    return (_flatten_bc_nothings(args[1])...,
        _flatten_bc_guided(Base.tail(args), nothing)...)
end
@inline function _flatten_bc_guided(args::Tuple, sh::Tuple)
    return (_flatten_bc_leaf(args[1], sh[1])...,
        _flatten_bc_guided(Base.tail(args), Base.tail(sh))...)
end

@inline _flatten_bc_shadows(sh, bc::Base.Broadcast.Broadcasted) = _flatten_bc_guided(
    bc.args, _bc_shadow_args(sh))

@inline _flatten_bc_shadows(::Nothing) = nothing
@inline _flatten_bc_shadows(s::_BCShadow) = _flatten_bc_tuple(s.args)
@inline _flatten_bc_shadows(s::Base.Broadcast.Broadcasted) = _flatten_bc_tuple(s.args)
@inline _flatten_bc_shadows(s::NamedTuple{(:style, :f, :args, :axes)}) = _flatten_bc_shadows(
    s.args)
@inline _flatten_bc_shadows(t::Tuple) = _flatten_bc_tuple(t)
@inline _flatten_bc_shadows(x) = (x,)

@inline _flatten_bc_tuple(::Tuple{}) = ()
@inline function _flatten_bc_tuple(t::Tuple)
    h = t[1]
    rest = _flatten_bc_tuple(Base.tail(t))
    if h isa _BCShadow || h isa Base.Broadcast.Broadcasted
        return (_flatten_bc_tuple(h.args)..., rest...)
    elseif h isa NamedTuple{(:style, :f, :args, :axes)} && h.args isa Tuple
        return (_flatten_bc_tuple(h.args)..., rest...)
    else
        return (h, rest...)
    end
end

# The usual push records this result after the broadcast completes.
@inline function _broadcast_buffer(s::Stack{A}, bc) where {A<:Array}
    i = s.ptr + 1
    if i <= length(s.data) && isassigned(s.data, i)
        y = @inbounds s.data[i]
        axes(y) == axes(bc) && return y
    end
    return similar(bc, eltype(A))
end
@inline function _call_and_keep(config::ReverseConfig,
        f::typeof(Base.Broadcast.materialize), bc::Base.Broadcast.Broadcasted)
    y = f(_plain(bc))
    return (y, keep(config, f, y, (bc,)))
end
@inline function _buffered_broadcast(s, bc)
    ibc = Base.Broadcast.instantiate(_plain(bc))
    return (copyto!(_broadcast_buffer(s, ibc), ibc), nothing)
end

modifies(::typeof(Base.Broadcast.materialize!)) = (1,)
@inline function augmented_rule(
        config::ReverseConfig, ::typeof(Base.Broadcast.materialize!),
        (dest, bc)::Tuple{Any,Base.Broadcast.Broadcasted}, shadows::Tuple)
    # The content is also needed when the broadcast reads it
    y, saved = must_restore(config) || _any_alias(_flatten(bc).args, dest) ?
               gpu_materialize_inplace_fwd!(dest, bc, Val(true)) :
               gpu_materialize_inplace_fwd!(dest, bc, Val(false))
    return (y, shadows[1], saved)
end
@inline function augmented_rule(::ReverseConfig, ::typeof(Base.Broadcast.materialize!),
        (dest, src)::Tuple{Any,Any}, shadows::Tuple)
    saved = copy(dest)
    Base.Broadcast.materialize!(dest, src)
    return (dest, shadows[1], saved)
end
@noinline _throw_no_gpu_rule(f, args::Tuple) = throw(ArgumentError(
    "SIRGrad reverse mode has no rule for `$f` over GPU arrays with arguments of types $(map(typeof, args))"))

@inline function reverse_rule(
        ::ReverseConfig, ::typeof(Base.Broadcast.materialize), dy, rtape,
        args::Tuple, shadows::Tuple)
    bc = args[1]
    sh_bc = shadows[1]
    if bc isa Base.Broadcast.Broadcasted
        flat_dargs = _flatten_bc_shadows(sh_bc, bc)
        gpu_materialize_rev!(flat_dargs, _natural(dy), bc)
    elseif bc === nothing
        error("SIRGrad internal error: the arguments of a broadcast were not recorded")
    elseif sh_bc !== nothing
        accumulate_tangent!(sh_bc, dy)
    end
    return (nothing,)
end

@inline function reverse_rule(
        ::ReverseConfig, ::typeof(Base.Broadcast.materialize!), dy, rtape,
        args::Tuple, shadows::Tuple)
    dest, bc = args[1], args[2]
    ddest, sh_bc = shadows[1], shadows[2]
    if bc isa Base.Broadcast.Broadcasted
        flat_dargs = _flatten_bc_shadows(sh_bc, bc)
        need_save = rtape !== nothing
        is_accum = _accumulates_into(bc, dest)
        if is_accum
            gpu_materialize_inplace_rev!(
                ddest, flat_dargs, dest, rtape, bc, Val(need_save), Val(true))
        else
            gpu_materialize_inplace_rev!(
                ddest, flat_dargs, dest, rtape, bc, Val(need_save), Val(false))
        end
    else
        prim_copyto!_rev!(ddest, sh_bc, dest, rtape, Val(rtape !== nothing))
    end
    return (nothing, nothing)
end
