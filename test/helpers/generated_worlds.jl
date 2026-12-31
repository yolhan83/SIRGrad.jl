# Prints the names that a generated function of SIRGrad reads to write its code, and that are defined after it. A generator runs
# in the world where its function was defined: these names do not exist for it. A precompiled package is loaded in a single
# world, which hides the error. To run with:
#     julia --compiled-modules=no --project=test test/helpers/generated_worlds.jl
using SIRGrad

const METHODS = Method[]
Base.visit(m -> m.module === SIRGrad && push!(METHODS, m), Core.methodtable)

read_names!(out, x::GlobalRef) = x.mod === SIRGrad && push!(out, x.name)
read_names!(out, x::Expr) = foreach(a -> read_names!(out, a), x.args)
read_names!(out, x::Core.ReturnNode) = isdefined(x, :val) && read_names!(out, x.val)
read_names!(out, x::Core.GotoIfNot) = read_names!(out, x.cond)
read_names!(out, x) = nothing
function read_names(m::Method)
    out = Set{Symbol}()
    isdefined(m, :source) && m.source !== nothing &&
        foreach(x -> read_names!(out, x), Base.uncompressed_ast(m).code)
    return out
end

# `isdefined` also answers yes for a constant defined later
function exists(name::Symbol, world::UInt)
    partition = Base.lookup_binding_partition(world, GlobalRef(SIRGrad, name))
    return !(Base.binding_kind(partition) in (
        Base.PARTITION_KIND_GUARD, Base.PARTITION_KIND_FAILED,
        Base.PARTITION_KIND_BACKDATED_CONST, Base.PARTITION_KIND_UNDEF_CONST))
end

type_name(T) = (U = Base.unwrap_unionall(T); U isa DataType ? U.name : nothing)
function methods_of(f)
    f isa Function && parentmodule(f) === SIRGrad && return collect(methods(f))
    # A closure is read as its type
    f isa Type && f <: Function || return Method[]
    return filter(METHODS) do m
        S = Base.unwrap_unionall(m.sig)
        S isa DataType && type_name(S.parameters[1]) === type_name(f)
    end
end

function late_names!(late, seen, m::Method, world::UInt)
    m in seen && return nothing
    push!(seen, m)
    for name in read_names(m)
        isdefined(SIRGrad, name) || continue
        exists(name, world) || (push!(late, name); continue)
        for called in methods_of(getglobal(SIRGrad, name))
            called.module === SIRGrad || continue
            called.primary_world <= world ? late_names!(late, seen, called, world) :
            push!(late, name)
        end
    end
    return nothing
end

checked = 0
for m in METHODS
    isdefined(m, :generator) && hasproperty(m.generator, :gen) || continue
    global checked += 1
    late = Set{Symbol}()
    for generator in methods(m.generator.gen)
        late_names!(late, Set{Method}(), generator, m.primary_world)
    end
    isempty(late) || println("late: ", m.name, " reads ", join(sort!(collect(late)), ", "))
end
println("checked: ", checked)
