module SIRGradComponentArraysExt

using SIRGrad, ComponentArrays

# The rules of ComponentArrays for ChainRules are written for Zygote, which does not differentiate a write in an array:
# `getproperty` and `getdata` give the memory of the array itself, and the rules do not see what the code writes in
# it. SIRGrad differentiates the code of these functions instead.
SIRGrad.@ignore_rules getproperty(::ComponentArray, ::Any)
SIRGrad.@ignore_rules ComponentArrays.getdata(::ComponentArray)
SIRGrad.@ignore_rules ComponentArrays.__setproperty!(::Any, ::Any, ::Any)
SIRGrad.@ignore_rules ComponentArray(::Any, ::Any)
SIRGrad.@ignore_rules ComponentArray(::NamedTuple)

end
