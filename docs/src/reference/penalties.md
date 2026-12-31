# Penalties and Constraints

Penalties favor plausible images, and constraints exclude impossible ones. Both are stated in
the terms of TomographicProblems, independent of the solver, and they are the same for every subproblem. A penalty is
given on its own (`L2(1.0)`), of a transform of the unknown ([`Transformed`](@ref)), or restricted
to parts of a joint domain ([`OnPart`](@ref)). Penalties such as [`TV`](@ref) name the dimensions
they act along, and TomographicProblems finds them in the domain. Which solver takes which penalties is listed
with the solvers ([RegularizedLeastSquares Solvers](@ref)). The weight of a penalty means the same for all solvers that
minimize the problem, `½‖Ax − b‖²` plus the penalties. It can differ from the weight in RegularizedLeastSquares
([RegularizedLeastSquares Solvers](@ref)). Terms of the backend that TomographicProblems
doesn't have can be passed as they are ([Use Terms of the Backend](@ref)).

Penalties and constraints that consist of numbers and names can be saved in the plan files of
[AbstractImageReconstruction.jl](https://github.com/JuliaImageRecon/AbstractImageReconstruction.jl). [`Transformed`](@ref),
[`PlugAndPlay`](@ref) and [`Projection`](@ref) contain operators, models or functions. A package that saves them defines
how, with the methods `lower` and `lift` of AbstractImageReconstruction.

## Penalties

```@docs
L2
L1
TV
L21
Nuclear
LLR
PlugAndPlay
```

## Constraints

```@docs
RealProjection
PositiveProjection
Projection
```

## Lists of terms

```@docs
TomographicProblems.PenaltyTerm
TomographicProblems.ConstraintTerm
```

## Where a term acts

```@docs
Transformed
OnPart
```
