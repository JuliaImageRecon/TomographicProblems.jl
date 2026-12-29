# The solvers of RegularizedLeastSquares as specs: one per solver, its options as fields

const NoNormalization = RLS.NoNormalization
const Normalization = RLS.AbstractRegularizationNormalization

# Every field of a spec is a keyword of its solver, under the same name and with the same default;
# `nothing` stands for a default the solver computes from the operator (such as `rho` and `relTol`)
# and is not passed on. `@parameter` is the `Base.@kwdef` of AbstractImageReconstruction with checks of the values; it
# lets reconstruction packages use a spec as a step of their plans.

const NORMALIZE_DOC = """`normalizeReg` is RegularizedLeastSquares' normalization of the penalty weights
(`NoNormalization()`, `MeasurementBasedNormalization()`, `SystemMatrixBasedNormalization()`), computed per
subproblem; `SystemMatrixBasedNormalization()` needs `A`."""

"""
    CGNRSpec(; iterations=10, normalizeReg=NoNormalization(), relTol=nothing)

Conjugate gradients on the normal equations (RegularizedLeastSquares' `CGNR`). Needs `AHA` or `A`,
and `b` or `AHb`. Allows `L2` penalties with one weight for the whole unknown, and `RealProjection`
and `PositiveProjection`, which CGNR applies once, after its last iteration. $NORMALIZE_DOC `relTol`
stops the iteration early (default: the machine precision of the operator).
"""
@parameter struct CGNRSpec{N<:Normalization} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 10
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Relative tolerance at which the solver stops early. The precision of the numbers if not given."
  relTol::Union{Nothing,Float64} = nothing

  @validate begin
    @assert iterations > 0 "iterations must be positive"
  end
end

"""
    KaczmarzSpec(; iterations=10, normalizeReg=NoNormalization(), randomized=false, subMatrixFraction=0.15,
                 shuffleRows=false, seed=1234, greedy_randomized=false, theta=nothing)

Kaczmarz's method (RegularizedLeastSquares' `Kaczmarz`). Needs `A` with row access (a matrix) and
`b`. Allows `L2` penalties, projections, and one other penalty such as `L1`, applied by its
proximal map after each sweep over the rows, so its weight is not comparable to that of other solvers. Different L2 weights per part are allowed if all are
positive, `normalizeReg` is `NoNormalization()` or `SystemMatrixBasedNormalization()`, and there is
no basis. $NORMALIZE_DOC The other options choose the order of the rows
(randomized, shuffled, greedy) as in RegularizedLeastSquares.
"""
@parameter struct KaczmarzSpec{N<:Normalization} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 10
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Use the rows in random order."
  randomized::Bool = false
  "Fraction of the rows in each iteration of the randomized order."
  subMatrixFraction::Float64 = 0.15
  "Shuffle the rows once before the first iteration."
  shuffleRows::Bool = false
  "Seed of the random order."
  seed::Int = 1234
  "Prefer rows with a large residual in the random order."
  greedy_randomized::Bool = false
  "Relaxation of the greedy choice of the rows."
  theta::Union{Nothing,Float64} = nothing

  @validate begin
    @assert iterations > 0 "iterations must be positive"
  end
end

"""
    FISTASpec(; iterations=50, normalizeReg=NoNormalization(), rho=nothing, theta=1, relTol=nothing,
              restart=:none, verbose=false)

The fast iterative shrinkage-thresholding algorithm (RegularizedLeastSquares' `FISTA`). Needs `AHA`
or `A`, and `b` or `AHb`. Allows one penalty of any kind, such as `L1` of a transform of the
image, and projections in every iteration. A penalty of a transform is exact only for an orthogonal
transform. $NORMALIZE_DOC `rho` is the step size (default: from a power iteration on `AHA`).
"""
@parameter struct FISTASpec{N<:Normalization} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 50
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Step size of the gradient steps. Computed from the operator if not given."
  rho::Union{Nothing,Float64} = nothing
  "Start value of the acceleration."
  theta::Float64 = 1.0
  "Relative tolerance at which the solver stops early. The precision of the numbers if not given."
  relTol::Union{Nothing,Float64} = nothing
  "Restart of the acceleration when it overshoots, `:none` or `:gradient`."
  restart::Symbol = :none
  "Print the residual of each iteration."
  verbose::Bool = false

  @validate begin
    @assert iterations > 0 "iterations must be positive"
    @assert restart in (:none, :gradient) "restart must be :none or :gradient"
  end
end

"""
    OptISTASpec(; iterations=50, normalizeReg=NoNormalization(), rho=nothing, theta=1, relTol=nothing,
                verbose=false)

The optimized iterative shrinkage-thresholding algorithm (RegularizedLeastSquares' `OptISTA`).
Needs and allows the same as [`FISTASpec`](@ref).
"""
@parameter struct OptISTASpec{N<:Normalization} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 50
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Step size of the gradient steps. Computed from the operator if not given."
  rho::Union{Nothing,Float64} = nothing
  "Start value of the acceleration."
  theta::Float64 = 1.0
  "Relative tolerance at which the solver stops early. The precision of the numbers if not given."
  relTol::Union{Nothing,Float64} = nothing
  "Print the residual of each iteration."
  verbose::Bool = false

  @validate begin
    @assert iterations > 0 "iterations must be positive"
  end
end

"""
    POGMSpec(; iterations=50, normalizeReg=NoNormalization(), rho=nothing, theta=1, sigma_fac=1,
             relTol=nothing, restart=:none, verbose=false)

The proximal optimized gradient method (RegularizedLeastSquares' `POGM`). Needs and allows the
same as [`FISTASpec`](@ref).
"""
@parameter struct POGMSpec{N<:Normalization} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 50
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Step size of the gradient steps. Computed from the operator if not given."
  rho::Union{Nothing,Float64} = nothing
  "Start value of the acceleration."
  theta::Float64 = 1.0
  "Factor of the momentum, between 0 and 1. Smaller factors lower the momentum when it overshoots."
  sigma_fac::Float64 = 1.0
  "Relative tolerance at which the solver stops early. The precision of the numbers if not given."
  relTol::Union{Nothing,Float64} = nothing
  "Restart of the acceleration when it overshoots, `:none` or `:gradient`."
  restart::Symbol = :none
  "Print the residual of each iteration."
  verbose::Bool = false

  @validate begin
    @assert iterations > 0 "iterations must be positive"
    @assert restart in (:none, :gradient) "restart must be :none or :gradient"
  end
end

"""
    ADMMSpec(; iterations=10, normalizeReg=NoNormalization(), precon=nothing, rho=0.1, vary_rho=:none,
             iterationsCG=10, absTol=nothing, relTol=nothing, tolInner=1e-5, verbose=false)

The alternating direction method of multipliers (RegularizedLeastSquares' `ADMM`). Needs `AHA` or
`A`, and `b` or `AHb`. Allows any number of penalties and projections. A penalty of a transform is
split off with its transform, so it is exact for any linear transform, and with a basis that is not
orthogonal. Projections, and penalties restricted with `OnPart`, still go through the basis as in
the other solvers. $NORMALIZE_DOC `precon` preconditions the inner conjugate gradients (default: none).
`rho` is one number, or a vector with one number per split-off term.
"""
@parameter struct ADMMSpec{N<:Normalization,P,R<:Union{Real,AbstractVector{<:Real}}} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 10
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Preconditioner of the inner conjugate gradients."
  precon::P = nothing
  "Balance between the data and the penalties during the iterations, not in the final image."
  rho::R = 0.1
  "Adaptation of `rho` during the iterations, `:none`, `:balance` or `:PnP`."
  vary_rho::Symbol = :none
  "Number of inner conjugate gradient iterations in each iteration."
  iterationsCG::Int = 10
  "Absolute tolerance at which the solver stops early. The precision of the numbers if not given."
  absTol::Union{Nothing,Float64} = nothing
  "Relative tolerance at which the solver stops early. The precision of the numbers if not given."
  relTol::Union{Nothing,Float64} = nothing
  "Relative tolerance at which the inner conjugate gradients stop."
  tolInner::Float64 = 1e-5
  "Print the residual of each iteration."
  verbose::Bool = false

  @validate begin
    @assert iterations > 0 "iterations must be positive"
    @assert iterationsCG > 0 "iterationsCG must be positive"
    @assert vary_rho in (:none, :balance, :PnP) "vary_rho must be :none, :balance or :PnP"
  end
end

"""
    SplitBregmanSpec(; iterations=10, normalizeReg=NoNormalization(), precon=nothing, rho=0.1,
                     iterationsInner=10, iterationsCG=10, absTol=nothing, relTol=nothing, tolInner=1e-5,
                     verbose=false)

The split Bregman method (RegularizedLeastSquares' `SplitBregman`). Needs and allows the same as
[`ADMMSpec`](@ref).
"""
@parameter struct SplitBregmanSpec{N<:Normalization,P,R<:Union{Real,AbstractVector{<:Real}}} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 10
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Preconditioner of the inner conjugate gradients."
  precon::P = nothing
  "Balance between the data and the penalties during the iterations, not in the final image."
  rho::R = 0.1
  "Number of iterations between two updates of the data."
  iterationsInner::Int = 10
  "Number of inner conjugate gradient iterations in each iteration."
  iterationsCG::Int = 10
  "Absolute tolerance at which the solver stops early. The precision of the numbers if not given."
  absTol::Union{Nothing,Float64} = nothing
  "Relative tolerance at which the solver stops early. The precision of the numbers if not given."
  relTol::Union{Nothing,Float64} = nothing
  "Relative tolerance at which the inner conjugate gradients stop."
  tolInner::Float64 = 1e-5
  "Print the residual of each iteration."
  verbose::Bool = false

  @validate begin
    @assert iterations > 0 "iterations must be positive"
    @assert iterationsInner > 0 "iterationsInner must be positive"
    @assert iterationsCG > 0 "iterationsCG must be positive"
  end
end

"""
    DirectSolverSpec(; normalizeReg=NoNormalization())

Solves the regularized normal equations with an LU factorization (RegularizedLeastSquares'
`DirectSolver`). Needs `A` as a matrix and `b`. Allows `L2` penalties with one weight for the
whole unknown, projections and one other term, applied after the solve.

!!! warning
    RegularizedLeastSquares' `DirectSolver` currently adds the L2 weight to every entry of `A'A`
    instead of its diagonal, so a nonzero L2 penalty gives a wrong solution. Use
    [`PseudoInverseSpec`](@ref) for L2 penalties until this is fixed. $NORMALIZE_DOC
"""
@parameter struct DirectSolverSpec{N<:Normalization} <: RegLSSpec
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
end

"""
    PseudoInverseSpec(; normalizeReg=NoNormalization())

Solves with the regularized pseudoinverse from a singular value decomposition of `A`
(RegularizedLeastSquares' `PseudoInverse`). Needs and allows the same as
[`DirectSolverSpec`](@ref).
"""
@parameter struct PseudoInverseSpec{N<:Normalization} <: RegLSSpec
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
end

"""
    OSSARTSpec(; iterations=10, normalizeReg=NoNormalization(), relaxation=1)

The ordered-subset simultaneous algebraic reconstruction technique (RegularizedLeastSquares'
`OSSART`). Needs `A` and `b`. If `A` is a `RowBlockOp` of LinearOperatorCollection.jl, its blocks
are the ordered subsets; otherwise `A` is one block (SIRT). The row and column sums are computed
from the blocks. Allows projections, applied after each block, and one penalty, applied after each
pass. $NORMALIZE_DOC `relaxation` lies in (0, 2).
"""
@parameter struct OSSARTSpec{N<:Normalization} <: RegLSSpec
  "Number of iterations. More iterations give a sharper image with more noise."
  iterations::Int = 10
  "Scaling of the penalty weights, for example with the mean size of the data."
  normalizeReg::N = NoNormalization()
  "Size of the steps. Smaller steps give less noise and need more iterations."
  relaxation::Float64 = 1.0

  @validate begin
    @assert iterations > 0 "iterations must be positive"
    @assert 0 < relaxation < 2 "relaxation must lie in (0, 2)"
  end
end


# the solver types of RegularizedLeastSquares as names of their specs, for solverspec
for (solver, spec) in ((:CGNR, :CGNRSpec), (:Kaczmarz, :KaczmarzSpec), (:FISTA, :FISTASpec), (:OptISTA, :OptISTASpec),
                       (:POGM, :POGMSpec), (:ADMM, :ADMMSpec), (:SplitBregman, :SplitBregmanSpec),
                       (:DirectSolver, :DirectSolverSpec), (:PseudoInverse, :PseudoInverseSpec), (:OSSART, :OSSARTSpec))
  @eval solverspec(::Type{RLS.$solver}; options...) = solverspec($spec; options...)
end
