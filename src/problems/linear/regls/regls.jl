# The backend RegularizedLeastSquares: solver specs, the translation of problems into its terms, and
# the interface of backends (check, init, reinit!, solve!). A module of its own that uses only the public
# interface of TomographicProblems, listed here.
module RegLS

import RegularizedLeastSquares, Tomograms
const RLS = RegularizedLeastSquares
using AbstractImageReconstruction: @parameter
using ..TomographicProblems: Context, DataTerm, Subproblem, TomographicProblem, AbstractLinearSolverSpec,
                             AbstractPenalty, Transformed, OnPart, L2, L1, TV, L21, Nuclear, LLR, PlugAndPlay,
                             RealProjection, PositiveProjection, Projection
import ..TomographicProblems: check, init, reinit!, solve!, isbackendterm, solverspec

"""
    RegLSSpec <: AbstractLinearSolverSpec

The solver specs of RegularizedLeastSquares: [`CGNRSpec`](@ref), [`KaczmarzSpec`](@ref),
[`FISTASpec`](@ref), [`OptISTASpec`](@ref), [`POGMSpec`](@ref), [`ADMMSpec`](@ref),
[`SplitBregmanSpec`](@ref), [`DirectSolverSpec`](@ref), [`PseudoInverseSpec`](@ref) and
[`OSSARTSpec`](@ref). Each field of a spec is a keyword of its solver, under the same name and with
the same default; the RegularizedLeastSquares docstring of the solver explains it.
"""
abstract type RegLSSpec <: AbstractLinearSolverSpec end

# terms of RegularizedLeastSquares, passed through untranslated
isbackendterm(::RLS.AbstractRegularization) = true

include("specs.jl")
include("terms.jl")
include("solvers.jl")

end

using .RegLS: RegLSSpec, CGNRSpec, KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec,
              DirectSolverSpec, PseudoInverseSpec, OSSARTSpec

"""
    PenaltyTerm

The types that a list of penalties can have: `AbstractPenalty`, [`OnPart`](@ref) and the regularizations of
RegularizedLeastSquares. A parameter of the type `Vector{<:PenaltyTerm}` takes lists such as `[TV(0.1), L2(0.1)]`. A list
that mixes the three needs the type, as in `PenaltyTerm[TV(0.1), OnPart(:particles, L2(0.1))]`.
"""
const PenaltyTerm = Union{AbstractPenalty,OnPart,RegLS.RLS.AbstractRegularization}

"""
    ConstraintTerm

The types that a list of constraints can have, see [`PenaltyTerm`](@ref TomographicProblems.PenaltyTerm).
"""
const ConstraintTerm = Union{AbstractConstraint,OnPart,RegLS.RLS.AbstractRegularization}
