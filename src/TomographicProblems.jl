# Code layout: `context.jl` (what subproblems are built for), `separable/` (separating a problem along dimensions, and the
# macros), `problems/` (domains, penalties and constraints, linear problems and the backend interface),
# `problems/linear/regls/` (the RegularizedLeastSquares backend), `execution/` (executors and `solve`) and
# `serialization.jl` (values in plan files of AbstractImageReconstruction).

"""
Linear inverse problems of tomographic reconstruction, independent of the imaging modality.

A [`TomographicProblem`](@ref) describes the unknown, the data and the operator, with penalties and constraints, and
[`solve`](@ref solve(::TomographicProblems.AbstractInverseProblem, ::Any)) computes the image or the
coefficients with a solver such as [`CGNRSpec`](@ref).
"""
module TomographicProblems

using Compat: @compat

using AbstractImageReconstruction: AbstractImageReconstructionParameters
using Tomograms: Tomograms, AbstractDomain, ImageDomain
import OhMyThreads
import CommonSolve: solve, solve!, init

include("context.jl")
include("separable/separable.jl")
include("separable/macros.jl")
include("problems/problems.jl")
include("execution/execution.jl")
include("serialization.jl")

# what users and modality packages use
export solve, TomographicProblem, DataTerm, JointDomain, Separable, Context, storage
export @problem, @separable, @separate, @storage, @context
export L2, L1, TV, L21, Nuclear, LLR, PlugAndPlay, Transformed, OnPart, RealProjection, PositiveProjection, Projection
export CGNRSpec, KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec, DirectSolverSpec,
       PseudoInverseSpec, OSSARTSpec
export Serial, Threaded
# what backends, executors and new penalties use
@compat public AbstractInverseProblem, AbstractLinearSolverSpec, Subproblem, AbstractPenalty, check, init, reinit!,
       solve!, isbackendterm, allocate, RegLSSpec, solverspec, AbstractConstraint
@compat public PenaltyTerm, ConstraintTerm
@compat public AbstractExecutor, Worker, paralleldims, foreachsubproblem, workers, withworker

end
