# RegularizedLeastSquares Solvers

The solvers of [RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl)
([documentation](https://juliaimagerecon.github.io/RegularizedLeastSquares.jl/stable/)) are
the backend of TomographicProblems for linear problems. Each solver has a spec, whose fields are the keyword
options of the solver under the same names and with the same defaults; the RegularizedLeastSquares
docstrings of the solvers explain them in detail. An option left at `nothing` is computed by the
solver. The docstrings below say what each solver needs from a data term and which penalties and
constraints it takes; `solve` checks this before any subproblem is built. A wrong value, such as a
negative number of iterations, throws an error when the spec is constructed.

!!! warning "Weights differ from RegularizedLeastSquares"
    In TomographicProblems, `λ` means the same for every solver: the problem is `½‖Ax − b‖² + ∑ R(x)` with
    `L1(λ) = λ‖x‖₁` and `L2(λ) = λ/2 ‖x‖²`. The solvers of RegularizedLeastSquares differ in how they weight their
    terms, so TomographicProblems passes some of them a different number. To get the same result from
    RegularizedLeastSquares directly, use these weights:

    | solver | `L2(λ)` | other penalties with `λ` |
    |:-------|:--------|:-------------------------|
    | `CGNR`, `Kaczmarz`, `PseudoInverse` | `λ` | |
    | `ADMM` | `λ` | `2λ` |
    | `FISTA`, `OptISTA`, `POGM`, `SplitBregman` | `λ/2` | `λ` |

    `OSSART` applies a penalty once per pass, and so does `Kaczmarz` with a penalty other than `L2`. They do not
    minimize this problem, and their `λ` cannot be compared to that of other solvers.
    Terms of RegularizedLeastSquares in `penalties` are passed on unchanged ([Use Terms of the Backend](@ref)).

Code that keeps the solver and its options apart, such as the parameters of a reconstruction
package, builds the spec with `TomographicProblems.solverspec`. It takes the solver types of
RegularizedLeastSquares as names, and leaves out the options a solver doesn't have, so the same
options work with every solver.

```@docs
TomographicProblems.RegLSSpec
CGNRSpec
KaczmarzSpec
FISTASpec
OptISTASpec
POGMSpec
ADMMSpec
SplitBregmanSpec
DirectSolverSpec
PseudoInverseSpec
OSSARTSpec
TomographicProblems.solverspec
```
