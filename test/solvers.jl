@testsnippet Solvers begin
  using Tomograms, RegularizedLeastSquares, Random
  using TomographicProblems: Context, DataTerm, TomographicProblem, Transformed, L1, L2, PositiveProjection, CGNRSpec,
                             KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec,
                             DirectSolverSpec, PseudoInverseSpec, OSSARTSpec
  n = 16
  A, b = rand(40, n), rand(40)
  W = [(k == 1 ? sqrt(1 / n) : sqrt(2 / n)) * cos(pi * (2j - 1) * (k - 1) / (2n)) for k in 1:n, j in 1:n]  # DCT
  xdom = ImageDomain(GridGeometry((n,)))
  ctx = Context(Vector{Float64})
  # solves with TomographicProblems and with RegularizedLeastSquares directly, from the same seed
  function compare(spec, solver; term=DataTerm(A=A, b=b), data=b, penalties=(), constraints=(), image=identity)
    Random.seed!(3)
    x = vec(parent(TomographicProblems.solve(TomographicProblem(xdom, term; penalties, constraints), spec)))
    Random.seed!(3)
    y = image(solve!(solver, data))
    isapprox(x, y; rtol=1e-8)
  end
end

@testitem "Solvers: every option reaches the solver" tags = [:solvers] setup = [Solvers] begin
  @test compare(CGNRSpec(; iterations=7, relTol=1e-3), CGNR(A; reg=L2Regularization(0.1), iterations=7, relTol=1e-3);
                penalties=[L2(0.1)])
  @test compare(KaczmarzSpec(; iterations=5, shuffleRows=true, seed=7),
                Kaczmarz(A; reg=[L2Regularization(0.1), L1Regularization(1e-3)], iterations=5, shuffleRows=true,
                         seed=7); penalties=[L2(0.1), L1(1e-3)])
  @test compare(FISTASpec(; iterations=20, rho=0.01, restart=:gradient),
                FISTA(A; reg=TransformedRegularization(L1Regularization(1e-3), W), iterations=20, rho=0.01,
                      restart=:gradient); penalties=[Transformed(W, L1(1e-3))])
  @test compare(OptISTASpec(; iterations=20), OptISTA(A; reg=L1Regularization(1e-3), iterations=20);
                penalties=[L1(1e-3)])
  @test compare(POGMSpec(; iterations=20, sigma_fac=0.5), POGM(A; reg=L1Regularization(1e-3), iterations=20,
                                                              sigma_fac=0.5); penalties=[L1(1e-3)])
  @test compare(DirectSolverSpec(), DirectSolver(A; reg=[L2Regularization(0.1)]); penalties=[L2(0.1)])
  @test compare(PseudoInverseSpec(), PseudoInverse(A; reg=[L2Regularization(0.1)]); penalties=[L2(0.1)])
  @test compare(OSSARTSpec(; iterations=5, relaxation=0.5), OSSART(A; iterations=5, relaxation=0.5))
  rows = RegularizedLeastSquares.LinearOperatorCollection.RowBlockOp(A, 4)
  @test compare(OSSARTSpec(; iterations=5), OSSART(A; blocks=rows, iterations=5); term=DataTerm(A=rows, b=b))
end

@testitem "Solvers: ADMM and SplitBregman split off transforms" tags = [:solvers] setup = [Solvers] begin
  G = rand(n - 1, n)                  # not orthogonal
  eye = RegularizedLeastSquares.opEye(Float64, n; S=Vector{Float64})
  @test compare(ADMMSpec(; iterations=10, rho=0.5),
                ADMM(A; reg=[L1Regularization(2e-3), L2Regularization(1e-2)], regTrafo=[G, eye], iterations=10,
                     rho=0.5); penalties=[Transformed(G, L1(1e-3)), L2(1e-2)])
  @test compare(SplitBregmanSpec(; iterations=5),
                SplitBregman(A; reg=[L1Regularization(1e-3), PositiveRegularization()], regTrafo=[G], iterations=5);
                penalties=[Transformed(G, L1(1e-3))], constraints=[PositiveProjection()])
  # a constraint without a penalty
  zeroterm = L1Regularization(0.0)
  for (spec, solver) in ((ADMMSpec(), ADMM), (SplitBregmanSpec(), SplitBregman))
    @test compare(spec, solver(A; reg=[zeroterm, PositiveRegularization()], regTrafo=[eye]); constraints=[PositiveProjection()])
  end
  # from the normal equations
  @test compare(ADMMSpec(), ADMM(nothing; AHA=A' * A, reg=[L1Regularization(2e-3)], regTrafo=[G]);
                term=DataTerm(AHA=A' * A, AHb=A' * b), data=A' * b, penalties=[Transformed(G, L1(1e-3))])
  # with a basis that is not orthogonal: the transform acts on the image B c
  B = rand(n, n)
  @test compare(ADMMSpec(), ADMM(A * B; reg=[L1Regularization(2e-3)], regTrafo=[G * B]);
                term=DataTerm(A=A * B, b=b, basis=B), penalties=[Transformed(G, L1(1e-3))], image=c -> B * c)
end

@testitem "Solvers: the weights of the penalties" tags = [:solvers] setup = [Solvers] begin
  using LinearAlgebra
  # all solvers minimize 1/2 ||A x - b||^2 + penalties; if this fails for one, its weights in terms.jl are wrong
  Random.seed!(5)
  A = randn(40, n) + 2 * Matrix(I, 40, n)
  b = A * [isodd(i) ? 1.0 : 0.0 for i in 1:n] + 0.3 * randn(40)
  minimum(spec, penalty) =
    vec(parent(TomographicProblems.solve(TomographicProblem(xdom, DataTerm(; A, b); penalties=[penalty]), spec)))
  lambda = 8.0
  gradient = [FISTASpec(; iterations=2000), OptISTASpec(; iterations=1000), POGMSpec(; iterations=1000)]
  splitting = [ADMMSpec(; iterations=1000, rho=5.0, iterationsCG=50, tolInner=1e-12),
               SplitBregmanSpec(; iterations=1, iterationsInner=1000, rho=5.0, iterationsCG=50, tolInner=1e-12)]
  folding = [CGNRSpec(; iterations=100), KaczmarzSpec(; iterations=5000), PseudoInverseSpec()]
  # L2(lambda) = lambda/2 ||x||^2
  for spec in [folding; gradient; splitting]
    @test minimum(spec, L2(lambda)) ≈ (A' * A + lambda * I) \ (A' * b) rtol = 1e-6
  end
  # L2 of a transform that is not orthogonal
  P = Matrix(I, n, n) + 0.5 * diagm(1 => ones(n - 1))
  for spec in splitting
    @test minimum(spec, Transformed(P, L2(lambda))) ≈ (A' * A + lambda * P' * P) \ (A' * b) rtol = 1e-6
  end
  # L1: the gradient of the data term is -lambda sign(x) where x is not zero, and at most lambda elsewhere
  for spec in [gradient; splitting]
    x = minimum(spec, L1(lambda))
    g, zeros = A' * (A * x - b), abs.(x) .< 1e-8
    @test 0 < count(zeros) < n
    @test g[.!zeros] ≈ -lambda * sign.(x[.!zeros]) rtol = 1e-5
    @test all(<=(lambda * (1 + 1e-5)), abs.(g[zeros]))
  end
end

@testitem "Solvers: what the specs check" tags = [:solvers] setup = [Solvers] begin
  solveit(spec; term=DataTerm(A=A, b=b), kwargs...) =
    TomographicProblems.solve(TomographicProblem(xdom, term; kwargs...), spec)
  @test solveit(ADMMSpec(); penalties=[L1(1e-3), Transformed(W, L1(1e-3)), L2(1.0)]) isa
        Tomogram
  @test_throws "allows 1 penalties" solveit(OSSARTSpec(); penalties=[L1(1.0), L2(1.0)])
  @test_throws "as a matrix" solveit(DirectSolverSpec(); term=DataTerm(A=RegularizedLeastSquares.opEye(Float64, n),
                                                                      b=b[1:n]))
  @test_throws "needs the forward operator" solveit(OSSARTSpec(); term=DataTerm(AHA=A' * A, AHb=A' * b))
  # DirectSolver without an L2 penalty, with a projection
  @test all(>=(0), parent(solveit(DirectSolverSpec(); constraints=[PositiveProjection()])))
end

@testitem "Solvers: initial guess and callbacks" tags = [:solvers] setup = [Solvers] begin
  using TomographicProblems: Separable
  # x0 in the data term reaches the solver
  x0 = rand(n)
  @test compare(KaczmarzSpec(; iterations=1), Kaczmarz(A; iterations=1); term=DataTerm(A=A, b=b, x0=x0)) == false
  Random.seed!(3)
  x = vec(parent(TomographicProblems.solve(TomographicProblem(xdom, DataTerm(A=A, b=b, x0=x0)),
                                           KaczmarzSpec(; iterations=1))))
  @test x ≈ solve!(Kaczmarz(A; iterations=1), b; x0)
  @test_throws "x0 has 3 values" DataTerm(A=A, b=b, x0=rand(3))
  # a callback per subproblem, made for its index
  xdom2 = ImageDomain(GridGeometry((n,)); axes=(x=GridAxis(1), frame=1:3))
  subproblems = Separable(:frame, 3) do f, c
    DataTerm(A=A, b=f .* b)
  end
  made = Dict{Any,StoreConvergenceCallback}()
  lk = ReentrantLock()
  factory(i) = lock(() -> (made[i] = StoreConvergenceCallback()), lk)
  TomographicProblems.solve(TomographicProblem(xdom2, subproblems; storage=Vector{Float64}), CGNRSpec(; iterations=4);
                            callbacks=factory)
  @test sort(collect(keys(made)); by=i -> i.frame) == [(frame=1,), (frame=2,), (frame=3,)]
  @test all(cb -> length(cb.convMeas[:residual]) == 5, values(made))
end

@testitem "Solvers: a spec from a solver and shared options" tags = [:solvers] setup = [Solvers] begin
  using TomographicProblems: solverspec
  options = (iterations=7, rho=nothing, relTol=1e-3, iterationsCG=5)
  @test solverspec(FISTASpec; options...) == FISTASpec(; iterations=7, relTol=1e-3)
  @test solverspec(ADMMSpec; options...) == ADMMSpec(; iterations=7, relTol=1e-3, iterationsCG=5)
  @test solverspec(RegularizedLeastSquares.FISTA; options...) == solverspec(FISTASpec; options...)
  @test solverspec(RegularizedLeastSquares.Kaczmarz; options...) == KaczmarzSpec(; iterations=7)
  @test solverspec(RegularizedLeastSquares.OSSART) isa OSSARTSpec
end

@testitem "Solvers: values of a spec are checked" tags = [:solvers] begin
  @test_throws "iterations must be positive" CGNRSpec(; iterations=0)
  @test_throws "relaxation must lie in (0, 2)" OSSARTSpec(; relaxation=2)
  @test_throws "restart must be" FISTASpec(; restart=:other)
  @test ADMMSpec(; rho=[0.1, 0.2]).rho == [0.1, 0.2]
end

@testitem "Solvers: a solver of a user" tags = [:solvers] begin
  using Tomograms
  using TomographicProblems: AbstractLinearSolverSpec, Subproblem

  # A plain struct as spec, without AbstractImageReconstruction
  Base.@kwdef struct LandweberSpec <: AbstractLinearSolverSpec
    iterations::Int = 200
    step::Float64 = 0.5
  end
  struct LandweberState{T}
    term::T
    spec::LandweberSpec
  end
  TomographicProblems.check(::TomographicProblem, ::LandweberSpec) = nothing
  TomographicProblems.init(sp::Subproblem, spec::LandweberSpec; ctx) = LandweberState(sp.term, spec)
  function TomographicProblems.solve!(s::LandweberState; callbacks=nothing)
    (; A, b) = s.term
    x = zeros(size(A, 2))
    foreach(_ -> x .+= s.spec.step .* (A' * (b .- A * x)), 1:s.spec.iterations)
    x
  end

  A = [i == j ? 0.9 : 0.01 for i in 1:16, j in 1:16]
  truth = rand(4, 4)
  xdomain = ImageDomain(GridGeometry((4, 4)); axes=(x=GridAxis(1), y=GridAxis(2)))
  problem = TomographicProblem(xdomain, DataTerm(; A, b=A * vec(truth)))
  @test parent(TomographicProblems.solve(problem, LandweberSpec())) ≈ truth
end
