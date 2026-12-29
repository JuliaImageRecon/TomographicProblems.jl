@testitem "Aqua" tags = [:aqua] begin
  using Aqua
  using RegularizedLeastSquares: NoNormalization, MeasurementBasedNormalization, SystemMatrixBasedNormalization
  # How the normalizations of RegularizedLeastSquares are written to plan files is defined here
  own = [NoNormalization, MeasurementBasedNormalization, SystemMatrixBasedNormalization]
  Aqua.test_all(TomographicProblems; piracies=(; treat_as_own=own))
end
