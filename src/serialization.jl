# Penalties, constraints and normalizations in plan files of AbstractImageReconstruction.jl, for every modality and the
# styles that fall back to it. Solver specs are parameters and need no methods here.

# The types listed here are written; other penalties and constraints, such as `Transformed`, `Projection`,
# `PlugAndPlay` or those of other packages, define their own `lower` and `lift`.

using AbstractImageReconstruction: AbstractModality, StructUtils
import RegularizedLeastSquares

# By their fields
for P in (L2, L1, TV, L21, Nuclear, LLR, OnPart)
  @eval StructUtils.lower(::AbstractModality, x::$P) = StructUtils.make(Dict{String, Any}, x)
end
for P in (L2, L1, TV, L21, Nuclear, LLR)
  @eval StructUtils.lift(m::AbstractModality, ::Type{T}, source::AbstractDict) where {T <: $P} =
    StructUtils.make(m, T, source)
end

# Without fields
for P in (RealProjection, PositiveProjection, RegularizedLeastSquares.NoNormalization,
          RegularizedLeastSquares.MeasurementBasedNormalization, RegularizedLeastSquares.SystemMatrixBasedNormalization)
  @eval StructUtils.lower(::AbstractModality, ::$P) = Dict{String, Any}()
  @eval StructUtils.lift(::AbstractModality, ::Type{$P}, source::AbstractDict) = $P(), source
end

# OnPart has only the constructor without type parameters
function StructUtils.lift(m::AbstractModality, ::Type{T}, source::AbstractDict) where {T <: OnPart}
  term = first(StructUtils.lift(m, fieldtype(T, :term), source["term"]))
  return OnPart(Tuple(Symbol.(source["part"])), term), source
end
