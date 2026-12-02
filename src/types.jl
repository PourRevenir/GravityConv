# ---------------------------------------------------------------------------
# Geometry and model containers
# ---------------------------------------------------------------------------

"""
    PrismGrid(nx, ny, nz; dx, dy, dz, cx = 0, cy = 0, z_top = 0)

Regular grid of `nx × ny × nz` right rectangular prisms ("cells") used to
discretise a 3D density model.

All lengths are in **metres**. The cell with indices `(j, i, k)`
(`1 ≤ j ≤ nx`, `1 ≤ i ≤ ny`, `1 ≤ k ≤ nz`) is centred at

    x = cx + (j - (nx + 1) / 2) * dx
    y = cy + (i - (ny + 1) / 2) * dy
    z = z_top + (k - 1/2) * dz

so the model is centred on `(cx, cy)` horizontally and its top face lies
exactly at `z = z_top`.

The `z` axis points **downwards**, which is the geophysical convention: the
model occupies `z ≥ z_top`, and observation points above the model have
`z < z_top` (typically a small negative number, or `z_top` itself for a
ground survey).

# Keywords
- `dx, dy, dz`: cell size along each axis (metres, strictly positive).
- `cx, cy`: horizontal coordinates of the model centre (metres).
- `z_top`: depth of the top face of the model (metres).

# Example
```julia
grid = PrismGrid(100, 100, 50; dx = 20, dy = 20, dz = 20)   # 2 km × 2 km × 1 km
```
"""
struct PrismGrid
    nx::Int
    ny::Int
    nz::Int
    dx::Float64
    dy::Float64
    dz::Float64
    cx::Float64
    cy::Float64
    z_top::Float64
end

function PrismGrid(nx::Integer, ny::Integer, nz::Integer;
                   dx::Real, dy::Real, dz::Real,
                   cx::Real = 0.0, cy::Real = 0.0, z_top::Real = 0.0)
    (nx > 0 && ny > 0 && nz > 0) ||
        throw(ArgumentError("grid size must be positive, got ($nx, $ny, $nz)"))
    (dx > 0 && dy > 0 && dz > 0) ||
        throw(ArgumentError("cell size must be positive, got ($dx, $dy, $dz)"))
    return PrismGrid(Int(nx), Int(ny), Int(nz),
                     Float64(dx), Float64(dy), Float64(dz),
                     Float64(cx), Float64(cy), Float64(z_top))
end

"""
    cell_centers_x(grid) -> AbstractVector{Float64}

`x` coordinates of the cell centres, increasing. See [`PrismGrid`](@ref).
"""
cell_centers_x(g::PrismGrid) = g.cx .+ ((1:g.nx) .- (g.nx + 1) / 2) .* g.dx

"""
    cell_centers_y(grid) -> AbstractVector{Float64}

`y` coordinates of the cell centres, increasing.
"""
cell_centers_y(g::PrismGrid) = g.cy .+ ((1:g.ny) .- (g.ny + 1) / 2) .* g.dy

"""
    cell_centers_z(grid) -> AbstractVector{Float64}

`z` coordinates of the cell centres, increasing downwards.
"""
cell_centers_z(g::PrismGrid) = g.z_top .+ ((1:g.nz) .- 0.5) .* g.dz

"""
    grid_extent(grid) -> (; x, y, z)

Outer bounding box of the model, as a named tuple of `(min, max)` pairs.
"""
function grid_extent(g::PrismGrid)
    xs = cell_centers_x(g)
    ys = cell_centers_y(g)
    return (x = (xs[1] - g.dx / 2, xs[end] + g.dx / 2),
            y = (ys[1] - g.dy / 2, ys[end] + g.dy / 2),
            z = (g.z_top, g.z_top + g.nz * g.dz))
end

function Base.show(io::IO, g::PrismGrid)
    print(io, "PrismGrid(", g.nx, " x ", g.ny, " x ", g.nz, " cells, ",
          g.dx, " x ", g.dy, " x ", g.dz, " m, z_top = ", g.z_top, ")")
end

"""
    GravityModel(grid, density)

3D density model defined on a regular prism grid.

`density` is indexed as `density[ix, iy, iz]` and must have size
`(grid.nx, grid.ny, grid.nz)`. `density[ix, iy, iz]` is the density of the
cell centred at `(cell_centers_x(grid)[ix], cell_centers_y(grid)[iy],
cell_centers_z(grid)[iz])`.

Density is in **kg/m³**. Only density contrasts matter for the gravitational
field, so absolute densities and density contrasts are both acceptable as long
as the model is self-consistent.

# Example
```julia
grid = PrismGrid(50, 50, 20; dx = 20, dy = 20, dz = 20)
ρ = zeros(50, 50, 20)
ρ[20:30, 20:30, 1:5] .= 400.0             # 400 kg/m³ block in the top 100 m
model = GravityModel(grid, ρ)
```
"""
struct GravityModel
    grid::PrismGrid
    density::Array{Float64,3}

    function GravityModel(grid::PrismGrid, density::AbstractArray{<:Real,3})
        expected = (grid.nx, grid.ny, grid.nz)
        size(density) == expected || throw(DimensionMismatch(
            "density has size $(size(density)), expected $expected = (nx, ny, nz); " *
            "the array is indexed as density[ix, iy, iz]"))
        all(isfinite, density) ||
            throw(ArgumentError("density contains NaN or Inf"))
        return new(grid, Array{Float64,3}(density))
    end
end

function Base.show(io::IO, m::GravityModel)
    ρ = m.density
    frac = count(!iszero, ρ) / max(length(ρ), 1)
    print(io, "GravityModel(", m.grid, ", density in [", minimum(ρ), ", ",
          maximum(ρ), "] kg/m^3, ", round(100 * frac; digits = 1),
          "% non-zero)")
end

"""
    Observation(x, y, z)
    Observation(x, y, z)          # y a scalar -> a profile along x
    Observation(x, y, z)          # both vectors -> a map on a regular grid

Observation points at which the field is evaluated.

`z` is the elevation of the whole observation grid: this package evaluates a
**single horizontal observation surface** at a time (which is what makes the
convolution separable). For a survey line, pass a scalar `y`.

The vectors must be strictly increasing. For the FFT method (`method = :fft`)
they must also be uniformly spaced with the *same* spacing as the model cells
(`dx`, `dy`); the direct method (`method = :direct`) has no such restriction.

# Example
```julia
obs = Observation(-1000:20:1000, -1000:20:1000, -50.0)  # 2 km x 2 km map, 50 m above the ground
line = Observation(-2000:20:2000, 0.0, -50.0)           # a profile along x
```
"""
struct Observation
    x::Vector{Float64}
    y::Vector{Float64}
    z::Float64

    function Observation(x::AbstractVector{<:Real}, y::AbstractVector{<:Real},
                         z::Real)
        isempty(x) && throw(ArgumentError("observation x is empty"))
        isempty(y) && throw(ArgumentError("observation y is empty"))
        (all(isfinite, x) && all(isfinite, y) && isfinite(z)) ||
            throw(ArgumentError("observation coordinates must be finite"))
        xs = Vector{Float64}(x)
        ys = Vector{Float64}(y)
        _check_strictly_increasing(xs, "x")
        _check_strictly_increasing(ys, "y")
        return new(xs, ys, Float64(z))
    end
end

Observation(x::AbstractVector{<:Real}, y::Real, z::Real) =
    Observation(x, [Float64(y)], Float64(z))

function _check_strictly_increasing(v::Vector{Float64}, name::String)
    for i in 2:length(v)
        v[i] > v[i-1] || throw(ArgumentError(
            "observation $name must be strictly increasing, but " *
            "$(name)[$(i-1)] = $(v[i-1]) and $(name)[$i] = $(v[i])"))
    end
    return nothing
end
