# GravityConv.jl

Fast 3D forward modelling of the **gravity vector** and the **full gravity
gradient tensor** in Julia.

Given a density model discretised into a regular grid of right rectangular
prisms, GravityConv evaluates the gravity vector (`gx`, `gy`, `gz`) and the six
independent components of the gravity gradient tensor (`Txx`, `Tyy`, `Tzz`,
`Txy`, `Txz`, `Tyz`) on a horizontal observation surface, using an
FFT-accelerated circular convolution.

> **Status: research code, provided as-is.** This package accompanies a
> research paper and is not actively maintained. It is released so that the
> results can be reproduced and reused; issues and pull requests may go
> unanswered, and the API may change without notice. The numerics *are*
> validated — see [Accuracy](#accuracy).

## Features

- **Nine components in one call.** The gravity vector and the six independent
  tensor components share a single pass over the model.
- **Two independent solvers.** `method = :fft` (default, `O(N log N)`) and
  `method = :direct` (`O(N_obs · N_cells)`, exact reference implementation).
- **Consistent units.** Lengths in metres, densities in kg/m³, gravity in mGal,
  gradient tensor in mGal/m.
- **No hidden global state.** The grid spacing is part of the model, not a
  global constant; nothing about the geometry is hard-coded.
- **Reusable plans.** `forward_plan` / `forward!` allocate the FFT plans and
  work buffers once and reuse them.
- **NumPy export.** `save_result` writes `.npy` arrays that `numpy.load` reads
  directly, for plotting with matplotlib.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/PourRevenir/GravityConv.jl")
```

or, for a local clone:

```julia
Pkg.develop(path = "/path/to/GravityConv.jl")
```

Requires Julia ≥ 1.9. The only non-stdlib dependency is
[FFTW.jl](https://github.com/JuliaMath/FFTW.jl).

## Quick start

```julia
using GravityConv

# 1.2 km × 1.2 km × 600 m model with 20 m cells
grid = PrismGrid(60, 60, 30; dx = 20.0, dy = 20.0, dz = 20.0)

# 400 m × 400 m × 100 m block, 300 kg/m³ density contrast, at the top of the model
ρ = zeros(60, 60, 30)
ρ[21:40, 21:40, 1:5] .= 300.0
model = GravityModel(grid, ρ)

# 61 × 61 observations, 50 m above the ground, sampled at the cell size
obs = Observation(-600.0:20.0:600.0, -600.0:20.0:600.0, -50.0)

gz = forward(model, obs, :gz)          # 61 × 61 matrix, in mGal
```

Output of `examples/01_quickstart.jl`:

```
GravityModel(PrismGrid(60 x 60 x 30 cells, 20.0 x 20.0 x 20.0 m, z_top = 0.0),
             density in [0.0, 300.0] kg/m^3, 1.9% non-zero)
model extent: (x = (-600.0, 600.0), y = (-600.0, 600.0), z = (0.0, 600.0))
observation grid : (61, 61)
gz               : 0.0056 .. 0.7516 mGal
```

All nine components are obtained from a single call, which is substantially
cheaper than nine separate calls because the density spectrum is shared:

```julia
fields = forward(model, obs; components = COMPONENTS)
gz, tzz = fields[:gz], fields[:tzz]
```

## Conventions

These are the easiest thing to get wrong, so they are stated explicitly.

| Quantity | Convention |
|---|---|
| Lengths | metres |
| Density | kg/m³, indexed `density[ix, iy, iz]`, size `(nx, ny, nz)` |
| Cell `(ix, iy, iz)` centre | `x = cx + (ix - (nx+1)/2)·dx`, `y = …`, `z = z_top + (iz - 1/2)·dz` |
| `z` axis | points **downwards**; the model occupies `z ≥ z_top` |
| Observation height | `obs.z`, typically above the model (`obs.z < z_top`) |
| Returned fields | `gz` in **mGal**, tensor components in **mGal/m** (× `MGAL_PER_M_TO_E` for Eötvös) |
| Returned matrix | size `(length(obs.y), length(obs.x))`, first index over `y` |

The output layout matches what plotting functions expect:

```julia
heatmap(obs.x, obs.y, gz)     # or pcolormesh(obs.x, obs.y, gz) in Python
```

The FFT method requires the observation grid to be uniformly sampled at the
model cell size (`dx`, `dy`) — the convolution theorem needs a common sampling
interval. The direct method accepts arbitrary observation points.

## API

| Function | Purpose |
|---|---|
| `PrismGrid(nx, ny, nz; dx, dy, dz, cx=0, cy=0, z_top=0)` | regular prism grid |
| `GravityModel(grid, density)` | density model, validated against the grid |
| `Observation(x, y, z)` | observation surface; `y` may be a scalar for a profile |
| `forward(model, obs; components, method, threads)` | compute fields, returns `Dict{Symbol, Matrix{Float64}}` |
| `forward(model, obs, component; ...)` | shorthand returning a single matrix |
| `forward_plan(model, obs)` / `forward!(plan, components)` | reuse FFT plans and buffers |
| `direct_field(model, obs, component)` | the reference solver, always available |
| `COMPONENTS` | `(:gx, :gy, :gz, :txx, :tyy, :tzz, :txy, :txz, :tyz)` |
| `cell_centers_x/y/z(grid)`, `grid_extent(grid)` | geometry helpers |
| `save_result(dir, obs, fields; meta)` | write `.npy` + `meta.txt` |
| `write_npy(path, A)` / `read_npy(path)` | NumPy I/O |

## Method

**Direct summation** evaluates, for every prism and every observation point,
the closed-form volume integral of the prism kernel. It is exact and simple,
which is why it is kept as the reference.

**FFT (circular convolution).** For each horizontal depth slice, the field is a
2-D discrete convolution between the prism kernel and the density slice. The
kernel is sampled on an axis padded with `n - 1` points carrying the negative
lags, so the circular convolution of length `N = n_obs + n_cell - 1` equals the
linear convolution exactly — no wrap-around contamination, no taper, no
approximation. Slices that are entirely zero are skipped.

Because the density transform does not depend on the component, requesting
several components at once transforms the density once per slice instead of once
per slice and component.

## Accuracy

Three independent checks back the implementation:

1. **Kernels vs numerical quadrature.** Each of the nine closed-form prism
   kernels is compared against Gauss–Legendre volume quadrature of the defining
   integral — a formula-independent reference — at several geometries
   (agreement to `rtol = 1e-9`, i.e. quadrature accuracy).
2. **FFT vs direct.** Random models, all nine components, several grid sizes:
   the two solvers agree to `1e-10` of the peak amplitude (measured: `~1e-15`).
3. **Cross-check with an existing reference.** The closed forms agree with the
   classic MATLAB `prismgrav.m` eight-corner formulation.

Run the suite with:

```julia
using Pkg; Pkg.test("GravityConv")
```

## Performance

`examples/04_benchmark.jl`, single-threaded, Julia 1.13, cube models of
`n × n × n/2` cells with `n × n` observations:

| n | obs. points | direct [s] | fft [s] | speed-up | max rel. diff |
|---|---|---|---|---|---|
| 10 | 100 | 0.006 | < 0.001 | 16× | 2.0e-15 |
| 15 | 225 | 0.042 | 0.001 | 42× | 3.4e-15 |
| 20 | 400 | 0.192 | 0.002 | 89× | 4.1e-15 |
| 25 | 625 | 0.565 | 0.004 | 144× | 7.2e-15 |

The gap widens with problem size, as expected from `O(N_obs N_cells)` versus
`O(N log N)`.

A real model for scale: the SEG/EAGE salt model, 676 × 676 × 210 cells (96 M
prisms) at 20 m spacing, 676 × 676 observations, one component (`gz`),
single-threaded — 117 s, 272 MiB allocated.

## Examples

| File | Content |
|---|---|
| `examples/01_quickstart.jl` | single block, vertical gravity |
| `examples/02_full_tensor.jl` | all nine components, export for plotting |
| `examples/03_model_from_mat.jl` | load a MATLAB `.mat` density model |
| `examples/04_benchmark.jl` | direct vs FFT cost and agreement |

```bash
julia --project=. examples/01_quickstart.jl
```

`examples/03` additionally needs `MAT.jl`, which is deliberately not a
dependency of the package:

```julia
using Pkg; Pkg.add("MAT")
```

## Limitations

- **One observation surface per call.** That is what makes the problem
  convolution-separable. Observations at varying elevations require one call
  per level (or `method = :direct`).
- **No topography.** The model must live on the regular grid; approximate
  topography by shifting the observation surface, or use `:direct` with
  per-point elevations.
- **Uniform cell size**, no local refinement.
- **Memory.** Buffers scale with `(length(obs.x) + nx) × (length(obs.y) + ny)`;
  the FFT path holds roughly `2 + n_components` such arrays.
- **No GPU backend.** The code is plain CPU Julia.
- **Density axes** are `[ix, iy, iz]`; transpose/permute your array if your data
  uses another order.

## Repository layout

```
GravityConv/
├── src/
│   ├── GravityConv.jl   module, includes, exports
│   ├── types.jl         PrismGrid, GravityModel, Observation
│   ├── kernels.jl       closed-form prism kernels, GRAV_CONST
│   ├── direct.jl        direct summation solver
│   ├── fft.jl           circular-convolution solver, plan API
│   └── io.jl            .npy I/O and result export
├── examples/
├── test/
└── Project.toml
```

## Citation

If you use this code in a publication, please cite the accompanying paper and
the archived release of this software. Machine-readable metadata is in
`CITATION.cff`; a Zenodo DOI will be added after the first archived release.

```bibtex
@software{Yang_GravityConv_2026,
  author  = {Yaokun Yang},
  title   = {{GravityConv.jl}: fast 3D gravity vector and gradient-tensor
             forward modelling by circular convolution},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/PourRevenir/GravityConv.jl},
  note    = {DOI: to be added}
}
```

## Author

Yaokun Yang, Central South University — yangyaokun@csu.edu.cn

## License

MIT — see `LICENSE`.