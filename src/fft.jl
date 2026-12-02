# ---------------------------------------------------------------------------
# FFT solver: circular convolution in the wavenumber domain
# ---------------------------------------------------------------------------
#
# For a single horizontal depth slice the field is a 2-D discrete convolution
# between the prism kernel and the density slice. Padding the kernel to the
# full linear-convolution length N = N_obs + N_model - 1 and using a circular
# convolution reproduces the *linear* convolution exactly, without wrap-around
# contamination. The density transform is the same for every component, so it
# is computed once per slice and shared by all requested components.

"""
    ForwardPlan

Precomputed FFT plans, padded axes and work buffers used by
[`forward!`](@ref). Build one with [`forward_plan`](@ref) and reuse it when the
same model and observation geometry are used repeatedly.
"""
struct ForwardPlan{D,I}
    model::GravityModel
    obs::Observation
    Nx::Int
    Ny::Int
    ntx::Int
    nty::Int
    tx::Matrix{Float64}        # 1 × Nx padded observation x
    ty::Matrix{Float64}        # Ny × 1 padded observation y
    ξ0::Float64                # first cell centre, x
    η0::Float64                # first cell centre, y
    P::Matrix{Float64}
    P̂::Matrix{ComplexF64}
    plan_dft::D
    plan_idft::I
    threads::Bool
end

"""
    forward_plan(model, obs; threads = Threads.nthreads() > 1) -> ForwardPlan

Allocate the buffers and the FFT plans for the circular-convolution solver.

`threads` enables shared-memory parallelism over the requested components
(only useful when several components are computed in one [`forward!`](@ref)
call). It is safe to leave it at its default.

Throws an `ArgumentError` if the observation grid is not uniformly sampled at
the model cell size, which the convolution theorem requires.
"""
function forward_plan(model::GravityModel, obs::Observation;
                      threads::Bool = Threads.nthreads() > 1)
    gr = model.grid
    _check_uniform(obs.x, gr.dx, "x")
    _check_uniform(obs.y, gr.dy, "y")

    ntx, nty = length(obs.x), length(obs.y)
    Nx = ntx + gr.nx - 1
    Ny = nty + gr.ny - 1

    txpad = _pad_axis(obs.x, gr.nx, gr.dx)
    typad = _pad_axis(obs.y, gr.ny, gr.dy)
    tx = Matrix(reshape(txpad, 1, Nx))
    ty = Matrix(reshape(typad, Ny, 1))

    P = zeros(Float64, Ny, Nx)
    P̂ = zeros(ComplexF64, Ny ÷ 2 + 1, Nx)
    plan_dft = plan_rfft(P)
    plan_idft = plan_irfft(P̂, Ny)

    return ForwardPlan(model, obs, Nx, Ny, ntx, nty, tx, ty,
                       cell_centers_x(gr)[1], cell_centers_y(gr)[1],
                       P, P̂, plan_dft, plan_idft, threads)
end

# The kernel is sampled at the padded observation axis with the *first* cell
# centre as source; the n - 1 extra points carry the negative lags, so that the
# circular convolution below equals the linear convolution.
function _pad_axis(t::Vector{Float64}, n::Int, d::Float64)
    n == 1 && return copy(t)
    pad = [t[1] - k * d for k in (n - 1):-1:1]
    return vcat(t, pad)
end

function _check_uniform(t::Vector{Float64}, d::Float64, axis::String)
    length(t) < 2 && return nothing
    step = t[2] - t[1]
    tol = 1e-8 * abs(d)
    if abs(step - d) > tol
        throw(ArgumentError(
            "method = :fft requires the observation grid to be sampled at the " *
            "model cell size along $axis: got spacing $(step) m, cell size $(d) m. " *
            "Use method = :direct for arbitrary observation grids."))
    end
    for i in 2:(length(t) - 1)
        if abs((t[i+1] - t[i]) - step) > tol
            throw(ArgumentError(
                "method = :fft requires uniformly spaced observations, but the " *
                "$axis spacing changes around index $i. Use method = :direct."))
        end
    end
    return nothing
end

"""
    forward!(plan::ForwardPlan, components) -> Dict{Symbol, Matrix{Float64}}

Compute one or more field components with the FFT solver, reusing the buffers
and FFT plans held by `plan`.

Computing several components in one call is substantially cheaper than calling
this once per component, because the density spectrum is shared.

Each returned matrix has size `(length(obs.y), length(obs.x))`; the first index
runs over `y`.
"""
function forward!(plan::ForwardPlan, components)
    comps = _as_tuple(components)
    _validate_components(comps)
    isempty(comps) && throw(ArgumentError("no components requested"))

    gr = plan.model.grid
    n = length(comps)

    # One accumulator per component; one scratch pair per component so that the
    # component loop can run in parallel without sharing mutable state.
    Ĝ = [zeros(ComplexF64, size(plan.P̂)) for _ in 1:n]
    scratch = [(zeros(Float64, size(plan.P)), zeros(ComplexF64, size(plan.P̂)))
               for _ in 1:n]

    for k in 1:gr.nz
        _slice_is_empty(plan.model.density, k) && continue

        _fill_density_slice!(plan.P, plan.model.density, k, gr)
        mul!(plan.P̂, plan.plan_dft, plan.P)

        if plan.threads && Threads.nthreads() > 1 && n > 1
            Threads.@threads for idx in 1:n
                K, K̂ = scratch[idx]
                _accumulate_slice!(Ĝ[idx], K, K̂, plan, comps[idx], k)
            end
        else
            for idx in 1:n
                K, K̂ = scratch[idx]
                _accumulate_slice!(Ĝ[idx], K, K̂, plan, comps[idx], k)
            end
        end
    end

    out = Dict{Symbol, Matrix{Float64}}()
    g = Matrix{Float64}(undef, plan.Ny, plan.Nx)
    for (idx, c) in enumerate(comps)
        mul!(g, plan.plan_idft, Ĝ[idx])
        out[c] = g[1:plan.nty, 1:plan.ntx]   # crop back to the observation grid
    end
    return out
end

function _accumulate_slice!(Ĝk::Matrix{ComplexF64}, K::Matrix{Float64},
                            K̂::Matrix{ComplexF64}, plan::ForwardPlan,
                            component::Symbol, k::Int)
    gr = plan.model.grid
    ζ = gr.z_top + (k - 0.5) * gr.dz
    f = _term(Val(component))
    @inbounds @. K = prism_kernel(f, plan.ξ0 - plan.tx, plan.η0 - plan.ty,
                                  ζ - plan.obs.z, gr.dx, gr.dy, gr.dz)
    mul!(K̂, plan.plan_dft, K)
    @inbounds @. Ĝk += K̂ * plan.P̂
    return nothing
end

function _fill_density_slice!(P::Matrix{Float64}, ρ::Array{Float64,3},
                              k::Int, gr::PrismGrid)
    fill!(P, 0.0)
    @inbounds for i in 1:gr.ny, j in 1:gr.nx
        P[i, j] = ρ[j, i, k]     # input is [ix, iy, iz], P is [iy, ix]
    end
    return nothing
end

function _slice_is_empty(ρ::Array{Float64,3}, k::Int)
    @inbounds for j in axes(ρ, 1), i in axes(ρ, 2)
        iszero(ρ[j, i, k]) || return false
    end
    return true
end

# --- helpers shared with the public API --------------------------------------

_as_tuple(c::Symbol) = (c,)
_as_tuple(c::Union{Tuple,AbstractVector}) = Tuple(Symbol.(c))

function _validate_components(comps)
    for c in comps
        c in COMPONENTS || throw(ArgumentError(
            "unknown component :$c; valid components are " *
            join((":" .* String.(COMPONENTS)), ", ")))
    end
    return nothing
end

"""
    forward(model, obs; components = (:gz,), method = :fft, threads = ...) -> Dict{Symbol, Matrix{Float64}}

Compute the gravitational field of `model` at the observation points `obs`.

# Arguments
- `model::GravityModel`: 3D density model on a regular prism grid.
- `obs::Observation`: observation grid on a single horizontal surface.
- `components`: one component name or a collection of them, drawn from
  [`COMPONENTS`](@ref) (`:gx, :gy, :gz, :txx, :tyy, :tzz, :txy, :txz, :tyz`).
- `method`: `:fft` (default) for the fast circular-convolution solver, or
  `:direct` for the `O(N_obs N_cells)` reference solver.
- `threads`: parallelise over components (FFT method only).

# Returns
A `Dict{Symbol, Matrix{Float64}}` mapping each requested component to a matrix
of size `(length(obs.y), length(obs.x))`. Gravity components are in **mGal**,
gradient-tensor components in **mGal/m** (multiply by `1e4` for Eötvös).

# Example
```julia
grid  = PrismGrid(60, 60, 30; dx = 20, dy = 20, dz = 20)
ρ     = zeros(60, 60, 30)
ρ[20:40, 20:40, 1:5] .= 300.0
model = GravityModel(grid, ρ)
obs   = Observation(-600:20:600, -600:20:600, -50.0)

fields = forward(model, obs; components = (:gz, :tzz))
gz, tzz = fields[:gz], fields[:tzz]
```
"""
function forward(model::GravityModel, obs::Observation;
                 components = (:gz,), method::Symbol = :fft,
                 threads::Bool = Threads.nthreads() > 1)
    comps = _as_tuple(components)
    _validate_components(comps)
    isempty(comps) && throw(ArgumentError("no components requested"))

    if method === :fft
        return forward!(forward_plan(model, obs; threads = threads), comps)
    elseif method === :direct || method === :linear
        return Dict(c => direct_field(model, obs, c) for c in comps)
    end
    throw(ArgumentError("unknown method :$method; use :fft or :direct"))
end

"""
    forward(model, obs, component; kwargs...) -> Matrix{Float64}

Shorthand for `forward(model, obs; components = component)[component]`, for the
common case of a single field component.

```julia
gz = forward(model, obs, :gz)
```
"""
forward(model::GravityModel, obs::Observation, component::Symbol; kwargs...) =
    forward(model, obs; components = component, kwargs...)[component]
