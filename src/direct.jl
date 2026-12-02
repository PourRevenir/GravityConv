# ---------------------------------------------------------------------------
# Direct summation ("linear convolution") -- the reference implementation
# ---------------------------------------------------------------------------

"""
    direct_field(model, obs, component) -> Matrix{Float64}

Evaluate one field component by explicit summation over every prism:

    g[i, j] = Σ_cells ρ_cell · K(x_j - x_cell, y_i - y_cell, z - z_cell)

This is an `O(N_obs · N_cells)` reference implementation. It is exact (up to
floating point) and accepts arbitrary observation points, but it is far slower
than the FFT method for anything but small models. Its main purpose is to
validate the FFT solver.

`component` is one of [`COMPONENTS`](@ref).

The returned matrix has size `(length(obs.y), length(obs.x))`, i.e. the first
index runs over `y` and the second over `x`. This matches what plotting
functions expect (`heatmap(obs.x, obs.y, field)`).
"""
function direct_field(model::GravityModel, obs::Observation, component::Symbol)
    f = _term(component)                 # validates the component name
    return _direct_field(model, obs, f)
end

function _direct_field(model::GravityModel, obs::Observation, f::F) where {F}
    gr = model.grid
    ρ = model.density
    g = zeros(Float64, length(obs.y), length(obs.x))

    xs = cell_centers_x(gr)
    ys = cell_centers_y(gr)
    zs = cell_centers_z(gr)
    xr = permutedims(obs.x)              # 1 × ntx
    yc = reshape(obs.y, :, 1)            # nty × 1
    tz = obs.z

    @inbounds for k in 1:gr.nz, i in 1:gr.ny, j in 1:gr.nx
        ρc = ρ[j, i, k]
        iszero(ρc) && continue
        ξ = xs[j]
        η = ys[i]
        ζ = zs[k]
        @. g += ρc * prism_kernel(f, ξ - xr, η - yc, ζ - tz, gr.dx, gr.dy, gr.dz)
    end

    return g
end

# Convenience: evaluate several components with one call.
function _direct_fields(model::GravityModel, obs::Observation, comps)
    return Dict(c => direct_field(model, obs, c) for c in comps)
end
