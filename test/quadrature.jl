# ---------------------------------------------------------------------------
# Independent reference: Gauss-Legendre volume quadrature of the kernel
# integrals. Nothing in this file uses the closed-form prism formulas, so it
# can act as a third-party check on them.
# ---------------------------------------------------------------------------

function gauss_legendre(n::Int)
    x = zeros(n)
    w = zeros(n)
    for i in 1:n
        z = cos(pi * (i - 0.25) / (n + 0.5))
        for _ in 1:100
            p0, p1 = 1.0, z
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
            end
            dp = n * (z * p1 - p0) / (z^2 - 1)
            dz = -p1 / dp
            z += dz
            abs(dz) < 1e-15 && break
        end
        p0, p1 = 1.0, z
        for k in 2:n
            p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
        end
        dp = n * (z * p1 - p0) / (z^2 - 1)
        x[i] = z
        w[i] = 2 / ((1 - z^2) * dp^2)
    end
    return x, w
end

# integrand, in u = ξ - x, v = η - y, w = ζ - z
function integrand(component::Symbol, u::Float64, v::Float64, w::Float64)
    r2 = u * u + v * v + w * w
    r = sqrt(r2)
    r3 = r2 * r
    r5 = r3 * r2
    component === :gx && return u / r3
    component === :gy && return v / r3
    component === :gz && return w / r3
    component === :txx && return (3u * u - r2) / r5
    component === :tyy && return (3v * v - r2) / r5
    component === :tzz && return (3w * w - r2) / r5
    component === :txy && return 3u * v / r5
    component === :txz && return 3u * w / r5
    component === :tyz && return 3v * w / r5
    throw(ArgumentError("unknown component $component"))
end

"""
    quadrature_component(component, obs, lo, hi, density; n = 20)

Field component produced by one homogeneous prism with corners `lo` and `hi`
(density in kg/m³), evaluated at `obs`, by numerical volume quadrature.
"""
function quadrature_component(component::Symbol, obs, lo, hi, density;
                              n::Int = 20)
    nodes, weights = gauss_legendre(n)
    hx = (hi[1] - lo[1]) / 2
    hy = (hi[2] - lo[2]) / 2
    hz = (hi[3] - lo[3]) / 2
    cx = (hi[1] + lo[1]) / 2
    cy = (hi[2] + lo[2]) / 2
    cz = (hi[3] + lo[3]) / 2

    total = 0.0
    @inbounds for a in 1:n, b in 1:n, c in 1:n
        ξ = cx + hx * nodes[a]
        η = cy + hy * nodes[b]
        ζ = cz + hz * nodes[c]
        total += weights[a] * weights[b] * weights[c] *
                 integrand(component, ξ - obs[1], η - obs[2], ζ - obs[3])
    end
    return GRAV_CONST * density * total * hx * hy * hz
end
