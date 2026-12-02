# ---------------------------------------------------------------------------
# Analytic kernels of a homogeneous right rectangular prism
# ---------------------------------------------------------------------------
#
# For a homogeneous prism occupying a volume V, the gravitational field is
#
#     g_i(r) = G ρ ∫_V (s_i - r_i) / |s - r|³ dV                    (vector)
#
#     T_ij(r) = G ρ ∫_V [ 3 (s_i - r_i)(s_j - r_j) / |s - r|⁵
#                         - δ_ij / |s - r|³ ] dV                  (tensor)
#
# and each of the nine independent components has a closed form obtained by
# evaluating an antiderivative at the eight corners of the prism with
# alternating signs:
#
#     ∫_V f dV = Σ_{i,j,k ∈ {0,1}} (-1)^(i+j+k) f(corner_ijk)
#
# with the corner offset from the prism centre. The functions below are the
# antiderivatives, one per component. They were checked in the test suite
# against numerical (Gauss-Legendre) volume quadrature, which is independent
# of these formulas.

"""
    GRAV_CONST

Gravitational constant expressed in the unit system of this package.

Lengths are in metres and densities in kg/m³, and the fields returned by
[`forward`](@ref) are in **mGal** (`1 mGal = 1e-5 m/s²`). The SI value of the
gravitational constant is `6.67430e-11 m³ kg⁻¹ s⁻²`; multiplying by `1e5` to
convert m/s² into mGal gives `6.67430e-6`, which is the constant used here.

Sanity check: a 1 km cube of density 1000 kg/m³ observed 1 km above its centre
produces `|g_z| ≈ 6.3 mGal`, just below the `6.67 mGal` of the equivalent
point mass.
"""
const GRAV_CONST = 6.67430e-6

"""
    COMPONENTS

Names of the nine field components understood by [`forward`](@ref):
the gravity vector `:gx, :gy, :gz` and the six independent components of the
gravity gradient tensor `:txx, :tyy, :tzz, :txy, :txz, :tyz`.
"""
const COMPONENTS = (:gx, :gy, :gz, :txx, :tyy, :tzz, :txy, :txz, :tyz)

@inline _radius(u::Float64, v::Float64, w::Float64) = sqrt(u * u + v * v + w * w)

# --- antiderivatives, expressed in the prism-local coordinates ---------------
# u = ξ - x, v = η - y, w = ζ - z, i.e. the vector from the observation point
# to the cell centre; the corners are then u ± dx/2 etc.

@inline function _f_gz(u::Float64, v::Float64, w::Float64)
    r = _radius(u, v, w)
    return u * log(v + r) + v * log(u + r) - w * atan(u * v, w * r)
end

@inline _f_gx(u::Float64, v::Float64, w::Float64) = _f_gz(v, w, u)
@inline _f_gy(u::Float64, v::Float64, w::Float64) = _f_gz(w, u, v)

@inline function _f_txx(u::Float64, v::Float64, w::Float64)
    r = _radius(u, v, w)
    return atan(v * w, u * r)
end

@inline function _f_tyy(u::Float64, v::Float64, w::Float64)
    r = _radius(u, v, w)
    return atan(w * u, v * r)
end

@inline function _f_tzz(u::Float64, v::Float64, w::Float64)
    r = _radius(u, v, w)
    return atan(u * v, w * r)
end

@inline function _f_txy(u::Float64, v::Float64, w::Float64)
    r = _radius(u, v, w)
    return -log(w + r)
end

@inline function _f_txz(u::Float64, v::Float64, w::Float64)
    r = _radius(u, v, w)
    return -log(v + r)
end

@inline function _f_tyz(u::Float64, v::Float64, w::Float64)
    r = _radius(u, v, w)
    return -log(u + r)
end

# --- component dispatch ------------------------------------------------------

@inline _term(::Val{:gx}) = _f_gx
@inline _term(::Val{:gy}) = _f_gy
@inline _term(::Val{:gz}) = _f_gz
@inline _term(::Val{:txx}) = _f_txx
@inline _term(::Val{:tyy}) = _f_tyy
@inline _term(::Val{:tzz}) = _f_tzz
@inline _term(::Val{:txy}) = _f_txy
@inline _term(::Val{:txz}) = _f_txz
@inline _term(::Val{:tyz}) = _f_tyz

function _term(component::Symbol)
    component in COMPONENTS || throw(ArgumentError(
        "unknown component :$component; valid components are " *
        join((":" * String(c) for c in COMPONENTS), ", ")))
    return _term(Val(component))
end

# --- prism kernel ------------------------------------------------------------

"""
    prism_kernel(f, x, y, z, dx, dy, dz) -> Float64

Closed-form volume integral `∫_prism f dV` for one prism of size
`dx × dy × dz` whose centre sits at the offset `(x, y, z)` from the
observation point, multiplied by [`GRAV_CONST`](@ref).

`f` is one of the nine antiderivatives above (see the internal `_term`
dispatch). This is the elementary building block of both the direct and the
FFT solvers; it is exported mainly so that the FFT path can be validated
against it.
"""
@inline function prism_kernel(f::F, x::Float64, y::Float64, z::Float64,
                              dx::Float64, dy::Float64, dz::Float64) where {F}
    # prism-local corner coordinates, lower corner first
    X1 = x - 0.5 * dx
    Y1 = y - 0.5 * dy
    Z1 = z - 0.5 * dz
    X2 = X1 + dx
    Y2 = Y1 + dy
    Z2 = Z1 + dz

    # Σ (-1)^(i+j+k) f(corner), with i, j, k ∈ {0, 1}
    total = f(X1, Y1, Z1) - f(X2, Y1, Z1) - f(X1, Y2, Z1) - f(X1, Y1, Z2) +
            f(X2, Y2, Z1) + f(X2, Y1, Z2) + f(X1, Y2, Z2) - f(X2, Y2, Z2)

    return GRAV_CONST * total
end

"""
    MGAL_PER_M_TO_E

Conversion factor from mGal/m (the unit of the gradient-tensor components
returned by [`forward`](@ref)) to Eötvös: `1 E = 1e-9 s⁻² = 1e-4 mGal/m`, so
multiply a tensor component by `MGAL_PER_M_TO_E` to obtain Eötvös.
"""
const MGAL_PER_M_TO_E = 1e4
