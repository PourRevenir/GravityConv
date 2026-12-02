module GravityConv

using LinearAlgebra
using FFTW

include("types.jl")
include("kernels.jl")
include("direct.jl")
include("fft.jl")
include("io.jl")

export PrismGrid, GravityModel, Observation
export COMPONENTS, GRAV_CONST, MGAL_PER_M_TO_E, prism_kernel
export cell_centers_x, cell_centers_y, cell_centers_z, grid_extent
export forward, forward_plan, forward!, direct_field, ForwardPlan
export write_npy, read_npy, save_result

end # module
