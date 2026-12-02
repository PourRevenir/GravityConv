# Forward modelling of a density model stored in a MATLAB .mat file.
#
# MAT.jl is deliberately *not* a dependency of GravityConv. Run this example in
# an environment that has both packages, e.g.
#
#     julia> using Pkg
#     julia> Pkg.add(["GravityConv", "MAT"])     # or Pkg.develop(path = "...")
#
# and then, optionally passing the model file:
#
#     julia examples/03_model_from_mat.jl path/to/model.mat

using GravityConv
using MAT

path = isempty(ARGS) ? "SEG_salt.mat" : ARGS[1]

file = matopen(path)
varname = keys(file)[1]              # or pass the variable name explicitly
ρ_raw = Float64.(read(file, varname))
close(file)
println("read variable '", varname, "' with size ", size(ρ_raw),
        ", range ", round.(extrema(ρ_raw); sigdigits = 4))

# GravityConv indexes the density array as density[ix, iy, iz]. If your file
# stores [iy, ix, iz] (the layout used by the models in the accompanying
# paper), permute the first two axes:
#
#     ρ_raw = permutedims(ρ_raw, (2, 1, 3))

# GravityConv expects kg/m³ and metres. The SEG/EAGE salt model stores a
# density *contrast* in g/cm³, so scale it up by 1e3. Adjust or drop this line
# for models that are already in kg/m³.
ρ = 1000.0 .* ρ_raw
println("density used: ", round.(extrema(ρ); sigdigits = 4), " kg/m^3")

nx, ny, nz = size(ρ)
grid = PrismGrid(nx, ny, nz; dx = 20.0, dy = 20.0, dz = 20.0)
model = GravityModel(grid, ρ)

# observation grid over the whole model, 50 m above the ground
half_x = (nx - 1) * 20.0 / 2
half_y = (ny - 1) * 20.0 / 2
obs = Observation(-half_x:20.0:half_x, -half_y:20.0:half_y, -50.0)

@time gz = forward(model, obs, :gz)
println("gz               : ", round(minimum(gz); digits = 3), " .. ",
        round(maximum(gz); digits = 3), " mGal")

save_result(joinpath(@__DIR__, "..", "out", "from_mat"), obs, Dict(:gz => gz);
            meta = Dict("source" => path, "variable" => varname,
                        "density_scale" => 1000.0))