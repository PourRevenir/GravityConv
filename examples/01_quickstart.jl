# Quick start: the gravity anomaly of a single buried block.
#
#     julia --project=. examples/01_quickstart.jl

using GravityConv

# 1.2 km x 1.2 km x 600 m model, 20 m cells
grid = PrismGrid(60, 60, 30; dx = 20.0, dy = 20.0, dz = 20.0)

# 400 m x 400 m x 100 m block with a 300 kg/m3 density contrast at the top
ρ = zeros(60, 60, 30)
ρ[21:40, 21:40, 1:5] .= 300.0

model = GravityModel(grid, ρ)
println(model)
println("model extent: ", grid_extent(grid))

# 61 x 61 observations, 50 m above the ground, same 20 m sampling as the cells
obs = Observation(-600.0:20.0:600.0, -600.0:20.0:600.0, -50.0)

gz = forward(model, obs, :gz)

println("observation grid : ", size(gz))
println("gz               : ", round(minimum(gz); digits = 4), " .. ",
        round(maximum(gz); digits = 4), " mGal")