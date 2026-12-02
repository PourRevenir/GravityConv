# All nine field components in one pass, then export for plotting.
#
#     julia --project=. examples/02_full_tensor.jl

using GravityConv

grid = PrismGrid(40, 40, 20; dx = 25.0, dy = 25.0, dz = 25.0)
ρ = zeros(40, 40, 20)
ρ[14:27, 14:27, 1:8] .= 250.0
model = GravityModel(grid, ρ)

obs = Observation(-500.0:25.0:500.0, -500.0:25.0:500.0, -100.0)

# One call, one pass over the depth slices: the density spectrum is shared by
# all nine components.
fields = forward(model, obs; components = COMPONENTS)

for component in COMPONENTS
    A = fields[component]
    println(rpad(string(component), 5),
            " min/max = ", round(minimum(A); sigdigits = 4), " / ",
            round(maximum(A); sigdigits = 4),
            component in (:gx, :gy, :gz) ? " mGal" : " mGal/m")
end

# The gradient tensor is returned in mGal/m; multiply by MGAL_PER_M_TO_E for Eotvos.
println("largest |tzz|    = ",
        round(maximum(abs, fields[:tzz]) * MGAL_PER_M_TO_E; sigdigits = 4), " E")

dir = joinpath(@__DIR__, "..", "out", "full_tensor")
save_result(dir, obs, fields;
            meta = Dict("model" => "single block", "density_contrast" => 250.0))
println("written to ", abspath(dir))