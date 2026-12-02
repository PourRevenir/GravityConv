@testset "kernels against Gauss quadrature" begin
    dx, dy, dz = 20.0, 20.0, 20.0
    z_top = 90.0
    grid = PrismGrid(1, 1, 1; dx = dx, dy = dy, dz = dz, z_top = z_top)
    density = 1000.0
    model = GravityModel(grid, fill(density, 1, 1, 1))

    lo = (-dx / 2, -dy / 2, z_top)
    hi = (dx / 2, dy / 2, z_top + dz)

    for point in ((0.0, 0.0, 0.0), (13.0, -7.0, -25.0), (35.0, 22.0, 40.0))
        obs = Observation([point[1]], [point[2]], point[3])
        for component in COMPONENTS
            @testset "$component at $point" begin
                got = direct_field(model, obs, component)[1, 1]
                want = quadrature_component(component, point, lo, hi, density)
                @test isapprox(got, want; rtol = 1e-9, atol = 1e-15)
            end
        end
    end
end

@testset "sign conventions" begin
    # A prism below the observer must attract downwards (positive g_z) and must
    # pull the observer towards it horizontally.
    grid = PrismGrid(1, 1, 1; dx = 20.0, dy = 20.0, dz = 20.0, z_top = 100.0)
    model = GravityModel(grid, fill(500.0, 1, 1, 1))

    below = Observation([0.0], [0.0], 0.0)
    @test direct_field(model, below, :gz)[1, 1] > 0

    offset = Observation([80.0], [0.0], 0.0)     # observer is +x of the prism
    @test direct_field(model, offset, :gx)[1, 1] < 0   # pulled towards -x
end

@testset "superposition" begin
    grid = PrismGrid(3, 2, 2; dx = 20.0, dy = 20.0, dz = 20.0)
    ρ = reshape(collect(1.0:12.0) .* 100, 3, 2, 2)
    model = GravityModel(grid, ρ)
    obs = Observation([-20.0, 0.0, 20.0], [-20.0, 0.0, 20.0], -40.0)

    total = direct_field(model, obs, :gz)
    parts = zeros(size(total))
    for k in 1:2, i in 1:2, j in 1:3
        cell = zeros(3, 2, 2)
        cell[j, i, k] = ρ[j, i, k]
        parts .+= direct_field(GravityModel(grid, cell), obs, :gz)
    end
    @test total ≈ parts rtol = 1e-12
end
