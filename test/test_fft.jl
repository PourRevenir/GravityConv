@testset "FFT solver against direct summation" begin
    rng = MersenneTwister(2024)
    for (nx, ny, nz) in ((6, 5, 3), (9, 7, 4), (12, 12, 6))
        grid = PrismGrid(nx, ny, nz; dx = 20.0, dy = 25.0, dz = 30.0, z_top = 10.0)
        ρ = 300.0 .+ 200.0 .* randn(rng, nx, ny, nz)
        model = GravityModel(grid, ρ)
        obs = Observation(-40.0:20.0:40.0, -50.0:25.0:50.0, -30.0)

        fast = forward(model, obs; components = COMPONENTS)
        for component in COMPONENTS
            slow = direct_field(model, obs, component)
            @testset "$(nx)x$(ny)x$(nz) $component" begin
                @test maximum(abs, fast[component] .- slow) <=
                      1e-10 * maximum(abs, slow)
            end
        end
    end
end

@testset "padded grid: offset and larger observation area" begin
    rng = MersenneTwister(7)
    grid = PrismGrid(5, 4, 3; dx = 20.0, dy = 20.0, dz = 20.0, z_top = 0.0)
    model = GravityModel(grid, 500.0 .* rand(rng, 5, 4, 3))

    # observation grid much larger than the model and not centred on it
    obs = Observation(-200.0:20.0:200.0, -100.0:20.0:300.0, -50.0)

    for component in (:gz, :gx, :tzz, :txy)
        fast = forward(model, obs; components = component)[component]
        slow = direct_field(model, obs, component)
        @test maximum(abs, fast .- slow) <= 1e-10 * maximum(abs, slow)
    end
end

@testset "plan reuse" begin
    grid = PrismGrid(4, 4, 2; dx = 10.0, dy = 10.0, dz = 10.0)
    model = GravityModel(grid, fill(250.0, 4, 4, 2))
    obs = Observation(-20.0:10.0:20.0, -20.0:10.0:20.0, -20.0)

    plan = forward_plan(model, obs)
    a = forward!(plan, (:gz,))
    b = forward!(plan, (:gz, :tzz))

    @test a[:gz] ≈ b[:gz] rtol = 1e-14
    @test b[:tzz] ≈ direct_field(model, obs, :tzz) rtol = 1e-10
    @test collect(keys(a)) == [:gz]
end

@testset "empty density slices are skipped" begin
    grid = PrismGrid(4, 4, 3; dx = 10.0, dy = 10.0, dz = 10.0)
    ρ = zeros(4, 4, 3)
    ρ[:, :, 2] .= 400.0                 # only the middle slice is populated
    model = GravityModel(grid, ρ)
    obs = Observation(-20.0:10.0:20.0, -20.0:10.0:20.0, -20.0)

    fast = forward(model, obs; components = :gz)[:gz]
    slow = direct_field(model, obs, :gz)
    @test maximum(abs, fast .- slow) <= 1e-10 * maximum(abs, slow)
end
