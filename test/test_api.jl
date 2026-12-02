@testset "input validation" begin
    grid = PrismGrid(3, 3, 3; dx = 10.0, dy = 10.0, dz = 10.0)

    @test_throws DimensionMismatch GravityModel(grid, zeros(3, 3, 2))
    @test_throws ArgumentError GravityModel(grid, fill(NaN, 3, 3, 3))
    @test_throws ArgumentError PrismGrid(0, 3, 3; dx = 1.0, dy = 1.0, dz = 1.0)
    @test_throws ArgumentError PrismGrid(3, 3, 3; dx = -1.0, dy = 1.0, dz = 1.0)
    @test_throws ArgumentError Observation([0.0, -10.0], [0.0], 0.0)

    model = GravityModel(grid, fill(100.0, 3, 3, 3))
    obs = Observation(0.0:10.0:40.0, 0.0:10.0:40.0, -20.0)

    @test_throws ArgumentError forward(model, obs; components = :bogus)
    @test_throws ArgumentError forward(model, obs; method = :bogus)
    @test_throws ArgumentError forward(model, obs; components = Symbol[])

    # :fft needs the observation spacing to match the cell size
    off = Observation(0.0:25.0:100.0, [0.0], -20.0)
    @test_throws ArgumentError forward(model, off; method = :fft)
    @test forward(model, off; method = :direct)[:gz] isa Matrix{Float64}

    # :fft needs uniform sampling
    uneven = Observation([0.0, 10.0, 40.0], [0.0], -20.0)
    @test_throws ArgumentError forward(model, uneven; method = :fft)
end

@testset "degenerate geometries" begin
    # a profile: y is a single value, the result is a 1 x ntx row
    grid = PrismGrid(4, 1, 2; dx = 10.0, dy = 10.0, dz = 10.0)
    model = GravityModel(grid, fill(300.0, 4, 1, 2))
    line = Observation(-30.0:10.0:30.0, 0.0, -20.0)
    gz = forward(model, line; components = :gz)[:gz]
    @test size(gz) == (1, 7)
    @test gz ≈ direct_field(model, line, :gz) rtol = 1e-10

    # an all-zero model gives an all-zero field (and must not divide by zero)
    zero_model = GravityModel(grid, zeros(4, 1, 2))
    zero_field = forward(zero_model, line; components = :gz)[:gz]
    @test all(iszero, zero_field)
end

@testset "component selection" begin
    grid = PrismGrid(3, 3, 2; dx = 10.0, dy = 10.0, dz = 10.0)
    model = GravityModel(grid, fill(100.0, 3, 3, 2))
    obs = Observation(-10.0:10.0:10.0, [-10.0, 0.0, 10.0], -20.0)

    one = forward(model, obs; components = :gz)
    @test collect(keys(one)) == [:gz]
    @test one[:gz] isa Matrix{Float64}

    many = forward(model, obs; components = (:gz, :tzz))
    @test sort!(collect(keys(many))) == [:gz, :tzz]

    @test forward(model, obs; components = COMPONENTS) isa Dict{Symbol,Matrix{Float64}}
end

@testset "single-component shorthand" begin
    grid = PrismGrid(3, 3, 2; dx = 10.0, dy = 10.0, dz = 10.0)
    model = GravityModel(grid, fill(150.0, 3, 3, 2))
    obs = Observation(-10.0:10.0:10.0, -10.0:10.0:10.0, -20.0)

    @test forward(model, obs, :gz) == forward(model, obs; components = :gz)[:gz]
    @test forward(model, obs, :tzz; method = :direct) ≈
          forward(model, obs, :tzz) rtol = 1e-10
end
