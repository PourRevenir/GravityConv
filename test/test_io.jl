@testset "npy round trip" begin
    rng = MersenneTwister(11)
    dir = mktempdir()
    for shape in ((7,), (3, 4), (2, 3, 4))
        A = randn(rng, shape)
        path = joinpath(dir, "a_$(length(shape))d.npy")
        write_npy(path, A)
        @test read_npy(path) == A
        @test size(read_npy(path)) == shape
    end

    # the header promised by the format: magic, version, 64-byte alignment
    A = randn(rng, 3, 5)
    path = joinpath(dir, "hdr.npy")
    write_npy(path, A)
    raw = read(path)
    @test raw[1:6] == UInt8[0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]
    @test raw[7] == 1 && raw[8] == 0
    hlen = Int(ltoh(reinterpret(UInt16, raw[9:10])[1]))
    @test (10 + hlen) % 64 == 0
    @test raw[11] == UInt8('{')
end

@testset "save_result" begin
    grid = PrismGrid(3, 3, 2; dx = 10.0, dy = 10.0, dz = 10.0)
    model = GravityModel(grid, fill(200.0, 3, 3, 2))
    obs = Observation(-10.0:10.0:10.0, -10.0:10.0:10.0, -20.0)
    fields = forward(model, obs; components = (:gz, :tzz))

    dir = joinpath(mktempdir(), "out")
    save_result(dir, obs, fields; meta = Dict("note" => "unit test"))

    @test isfile(joinpath(dir, "tx.npy"))
    @test isfile(joinpath(dir, "ty.npy"))
    @test isfile(joinpath(dir, "gz.npy"))
    @test isfile(joinpath(dir, "tzz.npy"))
    @test isfile(joinpath(dir, "meta.txt"))

    @test read_npy(joinpath(dir, "tx.npy")) == obs.x
    @test read_npy(joinpath(dir, "gz.npy")) == fields[:gz]

    text = read(joinpath(dir, "meta.txt"), String)
    @test occursin("note = unit test", text)
    @test occursin("tz = ", text)
end
