# Direct summation vs FFT: cost and agreement as the model grows.
#
#     julia --project=. examples/04_benchmark.jl

using GravityConv

function run(n)
    grid = PrismGrid(n, n, n ÷ 2; dx = 20.0, dy = 20.0, dz = 20.0)
    ρ = 200.0 .* rand(n, n, n ÷ 2)
    model = GravityModel(grid, ρ)

    half = 10.0 * (n - 1)
    obs = Observation(-half:20.0:half, -half:20.0:half, -50.0)

    forward(model, obs, :gz; method = :direct)   # warm up
    forward(model, obs, :gz; method = :fft)

    t_direct = @elapsed g_direct = forward(model, obs, :gz; method = :direct)
    t_fft    = @elapsed g_fft    = forward(model, obs, :gz; method = :fft)

    err = maximum(abs, g_fft - g_direct) / maximum(abs, g_direct)
    return t_direct, t_fft, err, size(g_direct)
end

println(rpad("n", 5), rpad("obs points", 12), rpad("direct [s]", 12),
        rpad("fft [s]", 10), rpad("speed-up", 10), "max rel. diff")
for n in (10, 15, 20, 25)
    t_direct, t_fft, err, sz = run(n)
    println(rpad(n, 5), rpad(sz[1] * sz[2], 12),
            rpad(round(t_direct; digits = 3), 12),
            rpad(round(t_fft; digits = 3), 10),
            rpad(round(t_direct / t_fft; digits = 1), 10),
            round(err; sigdigits = 3))
end