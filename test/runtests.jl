using Test
using Random
using LinearAlgebra
using GravityConv

include("quadrature.jl")

@testset "GravityConv.jl" begin
    include("test_kernels.jl")
    include("test_fft.jl")
    include("test_api.jl")
    include("test_io.jl")
end
