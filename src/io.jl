# ---------------------------------------------------------------------------
# NumPy .npy and result-directory I/O
# ---------------------------------------------------------------------------

using Dates

"""
    write_npy(filename, A)

Write a real array to a NumPy `.npy` file (format 1.0, little-endian float64,
Fortran order).

`numpy.load` reads it directly, and because Julia arrays are column-major as
well, the index convention is preserved: `A[i, j]` becomes `arr[i, j]` in
Python. This is the hand-off format used by the plotting scripts of the
accompanying paper.
"""
function write_npy(filename::AbstractString, A::AbstractArray{<:Real})
    1 <= ndims(A) <= 3 ||
        throw(ArgumentError("write_npy supports 1-D to 3-D arrays, got $(ndims(A))-D"))

    B = copyto!(Array{Float64}(undef, size(A)), A)

    dims = join(size(A), ", ")
    shape = ndims(A) == 1 ? "($(size(A, 1)),)" : "($dims)"
    header = "{'descr': '<f8', 'fortran_order': True, 'shape': $shape, }"
    # total length (10-byte preamble + header) must be a multiple of 64
    header *= " " ^ mod(-(10 + sizeof(header) + 1), 64) * "\n"

    open(filename, "w") do io
        write(io, UInt8[0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59])  # "\x93NUMPY"
        write(io, UInt8(1))                                    # major
        write(io, UInt8(0))                                    # minor
        write(io, htol(UInt16(sizeof(header))))
        write(io, codeunits(header))
        write(io, B)          # raw bytes in memory order == Fortran order
    end
    return filename
end

"""
    read_npy(filename) -> Array{Float64}

Read a `.npy` file written by [`write_npy`](@ref) (or by `numpy.save` with
`dtype = '<f8'`).
"""
function read_npy(filename::AbstractString)
    open(filename, "r") do io
        magic = read(io, 6)
        magic == UInt8[0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59] ||
            throw(ArgumentError("$filename is not a .npy file (bad magic string)"))

        read(io, UInt8)                       # major version
        read(io, UInt8)                       # minor version
        hlen = Int(ltoh(read(io, UInt16)))
        header = String(read(io, hlen))

        occursin("'fortran_order': True", header) ||
            throw(ArgumentError("only Fortran-ordered .npy files are supported"))

        mdescr = match(r"'descr':\s*'([^']+)'", header)
        (mdescr !== nothing && mdescr.captures[1] == "<f8") ||
            throw(ArgumentError("only little-endian float64 (<f8) arrays are supported"))

        mshape = match(r"'shape':\s*\(([^)]*)\)", header)
        mshape === nothing && throw(ArgumentError("malformed .npy header in $filename"))
        parts = filter(!isempty, strip.(split(mshape.captures[1], ",")))
        dims = Tuple(parse.(Int, parts))

        A = Array{Float64}(undef, dims)
        read!(io, A)
        return A
    end
end

"""
    save_result(dir, obs, fields; meta = Dict{String,Any}())

Write the output of [`forward`](@ref) to `dir` as a set of `.npy` files plus a
plain-text `meta.txt`:

- `tx.npy`, `ty.npy`: the observation axes,
- `<component>.npy`: one array per component, shape `(length(obs.y), length(obs.x))`,
- `meta.txt`: observation elevation, array sizes, timestamp and the user-supplied
  `meta` entries.

This layout is what the paper's Python plotting scripts expect.
"""
function save_result(dir::AbstractString, obs::Observation,
                     fields::AbstractDict; meta = Dict{String,Any}())
    isempty(fields) && throw(ArgumentError("fields is empty"))
    mkpath(dir)

    write_npy(joinpath(dir, "tx.npy"), obs.x)
    write_npy(joinpath(dir, "ty.npy"), obs.y)

    names = sort!(collect(keys(fields)))
    for name in names
        write_npy(joinpath(dir, string(name, ".npy")), fields[name])
    end

    open(joinpath(dir, "meta.txt"), "w") do io
        println(io, "# GravityConv result")
        println(io, "tz = ", obs.z)
        println(io, "ntx = ", length(obs.x))
        println(io, "nty = ", length(obs.y))
        for name in names
            println(io, "size_", name, " = ", size(fields[name]))
        end
        println(io, "created = ", Dates.now())
        for key in sort!(collect(keys(meta)))
            println(io, key, " = ", meta[key])
        end
    end
    return dir
end
