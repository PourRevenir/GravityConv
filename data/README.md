# Data

Large density models are not distributed with this repository. The examples
work with any 3D array, and `examples/03_model_from_mat.jl` shows how to load a
MATLAB `.mat` file with [MAT.jl](https://github.com/JuliaIO/MAT.jl).

If you want to reproduce the paper figures, obtain the SEG/EAGE salt model and
the Horseshoe model from their original sources and place them here, e.g.

```
data/
├── SEG_salt.mat
└── Horseshoe.mat
```

Please respect the licence of each model. The `.mat` files in this directory are
ignored by git (see `.gitignore`).