

# hwbs

Heterogeneous Whole Brain Simulations.

Simulator aimed at whole-brain models composed of heterogeneous neural mass model. The models are heterogeneous in their form (equations or ANN-based), formalisms (discrete-time or continuous-time models), numerical methods.


## Key design decisions

- Using JAX: GPU acceleration, gradients if needed, efficient vmap.
- Tests in pytest.
- type annotations everywhere.

