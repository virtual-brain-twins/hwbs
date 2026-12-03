# Tutorials

| Notebook | What it shows |
| --- | --- |
| [First simulation](01_first_simulation.ipynb) | A Wilson–Cowan network on a 32-region connectome, with delays: build, run, plot. |
| [Simulations with data-driven models](02_data_driven_models.ipynb) | A network of a trained recurrent model, read from a file. |
| [Writing a model](03_writing_model.ipynb) | Writing a new model, here the Hopf normal form, and using it in a network. |
| [Mixing models: Classic and data-driven models](04_mixing_classic_and_data_driven.ipynb) | Equations in one hemisphere and a trained model in the other. |
| [Mixing models: Colored noise](05_mixing_models_colored_noise.ipynb) | An MPR network driven by Ornstein–Uhlenbeck noise, the noise being a subnetwork of its own. |
| [Sweeps and gradients](06_sweeps_and_gradients.ipynb) | `jax.vmap` and `jax.grad` through `simulate`. |

!!! warning
    These examples serve only to illustrate hwbs concepts and use, and make no claim whatsoever on their scientific value.

## Running them locally

The notebooks read their data from `../data/`, relative to the notebook, as in the repository.
The simplest is to clone the repository and run them where they are.

To run a single notebook instead, download it with the button at the top of its page, and
the data it reads, [connectome_32.npz](../data/connectome_32.npz) and
[wilson_cowan_spdsr.npz](../data/wilson_cowan_spdsr.npz), into a folder `data/` beside the
notebook's own folder.
