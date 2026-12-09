# hwbs

**hwbs** is a simulator of whole-brain network models with heterogeneous nodes. It builds on
the framework of [The Virtual Brain](https://www.thevirtualbrain.org) (TVB): node models
coupled through a connectome with conduction delays, and observed through monitors. Its key
features are:

- **Continuous- and discrete-time models**, including models built on trained neural networks.
- **Any mix in one network**: of these models, of integration methods, and of time steps.
- **Input and output ports**, through which models of any kind couple in the same way.
- **Written in [JAX](https://docs.jax.dev)**: a simulation is one compiled function, which
  runs on CPU or GPU.
- **Sweeps and gradients** over model parameters, connection weights and delays, with
  `jax.vmap` and `jax.grad`, without recompiling.

> **Warning:** hwbs is early-stage software. Before relying on its results, check them against
> an established simulator such as TVB, on the closest problem that both can simulate.

## Install

```bash
pip install "hwbs @ git+https://gitlab.ebrains.eu/viktorsip/hwbs.git"          # CPU
pip install "hwbs[cuda] @ git+https://gitlab.ebrains.eu/viktorsip/hwbs.git"    # NVIDIA GPU
```

In a [uv](https://docs.astral.sh/uv/) project, `uv add` takes the same arguments. hwbs needs
Python 3.12 or later.

## Example

Here is a minimal example with limited scientific value, but demonstrating the concepts of
coupling different models. We build cortical network with a Wilson–Cowan model, and couple
it both ways to a Montbrió–Pazó–Roxin thalamus. Each subnetwork uses a different integration
methods.

```python
import numpy as np
import hwbs
from hwbs.models import MontbrioPazoRoxin, WilsonCowan
from hwbs.monitors import TemporalAverage

rng = np.random.default_rng(0)
n, m = 8, 2                                    # cortical and thalamic nodes

cortex = hwbs.Subnetwork(WilsonCowan(), name="cortex", size=n, method="heun", dt=0.01)
cortex.connect(weights=rng.uniform(0, 0.4, (n, n)), source="e", target="e",
               lengths=rng.uniform(10, 80, (n, n)), velocity=5.0)   # mm, mm/ms
cortex.set_monitors(TemporalAverage("e", dt=1.0))

thalamus = hwbs.Subnetwork(MontbrioPazoRoxin(), name="thalamus", size=m, method="rk4", dt=0.01)
thalamus.set_monitors(TemporalAverage("r", dt=1.0))

net = hwbs.Network([cortex, thalamus])
net.connect(source=(cortex, "e"), target=(thalamus, "Cr"), weights=np.full((m, n), 0.1), bridge="linear")
net.connect(source=(thalamus, "r"), target=(cortex, "e"), weights=np.full((n, m), 1.0), bridge="linear")

res = net.simulate(init={"cortex": "zeros", "thalamus": "zeros"}, T=1000.0)   # ms
res["cortex"][0].data.shape                    # (1000, 8, 1): time, nodes, channels
```

## Documentation

- [Concepts](docs/concepts.md): the few ideas the API is built on.
- [Theory](docs/theory.md): the mathematical model being simulated.
- [Tutorials](docs/tutorials/index.md): six short notebooks, from a first simulation to
  sweeps and gradients.
- [Validation](docs/validation/index.md): TVB demos rebuilt in hwbs, and compared.
- [Changelog](CHANGELOG.md).

The API reference is built with the documentation site:

```bash
uv run --group docs mkdocs serve
```

## Development

See the [developer guide](docs/developer.md) for the architecture, the package layout and the
tests. `scripts/check.sh` runs every check: ruff, pyright, pytest at float64 and float32, and
the strict documentation build.

## License

Licensed under the Apache License, Version 2.0. See LICENSE for details.

## Acknowledgements

This project/research has received funding from the European Union’s Horizon Europe Programme under the Specific Grant Agreement No. 101137289 (Virtual Brain Twin Project).
