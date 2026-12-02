# hwbs

**hwbs** simulates whole-brain network models whose nodes need not be alike. One network may
mix neural mass models and trained neural networks, continuous- and discrete-time dynamics,
integration methods, and time steps. It is written in [JAX](https://docs.jax.dev): a
simulation is one compiled function, which runs on CPU or GPU and can be `vmap`ped and
differentiated.

- **Subnetworks** of nodes sharing a model, joined by delayed connections, dense or sparse.
- **Several time steps** in one network. Each one is an exact multiple of the smallest, and a
  *bridge* says how each connection reads a source with a different step.
- **Delays are parameters.** A conduction-velocity sweep compiles once, and gradients with
  respect to the delays are available.
- **Monitors** record temporal averages, subsamples and BOLD. State noise and input noise,
  warm-up and continued runs are all reproducible from a seed.
- **Trained models**, RNNs and RSSMs, are read from a [documented file format](reference/trained-model-format.md).

!!! warning
    This is an early release of hwbs. We recommend evaluating hwbs against existing simulator such as TVB on the closest problem that both simulators support.

!!! warning
    The examples in the documentation serve to illustrate hwbs concepts and use, and make no claim whatsoever on their scientific value.

## Install

```bash
pip install git+https://gitlab.ebrains.eu/viktorsip/hwbs.git            # CPU
pip install "hwbs[cuda] @ git+https://gitlab.ebrains.eu/viktorsip/hwbs.git"  # NVIDIA GPU
```

hwbs needs Python 3.12 or later.

## Example

A Wilson–Cowan cortex with delays, coupled both ways to a Montbrió–Pazó–Roxin thalamus that
steps ten times faster:

```python
import numpy as np
import hwbs
from hwbs.models import MontbrioPazoRoxin, WilsonCowan
from hwbs.monitors import TemporalAverage

rng = np.random.default_rng(0)
n, m = 8, 2                                    # cortical and thalamic nodes

cortex = hwbs.Subnetwork(WilsonCowan(), name="cortex", size=n, method="heun", dt=0.1)
cortex.connect(weights=rng.uniform(0, 0.4, (n, n)), source="e", target="e",
               lengths=rng.uniform(10, 80, (n, n)), velocity=5.0)   # mm, mm/ms
cortex.set_monitors(TemporalAverage("e", dt=1.0))

thalamus = hwbs.Subnetwork(MontbrioPazoRoxin(), name="thalamus", size=m, method="rk4", dt=0.01)
thalamus.set_monitors(TemporalAverage("r", dt=1.0))

net = hwbs.Network([cortex, thalamus])
net.connect(source=(cortex, "e"), target=(thalamus, "Cr"), weights=np.full((m, n), 0.1),
            bridge="linear")                   # slow -> fast: interpolate
net.connect(source=(thalamus, "r"), target=(cortex, "e"), weights=np.full((n, m), 1.0),
            bridge="mean")                     # fast -> slow: average over the slow step

res = net.simulate(init={"cortex": "zeros", "thalamus": "zeros"}, T=1000.0)   # ms
res["cortex"][0].data.shape                    # (1000, 8, 1): time, nodes, channels
```

## Next

- [Concepts](concepts.md): the few ideas the API is built on.
- [Tutorials](tutorials/01_first_simulation.ipynb): six short notebooks, from a first
  simulation to sweeps and gradients.
- [Validation](validation/index.md): TVB demos rebuilt in hwbs, and compared.
- [Reference](reference/api/network.md): every public class and argument.
- [Theory](theory/modeling.md): the mathematical model being simulated.
