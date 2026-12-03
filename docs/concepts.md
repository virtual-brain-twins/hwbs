# Concepts

## Model, subnetwork, network

A **model** describes one node: its dynamics, `dfun` for a continuous-time model or `step` for
a discrete-time one, and its observation function `observe`. It knows nothing of node counts,
time steps, connectivity or noise.

A **[`Subnetwork`](reference/api/network.md#hwbs.Subnetwork)** is a group of nodes running one
model. All its nodes share one integration method and one time step, while their parameters
may differ node by node. It owns its connections, its noise and its monitors.

A **[`Network`](reference/api/network.md#hwbs.Network)** joins subnetworks and runs them with
`simulate()`. A one-subnetwork network is the ordinary homogeneous case.

Ports, parameters and subnetworks are addressed **by name**, and so are connections and
stimuli when they are given one (`name=`). Monitors are an ordered list, addressed **by
index**.

## Ports and observables

A model has **state variables** and named **ports**:

- **Input ports** are where connections arrive.
- **Output ports**, the observables `y = observe(x, θ)`, are what connections transmit and
  monitors record.

In an ODE model both kinds of port are usually the state variables themselves. A trained
model's ports are whatever it was trained on, and its state is a latent one. Only observables
are kept as history, never states.

## Time

Time is in **ms**, lengths in mm, velocities in mm/ms (1 mm/ms = 1 m/s).

Every time step is held as an exact fraction: `0.1` means 1/10. Every step in a network must be
an **integer multiple of the smallest**. The smallest step is the base tick, and the loop
counts base ticks in integers, so no float rounding ever decides when a subnetwork fires or
which sample a read lands on. The same holds for the run length `T`, the warm-up and the
monitor intervals.

## Connections

`connect` adds one coupling term to an input port. Node `i` receives

    sum_j  weights[i, j] * coupling(y_j(t - delay[i, j]))

which is summed with every other connection into the same port. The port's `set_post`
transformation is then applied once, to the total.

- **Matrices are `[to, from]`**, shape `(n_target, n_source)`. A scipy sparse matrix may be
  given instead, in which case only its stored entries are connections.
- **Delays** are given as `delays=` in ms, or as `lengths=` with `velocity=`. They are
  simulation parameters, not compiled constants. The history buffer is sized from the longest
  delay, so declare `max_delay=` (or `min_velocity=`) to sweep towards longer ones.
- **[Couplings](reference/api/coupling.md)** transform the source value, as in `Sigmoidal`. Some
  compare it with the target's own value, as `Difference` and `Kuramoto` do, through
  `ref_port=`.
- **A name**, `connect(..., name="connectome")`, lets `simulate(parameters=...)` override the
  weights and delays. An unnamed connection keeps the values it was declared with.

## Bridges

When a delayed read falls between two of the source's samples, the **bridge** decides what it
returns:

| bridge | reads |
| --- | --- |
| `floor` | the sample at or before `t - delay` (default at equal steps) |
| `ceil`, `nearest` | the sample after, or the nearest one; their delays are fixed at configure time |
| `linear` | interpolates between the two; the only bridge with a gradient with respect to the delay |
| `mean` | the source averaged over `window` (default: the target's step) |

Between subnetworks with different steps, `bridge=` is required, because it is a modeling
choice. Typical choices are `linear` for a slow source read by a fast target, and `mean` for
the reverse. No bridge delivers a value from later than the reader's own time.

## Noise

- **State noise**, `set_state_noise(name, sigma=...)`, enters the state equation. `sigma` is a
  diffusion coefficient in [state]·ms^-1/2, so the noise over a fixed interval does not depend on
  `dt`. A continuous-time subnetwork with state noise needs `euler_maruyama` or
  `heun_stochastic`.
- **Input noise**, `set_input_noise(port, sigma=...)`, is added to an input port after `set_post`.
  It is per step, in the port's units, and only for discrete-time models.

All noise is drawn from `simulate(key=...)`, which defaults to a fixed seed. A run continued
from its `final_state` equals the same run done in one go, noise included.

## Stimuli

A [stimulus](reference/api/stimuli.md) is a known signal of time added to an input port, set
with `Subnetwork.set_stimuli`. It names its port as a monitor does:

```python
from hwbs.stimuli import Constant, Pulse

pulse = Pulse("u_e", amplitude=50.0, onset=200.0, duration=10.0, weights=mask)
cortex.set_stimuli(Constant("u_e", value=drive), pulse)
```

- **It is summed with the couplings** into the port, before `set_post`, and read at the start
  of each step as they are. It behaves the same on continuous- and discrete-time models.
- **Which nodes:** node `i` receives `weights[i] * f_i(t)`. `weights` is a scalar or one value
  per node, 1 by default, and a node with weight 0 is not stimulated. The parameters of the time
  course `f` may also differ by node, as a per-node onset does.
- **The time courses** are `Constant`, `Pulse` (a single pulse or a train), `Sinusoid`,
  `TimeSeries` (samples, read through a bridge and zero outside them) and `Function`, any JAX
  function of `t`.
- **Its values are simulation parameters:** given a name, `Pulse(..., name="tms")`,
  `simulate(parameters={"tms": {"amplitude": 80.0}})` overrides them without recompiling, and
  they can be swept with `vmap` and differentiated.

Stimuli run on the simulation clock: `t = 0` at the start of the recording, negative during
the warm-up (see [Running](#running)).

## Monitors

A [monitor](reference/api/monitors.md) reduces the observables over ports (`reduce_ports`),
then averages them over `window`, emitting one sample every `dt`. `Raw`, `Subsample` and
`TemporalAverage` differ only in their defaults. `Bold` passes the signal through
Balloon–Windkessel haemodynamics first.

Outputs have the shape `(time, nodes, channels)`. All arrays in hwbs follow that axis order,
dropping the axes they do not have.

## Running

`net.simulate(T=..., init=..., warmup=...)` returns a [`Result`](reference/api/results.md):
`res["cortex"][0]` is the first monitor of subnetwork `cortex`, with `.time` and `.data`.

- **Compilation.** The first run of a network compiles. A later run with the same `T` and
  `warmup` reuses that compilation, and anything passed through `init`, `state`, `key` or
  `parameters` never recompiles.
- **Warm-up** runs the network before `t = 0` and keeps no output. Monitors keep running
  through it, so `Bold` starts the recording already settled.
- **Continuing.** `simulate(state=res.final_state, T=...)` picks a run up where it stopped.
- **The clock.** Time labels and stimuli share one clock: `t = 0` at the start of the recording
  of the run begun from `init=`, so a warm-up runs at negative times. A continued run continues
  the clock, and its labels start where the previous run's ended.
- **Sweeps and gradients.** `simulate(parameters=...)` overrides model parameters, weights,
  delays, noise amplitudes and stimuli for one run, in the spec's units. It is keyed by name:
  subnetworks, connections and stimuli share one namespace, so each name is unique in the
  network. The values may be JAX tracers, so `jax.vmap` and `jax.grad` work through
  `simulate` itself, on a single value or on the whole dict.

### Precision

JAX computes in float32 unless told otherwise, and states and parameters follow it. Time is
not affected: the time grid is exact integer and fraction arithmetic at any precision. To switch, before any array is created:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

or set `JAX_ENABLE_X64=1` in the environment. float64 is much slower on most consumer GPUs.
If unsure, run at both precisions and compare the results.

## From the theory to the code

The [theory](theory/modeling.md) writes the model in symbols. In the code they are:

| Symbol | Code |
| --- | --- |
| $f$, $F$ | `Model.dfun`, `Model.step` |
| $g$ | `Model.observe` |
| $\theta_i$ | `Subnetwork(parameters={...})` |
| $\psi$, $\phi$ | trained weights, held by the model |
| $\Delta$ | `Subnetwork(dt=...)`, or the model's `dt` if intrinsic |
| $W^c$, $D^c$ | `connect(weights=..., delays=...)`, or `lengths=` with `velocity=` |
| $\pi^c_{src}$ | `source=` with `reduce_ports=` |
| $\pi^c_{tgt}$ | `ref_port=` |
| $h^c_{pre}$ | `coupling=` |
| $h^m_{post}$ | `Subnetwork.set_post(port, ...)` |
| $\Sigma_i$ | `Subnetwork.set_state_noise(name, sigma=...)` |
| $\sigma^{in}_{i,m}$ | `Subnetwork.set_input_noise(port, sigma=...)` |
| $s_{i,m}(t)$ | `Subnetwork.set_stimuli(...)`, with stimuli from `hwbs.stimuli` |
| $T_w$ | `window=` of a `mean` bridge |
| $\Delta_{mon}$, $T_{mon}$, $T^{+}_{mon}$ | a monitor's `dt=`, `window=`, `align=` |

## Limitations

- **Inputs are frozen across a step.** The input of a step is computed once, at its start,
  and held through the stages of `heun` or `rk4`. Under instantaneous (zero-delay) coupling
  this costs those methods their order: they converge at first order in the coupling term. The
  same holds for a stimulus that varies within a step, while one constant over each step, such
  as a pulse with its edges on the grid, costs nothing.
- **A slow subnetwork reading a fast one** is driven, over its whole step, by what the bridge
  returns at the step's start. The error is first order in the slow step.
- **Not supported:** adaptive time steps, spiking or event-driven models, and running one
  simulation across several devices.
