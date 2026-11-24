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

Ports, parameters and subnetworks are addressed **by name**. Monitors are an ordered list,
addressed **by index**.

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

- **State noise**, `set_state_noise(state_var, sigma)`, enters the state equation. `sigma` is a
  diffusion coefficient in [state]·ms^-1/2, so the noise over a fixed interval does not depend on
  `dt`. A continuous-time subnetwork with state noise needs `euler_maruyama` or
  `heun_stochastic`.
- **Input noise**, `set_input_noise(port, sigma)`, is added to an input port after `set_post`.
  It is per step, in the port's units, and only for discrete-time models.

All noise is drawn from `simulate(key=...)`, which defaults to a fixed seed. A run continued
from its `final_state` equals the same run done in one go, noise included.

## Monitors

A [monitor](reference/api/monitors.md) reduces the observables over ports (`reduce_ports`),
then averages them over `window`, emitting one sample every `dt`. `Raw`, `Subsample` and
`TemporalAverage` differ only in their defaults. `Bold` passes the signal through
Balloon–Windkessel haemodynamics first.

Outputs have the shape `(time, nodes, channels)`. All arrays in hwbs follow that axis order,
dropping the axes they do not have.

## Running

`net.simulate(T, init=..., warmup=...)` returns a [`Result`](reference/api/results.md):
`res["cortex"][0]` is the first monitor of subnetwork `cortex`, with `.time` and `.data`.

- **Compilation.** The first run of a network compiles. A later run with the same `T` and
  `warmup` reuses that compilation, and anything passed through `init`, `state`, `key` or
  `parameters` never recompiles.
- **Warm-up** runs the network before `t = 0` and keeps no output. Monitors keep running
  through it, so `Bold` starts the recording already settled.
- **Continuing.** `simulate(state=res.final_state, T=...)` picks a run up where it stopped.
- **Sweeps and gradients.** `simulate(parameters=...)` overrides model parameters, weights,
  delays and noise amplitudes for one run, in the spec's units. The values may be JAX
  tracers, so `jax.vmap` and `jax.grad` work through `simulate` itself.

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
| $\Sigma_i$ | `Subnetwork.set_state_noise(state_var, sigma=...)` |
| $\sigma^{in}_{i,m}$ | `Subnetwork.set_input_noise(port, sigma=...)` |
| $T_w$ | `window=` of a `mean` bridge |
| $\Delta_{mon}$, $T_{mon}$, $T^{+}_{mon}$ | a monitor's `dt=`, `window=`, `align=` |

## Limitations

- **Inputs are frozen across a step.** The input of a step is computed once, at its start,
  and held through the stages of `heun` or `rk4`. Under instantaneous (zero-delay) coupling
  this costs those methods their order: they converge at first order in the coupling term.
- **A slow subnetwork reading a fast one** is driven, over its whole step, by what the bridge
  returns at the step's start. The error is first order in the slow step.
- **Not supported:** adaptive time steps, spiking or event-driven models, external stimuli,
  and running one simulation across several devices.
