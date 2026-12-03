# Changelog

## 0.1.0 (unreleased)

First release.

- Subnetworks of continuous-time models (Euler, Heun, RK4; Euler–Maruyama and stochastic Heun
  with state noise) and discrete-time models (input noise, probabilistic steps).
- Several time steps in one network, each an exact multiple of the smallest, with the bridges
  `floor`, `ceil`, `nearest`, `linear` and `mean`.
- Delayed connections, dense or scipy sparse, with delays as simulation parameters; couplings
  `Direct`, `Difference`, `Kuramoto`, `Sigmoidal`; per-port `h_post`.
- Monitors `Raw`, `Subsample`, `TemporalAverage` and `Bold`.
- Stimuli on input ports: `Constant`, `Pulse`, `Sinusoid`, `TimeSeries` and `Function`, with
  per-node weights, their values as simulation parameters.
- Warm-up, continuation from a final state, reproducible noise from a seed. One simulation
  clock, `t = 0` at the end of the warm-up, which a continued run continues, time labels
  included.
- `simulate(parameters=...)`: overrides that `jax.vmap` and `jax.grad` reach, keyed by name:
  of a subnetwork, or of a connection or stimulus given `name=`.
- Models: Wilson–Cowan, Jansen–Rit, reduced Wong–Wang, Montbrió–Pazó–Roxin, linear; trained
  `DeterministicRNN` and `RSSM` read from the trained-model file format, version 0.1.
