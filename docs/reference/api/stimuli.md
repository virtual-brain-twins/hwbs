# Stimuli

A stimulus adds a known signal of time to an input port: node `i` receives
`weights[i] * f_i(t)`, summed with the couplings into the port before its post-synaptic
transformation. Set stimuli with
[`Subnetwork.set_stimuli`](network.md#hwbs.Subnetwork.set_stimuli). Time `t` is in ms on the
simulation clock, `t = 0` at the start of the recording.

::: hwbs.stimuli.Constant

::: hwbs.stimuli.Pulse

::: hwbs.stimuli.Sinusoid

::: hwbs.stimuli.TimeSeries

::: hwbs.stimuli.Function

::: hwbs.stimuli.Stimulus
    options:
      members: false
