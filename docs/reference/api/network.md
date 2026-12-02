# Network

A [`Subnetwork`](#hwbs.Subnetwork) groups nodes that share a model, an integration method and a
time step. A [`Network`](#hwbs.Network) joins subnetworks and runs them.

::: hwbs.Subnetwork
    options:
      members:
        - connect
        - set_post
        - set_state_noise
        - set_input_noise
        - set_stimuli
        - set_monitors

::: hwbs.Network
    options:
      members:
        - connect
        - configure
        - simulate

::: hwbs.connectivity.Connection
    options:
      merge_init_into_class: false
      members: [edges]
