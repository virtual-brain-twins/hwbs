# Models

A model describes one node: its dynamics, its observation function, and the names of its state
variables, ports and parameters. Library models are in `hwbs.models`.

## Writing a model

::: hwbs.ContinuousModel
    options:
      members: false

::: hwbs.DiscreteModel
    options:
      members: false

::: hwbs.ParamSpec
    options:
      members: false

## Library

::: hwbs.models.WilsonCowan
    options:
      members: [state_vars, input_ports, output_ports, param_spec]
      show_if_no_docstring: true

::: hwbs.models.JansenRit
    options:
      members: [state_vars, input_ports, output_ports, param_spec]
      show_if_no_docstring: true

::: hwbs.models.ReducedWongWang
    options:
      members: [state_vars, input_ports, output_ports, param_spec]
      show_if_no_docstring: true

::: hwbs.models.MontbrioPazoRoxin
    options:
      members: [state_vars, input_ports, output_ports, param_spec]
      show_if_no_docstring: true

::: hwbs.models.Linear
    options:
      members: [state_vars, input_ports, output_ports, param_spec]
      show_if_no_docstring: true
