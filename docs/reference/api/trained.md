# Trained models

Discrete-time models built from trained neural networks, read from files in the
[trained-model format](../trained-model-format.md) or built from their parts. They are in
`hwbs.models.ann`.

::: hwbs.models.ann.load

::: hwbs.models.ann.DeterministicRNN
    options:
      members: [from_file]

::: hwbs.models.ann.RSSM
    options:
      members: [from_file]

## Parts

::: hwbs.models.ann.Column

::: hwbs.models.ann.Scaling

::: hwbs.models.ann.MLP
    options:
      members: false

::: hwbs.models.ann.cells
    options:
      show_root_heading: true
      members: [ResidualMLP, LPV, GRU, LSTM]
