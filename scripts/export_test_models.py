"""Write the trained-model fixtures of tests/data/trained/ with ndsr's exporter.

Each fixture is an ndsr model with random weights, exported to the trained-model format
(trained-model-format.md) with a float64 reference rollout, which the tests reproduce. One
file per cell and observation function the format defines. Run in ndsr's environment, from the
hwbs root:

    uv run --project ../ndsr python scripts/export_test_models.py

The weights are drawn large enough that a wrong reading of the format shows in the rollout, and
the files are small enough to commit.

ndsr, a package for training such models, is not yet public. The fixtures are committed, so the
tests do not need it; only regenerating them does, after a change to the format.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from ndsr.data import resolve_spec
from ndsr.export import export_hwbs
from ndsr.utils import get_model

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "trained"
N, T = 6, 20  # trials and time points of the data the spec is resolved from


def data() -> dict[str, Any]:
    """Observables A, B (continuous) and C (counts); input stim; parameters p, q."""
    rng = np.random.default_rng(0)
    return {
        "x": np.concatenate(
            [rng.normal(2.0, 0.5, (N, T, 2)), rng.poisson(4.0, (N, T, 1))], axis=2
        ).astype(float),
        "u": rng.normal(5.0, 3.0, (N, T, 1)),
        "theta": rng.uniform(0.0, 1.0, (N, 2)),
        "names_x": np.array(["A", "B", "C"]),
        "names_u": np.array(["stim"]),
        "names_theta": np.array(["p", "q"]),
        "dt": np.float64(20.0),
    }


DATA = {"observables": ["A", {"name": "C", "type": "count"}]}
DPDSR = {
    "model": "dpdsr",
    "n_states": 5,
    "n_guiding": 0,
    "stoch_vars": 0,
    "glv": None,
    "f": {"type": "mlp", "hidden_size": 8, "with_tanh": True},
    "g": {"type": "nonlinear", "n_hidden": 6, "readout": "all"},
}
RSSM = {
    "model": "rssm",
    "nh": 4,
    "ns": 3,
    "nf": 4,
    "n_h2s": 6,
    "n_hs2o": 6,
    "n_fh2s": 6,
    "n_f2h0": 6,
    "encoder": {"n_channels": 4, "n_levels": 1, "kernel_size": 3},
}

CASES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "residual_mlp": (DPDSR, DATA),
    "residual_mlp_alpha": (
        DPDSR
        | {
            "f": {
                "type": "mlp",
                "hidden_size": 8,
                "alpha": [0.1, 0.2, 0.3, 0.4, 0.5],
                "with_tanh": False,
            }
        },
        DATA,
    ),
    "lpv": (
        DPDSR
        | {
            "f": {"type": "lpd", "hidden_size": 6, "rank": 2},
            "g": {"type": "linear", "readout": [4, 0, 2]},
        },
        DATA,
    ),
    "gru_identity": (
        DPDSR | {"f": {"type": "gru"}, "g": {"type": "identity"}},
        {"observables": ["A", "B"]},
    ),
    "gru_no_inputs": (DPDSR | {"f": {"type": "gru"}}, DATA | {"inputs": [], "parameters": []}),
    "rssm_gru": (RSSM, DATA),
    "rssm_lstm": (RSSM | {"arch": "lstm"}, DATA),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (model_config, data_config) in CASES.items():
        spec = resolve_spec(data_config, data(), np.arange(N))
        model = get_model(model_config, spec, device="cpu", seed=0)
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0.0, 0.3)
        export_hwbs(
            model,
            spec,
            OUT / f"{name}.npz",
            n_nodes=3,
            n_steps=20,
            provenance={"note": "random weights, written by hwbs scripts/export_test_models.py"},
        )
        print(f"{name}: {(OUT / f'{name}.npz').stat().st_size} bytes")


if __name__ == "__main__":
    main()
