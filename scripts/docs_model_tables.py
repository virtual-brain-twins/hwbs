"""Griffe extension for the docs build: each library model's interface and parameters, as tables.

The API reference would otherwise show `param_spec` as its source, private names included. The
tables are built from the class itself, so they cannot drift from it. Loaded by mkdocstrings
(`extensions:` in mkdocs.yml); not part of the package.
"""

import importlib
import math

import griffe

from hwbs.models.base import ContinuousModel, DiscreteModel, ParamSpec

LIBRARY = "hwbs.models.library."


def _names(names: tuple[str, ...]) -> str:
    return ", ".join(f"`{n}`" for n in names)


def _range(spec: ParamSpec) -> str:
    lo, hi = spec.range
    if math.isinf(lo) and math.isinf(hi):
        return ""
    if math.isinf(hi):
        return f"≥ {lo:g}"
    if math.isinf(lo):
        return f"≤ {hi:g}"
    return f"[{lo:g}, {hi:g}]"


def tables(model: ContinuousModel | DiscreteModel, interface: bool) -> str:
    """Markdown for `model`: its state variables and ports if `interface`, then its parameters."""
    parts = []
    if interface:
        parts.append(
            f"**State variables** {_names(model.state_vars)}  \n"
            f"**Input ports** {_names(model.input_ports)}  \n"
            f"**Output ports** {_names(model.output_ports)}"
        )
    rows = [
        f"| `{name}` | {'required' if s.default is None else s.default} | {s.units} | {_range(s)} |"
        for name, s in model.param_spec.items()
    ]
    parts.append(
        "The parameters, set with `Subnetwork(parameters=...)`:\n\n"
        "| Name | Default | Units | Range |\n|---|---|---|---|\n" + "\n".join(rows)
    )
    return "\n\n".join(parts)


class ModelTables(griffe.Extension):
    def on_class_members(self, *, cls: griffe.Class, **kwargs: object) -> None:
        if not cls.path.startswith(LIBRARY) or cls.docstring is None:
            return
        runtime = getattr(importlib.import_module(cls.module.path), cls.name)
        # A model whose names depend on its arguments (Linear) declares them per instance; its
        # docstring says how they are named, and only its parameters are tabled.
        interface = all(
            isinstance(getattr(runtime, a, None), tuple)
            for a in ("state_vars", "input_ports", "output_ports")
        )
        # Ahead of the constructor's arguments, which are not the model's parameters.
        text, args, rest = cls.docstring.value.partition("\nArgs:")
        cls.docstring.value = f"{text.rstrip()}\n\n{tables(runtime(), interface)}\n{args}{rest}"
