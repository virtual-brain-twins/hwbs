"""Reading and validating trained-model files (docs/reference/trained-model-format.md, version 0.1).

Host-side NumPy. `read` opens the container (§2); `parse` checks the metadata (§3, §4, the
members of §5) and every array's dtype and values (§6). The arrays are then offered through
`Arrays`, from which a model type builds its parts (`read_mlp`, `read_cell`, `read_scalings`)
and passes them to its constructor. The parts and the constructor check the shapes, the same
checks a model built by hand gets; what is left unread is rejected as an array the architecture
does not define (`finish`).

Errors are `ConfigurationError`s that start with `where`, the file, and name the entry at fault:
the reader names each part by its prefix, so a part's errors name its arrays by their keys.
"""

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from os import PathLike
from types import MappingProxyType
from typing import Any

import numpy as np

from hwbs.errors import ConfigurationError
from hwbs.models.ann.cells import GRU, LPV, LSTM, Cell, ResidualMLP
from hwbs.models.ann.layers import ACTIVATIONS, MLP, check_shape
from hwbs.models.ann.trained import TRANSFORMS, Column, Scaling, TrainedModel

FORMAT = "hwbs-trained-model"
# The format versions this reader reads (§9). Before 1.0, any version may break the previous one.
VERSIONS = ("0.1",)
# Model type -> the cells it accepts (§1, §5.3).
CELLS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"deterministic_rnn": ("residual_mlp", "lpv", "gru"), "rssm": ("gru", "lstm")}
)
OBSERVATIONS = ("identity", "mlp")

_META = ("format", "version", "model", "dt", "observables", "inputs", "parameters", "architecture")
_REFERENCE = ("x0", "theta", "inputs", "x", "y")  # plus `epsilon` for a stochastic model type


class Arrays:
    """The arrays of a file, float64 and read-only, read by key. It records what has been read,
    so that an array the architecture does not define can be found."""

    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self._arrays = dict(arrays)
        self._read: set[str] = set()

    def __contains__(self, key: str) -> bool:
        return key in self._arrays

    def get(self, key: str) -> np.ndarray:
        if key not in self._arrays:
            raise ConfigurationError(f"missing array '{key}'")
        self._read.add(key)
        return self._arrays[key]

    def unread(self) -> list[str]:
        return sorted(set(self._arrays) - self._read)


@dataclass(frozen=True)
class Contents:
    """A file, its metadata checked. The arrays are checked for dtype and values; their shapes
    are checked by the parts built from them."""

    model: str
    dt: Fraction
    observables: tuple[Column, ...]
    inputs: tuple[Column, ...]
    parameters: tuple[Column, ...]
    architecture: Mapping[str, Any]
    provenance: Mapping[str, Any]
    arrays: Arrays
    reference: Mapping[str, np.ndarray]  # §7 without the `reference/` prefix; empty if absent
    where: str


def read(path: str | PathLike[str]) -> tuple[object, dict[str, np.ndarray]]:
    """The JSON value of `meta` and the other entries of the file at `path` (§2)."""
    where = f"model file '{path}'"
    try:
        data = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as e:  # ValueError: not a NumPy file at all
        raise ConfigurationError(f"{where}: cannot be read ({e})") from e
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ConfigurationError(f"{where}: not an .npz archive")
    entries = {}
    with data:
        for name in data.files:
            try:
                entries[name] = data[name]
            except ValueError as e:  # an object array, which needs pickle
                raise ConfigurationError(f"{where}: entry '{name}' is not an array") from e
    if "meta" not in entries:
        raise ConfigurationError(f"{where}: no 'meta' entry")
    meta = entries.pop("meta")
    if meta.shape != () or meta.dtype.kind != "U":
        raise ConfigurationError(f"{where}: 'meta' must be a 0-d string array holding JSON")
    try:
        value = json.loads(str(meta[()]))
    except json.JSONDecodeError as e:
        raise ConfigurationError(f"{where}: 'meta' is not valid JSON ({e})") from e
    return value, entries


def parse(meta: object, arrays: Mapping[str, Any], where: str) -> Contents:
    """Check `meta` and the arrays of a file against §3-§6, up to the shapes of the arrays."""
    meta = _object(meta, "meta", where)
    if meta.get("format") != FORMAT:
        raise ConfigurationError(
            f"{where}: meta.format is {meta.get('format')!r}; expected {FORMAT!r}"
        )
    version = meta.get("version")
    if not isinstance(version, str) or version not in VERSIONS:
        reads = ", ".join(repr(v) for v in VERSIONS)
        raise ConfigurationError(
            f"{where}: meta.version {version!r} is not one this reader reads; it reads {reads}"
        )
    _members(meta, "meta", _META, ("provenance",), where)

    model = meta["model"]
    if model not in CELLS:
        raise ConfigurationError(
            f"{where}: unknown meta.model {model!r}; known are {sorted(CELLS)}"
        )
    dt = meta["dt"]
    if not _is_number(dt) or not dt > 0:
        raise ConfigurationError(f"{where}: meta.dt must be a positive number of ms, got {dt!r}")

    observables = _columns(meta["observables"], "observables", ranged=False, where=where)
    inputs = _columns(meta["inputs"], "inputs", ranged=True, where=where)
    parameters = _columns(meta["parameters"], "parameters", ranged=True, where=where)
    if not observables:
        raise ConfigurationError(f"{where}: meta.observables is empty; a model has one at least")
    architecture = _architecture(meta["architecture"], model, len(observables), where)
    provenance = _object(meta.get("provenance", {}), "meta.provenance", where)

    checked: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.floating):
            raise ConfigurationError(
                f"{where}: array '{key}' has dtype {array.dtype}; expected floating point"
            )
        if not np.all(np.isfinite(array)):
            raise ConfigurationError(f"{where}: array '{key}' has non-finite values")
        array = np.array(array, dtype=np.float64)
        array.flags.writeable = False
        checked[key] = array

    reference = {
        key.removeprefix("reference/"): checked.pop(key)
        for key in list(checked)
        if key.startswith("reference/")
    }
    return Contents(
        model=model,
        dt=Fraction(str(dt)),
        observables=observables,
        inputs=inputs,
        parameters=parameters,
        architecture=MappingProxyType(architecture),
        provenance=MappingProxyType(provenance),
        arrays=Arrays(checked),
        reference=MappingProxyType(reference),
        where=where,
    )


def check_model(contents: Contents, model: str) -> None:
    if contents.model != model:
        raise ConfigurationError(
            f"{contents.where} holds a '{contents.model}' model, not a '{model}'; "
            "hwbs.models.ann.load reads either"
        )


@contextmanager
def located(where: str) -> Iterator[None]:
    """Prefix the errors of building a model from a file with the file."""
    try:
        yield
    except ConfigurationError as e:
        raise type(e)(f"{where}: {e}") from e


def read_mlp(arrays: Arrays, prefix: str, activation: str) -> MLP:
    """The MLP `prefix/W0, prefix/b0, prefix/W1, ...` (§5.1)."""
    layers = []
    while not layers or f"{prefix}/W{len(layers)}" in arrays:
        k = len(layers)
        layers.append((arrays.get(f"{prefix}/W{k}"), arrays.get(f"{prefix}/b{k}")))
    return MLP(layers, activation, name=prefix)


def read_cell(arrays: Arrays, spec: Mapping[str, Any], activation: str) -> Cell:
    """The cell `architecture.cell` describes (§5.3), its arrays under `cell/`."""
    kind = spec["type"]
    if kind == "residual_mlp":
        mlp = read_mlp(arrays, "cell", activation)
        return ResidualMLP(mlp, arrays.get("cell/alpha"), spec["with_tanh"], name="cell")
    if kind == "lpv":
        keys = ("W_diag", "b_diag", "W_u", "b_u", "W_v", "b_v")
        weights = {key: arrays.get(f"cell/{key}") for key in keys}
        return LPV(**weights, offset=read_mlp(arrays, "cell/offset", activation), name="cell")
    weights = {key: arrays.get(f"cell/{key}") for key in ("W_ih", "W_hh", "b_ih", "b_hh")}
    return (GRU if kind == "gru" else LSTM)(**weights, name="cell")


def read_scalings(arrays: Arrays) -> dict[str, Scaling]:
    """The scalings of §5.2, by the names the model constructors take them under."""
    return {
        f"{group}_scaling": Scaling(
            arrays.get(f"{group}_scaling/mu"),
            arrays.get(f"{group}_scaling/sd"),
            name=f"{group}_scaling",
        )
        for group in ("input", "parameter", "observable")
    }


def finish(model: TrainedModel, contents: Contents, d_eps: int | None) -> None:
    """Reject what the architecture left unread, and give the model what only a file has: its
    provenance and its reference rollout. `d_eps` is the width of `reference/epsilon` for a
    stochastic model type, None for one without it."""
    unread = contents.arrays.unread()
    if unread:
        raise ConfigurationError(f"array(s) {unread} are not defined by the architecture")
    model.provenance = contents.provenance
    model.reference = _reference(contents, len(model.state_vars), d_eps)


def _reference(contents: Contents, d_x: int, d_eps: int | None) -> Mapping[str, np.ndarray]:
    """The reference rollout (§7), its entries checked as a set and for shape."""
    reference = contents.reference
    if not reference:
        return reference
    names = _REFERENCE if d_eps is None else (*_REFERENCE, "epsilon")
    unknown = sorted(set(reference) - set(names))
    if unknown:
        raise ConfigurationError(f"unknown reference entries {[f'reference/{k}' for k in unknown]}")
    missing = [f"reference/{k}" for k in names if k not in reference]
    if missing:
        raise ConfigurationError(f"the reference rollout is incomplete; missing {missing}")
    n = (reference["x0"].shape or (0,))[0]
    K = (reference["inputs"].shape or (0,))[0]
    d_theta, d_I, d_y = len(contents.parameters), len(contents.inputs), len(contents.observables)
    shapes = {
        "x0": ((n, d_x), "(n, d_x)"),
        "theta": ((n, d_theta), "(n, d_θ)"),
        "inputs": ((K, n, d_I), "(K, n, d_I)"),
        "x": ((K + 1, n, d_x), "(K+1, n, d_x)"),
        "y": ((K + 1, n, d_y), "(K+1, n, d_y)"),
        "epsilon": ((K, n, d_eps or 0), "(K, n, d_s)"),
    }
    for key in names:
        shape, meaning = shapes[key]
        check_shape(f"array 'reference/{key}'", reference[key], shape, meaning)
    return reference


# --- Metadata -------------------------------------------------------------------------------


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _object(value: object, what: str, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{where}: {what} must be a JSON object")
    return value


def _members(
    obj: Mapping[str, Any],
    what: str,
    required: Sequence[str],
    optional: Sequence[str],
    where: str,
) -> None:
    missing = [name for name in required if name not in obj]
    if missing:
        raise ConfigurationError(f"{where}: {what} lacks the required member(s) {missing}")
    # A misspelt optional member would otherwise be ignored silently.
    unknown = sorted(set(obj) - set(required) - set(optional))
    if unknown:
        raise ConfigurationError(f"{where}: {what} has unknown member(s) {unknown}")


def _columns(value: object, group: str, *, ranged: bool, where: str) -> tuple[Column, ...]:
    if not isinstance(value, list):
        raise ConfigurationError(f"{where}: meta.{group} must be a JSON array")
    columns = []
    for k, entry in enumerate(value):
        what = f"meta.{group}[{k}]"
        entry = _object(entry, what, where)
        _members(entry, what, ("name",), ("units", "min", "max") if ranged else ("units",), where)
        for b in ("min", "max"):
            if entry.get(b) is not None and not _is_number(entry[b]):
                raise ConfigurationError(f"{where}: {what}.{b} must be a finite number")
        try:
            columns.append(Column(**entry))
        except ConfigurationError as e:
            raise ConfigurationError(f"{where}: {what}: {e}") from e
    names = [c.name for c in columns]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigurationError(f"{where}: meta.{group} repeats the name(s) {duplicates}")
    return tuple(columns)


def _architecture(value: object, model: str, d_y: int, where: str) -> dict[str, Any]:
    arch = _object(value, "meta.architecture", where)
    required = ["activation", "observable_transform", "cell"]
    if model == "deterministic_rnn":
        required.append("observation")
    _members(arch, "meta.architecture", required, (), where)

    if arch["activation"] not in ACTIVATIONS:
        raise ConfigurationError(
            f"{where}: unknown meta.architecture.activation {arch['activation']!r}; known are "
            f"{list(ACTIVATIONS)}"
        )
    transform = arch["observable_transform"]
    if not isinstance(transform, list) or len(transform) != d_y:
        raise ConfigurationError(
            f"{where}: meta.architecture.observable_transform must list one transform per "
            f"observable, {d_y}"
        )
    unknown = sorted({str(t) for t in transform if t not in TRANSFORMS})
    if unknown:
        raise ConfigurationError(
            f"{where}: unknown observable transform(s) {unknown}; known are {list(TRANSFORMS)}"
        )

    cell = _object(arch["cell"], "meta.architecture.cell", where)
    if cell.get("type") not in CELLS[model]:
        raise ConfigurationError(
            f"{where}: meta.architecture.cell.type {cell.get('type')!r} is not a cell of the "
            f"model type '{model}', which takes {list(CELLS[model])}"
        )
    options = ("with_tanh",) if cell["type"] == "residual_mlp" else ()
    _members(cell, "meta.architecture.cell", ("type", *options), (), where)
    if options and not isinstance(cell["with_tanh"], bool):
        raise ConfigurationError(f"{where}: meta.architecture.cell.with_tanh must be a boolean")

    if model == "deterministic_rnn":
        observation = _object(arch["observation"], "meta.architecture.observation", where)
        kind = observation.get("type")
        if kind not in OBSERVATIONS:
            raise ConfigurationError(
                f"{where}: unknown meta.architecture.observation.type {kind!r}; known are "
                f"{list(OBSERVATIONS)}"
            )
        readout = ("readout",) if kind == "mlp" else ()
        _members(observation, "meta.architecture.observation", ("type", *readout), (), where)
        if readout:
            indices = observation["readout"]
            if (
                not isinstance(indices, list)
                or not indices
                or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
            ):
                raise ConfigurationError(
                    f"{where}: meta.architecture.observation.readout must be a non-empty list "
                    "of state indices"
                )
            if len(set(indices)) != len(indices):
                raise ConfigurationError(
                    f"{where}: meta.architecture.observation.readout repeats an index: {indices}"
                )
    return arch
