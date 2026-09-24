"""Spec -> Plan + Params. Host-side, run by `configure()`."""

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from hwbs import timegrid
from hwbs.errors import ConfigurationError
from hwbs.integrate import STEPPERS
from hwbs.models.base import ContinuousModel
from hwbs.models.params import warn_out_of_range
from hwbs.monitors import select
from hwbs.network.plan import (
    MonitorPlan,
    NetworkPlan,
    Params,
    Plan,
    RunPlan,
    SubnetParams,
    SubnetPlan,
)
from hwbs.network.subnetwork import Subnetwork
from hwbs.runtime.state import float_dtype
from hwbs.typing import Array, Theta, Time


@dataclass(frozen=True)
class NodeBatched:
    """A model's single-node functions, vmapped over the leading node axis.

    Batching is applied here rather than in the model so that model code stays unbatched and
    the batching strategy stays replaceable. Equality, and so the plan's hash, is the model's
    identity.
    """

    model: ContinuousModel

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        return jax.vmap(self.model.dfun)(x, theta, u)

    def observe(self, x: Array, theta: Theta) -> Array:
        return jax.vmap(self.model.observe)(x, theta)


def compile_network(subnets: Sequence[Subnetwork]) -> tuple[NetworkPlan, Params]:
    """The structural plan and the parameters of a network: everything but the run length."""
    names = [s.name for s in subnets]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigurationError(f"subnetwork names must be unique; repeated: {duplicates}")
    if len(subnets) > 1:
        raise NotImplementedError("networks of more than one subnetwork are not supported yet")

    dt_base = timegrid.base_tick(s._dt for s in subnets)
    ticks = [
        timegrid.as_multiple(
            s._dt, dt_base, f"dt of subnetwork '{s.name}'", "the smallest dt in the network"
        )
        for s in subnets
    ]
    superstep = timegrid.lcm(ticks)

    plans = []
    params = {}
    for s, m in zip(subnets, ticks, strict=True):
        where = f"subnetwork '{s.name}'"
        _check_model_shapes(s.model, where)
        warn_out_of_range(s.model.param_spec, s.parameters, where)
        plans.append(
            SubnetPlan(
                name=s.name,
                size=s.size,
                dt=s._dt,
                ticks=m,
                dynamics=NodeBatched(s.model),
                stepper=STEPPERS[s.method],
                monitors=tuple(_monitor_plan(s, k) for k in range(s.n_monitors)),
            )
        )
        theta = {name: jnp.asarray(v, dtype=float_dtype()) for name, v in s.parameters.items()}
        params[s.name] = SubnetParams(theta=theta)

    return NetworkPlan(dt_base, superstep, tuple(plans)), Params(subnets=params)


def complete(net: NetworkPlan, T: Time, warmup: Time | None) -> Plan:
    """Fix the two scan lengths and the output sizes."""
    run = timegrid.as_time(T, "T")
    warm = timegrid.as_time(0 if warmup is None else warmup, "warmup", allow_zero=True)
    superstep = "the superstep (the least common multiple of the subnetwork dt)"
    n_run = timegrid.as_multiple(run, net.superstep_ms, "T", superstep)
    n_warmup = timegrid.as_multiple(warm, net.superstep_ms, "warmup", superstep)
    # Every monitor is raw so far: one sample per step of its subnetwork.
    n_samples = tuple(
        tuple(n_run * net.superstep // sp.ticks for _ in sp.monitors) for sp in net.subnets
    )
    return Plan(network=net, run=RunPlan(n_run, n_samples), n_warmup=n_warmup)


def _monitor_plan(s: Subnetwork, k: int) -> MonitorPlan:
    monitor = s.monitors[k]
    if not monitor.is_raw:
        raise NotImplementedError(
            f"monitor {k} of subnetwork '{s.name}': only raw monitors are supported yet"
        )
    selection = select.resolve(
        monitor.ports,
        monitor.reduce_ports,
        s.model.output_ports,
        f"monitor {k} of subnetwork '{s.name}'",
    )
    return MonitorPlan(selection)


def _check_model_shapes(model: ContinuousModel, where: str) -> None:
    """Trace the single-node functions abstractly, so a shape bug is reported by name here
    rather than as a broadcasting error deep inside the scan."""
    dtype = float_dtype()
    x = jax.ShapeDtypeStruct((len(model.state_vars),), dtype)
    u = jax.ShapeDtypeStruct((len(model.input_ports),), dtype)
    theta = {name: jax.ShapeDtypeStruct((), dtype) for name in model.param_spec}
    label = f"{where}: {type(model).__name__}"

    dx = jax.eval_shape(model.dfun, x, theta, u)
    if dx.shape != x.shape:
        raise ConfigurationError(
            f"{label}.dfun returns shape {dx.shape} for one node; expected {x.shape}, one "
            "entry per state variable"
        )
    y = jax.eval_shape(model.observe, x, theta)
    expected = (len(model.output_ports),)
    if y.shape != expected:
        raise ConfigurationError(
            f"{label}.observe returns shape {y.shape} for one node; expected {expected}, one "
            "entry per output port"
        )
