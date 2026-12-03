"""`simulate(parameters=...)`, and through it the JAX contracts: overrides equal the spec they
stand for, bitwise; sweeps are one compilation and one vmap; gradients reach weights,
parameters, noise amplitudes and -- through `linear` -- conduction velocity."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, ParameterRangeWarning, PortError
from hwbs.models import Linear, WilsonCowan
from hwbs.runtime import loop
from hwbs.stimuli import Constant
from hwbs.typing import ArrayLike
from reference import LinearMap

W = np.array([[0.0, 0.8], [0.5, 0.0]])
L = np.array([[0.0, 3.0], [2.0, 0.0]])
X0 = np.array([[1.0], [0.0]])


def delayed(bridge: str = "linear", weights: ArrayLike = W, dt: float = 0.1, **connection):
    """Two scalar linear nodes coupled both ways through tracts of lengths L, and the name of
    the connection."""
    subnet = hwbs.Subnetwork(
        Linear([[-0.2]]), name="n", size=2, parameters={"gamma": 0.0}, method="heun", dt=dt
    )
    connection = {"lengths": L, "velocity": 2.0, "min_velocity": 1.0} | connection
    subnet.connect(
        weights=weights, source="x", target="x", bridge=bridge, name="conn", **connection
    )
    subnet.set_monitors(monitors.Raw("x"))
    return hwbs.Network([subnet]), "conn"


def noisy_wc(sigma: ArrayLike = 0.1, P: ArrayLike = 1.0):
    subnet = hwbs.Subnetwork(
        WilsonCowan(),
        name="wc",
        size=3,
        parameters={"P": P},
        method="heun_stochastic",
        dt=0.1,
    )
    subnet.connect(weights=np.full((3, 3), 0.3), source="e", target="e")
    subnet.set_state_noise("e", sigma=sigma)
    subnet.set_monitors(monitors.Raw(["e", "i"]))
    return hwbs.Network([subnet])


def noisy_map(sigma_in: ArrayLike = 0.1):
    subnet = hwbs.Subnetwork(LinearMap(dt=1.0), name="m", size=3, parameters={"a": 0.8})
    subnet.set_input_noise("u", sigma=sigma_in)
    subnet.set_monitors(monitors.Raw("x"))
    return hwbs.Network([subnet])


def data(res, name="n"):
    return np.asarray(res[name][0].data)


WC_INIT = {"wc": {"e": [0.1, 0.2, 0.3], "i": 0.0}}


class TestOverridesEqualTheSpec:
    """Bitwise: an override is the network declared with that value, run with the same key."""

    def test_configured_values_change_nothing(self):
        net, conn = delayed()
        plain = net.simulate(init={"n": X0}, T=5.0)
        same = net.simulate(
            init={"n": X0},
            T=5.0,
            parameters={"n": {"parameters": {"gamma": 0.0}}, conn: {"weights": W, "lengths": L}},
        )
        np.testing.assert_array_equal(data(plain), data(same))

    def test_parameters(self):
        P = np.array([0.5, 1.25, 2.0])
        declared = noisy_wc(P=P).simulate(init=WC_INIT, T=5.0, key=1)
        overridden = noisy_wc().simulate(
            init=WC_INIT, T=5.0, key=1, parameters={"wc": {"parameters": {"P": P}}}
        )
        np.testing.assert_array_equal(data(declared, "wc"), data(overridden, "wc"))

    def test_state_noise(self):
        declared = noisy_wc(sigma=0.3).simulate(init=WC_INIT, T=5.0, key=1)
        overridden = noisy_wc().simulate(
            init=WC_INIT, T=5.0, key=1, parameters={"wc": {"state_noise": {"e": 0.3}}}
        )
        np.testing.assert_array_equal(data(declared, "wc"), data(overridden, "wc"))

    def test_state_noise_on_another_variable(self):
        """A column that was zero is as much an amplitude as any other."""
        declared = noisy_wc()
        declared.subnetworks[0].set_state_noise("i", sigma=0.2)
        overridden = noisy_wc().simulate(
            init=WC_INIT, T=5.0, key=1, parameters={"wc": {"state_noise": {"i": 0.2}}}
        )
        np.testing.assert_array_equal(
            data(declared.simulate(init=WC_INIT, T=5.0, key=1), "wc"), data(overridden, "wc")
        )

    def test_input_noise(self):
        declared = noisy_map(sigma_in=[0.0, 0.2, 0.4]).simulate(init={"m": "zeros"}, T=20.0)
        overridden = noisy_map().simulate(
            init={"m": "zeros"},
            T=20.0,
            parameters={"m": {"input_noise": {"u": np.array([0.0, 0.2, 0.4])}}},
        )
        np.testing.assert_array_equal(data(declared, "m"), data(overridden, "m"))

    def test_weights(self):
        W2 = np.array([[0.0, -0.3], [1.1, 0.0]])
        net, conn = delayed()
        declared, _ = delayed(weights=W2)
        overridden = net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"weights": W2}})
        np.testing.assert_array_equal(
            data(declared.simulate(init={"n": X0}, T=5.0)), data(overridden)
        )

    @pytest.mark.parametrize("bridge", ["floor", "linear", "mean"])
    def test_delays(self, bridge):
        """Delays given in ms reproduce the same delays declared, on and off the grid."""
        D1 = np.array([[0.0, 0.3], [0.7, 0.0]])
        D2 = np.array([[0.0, 0.07], [1.234, 0.0]])
        net, conn = delayed(
            bridge, lengths=None, velocity=None, min_velocity=None, delays=D1, max_delay=2.0
        )
        declared, _ = delayed(
            bridge, lengths=None, velocity=None, min_velocity=None, delays=D2, max_delay=2.0
        )
        overridden = net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"delays": D2}})
        np.testing.assert_array_equal(
            data(declared.simulate(init={"n": X0}, T=5.0)), data(overridden)
        )

    def test_traced_delays_land_on_the_grid(self, rtol):
        """A delay meant to be on the grid is read there when it is traced too: 0.07 ms is
        7.000000000000001 ticks of 0.01 ms, and an unsnapped floor read lands a step early."""
        D = np.array([[0.0, 0.07], [0.29, 0.0]])
        none: dict[str, Any] = {"lengths": None, "velocity": None, "min_velocity": None}
        net, conn = delayed("floor", dt=0.01, delays=np.zeros((2, 2)), max_delay=0.5, **none)
        declared, _ = delayed("floor", dt=0.01, delays=D, max_delay=0.5, **none)

        @jax.jit
        def run(delays):
            return net.simulate(init={"n": X0}, T=1.0, parameters={conn: {"delays": delays}})

        np.testing.assert_allclose(
            data(run(D)), data(declared.simulate(init={"n": X0}, T=1.0)), rtol=10 * rtol
        )

    def test_lengths_and_velocity(self):
        L2 = np.array([[0.0, 1.0], [2.5, 0.0]])
        net, conn = delayed()
        declared, _ = delayed(lengths=L2, velocity=1.5)
        overridden = net.simulate(
            init={"n": X0}, T=5.0, parameters={conn: {"lengths": L2, "velocity": 1.5}}
        )
        np.testing.assert_array_equal(
            data(declared.simulate(init={"n": X0}, T=5.0)), data(overridden)
        )

    def test_overrides_are_for_one_run(self):
        net, conn = delayed()
        before = net.simulate(init={"n": X0}, T=5.0)
        net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"velocity": 1.2}})
        np.testing.assert_array_equal(data(before), data(net.simulate(init={"n": X0}, T=5.0)))

    def test_no_recompilation(self):
        net, conn = delayed()
        net.simulate(init={"n": X0}, T=5.0)
        compiled = loop.record._cache_size()  # pyright: ignore[reportAttributeAccessIssue]
        for v in (1.1, 1.7, 3.0):
            net.simulate(
                init={"n": X0},
                T=5.0,
                parameters={
                    conn: {"velocity": v, "weights": v * W},
                    "n": {"parameters": {"gamma": -v}},
                },
            )
        assert loop.record._cache_size() == compiled  # pyright: ignore[reportAttributeAccessIssue]


class TestSweepsAndGradients:
    VELOCITIES = (1.2, 1.7, 2.5)

    # A vmap is compared with a loop to round-off: batching may change how XLA fuses a
    # reduction, which is not a different computation.

    def test_vmap_over_velocity_equals_a_loop(self, rtol):
        """A conduction-velocity sweep is one vmap, and it computes what one run per velocity
        does."""
        net, conn = delayed()

        def run(v):
            return net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"velocity": v}})

        batched = jax.vmap(run)(jnp.asarray(self.VELOCITIES))
        assert isinstance(batched, hwbs.Result)
        assert batched["n"][0].data.shape == (3, 50, 2, 1)
        np.testing.assert_array_equal(batched["n"][0].time, run(1.0)["n"][0].time)
        looped = np.stack([data(run(v)) for v in self.VELOCITIES])
        np.testing.assert_allclose(data(batched), looped, rtol=10 * rtol)

    def test_vmap_over_parameters_and_init(self, rtol):
        net = noisy_wc()
        Ps = jnp.asarray([[0.5, 1.0, 1.5], [1.0, 1.0, 1.0]])
        e0 = jnp.asarray([[0.1, 0.2, 0.3], [0.0, 0.0, 0.5]])

        def run(P, e):
            init = {"wc": {"e": e, "i": 0.0}}
            res = net.simulate(init=init, T=2.0, key=1, parameters={"wc": {"parameters": {"P": P}}})
            return res["wc"][0].data

        batched = jax.vmap(run)(Ps, e0)
        for k in range(2):
            np.testing.assert_allclose(batched[k], run(Ps[k], e0[k]), rtol=10 * rtol)

    def test_vmap_over_the_whole_dict(self, rtol):
        """Keyed by name, `parameters=` is a pytree: batched as a whole, a subnetwork, a
        connection and a stimulus together, each run equal to its slice run alone."""
        net, conn = delayed()
        (subnet,) = net.subnetworks
        subnet.set_stimuli(Constant("x", value=0.5, name="drive"))
        batch = {
            "n": {"parameters": {"gamma": jnp.asarray([0.0, 0.1, 0.2])}},
            conn: {"velocity": jnp.asarray(self.VELOCITIES)},
            "drive": {"value": jnp.asarray([0.5, 1.0, 1.5])},
        }

        def run(p):
            return net.simulate(init={"n": X0}, T=5.0, parameters=p)["n"][0].data

        batched = jax.vmap(run)(batch)
        for k in range(3):
            one = jax.tree_util.tree_map(lambda v, k=k: v[k], batch)
            np.testing.assert_allclose(batched[k], run(one), rtol=10 * rtol)
        # in_axes by the same names: the connection held fixed.
        axes = {"n": 0, conn: None, "drive": 0}
        fixed = batch | {conn: {"velocity": 2.0}}
        np.testing.assert_allclose(
            jax.vmap(run, in_axes=(axes,))(fixed)[1],
            run(jax.tree_util.tree_map(lambda v: v[1], batch) | {conn: {"velocity": 2.0}}),
            rtol=10 * rtol,
        )

    def test_vmap_over_keys(self, rtol):
        net = noisy_wc()
        keys = jax.random.split(jax.random.key(3), 2)
        batched = jax.vmap(lambda k: net.simulate(init=WC_INIT, T=2.0, key=k)["wc"][0].data)(keys)
        for k in range(2):
            single = data(net.simulate(init=WC_INIT, T=2.0, key=keys[k]), "wc")
            np.testing.assert_allclose(batched[k], single, rtol=10 * rtol)

    def test_jit(self):
        net, conn = delayed()

        @jax.jit
        def run(v):
            return net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"velocity": v}})

        np.testing.assert_array_equal(
            data(run(1.7)),
            data(net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"velocity": 1.7}})),
        )

    @staticmethod
    def _central(f, x, h):
        return (f(x + h) - f(x - h)) / (2 * h)

    @pytest.mark.x64
    def test_grad_with_respect_to_velocity_through_linear(self):
        """The exact derivative of the piecewise-linear interpolant: a central difference
        within one piece agrees with it."""
        net, conn = delayed("linear")

        def cost(v):
            res = net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"velocity": v}})
            return jnp.sum(res["n"][0].data ** 2)

        gradient = float(jax.grad(cost)(1.7))
        assert gradient != 0
        assert gradient == pytest.approx(float(self._central(cost, 1.7, 1e-6)), rel=1e-6)

    def test_grad_with_respect_to_velocity_through_floor_is_zero(self):
        """floor resolves a delay to an index: piecewise constant, zero almost everywhere."""
        net, conn = delayed("floor")

        def cost(v):
            res = net.simulate(init={"n": X0}, T=5.0, parameters={conn: {"velocity": v}})
            return jnp.sum(res["n"][0].data ** 2)

        assert float(jax.grad(cost)(1.7)) == 0.0
        assert float(cost(1.7)) != float(cost(1.0))  # the delay does matter

    @pytest.mark.x64
    def test_grad_with_respect_to_parameters_and_noise(self):
        net = noisy_wc()

        def cost(P, sigma):
            res = net.simulate(
                init=WC_INIT,
                T=3.0,
                key=2,
                parameters={"wc": {"parameters": {"P": P}, "state_noise": {"e": sigma}}},
            )
            return jnp.sum(res["wc"][0].data[..., 0])

        dP, dsigma = jax.grad(cost, argnums=(0, 1))(1.0, 0.1)
        assert float(dP) == pytest.approx(
            float(self._central(lambda P: cost(P, 0.1), 1.0, 1e-6)), rel=1e-6
        )
        assert float(dsigma) == pytest.approx(
            float(self._central(lambda s: cost(1.0, s), 0.1, 1e-6)), rel=1e-6
        )


class TestChecks:
    def test_delay_beyond_the_bound_is_caught_on_the_host(self):
        net, conn = delayed()  # min_velocity = 1: max_delay = 3 ms
        net.simulate(init={"n": X0}, T=1.0, parameters={conn: {"velocity": 1.0}})
        with pytest.raises(ConfigurationError, match="delays up to 6 ms, beyond max_delay = 3"):
            net.simulate(init={"n": X0}, T=1.0, parameters={conn: {"velocity": 0.5}})
        with pytest.raises(ConfigurationError, match=r"delays up to 4\.5 ms, beyond max_delay = 3"):
            net.simulate(init={"n": X0}, T=1.0, parameters={conn: {"lengths": 3 * L}})

        bounded, conn = delayed(
            lengths=None, velocity=None, min_velocity=None, delays=L, max_delay=3.5
        )
        with pytest.raises(ConfigurationError, match=r"delays up to 6 ms, beyond max_delay = 3\.5"):
            bounded.simulate(init={"n": X0}, T=1.0, parameters={conn: {"delays": 2 * L}})

    def test_range_warning(self):
        with pytest.warns(ParameterRangeWarning, match=r"'tau_e' lies outside .* \[1\]"):
            noisy_wc().simulate(
                init=WC_INIT,
                T=1.0,
                parameters={"wc": {"parameters": {"tau_e": np.array([10.0, -1.0, 10.0])}}},
            )

    @pytest.mark.parametrize(
        ("parameters", "error", "match"),
        [
            ([1.0], ConfigurationError, "parameters= must be a dict"),
            (
                {"nope": {}},
                ConfigurationError,
                r"'nope', which is not in the network; .*\['n', 'conn'\]",
            ),
            ({3: {}}, TypeError, "keyed by name, of a subnetwork, connection or stimulus; got 3"),
            ({"n": {"theta": {}}}, ConfigurationError, r"unknown entries \['theta'\]"),
            (
                {"n": {"parameters": {"P": 1.0}}},
                ConfigurationError,
                r"unknown parameter\(s\) \['P'\]",
            ),
            ({"n": {"parameters": {"gamma": [1.0]}}}, ConfigurationError, r"shape \(1,\)"),
            ({"n": {"parameters": 1.0}}, ConfigurationError, r"\['parameters'\] must be a dict"),
            ({"n": {"state_noise": {"x": 0.1}}}, ConfigurationError, "has no state noise"),
            ({"n": {"input_noise": {"x": 0.1}}}, ConfigurationError, "has no input noise"),
        ],
    )
    def test_subnetwork_rejects(self, parameters, error, match):
        net, _ = delayed()
        with pytest.raises(error, match=match):
            net.simulate(init={"n": X0}, T=1.0, parameters=parameters)

    @pytest.mark.parametrize(
        ("entry", "match"),
        [
            ({"weights": np.ones((2, 3))}, r"weights'\] has shape \(2, 3\)"),
            ({"weights": [[0, np.nan], [0, 0]]}, "must be finite"),
            ({"lengths": -L}, "must be non-negative"),
            ({"velocity": [1.0, 2.0]}, "expected a scalar"),
            ({"velocity": 0.0}, "velocity'\\] must be positive"),
            ({"delays": L}, r"\['delays'\] cannot be given; .* lengths= and velocity="),
            ({"tract": L}, r"unknown entries \['tract'\]"),
        ],
    )
    def test_connection_rejects(self, entry, match):
        net, conn = delayed()
        with pytest.raises(ConfigurationError, match=match):
            net.simulate(init={"n": X0}, T=1.0, parameters={conn: entry})

    def test_noise_rejects(self):
        with pytest.raises(ConfigurationError, match="sigma must be finite and non-negative"):
            noisy_wc().simulate(
                init=WC_INIT, T=1.0, parameters={"wc": {"state_noise": {"e": -0.1}}}
            )
        with pytest.raises(PortError, match="'w' is not a state variable"):
            noisy_wc().simulate(init=WC_INIT, T=1.0, parameters={"wc": {"state_noise": {"w": 0.1}}})
        with pytest.raises(PortError, match="not among the input ports"):
            noisy_map().simulate(
                init={"m": "zeros"}, T=1.0, parameters={"m": {"input_noise": {"v": 0.1}}}
            )

    def test_static_and_absent_delays_cannot_be_overridden(self):
        net, conn = delayed(
            "nearest", lengths=None, velocity=None, min_velocity=None, delays=np.full((2, 2), 0.3)
        )
        with pytest.raises(ConfigurationError, match="bridge 'nearest' keeps its delays static"):
            net.simulate(init={"n": X0}, T=1.0, parameters={conn: {"delays": L}})
        net.simulate(init={"n": X0}, T=1.0, parameters={conn: {"weights": W}})  # those are fine

        net, conn = delayed(lengths=None, velocity=None, min_velocity=None)
        with pytest.raises(ConfigurationError, match="declared with no delays"):
            net.simulate(init={"n": X0}, T=1.0, parameters={conn: {"delays": L}})

    def test_keys_are_names(self):
        """Not the objects: a connection or a stimulus is overridden by the name it was given,
        and without one it is not addressable."""
        subnet = hwbs.Subnetwork(Linear([[-0.2]]), name="n", size=2, method="heun", dt=0.1)
        conn = subnet.connect(weights=W, source="x", target="x")
        drive = Constant("x", value=1.0)
        subnet.set_stimuli(drive)
        subnet.set_monitors(monitors.Raw("x"))
        net = hwbs.Network([subnet])
        for key, what in ((conn, "connection"), (drive, "stimulus")):
            wrong: Any = {key: {"weights": W}}
            with pytest.raises(TypeError, match=f"not by the {what} object .*; give it name="):
                net.simulate(init={"n": X0}, T=1.0, parameters=wrong)
        with pytest.raises(ConfigurationError, match=r"the names are \['n'\]\. .* name="):
            net.simulate(init={"n": X0}, T=1.0, parameters={"conn": {"weights": W}})

    def test_names_are_unique_across_kinds(self):
        net, _ = delayed()
        (subnet,) = net.subnetworks
        subnet.set_stimuli(Constant("x", value=1.0, name="n"))
        with pytest.raises(
            ConfigurationError,
            match=r"unique across .* repeated are 'n': subnetwork 'n', Constant\('x', name='n'\)",
        ):
            net.configure()
        subnet.set_stimuli(Constant("x", value=1.0, name="conn"))
        with pytest.raises(ConfigurationError, match=r"'conn': connection 'conn' of subnetwork"):
            net.configure()

    @pytest.mark.parametrize("name", ["", 3])
    def test_names_are_nonempty_strings(self, name):
        subnet = hwbs.Subnetwork(Linear([[-0.2]]), name="n", size=2, method="heun", dt=0.1)
        with pytest.raises(ConfigurationError, match="name must be a non-empty string"):
            subnet.connect(weights=W, source="x", target="x", name=name)
        with pytest.raises(ConfigurationError, match="name must be a non-empty string"):
            Constant("x", value=1.0, name=name)
