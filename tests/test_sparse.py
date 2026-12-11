"""Sparse connectivity: one algorithm with the dense path, not two -- to round-off at full
density, bitwise per edge in the prologue's offsets, and indifferent to how the triples were given;
round-off against dense on a genuinely sparse pattern and against a wider layout; a horizon and
a causality check that look only at the support; and patterns and values swapped through
`simulate(parameters=...)` without recompiling."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse
from jax.experimental import sparse as jsparse

import hwbs
from hwbs import monitors
from hwbs.connectivity import sparse
from hwbs.coupling import Difference
from hwbs.errors import ConfigurationError, PaddingWarning
from hwbs.models import Linear
from hwbs.runtime import loop, prologue

N_SRC, N_TGT = 6, 5
A = [[-0.05, -0.6], [0.6, -0.05]]  # a damped oscillator: two ports that differ
_rng = np.random.default_rng(7)
WEIGHTS = _rng.normal(size=(N_TGT, N_SRC))  # no zeros: csr of it is full density
LENGTHS = _rng.uniform(0.6, 3.0, size=(N_TGT, N_SRC))  # delays 0.3 .. 1.5 ms at v = 2, off-grid
MASK = _rng.random((N_TGT, N_SRC)) < 0.45
MASK[2] = False  # a target with nothing arriving
MASK[4, :] = True  # the widest row, K = N_SRC
MASK[0, 3] = True  # an edge whose weight is stored as zero, below
INTRA = _rng.normal(size=(N_SRC, N_SRC))
X_SRC = np.stack([np.linspace(-1.0, 1.0, N_SRC), np.linspace(0.5, -0.5, N_SRC)], axis=-1)
INIT = {"src": X_SRC, "tgt": "zeros"}
T = 6.0


def pattern(mask=MASK, weights=WEIGHTS):
    """The masked weights as a scipy sparse matrix, with the stored zero."""
    rows, cols = np.nonzero(mask)
    values = weights[rows, cols].copy()
    values[(rows == 0) & (cols == 3)] = 0.0
    return scipy.sparse.coo_array((values, (rows, cols)), shape=mask.shape)


def edges_of(p):
    return sparse.canonical(p, (N_TGT, N_SRC), "weights", "", nonnegative=False)


def network(
    weights,
    *,
    bridge="linear",
    dt_src=0.1,
    dt_tgt=0.3,
    intra=None,
    connection=None,
):
    """A source of two oscillating ports, read through a pi_src mixing both, by a target at
    another rate, through the connection named 'conn'."""
    src = hwbs.Subnetwork(Linear(A, ["a", "b"]), name="src", size=N_SRC, method="heun", dt=dt_src)
    tgt = hwbs.Subnetwork(Linear(A, ["a", "b"]), name="tgt", size=N_TGT, method="heun", dt=dt_tgt)
    for s in (src, tgt):
        s.set_monitors(monitors.Raw(["a", "b"]))
    if intra is not None:
        src.connect(
            weights=intra,
            source="a",
            target="b",
            coupling=Difference(),
            ref_port="a",
            delays=np.full((N_SRC, N_SRC), 0.2),
        )
    net = hwbs.Network([src, tgt])
    connection = {"lengths": LENGTHS, "velocity": 2.0} | (connection or {})
    conn = net.connect(
        source=(src, ["a", "b"]),
        target=(tgt, "a"),
        weights=weights,
        reduce_ports=[0.7, -0.3],
        bridge=bridge,
        name="conn",
        **connection,
    )
    return net, conn


def outputs(res):
    return {name: np.asarray(res[name][0].data) for name in ("src", "tgt")}


def assert_same(a, b):
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def dense_of(p):
    return p.toarray()


class TestOneAlgorithm:
    """Dense is the sparse layout at K = n_src with the columns the identity."""

    @pytest.mark.parametrize("bridge", ["floor", "linear", "mean", "nearest"])
    def test_full_density_equals_dense(self, bridge, rtol):
        """To round-off: the two layouts are compiled to different code, and XLA on CPU may fuse
        a multiply and an add into one FMA in one and not in the other."""
        dense = network(WEIGHTS, bridge=bridge, intra=INTRA)[0].simulate(init=INIT, T=T)
        full = network(
            scipy.sparse.csr_array(WEIGHTS), bridge=bridge, intra=scipy.sparse.csr_array(INTRA)
        )[0].simulate(init=INIT, T=T)
        assert np.abs(outputs(dense)["tgt"]).max() > 0.1
        for name, data in outputs(dense).items():
            np.testing.assert_allclose(data, outputs(full)[name], rtol=10 * rtol)
        for name in ("src", "tgt"):
            for a, b in zip(
                jax.tree.leaves(dense.final_state.subnets[name]),
                jax.tree.leaves(full.final_state.subnets[name]),
                strict=True,
            ):
                np.testing.assert_allclose(a, b, rtol=10 * rtol)

    @pytest.mark.parametrize("bridge", ["floor", "linear", "mean", "nearest"])
    @pytest.mark.parametrize(("dt_src", "dt_tgt"), [(0.1, 0.3), (0.3, 0.1)])
    def test_offsets_are_the_dense_ones_on_the_support(self, bridge, dt_src, dt_tgt):
        """Integer arithmetic, phase by phase: where a multi-rate off-by-one would surface."""
        p = pattern()
        rows, cols = p.row, p.col
        reads = []
        for weights in (dense_of(p), p):
            net, _ = network(weights, bridge=bridge, dt_src=dt_src, dt_tgt=dt_tgt)
            _, plan, params = net._configure_structure()
            reads.append(prologue.offsets(plan, params)[0])
            layout = np.asarray(params.connections[0].cols)
        dense, edges = reads
        assert dense.keys() == edges.keys()
        support = edges_of(p)
        slots = sparse.layout(support, support.width)
        filled = slots.edge < support.nnz
        np.testing.assert_array_equal(layout[filled], support.cols)
        for r in dense:
            for field in ("offsets", "upper", "weight"):
                d, e = getattr(dense[r], field), getattr(edges[r], field)
                if d is None:
                    assert e is None
                    continue
                d = np.broadcast_to(np.asarray(d), (N_TGT, N_SRC))
                e = np.broadcast_to(np.asarray(e), slots.edge.shape)
                np.testing.assert_array_equal(e[filled], d[support.rows, support.cols])
        assert sorted(zip(rows, cols, strict=True)) == sorted(
            zip(support.rows, support.cols, strict=True)
        )

    def test_permuting_the_triples_changes_nothing(self):
        p = pattern()
        rows, cols, values = (np.asarray(a) for a in (p.row, p.col, p.data))
        # Duplicates as well, which are summed: in an order the input does not decide.
        rows, cols = np.concatenate([rows, [2, 2, 2]]), np.concatenate([cols, [1, 1, 1]])
        values = np.concatenate([values, [1.0, 1e-16, -1.0]])  # a sum that depends on order
        order = np.random.default_rng(1).permutation(len(values))
        runs = []
        for k in (np.arange(len(values)), order, order[::-1]):
            triples = scipy.sparse.coo_array((values[k], (rows[k], cols[k])), shape=p.shape)
            runs.append(outputs(network(triples)[0].simulate(init=INIT, T=T)))
        assert_same(runs[0], runs[1])
        assert_same(runs[0], runs[2])


class TestRoundOff:
    """Not bitwise, and not written as though it were: a different K is a different
    reduction tree."""

    def test_sparse_against_dense(self, rtol):
        p = pattern()
        dense = outputs(network(dense_of(p))[0].simulate(init=INIT, T=T))
        edges = outputs(network(p)[0].simulate(init=INIT, T=T))
        for name in dense:
            np.testing.assert_allclose(edges[name], dense[name], rtol=100 * rtol, atol=1e-6 * rtol)

    def test_wider_layout(self, rtol):
        p = pattern(MASK & (np.arange(N_TGT) != 4)[:, None])  # no full row: K < n_src
        narrow = outputs(network(p)[0].simulate(init=INIT, T=T))
        wide = outputs(network(p, connection={"max_fan_in": N_SRC})[0].simulate(init=INIT, T=T))
        for name in narrow:
            np.testing.assert_allclose(wide[name], narrow[name], rtol=100 * rtol, atol=1e-6 * rtol)

    def test_a_target_without_edges_gets_nothing(self):
        p = pattern()
        res = network(p)[0].simulate(init=INIT, T=T)
        np.testing.assert_array_equal(res["tgt"][0].data[:, 2], 0.0)
        assert np.abs(res["tgt"][0].data[:, 3]).max() > 0.0

    def test_an_empty_pattern(self):
        empty = scipy.sparse.csr_array((N_TGT, N_SRC))
        res = network(empty)[0].simulate(init=INIT, T=T)
        np.testing.assert_array_equal(res["tgt"][0].data, 0.0)


class TestSupport:
    def test_horizon_is_a_maximum_over_the_support(self):
        """Exactly: a long tract carrying no weight does not enlarge the buffer."""
        p = pattern()
        far = LENGTHS.copy()
        far[2, 0] = 50.0  # target 2 has no edges
        horizons = []
        for weights, lengths in ((p, LENGTHS), (p, far), (dense_of(p), far)):
            net, conn = network(weights, connection={"lengths": lengths})
            _, plan, _ = net._configure_structure()
            horizons.append(plan.subnet("src").horizon)
        assert horizons[0] == horizons[1] < horizons[2]
        assert conn.max_delay == 25.0

    def test_causality_is_checked_on_the_support(self):
        """A pair the weights do not store reads nothing, and a zero delay on it -- or in the
        padding -- is not a read ahead of the target's own time."""
        p = pattern()
        lengths = np.where(MASK, LENGTHS, 0.0)
        kwargs = {"bridge": "nearest", "dt_src": 0.3, "dt_tgt": 0.1}
        net, _ = network(p, connection={"lengths": lengths}, **kwargs)
        assert np.abs(outputs(net.simulate(init=INIT, T=T))["tgt"]).max() > 0.0
        with pytest.raises(ConfigurationError, match="would read the source ahead"):
            network(dense_of(p), connection={"lengths": lengths}, **kwargs)[0].configure()

    def test_sparse_lengths_storing_the_edges(self):
        p = pattern()
        dense = outputs(network(p)[0].simulate(init=INIT, T=T))
        wider = scipy.sparse.csr_array(np.where(MASK | (np.arange(N_SRC) < 2), LENGTHS, 0.0))
        net, _ = network(p, connection={"lengths": wider})
        assert_same(outputs(net.simulate(init=INIT, T=T)), dense)

    def test_sparse_lengths_missing_an_edge(self):
        mask = MASK.copy()
        mask[4, 5] = False
        rows, cols = np.nonzero(mask)
        lengths = scipy.sparse.coo_array((LENGTHS[rows, cols], (rows, cols)), shape=MASK.shape)
        with pytest.raises(
            ConfigurationError,
            match=r"lengths has no entry for the edge .* source node 5 to target node 4",
        ):
            network(pattern(), connection={"lengths": lengths})

    def test_stored_zero_is_an_edge(self):
        """Sweeping a weight up from zero needs the edge to be there before it is nonzero."""
        p = pattern()
        support = edges_of(p)
        e = int(np.flatnonzero((support.rows == 0) & (support.cols == 3))[0])
        assert support.values[e] == 0.0
        net, _ = network(p)
        values = support.values.copy()
        values[e] = 0.9
        swept = net.simulate(init=INIT, T=T, parameters={"conn": {"weights": values}})
        raised = pattern()
        raised.data[(raised.row == 0) & (raised.col == 3)] = 0.9
        assert_same(outputs(swept), outputs(network(raised)[0].simulate(init=INIT, T=T)))
        assert not np.array_equal(
            outputs(swept)["tgt"], outputs(net.simulate(init=INIT, T=T))["tgt"]
        )


class TestOverrides:
    def test_values_equal_the_spec(self):
        p = pattern()
        net, _ = network(p)
        scaled = p.copy()
        scaled.data = 2.0 * scaled.data
        support = edges_of(scaled)
        got = net.simulate(init=INIT, T=T, parameters={"conn": {"weights": support.values}})
        assert_same(outputs(got), outputs(network(scaled)[0].simulate(init=INIT, T=T)))

    @pytest.mark.parametrize("spelling", ["dense", "per edge", "sparse"])
    def test_lengths_equal_the_spec(self, spelling):
        p = pattern()
        net, _ = network(p, connection={"max_delay": 3.0})
        longer = 1.3 * LENGTHS
        support = edges_of(p)
        on_edges = longer[support.rows, support.cols]
        given = {
            "dense": longer,
            "per edge": on_edges,
            "sparse": scipy.sparse.coo_array((on_edges, (support.rows, support.cols)), p.shape),
        }[spelling]
        got = net.simulate(init=INIT, T=T, parameters={"conn": {"lengths": given}})
        declared = network(p, connection={"lengths": longer, "max_delay": 3.0})[0]
        declared = declared.simulate(init=INIT, T=T)
        assert_same(outputs(got), outputs(declared))

    def test_delays_per_edge_equal_the_spec(self):
        p = pattern()
        ms = np.round(LENGTHS / 2.0, 2)
        net, _ = network(p, connection={"lengths": None, "velocity": None, "delays": ms})
        support = edges_of(p)
        got = net.simulate(
            init=INIT, T=T, parameters={"conn": {"delays": 0.5 * ms[support.rows, support.cols]}}
        )
        declared = network(p, connection={"lengths": None, "velocity": None, "delays": 0.5 * ms})
        assert_same(outputs(got), outputs(declared[0].simulate(init=INIT, T=T)))

    def test_pattern_equals_the_spec_without_recompiling(self):
        net, _ = network(pattern(), connection={"max_fan_in": N_SRC})
        net.simulate(init=INIT, T=T)
        compiled = loop.record._cache_size()  # pyright: ignore[reportAttributeAccessIssue]
        others = [
            pattern(np.random.default_rng(seed).random((N_TGT, N_SRC)) < 0.3, -WEIGHTS)
            for seed in (2, 3)
        ]
        got = [
            net.simulate(init=INIT, T=T, parameters={"conn": {"weights": other}})
            for other in others
        ]
        assert loop.record._cache_size() == compiled  # pyright: ignore[reportAttributeAccessIssue]
        for other, res in zip(others, got, strict=True):
            declared, _ = network(other, connection={"max_fan_in": N_SRC})
            assert_same(outputs(res), outputs(declared.simulate(init=INIT, T=T)))

    def test_pattern_reads_the_lengths_on_its_edges(self):
        """Dense lengths are read afresh on a new pattern, and bound by max_delay there."""
        far = LENGTHS.copy()
        far[2, 0] = 50.0  # off the configured support
        net, _ = network(pattern(), connection={"lengths": far, "max_fan_in": N_SRC})
        reaching = MASK.copy()
        reaching[2, 0] = True
        with pytest.raises(ConfigurationError, match="gives delays up to 25 ms, beyond max_delay"):
            net.simulate(init=INIT, T=T, parameters={"conn": {"weights": pattern(reaching)}})

    def test_pattern_wider_than_the_layout(self):
        net, _ = network(pattern(MASK & (np.arange(N_TGT) != 4)[:, None]))
        with pytest.raises(
            ConfigurationError, match="target node 4 has 6 incoming edges, beyond the fan-in width"
        ):
            net.simulate(init=INIT, T=T, parameters={"conn": {"weights": pattern()}})

    @pytest.mark.parametrize(
        ("weights", "error", "match"),
        [
            (WEIGHTS, ConfigurationError, r"takes \(\d+,\), one value per edge"),
            (np.ones(3), ConfigurationError, r"has shape \(3,\)"),
            (
                jsparse.BCOO.fromdense(jnp.asarray(WEIGHTS)),
                NotImplementedError,
                "a traced sparsity pattern",
            ),
        ],
        ids=["dense", "short", "bcoo"],
    )
    def test_rejects_for_a_sparse_connection(self, weights, error, match):
        net, _ = network(pattern())
        with pytest.raises(error, match=match):
            net.simulate(init=INIT, T=T, parameters={"conn": {"weights": weights}})

    def test_rejects_sparse_for_a_dense_connection(self):
        net, _ = network(WEIGHTS)
        with pytest.raises(ConfigurationError, match="declared dense"):
            net.simulate(init=INIT, T=T, parameters={"conn": {"weights": pattern()}})

    def test_static_delays_keep_their_pattern(self):
        net, _ = network(pattern(), bridge="nearest")
        with pytest.raises(ConfigurationError, match="the pattern cannot be replaced"):
            net.simulate(init=INIT, T=T, parameters={"conn": {"weights": pattern()}})
        support = edges_of(pattern())
        net.simulate(init=INIT, T=T, parameters={"conn": {"weights": support.values}})


class TestSweepsAndGradients:
    def test_vmap_over_values_equals_a_loop(self, rtol):
        p = pattern()
        net, _ = network(p)
        support = edges_of(p)
        batch = jnp.stack([support.values, -support.values, 0.5 * support.values])

        def run(values):
            return net.simulate(init=INIT, T=T, parameters={"conn": {"weights": values}})["tgt"][
                0
            ].data

        batched = jax.vmap(run)(batch)
        for k in range(len(batch)):
            np.testing.assert_allclose(batched[k], run(batch[k]), rtol=10 * rtol, atol=rtol)

    @pytest.mark.x64
    def test_grad_on_the_support(self):
        """The gradient lives on the stored edges, the stored zero among them."""
        p = pattern()
        net, _ = network(p)
        support = edges_of(p)

        def cost(values):
            res = net.simulate(init=INIT, T=T, parameters={"conn": {"weights": values}})
            return jnp.sum(res["tgt"][0].data ** 2)

        values = jnp.asarray(support.values)
        grad = np.asarray(jax.grad(cost)(values))
        zero = int(np.flatnonzero((support.rows == 0) & (support.cols == 3))[0])
        for e in (0, zero, support.nnz - 1):
            h = 1e-5
            step = jnp.zeros_like(values).at[e].set(h)
            fd = (cost(values + step) - cost(values - step)) / (2 * h)
            np.testing.assert_allclose(grad[e], fd, rtol=1e-6)
        assert grad[zero] != 0.0


class TestReducedSourceBuffers:
    def test_shared_by_pi_and_window(self):
        """One derived buffer per (pi_src, n_w) a source is read with, whatever reads it."""
        net, _ = network(pattern())
        src, tgt = net.subnetworks
        net.connect(
            source=(src, ["a", "b"]),
            target=(tgt, "b"),
            weights=WEIGHTS,
            reduce_ports=[0.7, -0.3],
            bridge="linear",
        )
        net.connect(source=(src, "a"), target=(tgt, "b"), weights=WEIGHTS, bridge="floor")
        net.connect(source=(src, "a"), target=(tgt, "b"), weights=WEIGHTS, bridge="mean")
        _, plan, _ = net._configure_structure()
        derived = plan.subnet("src").derived
        assert [(d.selection.indices, d.window) for d in derived] == [
            ((0,), 1),
            ((0, 1), 1),
            ((0,), 3),
        ]
        assert [c.buffer for c in plan.connections] == [1, 1, 0, 2]
        res = net.simulate(init=INIT, T=T)
        assert [d.shape[1:] for d in res.final_state.subnets["src"].derived] == [(N_SRC,)] * 3


class TestSpec:
    def test_canonical(self):
        given = scipy.sparse.coo_array(
            ([2.0, 0.0, 1.0, 3.0, -1.0], ([1, 0, 1, 1, 1], [2, 1, 0, 2, 2])), shape=(2, 3)
        )
        edges = sparse.canonical(given, (2, 3), "weights", "", nonnegative=False)
        np.testing.assert_array_equal(edges.rows, [0, 1, 1])
        np.testing.assert_array_equal(edges.cols, [1, 0, 2])
        np.testing.assert_array_equal(edges.values, [0.0, 1.0, 4.0])
        assert (edges.nnz, edges.width) == (3, 2)
        csr = scipy.sparse.csr_array(given)
        csr.sum_duplicates()
        np.testing.assert_array_equal(csr.data, edges.values)  # the documented order

    def test_layout(self):
        edges = sparse.canonical(
            scipy.sparse.coo_array(([5.0, 6.0, 7.0], ([0, 0, 2], [1, 3, 0])), shape=(3, 4)),
            (3, 4),
            "weights",
            "",
            nonnegative=False,
        )
        layout = sparse.layout(edges, 3)
        np.testing.assert_array_equal(layout.cols, [[1, 3, 0], [0, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(layout.place(edges.values), [[5, 6, 0], [0, 0, 0], [7, 0, 0]])

    @pytest.mark.parametrize(
        ("weights", "kwargs", "match"),
        [
            (WEIGHTS, {"max_fan_in": 3}, "max_fan_in= bounds the edges of a sparse weights="),
            ("sparse", {"max_fan_in": 2}, "must lie between the widest row of the weights, 6"),
            ("sparse", {"max_fan_in": 7}, "and the source size, 6"),
            ("sparse", {"max_fan_in": 6.0}, "max_fan_in must be an integer"),
            (WEIGHTS, {"lengths": "sparse"}, "lengths is sparse but the weights are dense"),
            (scipy.sparse.eye(3), {}, r"weights has shape \(3, 3\); expected"),
        ],
    )
    def test_rejects(self, weights, kwargs, match):
        weights = pattern() if isinstance(weights, str) else weights
        kwargs = {
            k: scipy.sparse.csr_array(LENGTHS) if v == "sparse" else v for k, v in kwargs.items()
        }
        with pytest.raises(ConfigurationError, match=match):
            network(weights, connection=kwargs)

    def test_rejects_nonfinite(self):
        p = pattern()
        p.data[0] = np.nan
        with pytest.raises(ConfigurationError, match="weights must be finite"):
            network(p)

    def test_padding_warns(self, monkeypatch):
        # Five targets pad at most fivefold; the threshold is for connectomes.
        monkeypatch.setattr(sparse, "PADDING_WARNING", 4.0)
        hub = np.zeros((N_TGT, N_SRC), dtype=bool)
        hub[1] = True
        hub[3, 0] = True
        with pytest.warns(PaddingWarning, match=r"pads 7 edges to 5 x 6 slots.*target node 1"):
            network(pattern(hub))[0].configure()
        with pytest.warns(
            PaddingWarning, match="the declared max_fan_in = 6, against a widest row of 1"
        ):
            network(pattern(hub & (np.arange(N_TGT) == 3)[:, None]), connection={"max_fan_in": 6})[
                0
            ].configure()
        with warnings.catch_warnings():
            warnings.simplefilter("error", PaddingWarning)
            network(pattern())[0].configure()
