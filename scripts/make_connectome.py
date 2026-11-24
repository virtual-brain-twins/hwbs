"""Write the synthetic connectome of the tutorials, docs/data/connectome_32.npz.

A made-up but plausible structural connectome, so that the docs carry no data-use terms:
32 regions, 16 per hemisphere, with region i in the left hemisphere homotopic to i + 16 in the
right. Weights are symmetric, as from diffusion MRI: dense and distance-dependent within a
hemisphere, strong between homotopic regions, weak and sparse otherwise across. Run from the
hwbs root:

    uv run python scripts/make_connectome.py

The file holds `weights` (32, 32), indexed [to, from] and normalized to a maximum of 1;
`lengths` (32, 32), tract lengths in mm; `centres` (32, 3), region centres in mm (x left to
right, y posterior to anterior, z inferior to superior); and `labels` (32,).
"""

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "connectome_32.npz"
N_HEMI = 16
SEMI_AXES = np.array([50.0, 70.0, 45.0])  # mm, of the ellipsoid the centres lie on
MIDLINE_GAP = 4.0  # mm, between the hemispheres
TORTUOSITY = 1.2  # tracts are longer than the straight line
DECAY = 40.0  # mm, of the intra-hemispheric weights
DENSITY = 0.7  # of the intra-hemispheric connections that are kept
CROSS_DENSITY = 0.1  # of the non-homotopic inter-hemispheric connections


def hemisphere_centres() -> np.ndarray:
    """Centres of the left hemisphere, spread evenly over half an ellipsoid (a Fibonacci
    lattice: x uniform gives equal areas), ordered front to back as in an atlas."""
    k = np.arange(N_HEMI)
    u = (k + 0.5) / N_HEMI
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - u**2)
    directions = np.stack([-u, r * np.cos(phi), r * np.sin(phi)], axis=1)
    centres = directions * SEMI_AXES
    centres[:, 0] -= MIDLINE_GAP / 2
    return centres[np.argsort(-centres[:, 1])]


def symmetric(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    """A symmetric (n, n) matrix of log-normal factors."""
    a = rng.lognormal(0.0, sigma, (n, n))
    return np.triu(a, 1) + np.triu(a, 1).T


def connectome(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    left = hemisphere_centres()
    right = left * np.array([-1.0, 1.0, 1.0])
    centres = np.concatenate([left, right])
    dist = np.linalg.norm(centres[:, None] - centres[None, :], axis=-1)
    lengths = TORTUOSITY * dist

    # One intra-hemispheric pattern, perturbed per hemisphere: hemispheres are alike, not equal.
    intra = np.exp(-dist[:N_HEMI, :N_HEMI] / DECAY) * symmetric(rng, N_HEMI, 0.8)
    off = ~np.eye(N_HEMI, dtype=bool)
    intra[intra < np.quantile(intra[off], 1.0 - DENSITY)] = 0.0
    np.fill_diagonal(intra, 0.0)
    w_left = intra * symmetric(rng, N_HEMI, 0.2)
    w_right = intra * symmetric(rng, N_HEMI, 0.2)

    cross = np.exp(-dist[:N_HEMI, N_HEMI:] / DECAY) * rng.lognormal(0.0, 0.8, (N_HEMI, N_HEMI))
    cross *= 0.2 * (rng.random((N_HEMI, N_HEMI)) < CROSS_DENSITY)
    homotopic = np.quantile(intra[intra > 0], 0.9) * rng.lognormal(0.0, 0.2, N_HEMI)
    np.fill_diagonal(cross, homotopic)

    weights = np.block([[w_left, cross], [cross.T, w_right]])
    weights /= weights.max()
    labels = np.array([f"{h}{i:02d}" for h in "LR" for i in range(N_HEMI)])
    return {"weights": weights, "lengths": lengths, "centres": centres, "labels": labels}


def check(c: dict[str, np.ndarray]) -> None:
    w, n = c["weights"], 2 * N_HEMI
    assert w.shape == c["lengths"].shape == (n, n)
    assert np.array_equal(w, w.T) and np.array_equal(c["lengths"], c["lengths"].T)
    assert np.all(np.diag(w) == 0) and np.all(w >= 0) and w.max() == 1.0
    intra = np.concatenate([w[:N_HEMI, :N_HEMI].ravel(), w[N_HEMI:, N_HEMI:].ravel()])
    homotopic = np.diag(w[:N_HEMI, N_HEMI:])
    cross = w[:N_HEMI, N_HEMI:][~np.eye(N_HEMI, dtype=bool)]
    assert homotopic.mean() > intra[intra > 0].mean() > cross.mean()
    assert np.count_nonzero(intra) > 5 * np.count_nonzero(cross)


if __name__ == "__main__":
    c = connectome()
    check(c)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **c)
    w, lengths = c["weights"], c["lengths"]
    print(f"wrote {OUT}")
    print(f"density {np.count_nonzero(w) / w.size:.2f}, lengths up to {lengths.max():.0f} mm")
