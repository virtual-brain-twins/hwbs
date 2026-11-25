# Validation

Each notebook rebuilds a demo of [The Virtual Brain](https://www.thevirtualbrain.org) (TVB) in
hwbs and compares the two.

| Notebook | What it checks |
| --- | --- |
| [Two rates, against TVB](01_tvb_hybrid_multirate.ipynb) | A Jansen–Rit and a Wilson–Cowan subnetwork at different steps, against TVB's hybrid simulator (a multi-rate fork of TVB): equal to float32 precision. |
| [Multi-rate convergence](02_multirate_convergence.ipynb) | How the error of that network depends on each subnetwork's step and on the bridges. |
| [Reduced Wong–Wang](03_reduced_wong_wang.ipynb) | A delayed network on TVB's 76-region connectome: equal without noise, the same statistics with it. |
| [MPR, against TVB's backends](04_tvb_backends.ipynb) | The Montbrió–Pazó–Roxin network against TVB's simulator and its Numba backend, with and without noise. |

They show stored outputs. To re-run them, which takes a few minutes:

```bash
uv run --group docs --group validation jupyter nbconvert --to notebook --execute --inplace docs/validation/*.ipynb
```
