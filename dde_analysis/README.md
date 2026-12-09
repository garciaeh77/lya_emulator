# DDE Lyman-α forest likelihood

Modified [`lyaemu`](https://github.com/sbird/lya_emulator) likelihood used in
García Escudero, Bird, and Gluscevic, *Probing Evolving Dark Energy through
the Lyman-α Forest*.

The public `lyaemu` emulator is trained on ΛCDM hydrodynamical simulations.
This package evaluates that emulator first, then multiplies the predicted
one-dimensional flux power by the Union3 response of Garza et al. (arXiv:2601.00767),

```
T(k, z, ε) = 1 + ε R(k, z)
```

with `ε = 0` recovering ΛCDM and `ε = 1` applying the full Union3 hydrodynamical
response. The template is applied on the native emulator *k* grid after converting
to s/km with the sampled ΛCDM *H(z)*, then rebinned to the eBOSS DR14 grid.

## Public branch

This analysis lives on the `dde-template-injection` branch of
https://github.com/garciaeh77/lya_emulator

The baseline emulator remains Simeon Bird's public `lyaemu` repository:
https://github.com/sbird/lya_emulator

## Key files

| File | Role |
| --- | --- |
| `dde_likelihood.py` | `DDELikelihood`, subclass of `lyaemu.likelihood.LikelihoodClass` |
| `dde_cobaya_likelihood.py` | Cobaya wrapper that samples `ε` with the forest parameters |
| `template.py` | Interpolator for *R(k, z)* |
| `templates/union3/*.csv` | Digitised Union3 response from Garza et al., Fig. 9 |
| `boss_cov_garza_boost.py` | Optional covariance inflation for *k* bins below the template range |
| `run_cobaya_epsilon_mcmc_minz26.py` | Primary free-`ε` MCMC (`COBAYA_MIN_Z`/`COBAYA_MAX_Z`, default `z=2.6`–`4.6`) |
| `run_cobaya_lcdm_epsilon0_mcmc_minz26.py` | ΛCDM reference (`ε = 0`, `z=2.6`–`4.6`) |
| `run_cobaya_lcdm_epsilon0_mcmc_minz26_maxz40.py` | ΛCDM reference matched to the DDE `z≤4.0` cut |
| `cluster_runs/run_endeavour_ddeeps_12c_minz26_maxz40_garza_boost.slurm` | Paper DDE chain (`z=2.6`–`4.0`, Garza boost) |

A trained `lyaemu` emulator (the `dtau-48-48` suite used in Bird et al. 2023)
and the public eBOSS DR14 *P*1D measurements shipped with `lyaemu` are required
to evaluate the likelihood.

## Paper settings

The published eBOSS analysis uses:

- DDE covariance-boost chain: $2.6 \le z \le 4.0$ (8 slices, 280 data points)
- $\Lambda$CDM reference: $z = 2.6$--$4.6$ (11 slices), standard eBOSS covariance, $\epsilon=0$
- $\times 1000$ covariance boost on the four lowest-$k$ bins per DDE slice ($k < 0.003$ s/km; 32 bins, $N_{\mathrm{eff}}=248$)
- `include_emu=0` (data covariance only; emulator uncertainty is not added)
- $\epsilon \in [0, 2]$ in the free-$\epsilon$ chain

## Use

Install `lyaemu` and its dependencies, then from the repository root:

```python
from dde_analysis.dde_likelihood import DDELikelihood

like = DDELikelihood(
    basedir="...",          # lyaemu training directory
    traindir="...",
    min_z=2.6,
    max_z=4.0,
    epsilon=1.0,
    garza_cov_boost=1000.0,
)
like.likelihood(params, include_emu=False)
```

Cobaya sampling uses `CobayaDDELikelihoodClass` in `dde_cobaya_likelihood.py`.
The published chains pass `include_emu=0` to that likelihood call.
