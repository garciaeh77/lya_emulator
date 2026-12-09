#!/usr/bin/env python3
"""DDE MAP quadratic chi2 for the Sec. IV goodness-of-fit sentence.

Uses the running z=2.6-4.0 Garza-boosted DDE chain only. Does not need
the matched LCDM job. Quadratic form (d-m)^T C^{-1}(d-m), include_emu=0.
Do not quote Cobaya's sampler chi2.

Run on Endeavour (emulator init takes several minutes):

  source $HOME/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator
  python dde_analysis/compute_dde_map_chi2_maxz40.py
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
from getdist.mcsamples import loadMCSamples

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dde_analysis import reconcile_chi2 as rc
from lyaemu import likelihood as lk

DDE_ROOT = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_dde_epsilon_12",
    "dde_epsilon_endeavour_ddeeps_12c_minz26_maxz40_garza_boost",
)
BURN = 0.3
BOOST = 1000.0
EXPECTED_NDATA = 280
EXPECTED_NBOOST = 32
EXPECTED_NEFF = 248


def last_rminus1(prefix: str) -> float | None:
    path = prefix + ".progress"
    last = None
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            bits = line.split()
            if len(bits) >= 4:
                last = float(bits[3])
    return last


def main() -> int:
    if not (os.path.isfile(DDE_ROOT + ".1.txt") or os.path.isfile(DDE_ROOT + ".txt")):
        print(f"STOP: no DDE chain at {DDE_ROOT}")
        return 1

    r = last_rminus1(DDE_ROOT)
    print("DDE MAP quadratic chi2  (boosted C, z=2.6-4.0, include_emu=0)")
    print(f"  prefix  {DDE_ROOT}")
    print(f"  R-1     {r}")
    print(f"  GetDist burn-in = {BURN:.0%}; MAP = highest-posterior sample")
    if r is None or r > 0.02:
        print("  PRELIMINARY: R-1 is not <= 0.02. Paper digits can move.")

    samples = loadMCSamples(DDE_ROOT, settings={"ignore_rows": BURN})
    raw = samples.getParamBestFitDict(best_sample=True, max_posterior=True)
    missing = [p for p in rc.PARAM_ORDER if p not in raw]
    if missing:
        raise RuntimeError(f"MAP missing {missing}")
    eps = float(raw["epsilon"])
    forest = np.array([float(raw[p]) for p in rc.PARAM_ORDER], dtype=float)
    print(f"  MAP epsilon = {eps:.6f}")
    print(f"  MAP {rc._fmt_named({**{p: float(raw[p]) for p in rc.PARAM_ORDER}, 'epsilon': eps})}")

    print("\nBuilding likelihood (optimise_GP=True; several minutes)...")
    os.environ["CHI2_MIN_Z"] = "2.6"
    os.environ["CHI2_MAX_Z"] = "4.0"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik_base = lk.LikelihoodClass(
            rc.BASEDIR,
            mean_flux="s",
            min_z=2.6,
            max_z=4.0,
            traindir=rc.TRAINDIR,
            data_corr=True,
            optimise_GP=True,
            sdss="dr14",
        )
        lik = rc._make_lik(lik_base, BOOST, max_z=4.0)
    res = rc.quadratic_chi2(lik, eps, forest)

    chi2 = res["chi2"]
    n_eff = res["n_eff"]
    reduced = chi2 / n_eff
    print("")
    print("=== paper sentence ===")
    print(f"  chi2          = {chi2:.1f}")
    print(f"  N_data        = {res['n_data']}")
    print(f"  N_boosted     = {res['n_boosted']}")
    print(f"  N_eff         = {n_eff}")
    print(f"  chi2/N_eff    = {reduced:.2f}")
    if (
        res["n_data"] != EXPECTED_NDATA
        or res["n_boosted"] != EXPECTED_NBOOST
        or n_eff != EXPECTED_NEFF
    ):
        print("  STOP: counts are not 280 / 32 / 248. Do not put this in the paper.")
        return 1
    print("")
    print(
        f"  Sec. IV: MAP gives $\\chi^2={chi2:.1f}$ with the boosted covariance. "
        f"Excluding the {res['n_boosted']} inflated bins leaves "
        f"$N_{{\\mathrm{{eff}}}}={n_eff}$ data points, so "
        f"$\\chi^2/N_{{\\mathrm{{eff}}}}={reduced:.2f}$."
    )
    print("  Not Cobaya chi2. Re-run after R-1 <= 0.02 before freezing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
