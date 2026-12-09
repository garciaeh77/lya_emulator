#!/usr/bin/env python3
"""Quadratic MAP chi2: running z<=4.0 boosted DDE vs boosted LCDM.

The DDE job (7361364) is z=2.6-4.0. The boosted LCDM job (7307341) is
z=2.6-4.6. Both use GARZA_COV_BOOST=1000 and include_emu=0.

This is NOT a nested likelihood ratio for the paper: the two MAPs were
sampled on different redshift ranges. Use it as a diagnostic only.

Primary comparison: both MAP points on the DDE likelihood
(boosted C, z=2.6-4.0). Also prints the same points on z=2.6-4.6.

Run on Endeavour after copying this file:

  source $HOME/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator
  python dde_analysis/compare_map_chi2_maxz40_vs_lcdm_boost.py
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
LCDM_ROOT = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_lcdm_epsilon0",
    "lcdm_epsilon0_endeavour_lcdm_12c_minz26_maxz40_garza_boost",
)
LCDM_Z46_ROOT = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_lcdm_epsilon0",
    "lcdm_epsilon0_endeavour_lcdm_12c_minz26_garza_boost",
)
BURN = 0.3
BOOST = 1000.0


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


def map_point(root: str, with_epsilon: bool) -> tuple[float, np.ndarray, dict]:
    samples = loadMCSamples(root, settings={"ignore_rows": BURN})
    raw = samples.getParamBestFitDict(best_sample=True, max_posterior=True)
    eps = float(raw["epsilon"]) if with_epsilon and "epsilon" in raw else 0.0
    missing = [p for p in rc.PARAM_ORDER if p not in raw]
    if missing:
        raise RuntimeError(f"MAP missing {missing} in {root}")
    forest = np.array([float(raw[p]) for p in rc.PARAM_ORDER], dtype=float)
    named = {p: float(raw[p]) for p in rc.PARAM_ORDER}
    named["epsilon"] = eps
    return eps, forest, named


def make_lik(max_z: float):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik_base = lk.LikelihoodClass(
            rc.BASEDIR,
            mean_flux="s",
            min_z=2.6,
            max_z=max_z,
            traindir=rc.TRAINDIR,
            data_corr=True,
            optimise_GP=True,
            sdss="dr14",
        )
        lik = rc._make_lik(lik_base, BOOST, max_z=max_z)
    return lik


def report(title: str, max_z: float, res_lcdm: dict, res_dde: dict) -> None:
    dchi2 = res_lcdm["chi2"] - res_dde["chi2"]
    print("")
    print(title)
    print(
        f"  likelihood: min_z=2.6 max_z={max_z}  "
        f"garza_cov_boost={BOOST:g}  include_emu=0"
    )
    print(
        f"  N_data={res_dde['n_data']}  N_boosted={res_dde['n_boosted']}  "
        f"N_eff={res_dde['n_eff']}"
    )
    print(f"  chi2(LCDM-boost MAP, eps=0) = {res_lcdm['chi2']:.2f}")
    print(f"  chi2(DDE MAP)               = {res_dde['chi2']:.2f}")
    print(f"  Delta chi2 = chi2(LCDM) - chi2(DDE) = {dchi2:.2f}")
    print(f"  chi2_DDE / N_eff = {res_dde['chi2'] / res_dde['n_eff']:.3f}")


def main() -> int:
    print("Chains (GetDist 30% burn-in MAP, quadratic chi2, not Cobaya chi2)")
    r_dde = last_rminus1(DDE_ROOT)
    r_lcdm = last_rminus1(LCDM_ROOT)
    print(f"  DDE   {DDE_ROOT}")
    print(f"        R-1 = {r_dde}")
    print(f"  LCDM  {LCDM_ROOT}")
    print(f"        R-1 = {r_lcdm}")
    if not (
        os.path.isfile(LCDM_ROOT + ".1.txt") or os.path.isfile(LCDM_ROOT + ".txt")
    ):
        print(
            "  STOP: no z=2.6-4.0 boosted LCDM chain yet. "
            "The running lcdm_m26 job is z=2.6-4.6. Submit "
            "run_endeavour_lcdm_12c_minz26_maxz40_garza_boost.slurm"
        )
        if os.path.isfile(LCDM_Z46_ROOT + ".progress"):
            print(
                f"  (z<=4.6 LCDM-boost R-1 = {last_rminus1(LCDM_Z46_ROOT)}; "
                "do not use that MAP for this comparison)"
            )
        return 1
    if r_dde is None or r_dde > 0.02 or r_lcdm is None or r_lcdm > 0.02:
        print("  PRELIMINARY: at least one chain is not at R-1 <= 0.02.")
    print(
        "  Sampling ranges differ: DDE z<=4.0, LCDM-boost z<=4.6. "
        "Do not quote this as a nested MAP Delta chi2 in the paper."
    )

    eps_dde, forest_dde, named_dde = map_point(DDE_ROOT, with_epsilon=True)
    _eps_lcdm, forest_lcdm, named_lcdm = map_point(LCDM_ROOT, with_epsilon=False)
    print("")
    print(f"DDE MAP:  epsilon={eps_dde:.6f}  {rc._fmt_named(named_dde)}")
    print(f"LCDM MAP: epsilon=0  {rc._fmt_named(named_lcdm)}")

    print("\nBuilding z<=4.0 boosted likelihood (DDE data vector)...")
    lik40 = make_lik(4.0)
    res_lcdm_40 = rc.quadratic_chi2(lik40, 0.0, forest_lcdm)
    res_dde_40 = rc.quadratic_chi2(lik40, eps_dde, forest_dde)
    report(
        "PRIMARY  boosted C, z=2.6-4.0  (same data as the running DDE chain)",
        4.0,
        res_lcdm_40,
        res_dde_40,
    )

    print("\nBuilding z<=4.6 boosted likelihood (LCDM-boost data vector)...")
    lik46 = make_lik(4.6)
    res_lcdm_46 = rc.quadratic_chi2(lik46, 0.0, forest_lcdm)
    res_dde_46 = rc.quadratic_chi2(lik46, eps_dde, forest_dde)
    report(
        "CHECK  boosted C, z=2.6-4.6  (LCDM-boost sampling range; T=1 above z=4)",
        4.6,
        res_lcdm_46,
        res_dde_46,
    )

    print("")
    print("Sign: Delta chi2 > 0 means the DDE MAP fits the data better than")
    print("the boosted-LCDM MAP on that likelihood. Magnitude is not a nested")
    print("significance (different z cuts, extra parameter, MAP not ML).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
