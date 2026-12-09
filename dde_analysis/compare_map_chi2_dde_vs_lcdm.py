#!/usr/bin/env python3
"""
Quadratic chi2 at the LCDM MAP vs the free-epsilon DDE MAP.

Evaluates the LCDM MAP and DDE MAP on both the boosted covariance and the
standard eBOSS covariance (z>=2.6, include_emu=0). If an unboosted DDE
chain is present, also compares that MAP to the LCDM MAP on standard C.

Run on Endeavour:
  source /home1/hgarciae/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator
  python dde_analysis/compare_map_chi2_dde_vs_lcdm.py
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
from getdist.mcsamples import loadMCSamples

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from lyaemu import likelihood as lk
from dde_analysis.dde_likelihood import DDELikelihood

BASEDIR = os.path.join(REPO, "dtau-48-48")
TRAINDIR = os.path.join(BASEDIR, "trained_mf")
DDE_BOOST_ROOT = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_dde_epsilon_12",
    "dde_epsilon_endeavour_ddeeps_12c_minz26_garza_boost",
)
DDE_STD_ROOT = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_dde_epsilon_12",
    "dde_epsilon_endeavour_ddeeps_12c_minz26",
)
LCDM_ROOT = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_lcdm_epsilon0",
    "lcdm_epsilon0_endeavour_lcdm_12c_minz26",
)
PARAM_ORDER = [
    "dtau0",
    "tau0",
    "ns",
    "Ap",
    "herei",
    "heref",
    "alphaq",
    "hub",
    "omegamh2",
    "hireionz",
    "bhfeedback",
    "a_lls",
    "a_dla",
    "fSiIII",
]
BURN_FRAC = 0.3
MIN_Z = 2.6
BOOST = 1000.0


def _map_vector(root: str, with_epsilon: bool) -> tuple[float, np.ndarray]:
    samples = loadMCSamples(root, settings={"ignore_rows": BURN_FRAC})
    raw = samples.getParamBestFitDict(best_sample=True, max_posterior=True)
    epsilon = float(raw["epsilon"]) if with_epsilon and "epsilon" in raw else 0.0
    missing = [p for p in PARAM_ORDER if p not in raw]
    if missing:
        raise RuntimeError(f"MAP missing {missing} in {root}")
    forest = np.array([float(raw[p]) for p in PARAM_ORDER], dtype=float)
    return epsilon, forest


def _make_lik(lik_base, boost: float | None):
    kwargs = dict(
        mean_flux="s",
        min_z=MIN_Z,
        max_z=4.6,
        traindir=TRAINDIR,
        data_corr=True,
        optimise_GP=False,
        sdss="dr14",
        epsilon=0.0,
    )
    if boost is not None:
        kwargs["garza_cov_boost"] = boost
    lik = DDELikelihood(BASEDIR, **kwargs)
    lik.gpemu = lik_base.gpemu
    return lik


def _eval(lik, epsilon: float, forest: np.ndarray) -> tuple[float, int]:
    lik.epsilon = float(epsilon)
    return _chi2(lik, forest)


def _report(label: str, boost, n_k: int, chi2_lcdm: float, chi2_dde: float) -> None:
    dchi2 = chi2_lcdm - chi2_dde
    boost_txt = "none (standard eBOSS C)" if boost is None else f"{boost:g}"
    print("")
    print(f"{label}")
    print(f"  min_z={MIN_Z}, garza_cov_boost={boost_txt}, include_emu=0, n_k={n_k}")
    print(f"  chi2(LCDM MAP) = {chi2_lcdm:.2f}")
    print(f"  chi2(DDE  MAP) = {chi2_dde:.2f}")
    print(f"  Delta chi2 = chi2(LCDM) - chi2(DDE) = {dchi2:.2f}")


def _chi2(lik, forest: np.ndarray) -> tuple[float, int]:
    okf, predicted, _std = lik.get_predicted(forest)
    data = lik.BOSS_flux_power.reshape(len(lik.zout), -1)
    chi2 = 0.0
    n_k = 0
    for bb in range(len(lik.zout)):
        idp = np.where(lik.kf >= okf[bb][0])[0]
        pred = np.array(predicted[bb], dtype=float, copy=True)
        if len(lik.data_params) != 0:
            pred = pred * lik.get_data_correction(okf[bb], forest, lik.zout[bb])
        diff = pred[idp] - data[bb][idp]
        bindx = int(np.min(idp))
        cov = lik.get_BOSS_error(bb)[bindx:, bindx:]
        icov = np.linalg.inv(cov)
        chi2 += float(np.dot(diff, np.dot(icov, diff)))
        n_k += int(np.size(idp))
    return chi2, n_k


def main() -> int:
    print("Loading MAP samples (30% burn-in)...")
    eps_dde_boost, forest_dde_boost = _map_vector(DDE_BOOST_ROOT, with_epsilon=True)
    eps_lcdm, forest_lcdm = _map_vector(LCDM_ROOT, with_epsilon=False)
    print(f"Boosted DDE MAP epsilon = {eps_dde_boost:.6f}")
    print(f"LCDM MAP epsilon        = {eps_lcdm:.6f} (fixed)")

    eps_dde_std = None
    forest_dde_std = None
    if os.path.isfile(DDE_STD_ROOT + ".1.txt") or os.path.isfile(DDE_STD_ROOT + ".txt"):
        eps_dde_std, forest_dde_std = _map_vector(DDE_STD_ROOT, with_epsilon=True)
        print(f"Unboosted DDE MAP epsilon = {eps_dde_std:.6f}")
    else:
        print("Unboosted DDE chain not found; skipping matched unboosted MAP pair.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik_base = lk.LikelihoodClass(
            BASEDIR,
            mean_flux="s",
            min_z=MIN_Z,
            max_z=4.6,
            traindir=TRAINDIR,
            data_corr=True,
            optimise_GP=True,
            sdss="dr14",
        )
        lik_boost = _make_lik(lik_base, BOOST)
        lik_std = _make_lik(lik_base, None)

    chi2_lcdm_b, n_k_b = _eval(lik_boost, eps_lcdm, forest_lcdm)
    chi2_dde_b, _ = _eval(lik_boost, eps_dde_boost, forest_dde_boost)
    _report(
        "Boosted C: LCDM MAP (unboosted chain) vs DDE MAP (boosted chain)",
        BOOST,
        n_k_b,
        chi2_lcdm_b,
        chi2_dde_b,
    )

    chi2_lcdm_s, n_k_s = _eval(lik_std, eps_lcdm, forest_lcdm)
    chi2_dde_s, _ = _eval(lik_std, eps_dde_boost, forest_dde_boost)
    _report(
        "Standard C: same two MAP points as above",
        None,
        n_k_s,
        chi2_lcdm_s,
        chi2_dde_s,
    )

    if forest_dde_std is not None:
        chi2_lcdm_m, n_k_m = _eval(lik_std, eps_lcdm, forest_lcdm)
        chi2_dde_m, _ = _eval(lik_std, eps_dde_std, forest_dde_std)
        _report(
            "Standard C: LCDM MAP vs unboosted DDE MAP (matched chains)",
            None,
            n_k_m,
            chi2_lcdm_m,
            chi2_dde_m,
        )

    print("")
    print(
        "If Delta chi2 shrinks or flips on standard C, the 7.5 was the "
        "covariance mismatch, not epsilon."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
