#!/usr/bin/env python3
"""
Preflight for the z=2.6-4.0 boosted DDE rerun.

1. Initialise the likelihood and require 280 data points (8 x 35).
2. Evaluate boosted chi2 at the old DDE MAP; it should equal the
   old 11-bin chi2 minus the z>4 blocks at the same vector.
3. Frozen epsilon scan at the LCDM MAP over z<=4.0.

Does not need the new chain. Run on Endeavour before sbatch:

  source /home1/hgarciae/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator
  python dde_analysis/preflight_maxz40.py

Count-only (no emulator / no MAP):

  python dde_analysis/preflight_maxz40.py --count-only
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dde_analysis.boss_cov_garza_boost import GARZA_K_MIN
from dde_analysis import reconcile_chi2 as rc
from lyaemu import likelihood as lk

EXPECTED_Z = (4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.8, 2.6)
EXPECTED_NZ = 8
EXPECTED_NK = 35
EXPECTED_NDATA = 280
EXPECTED_NBOOST = 32
EXPECTED_NEFF = 248
HIGH_Z = (4.6, 4.4, 4.2)


def _count_vector(lik) -> dict:
    z = np.round(np.asarray(lik.zout, dtype=float), 1)
    n_z = int(z.size)
    n_k = int(np.size(lik.kf))
    k_boost = np.asarray(lik.kf) < (GARZA_K_MIN - 1e-12)
    n_boost = int(n_z * np.count_nonzero(k_boost))
    return {
        "z": z,
        "n_z": n_z,
        "n_k": n_k,
        "n_data": n_z * n_k,
        "n_boosted": n_boost,
        "n_eff": n_z * n_k - n_boost,
    }


def _print_counts(title: str, counts: dict) -> None:
    print(title)
    print(f"  zout     = {counts['z'].tolist()}")
    print(f"  N_z      = {counts['n_z']}")
    print(f"  n_k      = {counts['n_k']}")
    print(f"  N_data   = {counts['n_data']}")
    print(f"  N_boosted= {counts['n_boosted']}")
    print(f"  N_eff    = {counts['n_eff']}")


def _assert_maxz40(counts: dict) -> None:
    z = tuple(float(x) for x in counts["z"])
    if z != EXPECTED_Z:
        raise RuntimeError(f"Unexpected zout {z}; expected {EXPECTED_Z}")
    if counts["n_data"] != EXPECTED_NDATA:
        raise RuntimeError(f"N_data={counts['n_data']}, expected {EXPECTED_NDATA}")
    if counts["n_boosted"] != EXPECTED_NBOOST:
        raise RuntimeError(
            f"N_boosted={counts['n_boosted']}, expected {EXPECTED_NBOOST}"
        )
    if counts["n_eff"] != EXPECTED_NEFF:
        raise RuntimeError(f"N_eff={counts['n_eff']}, expected {EXPECTED_NEFF}")
    print("  counts match 8 x 35 = 280, N_eff = 248.")


def count_only() -> int:
    from dde_analysis.dde_likelihood import DDELikelihood

    print("=" * 72)
    print("Count-only: min_z=2.6, max_z=4.0, garza_cov_boost=1000")
    print("=" * 72)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik = DDELikelihood(
            rc.BASEDIR,
            mean_flux="s",
            min_z=2.6,
            max_z=4.0,
            traindir=rc.TRAINDIR,
            data_corr=True,
            optimise_GP=False,
            sdss="dr14",
            epsilon=0.0,
            garza_cov_boost=1000.0,
        )
    counts = _count_vector(lik)
    _print_counts("Boosted DDE likelihood", counts)
    _assert_maxz40(counts)
    return 0


def full() -> int:
    print("=" * 72)
    print("Preflight: z=2.6-4.0 vs old z=2.6-4.6 at the same MAP vectors")
    print("=" * 72)

    eps_dde, forest_dde, named_dde = rc._map_vector(rc.DDE_BOOST_ROOT, with_epsilon=True)
    _, forest_lcdm, named_lcdm = rc._map_vector(rc.LCDM_ROOT, with_epsilon=False)
    print("LCDM MAP: " + rc._fmt_named(named_lcdm))
    print("DDE  MAP: " + rc._fmt_named(named_dde))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik_base_old = lk.LikelihoodClass(
            rc.BASEDIR,
            mean_flux="s",
            min_z=2.6,
            max_z=4.6,
            traindir=rc.TRAINDIR,
            data_corr=True,
            optimise_GP=True,
            sdss="dr14",
        )
        lik_base_new = lk.LikelihoodClass(
            rc.BASEDIR,
            mean_flux="s",
            min_z=2.6,
            max_z=4.0,
            traindir=rc.TRAINDIR,
            data_corr=True,
            optimise_GP=True,
            sdss="dr14",
        )
        lik_old = rc._make_lik(lik_base_old, rc.BOOST, max_z=4.6)
        lik_new = rc._make_lik(lik_base_new, rc.BOOST, max_z=4.0)

    counts_old = _count_vector(lik_old)
    counts_new = _count_vector(lik_new)
    _print_counts("\nOld likelihood (z=2.6-4.6)", counts_old)
    _print_counts("New likelihood (z=2.6-4.0)", counts_new)
    _assert_maxz40(counts_new)

    res_dde_old = rc.quadratic_chi2(lik_old, eps_dde, forest_dde)
    res_dde_new = rc.quadratic_chi2(lik_new, eps_dde, forest_dde)
    high_z_chi2 = sum(
        chi2_z for z, chi2_z, *_ in res_dde_old["per_z"] if round(z, 1) in HIGH_Z
    )
    leftover = res_dde_old["chi2"] - high_z_chi2
    print("\n" + "=" * 72)
    print("Old DDE MAP on boosted C")
    print("=" * 72)
    rc._print_result("z=2.6-4.6 (old chain range)", rc.BOOST, res_dde_old)
    rc._print_result("z=2.6-4.0 (new range)", rc.BOOST, res_dde_new)
    print(f"  chi2 of z>4 blocks at this vector = {high_z_chi2:.2f}")
    print(f"  old chi2 minus z>4               = {leftover:.2f}")
    print(f"  new chi2                         = {res_dde_new['chi2']:.2f}")
    print(f"  difference (new - leftover)      = {res_dde_new['chi2'] - leftover:.4f}")
    if abs(res_dde_new["chi2"] - leftover) > 0.05:
        raise RuntimeError("New chi2 is not the old chi2 minus the z>4 blocks.")

    print("\n" + "=" * 72)
    print("Frozen scan at the LCDM MAP, boosted C, z=2.6-4.0")
    print("=" * 72)
    scan = {}
    for eps in rc.SCAN_EPSILONS:
        scan[eps] = rc.quadratic_chi2(lik_new, eps, forest_lcdm)
        dchi2 = scan[eps]["chi2"] - scan[0.0]["chi2"]
        print(
            f"  epsilon={eps:6.3f}  chi2={scan[eps]['chi2']:8.2f}  "
            f"Delta chi2={dchi2:+8.2f}  chi2/N_eff={scan[eps]['chi2']/EXPECTED_NEFF:.4f}"
        )

    print("\nTable values at epsilon = 0, 0.5, 1:")
    chi2_0 = scan[0.0]["chi2"]
    for eps in rc.TABLE_EPSILONS:
        dchi2 = scan[eps]["chi2"] - chi2_0
        print(
            f"    eps={eps:g}  chi2={scan[eps]['chi2']:.1f}  "
            f"dchi2={dchi2:.1f}  chi2/N_eff={scan[eps]['chi2']/EXPECTED_NEFF:.2f}  "
            f"(N_eff={EXPECTED_NEFF})"
        )

    print("\nPer-redshift chi2 at epsilon=1 and Delta chi2_z:")
    print(f"{'z':>6} {'chi2_e1':>10} {'dchi2_z':>10}")
    tot_e1 = tot_d = 0.0
    for i, (z, chi2_e0, n_k, n_boost, _) in enumerate(scan[0.0]["per_z"]):
        chi2_e1 = scan[1.0]["per_z"][i][1]
        dchi2_z = chi2_e1 - chi2_e0
        tot_e1 += chi2_e1
        tot_d += dchi2_z
        print(f"{z:6.1f} {chi2_e1:10.1f} {dchi2_z:10.1f}")
    print(f"{'Total':>6} {tot_e1:10.1f} {tot_d:10.1f}")

    out_scan = os.path.join(
        rc.OUTDIR, "reconcile_scan_lcdm_map_boosted_minz2p6_maxz4p0.txt"
    )
    rc._write_scan_table(
        out_scan,
        "# Frozen epsilon scan at the LCDM MAP, boosted C, include_emu=0, z=2.6-4.0",
        scan,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--count-only",
        action="store_true",
        help="Only initialise the likelihood and check N_data=280.",
    )
    args = parser.parse_args()
    if args.count_only:
        return count_only()
    return full()


if __name__ == "__main__":
    raise SystemExit(main())
