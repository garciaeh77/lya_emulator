#!/usr/bin/env python3
"""
Single quadratic chi2 function for the paper numbers.

Paper definition (Eq. chi2, include_emu=0):
    chi2 = r^T C^{-1} r
with C either the standard eBOSS covariance or the Garza-boosted one.
Emulator covariance is never added.

Does items 1-5 of the number-reconciliation list:
  1. LCDM MAP at epsilon=0 on both covariances (N_data, include_emu)
     and the legacy scan vector that produced 534
  2. DDE MAP on the boosted covariance, plus boosted-bin count
  3. Frozen scan along the LCDM MAP line at extra epsilon values
  4. Gelman-Rubin R-1 from each chain .progress file
  5. include_emu and garza_cov_boost from each Cobaya YAML

Run on Endeavour:
  source /home1/hgarciae/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator
  python dde_analysis/reconcile_chi2.py
"""

from __future__ import annotations

import glob
import os
import sys
import warnings

import numpy as np
from getdist.mcsamples import loadMCSamples

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dde_analysis.boss_cov_garza_boost import GARZA_K_MIN
from dde_analysis.dde_likelihood import DDELikelihood
from lyaemu import likelihood as lk

BASEDIR = os.path.join(REPO, "dtau-48-48")
TRAINDIR = os.path.join(BASEDIR, "trained_mf")
OUTDIR = os.path.join(REPO, "dde_analysis", "results", "chains_dde_epsilon_12")

DDE_BOOST_ROOT = os.path.join(
    OUTDIR, "dde_epsilon_endeavour_ddeeps_12c_minz26_garza_boost"
)
DDE_STD_ROOT = os.path.join(OUTDIR, "dde_epsilon_endeavour_ddeeps_12c_minz26")
LCDM_ROOT = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_lcdm_epsilon0",
    "lcdm_epsilon0_endeavour_lcdm_12c_minz26",
)
LEGACY_NAMED = os.path.join(OUTDIR, "bestfit_from_chains_named.txt")
LEGACY_FLAT = os.path.join(REPO, "dde_analysis", "results", "bestfit_from_chains.txt")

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
MIN_Z = float(os.environ.get("CHI2_MIN_Z", "2.6"))
MAX_Z = float(os.environ.get("CHI2_MAX_Z", "4.6"))
BOOST = 1000.0
INCLUDE_EMU = 0
SCAN_EPSILONS = (0.0, 0.024, 0.1, 0.2, 0.5, 1.0)
TABLE_EPSILONS = (0.0, 0.5, 1.0)


def _chain_exists(root: str) -> bool:
    return os.path.isfile(root + ".1.txt") or os.path.isfile(root + ".txt")


def _map_vector(root: str, with_epsilon: bool) -> tuple[float, np.ndarray, dict]:
    samples = loadMCSamples(root, settings={"ignore_rows": BURN_FRAC})
    raw = samples.getParamBestFitDict(best_sample=True, max_posterior=True)
    epsilon = float(raw["epsilon"]) if with_epsilon and "epsilon" in raw else 0.0
    missing = [p for p in PARAM_ORDER if p not in raw]
    if missing:
        raise RuntimeError(f"MAP missing {missing} in {root}")
    forest = np.array([float(raw[p]) for p in PARAM_ORDER], dtype=float)
    named = {p: float(raw[p]) for p in PARAM_ORDER}
    named["epsilon"] = epsilon
    return epsilon, forest, named


def _load_legacy_forest() -> np.ndarray:
    if os.path.isfile(LEGACY_NAMED):
        vals = {}
        with open(LEGACY_NAMED, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                name, val = line.split()
                vals[name] = float(val)
        missing = [p for p in PARAM_ORDER if p not in vals]
        if missing:
            raise RuntimeError(f"Legacy named file missing {missing}")
        return np.array([vals[p] for p in PARAM_ORDER], dtype=float)
    return np.loadtxt(LEGACY_FLAT).reshape(-1)


def _write_named(path: str, named: dict, header: str) -> None:
    lines = [header]
    lines.append(f"epsilon {named['epsilon']:.8e}")
    for name in PARAM_ORDER:
        lines.append(f"{name} {named[name]:.8e}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _make_lik(lik_base, boost: float | None, max_z: float = MAX_Z):
    kwargs = dict(
        mean_flux="s",
        min_z=MIN_Z,
        max_z=max_z,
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
    n_z_lik = int(np.size(lik.zout))
    n_z_gp = int(lik_base.gpemu.nz)
    if n_z_lik != n_z_gp:
        raise RuntimeError(
            f"Cannot share GP: likelihood has {n_z_lik} z bins, "
            f"emulator has {n_z_gp}. Build a matching LikelihoodClass."
        )
    return lik


def quadratic_chi2(lik, epsilon: float, forest: np.ndarray) -> dict:
    """Paper chi2: r^T C^{-1} r, include_emu=0, per redshift block."""
    lik.epsilon = float(epsilon)
    okf, predicted, _std = lik.get_predicted(forest)
    data = lik.BOSS_flux_power.reshape(len(lik.zout), -1)
    k_boost = np.asarray(lik.kf) < (GARZA_K_MIN - 1e-12)
    chi2 = 0.0
    n_k = 0
    n_boosted = 0
    per_z = []
    for bb, z in enumerate(lik.zout):
        idp = np.where(lik.kf >= okf[bb][0])[0]
        pred = np.array(predicted[bb], dtype=float, copy=True)
        if len(lik.data_params) != 0:
            pred = pred * lik.get_data_correction(okf[bb], forest, lik.zout[bb])
        r = pred[idp] - data[bb][idp]
        bindx = int(np.min(idp))
        cov = np.array(lik.get_BOSS_error(bb)[bindx:, bindx:], dtype=float, copy=True)
        chi2_z = float(r @ np.linalg.solve(cov, r))
        n_z = int(np.size(idp))
        n_boost_z = int(np.count_nonzero(k_boost[idp]))
        chi2 += chi2_z
        n_k += n_z
        n_boosted += n_boost_z
        per_z.append((float(z), chi2_z, n_z, n_boost_z, chi2_z / n_z if n_z else float("nan")))
    return {
        "chi2": chi2,
        "n_data": n_k,
        "n_boosted": n_boosted,
        "n_eff": n_k - n_boosted,
        "include_emu": INCLUDE_EMU,
        "per_z": per_z,
    }


def _fmt_named(named: dict) -> str:
    bits = [f"epsilon={named['epsilon']:.6f}"]
    for key in ("alphaq", "ns", "Ap", "a_lls", "a_dla"):
        bits.append(f"{key}={named[key]:.6g}")
    return ", ".join(bits)


def _print_result(title: str, boost, res: dict) -> None:
    boost_txt = "none (standard eBOSS C)" if boost is None else f"{boost:g}"
    print(title)
    print(f"  garza_cov_boost={boost_txt}  include_emu={res['include_emu']}  "
          f"N_data={res['n_data']}  N_boosted={res['n_boosted']}  N_eff={res['n_eff']}")
    print(f"  chi2 = {res['chi2']:.2f}")
    if res["n_data"]:
        print(f"  chi2/N_data = {res['chi2'] / res['n_data']:.4f}")
    if res["n_eff"]:
        print(f"  chi2/N_eff  = {res['chi2'] / res['n_eff']:.4f}")


def _write_scan_table(path: str, header: str, scan: dict[float, dict]) -> None:
    lines = [header, f"# include_emu={INCLUDE_EMU}", "#"]
    z_ref = scan[SCAN_EPSILONS[0]]["per_z"]
    col_h = f"{'z':>6}"
    for eps in SCAN_EPSILONS:
        col_h += f" {'chi2_e' + f'{eps:g}'.replace('.', 'p'):>12}"
    col_h += f" {'n_k':>6} {'n_boost':>8}"
    lines.append(col_h)
    n_z = len(z_ref)
    tot = {eps: 0.0 for eps in SCAN_EPSILONS}
    n_k_tot = n_boost_tot = 0
    for i in range(n_z):
        z, _, n_k, n_boost, _ = z_ref[i]
        n_k_tot += n_k
        n_boost_tot += n_boost
        row = f"{z:6.1f}"
        for eps in SCAN_EPSILONS:
            chi2_z = scan[eps]["per_z"][i][1]
            tot[eps] += chi2_z
            row += f" {chi2_z:12.4f}"
        row += f" {n_k:6d} {n_boost:8d}"
        lines.append(row)
    row = f"{'Total':>6}"
    for eps in SCAN_EPSILONS:
        row += f" {tot[eps]:12.4f}"
    row += f" {n_k_tot:6d} {n_boost_tot:8d}"
    lines.append(row)
    lines.append("#")
    lines.append(f"{'eps':>8} {'chi2':>12} {'dchi2':>12} {'chi2/dof384':>12} {'chi2/N_data':>12}")
    chi2_0 = tot[0.0]
    dof = n_k_tot - 1
    for eps in SCAN_EPSILONS:
        dchi2 = tot[eps] - chi2_0
        lines.append(
            f"{eps:8.3f} {tot[eps]:12.4f} {dchi2:12.4f} "
            f"{tot[eps] / dof:12.4f} {tot[eps] / n_k_tot:12.4f}"
        )
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"Saved: {path}")


def _yaml_setting(path: str, key: str) -> str:
    if not os.path.isfile(path):
        return "FILE MISSING"
    val = "NOT SET"
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith(key + ":") or stripped.startswith(key + " :"):
                val = stripped.split(":", 1)[1].strip()
    return val


def _progress_rminus1(root: str) -> str:
    path = root + ".progress"
    if not os.path.isfile(path):
        return "NO .progress"
    last = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            last = line
    if last is None:
        return "EMPTY"
    parts = last.split()
    # Cobaya: N timestamp acceptance_rate Rminus1 Rminus1_cl
    if len(parts) >= 4:
        return parts[3]
    return last


def print_chain_settings() -> None:
    print("=" * 72)
    print("4-5. Chain YAML and Gelman-Rubin")
    print("=" * 72)
    jobs = [
        ("LCDM minz26 (paper reference)", LCDM_ROOT),
        ("DDE boost (primary)", DDE_BOOST_ROOT),
        ("DDE unboosted", DDE_STD_ROOT),
    ]
    for label, root in jobs:
        yaml_path = root + ".updated.yaml"
        if not os.path.isfile(yaml_path):
            yaml_path = root + ".input.yaml"
        print(f"\n{label}")
        print(f"  prefix: {root}")
        print(f"  yaml: {yaml_path}")
        print(f"  include_emu:      {_yaml_setting(yaml_path, 'include_emu')}")
        print(f"  garza_cov_boost:  {_yaml_setting(yaml_path, 'garza_cov_boost')}")
        print(f"  min_z:            {_yaml_setting(yaml_path, 'min_z')}")
        print(f"  max_z:            {_yaml_setting(yaml_path, 'max_z')}")
        print(f"  R-1 (.progress):  {_progress_rminus1(root)}")
        checkpoint = glob.glob(root + ".progress")
        _ = checkpoint


def main() -> int:
    print_chain_settings()

    print("\n" + "=" * 72)
    print("Loading MAP samples (30% burn-in)...")
    print("=" * 72)
    eps_dde, forest_dde, named_dde = _map_vector(DDE_BOOST_ROOT, with_epsilon=True)
    eps_lcdm, forest_lcdm, named_lcdm = _map_vector(LCDM_ROOT, with_epsilon=False)
    forest_legacy = _load_legacy_forest()
    named_legacy = {"epsilon": 0.0}
    named_legacy.update({p: float(v) for p, v in zip(PARAM_ORDER, forest_legacy)})

    print("LCDM MAP:        " + _fmt_named(named_lcdm))
    print("DDE  MAP:        " + _fmt_named(named_dde))
    print("Legacy scan vec: " + _fmt_named(named_legacy))
    print("The 534 number used the legacy vector (alphaq ~ 1.50), not the LCDM MAP.")

    _write_named(
        os.path.join(OUTDIR, "lcdm_map_named.txt"),
        named_lcdm,
        "# LCDM MAP (unboosted chain, 30% burn-in)",
    )
    _write_named(
        os.path.join(OUTDIR, "dde_boost_map_named.txt"),
        named_dde,
        "# DDE MAP (boosted chain, 30% burn-in)",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik_base = lk.LikelihoodClass(
            BASEDIR,
            mean_flux="s",
            min_z=MIN_Z,
            max_z=MAX_Z,
            traindir=TRAINDIR,
            data_corr=True,
            optimise_GP=True,
            sdss="dr14",
        )
        lik_boost = _make_lik(lik_base, BOOST)
        lik_std = _make_lik(lik_base, None)

    print(f"Likelihood redshift cut: min_z={MIN_Z:g}, max_z={MAX_Z:g}")
    print(f"Boosted-C redshift slices: {list(np.round(lik_boost.zout, 1))}")
    n_z = len(lik_boost.zout)
    n_k = int(np.size(lik_boost.kf))
    print(f"N_z={n_z}, n_k={n_k}, N_data={n_z * n_k}")

    print("\n" + "=" * 72)
    print("1. Same function, LCDM MAP, epsilon=0, both covariances")
    print("=" * 72)
    res_lcdm_b = quadratic_chi2(lik_boost, 0.0, forest_lcdm)
    res_lcdm_s = quadratic_chi2(lik_std, 0.0, forest_lcdm)
    _print_result("Boosted C, LCDM MAP, epsilon=0", BOOST, res_lcdm_b)
    _print_result("Standard C, LCDM MAP, epsilon=0", None, res_lcdm_s)

    res_legacy_b = quadratic_chi2(lik_boost, 0.0, forest_legacy)
    print("")
    _print_result(
        "DIAGNOSIS: Boosted C, LEGACY scan vector, epsilon=0 (this is the 534 point)",
        BOOST,
        res_legacy_b,
    )
    print("  If this is ~534, the scan was the old alphaq=1.50 vector, not the LCDM MAP.")
    print("  If this is ~396, the 534 came from adding emulator covariance.")

    print("\n" + "=" * 72)
    print("2. DDE MAP on boosted C (Vera reduced-chi2 request)")
    print("=" * 72)
    res_dde = quadratic_chi2(lik_boost, eps_dde, forest_dde)
    _print_result("Boosted C, DDE MAP", BOOST, res_dde)
    n_z = len(res_dde["per_z"])
    print(f"  redshift slices = {n_z}")
    print(f"  expected boosted bins if 4 x {n_z} = {4 * n_z}")
    dof_eff = res_dde["n_eff"]
    print(f"  proposed Sec. IV: chi2={res_dde['chi2']:.1f},  "
          f"dof=N_eff={dof_eff},  chi2/dof={res_dde['chi2'] / dof_eff:.3f}")
    n_free = 15
    dof_params = dof_eff - n_free
    if dof_params > 0:
        print(f"  alternative dof=N_eff-15={dof_params},  "
              f"chi2/dof={res_dde['chi2'] / dof_params:.3f}")

    print("\n" + "=" * 72)
    print("3. Frozen scan along the LCDM MAP line, boosted C")
    print("=" * 72)
    scan = {}
    for eps in SCAN_EPSILONS:
        scan[eps] = quadratic_chi2(lik_boost, eps, forest_lcdm)
        dchi2 = scan[eps]["chi2"] - scan[0.0]["chi2"]
        print(f"  epsilon={eps:6.3f}  chi2={scan[eps]['chi2']:8.2f}  "
              f"Delta chi2={dchi2:+8.2f}")
    chi2s = [scan[eps]["chi2"] for eps in SCAN_EPSILONS]
    print(f"  lowest chi2 in this scan is at epsilon={SCAN_EPSILONS[int(np.argmin(chi2s))]:g}")
    print("  Table IV / abstract numbers should be taken from epsilon = 0, 0.5, 1:")
    chi2_0 = scan[0.0]["chi2"]
    dof = scan[0.0]["n_data"] - 1
    for eps in TABLE_EPSILONS:
        dchi2 = scan[eps]["chi2"] - chi2_0
        print(f"    eps={eps:g}  chi2={scan[eps]['chi2']:.1f}  "
              f"dchi2={dchi2:.1f}  chi2/dof={scan[eps]['chi2'] / dof:.2f}  (dof={dof})")

    ztag = f"minz{MIN_Z:g}_maxz{MAX_Z:g}".replace(".", "p")
    out_scan = os.path.join(OUTDIR, f"reconcile_scan_lcdm_map_boosted_{ztag}.txt")
    _write_scan_table(
        out_scan,
        "# Frozen epsilon scan at the LCDM MAP, boosted C, include_emu=0",
        scan,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
