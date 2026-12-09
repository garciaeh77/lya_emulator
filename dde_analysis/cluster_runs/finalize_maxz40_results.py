#!/usr/bin/env python3
"""Final numbers and figures for the z=2.6-4.0 boosted DDE chain.

Run on Endeavour AFTER R-1 <= 0.01:

  source $HOME/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator
  python dde_analysis/cluster_runs/finalize_maxz40_results.py
  python dde_analysis/cluster_runs/finalize_maxz40_results.py --figures
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
from getdist.mcsamples import loadMCSamples

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

DDE = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_dde_epsilon_12",
    "dde_epsilon_endeavour_ddeeps_12c_minz26_maxz40_garza_boost",
)
LCDM = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_lcdm_epsilon0",
    "lcdm_epsilon0_endeavour_lcdm_12c_minz26",
)
OUTDIR = os.path.join(
    REPO, "dde_analysis", "results", "chains_dde_epsilon_12", "maxz40_final"
)
BURN = 0.3
TARGET = 0.01
AP_SCALE = 1.0e9
TABLE_PARAMS = [
    ("epsilon", "epsilon", 1.0),
    ("dtau0", "dtau0", 1.0),
    ("tau0", "tau0", 1.0),
    ("ns", "ns", 1.0),
    ("Ap", "Ap x 10^9", AP_SCALE),
    ("herei", "herei", 1.0),
    ("heref", "heref", 1.0),
    ("alphaq", "alphaq", 1.0),
    ("hub", "hub", 1.0),
    ("omegamh2", "omegamh2", 1.0),
    ("hireionz", "hireionz", 1.0),
    ("bhfeedback", "bhfeedback", 1.0),
    ("a_lls", "a_lls", 1.0),
    ("a_dla", "a_dla", 1.0),
    ("fSiIII", "fSiIII x 10^3", 1.0e3),
]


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


def fmt_68(med: float, lo: float, hi: float) -> str:
    up, dn = hi - med, med - lo
    if up <= 0 or dn <= 0:
        return f"{med:.4g}"
    rel = abs(up - dn) / max(0.5 * (up + dn), 1e-12)
    if rel < 0.12:
        sig = 0.5 * (up + dn)
        return f"{med:.4g} ± {sig:.4g}"
    return f"{med:.4g} +{up:.4g} -{dn:.4g}"


def stats(samples, name: str) -> dict:
    i = samples.index[name]
    return dict(
        med=float(samples.confidence(i, 0.5)),
        lo68=float(samples.confidence(i, 0.16)),
        hi68=float(samples.confidence(i, 0.84)),
        lo95=float(samples.confidence(i, 0.025)),
        hi95=float(samples.confidence(i, 0.975)),
        ul68=float(samples.confidence(i, 0.32, upper=True)),
        ul95=float(samples.confidence(i, 0.05, upper=True)),
    )


def map_chi2(named: dict) -> dict:
    os.environ["CHI2_MIN_Z"] = "2.6"
    os.environ["CHI2_MAX_Z"] = "4.0"
    from dde_analysis import reconcile_chi2 as rc
    from lyaemu import likelihood as lk
    import warnings

    forest = np.array([float(named[p]) for p in rc.PARAM_ORDER], dtype=float)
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
        lik = rc._make_lik(lik_base, rc.BOOST, max_z=4.0)
    return rc.quadratic_chi2(lik, float(named["epsilon"]), forest)


def write_report(text: str) -> str:
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, "final_numbers.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
        if not text.endswith("\n"):
            fh.write("\n")
    return path


def make_figures(ul68: float, ul95: float) -> None:
    fig3 = os.path.join(
        REPO,
        "dde_analysis",
        "results",
        "chains_dde_epsilon_12",
        "plot_dde_vs_lcdm_cosmo_triangle.py",
    )
    fig5 = os.path.join(
        REPO,
        "dde_analysis",
        "results",
        "chains_dde_epsilon_12",
        "plot_appendix_full_triangles.py",
    )
    fig4 = os.path.join(REPO, "dde_analysis", "plot_sn_model_p1d_signals_mcmc_band.py")
    out3 = os.path.join(OUTDIR, "fig3_eps_ns_Ap")
    out5 = os.path.join(OUTDIR, "fig5_full_triangle")
    cmds = [
        [
            sys.executable,
            fig3,
            "--skip-eps05",
            "--dde-root",
            DDE,
            "--out-stem",
            out3,
            "--no-backup",
        ],
        [
            sys.executable,
            fig4,
            "--eps-68",
            f"{ul68:.6f}",
            "--eps-95",
            f"{ul95:.6f}",
        ],
        [
            sys.executable,
            fig5,
            "--dde-only",
            "--dde-root",
            DDE,
            "--out-dde",
            out5,
        ],
    ]
    for cmd in cmds:
        print("RUN:", " ".join(cmd))
        subprocess.check_call(cmd, cwd=REPO)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--force", action="store_true", help="Run even if R-1 > 0.01")
    args = parser.parse_args()

    r = last_rminus1(DDE)
    lines = []
    def out(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    out("DDE chain: z = 2.6-4.0, Garza boost")
    out(f"prefix: {DDE}")
    out(f"R-1 = {r}" if r is not None else "R-1 = missing .progress")
    if r is None or (r > TARGET and not args.force):
        out(f"STOP: R-1 is not <= {TARGET}. Re-run with --force only for a preview.")
        write_report("\n".join(lines) + "\n")
        return 1
    out("GetDist burn-in = 30%")

    samples = loadMCSamples(DDE, settings={"ignore_rows": BURN})
    map_d = samples.getParamBestFitDict(best_sample=True, max_posterior=True)
    e = stats(samples, "epsilon")
    emap = float(map_d["epsilon"])
    out()
    out("=== epsilon ===")
    out(f"MAP          {emap:.3f}")
    out(f"68% UL       < {e['ul68']:.3f}")
    out(f"95% UL       < {e['ul95']:.3f}")
    out()
    out("=== 15-parameter MAP and 68% (DDE columns) ===")
    out(f"{'param':<16} {'MAP':>12} {'68%':>28}")
    for name, label, scale in TABLE_PARAMS:
        if name not in samples.index:
            continue
        b = stats(samples, name)
        mv = float(map_d[name]) * scale
        if name == "epsilon":
            ul = f"< {e['ul68']:.3f}"
            out(f"{label:<16} {mv:12.3f} {ul:>28}")
            continue
        med, lo, hi = b["med"] * scale, b["lo68"] * scale, b["hi68"] * scale
        out(f"{label:<16} {mv:12.4g} {fmt_68(med, lo, hi):>28}")

    ap = stats(samples, "Ap")
    out()
    out("=== A_P x 10^9 95% interval ===")
    med = ap["med"] * AP_SCALE
    lo = ap["lo95"] * AP_SCALE
    hi = ap["hi95"] * AP_SCALE
    out(f"95%  {med:.3f} +{hi-med:.3f} -{med-lo:.3f}   [{lo:.3f}, {hi:.3f}]")

    ie = samples.index["epsilon"]
    out()
    out("=== Pearson r ===")
    for other in ("ns", "Ap"):
        rxy = float(np.corrcoef(samples.samples[:, ie], samples.samples[:, samples.index[other]])[0, 1])
        out(f"r(epsilon, {other}) = {rxy:.3f}")

    named = {p: float(map_d[p]) for p in ["epsilon"] + [x[0] for x in TABLE_PARAMS if x[0] != "epsilon"]}
    out()
    out("=== DDE MAP quadratic chi2 (boosted C, z=2.6-4.0, include_emu=0) ===")
    chi = map_chi2(named)
    out(f"chi2 = {chi['chi2']:.1f}")
    out(
        f"N_data = {chi['n_data']}   N_boosted = {chi['n_boosted']}   "
        f"N_eff = {chi['n_eff']}"
    )
    out(f"chi2/N_eff = {chi['chi2']/chi['n_eff']:.2f}")

    path = write_report("\n".join(lines) + "\n")
    out()
    out(f"Wrote {path}")

    if args.figures:
        make_figures(e["ul68"], e["ul95"])
        out("Figures:")
        out(f"  Fig. 3  {os.path.join(OUTDIR, 'fig3_eps_ns_Ap.pdf')}")
        out("  Fig. 4  dde_analysis/results/fig5_union3/sn_model_p1d_deltaP_mcmc_band.pdf")
        out(f"  Fig. 5  {os.path.join(OUTDIR, 'fig5_full_triangle.pdf')}")
    else:
        out("Numbers only. Add --figures to remake Fig. 3, 4, and 5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
