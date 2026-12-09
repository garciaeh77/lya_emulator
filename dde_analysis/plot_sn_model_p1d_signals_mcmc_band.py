#!/usr/bin/env python3
"""
SN-model P1D signals with MCMC epsilon credible bands (no median/upper lines).

Outputs NEW filenames (does not overwrite sn_model_p1d_signals*.pdf/png):
  - sn_model_p1d_deltaP_mcmc_band.{pdf,png}       absolute ΔP
  - sn_model_p1d_fractional_mcmc_band.{pdf,png}   100 × ΔP/P_LCDM [%]

Garza SN curves unchanged. MCMC constraint shown as one-sided
upper limits from ε=0:
  - light gray: 95% one-sided, 0 ≤ ε ≤ 0.576
  - darker gray: 68% one-sided, 0 ≤ ε ≤ 0.230
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from lyaemu import likelihood as lk
from lyaemu import lyman_data as ld
from dde_analysis.dde_likelihood import DDELikelihood
from dde_analysis.getdist_plot_style import (
    MPL_AXES_LABEL_SIZE,
    MPL_LEGEND_FONT_SIZE,
    apply_matplotlib_style,
    style_axis,
)

BASEDIR = os.path.join(REPO, "dtau-48-48")
TRAINDIR = os.path.join(BASEDIR, "trained_mf")
PARAMS_FILE = os.path.join(REPO, "dde_analysis", "results", "bestfit_from_chains.txt")
OUTDIR = os.path.join(REPO, "dde_analysis", "results", "fig5_union3")
DOCS_FIG = os.path.join(REPO, "dde_analysis", "docs", "figures")
PAPER_FIG = os.path.join(REPO, "dde_analysis", "paper", "figures")

FRAC_YLABEL = r"$\Delta P_F/P_{\Lambda\mathrm{CDM}}$ [%]"
ABS_YLABEL = (
    r"$\Delta P_F = P_{\mathrm{DDE}} - P_{\Lambda\mathrm{CDM}}$"
    + "\n"
    + r"[(km/s)$^{-1}$]"
)
ABS_YLABEL_FONTSIZE = 13
KMAX = 0.01
Z_PANELS = [2.8, 3.2, 3.6]
PCT_SCALE = 100.0

# One-sided upper limits from the z<=4.0 covariance-boost chain (GetDist).
MCMC_EPS_LO68 = 0.0
MCMC_EPS_HI68 = 0.230
MCMC_EPS_LO95 = 0.0
MCMC_EPS_HI95 = 0.576

SN_MODELS = [
    ("Pantheon+", 0.36, "#f4a582", "-"),
    ("DES Y5", 0.71, "#92c5de", "-"),
    ("Union3", 1.00, "#b2182b", "-"),
]

BAND_95_COLOR = "0.82"
BAND_68_COLOR = "0.55"
BAND_95_ALPHA = 0.45
BAND_68_ALPHA = 0.55


def _boss_k_grid():
    boss = ld.BOSSData()
    nz = len(boss.get_redshifts())
    nk = len(boss.get_kf())
    k_by_z = boss.kf.reshape(nz, nk)
    z_bins = np.sort(np.unique(boss.redshifts))
    return z_bins, k_by_z


def _k_for_z(z_bins, k_by_z, z):
    iz = int(np.argmin(np.abs(z_bins - z)))
    return k_by_z[iz]


def _predict_deltas(lik_lcdm, lik_dde, params_gp, params_full, z_bins, k_by_z):
    okf_l, pred_l, _ = lik_lcdm.get_predicted(params_gp)
    okf_d, pred_d, _ = lik_dde.get_predicted(params_gp)
    abs_deltas = {}
    frac_deltas = {}
    for bb, z in enumerate(lik_lcdm.zout):
        pred_l[bb] *= lik_lcdm.get_data_correction(okf_l[bb], params_full, z)
        pred_d[bb] *= lik_dde.get_data_correction(okf_d[bb], params_full, z)
        k_data = _k_for_z(z_bins, k_by_z, z)
        p_l = np.interp(k_data, okf_l[bb], pred_l[bb])
        p_d = np.interp(k_data, okf_d[bb], pred_d[bb])
        abs_deltas[z] = p_d - p_l
        frac_deltas[z] = (p_d - p_l) / p_l
    return abs_deltas, frac_deltas


def _get_dde_likelihood(lik_lcdm, epsilon):
    lik_dde = DDELikelihood(
        BASEDIR,
        mean_flux="s",
        min_z=2.6,
        max_z=4.6,
        traindir=TRAINDIR,
        data_corr=True,
        optimise_GP=False,
        sdss="dr14",
        epsilon=epsilon,
    )
    lik_dde.gpemu = lik_lcdm.gpemu
    return lik_dde


def _cache_epsilon(lik_lcdm, eps, cache, params_gp, params_full, z_bins, k_by_z):
    if eps not in cache:
        lik_dde = _get_dde_likelihood(lik_lcdm, eps)
        abs_d, frac_d = _predict_deltas(
            lik_lcdm, lik_dde, params_gp, params_full, z_bins, k_by_z
        )
        cache[eps] = (abs_d, frac_d)
    return cache[eps]


def _style_y_axis(ax, mode):
    if mode == "frac":
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
    else:
        ax.yaxis.set_major_locator(MultipleLocator(0.2))


def _style_k_axis(ax):
    ax.set_xlim(0.0008, KMAX)
    ax.set_xlabel(r"$k$ [s/km]")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    style_axis(ax)


def _draw_panel(
    ax, z, lik_lcdm, cache, params_gp, params_full, z_bins, k_by_z, mode, with_legend=False
):
    bb = int(np.argmin(np.abs(np.array(lik_lcdm.zout) - z)))
    z = float(lik_lcdm.zout[bb])
    k_data = _k_for_z(z_bins, k_by_z, z)
    mask = k_data <= KMAX
    k_plot = k_data[mask]

    for eps_lo, eps_hi, color, alpha in (
        (MCMC_EPS_LO95, MCMC_EPS_HI95, BAND_95_COLOR, BAND_95_ALPHA),
        (MCMC_EPS_LO68, MCMC_EPS_HI68, BAND_68_COLOR, BAND_68_ALPHA),
    ):
        abs_lo, frac_lo = _cache_epsilon(
            lik_lcdm, eps_lo, cache, params_gp, params_full, z_bins, k_by_z
        )
        abs_hi, frac_hi = _cache_epsilon(
            lik_lcdm, eps_hi, cache, params_gp, params_full, z_bins, k_by_z
        )
        if mode == "abs":
            y_lo = abs_lo[z][mask]
            y_hi = abs_hi[z][mask]
        else:
            y_lo = PCT_SCALE * frac_lo[z][mask]
            y_hi = PCT_SCALE * frac_hi[z][mask]
        ax.fill_between(k_plot, y_lo, y_hi, color=color, alpha=alpha, linewidth=0)

    for name, alpha, color, ls in SN_MODELS:
        abs_d, frac_d = _cache_epsilon(
            lik_lcdm, alpha, cache, params_gp, params_full, z_bins, k_by_z
        )
        y = abs_d[z][mask] if mode == "abs" else PCT_SCALE * frac_d[z][mask]
        ax.plot(
            k_plot,
            y,
            ls=ls,
            lw=1.8,
            color=color,
            label=name if with_legend else None,
        )

    ax.axhline(0.0, color="0.2", lw=0.8)
    ax.set_title(rf"$z={z:.1f}$", fontsize=MPL_AXES_LABEL_SIZE)
    _style_k_axis(ax)
    _style_y_axis(ax, mode)
    if with_legend:
        ax.legend(
            loc="upper right",
            frameon=True,
            framealpha=0.92,
            fontsize=MPL_LEGEND_FONT_SIZE - 2,
            handlelength=1.8,
            borderpad=0.35,
            labelspacing=0.25,
        )


def _make_figure(lik_lcdm, cache, params_gp, params_full, z_bins, k_by_z, mode):
    fig, axes = plt.subplots(1, len(Z_PANELS), figsize=(10.5, 3.6), sharey=True)
    if len(Z_PANELS) == 1:
        axes = [axes]
    for ax, z_tgt in zip(axes, Z_PANELS):
        _draw_panel(
            ax,
            z_tgt,
            lik_lcdm,
            cache,
            params_gp,
            params_full,
            z_bins,
            k_by_z,
            mode,
            with_legend=(z_tgt == Z_PANELS[-1]),
        )
    if mode == "abs":
        axes[0].set_ylabel(ABS_YLABEL, fontsize=ABS_YLABEL_FONTSIZE)
    else:
        axes[0].set_ylabel(FRAC_YLABEL, fontsize=MPL_AXES_LABEL_SIZE)
    if mode == "abs":
        yvals = []
        for z_tgt in Z_PANELS:
            bb = int(np.argmin(np.abs(np.array(lik_lcdm.zout) - z_tgt)))
            z = float(lik_lcdm.zout[bb])
            k_data = _k_for_z(z_bins, k_by_z, z)
            mask = k_data <= KMAX
            for eps in (MCMC_EPS_LO95, MCMC_EPS_HI95, 1.0):
                abs_d, _ = _cache_epsilon(
                    lik_lcdm, eps, cache, params_gp, params_full, z_bins, k_by_z
                )
                yvals.extend(abs_d[z][mask])
        ymax = np.ceil(max(yvals) * 5) / 5
        ymin = np.floor(min(yvals) * 5) / 5
        for ax in axes:
            ax.set_ylim(ymin, ymax)
    else:
        yvals = []
        for z_tgt in Z_PANELS:
            bb = int(np.argmin(np.abs(np.array(lik_lcdm.zout) - z_tgt)))
            z = float(lik_lcdm.zout[bb])
            k_data = _k_for_z(z_bins, k_by_z, z)
            mask = k_data <= KMAX
            for eps in (MCMC_EPS_LO95, MCMC_EPS_HI95, 1.0):
                _, frac_d = _cache_epsilon(
                    lik_lcdm, eps, cache, params_gp, params_full, z_bins, k_by_z
                )
                yvals.extend(PCT_SCALE * frac_d[z][mask])
        ymax = np.ceil(max(yvals) * 2) / 2
        ymin = np.floor(min(yvals) * 2) / 2
        for ax in axes:
            ax.set_ylim(ymin, ymax)
    fig.tight_layout()
    if mode == "abs":
        fig.subplots_adjust(left=0.13)
    return fig


CAPTION_FRAC = """
Fractional model shift in the BOSS one-dimensional flux power spectrum,
evaluated at the chain best-fit non-$\\epsilon$ parameters
($k\\leq 0.01\\,s\\,\\mathrm{km}^{-1}$, $z\\geq 2.6$).
Each solid curve shows
$100\\,(P_{\\mathrm{DDE}}-P_{\\Lambda\\mathrm{CDM}})/P_{\\Lambda\\mathrm{CDM}}$ [\\%]
for a Garza SN+DDE model mapped onto the Union3 $R(k,z)$ shape:
\\emph{orange} Pantheon+ ($\\epsilon\\approx 0.36$);
\\emph{blue} DES~Y5 ($\\epsilon\\approx 0.71$);
\\emph{red} Union3 ($\\epsilon=1$).
Dark and light grey bands show the one-sided MCMC upper limits
$0\\leq\\epsilon\\leq 0.230$ (68\\%) and $0\\leq\\epsilon\\leq 0.576$ (95\\%).
"""

CAPTION_ABS = """
Absolute model shift in the BOSS one-dimensional flux power spectrum,
$\\Delta P_F \\equiv P_{\\mathrm{DDE}}-P_{\\Lambda\\mathrm{CDM}}$
[(km/s)$^{-1}$], in the same setup as Fig.~\\ref{fig:sn_p1d_frac_band}.
Solid curves and grey bands follow the same SN+DDE model amplitudes and
MCMC $\\epsilon$ intervals as in the fractional panel.
"""


def main() -> int:
    global MCMC_EPS_HI68, MCMC_EPS_HI95
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eps-68", type=float, default=MCMC_EPS_HI68)
    parser.add_argument("--eps-95", type=float, default=MCMC_EPS_HI95)
    parser.add_argument(
        "--abs-only",
        action="store_true",
        help="Write only sn_model_p1d_deltaP_mcmc_band (paper Fig. 4)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="If set, write only here (do not overwrite paper/figures)",
    )
    args = parser.parse_args()
    MCMC_EPS_HI68 = float(args.eps_68)
    MCMC_EPS_HI95 = float(args.eps_95)

    apply_matplotlib_style()
    if args.out_dir:
        out_roots = [os.path.abspath(args.out_dir)]
        os.makedirs(out_roots[0], exist_ok=True)
        primary_out = out_roots[0]
    else:
        out_roots = [OUTDIR, DOCS_FIG, PAPER_FIG]
        for path in out_roots:
            os.makedirs(path, exist_ok=True)
        primary_out = OUTDIR

    params = np.loadtxt(PARAMS_FILE)
    params_gp = np.asarray(params).reshape(-1)[:11]
    params_full = np.asarray(params).reshape(-1)
    z_bins, k_by_z = _boss_k_grid()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik_lcdm = lk.LikelihoodClass(
            BASEDIR,
            mean_flux="s",
            min_z=2.6,
            max_z=4.6,
            traindir=TRAINDIR,
            data_corr=True,
            optimise_GP=True,
            sdss="dr14",
        )

    cache = {}
    outputs = [("abs", "sn_model_p1d_deltaP_mcmc_band")]
    if not args.abs_only:
        outputs.append(("frac", "sn_model_p1d_fractional_mcmc_band"))

    captions = {
        "sn_model_p1d_fractional_mcmc_band": CAPTION_FRAC,
        "sn_model_p1d_deltaP_mcmc_band": CAPTION_ABS,
    }

    for mode, stem in outputs:
        fig = _make_figure(
            lik_lcdm, cache, params_gp, params_full, z_bins, k_by_z, mode
        )
        for out_root in out_roots:
            fig.savefig(os.path.join(out_root, f"{stem}.pdf"), bbox_inches="tight")
            fig.savefig(
                os.path.join(out_root, f"{stem}.png"), bbox_inches="tight", dpi=180
            )
        plt.close(fig)
        print(f"Saved: {primary_out}/{stem}.pdf")
        print(f"Saved: {primary_out}/{stem}.png")
        cap_path = os.path.join(primary_out, f"{stem}_caption.tex")
        with open(cap_path, "w", encoding="utf-8") as f:
            f.write("\\caption{" + captions[stem].strip() + "}\n")
        print(f"Saved: {cap_path}")

    readme = os.path.join(primary_out, "FIG4_sn_model_p1d_mcmc_band_README.txt")
    with open(readme, "w", encoding="utf-8") as f:
        f.write(
            "Fig. 4 — MCMC one-sided epsilon bands, no median curve\n"
            "Absolute ΔP_F = P_DDE − P_LCDM  [units: (km/s)^{-1}]\n"
            f"Absolute ΔP: sn_model_p1d_deltaP_mcmc_band.pdf\n"
            f"MCMC 68% one-sided: 0 ≤ ε ≤ {MCMC_EPS_HI68}\n"
            f"MCMC 95% one-sided: 0 ≤ ε ≤ {MCMC_EPS_HI95}\n"
            "SN curves unchanged (Pantheon+ 0.36, DES Y5 0.71, Union3 1).\n"
        )
    print(f"Saved: {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
