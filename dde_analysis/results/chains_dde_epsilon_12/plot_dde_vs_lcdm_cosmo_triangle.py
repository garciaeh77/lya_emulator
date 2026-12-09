#!/usr/bin/env python3
"""
PRD Fig. 4 — overlay DDE (Garza boost) vs LCDM (epsilon=0) vs fixed epsilon=0.5.

Parameters: epsilon, ns, Ap  (no h).
No MAP lines. By default, the colour key is only in the paper caption; pass
--labeled to create a separate version with an in-plot legend.

Run on Endeavour:
  cd .../chains_dde_epsilon_12
  python plot_dde_vs_lcdm_cosmo_triangle.py

If the epsilon=0.5 chain is not finished yet, use --skip-eps05 for a 2-chain plot.
"""

from __future__ import annotations

import argparse
import os
import sys

from getdist.mcsamples import loadMCSamples

CHAIN_DDE = os.path.dirname(os.path.abspath(__file__))
CHAIN_LCDM = os.path.join(
    os.path.dirname(CHAIN_DDE), "chains_lcdm_epsilon0"
)
if CHAIN_DDE not in sys.path:
    sys.path.insert(0, CHAIN_DDE)

import plot_getdist_ddeeps_12c_minz26_standalone as gd

DDE_ROOT = os.path.join(CHAIN_DDE, "dde_epsilon_endeavour_ddeeps_12c_minz26_garza_boost")
LCDM_ROOT = os.path.join(CHAIN_LCDM, "lcdm_epsilon0_endeavour_lcdm_12c_minz26")
EPS05_ROOT = os.path.join(
    CHAIN_DDE, "dde_epsilon05_endeavour_ddeeps_12c_minz26_garza_boost_eps05"
)
OUT_STEM = os.path.join(CHAIN_DDE, "dde_boost_vs_lcdm_cosmo_triangle")

COSMO_PARAMS = ["epsilon", "ns", "Ap"]
BURN_FRAC_DEFAULT = 0.3

# Caption order: red = free DDE, blue = LCDM, orange = fixed epsilon=0.5
CHAIN_COLORS = ("#b2182b", "#2166ac", "#ef8a62")
# Same SNe colors and amplitudes as Fig. 4 (plot_sn_model_p1d_signals_mcmc_band.py).
SN_MARKERS = (
    ("Pantheon+", 0.36, "#f4a582"),
    ("DES Y5", 0.71, "#92c5de"),
    ("Union3", 1.00, "#b2182b"),
)


def _load_chain(root: str, burn_frac: float, color: str):
    samples = loadMCSamples(root, settings={"ignore_rows": burn_frac})
    gd._scale_ap(samples, gd.AP_SCALE)
    names = gd._sampled_param_names(samples)
    table = gd._resolve_table_params(names)
    gd._apply_labels(samples, table)
    gd._apply_emulator_ranges(samples, tight=True)
    samples.label = ""
    if hasattr(samples, "settings"):
        if hasattr(samples.settings, "color"):
            samples.settings.color = color
        if hasattr(samples.settings, "colors"):
            samples.settings.colors = [color]
    return samples


def _chain_exists(root: str) -> bool:
    for suffix in (".1.txt", ".txt"):
        if os.path.isfile(root + suffix):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burn-frac", type=float, default=BURN_FRAC_DEFAULT)
    parser.add_argument("--dpi", type=int, default=gd.TRIANGLE_DPI)
    parser.add_argument(
        "--skip-eps05",
        action="store_true",
        help="Plot only free-DDE and LCDM chains (2-chain fallback)",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not copy existing PDF/PNG to *_old.* before overwriting",
    )
    parser.add_argument(
        "--labeled",
        action="store_true",
        help="Add chain labels and save to a separate *_labeled file",
    )
    parser.add_argument(
        "--dde-root",
        default=DDE_ROOT,
        help="Free-epsilon DDE chain prefix",
    )
    parser.add_argument(
        "--out-stem",
        default=None,
        help="Optional output path without an extension",
    )
    parser.add_argument(
        "--sn-markers",
        action="store_true",
        default=True,
        help="Vertical lines on the epsilon 1D plot at Pantheon+/DES Y5/Union3",
    )
    parser.add_argument(
        "--no-sn-markers",
        dest="sn_markers",
        action="store_false",
    )
    args = parser.parse_args()

    chain_specs: list[tuple[str, str, str]] = [
        ("free DDE", args.dde_root, CHAIN_COLORS[0]),
        ("LCDM (epsilon=0)", LCDM_ROOT, CHAIN_COLORS[1]),
    ]
    if not args.skip_eps05:
        if _chain_exists(EPS05_ROOT):
            chain_specs.append(("epsilon=0.5 fixed", EPS05_ROOT, CHAIN_COLORS[2]))
        else:
            print(
                f"WARNING: epsilon=0.5 chain not found at {EPS05_ROOT}; "
                "plotting 2-chain overlay. Re-run without --skip-eps05 once the chain exists."
            )

    chains = [_load_chain(root, args.burn_frac, color) for _, root, color in chain_specs]

    plot_params = [p for p in COSMO_PARAMS if p in chains[0].getParamNames().list()]
    for chain in chains[1:]:
        plot_params = [
            p
            for p in plot_params
            if p == "epsilon" or p in chain.getParamNames().list()
        ]
    missing = [p for p in COSMO_PARAMS if p not in plot_params]
    if missing:
        raise RuntimeError(f"Parameters missing from one or more chains: {missing}")

    import getdist.plots as gdplt

    g = gdplt.get_subplot_plotter() if hasattr(gdplt, "get_subplot_plotter") else gdplt.getSubplotPlotter()
    gd.configure_prd_cosmo_triangle_plotter(g, len(plot_params))
    legend_fontsize = 27
    if hasattr(g.settings, "legend_fontsize"):
        g.settings.legend_fontsize = legend_fontsize
    if hasattr(g.settings, "tight_gap_fraction"):
        g.settings.tight_gap_fraction = 0.0

    legend_labels = [
        r"Free-$\epsilon$ chain",
        r"$\Lambda$CDM chain ($\epsilon=0$)",
    ]
    if len(chains) == 3:
        legend_labels.append(r"Fixed-$\epsilon$ chain ($\epsilon=0.5$)")

    param_limits = gd.emulator_param_limits(chains[0], tight=True)
    plot_kwargs = dict(
        filled=True,
        param_limits=param_limits,
        contour_colors=list(CHAIN_COLORS[: len(chains)]),
    )
    if args.labeled:
        g.triangle_plot(
            chains,
            plot_params,
            legend_labels=legend_labels,
            **plot_kwargs,
        )
        if hasattr(gd, "enlarge_triangle_legends"):
            gd.enlarge_triangle_legends(g, fontsize=legend_fontsize)
    else:
        g.triangle_plot(chains, plot_params, **plot_kwargs)
        gd.strip_triangle_legends(g)
    if hasattr(gd, "apply_hard_param_limits"):
        gd.apply_hard_param_limits(g, plot_params, param_limits)

    if args.sn_markers and "epsilon" in plot_params:
        ie = plot_params.index("epsilon")
        ax1d = g.subplots[ie, ie]
        if ax1d is None:
            print("WARNING: no epsilon 1D axis; SN markers not drawn")
        else:
            for name, eps, color in SN_MARKERS:
                ax1d.axvline(
                    eps, color=color, ls="-", lw=2.6, zorder=10, clip_on=False
                )
                print(f"  SN marker {name}: epsilon={eps:g}  {color}")
            for irow in range(len(plot_params)):
                ax2d = g.subplots[irow, ie]
                if ax2d is None or ax2d is ax1d:
                    continue
                for _name, eps, color in SN_MARKERS:
                    ax2d.axvline(
                        eps, color=color, ls="-", lw=2.0, zorder=10, alpha=0.9
                    )

    out_stem = args.out_stem
    if out_stem is None:
        out_stem = OUT_STEM + ("_labeled" if args.labeled else "")

    saved = gd.export_triangle_formats(
        g,
        out_stem,
        formats=("pdf", "png"),
        dpi=args.dpi,
        backup=not args.no_backup,
    )
    for path in saved:
        print(f"Saved: {path}")
    print(f"Chains ({len(chains)}): {', '.join(name for name, _, _ in chain_specs)}")
    print(f"Triangle parameters ({len(plot_params)}): {', '.join(plot_params)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
