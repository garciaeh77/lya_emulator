#!/usr/bin/env python3
"""
Appendix Figure 5: full-parameter triangle for the covariance-boost DDE chain.

Paper names from Table tab:priors, with axis limits cropped around the
DDE contours so unused prior space is not shown.

Run on Endeavour:
  source /home1/hgarciae/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator/dde_analysis/results/chains_dde_epsilon_12
  python plot_appendix_full_triangles.py --dde-only
"""

from __future__ import annotations

import argparse
import os
import sys

from getdist.mcsamples import loadMCSamples

CHAIN_DDE = os.path.dirname(os.path.abspath(__file__))
CHAIN_LCDM = os.path.join(os.path.dirname(CHAIN_DDE), "chains_lcdm_epsilon0")
if CHAIN_DDE not in sys.path:
    sys.path.insert(0, CHAIN_DDE)

import plot_getdist_ddeeps_12c_minz26_standalone as gd

DDE_ROOT = os.path.join(CHAIN_DDE, "dde_epsilon_endeavour_ddeeps_12c_minz26_garza_boost")
LCDM_ROOT = os.path.join(CHAIN_LCDM, "lcdm_epsilon0_endeavour_lcdm_12c_minz26")
OUT_DDE = os.path.join(CHAIN_DDE, "appendix_garza_boost_full_triangle")
OUT_LCDM = os.path.join(CHAIN_DDE, "appendix_lcdm_eps0_full_triangle")
BURN_FRAC_DEFAULT = 0.3


def _load(root: str, burn_frac: float, label: str):
    samples = loadMCSamples(root, settings={"ignore_rows": burn_frac})
    gd._scale_ap(samples, gd.AP_SCALE)
    table = gd._resolve_table_params(gd._sampled_param_names(samples))
    gd._apply_labels(samples, table)
    gd._apply_emulator_ranges(
        samples, tight=False, extra_overrides=gd.FIGURE5_RANGE_OVERRIDES
    )
    samples.label = label
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burn-frac", type=float, default=BURN_FRAC_DEFAULT)
    parser.add_argument("--dpi", type=int, default=gd.TRIANGLE_DPI)
    parser.add_argument(
        "--dde-only",
        action="store_true",
        help="Regenerate only the paper Figure 5 DDE triangle",
    )
    parser.add_argument("--dde-root", default=DDE_ROOT, help="DDE chain prefix")
    parser.add_argument("--out-dde", default=OUT_DDE, help="Figure 5 output stem")
    args = parser.parse_args()

    jobs = [
        (_load(args.dde_root, args.burn_frac, "DDE boost"), args.out_dde, "Garza boost (epsilon free)"),
    ]
    if not args.dde_only:
        jobs.append(
            (_load(LCDM_ROOT, args.burn_frac, "LCDM eps=0"), OUT_LCDM, "LCDM (epsilon=0)")
        )

    for samples, out_stem, title in jobs:
        tri = [p for p in gd.TRIANGLE_PARAMS if p in samples.getParamNames().list()]
        gd.make_triangle(
            samples,
            dpi=args.dpi,
            formats=["pdf", "png"],
            tag="appendix",
            triangle_params=tri,
            out_stem=out_stem,
            add_map_markers=False,
            clear_sample_label=True,
            tight_ranges=False,
            range_overrides=gd.FIGURE5_RANGE_OVERRIDES,
        )
        print(f"Saved full triangle: {out_stem}.pdf ({title}, {len(tri)} params)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
