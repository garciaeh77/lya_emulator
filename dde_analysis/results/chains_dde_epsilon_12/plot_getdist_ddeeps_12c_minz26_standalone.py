#!/usr/bin/env python3
"""
Self-contained getdist triangle + tables for DDE min_z=2.6 chain.

Works on partial / not-yet-converged chains: uses every MPI rank file present
(dde_epsilon_endeavour_ddeeps_12c_minz26.1.txt, .2.txt, ...). The .covmat and
.progress files are NOT used for plotting (covmat is for Cobaya proposals only).

Paste into:
  /home1/hgarciae/lya_emulator/dde_analysis/results/chains_dde_epsilon_12/

Also copy (if not already on cluster):
  dde_analysis/getdist_plot_style.py

Run:
  source /home1/hgarciae/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator/dde_analysis/results/chains_dde_epsilon_12
  python plot_getdist_ddeeps_12c_minz26_standalone.py

Preview on a short chain (less burn-in):
  python plot_getdist_ddeeps_12c_minz26_standalone.py --burn-frac 0.1 --tag preview

Outputs (default --tag converged):
  dde_epsilon_endeavour_ddeeps_12c_minz26_converged_getdist_triangle.png  (400 dpi)
  dde_epsilon_endeavour_ddeeps_12c_minz26_converged_getdist_triangle.pdf
  dde_epsilon_endeavour_ddeeps_12c_minz26_converged_getdist_table.txt   (15 params incl. nuisances)
  dde_epsilon_endeavour_ddeeps_12c_minz26_converged_getdist_table.tex
  dde_epsilon_endmv ACT_dr6_likelihood_v1.2.tgz
.1 ACT_dr6_likelihood_v1.2.tgz
bash: syntax error near unexpected token `[hgarciae@discovery2'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ mv: cannot stat 'ACT_dr6_likelihood_v1.2.tgz.1': No such file or directory
bash: mv:: command not found
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ (cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ 
bash: syntax error near unexpected token `[hgarciae@discovery2'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ (cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ # extract
bash: syntax error near unexpected token `[hgarciae@discovery2'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ (cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ tar -xzf ACT_dr6_likelihood_v1
.2.tgz
bash: syntax error near unexpected token `[hgarciae@discovery2'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ tar (child): ACT_dr6_likelihood_v1.2.tgz: Cannot open: No such file or directory
bash: syntax error near unexpected token `child'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ tar (child): Error is not recoverable: exiting now
bash: syntax error near unexpected token `child'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ tar: Child returned status 2
bash: tar:: command not found
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ tar: Error is not recoverable: exiting now
bash: tar:: command not found
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ (cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ 
bash: syntax error near unexpected token `[hgarciae@discovery2'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ (cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ # check data is there
bash: syntax error near unexpected token `[hgarciae@discovery2'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ (cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ ls -la v1.2/
bash: syntax error near unexpected token `[hgarciae@discovery2'
(cobaya-lrt) [hgarciae@discovery2 act_dr6_lenslike]$ ls: cannot access 'v1.2/': No such file or directory
bash: ls:: command not foundeavour_ddeeps_12c_minz26_converged_getdist_map.txt
  dde_epsilon_endeavour_ddeeps_12c_minz26_converged_getdist_mean.txt
  dde_epsilon_endeavour_ddeeps_12c_minz26_converged_getdist_summary.txt
  dde_epsilon_endeavour_ddeeps_12c_minz26_converged_getdist_epsilon.txt
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import getdist.plots as gdplt
from getdist.mcsamples import loadMCSamples

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

try:
    from dde_analysis.getdist_plot_style import (
        TRIANGLE_DPI,
        configure_prd_cosmo_triangle_plotter,
        configure_triangle_plotter,
        export_triangle_formats,
        strip_triangle_legends,
        enlarge_triangle_legends,
        apply_hard_param_limits,
        backup_figure_outputs,
    )
except ImportError:
    # Cluster copy of getdist_plot_style.py may lag — minimal inline export helper.
    from dde_analysis.getdist_plot_style import TRIANGLE_DPI, configure_triangle_plotter

    def configure_prd_cosmo_triangle_plotter(g, n_params: int = 4) -> None:
        configure_triangle_plotter(g, n_params)

    def strip_triangle_legends(g) -> None:
        fig = getattr(g, "fig", None)
        if fig is None:
            return
        for leg in list(fig.legends):
            leg.remove()

    def apply_hard_param_limits(g, plot_params, limits) -> None:
        subplots = getattr(g, "subplots", None)
        if subplots is None:
            return
        for i, yname in enumerate(plot_params):
            for j, xname in enumerate(plot_params):
                ax = subplots[i, j]
                if ax is None:
                    continue
                ax.margins(0)
                if xname in limits:
                    ax.set_xlim(float(limits[xname][0]), float(limits[xname][1]))
                    ax.set_autoscalex_on(False)
                if i != j and yname in limits:
                    ax.set_ylim(float(limits[yname][0]), float(limits[yname][1]))
                    ax.set_autoscaley_on(False)

    def enlarge_triangle_legends(g, fontsize: float = 22) -> None:
        fig = getattr(g, "fig", None)
        if fig is None:
            return
        legends = list(getattr(fig, "legends", []))
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is not None:
                legends.append(leg)
        for leg in legends:
            for text in leg.get_texts():
                text.set_fontsize(fontsize)

    def backup_figure_outputs(out_stem, formats=("pdf", "png")) -> None:
        import shutil

        for fmt in formats:
            fmt = str(fmt).lower().lstrip(".")
            src = f"{out_stem}.{fmt}"
            if os.path.isfile(src):
                dst = f"{out_stem}_old.{fmt}"
                shutil.copy2(src, dst)
                print(f"Backed up: {src} -> {dst}")

    def export_triangle_formats(g, out_stem, formats=("png", "pdf"), dpi=None, backup=False):
        if backup:
            backup_figure_outputs(out_stem, formats=formats)
        dpi = TRIANGLE_DPI if dpi is None else dpi
        saved = []
        if hasattr(g, "export"):
            for fmt in formats:
                fmt = str(fmt).lower().lstrip(".")
                path = f"{out_stem}.{fmt}"
                g.export(path, dpi=dpi)
                saved.append(path)
            return saved
        import matplotlib.pyplot as plt

        for fmt in formats:
            fmt = str(fmt).lower().lstrip(".")
            path = f"{out_stem}.{fmt}"
            plt.savefig(path, dpi=dpi, bbox_inches="tight", format=fmt)
            saved.append(path)
        plt.close()
        return saved

    print(
        "NOTE: sync dde_analysis/getdist_plot_style.py from your Mac for latest "
        "fonts/PDF export (bash dde_analysis/sync_plot_scripts_to_endeavour.sh)",
        file=sys.stderr,
    )

CHAIN_DIR = os.path.dirname(os.path.abspath(__file__))
PREFIX = "dde_epsilon_endeavour_ddeeps_12c_minz26"
OUTPUT_PREFIX = PREFIX  # updated in main() from --chain-root basename
CHAIN_ROOT = os.path.join(CHAIN_DIR, PREFIX)
EXPECTED_MPI = 12

AP_SCALE = 1e9

# Paper Table tab:priors flat bounds. Figure 5 axes use these names and limits.
EMULATOR_RANGES = {
    "epsilon": (0.0, 2.0),
    "dtau0": (-0.4, 0.25),
    "tau0": (0.75, 1.25),
    "ns": (0.80, 1.05),
    "Ap": (1.2, 2.6),  # after AP_SCALE
    "herei": (3.5, 4.1),
    "heref": (2.6, 3.2),
    "alphaq": (1.3, 3.0),
    "hub": (0.65, 0.75),
    "omegamh2": (0.140, 0.146),
    "hireionz": (6.5, 8.0),
    "bhfeedback": (0.03, 0.07),
    "a_lls": (-1.0, 1.0),
    "a_dla": (-0.3, 0.3),
    "fSiIII": (-0.03, 0.03),
}

# Tighter display window for the cosmological triangle (still inside the priors).
PLOT_RANGE_OVERRIDES = {
    "epsilon": (0.0, 1.02),
    "ns": (0.905, 1.05),
    "Ap": (1.2, 2.0),
}

# Figure 5: crop empty prior space around the DDE contours.
FIGURE5_RANGE_OVERRIDES = {
    "dtau0": (-0.15, 0.25),
    "tau0": (1.00, 1.15),
    "ns": (0.90, 1.05),
    "Ap": (1.2, 1.9),
    "herei": (3.75, 4.1),
    "heref": (2.6, 2.95),
    "alphaq": (2.3, 3.0),
    "a_lls": (0.0, 0.55),
    "a_dla": (-0.25, 0.20),
    "fSiIII": (0.0065, 0.013),
}

EMULATOR_PARAMS = [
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
]

# Lya forest nuisance parameters (data_corr=True in lyaemu likelihood).
NUISANCE_PARAMS = [
    "a_lls",   # DLA/LLS correction (alpha_lls)
    "a_dla",   # DLA correction (alpha_dla)
    "fSiIII",  # SiIII metal contamination
]

TRIANGLE_PARAMS = ["epsilon"] + EMULATOR_PARAMS + NUISANCE_PARAMS
TABLE_PARAMS = TRIANGLE_PARAMS  # same order in all tables (incl. a_lls, a_dla, fSiIII)

DEFAULT_OUTPUT_TAG = "converged"

# GetDist labels, matching Table tab:priors (no $...$).
LATEX_LABELS = {
    "epsilon": r"\epsilon",
    "dtau0": r"d\tau_0",
    "tau0": r"\tau_0",
    "ns": r"n_s",
    "Ap": r"A_{\mathrm{P}}\times 10^{9}",
    "herei": r"z_i^{\mathrm{He\,II}}",
    "heref": r"z_f^{\mathrm{He\,II}}",
    "alphaq": r"\alpha_q",
    "hub": r"h",
    "omegamh2": r"\Omega_m h^2",
    "hireionz": r"z_{\mathrm{Hi}}",
    "bhfeedback": r"f_{\mathrm{BH}}",
    "a_lls": r"a_{\mathrm{LLS}}",
    "a_dla": r"a_{\mathrm{DLA}}",
    "fSiIII": r"f_{\mathrm{SiIII}}",
}

NON_PARAM_PREFIXES = (
    "weight",
    "minuslogpost",
    "minuslogprior",
    "chi2",
    "loglike",
)

_RANK_RE = re.compile(r"\.(\d+)\.txt$")


def _output_stem(tag: str, artifact: str) -> str:
    """Build output basename, e.g. prefix_converged_getdist_triangle."""
    return f"{OUTPUT_PREFIX}_{tag}_getdist_{artifact}"


def _output_path(tag: str, artifact: str) -> str:
    return os.path.join(CHAIN_DIR, _output_stem(tag, artifact))


def _resolve_table_params(sampled: list[str]) -> list[str]:
    """Publication order: epsilon, emulator, nuisances (all 15 when present)."""
    avail = set(sampled)
    ordered = [p for p in TABLE_PARAMS if p in avail]
    missing = [p for p in TABLE_PARAMS if p not in avail]
    if missing:
        print(f"WARNING: expected table parameters missing from chain: {missing}")
    extras = sorted(avail - set(TABLE_PARAMS))
    if extras:
        print(f"NOTE: extra chain columns appended to tables: {extras}")
    return ordered + extras


def _read_rminus1(chain_root: str) -> float | None:
    """Parse latest R-1 from Cobaya .progress file, if present."""
    prog = chain_root + ".progress"
    if not os.path.isfile(prog):
        return None
    last_val = None
    with open(prog, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                try:
                    last_val = float(parts[3])
                except ValueError:
                    continue
    return last_val


def _rank_chain_files(chain_root: str) -> list[str]:
    """MPI rank sample files only (exclude .progress and other aux .txt)."""
    found: list[tuple[int, str]] = []
    for path in glob.glob(chain_root + ".*.txt"):
        base = os.path.basename(path)
        if base.endswith(".progress"):
            continue
        m = _RANK_RE.search(base)
        if m:
            found.append((int(m.group(1)), path))
    found.sort(key=lambda x: x[0])
    return [p for _, p in found]


def _preview_note(rank_files: list[str], num_samples: int, burn_frac: float) -> str:
    n_ranks = len(rank_files)
    if n_ranks == 0:
        return "no chain samples"
    parts = [f"{n_ranks}/{EXPECTED_MPI} MPI rank files"]
    if n_ranks < EXPECTED_MPI:
        parts.append("PARTIAL CHAIN")
    if num_samples < 500:
        parts.append(f"only {num_samples} post-burn samples — preview only")
    parts.append(f"burn={burn_frac:.0%}")
    return "; ".join(parts)


def _header_lines(
    title: str,
    rank_files: list[str],
    num_samples: int,
    burn_frac: float,
    tag: str,
    table_params: list[str],
) -> list[str]:
    note = _preview_note(rank_files, num_samples, burn_frac)
    n_nuis = sum(1 for p in NUISANCE_PARAMS if p in table_params)
    return [
        f"# {title}: {OUTPUT_PREFIX} ({tag})",
        f"# Status: {note}",
        f"# Table params ({len(table_params)}): {', '.join(table_params)}",
        f"# Nuisance params in table ({n_nuis}/3): "
        + ", ".join(p for p in NUISANCE_PARAMS if p in table_params),
        f"# Ap scaled by {AP_SCALE:g} in this table",
        f"# burn-in discarded: first {burn_frac:.0%} of each chain file (getdist ignore_rows)",
        "# Triangle: filled contours = 68%/95% credible regions; red dashed = MAP",
        "#",
    ]


def _check_chain_root(chain_root: str) -> list[str]:
    rank_files = _rank_chain_files(chain_root)
    if rank_files:
        return rank_files
    if os.path.isfile(chain_root + ".txt"):
        return [chain_root + ".txt"]
    raise FileNotFoundError(
        f"No chain sample files at {chain_root}.[N].txt\n"
        "Need at least one MPI rank file (e.g. .1.txt). "
        ".covmat and .progress are not used for getdist plots."
    )


def _get_subplot_plotter():
    if hasattr(gdplt, "get_subplot_plotter"):
        return gdplt.get_subplot_plotter()
    return gdplt.getSubplotPlotter()


def _sampled_param_names(samples) -> list[str]:
    names = samples.getParamNames().list()
    out = []
    for name in names:
        lname = name.lower()
        if "__" in name:
            continue
        if any(lname.startswith(p) for p in NON_PARAM_PREFIXES):
            continue
        out.append(name)
    return out


def _scale_ap(samples, ap_scale: float) -> None:
    if ap_scale == 1.0 or "Ap" not in samples.getParamNames().list():
        return
    idx = samples.index["Ap"]
    samples.samples[:, idx] *= ap_scale


def emulator_param_limits(
    samples=None, *, tight: bool = False, extra_overrides: dict | None = None
) -> dict:
    """Return display bounds for parameters present in *samples* (or all).

    Default is the emulator and data-correction prior box.
    tight=True applies the cropped cosmological window used only by the
    compact \(\epsilon\)--\(n_s\)--\(A_{\mathrm P}\) triangle.
    extra_overrides, if given, are applied last (Figure 5 contour window).
    """
    names = None
    if samples is not None:
        names = set(samples.getParamNames().list())
    limits = {}
    merged = dict(EMULATOR_RANGES)
    if tight:
        merged.update(PLOT_RANGE_OVERRIDES)
    if extra_overrides:
        merged.update(extra_overrides)
    for key, (lo, hi) in merged.items():
        if names is None or key in names:
            limits[key] = [float(lo), float(hi)]
    return limits


def _apply_emulator_ranges(
    samples, *, tight: bool = False, extra_overrides: dict | None = None
) -> dict:
    limits = emulator_param_limits(
        samples, tight=tight, extra_overrides=extra_overrides
    )
    if limits:
        samples.setRanges(limits)
    return limits


def _apply_labels(samples, names=None) -> None:
    """Overwrite GetDist/Cobaya latex by parameter name.

    Cobaya stores lyaemu print_names (n_P, z_He i, epsilon_AGN, alpha_lls).
    samples.setLabels() assigns by column order, so those yaml labels would
    otherwise survive on the triangle. Set ParamInfo.label by name instead.
    """
    pnames = getattr(samples, "paramNames", None)
    pars = list(getattr(pnames, "names", []) or [])
    if not pars and names:
        if hasattr(samples, "setLabels"):
            samples.setLabels([LATEX_LABELS.get(n, n) for n in names])
        return
    applied = []
    for par in pars:
        key = getattr(par, "name", None)
        if key in LATEX_LABELS:
            par.label = LATEX_LABELS[key]
            applied.append(f"{key} -> {LATEX_LABELS[key]}")
    if applied:
        print("Figure labels:", "; ".join(applied))


def _intervals(samples, name: str):
    idx = samples.index[name]
    median = float(samples.confidence(idx, 0.5))
    lo68 = float(samples.confidence(idx, 0.16))
    hi68 = float(samples.confidence(idx, 0.84))
    lo95 = float(samples.confidence(idx, 0.025))
    hi95 = float(samples.confidence(idx, 0.975))
    return median, lo68, hi68, lo95, hi95


def _fmt(x: float) -> str:
    if not (abs(x) < 1e300):
        return "nan"
    ax = abs(x)
    if ax == 0:
        return "0"
    if ax >= 100:
        return f"{x:.4f}"
    if ax >= 10:
        return f"{x:.5f}"
    if ax >= 1:
        return f"{x:.5f}"
    if ax >= 0.01:
        return f"{x:.6f}"
    return f"{x:.3e}"


def _is_sampled_param(name: str) -> bool:
    lname = name.lower()
    if "__" in name:
        return False
    return not any(lname.startswith(p) for p in NON_PARAM_PREFIXES)


def _map_dict(samples, table_params: list[str]) -> dict[str, float]:
    name_set = {n for n in samples.getParamNames().list() if _is_sampled_param(n)}
    out: dict[str, float] = {}
    try:
        raw = samples.getParamBestFitDict(best_sample=True, max_posterior=True)
        out = {k: float(v) for k, v in raw.items() if k in name_set}
    except (TypeError, AttributeError) as exc:
        print(f"WARNING: getParamBestFitDict failed ({exc}); using getLikeStats fallback")

    if not out:
        like = samples.getLikeStats()
        for name in table_params:
            if name not in name_set:
                continue
            try:
                out[name] = float(like.parWithName(name).bestfit_sample)
            except Exception as exc:
                print(f"WARNING: MAP fallback failed for {name}: {exc}")
    return out


def _mean_std(samples, name: str) -> tuple[float, float]:
    par = samples.getMargeStats().parWithName(name)
    return float(par.mean), float(par.err)


def write_map_table(
    samples,
    table_params: list[str],
    rank_files: list[str],
    burn_frac: float,
    tag: str,
) -> str:
    out_path = _output_path(tag, "map.txt")
    map_d = _map_dict(samples, table_params)
    if not map_d:
        raise RuntimeError("MAP table is empty — check getdist version or chain columns")
    lines = _header_lines(
        "MAP (max-posterior chain sample)", rank_files, samples.numrows, burn_frac, tag, table_params
    )
    lines.append(f"{'param':<14} {'MAP':>14}")
    for name in table_params:
        if name not in map_d:
            print(f"WARNING: skipping missing MAP parameter {name}")
            continue
        lines.append(f"{name:<14} {_fmt(map_d[name]):>14}")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved MAP table: {out_path}")
    print("")
    print("\n".join(lines))
    return out_path


def write_mean_table(
    samples,
    table_params: list[str],
    rank_files: list[str],
    burn_frac: float,
    tag: str,
) -> str:
    out_path = _output_path(tag, "mean.txt")
    lines = _header_lines(
        "Marginalized mean ± σ", rank_files, samples.numrows, burn_frac, tag, table_params
    )
    lines.append("# σ = posterior standard deviation (symmetric 1σ error on the mean).")
    lines.append("#")
    lines.append(f"{'param':<14} {'mean':>14} {'sigma':>14}")
    for name in table_params:
        if name not in samples.getParamNames().list():
            print(f"WARNING: skipping missing parameter {name}")
            continue
        mean, sigma = _mean_std(samples, name)
        lines.append(f"{name:<14} {_fmt(mean):>14} {_fmt(sigma):>14}")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved mean table: {out_path}")
    print("")
    print("\n".join(lines))
    return out_path


def write_epsilon_summary(samples, rank_files: list[str], burn_frac: float, tag: str) -> None:
    """Dedicated epsilon block (DDE chain only). LCDM chains have no epsilon column."""
    if "epsilon" not in samples.getParamNames().list():
        print(
            "NOTE: no 'epsilon' column in chain — this is expected for LCDM (epsilon=0) chains.\n"
            "      For epsilon constraints use: dde_epsilon_endeavour_ddeeps_12c_minz26",
            file=sys.stderr,
        )
        return

    se = _stats_epsilon(samples)
    out_path = _output_path(tag, "epsilon.txt")
    lines = _header_lines(
        "Epsilon (DDE template amplitude)",
        rank_files,
        samples.numrows,
        burn_frac,
        tag,
        ["epsilon"],
    )
    lines.extend([
        f"{'stat':<10} {'value':>14}",
        f"{'MAP':<10} {_fmt(se['map']):>14}",
        f"{'mean':<10} {_fmt(se['mean']):>14}",
        f"{'median':<10} {_fmt(se['median']):>14}",
        f"{'sigma':<10} {_fmt(se['sigma']):>14}",
        f"{'lo68':<10} {_fmt(se['lo68']):>14}",
        f"{'hi68':<10} {_fmt(se['hi68']):>14}",
        "",
        "# Interpretation: epsilon=0 is LCDM; epsilon=1 is full Union3 DDE template.",
        "",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("=" * 58)
    print("EPSILON (DDE chain only)")
    print("=" * 58)
    print("\n".join(lines))
    print(f"Saved epsilon summary: {out_path}")


def _stats_epsilon(samples) -> dict:
    name = "epsilon"
    idx = samples.index[name]
    par = samples.getMargeStats().parWithName(name)
    lo68 = float(samples.confidence(idx, 0.16))
    hi68 = float(samples.confidence(idx, 0.84))
    map_d = _map_dict(samples, [name])
    return {
        "median": float(samples.confidence(idx, 0.5)),
        "mean": float(par.mean),
        "sigma": float(par.err),
        "lo68": lo68,
        "hi68": hi68,
        "map": map_d.get(name, float("nan")),
    }


def write_summary_table(
    samples,
    table_params: list[str],
    rank_files: list[str],
    burn_frac: float,
    tag: str,
) -> str:
    out_path = _output_path(tag, "summary.txt")
    map_d = _map_dict(samples, table_params)
    lines = _header_lines(
        "MAP, mean, median", rank_files, samples.numrows, burn_frac, tag, table_params
    )
    lines.append(f"{'param':<14} {'MAP':>14} {'mean':>14} {'median':>14}")
    lines.append("-" * 58)
    for name in table_params:
        if name not in samples.getParamNames().list():
            continue
        med = float(samples.confidence(samples.index[name], 0.5))
        mean, _ = _mean_std(samples, name)
        val = map_d.get(name, float("nan"))
        lines.append(f"{name:<14} {_fmt(val):>14} {_fmt(mean):>14} {_fmt(med):>14}")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved summary (MAP/mean/median): {out_path}")
    print("")
    print("\n".join(lines))
    return out_path


def write_tables(
    samples,
    table_params: list[str],
    rank_files: list[str],
    burn_frac: float,
    tag: str,
) -> tuple[str, str]:
    out_txt = _output_path(tag, "table.txt")
    out_tex = _output_path(tag, "table.tex")
    lines = _header_lines(
        "Marginalized constraints", rank_files, samples.numrows, burn_frac, tag, table_params
    )
    lines.extend([
        "# Columns: median, lower(68%), upper(68%), lower(95%), upper(95%)",
        "# Asymmetric intervals from marginalized posteriors (getdist).",
        "#",
        f"{'param':<14} {'median':>14} {'-68%':>14} {'+68%':>14} {'-95%':>14} {'+95%':>14}",
    ])
    tex_lines = [
        r"\begin{tabular}{l r r r}",
        r"\hline",
        r"Parameter & median $^{+68\%}_{-68\%}$ & $^{+95\%}_{-95\%}$ \\",
        r"\hline",
    ]

    for name in table_params:
        if name not in samples.getParamNames().list():
            print(f"WARNING: skipping missing parameter {name}")
            continue
        med, lo68, hi68, lo95, hi95 = _intervals(samples, name)
        minus68 = med - lo68
        plus68 = hi68 - med
        minus95 = med - lo95
        plus95 = hi95 - med
        label = LATEX_LABELS.get(name, name)
        if name == "Ap":
            label = r"A_P \times 10^9"
        lines.append(
            f"{name:<14} {_fmt(med):>14} {_fmt(minus68):>14} {_fmt(plus68):>14} "
            f"{_fmt(minus95):>14} {_fmt(plus95):>14}"
        )
        tex_lines.append(
            f"{label} & {_fmt(med)} $^{{+{_fmt(plus68)}}}_{{-{_fmt(minus68)}}}$ "
            f"& $^{{+{_fmt(plus95)}}}_{{-{_fmt(minus95)}}}$ \\\\"
        )

    lines.append("")
    tex_lines.extend([r"\hline", r"\end{tabular}"])

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    print(f"Saved table: {out_txt}")
    print(f"Saved LaTeX: {out_tex}")
    print("")
    print("\n".join(lines))
    return out_txt, out_tex


def make_triangle(
    samples,
    dpi: int,
    formats: list[str],
    tag: str,
    *,
    triangle_params: list[str] | None = None,
    out_stem: str | None = None,
    add_map_markers: bool = True,
    clear_sample_label: bool = False,
    backup: bool = False,
    tight_ranges: bool | None = None,
    range_overrides: dict | None = None,
) -> list[str]:
    if triangle_params is None:
        tri_params = [p for p in TRIANGLE_PARAMS if p in samples.getParamNames().list()]
    else:
        tri_params = [p for p in triangle_params if p in samples.getParamNames().list()]
        missing = [p for p in triangle_params if p not in samples.getParamNames().list()]
        if missing:
            raise RuntimeError(f"Triangle parameters missing from chain: {missing}")
    if len(tri_params) < 2:
        raise RuntimeError("Too few parameters for triangle plot")

    out_stem = out_stem or _output_path(tag, "triangle")
    print(f"Triangle parameters ({len(tri_params)}): {', '.join(tri_params)}")

    g = _get_subplot_plotter()
    if triangle_params is not None and len(tri_params) <= 4:
        configure_prd_cosmo_triangle_plotter(g, len(tri_params))
    else:
        configure_triangle_plotter(g, len(tri_params))
    if clear_sample_label:
        samples.label = ""
    if tight_ranges is None:
        tight_ranges = len(tri_params) <= 4
    param_limits = _apply_emulator_ranges(
        samples, tight=tight_ranges, extra_overrides=range_overrides
    )
    if hasattr(g.settings, "tight_gap_fraction"):
        g.settings.tight_gap_fraction = 0.0
    print(
        "Axis ranges ({0}): {1}".format(
            "tight cosmological window"
            if tight_ranges
            else ("Figure 5 contour window" if range_overrides else "Table tab:priors bounds"),
            ", ".join(f"{k}=[{v[0]:g},{v[1]:g}]" for k, v in param_limits.items() if k in tri_params),
        )
    )
    g.triangle_plot([samples], tri_params, filled=True, param_limits=param_limits)
    strip_triangle_legends(g)
    apply_hard_param_limits(g, tri_params, param_limits)

    if add_map_markers:
        map_d = _map_dict(samples, tri_params)
        marker_params = {p: map_d[p] for p in tri_params if p in map_d}
        if marker_params and hasattr(g, "add_param_markers"):
            g.add_param_markers(marker_params, color="C3", ls="--", lw=1.4)

    saved = export_triangle_formats(g, out_stem, formats=formats, dpi=dpi, backup=backup)
    for path in saved:
        print(f"Saved triangle: {path}")
    return saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"getdist preview for {PREFIX}")
    p.add_argument(
        "--burn-frac",
        type=float,
        default=0.3,
        help="Fraction of each chain file discarded as burn-in (default 0.3). "
        "Use 0.1 or 0 for short / unconverged preview chains.",
    )
    p.add_argument(
        "--chain-root",
        default=CHAIN_ROOT,
        help="Path to chain prefix without .N.txt suffix",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=TRIANGLE_DPI,
        help=f"PNG rasterization dpi (default {TRIANGLE_DPI}; PDF is vector)",
    )
    p.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf"],
        help="Triangle output formats (default: png pdf)",
    )
    p.add_argument(
        "--tag",
        default=DEFAULT_OUTPUT_TAG,
        help=f"Label in output filenames (default: {DEFAULT_OUTPUT_TAG}). "
        "Use --tag preview for unconverged chains.",
    )
    return p.parse_args()


def main() -> None:
    global OUTPUT_PREFIX
    args = parse_args()
    chain_root = os.path.abspath(args.chain_root)
    OUTPUT_PREFIX = os.path.basename(chain_root)
    burn_frac = max(0.0, min(args.burn_frac, 0.95))

    print(f"Output prefix: {OUTPUT_PREFIX}")
    print(f"Chain root:    {chain_root}")
    print(f"burn_frac:    {burn_frac}")
    print(f"output tag:   {args.tag}")

    rank_files = _check_chain_root(chain_root)
    rminus1 = _read_rminus1(chain_root)
    if rminus1 is not None:
        print(f"R-1 (from .progress): {rminus1:.4f}")
        if args.tag == "converged" and rminus1 > 1.01:
            print(
                f"WARNING: R-1={rminus1:.4f} > 1.01 but --tag converged — "
                "outputs are labelled converged; verify before publishing.",
                file=sys.stderr,
            )
    elif args.tag == "converged":
        print("NOTE: no R-1 in .progress yet — confirm convergence before using converged tag.")
    print(f"MPI rank files found ({len(rank_files)}/{EXPECTED_MPI}):")
    for path in rank_files:
        print(f"  {os.path.basename(path)}")
    if len(rank_files) < EXPECTED_MPI:
        print("NOTE: partial chain — plots use available ranks only (preview OK).")
    print("")

    samples = loadMCSamples(chain_root, settings={"ignore_rows": burn_frac})
    _scale_ap(samples, AP_SCALE)
    _apply_emulator_ranges(samples)

    sampled = _sampled_param_names(samples)
    table_params = _resolve_table_params(sampled)
    _apply_labels(samples, table_params)
    print(f"  samples after burn: {samples.numrows}")
    print(f"  chain columns ({len(sampled)}): {', '.join(sampled)}")
    print(f"  table params ({len(table_params)}): {', '.join(table_params)}")
    nuis_in_table = [p for p in NUISANCE_PARAMS if p in table_params]
    print(f"  nuisance params in tables ({len(nuis_in_table)}/3): {', '.join(nuis_in_table)}")

    tri_avail = [p for p in TRIANGLE_PARAMS if p in sampled]
    print(f"  triangle params ({len(tri_avail)}): {', '.join(tri_avail)}")
    print(f"  status: {_preview_note(rank_files, samples.numrows, burn_frac)}")
    print("")

    if samples.numrows < 50:
        print(
            "WARNING: very few post-burn samples — constraints are not meaningful yet. "
            "Re-run after more chain progress or lower --burn-frac.",
            file=sys.stderr,
        )

    write_tables(samples, table_params, rank_files, burn_frac, args.tag)
    write_map_table(samples, table_params, rank_files, burn_frac, args.tag)
    write_mean_table(samples, table_params, rank_files, burn_frac, args.tag)
    write_summary_table(samples, table_params, rank_files, burn_frac, args.tag)
    write_epsilon_summary(samples, rank_files, burn_frac, args.tag)
    make_triangle(samples, dpi=args.dpi, formats=args.formats, tag=args.tag)

    print("\nAll outputs:")
    triangle_outputs = [f"{args.tag}_getdist_triangle.{fmt}" for fmt in args.formats]
    for stem in (
        *triangle_outputs,
        f"{args.tag}_getdist_table.txt",
        f"{args.tag}_getdist_table.tex",
        f"{args.tag}_getdist_map.txt",
        f"{args.tag}_getdist_mean.txt",
        f"{args.tag}_getdist_summary.txt",
        f"{args.tag}_getdist_epsilon.txt",
    ):
        print(f"  {os.path.join(CHAIN_DIR, OUTPUT_PREFIX + '_' + stem)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
