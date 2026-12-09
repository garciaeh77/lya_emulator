"""Shared plot styling for publication figures (getdist triangles + matplotlib)."""

from __future__ import annotations

import os
from typing import Sequence

# Default PNG rasterization (override with --dpi on standalone scripts).
TRIANGLE_DPI = 400

# Matplotlib defaults for multi-panel paper figures.
MPL_FONT_SIZE = 14
MPL_AXES_LABEL_SIZE = 17
MPL_AXES_TITLE_SIZE = 16
MPL_TICK_LABEL_SIZE = 15
MPL_LEGEND_FONT_SIZE = 14
MPL_SUP_LABEL_SIZE = 18
MPL_SUP_TITLE_SIZE = 18


def matplotlib_rcparams() -> dict[str, float | int]:
    return {
        "font.size": MPL_FONT_SIZE,
        "axes.labelsize": MPL_AXES_LABEL_SIZE,
        "axes.titlesize": MPL_AXES_TITLE_SIZE,
        "xtick.labelsize": MPL_TICK_LABEL_SIZE,
        "ytick.labelsize": MPL_TICK_LABEL_SIZE,
        "legend.fontsize": MPL_LEGEND_FONT_SIZE,
    }


def apply_matplotlib_style() -> None:
    """Apply readable axis/tick fonts to matplotlib figures."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(matplotlib_rcparams())


def style_axis(ax, title: str | None = None) -> None:
    """Enlarge tick labels (and optional panel title) on one axes."""
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        labelsize=MPL_TICK_LABEL_SIZE,
        length=5,
        width=0.9,
    )
    if title is not None:
        ax.set_title(title, fontsize=MPL_AXES_TITLE_SIZE)


def _subplot_inch(n_params: int) -> float:
    """Panel size [inches] — larger panels for readable axis labels."""
    if n_params <= 5:
        return 2.55
    if n_params <= 9:
        return 2.4
    if n_params <= 12:
        return 2.55
    return 2.75


def _font_sizes(n_params: int) -> dict[str, int]:
    if n_params <= 5:
        return {
            "axes_fontsize": 16,
            "axes_labelsize": 20,
            "legend_fontsize": 14,
            "title_limit_fontsize": 14,
            "fontsize": 15,
        }
    if n_params <= 9:
        return {
            "axes_fontsize": 15,
            "axes_labelsize": 19,
            "legend_fontsize": 14,
            "title_limit_fontsize": 13,
            "fontsize": 14,
        }
    if n_params <= 12:
        return {
            "axes_fontsize": 16,
            "axes_labelsize": 20,
            "legend_fontsize": 14,
            "title_limit_fontsize": 14,
            "fontsize": 15,
        }
    return {
        "axes_fontsize": 17,
        "axes_labelsize": 22,
        "legend_fontsize": 15,
        "title_limit_fontsize": 15,
        "fontsize": 16,
    }


def configure_triangle_plotter(g, n_params: int) -> None:
    """Apply contour settings and larger fonts for triangle/corner plots."""
    g.settings.num_plot_contours = 2
    g.settings.solid_contour_palefactor = 0.6

    subplot_inch = _subplot_inch(n_params)
    if hasattr(g.settings, "set_with_subplot_size"):
        g.settings.set_with_subplot_size(subplot_inch)
    elif hasattr(g.settings, "subplot_size_inch"):
        g.settings.subplot_size_inch = subplot_inch

    for attr, val in _font_sizes(n_params).items():
        if hasattr(g.settings, attr):
            setattr(g.settings, attr, val)

    for attr, val in (
        ("lw_contour", 1.1),
        ("lw_filled_contour", 1.0),
    ):
        if hasattr(g.settings, attr):
            setattr(g.settings, attr, val)


def configure_prd_cosmo_triangle_plotter(g, n_params: int = 4) -> None:
    """PRD 4-parameter cosmo triangle: large panels and readable axis fonts."""
    configure_triangle_plotter(g, n_params)
    subplot_inch = 3.75
    if hasattr(g.settings, "set_with_subplot_size"):
        g.settings.set_with_subplot_size(subplot_inch)
    elif hasattr(g.settings, "subplot_size_inch"):
        g.settings.subplot_size_inch = subplot_inch
    for attr, val in (
        ("axes_fontsize", 18),
        ("axes_labelsize", 23),
        # Column-width inclusion shrinks the triangle by ~3x; 27pt is a
        # little smaller than 30pt and still readable in the manuscript.
        ("legend_fontsize", 27),
        ("title_limit_fontsize", 16),
        ("fontsize", 17),
        ("tight_gap_fraction", 0.0),
    ):
        if hasattr(g.settings, attr):
            setattr(g.settings, attr, val)


def export_triangle(g, out_path: str, dpi: int | None = None) -> None:
    """Save triangle figure (PNG, PDF, etc.) at the requested dpi."""
    dpi = TRIANGLE_DPI if dpi is None else dpi
    if hasattr(g, "export"):
        g.export(out_path, dpi=dpi)
    else:
        import matplotlib.pyplot as plt

        ext = os.path.splitext(out_path)[1].lower()
        fmt = ext.lstrip(".") or "png"
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", format=fmt)
        plt.close()


def strip_triangle_legends(g) -> None:
    """Remove getdist chain-name legends (caption carries color key instead)."""
    fig = getattr(g, "fig", None)
    if fig is None:
        return
    for leg in list(fig.legends):
        leg.remove()


def apply_hard_param_limits(g, plot_params, limits) -> None:
    """Pin triangle axes to *limits* with no GetDist/matplotlib padding."""
    subplots = getattr(g, "subplots", None)
    if subplots is None:
        return
    for i, yname in enumerate(plot_params):
        for j, xname in enumerate(plot_params):
            ax = subplots[i, j]
            if ax is None:
                continue
            ax.margins(0)
            ax.set_xmargin(0)
            ax.set_ymargin(0)
            if xname in limits:
                lo, hi = float(limits[xname][0]), float(limits[xname][1])
                ax.set_xlim(lo, hi)
                ax.set_autoscalex_on(False)
            if i != j and yname in limits:
                lo, hi = float(limits[yname][0]), float(limits[yname][1])
                ax.set_ylim(lo, hi)
                ax.set_autoscaley_on(False)


def enlarge_triangle_legends(g, fontsize: float = 22) -> None:
    """Force GetDist / matplotlib chain legends to a readable size."""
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
        if hasattr(leg, "prop"):
            leg.prop.set_size(fontsize)


def backup_figure_outputs(out_stem: str, formats: Sequence[str] = ("pdf", "png")) -> None:
    """Copy existing triangle outputs to ``{stem}_old.{fmt}`` before overwriting."""
    import shutil

    for fmt in formats:
        fmt = str(fmt).lower().lstrip(".")
        src = f"{out_stem}.{fmt}"
        if os.path.isfile(src):
            dst = f"{out_stem}_old.{fmt}"
            shutil.copy2(src, dst)
            print(f"Backed up: {src} -> {dst}")


def export_triangle_formats(
    g,
    out_stem: str,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int | None = None,
    *,
    backup: bool = False,
) -> list[str]:
    """
    Export triangle to one or more formats.

    out_stem: path without extension, e.g. .../prefix_getdist_triangle
    backup: if True, copy any existing outputs to ``{stem}_old.{fmt}`` first
    """
    if backup:
        backup_figure_outputs(out_stem, formats=formats)
    dpi = TRIANGLE_DPI if dpi is None else dpi
    saved: list[str] = []
    if hasattr(g, "export"):
        for fmt in formats:
            fmt = fmt.lower().lstrip(".")
            out_path = f"{out_stem}.{fmt}"
            g.export(out_path, dpi=dpi)
            saved.append(out_path)
        return saved

    import matplotlib.pyplot as plt

    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        out_path = f"{out_stem}.{fmt}"
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", format=fmt)
        saved.append(out_path)
    plt.close()
    return saved
