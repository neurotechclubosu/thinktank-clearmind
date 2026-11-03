# Copied from the lab style kit (prism-work/proteindock_style_kit/proteindock_style.py, Jul 2026).
# Kept verbatim so revision figures share the lab look; edit the kit, then re-copy.
"""ProteinDock / Blaise-lab figure style — the GraphPad Prism look in matplotlib.

Two ways to use it:

  1. Just the rcParams look (fonts, ticks, no grid, palette color cycle):
         import matplotlib.pyplot as plt
         plt.style.use("proteindock_prism.mplstyle")

  2. The full look, incl. open offset "L-axes", white-halo error bars and
     one-call PNG+PDF export (recommended):
         from proteindock_style import apply_style, prismify_axes, save_fig, COLORS
         apply_style()
         fig, ax = plt.subplots()
         ax.bar([0, 1], [80, 76], color=[COLORS["pd"], COLORS["af3"]])
         save_fig(fig, "myfigure")          # writes myfigure.png + myfigure.pdf

Swap the COLORS dict to restyle every figure at once.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Figure widths (Nature-style single / double column, in inches)
FIG_WIDTH_SINGLE = 89 / 25.4
FIG_WIDTH_DOUBLE = 183 / 25.4
FIG_HEIGHT_SHORT = 60 / 25.4
FIG_HEIGHT_TALL = 120 / 25.4

# Blaise lab palette (blue -> green). Swap this dict to restyle every figure.
COLORS = {
    "pd":        "#191970",  # midnight blue — hero series (ProteinDock)
    "pd_dark":   "#0F0F45",
    "af3":       "#1E90FF",  # dodger blue   — second series
    "af3_dark":  "#155A99",
    "boltz":     "#008B8B",  # teal          — third series
    "alphared":  "#006400",  # dark green    — fourth series
    "rescue":    "#228B22",  # forest green  — highlight / positive events
    "compound":  "#191970",
    "highbin":   "#006400",  # dark green    — best category
    "medbin":    "#228B22",
    "accbin":    "#008B8B",
    "incbin":    "#1E90FF",  # dodger blue   — worst category
    "neutral":   "#444444",
    "grid":      "#DDDDDD",
}

# Ordered palette for a 4-category stacked/grouped chart (best -> worst)
CATEGORY_COLORS = [COLORS["highbin"], COLORS["medbin"], COLORS["accbin"], COLORS["incbin"]]


def apply_style():
    """Set every rcParam in proteindock_prism.mplstyle (kept in sync here so the
    module works even if the .mplstyle file isn't on the path)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "axes.grid": False,
        "axes.prop_cycle": mpl.cycler(
            color=["#191970", "#1E90FF", "#008B8B", "#006400", "#228B22", "#444444"]),
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def prismify_axes(ax, offset=3):
    """Give one axes the GraphPad Prism look: open L-shaped offset axes (top/right
    gone, left+bottom pulled outward so they don't meet at the corner), outward
    ticks, bold tick labels. Heatmap (image) axes keep their frame, no offset."""
    is_heatmap = len(ax.images) > 0
    for s in ("top", "right"):
        ax.spines[s].set_visible(False if not is_heatmap else True)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(1.0)
        ax.spines[s].set_color("black")
        if not is_heatmap:
            ax.spines[s].set_position(("outward", offset))
    ax.tick_params(direction="out", length=4, width=1.0, colors="black")
    plt.setp(ax.get_xticklabels(), fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontweight="bold")


def white_halo_errorbars(ax, x, y, yerr, **kwargs):
    """White error bars with a thin black halo — readable on both dark bars and
    white background. Returns the errorbar container."""
    import matplotlib.patheffects as pe
    eb = ax.errorbar(x, y, yerr=yerr, fmt="none", color="white",
                     capsize=3, linewidth=1.1, capthick=1.1, zorder=6, **kwargs)
    halo = [pe.Stroke(linewidth=2.4, foreground="black"), pe.Normal()]
    for comp in list(eb[1]) + list(eb[2]):
        comp.set_path_effects(halo)
    return eb


def save_fig(fig, path, **kwargs):
    """Apply the Prism look to every axes, then write both PNG (600 dpi) and PDF.
    Pass a path with or without extension: save_fig(fig, 'fig1') -> fig1.png + fig1.pdf"""
    for ax in fig.get_axes():
        prismify_axes(ax)
    base = str(path).rsplit(".", 1)[0] if "." in str(path)[-5:] else str(path)
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight", pad_inches=0.05, **kwargs)
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.05)
    return base


def panel_label(ax, letter, x=-0.15, y=1.05):
    """Bold uppercase panel label (A, B, C...) at the top-left of an axes."""
    ax.text(x, y, letter.upper(), transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left")
