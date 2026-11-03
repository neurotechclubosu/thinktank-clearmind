"""Shared paths, colours and helpers for the revision figures (lab style kit, PNG + PDF)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # repo root (code/)
WORK = ROOT.parent                                   # thinktank_revision/
OUT = WORK / "outputs"
FIG_DIR = WORK / "figures"
sys.path.insert(0, str(ROOT))

from src.revision.figstyle import (COLORS, FIG_WIDTH_DOUBLE, FIG_WIDTH_SINGLE, apply_style,  # noqa: E402,F401
                                   panel_label, save_fig, white_halo_errorbars)

SUBJECTS = ("GTP000", "GTP003", "GTP004", "GTP007")
SUBJECT_LABEL = {"GTP000": "S1", "GTP003": "S2", "GTP004": "S3", "GTP007": "S4"}  # anonymised in figures
SUBJECT_COLOR = {"GTP000": "#191970", "GTP003": "#1E90FF", "GTP004": "#008B8B", "GTP007": "#228B22"}
STRATEGY_COLOR = {"v1_microgaps": "#444444", "random_concat": "#9AA5B1", "random_waitgaps": "#1E90FF",
                  "unit_selection": "#191970", "unit_selection_xfade": "#228B22"}
STRATEGY_LABEL = {"v1_microgaps": "v1 microgaps", "random_concat": "Random", "random_waitgaps": "Random + waits",
                  "unit_selection": "Unit selection", "unit_selection_xfade": "Unit sel. + crossfade"}


def p_text(p, n_perm=None):
    """Exact P value text; permutation p at its floor is stated as such."""
    if n_perm is not None and p <= 1 / (n_perm + 1) + 1e-12:
        return f"P = {p:.3f} (min.)"
    return f"P = {p:.3f}" if p >= 0.001 else f"P = {p:.1e}"


def save_fig_hiding(fig, path, hide):
    """Like save_fig, but re-hide given spines after the Prism styling. hide: {ax: ["left", "bottom"]}."""
    from src.revision.figstyle import prismify_axes
    for ax in fig.get_axes():
        prismify_axes(ax)
    for ax, spines in hide.items():
        for s in spines:
            ax.spines[s].set_visible(False)
    fig.savefig(str(path) + ".png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(str(path) + ".pdf", bbox_inches="tight", pad_inches=0.05)


def out(name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return FIG_DIR / name
