"""Figure 3: synthesis — provenance, fidelity to real EEG, and join quality by strategy.

Run:  python -I code/scripts/revision/figures/fig3_synthesis.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from common import (OUT, ROOT, SUBJECTS, SUBJECT_COLOR, SUBJECT_LABEL, STRATEGY_COLOR, STRATEGY_LABEL,
                    COLORS, FIG_WIDTH_DOUBLE, apply_style, out, panel_label, save_fig, save_fig_hiding)
from src.revision import synthesis as S
from src.revision.crosswalk import IPA, MANNER

spec = importlib.util.spec_from_file_location("s8", ROOT / "scripts" / "revision" / "step8_benchmark.py")
s8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s8)

INPUTS = ROOT / "paper_revisions" / "round2_revision" / "inputs"
DEMO_SUBJECT, DEMO_SENTENCE, SHOW_S = "GTP007", "S3", 12.0
MANNER_COLOR = {"monophthong": "#191970", "diphthong": "#1E90FF", "stop": "#008B8B", "fricative": "#006400",
                "affricate": "#228B22", "nasal": "#6A5ACD", "approximant": "#5F9EA0"}
SHOW_CH = ("F7", "T3", "C3", "O1")


def demo_stream():
    lex = S.load_lexicon(INPUTS / "pronunciations.json")
    sent = json.loads((INPUTS / "sentences.json").read_text(encoding="utf-8"))
    seq = S.phoneme_sequence(sent[DEMO_SENTENCE]["response"], lex)
    bank = S.Bank(OUT / "bank" / f"{DEMO_SUBJECT}_bank.npz")
    units = bank.imagery[:, S.UNIT_OFFSET_SAMPLES:S.UNIT_OFFSET_SAMPLES + S.UNIT_SAMPLES].astype(float)
    rows = S.unit_selection_rows(seq, bank, s8.unit_features(units), s8.edge_info(units))
    return S.synthesize(seq, bank, np.random.default_rng(20261102), rows=rows), sent[DEMO_SENTENCE]["response"]


def main():
    apply_style()
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 6.2))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.25, 0.28, 0.42, 1.35], hspace=0.12, wspace=0.55)

    # A: example stream + provenance strip
    ax = ax_trace = fig.add_subplot(gs[0, :])
    strip = fig.add_subplot(gs[1, :], sharex=ax)
    syn, text = demo_stream()
    from src.revision.constants import CHANNEL_NAMES
    n = int(SHOW_S * 250)
    t = np.arange(n) / 250
    for k, ch in enumerate(SHOW_CH):
        x = syn.eeg[:n, CHANNEL_NAMES.index(ch)]
        x = x - np.median(x)
        x = np.clip(x / (np.percentile(np.abs(x), 98) + 1e-9), -1.1, 1.1)  # display only: rare extremes
        # (the recorded wait gap holds a large movement transient) are clipped
        ax.plot(t, x - 2.2 * k, color=COLORS["pd"], lw=0.5)
        ax.text(-0.08, -2.2 * k, ch, ha="right", va="center", fontsize=7, fontweight="bold")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, SHOW_S)
    ax.set_title("Synthetic sentence EEG (S4, unit selection)", loc="left", pad=16)
    ax.tick_params(axis="x", labelbottom=False, bottom=False)
    ax.spines["bottom"].set_visible(False)
    panel_label(ax, "a", x=-0.06)
    for sgm in syn.segments:
        a, b = sgm.start / 250, sgm.stop / 250
        if a >= SHOW_S:
            break
        col = "#CCCCCC" if sgm.kind == "gap" else MANNER_COLOR[MANNER[sgm.phoneme_index]]
        strip.add_patch(Rectangle((a, 0), min(b, SHOW_S) - a, 1, color=col, lw=0.4, ec="white"))
        if sgm.kind == "phoneme" and b <= SHOW_S + 0.5:
            strip.text((a + min(b, SHOW_S)) / 2, 0.5, IPA[sgm.phoneme_index], ha="center", va="center",
                       fontsize=7, color="white", fontweight="bold")
    strip.set_ylim(0, 1)
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    strip.set_xlabel("Time (s)")
    handles = [Patch(color=c, label=m) for m, c in MANNER_COLOR.items()] + [Patch(color="#CCCCCC", label="recorded wait (gap)")]
    ax.legend(handles=handles, ncol=8, frameon=False, fontsize=5.5, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)

    # B: synthetic vs real consistency
    ax = fig.add_subplot(gs[3, 0])
    s5 = pd.read_csv(OUT / "steps5_6" / "steps5bc_session.csv")
    metrics = [("spectral_db", "Spectral"), ("temporal_sd", "Temporal"), ("spatial", "Spatial")]
    conds = [("step5_index", "Other sessions", COLORS["af3"]), ("5c_index", "Other + aligned", COLORS["boltz"]),
             ("5b_index", "Same session", COLORS["pd"])]
    w = 0.26
    for j, (col, lab, colr) in enumerate(conds):
        vals = [s5[s5.metric == m][col].clip(-1, 1.1).values for m, _ in metrics]
        xs = np.arange(len(metrics)) + (j - 1) * w
        ax.bar(xs, [v.mean() for v in vals], w, color=colr, edgecolor="black", lw=0.5, label=lab)
        for x, v in zip(xs, vals):
            ax.scatter(np.full(len(v), x), v, s=5, color="black", zorder=3)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Consistency index\n(1 = real-vs-real, 0 = other person)")
    ax.set_ylim(-1, 2.0)
    ax.set_title("Faithful within session", loc="left")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", ncol=1)
    panel_label(ax, "b", x=-0.32)

    # C: join amplitude step relative to natural continuity
    ax = fig.add_subplot(gs[3, 1])
    b8 = pd.read_csv(OUT / "step8" / "step8_benchmark.csv")
    strategies = ["v1_microgaps", "random_waitgaps", "unit_selection", "unit_selection_xfade"]
    for j, st in enumerate(strategies):
        g = b8[b8.strategy == st].set_index("subject")
        ratio = [g.loc[s, "median_step"] / g.loc[s, "ref_median_step"] for s in SUBJECTS]
        ax.bar(j, np.mean(ratio), 0.6, color=STRATEGY_COLOR[st], edgecolor="black", lw=0.5)
        ax.scatter(np.full(4, j), ratio, s=5, color="black", zorder=3)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels(["v1\ngaps", "Random\n+ waits", "Unit\nsel.", "Unit sel.\n+ xfade"], fontsize=6)
    ax.set_ylabel("Join jump / natural jump\n(median)")
    ax.set_title("Smoother joins", loc="left")
    panel_label(ax, "c", x=-0.32)

    # D: independent join detection
    ax = fig.add_subplot(gs[3, 2])
    b8b = pd.read_csv(OUT / "step8" / "step8b_join_detection.csv")
    strategies = ["random_waitgaps", "unit_selection", "unit_selection_xfade"]
    for j, st in enumerate(strategies):
        g = b8b[b8b.strategy == st].set_index("subject")
        v = [100 * g.loc[s, "balanced_accuracy"] for s in SUBJECTS]
        ax.bar(j, np.mean(v), 0.6, color=STRATEGY_COLOR[st], edgecolor="black", lw=0.5)
        ax.scatter(np.full(4, j), v, s=5, color="black", zorder=3)
    ax.axhline(50, color="black", lw=0.8, ls="--")
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels(["Random\n+ waits", "Unit\nsel.", "Unit sel.\n+ xfade"], fontsize=6)
    ax.set_ylim(40, 100)
    ax.set_ylabel("Join detectable by classifier\n(balanced accuracy, %)")
    ax.set_title("Better, still detectable", loc="left")
    panel_label(ax, "d", x=-0.32)

    save_fig_hiding(fig, out("Fig3_synthesis"), {ax_trace: ["left", "bottom"], strip: ["left"]})
    print("wrote", out("Fig3_synthesis"))


if __name__ == "__main__":
    main()
