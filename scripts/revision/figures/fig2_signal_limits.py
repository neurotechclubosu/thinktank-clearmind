"""Figure 2: no detectable task or phoneme signal, and the size of signal that would have been found.

Run:  python -I code/scripts/revision/figures/fig2_signal_limits.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (OUT, SUBJECTS, SUBJECT_COLOR, SUBJECT_LABEL, COLORS, FIG_WIDTH_DOUBLE,
                    apply_style, out, panel_label, save_fig)

JITTER = {s: o for s, o in zip(SUBJECTS, (-0.15, -0.05, 0.05, 0.15))}


def detection_panel(ax, df, chance, title, letter):
    order = ["none", "-30", "-25", "-20", "-15", "-10", "-5", "0"]
    xs = np.arange(len(order))
    for s in SUBJECTS:
        d = df[df.subject == s].set_index(df[df.subject == s].snr_db.astype(str))
        ax.plot(xs, 100 * d.loc[order, "cross_session_acc"], marker="o", ms=3, lw=1,
                color=SUBJECT_COLOR[s], label=SUBJECT_LABEL[s])
    null = df.groupby(df.snr_db.astype(str)).cross_null_95.max().loc[order]
    ax.plot(xs, 100 * null, color="#888888", lw=0.8, ls=":", label="Null 95th pct (max)")
    ax.axhline(100 * chance, color="black", lw=0.8, ls="--", label="Chance")
    ax.axvspan(-0.4, 0.4, color="#EEEEEE", zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Real\ndata"] + order[1:])
    ax.set_xlabel("Planted signal SNR (dB)")
    ax.set_ylabel("Cross-session accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title, loc="left")
    panel_label(ax, letter, x=-0.16)


def main():
    apply_style()
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 5.4))
    gs = fig.add_gridspec(2, 6, hspace=0.62, wspace=1.7)

    # A: imagery vs wait alpha/beta drive (95% file-cluster bootstrap interval)
    ax = fig.add_subplot(gs[0, 0:2])
    iv = pd.read_csv(OUT / "drive" / "imagery_vs_rest.csv")
    iv = iv[iv.drive == "alpha_beta"].set_index("subject").loc[list(SUBJECTS)]
    ys = np.arange(len(SUBJECTS))[::-1]
    for y, s in zip(ys, SUBJECTS):
        r = iv.loc[s]
        ax.plot([r.ci_low, r.ci_high], [y, y], color=SUBJECT_COLOR[s], lw=1.5)
        ax.plot(r["mean"], y, "o", color=SUBJECT_COLOR[s], ms=4)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.set_xlabel("Alpha/beta drive, imagery vs wait\nmean, 95% bootstrap interval")
    ax.set_title("Imagery ≈ wait", loc="left")
    panel_label(ax, "a", x=-0.3)

    # B: decoding vs permutation null (analyses C and D)
    ax = fig.add_subplot(gs[0, 2:4])
    cd = pd.read_csv(OUT / "signal_search" / "analysis_cd.csv")
    for i, (name, lab) in enumerate((("C imagery vs wait", "Imagery\nvs wait"), ("D vowel vs consonant", "Vowel vs\nconsonant"))):
        g = cd[cd.analysis == name].set_index("subject")
        for s in SUBJECTS:
            x = i + JITTER[s] * 1.6
            ax.plot([x - 0.06, x + 0.06], [100 * g.loc[s, "null_95pct"]] * 2, color="#888888", lw=1.2)
            ax.plot(x, 100 * g.loc[s, "balanced_accuracy"], "o", color=SUBJECT_COLOR[s], ms=4,
                    label=SUBJECT_LABEL[s] if i == 0 else None)
    ax.axhline(50, color="black", lw=0.8, ls="--")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Imagery\nvs wait", "Vowel vs\nconsonant"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(44, 60)
    ax.set_ylabel("Balanced accuracy (%)\nheld-out sessions")
    ax.set_title("Not decodable", loc="left")
    ax.plot([], [], color="#888888", lw=1.2, label="Null 95th pct")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=6, handletextpad=0.2, columnspacing=0.6)
    panel_label(ax, "b", x=-0.3)

    # C: within-session (block-confounded) vs cross-session 44-way accuracy on real data
    ax = fig.add_subplot(gs[0, 4:6])
    p2 = pd.read_csv(OUT / "step9" / "stepP2_per_phoneme.csv")
    real = p2[p2.snr_db.astype(str) == "none"].set_index("subject")
    xs = np.arange(len(SUBJECTS))
    w = 0.36
    ax.bar(xs - w / 2, [100 * real.loc[s, "within_session_acc"] for s in SUBJECTS], w, color=COLORS["af3"],
           edgecolor="black", lw=0.5, label="Within session")
    ax.bar(xs + w / 2, [100 * real.loc[s, "cross_session_acc"] for s in SUBJECTS], w, color=COLORS["pd"],
           edgecolor="black", lw=0.5, label="Across sessions")
    ax.axhline(100 / 44, color="black", lw=0.8, ls="--", label="Chance (2.3%)")
    ax.set_xticks(xs)
    ax.set_xticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.set_ylabel("44-phoneme accuracy (%)")
    ax.set_title("Block, not phoneme", loc="left")
    ax.set_ylim(0, 40)
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    panel_label(ax, "c", x=-0.3)

    # D, E: planted-signal detection curves
    detection_panel(fig.add_subplot(gs[1, 0:3]), pd.read_csv(OUT / "step9" / "step9_ground_truth.csv"),
                    1 / 7, "7 manner classes: detected from ≤ −30 dB", "d")
    ax = fig.add_subplot(gs[1, 3:6])
    detection_panel(ax, pd.read_csv(OUT / "step9" / "stepP2_per_phoneme.csv"), 1 / 44,
                    "44 phonemes: detected from −25 dB", "e")
    ax.legend(frameon=False, loc="upper left", fontsize=6, ncol=3, columnspacing=0.8)

    save_fig(fig, out("Fig2_signal_and_detection_limits"))
    print("wrote", out("Fig2_signal_and_detection_limits"))


if __name__ == "__main__":
    main()
