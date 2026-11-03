"""Figure 1: data quality — WiFi glitch train, the comb it creates, cleaning, session drift.

Run from anywhere:  python -I code/scripts/revision/figures/fig1_data_quality.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

from common import (OUT, SUBJECTS, SUBJECT_COLOR, SUBJECT_LABEL, COLORS, FIG_WIDTH_DOUBLE,
                    apply_style, out, panel_label, save_fig)
from src.revision import bank, preprocess
from src.revision.constants import FS_HZ

EXAMPLE = "DLR_7_1.txt"
PSD_FILES = 12


def raw_example():
    m = pd.read_csv(OUT / "audit" / "manifest.csv")
    path = OUT.parent / m.loc[m.file == EXAMPLE, "path"].iloc[0]
    rec = bank.load(path)
    return rec, path


def main():
    apply_style()
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32)

    # A: raw trace with the glitch train
    ax = fig.add_subplot(gs[0, 0])
    rec, _ = raw_example()
    d = np.diff(rec.eeg, axis=0)
    mad = 1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0)
    z = np.median(np.abs(d - np.median(d, axis=0)) / mad, axis=1)  # cross-channel jump size
    s0 = rec.onsets[0] + 100
    n = int(1.0 * FS_HZ)
    zz = z[s0:s0 + n]
    t_ms = np.arange(n) / FS_HZ * 1000
    period_ms = 25.6 / FS_HZ * 1000
    first = t_ms[np.argmax(zz > preprocess.GLITCH_Z)]
    for k in range(-1, 11):
        tk = first + k * period_ms
        if 0 <= tk <= t_ms[-1]:
            ax.axvline(tk, color="#BBBBBB", lw=0.6, ls="--", zorder=0)
    ax.plot(t_ms, zz, color=COLORS["pd"], lw=0.8)
    ax.axhline(preprocess.GLITCH_Z, color=COLORS["rescue"], lw=0.8)
    ax.text(t_ms[-1], preprocess.GLITCH_Z * 0.8, "detection threshold", ha="right", va="top",
            fontsize=6, color=COLORS["rescue"], bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_yscale("log")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Sample-to-sample jump\n(robust z, median over channels)")
    ax.set_title("A glitch every 102 ms (dashed grid)", loc="left")
    panel_label(ax, "a", x=-0.24)

    # B: spectrum before and after cleaning (one subject, median over channels and files)
    ax = fig.add_subplot(gs[0, 1])
    m = pd.read_csv(OUT / "audit" / "manifest.csv")
    m = m[(m.subject == "GTP003") & ~m.excluded].head(PSD_FILES)
    pb, pa = [], []
    for p in m.path:
        r = bank.load(OUT.parent / p)
        lo, hi = r.onsets[0], r.onsets[-1] + 500
        for arr, store in ((preprocess.highpass(r.eeg), pb), (preprocess.clean(r.eeg), pa)):
            f, ps = welch(arr[lo:hi], fs=FS_HZ, nperseg=1000, axis=0)
            store.append(np.median(ps, axis=1))
    for arr, col, lab in ((pb, COLORS["af3"], "Before"), (pa, COLORS["pd"], "After cleaning")):
        ax.semilogy(f, np.median(arr, axis=0), color=col, lw=0.9, label=lab)
    for k in range(1, 13):
        ax.axvline(9.77 * k, color="#BBBBBB", lw=0.5, zorder=0)
    ax.set_xlim(1, 120)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (raw units²/Hz)")
    ax.set_title("Comb at 9.77 Hz harmonics removed (S2)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="lower left")
    panel_label(ax, "b", x=-0.2)

    # C: comb share of 30-100 Hz power per subject
    ax = fig.add_subplot(gs[1, 0])
    c = pd.read_csv(OUT / "cleaning" / "cleaning_check.csv")
    g = c.groupby("subject")
    xs = np.arange(len(SUBJECTS))
    w = 0.36
    before = [100 * g.line_share_before.mean()[s] for s in SUBJECTS]
    after = [100 * g.line_share_after.mean()[s] for s in SUBJECTS]
    sem_b = [100 * g.line_share_before.sem()[s] for s in SUBJECTS]
    sem_a = [100 * g.line_share_after.sem()[s] for s in SUBJECTS]
    ax.bar(xs - w / 2, before, w, color=COLORS["af3"], edgecolor="black", lw=0.5, yerr=sem_b, capsize=2,
           error_kw={"lw": 0.8}, label="Before")
    ax.bar(xs + w / 2, after, w, color=COLORS["pd"], edgecolor="black", lw=0.5, yerr=sem_a, capsize=2,
           error_kw={"lw": 0.8}, label="After")
    ax.axhline(100 * c.line_share_chance.mean(), color="black", ls="--", lw=0.8, label="Expected without artifact")
    ax.set_xticks(xs)
    ax.set_xticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.set_ylabel("Gamma power on lines (%)\nmean ± s.e.m. over files")
    ax.set_ylim(0, 85)
    ax.set_title("Comb + 60 Hz share of 30–100 Hz power", loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=1)
    panel_label(ax, "c", x=-0.24)

    # D: session drift in overall power
    ax = fig.add_subplot(gs[1, 1])
    for s in SUBJECTS:
        b = np.load(OUT / "bank" / f"{s}_bank.npz")
        img = b["imagery"][:, 125:375].astype(float)
        f, ps = welch(img, fs=FS_HZ, nperseg=250, axis=1)
        lvl = 10 * np.log10(ps[:, (f >= 1) & (f <= 45)]).mean(axis=(1, 2))
        ses = b["session"]
        u = np.unique(ses)
        means = [lvl[ses == k].mean() for k in u]
        sems = [lvl[ses == k].std(ddof=1) / np.sqrt((ses == k).sum()) for k in u]
        ax.errorbar(u, means, yerr=sems, color=SUBJECT_COLOR[s], marker="o", ms=3.5, lw=1, capsize=2,
                    label=SUBJECT_LABEL[s])
    ax.set_xlabel("Session")
    ax.set_ylabel("Power, 1–45 Hz (dB)\nmean ± s.e.m. over recalls")
    ax.set_title("Same person, different session: up to 11 dB", loc="left")
    ax.set_xticks(range(1, 8))
    ax.set_ylim(2, 25)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2,
              columnspacing=1.0)
    panel_label(ax, "d", x=-0.2)

    save_fig(fig, out("Fig1_data_quality"))
    print("wrote", out("Fig1_data_quality"))


if __name__ == "__main__":
    main()
