"""Supplementary figures S1–S5 for the revision.

Run:  python -I code/scripts/revision/figures/supp_figures.py [S1 S2 ...]   (default: all)
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

from common import (OUT, SUBJECTS, SUBJECT_COLOR, SUBJECT_LABEL, COLORS, FIG_WIDTH_DOUBLE,
                    apply_style, out, panel_label, save_fig, save_fig_hiding)
from src.revision import bank, preprocess
from src.revision.constants import FS_HZ
from src.revision.physiology import Params, steady_state

LETTERS = "abcdefgh"


def s1_cleaning_per_subject():
    """Spectra before and after cleaning, every subject."""
    fig, axes = plt.subplots(1, 4, figsize=(FIG_WIDTH_DOUBLE, 2.4), sharey=True)
    m = pd.read_csv(OUT / "audit" / "manifest.csv")
    for ax, s, L in zip(axes, SUBJECTS, LETTERS):
        rows = m[(m.subject == s) & ~m.excluded].head(12)
        pb, pa = [], []
        for p in rows.path:
            r = bank.load(OUT.parent / p)
            lo, hi = r.onsets[0], r.onsets[-1] + 500
            for arr, store in ((preprocess.highpass(r.eeg), pb), (preprocess.clean(r.eeg), pa)):
                f, ps = welch(arr[lo:hi], fs=FS_HZ, nperseg=1000, axis=0)
                store.append(np.median(ps, axis=1))
        ax.semilogy(f, np.median(pb, axis=0), color=COLORS["af3"], lw=0.7, label="Before")
        ax.semilogy(f, np.median(pa, axis=0), color=COLORS["pd"], lw=0.7, label="After")
        ax.set_xlim(1, 120)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_title(SUBJECT_LABEL[s], loc="left")
        panel_label(ax, L, x=-0.25)
    axes[0].set_ylabel("Power (raw units²/Hz)")
    axes[0].legend(frameon=False, loc="lower left")
    save_fig(fig, out("SuppFig1_cleaning_per_subject"))


def s2_ersp():
    """Event-locked time-frequency maps (analysis B, corrected normalisation)."""
    z = np.load(OUT / "signal_search" / "ersp_means.npz")
    t, f = z["t_s"], z["freqs_hz"]
    fig, axes = plt.subplots(1, 4, figsize=(FIG_WIDTH_DOUBLE, 2.3), sharey=True)
    lim = max(np.abs(z[s][:, (t >= -0.8) & (t <= 1.8)]).max() for s in SUBJECTS)
    for ax, s, L in zip(axes, SUBJECTS, LETTERS):
        sel = (t >= -0.8) & (t <= 1.8)
        im = ax.pcolormesh(t[sel], f, z[s][:, sel], cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_xlabel("Time from onset (s)")
        ax.set_title(SUBJECT_LABEL[s], loc="left")
        panel_label(ax, L, x=-0.25)
    axes[0].set_ylabel("Frequency (Hz)")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("Power vs baseline (dB)")
    fig.suptitle("No significant cluster in any subject (cluster permutation, 0–1.8 s)", x=0.08, ha="left",
                 fontsize=9, fontweight="bold", y=1.04)
    save_fig_hiding(fig, out("SuppFig2_time_frequency"), {cb.ax: ["left", "bottom"]})


def s3_sensitivity_articulator():
    """Injection sensitivity (evoked, induced) and the articulator muscle test."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_DOUBLE, 2.6), gridspec_kw={"wspace": 0.55})
    inj = pd.read_csv(OUT / "signal_search" / "injection_recovery.csv")
    for ax, test, xlab, L in ((axes[0], "evoked", "Planted evoked SNR (dB)", "a"),
                              (axes[1], "induced", "Planted 8–30 Hz power drop", "b")):
        g = inj[inj.test == test]
        sizes = sorted(g["size"].unique())
        for k, s in enumerate(SUBJECTS):
            d = g[g.subject == s].set_index("size").loc[sizes]
            ax.scatter(range(len(sizes)), np.full(len(sizes), 3 - k), s=28,
                       c=[SUBJECT_COLOR[s] if v else "white" for v in d.detected],
                       edgecolors=SUBJECT_COLOR[s], linewidths=1)
        ax.set_yticks(range(4)[::-1])
        ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([f"{v:g}" for v in sizes], fontsize=6)
        ax.set_xlabel(xlab)
        ax.set_ylim(-0.6, 3.6)
        ax.set_title("Filled = detected", loc="left")
        panel_label(ax, L, x=-0.2)
    ax = axes[2]
    p1 = pd.read_csv(OUT / "phoneme" / "stepP1_articulator.csv")
    p1 = p1[p1.contrast == "labial_minus_other_consonants"].set_index("subject").loc[list(SUBJECTS)]
    ys = np.arange(4)[::-1]
    for y, s in zip(ys, SUBJECTS):
        r = p1.loc[s]
        ax.plot([r.ci_low, r.ci_high], [y, y], color=SUBJECT_COLOR[s], lw=1.5)
        ax.plot(r.diff_ln_ratio, y, "o", color=SUBJECT_COLOR[s], ms=4)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.set_xlabel("Labial − other consonants\n(65–115 Hz log ratio)")
    ax.set_title("No articulator effect", loc="left")
    panel_label(ax, "c", x=-0.2)
    save_fig(fig, out("SuppFig3_sensitivity_and_articulator"))


def s4_alignment_identity():
    """Per-subject session alignment (5c) and person identity in synthetic streams (step 7)."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_DOUBLE, 2.7), gridspec_kw={"wspace": 0.45})
    ax = axes[0]
    s5 = pd.read_csv(OUT / "steps5_6" / "steps5bc_session.csv")
    metrics = [("spectral_db", "Spectral"), ("temporal_sd", "Temporal"), ("spatial", "Spatial")]
    for j, (m, lab) in enumerate(metrics):
        for k, s in enumerate(SUBJECTS):
            r = s5[(s5.metric == m) & (s5.subject == s)].iloc[0]
            x = j + (k - 1.5) * 0.15
            ax.annotate("", xy=(x, np.clip(r["5c_index"], -1, 1.1)), xytext=(x, np.clip(r.step5_index, -1, 1.1)),
                        arrowprops=dict(arrowstyle="->", color=SUBJECT_COLOR[s], lw=1.1))
            ax.plot(x, np.clip(r.step5_index, -1, 1.1), "o", color=SUBJECT_COLOR[s], ms=3)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Consistency index\n(dot: unaligned; arrow: aligned)")
    ax.set_ylim(-1.05, 1.15)
    ax.set_title("Alignment fixes spatial, not spectral", loc="left")
    panel_label(ax, "a", x=-0.18)
    ax = axes[1]
    s7 = pd.read_csv(OUT / "step7" / "step7_identity.csv").set_index("subject").loc[list(SUBJECTS)]
    xs = np.arange(4)
    w = 0.36
    ax.bar(xs - w / 2, 100 * s7.acc_real_test_session, w, color=COLORS["af3"], edgecolor="black", lw=0.5, label="Real units")
    ax.bar(xs + w / 2, 100 * s7.acc_synthetic_windows, w, color=COLORS["pd"], edgecolor="black", lw=0.5,
           label="Synthetic stream windows")
    ax.axhline(25, color="black", lw=0.8, ls="--", label="Chance")
    ax.set_xticks(xs)
    ax.set_xticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.set_ylabel("Held-out-session subject\nidentification (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Synthesis keeps identity as real data do", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6)
    panel_label(ax, "b", x=-0.18)
    save_fig(fig, out("SuppFig4_alignment_and_identity"))


def s5_physiology_checks():
    """Steady-state chemistry vs DiNuzzo tolerances for n = 1, 2.28 (Table 1) and 3."""
    d = np.linspace(0, 0.4, 81)
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_DOUBLE, 2.5), gridspec_kw={"wspace": 0.5})
    r0 = steady_state(0.0)
    specs = [("ph_venous", "ΔpH venous (%)", 0.25), ("pco2_venous_torr", "ΔpCO$_2$ venous (%)", 4.0),
             ("po2_tissue_torr", "ΔpO$_2$ tissue (%)", 5.0)]
    for ax, (key, lab, tol), L in zip(axes, specs, LETTERS):
        ax.axhspan(-tol, tol, color="#EEEEEE", lw=0)
        for n, c in ((1.0, COLORS["af3"]), (2.28, COLORS["pd"]), (3.0, COLORS["boltz"])):
            r = steady_state(d, replace(Params(), n_coupling=n))
            ax.plot(100 * d, 100 * (r[key] / float(r0[key]) - 1), color=c, lw=1.1, label=f"n = {n:g}")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("ΔCMRO$_2$ (%)")
        ax.set_ylabel(lab)
        ax.set_title(f"Tolerance ±{tol:g}% (grey)", loc="left")
        panel_label(ax, L, x=-0.3)
    axes[0].legend(frameon=False, fontsize=6, loc="lower left")
    save_fig(fig, out("SuppFig5_physiology_tolerances"))


FIGS = {"S1": s1_cleaning_per_subject, "S2": s2_ersp, "S3": s3_sensitivity_articulator,
        "S4": s4_alignment_identity, "S5": s5_physiology_checks}

if __name__ == "__main__":
    apply_style()
    plt.rcParams["mathtext.default"] = "regular"
    for key in (sys.argv[1:] or list(FIGS)):
        FIGS[key]()
        print("wrote", key)
