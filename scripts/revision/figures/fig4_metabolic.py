"""Figure 4: the neurometabolic model — validated chemistry, dynamics, what drives it, and noise bias.

Run:  python -I code/scripts/revision/figures/fig4_metabolic.py
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (OUT, ROOT, SUBJECTS, COLORS, FIG_WIDTH_DOUBLE, apply_style, out, panel_label, save_fig)
from src.revision.hemodynamics import simulate_batch
from src.revision.physiology import CO2_SOLUBILITY_MM_PER_TORR, Params, steady_state

S8 = ROOT / "tests" / "revision" / "data" / "dinuzzo2024_tableS8.csv"
HEMO_FS = 25.0


def s8_predictions():
    t = pd.read_csv(S8)
    ph, pc = [], []
    for _, r in t.iterrows():
        co2 = CO2_SOLUBILITY_MM_PER_TORR * r.pco2_arterial_torr * (1 + 10 ** (r.ph_arterial - Params().pka))
        s = steady_state(0.0, replace(Params(), oef0=r.oef, ph_arterial=r.ph_arterial, co2_arterial_plasma_mm=co2))
        ph.append(float(s["ph_venous"]))
        pc.append(float(s["pco2_venous_torr"]))
    return t, np.array(ph), np.array(pc)


def identity_scatter(ax, measured, predicted, unit, title, letter):
    lo, hi = min(measured.min(), predicted.min()), max(measured.max(), predicted.max())
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=0.8, ls="--")
    ax.scatter(measured, predicted, s=14, color=COLORS["pd"], edgecolor="white", lw=0.4, zorder=3)
    slope = np.sum(measured * predicted) / np.sum(measured ** 2)
    r2 = np.corrcoef(measured, predicted)[0, 1] ** 2
    ax.text(0.04, 0.96, f"slope {slope:.3f}\nR² = {r2:.2f}\nn = 16 studies", transform=ax.transAxes,
            va="top", fontsize=6.5)
    ax.set_xlabel(f"Measured ({unit})")
    ax.set_ylabel(f"Model ({unit})")
    ax.set_title(title, loc="left")
    ax.set_aspect("equal", adjustable="datalim")
    panel_label(ax, letter, x=-0.42)


def block_series(level):
    t = np.arange(int(38 * HEMO_FS)) / HEMO_FS
    x = np.zeros_like(t)
    for k in range(5):
        x[(t >= k * 3.6) & (t < k * 3.6 + 2)] = level
    return t, x


def main():
    apply_style()
    plt.rcParams["mathtext.default"] = "regular"  # subscripts via $_2$ (bold Arial lacks the $_2$ glyph)
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 5.6))
    gs = fig.add_gridspec(2, 4, hspace=0.62, wspace=1.0)

    # A, B: DiNuzzo Table S8 validation
    t, ph, pc = s8_predictions()
    identity_scatter(fig.add_subplot(gs[0, 0]), t.ph_venous_measured.values, ph, "pH", "Venous pH", "a")
    identity_scatter(fig.add_subplot(gs[0, 1]), t.pco2_venous_measured_torr.values, pc, "torr", "Venous pCO$_2$", "b")

    # C: balloon BOLD for the recall block
    ax = fig.add_subplot(gs[0, 2:4])
    levels = (0.05, 0.10, 0.20)
    series = np.stack([block_series(l)[1] for l in levels])
    tt = block_series(0)[0]
    bold = 100 * simulate_batch(series, HEMO_FS)["bold_frac"]
    for k in range(5):
        ax.axvspan(k * 3.6, k * 3.6 + 2, color="#E8E8F4", zorder=0)
    for b, l, c in zip(bold, levels, (COLORS["af3"], COLORS["boltz"], COLORS["pd"])):
        ax.plot(tt, b, color=c, lw=1.2, label=f"ΔCMRO$_2$ {int(100 * l)}%")
    ax.axhspan(0.1, 0.5, color=COLORS["rescue"], alpha=0.15, zorder=0)
    ax.text(37.5, 0.3, "published covert-speech\nBOLD range", ha="right", va="center", fontsize=6,
            color=COLORS["alphared"])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Time (s); shading = 2 s recalls")
    ax.set_ylabel("Predicted BOLD (%)")
    ax.set_xlim(0, 38)
    ax.set_title("Balloon dynamics: realistic BOLD scale", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.86, 1.0))
    panel_label(ax, "c", x=-0.14)

    # D: Sobol total-order indices
    ax = fig.add_subplot(gs[1, 0:2])
    sa = pd.read_csv(OUT / "step10" / "step10a_sobol.csv")
    outputs = [("dCMRO2", "ΔCMRO$_2$"), ("dCBF", "ΔCBF"), ("dOEF", "ΔOEF"), ("dpH_venous", "ΔpH venous"),
               ("dpO2_tissue_torr", "ΔpO$_2$ tissue"), ("pH_venous", "pH venous"), ("pCO2_venous_torr", "pCO$_2$ venous"),
               ("pO2_tissue_torr", "pO$_2$ tissue")]
    groups = ["EEG drive", "EEG-to-demand mapping", "physiology (Table 1)"]
    m = sa.pivot(index="output", columns="input_group", values="total_order").loc[[o for o, _ in outputs], groups]
    im = ax.imshow(m.values.clip(0, 1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.55 else "black")
    ax.set_yticks(range(len(outputs)))
    ax.set_yticklabels([lab for _, lab in outputs])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["EEG", "Mapping", "Physiology"])
    ax.axhline(4.5, color="black", lw=1.0)
    ax.set_title("EEG drives changes, not levels", loc="left")
    panel_label(ax, "d", x=-0.48)

    # E: noise bias
    ax = fig.add_subplot(gs[1, 2:4])
    nb = pd.read_csv(OUT / "step10" / "step10b_noise_bias.csv")
    snrs = sorted(nb.snr_db.unique())
    styles = [("task_locked", "muscle", "alpha_beta", COLORS["pd"], "-", "Task-locked, alpha/beta drive"),
              ("task_locked", "muscle", "gamma", COLORS["rescue"], "-", "Task-locked, gamma drive"),
              ("stationary", "muscle", "alpha_beta", COLORS["pd"], "--", "Stationary, alpha/beta drive"),
              ("stationary", "muscle", "gamma", COLORS["rescue"], "--", "Stationary, gamma drive")]
    for case, noise, drive, c, ls, lab in styles:
        g = nb[(nb.case == case) & (nb.noise == noise) & (nb.drive == drive)].groupby("snr_db").bias_pct_points
        mean, sem = g.mean().loc[snrs], g.sem().loc[snrs]
        ax.errorbar(snrs, mean, yerr=sem, color=c, ls=ls, marker="o", ms=3, capsize=2, lw=1, label=lab)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Noise SNR (dB; higher = weaker noise)")
    ax.set_ylabel("Bias in modeled ΔCMRO$_2$ (points)\nmean ± s.e.m., 4 subjects")
    ax.set_xticks(snrs)
    ax.set_title("Muscle-like noise fakes large effects", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="center", bbox_to_anchor=(0.5, 0.66), ncol=2, columnspacing=0.8)
    panel_label(ax, "e", x=-0.3)

    save_fig(fig, out("Fig4_metabolic_model"))
    print("wrote", out("Fig4_metabolic_model"))


if __name__ == "__main__":
    main()
