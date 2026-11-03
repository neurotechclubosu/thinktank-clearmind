"""Figure 5: one sentence through the full pipeline, and the reviewer-facing comparisons.

Run:  python -I code/scripts/revision/figures/fig5_sentence_demo.py
The demo drives the model with each phoneme's trial-averaged alpha/beta drive (single-trial drives
are noise-dominated; step 11a), with seeded mapping draws for the uncertainty bands.
"""
import importlib.util
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from common import (OUT, ROOT, SUBJECTS, SUBJECT_COLOR, SUBJECT_LABEL, COLORS, FIG_WIDTH_DOUBLE,
                    apply_style, out, panel_label, save_fig, save_fig_hiding)
from src.revision import synthesis as S
from src.revision.drive import demand, sample_mapping
from src.revision.hemodynamics import simulate_batch

spec = importlib.util.spec_from_file_location("s8", ROOT / "scripts" / "revision" / "step8_benchmark.py")
s8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s8)

INPUTS = ROOT / "paper_revisions" / "round2_revision" / "inputs"
DEMO_SUBJECT, DEMO_SENTENCE = "GTP000", "S1"
HEMO_FS = 25.0
N_DRAWS = 300
SEED = 20261102


def demo():
    lex = S.load_lexicon(INPUTS / "pronunciations.json")
    sent = json.loads((INPUTS / "sentences.json").read_text(encoding="utf-8"))
    seq = S.phoneme_sequence(sent[DEMO_SENTENCE]["response"], lex)
    bank = S.Bank(OUT / "bank" / f"{DEMO_SUBJECT}_bank.npz")
    units = bank.imagery[:, S.UNIT_OFFSET_SAMPLES:S.UNIT_OFFSET_SAMPLES + S.UNIT_SAMPLES].astype(float)
    rows = S.unit_selection_rows(seq, bank, s8.unit_features(units), s8.edge_info(units))
    syn = S.synthesize(seq, bank, np.random.default_rng(SEED), rows=rows)
    dz = np.load(OUT / "drive" / "drives.npz")
    drive = dz[f"{DEMO_SUBJECT}/alpha_beta"].mean(axis=1)
    ph = dz[f"{DEMO_SUBJECT}/phoneme_index"]
    template = {p: drive[ph == p].mean() for p in np.unique(ph)}  # trial-averaged drive per phoneme
    step = int(250 / HEMO_FS)
    base = np.zeros(len(syn.eeg) // step)
    for sg in syn.segments:
        if sg.kind == "phoneme":
            base[sg.start // step:sg.stop // step] = template[sg.phoneme_index]
    gain, f_sig = sample_mapping(N_DRAWS, SEED)
    d = demand(base[None, :] * (gain * f_sig)[:, None] / (0.41 * 0.8), 0.41, 0.8)
    sim = simulate_batch(d, HEMO_FS)
    return syn, sim, np.arange(len(base)) / HEMO_FS


def band(ax, t, y, color, label):
    lo, med, hi = np.percentile(y, [2.5, 50, 97.5], axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.25, lw=0)
    ax.plot(t, med, color=color, lw=0.9)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel(label)


def main():
    apply_style()
    plt.rcParams["mathtext.default"] = "regular"
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 7.0))
    gs = fig.add_gridspec(6, 2, height_ratios=[0.22, 0.75, 0.75, 0.75, 0.55, 1.6], hspace=0.35, wspace=0.5)

    syn, sim, t = demo()
    strip = fig.add_subplot(gs[0, :])
    for sg in syn.segments:
        col = "#CCCCCC" if sg.kind == "gap" else COLORS["pd"]
        strip.add_patch(Rectangle((sg.start / 250, 0), (sg.stop - sg.start) / 250, 1, color=col, lw=0))
    strip.set_xlim(0, t[-1])
    strip.set_ylim(0, 1)
    strip.set_yticks([])
    strip.tick_params(axis="x", labelbottom=False, bottom=False)
    strip.set_title("“The potential for BCIs to restore lost functions …” through the pipeline (S1; dark = phoneme, grey = word gap)",
                    loc="left")
    panel_label(strip, "a", x=-0.07, y=1.4)
    axes = [fig.add_subplot(gs[i, :], sharex=strip) for i in (1, 2, 3)]
    band(axes[0], t, 100 * (sim["cmro2_rel"] - 1), COLORS["pd"], "ΔCMRO$_2$ (%)")
    band(axes[1], t, 100 * (sim["cbf_rel"] - 1), COLORS["boltz"], "ΔCBF (%)")
    band(axes[2], t, 100 * sim["bold_frac"], COLORS["rescue"], "BOLD (%)")
    for a in axes[:2]:
        a.tick_params(axis="x", labelbottom=False)
    axes[2].set_xlabel("Time (s); median and 95% band over 300 mapping draws")

    # B: reviewer 4.1 — microgaps and phoneme identity barely move modeled metabolism
    ax = fig.add_subplot(gs[5, 0])
    m6 = pd.read_csv(OUT / "steps5_6" / "step6_metabolic.csv").drop_duplicates()
    comps = [("gaps_minus_no_gaps", "Word gaps vs none"), ("correct_minus_shuffled", "Correct vs shuffled phonemes")]
    y = 0
    yt, yl = [], []
    for comp, lab in comps:
        for s in SUBJECTS:
            g = m6[(m6.comparison == comp) & (m6.subject == s)]
            for _, r in g.iterrows():
                ax.plot([r.sim_interval_low, r.sim_interval_high], [y, y], color=SUBJECT_COLOR[s], lw=1)
                ax.plot(r.mean_diff_pct, y, "o", color=SUBJECT_COLOR[s], ms=2.5)
                y -= 1
        yt.append(y + 6.5)
        yl.append(lab)
        y -= 2
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.5)
    ax.set_xlabel("Difference in mean modeled ΔCMRO$_2$ (points)\nmean and 95% simulation interval, 100 seeds")
    ax.set_title("Microgaps: no measurable effect", loc="left")
    panel_label(ax, "b", x=-0.42)

    # C: predicted BOLD vs published covert-speech range
    ax = fig.add_subplot(gs[5, 1])
    curve = pd.read_csv(OUT / "step11" / "step11_bold_vs_demand.csv")
    dgrid = np.concatenate([[0], curve.sustained_demand_frac.values])
    bgrid = np.concatenate([[0], curve.peak_bold_pct.values])
    ax.axhspan(0.1, 0.5, color=COLORS["rescue"], alpha=0.15, lw=0)
    ax.text(29, 0.3, "published covert\nspeech (0.1–0.5%)", ha="right", va="center", fontsize=6, color=COLORS["alphared"])
    ax.axvspan(0, 10, color="#EEEEEE", lw=0, zorder=0)
    ax.text(9.6, 1.38, "calibrated cognitive\nΔCMRO$_2$ ≤ 10%", ha="right", va="top", fontsize=6)
    ax.plot(100 * dgrid, bgrid, color=COLORS["pd"], lw=1.2, label="Model: sustained demand")
    dz = np.load(OUT / "drive" / "drives.npz")
    for s in SUBJECTS:
        dem = 0.41 * 0.8 * dz[f"{s}/alpha_beta"].mean(axis=1).mean()
        ax.plot(100 * dem, np.sign(dem) * np.interp(abs(dem), dgrid, bgrid), "o", color=SUBJECT_COLOR[s], ms=4,
                label=f"{SUBJECT_LABEL[s]} (trial-averaged EEG)")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlim(-3, 30)
    ax.set_ylim(-0.2, 1.5)
    ax.set_xlabel("Sustained ΔCMRO$_2$ during recalls (%)")
    ax.set_ylabel("Peak BOLD, recall block (%)")
    ax.set_title("Model matches fMRI scale; data ≈ 0", loc="left")
    ax.legend(frameon=False, fontsize=5.5, loc="center right", bbox_to_anchor=(1.0, 0.68))
    panel_label(ax, "c", x=-0.25)

    save_fig_hiding(fig, out("Fig5_sentence_demo"), {strip: ["left", "bottom"]})
    print("wrote", out("Fig5_sentence_demo"))


if __name__ == "__main__":
    main()
