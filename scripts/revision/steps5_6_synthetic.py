"""Steps 5 and 6 of ANALYSIS_PLAN_signal_search.md: synthetic vs real, and the null benchmark.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/steps5_6_synthetic.py <bank_dir> <round2_inputs_dir> <output_dir>
All randomness seeded from SEED.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision import synthesis as S  # noqa: E402
from src.revision.constants import FS_HZ  # noqa: E402
from src.revision.drive import band_log_ratios, demand, drives  # noqa: E402
from src.revision.hemodynamics import simulate  # noqa: E402

SEED = 20261102
SUBJECTS = ("GTP000", "GTP003", "GTP004", "GTP007")
N_SEEDS_STEP5, N_SEEDS_STEP6, N_PERM = 50, 100, 200
MAX_UNITS = 3000
BANDS_HZ = ((4, 8), (8, 13), (13, 30), (30, 45))
F_SIG, GAIN = 0.8, 0.41
HEMO_FS_HZ = 25.0
UNIT = slice(S.UNIT_OFFSET_SAMPLES, S.UNIT_OFFSET_SAMPLES + S.UNIT_SAMPLES)


# ---------- per-row precomputation ----------
def row_tables(npz):
    b = np.load(npz)
    img = b["imagery"][:, UNIT].astype(float)
    drive = drives(band_log_ratios(img, b["baseline"].astype(float)))["alpha_beta"].mean(axis=1)
    f, p = welch(img, fs=FS_HZ, nperseg=S.UNIT_SAMPLES, axis=1)
    feats = np.concatenate([np.log(p[:, (f >= lo) & (f < hi)].sum(axis=1)) for lo, hi in BANDS_HZ], axis=1)
    return {"drive": drive, "feats": feats, "session": b["session"], "file": b["source_file"]}


# ---------- step 5 metrics on stacks of 1 s windows (n, 250, 16) ----------
def mean_log_psd(w):
    f, p = welch(w, fs=FS_HZ, nperseg=S.UNIT_SAMPLES, axis=1)
    return np.log10(p[:, (f >= 1) & (f <= 45)]).mean(axis=0)


def short_band_sd(w):
    out = []
    for lo, hi in BANDS_HZ:
        bb, aa = butter(4, (lo, hi), btype="bandpass", fs=FS_HZ)
        x = filtfilt(bb, aa, w, axis=1) ** 2
        q = np.log10(x[:, :248].reshape(len(w), 4, 62, w.shape[2]).mean(axis=2) + 1e-12)  # 4 x 0.248 s
        out.append(q.reshape(-1, w.shape[2]).std(axis=0))
    return np.array(out)


def corr_triangle(w):
    c = np.mean([np.corrcoef(x.T) for x in w], axis=0)
    return c[np.triu_indices(c.shape[0], 1)]


def distances(a, b, drive_a, drive_b):
    return {"spectral_db": 10 * np.mean(np.abs(mean_log_psd(a) - mean_log_psd(b))),
            "temporal_sd": np.mean(np.abs(short_band_sd(a) - short_band_sd(b))),
            "spatial": 1 - np.corrcoef(corr_triangle(a), corr_triangle(b))[0, 1],
            "metabolic_pct": 100 * abs(np.mean(demand(drive_a, GAIN, F_SIG)) - np.mean(demand(drive_b, GAIN, F_SIG)))}


def synthetic_units(bank, seqs, n_seeds, rng):
    units, rows = [], []
    for seed in range(n_seeds):
        for seq in seqs:
            syn = S.synthesize(seq, bank, np.random.default_rng((SEED, seed)))
            for s in syn.segments:
                if s.kind == "phoneme":
                    units.append(syn.eeg[s.start:s.stop])
                    rows.append(s.recall_row)
    pick = rng.choice(len(units), min(MAX_UNITS, len(units)), replace=False)
    return np.stack([units[i] for i in pick]), np.array(rows)[pick]


def step5(bank_dir, seqs, tables):
    rows = []
    rng = np.random.default_rng(SEED)
    for i, subj in enumerate(SUBJECTS):
        t = tables[subj]
        held = t["session"].max()
        train_sessions = [s for s in np.unique(t["session"]) if s != held]
        imag = np.load(Path(bank_dir) / f"{subj}_bank.npz")["imagery"]
        real_rows = np.flatnonzero(t["session"] == held)
        real = imag[real_rows][:, UNIT].astype(float)
        syn, syn_rows = synthetic_units(S.Bank(Path(bank_dir) / f"{subj}_bank.npz", train_sessions), seqs,
                                        N_SEEDS_STEP5, rng)
        files = np.unique(t["file"][real_rows])
        odd = np.isin(t["file"][real_rows], files[0::2])
        other = SUBJECTS[(i + 1) % len(SUBJECTS)]
        flo, flo_rows = synthetic_units(S.Bank(Path(bank_dir) / f"{other}_bank.npz"), seqs, N_SEEDS_STEP5, rng)
        d_syn = distances(syn, real, t["drive"][syn_rows], t["drive"][real_rows])
        d_ceil = distances(real[odd], real[~odd], t["drive"][real_rows][odd], t["drive"][real_rows][~odd])
        d_floor = distances(flo, real, tables[other]["drive"][flo_rows], t["drive"][real_rows])
        for m in d_syn:
            span = d_floor[m] - d_ceil[m]
            rows.append({"subject": subj, "held_out_session": int(held), "metric": m,
                         "synthetic_vs_real": d_syn[m], "ceiling_real_vs_real": d_ceil[m],
                         "floor_other_subject": d_floor[m],
                         "consistency_index": (d_floor[m] - d_syn[m]) / span if span > 0 else np.nan})
        print(f"step 5 {subj} done", flush=True)
    return pd.DataFrame(rows)


# ---------- step 6 ----------
def sentence_outcomes(syn, drive_by_row):
    """Mean feature vector over phoneme units and mean modeled dCMRO2 (balloon, 25 Hz) over the stream."""
    step = int(FS_HZ / HEMO_FS_HZ)
    d = np.zeros(len(syn.eeg) // step)
    for s in syn.segments:
        if s.kind == "phoneme":
            d[s.start // step:s.stop // step] = demand(drive_by_row[s.recall_row], GAIN, F_SIG)
    return float(np.mean(simulate(d, HEMO_FS_HZ)["cmro2_rel"] - 1))


def step6(bank_dir, seqs, names, tables):
    acc_rows, met_rows = [], []
    for subj in SUBJECTS:
        t = tables[subj]
        bank = S.Bank(Path(bank_dir) / f"{subj}_bank.npz")
        for name, seq in zip(names, seqs):
            X, y, met = [], [], {"correct": [], "shuffled": [], "no_gaps": []}
            for seed in range(N_SEEDS_STEP6):
                for label, sq, gaps in (("correct", seq, True), ("shuffled", None, True), ("no_gaps", seq, False)):
                    rng = np.random.default_rng((SEED, seed))
                    if sq is None:
                        sq = S.shuffled(seq, np.random.default_rng((SEED, 10_000 + seed)))
                    syn = S.synthesize(sq, bank, rng, gaps=gaps)
                    met[label].append(sentence_outcomes(syn, t["drive"]))
                    if label != "no_gaps":
                        used = [s.recall_row for s in syn.segments if s.kind == "phoneme"]
                        X.append(t["feats"][used].mean(axis=0))
                        y.append(int(label == "correct"))
            X, y = np.array(X), np.array(y)
            obs = cv_accuracy(X, y)
            prng = np.random.default_rng(SEED)
            null = np.array([cv_accuracy(X, prng.permutation(y)) for _ in range(N_PERM)])
            acc_rows.append({"subject": subj, "sentence": name, "balanced_accuracy": obs,
                             "null_95pct": np.percentile(null, 95),
                             "p_value": (np.sum(null >= obs) + 1) / (N_PERM + 1)})
            for comp, a, b in (("correct_minus_shuffled", "correct", "shuffled"), ("gaps_minus_no_gaps", "correct", "no_gaps")):
                diff = 100 * (np.array(met[a]) - np.array(met[b]))
                met_rows.append({"subject": subj, "sentence": name, "comparison": comp,
                                 "mean_diff_pct": diff.mean(), "sim_interval_low": np.percentile(diff, 2.5),
                                 "sim_interval_high": np.percentile(diff, 97.5),
                                 "mean_dcmro2_correct_pct": 100 * np.mean(met["correct"])})
            print(f"step 6 {subj} {name} done", flush=True)
    return pd.DataFrame(acc_rows), pd.DataFrame(met_rows)


def cv_accuracy(X, y):
    preds = np.empty_like(y)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        preds[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return balanced_accuracy_score(y, preds)


def main(bank_dir, inputs_dir, out_dir):
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lex = S.load_lexicon(Path(inputs_dir) / "pronunciations.json")
    sentences = json.loads((Path(inputs_dir) / "sentences.json").read_text(encoding="utf-8"))
    names = list(sentences)
    seqs = [S.phoneme_sequence(sentences[k]["response"], lex) for k in names]
    tables = {s: row_tables(Path(bank_dir) / f"{s}_bank.npz") for s in SUBJECTS}

    s5 = step5(bank_dir, seqs, tables)
    s5.to_csv(out_dir / "step5_synthetic_vs_real.csv", index=False)
    acc, met = step6(bank_dir, seqs, names, tables)
    acc.to_csv(out_dir / "step6_null_decoding.csv", index=False)
    met.to_csv(out_dir / "step6_metabolic.csv", index=False)

    pd.set_option("display.width", 200)
    print(s5.round(4).to_string(index=False))
    ok = s5.groupby("metric").apply(lambda g: int((g.consistency_index >= 0.5).sum()), include_groups=False)
    print("\nstep 5 criterion (index >= 0.5 in >= 3 of 4), subjects meeting it per metric:\n", ok.to_string())
    print("\n", acc.round(4).to_string(index=False))
    print("\n", met.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
