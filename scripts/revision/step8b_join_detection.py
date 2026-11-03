"""Step 8b (ANALYSIS_PLAN_signal_search.md, post hoc): can a classifier tell joins from natural EEG?

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/step8b_join_detection.py <bank_dir> <round2_inputs_dir> <output_dir>
Uses only features that the unit-selection join cost does not use. Seeded.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import logm
from scipy.signal import butter, filtfilt, hilbert, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.revision import synthesis as S  # noqa: E402
from src.revision.constants import FS_HZ  # noqa: E402

spec = importlib.util.spec_from_file_location("s8", Path(__file__).with_name("step8_benchmark.py"))
s8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s8)
SEED, SUBJECTS, HALF, XFADE, N_SEEDS, MAX = s8.SEED, s8.SUBJECTS, s8.HALF, s8.XFADE, s8.N_SEEDS, s8.MAX_JOINS
BANDS_HZ = ((4, 8), (8, 13), (13, 30), (30, 45))


def hjorth(x):
    d1, d2 = np.diff(x, axis=1), np.diff(x, n=2, axis=1)
    act = x.var(axis=1)
    mob = np.sqrt(d1.var(axis=1) / act)
    comp = np.sqrt(d2.var(axis=1) / d1.var(axis=1)) / mob
    return np.log(act), mob, comp


def band_power(x):
    f, p = welch(x, fs=FS_HZ, nperseg=x.shape[1], axis=1)
    return np.stack([np.log(p[:, (f >= lo) & (f < hi)].sum(axis=1)) for lo, hi in BANDS_HZ], axis=1)


def log_cov(x):
    c = np.einsum("nti,ntj->nij", x - x.mean(axis=1, keepdims=True), x - x.mean(axis=1, keepdims=True)) / x.shape[1]
    c += 1e-6 * np.trace(c, axis1=1, axis2=2)[:, None, None] / c.shape[1] * np.eye(c.shape[1])
    return np.stack([logm(m).real for m in c])


def features(w):
    a, b = w[:, :HALF], w[:, HALF:]
    ha, hb = hjorth(a), hjorth(b)
    hj = np.concatenate([hb[i] - ha[i] for i in range(3)], axis=1)
    bp = (band_power(b) - band_power(a)).reshape(len(w), -1)
    cov = np.linalg.norm((log_cov(b) - log_cov(a)).reshape(len(w), -1), axis=1)[:, None]
    bb, aa = butter(4, (8.0, 13.0), btype="bandpass", fs=FS_HZ)
    ph = np.angle(hilbert(filtfilt(bb, aa, w, axis=1), axis=1))
    expected = 2 * (ph[:, HALF - 1] - ph[:, HALF - 2])  # phase advance predicted from the samples before
    jump = np.angle(np.exp(1j * (ph[:, HALF] - ph[:, HALF - 1] - expected / 2)))
    return np.concatenate([hj, bp, cov, np.median(np.abs(jump), axis=1)[:, None]], axis=1)


def cv_acc(X, y):
    pred = np.empty_like(y)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return balanced_accuracy_score(y, pred)


def main(bank_dir, inputs_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lex = S.load_lexicon(Path(inputs_dir) / "pronunciations.json")
    sentences = json.loads((Path(inputs_dir) / "sentences.json").read_text(encoding="utf-8"))
    seqs = [S.phoneme_sequence(v["response"], lex) for v in sentences.values()]
    rows = []
    for subj in SUBJECTS:
        bank = S.Bank(Path(bank_dir) / f"{subj}_bank.npz")
        units = bank.imagery[:, S.UNIT_OFFSET_SAMPLES:S.UNIT_OFFSET_SAMPLES + S.UNIT_SAMPLES].astype(float)
        edges, feats = s8.edge_info(units), s8.unit_features(units)
        us_rows = [S.unit_selection_rows(seq, bank, feats, edges) for seq in seqs]
        natural = bank.imagery[:, 250 - HALF:250 + HALF].astype(float)
        Xn = features(natural)
        makers = {
            "random_waitgaps": (lambda seq, i, rng: S.synthesize(seq, bank, rng), 0),
            "unit_selection": (lambda seq, i, rng: S.synthesize(seq, bank, rng, rows=us_rows[i]), 0),
            "unit_selection_xfade": (lambda seq, i, rng: S.synthesize(seq, bank, rng, rows=us_rows[i], xfade_samples=XFADE), XFADE),
        }
        for name, (make, xf) in makers.items():
            wins = []
            for seed in range(N_SEEDS):
                for i, seq in enumerate(seqs):
                    wins += s8.joins_of(make(seq, i, np.random.default_rng((SEED, seed))), xf)
            wins = np.stack(wins).astype(float)
            if len(wins) > MAX:
                wins = wins[np.random.default_rng(SEED).choice(len(wins), MAX, replace=False)]
            X = np.concatenate([Xn, features(wins)])
            y = np.r_[np.zeros(len(Xn), int), np.ones(len(wins), int)]
            rows.append({"subject": subj, "strategy": name, "balanced_accuracy": cv_acc(X, y),
                         "n_natural": len(Xn), "n_joins": len(wins)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "step8b_join_detection.csv", index=False)
    piv = df.pivot(index="subject", columns="strategy", values="balanced_accuracy")
    print(piv.round(3).to_string())
    closer = (np.abs(piv["unit_selection"] - 0.5) < np.abs(piv["random_waitgaps"] - 0.5)).sum()
    print(f"\ncriterion (unit selection closer to 0.5 than random in >= 3 of 4): {closer} of {len(piv)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
