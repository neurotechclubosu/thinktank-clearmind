"""Step 9 (ANALYSIS_PLAN_signal_search.md): planted articulatory signal -> minimum detectable SNR.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/step9_ground_truth.py <bank_dir> <output_dir>
Seeded (SEED).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.constants import FS_HZ  # noqa: E402
from src.revision.crosswalk import MANNER  # noqa: E402

SEED = 20261102
SUBJECTS = ("GTP000", "GTP003", "GTP004", "GTP007")
SNR_DB = (None, -30, -25, -20, -15, -10, -5, 0)  # None = no planted signal
N_PERM = 50
BANDS_HZ = ((4, 8), (8, 13), (13, 30), (30, 45))
UNIT = slice(125, 375)
CLASSES = sorted(set(MANNER))


def features(x):
    f, p = welch(x, fs=FS_HZ, nperseg=x.shape[1], axis=1)
    return np.concatenate([np.log(p[:, (f >= lo) & (f < hi)].sum(axis=1)) for lo, hi in BANDS_HZ], axis=1)


def accuracy(X, y, train_test):
    pred = np.empty_like(y)
    for tr, te in train_test:
        m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return balanced_accuracy_score(y, pred)


def splits(groups):
    return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in np.unique(groups)]


def permute_within_session(y, files, session, rng):
    yp = y.copy()
    for s in np.unique(session):
        idx = np.flatnonzero(session == s)
        uf = np.unique(files[idx])
        lab = {f: y[idx][files[idx] == f][0] for f in uf}
        perm = dict(zip(uf, rng.permutation([lab[f] for f in uf])))
        yp[idx] = [perm[f] for f in files[idx]]
    return yp


def main(bank_dir, out_dir, per_phoneme=False):
    """per_phoneme=True runs step P2: one planted pattern per phoneme (44 classes)."""
    global CLASSES
    if per_phoneme:
        CLASSES = list(range(44))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    patterns = {c: v / np.linalg.norm(v) for c, v in zip(CLASSES, rng.standard_normal((len(CLASSES), 16)))}
    bb, aa = butter(4, (8.0, 30.0), btype="bandpass", fs=FS_HZ)
    rows = []
    for subj in SUBJECTS:
        b = np.load(Path(bank_dir) / f"{subj}_bank.npz")
        units = b["imagery"][:, UNIT].astype(float)
        session, files, recall = b["session"], b["source_file"], b["recall"]
        y = (b["phoneme_index"].copy() if per_phoneme
             else np.array([CLASSES.index(MANNER[i]) for i in b["phoneme_index"]]))
        src = filtfilt(bb, aa, rng.standard_normal((len(units), units.shape[1])), axis=1)  # one draw per recall
        src /= src.std(axis=1, keepdims=True)
        planted_unit = src[:, :, None] * np.stack([patterns[CLASSES[c]] for c in y])[:, None, :]
        planted_unit /= np.sqrt(np.mean(planted_unit ** 2, axis=(1, 2), keepdims=True))
        unit_rms = np.sqrt(np.mean(units ** 2, axis=(1, 2), keepdims=True))
        cross, within = splits(session), [(np.flatnonzero(recall != r), np.flatnonzero(recall == r))
                                          for r in np.unique(recall)]
        prng = np.random.default_rng(SEED)
        for snr in SNR_DB:
            x = units if snr is None else units + planted_unit * unit_rms * 10 ** (snr / 20)
            X = features(x)
            obs_c, obs_w = accuracy(X, y, cross), accuracy(X, y, within)
            null_c = [accuracy(X, permute_within_session(y, files, session, prng), cross) for _ in range(N_PERM)]
            rows.append({"subject": subj, "snr_db": "none" if snr is None else snr,
                         "cross_session_acc": obs_c, "cross_null_95": np.percentile(null_c, 95),
                         "detected_cross_session": obs_c > np.percentile(null_c, 95),
                         "within_session_acc": obs_w, "chance": 1 / len(CLASSES)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / ("stepP2_per_phoneme.csv" if per_phoneme else "step9_ground_truth.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    det = df[df.snr_db != "none"].groupby("snr_db").detected_cross_session.sum()
    ok = [s for s, n in det.items() if n >= 3]
    print("\nsubjects detecting cross-session, per SNR:", det.to_dict())
    print("minimum detectable SNR (>= 3 of 4):", min(ok, key=float) if ok else "not reached")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    main(*args, per_phoneme="--per-phoneme" in sys.argv)
