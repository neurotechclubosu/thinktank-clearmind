"""Analyses C and D (ANALYSIS_PLAN_signal_search.md): leave-one-session-out binary decoding.

C: imagery (0.5-1.5 s) vs the 1 s wait before the same onset.
D: vowel/diphthong (indices 0-19) vs consonant (20-43), imagery 0.5-1.5 s.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/analysis_cd_decoding.py <bank_dir> <output_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.constants import FS_HZ  # noqa: E402

SEED = 20261102
N_PERM = 200
BANDS_HZ = ((4, 8), (8, 13), (13, 30), (30, 45))
N_VOWELS = 20  # recording indices 0-19 are monophthongs and diphthongs (src/revision/crosswalk.py)


def features(x):
    """(n, 250, 16) -> (n, 64) log band power after common average reference."""
    x = x - x.mean(axis=2, keepdims=True)
    f, p = welch(x, fs=FS_HZ, nperseg=x.shape[1], axis=1)
    return np.concatenate([np.log(p[:, (f >= lo) & (f < hi)].sum(axis=1)) for lo, hi in BANDS_HZ], axis=1)


def loso_score(X, y, groups):
    scores = []
    for g in np.unique(groups):
        train, test = groups != g, groups == g
        if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
            continue
        model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        model.fit(X[train], y[train])
        scores.append(balanced_accuracy_score(y[test], model.predict(X[test])))
    return float(np.mean(scores))


def run_c(b, rng):
    img = features(b["imagery"][:, 125:375].astype(float))
    base = features(b["baseline"].astype(float))
    n = len(img)
    X, y = np.concatenate([img, base]), np.r_[np.ones(n), np.zeros(n)]
    groups = np.r_[b["session"], b["session"]]
    observed = loso_score(X, y, groups)
    null = []
    for _ in range(N_PERM):  # swap the two windows of each recall at random
        flip = rng.random(n) < 0.5
        Xp = X.copy()
        Xp[:n][flip], Xp[n:][flip] = base[flip], img[flip]
        null.append(loso_score(Xp, y, groups))
    return observed, np.array(null)


def run_d(b, rng):
    X = features(b["imagery"][:, 125:375].astype(float))
    y = (b["phoneme_index"] < N_VOWELS).astype(int)
    groups, files = b["session"], b["source_file"]
    observed = loso_score(X, y, groups)
    null = []
    for _ in range(N_PERM):  # permute file-level labels within each session
        yp = y.copy()
        for s in np.unique(groups):
            uf = np.unique(files[groups == s])
            lab = {f: int(y[files == f][0]) for f in uf}
            perm = dict(zip(uf, rng.permutation([lab[f] for f in uf])))
            idx = np.flatnonzero(groups == s)
            yp[idx] = [perm[f] for f in files[idx]]
        null.append(loso_score(X, yp, groups))
    return observed, np.array(null)


def main(bank_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(Path(bank_dir).glob("*_bank.npz")):
        subject = path.name.split("_")[0]
        b = np.load(path)
        for name, fn in (("C imagery vs wait", run_c), ("D vowel vs consonant", run_d)):
            obs, null = fn(b, np.random.default_rng(SEED))
            rows.append({"analysis": name, "subject": subject, "balanced_accuracy": round(obs, 4),
                         "null_mean": round(null.mean(), 4), "null_95pct": round(np.percentile(null, 95), 4),
                         "p_value": round((np.sum(null >= obs) + 1) / (N_PERM + 1), 4)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "analysis_cd.csv", index=False)
    print(df.to_string(index=False))
    for name, g in df.groupby("analysis"):
        print(f"{name}: success criterion (p < 0.05 in >= 3 of 4): {int((g.p_value < 0.05).sum())} of {len(g)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
