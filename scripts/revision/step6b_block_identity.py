"""Step 6b (ANALYSIS_PLAN_signal_search.md, post hoc): within-session recording-block identity.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/step6b_block_identity.py <bank_dir> <output_dir>
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location("s56", Path(__file__).with_name("steps5_6_synthetic.py"))
s56 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s56)
SEED, SUBJECTS = s56.SEED, s56.SUBJECTS
N_PERM = 100


def recall_cv_accuracy(X, files, recall):
    correct = 0
    for r in np.unique(recall):
        tr, te = recall != r, recall == r
        m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        correct += np.sum(m.fit(X[tr], files[tr]).predict(X[te]) == files[te])
    return correct / len(files)


def main(bank_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for subj in SUBJECTS:
        npz = Path(bank_dir) / f"{subj}_bank.npz"
        t = s56.row_tables(npz)
        recall = np.load(npz)["recall"]
        for ses in np.unique(t["session"]):
            m = t["session"] == ses
            X, files, rec = t["feats"][m], t["file"][m], recall[m]
            obs = recall_cv_accuracy(X, files, rec)
            null = np.array([recall_cv_accuracy(X, rng.permutation(files), rec) for _ in range(N_PERM)])
            rows.append({"subject": subj, "session": int(ses), "n_files": len(np.unique(files)),
                         "accuracy": obs, "chance": 1 / len(np.unique(files)),
                         "null_95pct": np.percentile(null, 95), "p_value": (np.sum(null >= obs) + 1) / (N_PERM + 1)})
        print(f"{subj} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "step6b_block_identity.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(df.groupby("subject").agg(mean_accuracy=("accuracy", "mean"), chance=("chance", "mean"),
                                    sessions_p_lt_05=("p_value", lambda p: f"{int((p < 0.05).sum())}/{len(p)}")).round(3))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
