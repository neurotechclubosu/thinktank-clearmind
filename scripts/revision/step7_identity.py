"""Step 7 (ANALYSIS_PLAN_signal_search.md, with deviation 4): person identity in synthetic EEG.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/step7_identity.py <bank_dir> <round2_inputs_dir> <output_dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.revision import synthesis as S  # noqa: E402

spec = importlib.util.spec_from_file_location("s8", Path(__file__).with_name("step8_benchmark.py"))
s8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s8)
SEED, SUBJECTS = s8.SEED, s8.SUBJECTS
N_SEEDS, N_WINDOWS = 20, 600


def unit_feats(x):
    return s8.unit_features.__wrapped__(x) if hasattr(s8.unit_features, "__wrapped__") else raw_feats(x)


def raw_feats(x):
    from scipy.signal import welch
    f, p = welch(x, fs=250.0, nperseg=x.shape[1], axis=1)
    return np.concatenate([np.log(p[:, (f >= lo) & (f < hi)].sum(axis=1)) for lo, hi in ((4, 8), (8, 13), (13, 30), (30, 45))], axis=1)


def main(bank_dir, inputs_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lex = S.load_lexicon(Path(inputs_dir) / "pronunciations.json")
    sentences = json.loads((Path(inputs_dir) / "sentences.json").read_text(encoding="utf-8"))
    seqs = [S.phoneme_sequence(v["response"], lex) for v in sentences.values()]
    needed = {p for seq in seqs for w in seq for p in w}
    data = {}
    for s in SUBJECTS:
        npz = Path(bank_dir) / f"{s}_bank.npz"
        b = np.load(npz)
        test_ses = max(x for x in np.unique(b["session"]) if needed <= set(b["phoneme_index"][b["session"] == x].tolist()))
        units = b["imagery"][:, S.UNIT_OFFSET_SAMPLES:S.UNIT_OFFSET_SAMPLES + S.UNIT_SAMPLES].astype(float)
        data[s] = {"npz": npz, "test": test_ses, "session": b["session"], "units": units}
    X_tr = np.concatenate([raw_feats(d["units"][d["session"] != d["test"]]) for d in data.values()])
    y_tr = np.concatenate([np.full(int((d["session"] != d["test"]).sum()), i) for i, d in enumerate(data.values())])
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(X_tr, y_tr)
    rows = []
    for i, (s, d) in enumerate(data.items()):
        real = d["units"][d["session"] == d["test"]]
        bank = S.Bank(d["npz"], [d["test"]])
        edges, feats = s8.edge_info(d["units"]), s8.unit_features(d["units"])
        us_rows = [S.unit_selection_rows(seq, bank, feats, edges) for seq in seqs]
        streams = [S.synthesize(seq, bank, np.random.default_rng((SEED, k)), rows=us_rows[j]).eeg
                   for k in range(N_SEEDS) for j, seq in enumerate(seqs)]
        rng = np.random.default_rng(SEED)
        wins = []
        for _ in range(N_WINDOWS):
            st = streams[rng.integers(len(streams))]
            t0 = rng.integers(0, len(st) - S.UNIT_SAMPLES)
            wins.append(st[t0:t0 + S.UNIT_SAMPLES])
        acc_real = float(np.mean(clf.predict(raw_feats(real)) == i))
        acc_syn = float(np.mean(clf.predict(raw_feats(np.stack(wins))) == i))
        rows.append({"subject": s, "test_session": int(d["test"]), "acc_real_test_session": acc_real,
                     "acc_synthetic_windows": acc_syn, "chance": 0.25,
                     "meets_criterion": acc_syn > 0.25 and abs(acc_syn - acc_real) <= 0.05})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "step7_identity.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(f"\ncriterion (>= 3 of 4): {int(df.meets_criterion.sum())} of 4")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
