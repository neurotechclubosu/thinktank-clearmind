"""Imagery vs rest: neural drive per recall, summarized per subject (the unit of analysis).

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/imagery_vs_rest.py <bank_dir> <output_dir>

Writes drives.npz (per-recall, per-channel band log-ratios and drives) and
imagery_vs_rest.csv (per subject x drive: mean over recalls of the channel-mean drive,
95% cluster-bootstrap interval resampling source files within subject, share of recalls > 0,
session-level means). Also prints a muscle check: correlation of gamma with the 65-115 Hz
muscle-sensitive band, and gamma topography (temporal/frontal-lateral vs posterior).
Bootstrap is seeded (BOOTSTRAP_SEED).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.constants import CHANNEL_NAMES  # noqa: E402
from src.revision.drive import band_log_ratios, drives  # noqa: E402

BOOTSTRAP_SEED = 20261102
N_BOOTSTRAP = 2000
LATERAL = ("F7", "F8", "T3", "T4", "T5", "T6")  # nearest jaw/temporalis muscles
POSTERIOR = ("P3", "P4", "O1", "O2")


def cluster_bootstrap(values, clusters, rng):
    ids = np.unique(clusters)
    groups = [values[clusters == c] for c in ids]
    means = [np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(N_BOOTSTRAP)]
    return np.percentile(means, [2.5, 97.5])


def main(bank_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows, store = [], {}
    lat = [CHANNEL_NAMES.index(c) for c in LATERAL]
    post = [CHANNEL_NAMES.index(c) for c in POSTERIOR]
    for path in sorted(Path(bank_dir).glob("*_bank.npz")):
        subject = path.name.split("_")[0]
        b = np.load(path)
        ratios = band_log_ratios(b["imagery"].astype(float), b["baseline"].astype(float))
        drv = drives(ratios)
        store.update({f"{subject}/{k}": v for k, v in {**ratios, **drv}.items()})
        store[f"{subject}/session"] = b["session"]
        store[f"{subject}/phoneme_index"] = b["phoneme_index"]
        files, session = b["source_file"], b["session"]
        for name, d in drv.items():
            per_recall = d.mean(axis=1)  # channel mean
            lo, hi = cluster_bootstrap(per_recall, files, rng)
            rows.append({"subject": subject, "drive": name, "mean": per_recall.mean(),
                         "ci_low": lo, "ci_high": hi, "share_positive": (per_recall > 0).mean(),
                         "n_recalls": len(per_recall),
                         "session_means": " ".join(f"{per_recall[session == s].mean():+.3f}"
                                                   for s in np.unique(session))})
        g, h = ratios["gamma"].mean(axis=1), ratios["high"].mean(axis=1)
        print(f"{subject} muscle check: corr(gamma, 65-115 Hz) = {np.corrcoef(g, h)[0, 1]:.2f}; "
              f"gamma lateral {ratios['gamma'][:, lat].mean():+.3f} vs posterior {ratios['gamma'][:, post].mean():+.3f}")
    np.savez_compressed(out_dir / "drives.npz", **store)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "imagery_vs_rest.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
