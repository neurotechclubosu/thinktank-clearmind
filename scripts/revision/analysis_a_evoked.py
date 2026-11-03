"""Analysis A (ANALYSIS_PLAN_signal_search.md): visual evoked response at slide onset.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/analysis_a_evoked.py <bank_dir> <output_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.constants import CHANNEL_NAMES, FS_HZ  # noqa: E402

SEED = 20261102
N_PERM = 1000
PRE_S, POST_S = 0.3, 0.8
LOWPASS_HZ = 30.0
PEAK_WINDOW_S = (0.05, 0.30)


def epochs(b):
    """Continuous -1..+2 s epochs (baseline then imagery), CAR, 30 Hz low-pass, cropped and baseline-corrected."""
    x = np.concatenate([b["baseline"], b["imagery"]], axis=1).astype(float)
    x = x - x.mean(axis=2, keepdims=True)  # common average reference
    bb, aa = butter(4, LOWPASS_HZ, btype="lowpass", fs=FS_HZ)
    x = filtfilt(bb, aa, x, axis=1)
    onset = b["baseline"].shape[1]
    x = x[:, onset - int(PRE_S * FS_HZ):onset + int(POST_S * FS_HZ)]
    return x - x[:, :int(PRE_S * FS_HZ)].mean(axis=1, keepdims=True)


def peak_gfp(avg, sel):
    return (avg.std(axis=-1))[..., sel].max(axis=-1)


def main(bank_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t_s = np.arange(-int(PRE_S * FS_HZ), int(POST_S * FS_HZ)) / FS_HZ
    sel = (t_s >= PEAK_WINDOW_S[0]) & (t_s <= PEAK_WINDOW_S[1])
    rows, erps = [], {}
    for path in sorted(Path(bank_dir).glob("*_bank.npz")):
        subject = path.name.split("_")[0]
        x = epochs(np.load(path))
        n, nt, nc = x.shape
        avg = x.mean(axis=0)
        observed = peak_gfp(avg, sel)
        flat = x.reshape(n, -1)
        null = np.empty(N_PERM)
        for k in range(0, N_PERM, 100):
            signs = rng.choice([-1.0, 1.0], size=(100, n))
            null[k:k + 100] = peak_gfp((signs @ flat / n).reshape(100, nt, nc), sel)
        gfp = avg.std(axis=1)
        i_peak = np.flatnonzero(sel)[np.argmax(gfp[sel])]
        top = np.argsort(np.abs(avg[i_peak]))[::-1][:4]
        rows.append({"subject": subject, "n_trials": n, "peak_gfp": observed,
                     "null_95pct": np.percentile(null, 95), "p_value": (np.sum(null >= observed) + 1) / (N_PERM + 1),
                     "peak_latency_ms": round(1000 * t_s[i_peak]),
                     "top_channels": " ".join(CHANNEL_NAMES[i] for i in top)})
        erps[subject] = avg
    np.savez_compressed(out_dir / "erp_averages.npz", t_s=t_s, **erps)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "analysis_a.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nSuccess criterion (p < 0.05 in >= 3 of 4): {int((df.p_value < 0.05).sum())} of {len(df)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
