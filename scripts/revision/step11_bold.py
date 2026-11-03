"""Step 11a (ANALYSIS_PLAN_signal_search.md, with deviation 5): BOLD predicted from the recordings.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/step11_bold.py <bank_dir> <drives_npz> <output_dir>
Each recall block (5 recalls, 2 s demand each, 1.6 s zero demand between) -> balloon model ->
peak %BOLD, with seeded (gain, f_sig) draws. Also BOLD per unit sustained demand (for 11b).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.drive import demand, sample_mapping  # noqa: E402
from src.revision.hemodynamics import simulate_batch  # noqa: E402

SEED = 20261102
SUBJECTS = ("GTP000", "GTP003", "GTP004", "GTP007")
FS_HZ = 25.0
N_BLOCKS, N_DRAWS = 100, 500
RECALL_S, GAP_S, TAIL_S = 2.0, 1.6, 20.0
N_RECALLS = 5


def block_series(recall_demand):
    """recall_demand (n, 5) -> demand time series (n, T) at FS_HZ."""
    t = np.arange(int((N_RECALLS * (RECALL_S + GAP_S) + TAIL_S) * FS_HZ)) / FS_HZ
    x = np.zeros((len(recall_demand), len(t)))
    for k in range(N_RECALLS):
        on = (t >= k * (RECALL_S + GAP_S)) & (t < k * (RECALL_S + GAP_S) + RECALL_S)
        x[:, on] = recall_demand[:, k:k + 1]
    return x


def main(bank_dir, drives_npz, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dz = np.load(drives_npz)
    gain, f_sig = sample_mapping(N_DRAWS, SEED)
    rows = []
    for subj in SUBJECTS:
        files = np.load(Path(bank_dir) / f"{subj}_bank.npz")["source_file"]
        drive = dz[f"{subj}/alpha_beta"].mean(axis=1)
        uf = np.unique(files)
        pick = np.random.default_rng(SEED).choice(uf, min(N_BLOCKS, len(uf)), replace=False)
        blocks = np.stack([drive[files == f][:N_RECALLS] for f in pick])  # (n_blocks, 5)
        d = demand(blocks[:, None, :] * gain[None, :, None] * f_sig[None, :, None] / (0.41 * 0.8), 0.41, 0.8)
        series = block_series(d.reshape(-1, N_RECALLS))
        bold = 100 * simulate_batch(series, FS_HZ)["bold_frac"]
        peak = bold[:, : int(N_RECALLS * (RECALL_S + GAP_S) * FS_HZ) + int(8 * FS_HZ)]
        peak_abs = peak[np.arange(len(peak)), np.argmax(np.abs(peak), axis=1)]
        rows.append({"subject": subj, "n_blocks": len(pick), "median_peak_bold_pct": np.median(peak_abs),
                     "p2_5": np.percentile(peak_abs, 2.5), "p97_5": np.percentile(peak_abs, 97.5),
                     "share_positive": float(np.mean(peak_abs > 0)),
                     "median_abs_peak_bold_pct": np.median(np.abs(peak_abs))})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "step11a_predicted_bold.csv", index=False)
    print(df.round(3).to_string(index=False))
    # BOLD per sustained demand for the inverse (11b): same block timing, constant demand during recalls
    levels = np.array([0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30])
    b = 100 * simulate_batch(block_series(np.repeat(levels[:, None], N_RECALLS, axis=1)), FS_HZ)["bold_frac"].max(axis=1)
    curve = pd.DataFrame({"sustained_demand_frac": levels, "peak_bold_pct": b})
    curve.to_csv(out_dir / "step11_bold_vs_demand.csv", index=False)
    print("\npeak %BOLD for sustained demand during recalls:\n", curve.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
