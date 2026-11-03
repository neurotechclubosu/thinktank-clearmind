"""Analysis B (ANALYSIS_PLAN_signal_search.md): event-locked time-frequency (ERSP) per subject.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/analysis_b_ersp.py <bank_dir> <output_dir>
"""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.constants import FS_HZ  # noqa: E402

SEED = 20261102
N_PERM = 1000
FREQS_HZ = np.arange(4.0, 41.0, 1.0)
DECIM = 5  # 50 Hz time resolution for the maps
BASELINE_S = (-0.8, -0.2)
TEST_S = (0.0, 1.8)
CLUSTER_P = 0.001
CHUNK = 100


def ersp_db(b):
    """Single-trial, channel-averaged dB power maps (n_trials, n_freqs, n_times) and times."""
    x = np.concatenate([b["baseline"], b["imagery"]], axis=1).astype(float)
    x = x - x.mean(axis=2, keepdims=True)  # common average reference
    x = np.transpose(x, (0, 2, 1))  # (trials, channels, times)
    t_s = (np.arange(x.shape[2]) - b["baseline"].shape[1])[::DECIM] / FS_HZ
    base = (t_s >= BASELINE_S[0]) & (t_s <= BASELINE_S[1])
    maps = []
    for k in range(0, len(x), CHUNK):
        p = mne.time_frequency.tfr_array_morlet(x[k:k + CHUNK], sfreq=FS_HZ, freqs=FREQS_HZ,
                                                n_cycles=FREQS_HZ / 2, output="power",
                                                decim=DECIM, verbose=False)
        # log first, then subtract the baseline mean of the logs: single-trial log power at one
        # time point vs log of a baseline *average* carries a -10*log10(e)*gamma_Euler (-2.5 dB)
        # bias (deviation 1 in the analysis plan)
        logp = 10 * np.log10(p)
        db = logp - logp[..., base].mean(axis=-1, keepdims=True)
        maps.append(db.mean(axis=1))  # channel average
    return np.concatenate(maps), t_s


def main(bank_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, means = [], {}
    for path in sorted(Path(bank_dir).glob("*_bank.npz")):
        subject = path.name.split("_")[0]
        maps, t_s = ersp_db(np.load(path))
        sel = (t_s >= TEST_S[0]) & (t_s <= TEST_S[1])
        data = np.transpose(maps[..., sel], (0, 2, 1))  # (trials, times, freqs) for MNE
        thresh = stats.t.ppf(1 - CLUSTER_P / 2, len(data) - 1)
        t_obs, clusters, p_vals, _ = mne.stats.permutation_cluster_1samp_test(
            data, threshold=thresh, n_permutations=N_PERM, tail=0, seed=SEED, out_type="mask", verbose=False)
        means[subject] = maps.mean(axis=0)
        sig = [(c, p) for c, p in zip(clusters, p_vals) if p < 0.05]
        desc = []
        for c, p in sig:
            ti, fi = np.nonzero(c)
            sign = "+" if t_obs[c].mean() > 0 else "-"
            desc.append(f"{sign}{FREQS_HZ[fi].min():.0f}-{FREQS_HZ[fi].max():.0f}Hz "
                        f"{t_s[sel][ti].min():.2f}-{t_s[sel][ti].max():.2f}s (p={p:.3f}, "
                        f"mean {data.mean(axis=0)[c].mean():+.2f} dB)")
        rows.append({"subject": subject, "n_trials": len(data), "n_sig_clusters": len(sig),
                     "clusters": "; ".join(desc) or "none"})
    np.savez_compressed(out_dir / "ersp_means.npz", t_s=t_s, freqs_hz=FREQS_HZ, **means)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "analysis_b.csv", index=False)
    pd.set_option("display.max_colwidth", 400)
    print(df.to_string(index=False))
    print(f"\nSuccess criterion (cluster in >= 3 of 4): {int((df.n_sig_clusters > 0).sum())} of {len(df)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
