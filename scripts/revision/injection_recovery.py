"""Injection-recovery: the smallest effect our analyses can detect in these recordings.

Known synthetic responses are added to the real cleaned recalls at controlled sizes, and the
same statistics as the pre-specified analyses are applied.

  Evoked: a visual P1/N1-like waveform (P1 +100 ms, N1 +170 ms), posterior-weighted topography,
          added to every recall at amplitude set by SNR_dB = 20*log10(peak amplitude / single-trial
          background RMS of posterior channels, 0-0.5 s, 1-30 Hz). Detection: analysis A statistic
          (peak GFP 50-300 ms vs sign-flip permutations), p < 0.05.
  Induced: an 8-30 Hz power decrease of a given fraction in the imagery window (all channels,
          implemented by subtracting a scaled band-passed copy). Detection: the equal-length
          alpha/beta drive (src/revision/drive.py) has a file-cluster-bootstrap 95% CI above 0.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/injection_recovery.py <bank_dir> <output_dir>
Seeded (SEED).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.constants import CHANNEL_NAMES, FS_HZ  # noqa: E402
from src.revision.drive import band_log_ratios, drives  # noqa: E402

SEED = 20261102
N_PERM = 200
N_BOOT = 1000
SNR_DB_GRID = (-35, -30, -25, -20, -15, -10, -5)
POWER_DROP_GRID = (0.02, 0.05, 0.10, 0.20, 0.30)
TOPO_WEIGHT = {"O1": 1.0, "O2": 1.0, "P3": 0.7, "P4": 0.7, "T5": 0.5, "T6": 0.5}
POSTERIOR = [CHANNEL_NAMES.index(c) for c in ("O1", "O2", "P3", "P4")]
PRE_S, POST_S = 0.3, 0.8


def vep_template():
    t_s = np.arange(-int(PRE_S * FS_HZ), int(POST_S * FS_HZ)) / FS_HZ
    wave = np.exp(-((t_s - 0.100) / 0.020) ** 2) - 1.4 * np.exp(-((t_s - 0.170) / 0.025) ** 2)
    topo = np.array([TOPO_WEIGHT.get(c, 0.1) for c in CHANNEL_NAMES])
    return t_s, wave[:, None] * topo[None, :] / np.abs(wave).max()


def evoked_epochs(b):
    """Continuous epochs -0.3..+0.8 s around onset, 1-30 Hz band-passed (before reference)."""
    x = np.concatenate([b["baseline"], b["imagery"]], axis=1).astype(float)
    bb, aa = butter(4, (1.0, 30.0), btype="bandpass", fs=FS_HZ)
    x = filtfilt(bb, aa, x, axis=1)
    on = b["baseline"].shape[1]
    return x[:, on - int(PRE_S * FS_HZ):on + int(POST_S * FS_HZ)]


def gfp_p_value(x, t_s, rng):
    x = x - x.mean(axis=2, keepdims=True)  # common average reference
    x = x - x[:, t_s < 0].mean(axis=1, keepdims=True)
    sel = (t_s >= 0.05) & (t_s <= 0.30)
    peak = lambda avg: avg.std(axis=-1)[..., sel].max(axis=-1)
    obs = peak(x.mean(axis=0))
    n = len(x)
    flat = x.reshape(n, -1)
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, n))
    null = peak((signs @ flat / n).reshape(N_PERM, *x.shape[1:]))
    return (np.sum(null >= obs) + 1) / (N_PERM + 1)


def induced_ci(b, drop, rng):
    img = b["imagery"].astype(float)
    if drop > 0:
        bb, aa = butter(4, (8.0, 30.0), btype="bandpass", fs=FS_HZ)
        img = img - (1 - np.sqrt(1 - drop)) * filtfilt(bb, aa, img, axis=1)
    d = drives(band_log_ratios(img, b["baseline"].astype(float)))["alpha_beta"].mean(axis=1)
    files = b["source_file"]
    groups = [d[files == f] for f in np.unique(files)]
    boots = [np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(N_BOOT)]
    return d.mean(), np.percentile(boots, 2.5)


def main(bank_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_s, template = vep_template()
    rows = []
    for path in sorted(Path(bank_dir).glob("*_bank.npz")):
        subject = path.name.split("_")[0]
        b = np.load(path)
        x = evoked_epochs(b)
        post_win = (t_s >= 0) & (t_s <= 0.5)
        noise_rms = np.sqrt(np.mean(x[:, post_win][:, :, POSTERIOR] ** 2))
        for snr_db in SNR_DB_GRID:
            amp = noise_rms * 10 ** (snr_db / 20)
            p = gfp_p_value(x + amp * template[None], t_s, np.random.default_rng(SEED))
            rows.append({"subject": subject, "test": "evoked", "size": snr_db, "unit": "SNR dB",
                         "detected": p < 0.05, "stat": p})
        for drop in (0.0,) + POWER_DROP_GRID:
            mean, lo = induced_ci(b, drop, np.random.default_rng(SEED))
            rows.append({"subject": subject, "test": "induced", "size": drop, "unit": "8-30 Hz power drop",
                         "detected": lo > 0, "stat": round(mean, 4)})
        print(subject, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "injection_recovery.csv", index=False)
    for test, g in df.groupby("test"):
        print(f"\n{test}: detected? (rows = size, columns = subject)")
        print(g.pivot(index="size", columns="subject", values="detected").to_string())
    for test, g in df.groupby("test"):
        thr = {s: (gg[gg.detected]["size"].min() if gg.detected.any() else None) for s, gg in g.groupby("subject")}
        print(f"{test}: smallest detected size per subject: {thr}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
