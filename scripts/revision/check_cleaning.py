"""Estimate the comb fundamental per subject and verify cleaning on every usable recording.

Usage (from repo root):
    python -I scripts/revision/check_cleaning.py <audit_manifest.csv> <output_dir>
Writes comb_fundamentals.csv and cleaning_check.csv; prints a per-subject summary.
Deterministic: no randomness.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision import bank, preprocess  # noqa: E402
from src.revision.constants import FS_HZ, LINE_FREQ_HZ  # noqa: E402

GAMMA_LOW_HZ, GAMMA_HIGH_HZ = 30.0, 100.0
LINE_HALFWIDTH_HZ = 0.3
WELCH_NPERSEG = 1000  # 4 s -> 0.25 Hz resolution


def line_share(x, comb_hz):
    """Share of 30-100 Hz power within +-0.3 Hz of comb harmonics or 60 Hz (median over channels)."""
    f_hz, p = welch(x, fs=FS_HZ, nperseg=WELCH_NPERSEG, axis=0)
    p = np.median(p, axis=1)
    gamma = (f_hz >= GAMMA_LOW_HZ) & (f_hz <= GAMMA_HIGH_HZ)
    lines = np.zeros_like(gamma)
    for h in list(preprocess.comb_harmonics_hz(comb_hz)) + [LINE_FREQ_HZ]:
        lines |= np.abs(f_hz - h) <= LINE_HALFWIDTH_HZ
    return p[gamma & lines].sum() / p[gamma].sum(), (gamma & lines).sum() / gamma.sum()


def main(manifest_csv, out_dir):
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = bank.usable_files(manifest_csv)
    raw = {}
    for p in files:
        rec = bank.load(p)
        raw[p] = (rec.subject, rec.onsets, rec.eeg)

    # one fundamental per subject x session: the comb drifts between sessions (GTP003 residual 13% per-subject)
    fundamentals = {}
    for key in sorted({(s, bank.parse_name(p)[2]) for p, (s, _, _) in raw.items()}):
        hp = [preprocess.highpass(e) for p, (s, _, e) in raw.items() if (s, bank.parse_name(p)[2]) == key]
        fundamentals[key] = preprocess.estimate_comb_fundamental_hz(hp)
    pd.Series(fundamentals, name="comb_fundamental_hz").rename_axis(["subject", "session"]).to_csv(
        out_dir / "comb_fundamentals.csv")

    rows = []
    for p, (subject, onsets, eeg) in raw.items():
        comb_hz = fundamentals[(subject, bank.parse_name(p)[2])]
        lo, hi = onsets[0], onsets[-1] + bank.IMAGERY_SAMPLES
        before, chance = line_share(preprocess.highpass(eeg)[lo:hi], comb_hz)
        after, _ = line_share(preprocess.clean(eeg, comb_hz)[lo:hi], comb_hz)
        mask = preprocess.glitch_mask(eeg)
        rows.append({"file": p.name, "subject": subject, "line_share_before": before,
                     "line_share_after": after, "line_share_chance": chance,
                     "glitch_sample_share": mask.mean(),
                     "glitch_sample_share_in_imagery": np.mean([mask[s:s + bank.IMAGERY_SAMPLES].mean()
                                                                for s in onsets])})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cleaning_check.csv", index=False)
    summary = df.groupby("subject")[["line_share_before", "line_share_after", "line_share_chance",
                                     "glitch_sample_share"]].median()
    print(summary.round(4).to_string())
    print("\ncomb fundamental by session (Hz):")
    print(pd.Series(fundamentals).unstack().round(4).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
