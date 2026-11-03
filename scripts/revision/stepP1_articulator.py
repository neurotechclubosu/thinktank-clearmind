"""Step P1 (ANALYSIS_PLAN_signal_search.md): subvocal muscle activity by articulator.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/stepP1_articulator.py <bank_dir> <drives_npz> <output_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision.constants import CHANNEL_NAMES  # noqa: E402
from src.revision.crosswalk import IPA, MANNER  # noqa: E402

SEED = 20261102
N_BOOT = 2000
SUBJECTS = ("GTP000", "GTP003", "GTP004", "GTP007")
LATERAL = [CHANNEL_NAMES.index(c) for c in ("F7", "F8", "T3", "T4", "T5", "T6")]
LABIAL = {IPA.index(p) for p in ("p", "b", "m", "w", "f", "v")}
VOWEL = {i for i, m in enumerate(MANNER) if m in ("monophthong", "diphthong")}


def cluster_boot_diff(values, files, in_a, in_b, rng):
    fa, fb = np.unique(files[in_a]), np.unique(files[in_b])
    ga = [values[files == f] for f in fa]
    gb = [values[files == f] for f in fb]
    diffs = [np.mean(np.concatenate([ga[i] for i in rng.integers(0, len(ga), len(ga))]))
             - np.mean(np.concatenate([gb[i] for i in rng.integers(0, len(gb), len(gb))])) for _ in range(N_BOOT)]
    return values[in_a].mean() - values[in_b].mean(), *np.percentile(diffs, [2.5, 97.5])


def main(bank_dir, drives_npz, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dz = np.load(drives_npz)
    rows = []
    for subj in SUBJECTS:
        files = np.load(Path(bank_dir) / f"{subj}_bank.npz")["source_file"]
        ph = dz[f"{subj}/phoneme_index"]
        muscle = dz[f"{subj}/high"][:, LATERAL].mean(axis=1)
        consonant = ~np.isin(ph, list(VOWEL))
        labial = np.isin(ph, list(LABIAL))
        rng = np.random.default_rng(SEED)
        for name, a, b in (("labial_minus_other_consonants", labial, consonant & ~labial),
                           ("consonants_minus_vowels", consonant, ~consonant)):
            d, lo, hi = cluster_boot_diff(muscle, files, a, b, rng)
            rows.append({"subject": subj, "contrast": name, "diff_ln_ratio": d, "ci_low": lo, "ci_high": hi,
                         "excludes_zero": (lo > 0) or (hi < 0), "n_a": int(a.sum()), "n_b": int(b.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stepP1_articulator.csv", index=False)
    print(df.round(4).to_string(index=False))
    prim = df[df.contrast == "labial_minus_other_consonants"]
    sign = np.sign(prim.diff_ln_ratio)
    best = max((prim.excludes_zero & (sign == s)).sum() for s in (1, -1))
    print(f"\nprimary criterion (CI excludes 0, same sign, >= 3 of 4): {best} of 4")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
