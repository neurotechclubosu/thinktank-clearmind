"""Build the cleaned, marker-locked recall bank: one .npz per subject.

Usage (from the thinktank_revision folder, so manifest paths resolve):
    python -I code/scripts/revision/build_bank.py <audit_manifest.csv> <comb_fundamentals.csv> <output_dir>

Each file is cleaned whole (high-pass + comb/mains notches at its session's comb
fundamental) before windows are cut, so filter edges never touch a window.

Per-subject npz contents (float32 EEG in raw file units; scaling unverified):
    imagery       (n_recalls, 500, 16)   2 s from each onset marker
    baseline      (n_recalls, 250, 16)   1 s of wait screen before each onset
    phoneme_index, session, recall       (n_recalls,) int
    source_file                          (n_recalls,) str
    wait_eeg      (n_wait_samples, 16)   all inter-recall wait segments, concatenated
    wait_bounds   (n_waits + 1,)         segment k = wait_eeg[wait_bounds[k]:wait_bounds[k+1]]
    wait_session, wait_phoneme_index     (n_waits,) int: provenance of each wait segment
Deterministic: no randomness.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision import bank, preprocess  # noqa: E402


def main(manifest_csv, fundamentals_csv, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comb = pd.read_csv(fundamentals_csv).set_index(["subject", "session"])["comb_fundamental_hz"]
    per_subject = {}
    for p in bank.usable_files(manifest_csv):
        subject, _, session = bank.parse_name(p)
        f0_hz = float(comb.loc[(subject, session)])
        rec = bank.load(p, transform=lambda x, f0=f0_hz: preprocess.clean(x, f0))
        d = per_subject.setdefault(subject, {k: [] for k in (
            "imagery", "baseline", "phoneme_index", "session", "recall", "file",
            "waits", "wait_session", "wait_phoneme_index")})
        n = len(rec.onsets)
        d["imagery"].append(rec.imagery_windows())
        d["baseline"].append(rec.baseline_windows())
        d["phoneme_index"] += [rec.phoneme_index] * n
        d["session"] += [rec.session] * n
        d["recall"] += list(range(1, n + 1))
        d["file"] += [p.name] * n
        for w in rec.wait_segments():
            d["waits"].append(w)
            d["wait_session"].append(rec.session)
            d["wait_phoneme_index"].append(rec.phoneme_index)

    for subject, d in sorted(per_subject.items()):
        bounds = np.concatenate([[0], np.cumsum([len(w) for w in d["waits"]])])
        np.savez_compressed(
            out_dir / f"{subject}_bank.npz",
            imagery=np.concatenate(d["imagery"]).astype(np.float32),
            baseline=np.concatenate(d["baseline"]).astype(np.float32),
            phoneme_index=np.array(d["phoneme_index"]), session=np.array(d["session"]),
            recall=np.array(d["recall"]), source_file=np.array(d["file"]),
            wait_eeg=np.concatenate(d["waits"]).astype(np.float32), wait_bounds=bounds,
            wait_session=np.array(d["wait_session"]),
            wait_phoneme_index=np.array(d["wait_phoneme_index"]))
        print(f"{subject}: {len(d['file'])} recalls, {len(d['waits'])} wait segments "
              f"({bounds[-1] / 250:.0f} s of wait EEG), sessions {sorted(set(d['session']))}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
