"""Step 8 (ANALYSIS_PLAN_signal_search.md): synthesis strategies vs natural continuity at joins.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/step8_benchmark.py <bank_dir> <round2_inputs_dir> <output_dir>
Seeded (SEED).
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision import synthesis as S  # noqa: E402
from src.revision.constants import FS_HZ  # noqa: E402

SEED = 20261102
SUBJECTS = ("GTP000", "GTP003", "GTP004", "GTP007")
N_SEEDS = 20
HALF = 125  # 0.5 s each side of a join
XFADE = 12  # 48 ms at 250 Hz
V1_GAP_PHONEMES = (39, 40, 41, 42, 43)
BANDS_HZ = ((4, 8), (8, 13), (13, 30), (30, 45))
MAX_JOINS = 3000


def log_psd(x):
    f, p = welch(x, fs=FS_HZ, nperseg=x.shape[-2], axis=-2)
    return np.log10(p[..., (f >= 2) & (f <= 45), :]).mean(axis=-1)  # channel-averaged, (..., n_freq)


def join_stats(windows, step_sd):
    """windows (n, 2*HALF, ch) centred on the join -> amplitude-step z and spectral change."""
    d = np.diff(windows, axis=1)
    j = HALF - 1  # difference across the join
    rest = np.delete(d, j, axis=1)
    local_sd = 1.4826 * np.median(np.abs(rest - np.median(rest, axis=1, keepdims=True)), axis=1)
    step = np.median(np.abs(d[:, j]) / np.where(local_sd > 0, local_sd, step_sd), axis=1)
    spec = np.mean(np.abs(log_psd(windows[:, :HALF]) - log_psd(windows[:, HALF:])), axis=1)
    return step, spec


def edge_info(units):
    f, p = welch(units, fs=FS_HZ, nperseg=HALF, axis=1)
    sel = (f >= 2) & (f <= 45)
    head = np.log10(welch(units[:, :HALF], fs=FS_HZ, nperseg=HALF, axis=1)[1][:, sel]).mean(axis=2)
    tail = np.log10(welch(units[:, -HALF:], fs=FS_HZ, nperseg=HALF, axis=1)[1][:, sel]).mean(axis=2)
    d = np.diff(units, axis=1).reshape(-1, units.shape[2])
    step_sd = 1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0)
    return {"head": head, "tail": tail, "first": units[:, 0], "last": units[:, -1], "step_sd": step_sd}


def unit_features(units):
    f, p = welch(units, fs=FS_HZ, nperseg=units.shape[1], axis=1)
    x = np.concatenate([np.log(p[:, (f >= lo) & (f < hi)].sum(axis=1)) for lo, hi in BANDS_HZ], axis=1)
    return (x - x.mean(axis=0)) / x.std(axis=0)


def joins_of(syn, xfade):
    out = []
    segs = syn.segments
    for a, b in zip(segs, segs[1:]):
        if a.kind == b.kind == "phoneme" and b.start < a.stop + 1:  # consecutive phonemes in a word
            c = b.start + xfade // 2
            if c - HALF >= 0 and c + HALF <= len(syn.eeg):
                out.append(syn.eeg[c - HALF:c + HALF])
    return out


def main(bank_dir, inputs_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lex = S.load_lexicon(Path(inputs_dir) / "pronunciations.json")
    sentences = json.loads((Path(inputs_dir) / "sentences.json").read_text(encoding="utf-8"))
    seqs = [S.phoneme_sequence(v["response"], lex) for v in sentences.values()]
    rows = []
    for subj in SUBJECTS:
        npz = Path(bank_dir) / f"{subj}_bank.npz"
        bank = S.Bank(npz)
        units = bank.imagery[:, S.UNIT_OFFSET_SAMPLES:S.UNIT_OFFSET_SAMPLES + S.UNIT_SAMPLES].astype(float)
        edges, feats = edge_info(units), unit_features(units)
        v1_bank = copy.copy(bank)
        v1_bank.waits = [(int(r), bank.imagery[r]) for r in np.flatnonzero(np.isin(bank.phoneme_index, V1_GAP_PHONEMES))]
        ref = bank.imagery[:, 250 - HALF:250 + HALF].astype(float)  # natural continuity at the imagery midpoint
        ref_step, ref_spec = join_stats(ref, edges["step_sd"])
        us_rows = [S.unit_selection_rows(seq, bank, feats, edges) for seq in seqs]
        strategies = {
            "v1_microgaps": lambda seq, i, rng: S.synthesize(seq, v1_bank, rng),
            "random_concat": lambda seq, i, rng: S.synthesize(seq, bank, rng, gaps=False),
            "random_waitgaps": lambda seq, i, rng: S.synthesize(seq, bank, rng),
            "unit_selection": lambda seq, i, rng: S.synthesize(seq, bank, rng, rows=us_rows[i]),
            "unit_selection_xfade": lambda seq, i, rng: S.synthesize(seq, bank, rng, rows=us_rows[i], xfade_samples=XFADE),
        }
        for name, make in strategies.items():
            wins = []
            for seed in range(N_SEEDS):
                for i, seq in enumerate(seqs):
                    syn = make(seq, i, np.random.default_rng((SEED, seed)))
                    wins += joins_of(syn, XFADE if name.endswith("xfade") else 0)
            wins = np.stack(wins)
            if len(wins) > MAX_JOINS:
                wins = wins[np.random.default_rng(SEED).choice(len(wins), MAX_JOINS, replace=False)]
            step, spec = join_stats(wins.astype(float), edges["step_sd"])
            rows.append({"subject": subj, "strategy": name, "n_joins": len(wins),
                         "ks_step": ks_2samp(step, ref_step).statistic, "ks_spectral": ks_2samp(spec, ref_spec).statistic,
                         "median_step": np.median(step), "ref_median_step": np.median(ref_step),
                         "median_spectral": np.median(spec), "ref_median_spectral": np.median(ref_spec)})
        print(f"{subj} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "step8_benchmark.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))
    best = df.loc[df.groupby("subject").ks_step.idxmin(), ["subject", "strategy"]]
    print("\nlowest primary KS per subject:\n", best.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
