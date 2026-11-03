"""Steps 5b (same-session synthesis) and 5c (session-aligned synthesis), ANALYSIS_PLAN_signal_search.md.

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/steps5bc_session.py <bank_dir> <round2_inputs_dir> <step5_csv> <output_dir>
Reuses the step 5 metrics from steps5_6_synthetic.py. Seeded.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.revision import alignment as AL  # noqa: E402
from src.revision import synthesis as S  # noqa: E402
from src.revision.drive import band_log_ratios, drives  # noqa: E402

spec = importlib.util.spec_from_file_location("s56", Path(__file__).with_name("steps5_6_synthetic.py"))
s56 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s56)
SEED, SUBJECTS, UNIT = s56.SEED, s56.SUBJECTS, s56.UNIT


def restrict(bank, rows_allowed):
    allowed = set(rows_allowed.tolist())
    bank.by_phoneme = {i: np.array([r for r in rows if r in allowed], int) for i, rows in bank.by_phoneme.items()}
    return bank


def unit_drive(units, baselines):
    return drives(band_log_ratios(units, baselines))["alpha_beta"].mean(axis=1)


def session_references(npz):
    b = np.load(npz)
    bounds, wait, wses = b["wait_bounds"], b["wait_eeg"], b["wait_session"]
    refs = {}
    for s in np.unique(wses):
        wins = [wait[bounds[k]:bounds[k] + S.UNIT_SAMPLES] for k in np.flatnonzero(wses == s)
                if bounds[k + 1] - bounds[k] >= S.UNIT_SAMPLES]
        refs[int(s)] = AL.reference_covariance(np.stack(wins).astype(float))
    return refs


def run(bank_dir, seqs, tables, step5):
    rows = []
    rng = np.random.default_rng(SEED)
    for i, subj in enumerate(SUBJECTS):
        npz = Path(bank_dir) / f"{subj}_bank.npz"
        b = np.load(npz)
        t = tables[subj]
        held = int(t["session"].max())
        recall = b["recall"]
        img, base = b["imagery"], b["baseline"]
        in_held = t["session"] == held

        # ---- 5b: same session, recalls 1,3,5 -> synthetic; 2,4 -> real reference
        needed = {p for seq in seqs for w in seq for p in w}
        held_b = max(s for s in np.unique(t["session"])
                     if needed <= set(b["phoneme_index"][t["session"] == s].tolist()))
        in_b = t["session"] == held_b
        src_rows = np.flatnonzero(in_b & np.isin(recall, (1, 3, 5)))
        ref_rows = np.flatnonzero(in_b & np.isin(recall, (2, 4)))
        bank_b = restrict(S.Bank(npz, [held_b]), src_rows)
        syn_b, syn_b_rows = s56.synthetic_units(bank_b, seqs, s56.N_SEEDS_STEP5, rng)
        real_b = img[ref_rows][:, UNIT].astype(float)
        d = {"5b_same_session": s56.distances(syn_b, real_b, t["drive"][syn_b_rows], t["drive"][ref_rows]),
             "5b_ceiling": s56.distances(img[src_rows][:, UNIT].astype(float), real_b,
                                         t["drive"][src_rows], t["drive"][ref_rows])}

        # ---- 5c: other sessions, re-coloured to the held-out session (wait-EEG references)
        refs = session_references(npz)
        train = [s for s in refs if s != held]
        syn_c, syn_c_rows = s56.synthetic_units(S.Bank(npz, train), seqs, s56.N_SEEDS_STEP5, rng)
        A = {s: AL.transport(refs[s], refs[held]) for s in train}
        src_ses = t["session"][syn_c_rows]
        aligned = np.empty_like(syn_c)
        aligned_base = np.empty((len(syn_c_rows), base.shape[1], base.shape[2]))
        for s in train:
            m = src_ses == s
            aligned[m] = AL.apply(syn_c[m], A[s])
            aligned_base[m] = AL.apply(base[syn_c_rows[m]].astype(float), A[s])
        real_rows = np.flatnonzero(in_held)
        real = img[real_rows][:, UNIT].astype(float)
        d["5c_aligned"] = s56.distances(aligned, real, unit_drive(aligned, aligned_base), t["drive"][real_rows])

        for metric in d["5c_aligned"]:
            s5 = step5[(step5.subject == subj) & (step5.metric == metric)].iloc[0]
            ceil5, floor5 = s5.ceiling_real_vs_real, s5.floor_other_subject
            span5 = floor5 - ceil5
            idx = lambda v, c, f: (f - v) / (f - c) if f - c > 0 else np.nan
            rows.append({"subject": subj, "metric": metric,
                         "step5_unaligned": s5.synthetic_vs_real, "step5_index": s5.consistency_index,
                         "5c_aligned": d["5c_aligned"][metric], "5c_index": idx(d["5c_aligned"][metric], ceil5, floor5),
                         "5b_same_session": d["5b_same_session"][metric], "5b_ceiling": d["5b_ceiling"][metric],
                         "5b_index": idx(d["5b_same_session"][metric], d["5b_ceiling"][metric], floor5)})
        print(f"{subj} done", flush=True)
    return pd.DataFrame(rows)


def main(bank_dir, inputs_dir, step5_csv, out_dir):
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lex = S.load_lexicon(Path(inputs_dir) / "pronunciations.json")
    sentences = json.loads((Path(inputs_dir) / "sentences.json").read_text(encoding="utf-8"))
    seqs = [S.phoneme_sequence(v["response"], lex) for v in sentences.values()]
    tables = {s: s56.row_tables(Path(bank_dir) / f"{s}_bank.npz") for s in SUBJECTS}
    df = run(bank_dir, seqs, tables, pd.read_csv(step5_csv))
    df.to_csv(out_dir / "steps5bc_session.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))
    for col in ("5b_index", "5c_index"):
        print(f"\n{col} >= 0.5 per metric (criterion: >= 3 of 4):")
        print(df.groupby("metric")[col].apply(lambda s: int((s >= 0.5).sum())).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
