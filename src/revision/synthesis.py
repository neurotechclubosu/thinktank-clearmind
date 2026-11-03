"""Text -> phoneme recordings -> synthetic sentence EEG, with full provenance.

Units: each phoneme contributes one recorded recall cut to UNIT_SAMPLES from the centre of
its 2 s imagery window (0.5-1.5 s, avoiding the onset transient, as in Aniket's v1.27 analysis).
Word gaps: John's pseudorandom gaps, now seeded and drawn from recorded inter-recall wait EEG
(v1 drew them from files 39-43, which are the /ŋ r l w j/ recordings). Gap length is 1 or 2 s
with equal probability, as in v1.

Every sample of the output is traceable to (source file, session, recall, sample offset).
All randomness comes from the `rng` passed in.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .constants import FS_HZ
from .crosswalk import N_PHONEMES, arpabet_to_index

UNIT_OFFSET_SAMPLES = int(0.5 * FS_HZ)  # start of the central window within the 2 s recall
UNIT_SAMPLES = int(1.0 * FS_HZ)
GAP_CHOICES_SAMPLES = (int(1.0 * FS_HZ), int(2.0 * FS_HZ))
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load_lexicon(path):
    """Frozen CMUdict subset (Aniket's v1.27 inputs/pronunciations.json): word -> ARPAbet with stress."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["lexicon"]


def words(text):
    return WORD_RE.findall(text.lower().replace("’", "'"))


def phoneme_sequence(text, lexicon):
    """List of words, each a list of recording indices (stress-aware crosswalk)."""
    return [[arpabet_to_index(p) for p in lexicon[w]] for w in words(text)]


@dataclass
class Segment:
    kind: str  # "phoneme" or "gap"
    start: int  # sample index in the synthetic stream
    stop: int
    phoneme_index: int = -1
    recall_row: int = -1  # row in the subject bank (phoneme) or wait-segment number (gap)
    source_offset: int = 0  # start sample within the source window


@dataclass
class Synthetic:
    subject: str
    eeg: np.ndarray  # (n_samples, 16)
    segments: list = field(default_factory=list)


class Bank:
    """Subject bank (from scripts/revision/build_bank.py), optionally restricted to some sessions."""

    def __init__(self, npz_path, sessions=None):
        b = np.load(npz_path)
        keep = np.ones(len(b["session"]), bool) if sessions is None else np.isin(b["session"], sessions)
        self.subject = Path(npz_path).name.split("_")[0]
        self.rows = np.flatnonzero(keep)
        self.imagery = b["imagery"]
        self.phoneme_index = b["phoneme_index"]
        self.session = b["session"]
        self.source_file = b["source_file"]
        wait_session, bounds, wait_eeg = b["wait_session"], b["wait_bounds"], b["wait_eeg"]  # decompress once
        wkeep = np.ones(len(wait_session), bool) if sessions is None else np.isin(wait_session, sessions)
        self.waits = [(k, wait_eeg[bounds[k]:bounds[k + 1]]) for k in np.flatnonzero(wkeep)
                      if bounds[k + 1] - bounds[k] >= UNIT_SAMPLES]
        self.by_phoneme = {i: self.rows[self.phoneme_index[self.rows] == i] for i in range(N_PHONEMES)}

    def unit(self, row):
        return self.imagery[row, UNIT_OFFSET_SAMPLES:UNIT_OFFSET_SAMPLES + UNIT_SAMPLES].astype(float)


def _gap(bank, n_samples, rng):
    """n_samples of recorded wait EEG, built from 1 s pieces of randomly chosen wait segments."""
    pieces, info = [], []
    for _ in range(n_samples // UNIT_SAMPLES):
        k, w = bank.waits[rng.integers(len(bank.waits))]
        off = int(rng.integers(0, len(w) - UNIT_SAMPLES + 1))
        pieces.append(w[off:off + UNIT_SAMPLES].astype(float))
        info.append((k, off))
    return pieces, info


def synthesize(seq, bank, rng, gaps=True, select=None, rows=None, xfade_samples=0):
    """Build a synthetic stream for a phoneme sequence (list of words of recording indices).

    select(bank, phoneme_index, previous_unit, rng) -> bank row; default = uniform random recall.
    rows: optional precomputed bank rows, one list per word (e.g. from unit_selection_rows);
          overrides `select`.
    xfade_samples: raised-cosine overlap-add between consecutive phonemes of a word (0 = butt joins).
    """
    select = select or (lambda b, i, prev, r: b.by_phoneme[i][r.integers(len(b.by_phoneme[i]))])
    parts, segs, t, prev = [], [], 0, None
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(xfade_samples) + 0.5) / max(xfade_samples, 1))
    for w_i, word in enumerate(seq):
        if gaps and w_i > 0:
            pieces, info = _gap(bank, GAP_CHOICES_SAMPLES[rng.integers(2)], rng)
            for piece, (k, off) in zip(pieces, info):
                parts.append(piece)
                segs.append(Segment("gap", t, t + len(piece), recall_row=int(k), source_offset=off))
                t += len(piece)
        for p_i, ph in enumerate(word):
            if len(bank.by_phoneme[ph]) == 0:
                raise ValueError(f"{bank.subject}: no recall for phoneme index {ph} in the allowed sessions")
            row = int(rows[w_i][p_i]) if rows is not None else int(select(bank, ph, prev, rng))
            unit = bank.unit(row)
            start = t
            if xfade_samples and p_i > 0:  # overlap-add with the previous phoneme's tail
                k = xfade_samples
                parts[-1] = parts[-1].copy()
                parts[-1][-k:] = parts[-1][-k:] * (1 - ramp)[:, None] + unit[:k] * ramp[:, None]
                unit = unit[k:]
                start = t - k
            parts.append(unit)
            segs.append(Segment("phoneme", start, t + len(unit), phoneme_index=ph, recall_row=row,
                                source_offset=UNIT_OFFSET_SAMPLES))
            t += len(unit)
            prev = bank.unit(row)
    return Synthetic(bank.subject, np.concatenate(parts), segs)


def unit_selection_rows(seq, bank, row_features, edge_psd, weight_join=1.0):
    """Viterbi unit selection (Hunt & Black 1996) per word.

    row_features: (n_rows, n_feat) z-scored unit features (target cost = distance to the
        phoneme's mean feature vector, per feature).
    edge_psd: dict with 'head' and 'tail' (n_rows, n_freq) log10 PSD of the first / last 0.5 s
        of each unit, and 'first'/'last' (n_rows, n_ch) boundary samples, and 'step_sd' (n_ch,)
        robust SD of first differences (scale for the amplitude step).
    Join cost = median-over-channel amplitude step in step_sd units + mean |log PSD difference|.
    Returns one list of bank rows per word.
    """
    out = []
    n_feat = row_features.shape[1]
    for word in seq:
        cands = [bank.by_phoneme[ph] for ph in word]
        target = [np.linalg.norm(row_features[c] - row_features[c].mean(axis=0), axis=1) / np.sqrt(n_feat)
                  for c in cands]
        cost, back = target[0].copy(), []
        for j in range(1, len(word)):
            a, b = cands[j - 1], cands[j]
            step = np.median(np.abs(edge_psd["last"][a][:, None, :] - edge_psd["first"][b][None, :, :])
                             / edge_psd["step_sd"], axis=2)
            spec = np.mean(np.abs(edge_psd["tail"][a][:, None, :] - edge_psd["head"][b][None, :, :]), axis=2)
            total = cost[:, None] + weight_join * (step + spec)
            back.append(np.argmin(total, axis=0))
            cost = total.min(axis=0) + target[j]
        path = [int(np.argmin(cost))]
        for bp in reversed(back):
            path.append(int(bp[path[-1]]))
        path.reverse()
        out.append([int(cands[j][k]) for j, k in enumerate(path)])
    return out


def shuffled(seq, rng):
    """Null control: same word/phoneme structure, phoneme identities drawn uniformly at random."""
    return [[int(rng.integers(N_PHONEMES)) for _ in word] for word in seq]
