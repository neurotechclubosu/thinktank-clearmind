"""Load GhostTalker recordings and cut marker-locked imagery and baseline windows."""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import (ALIAS_TO_SUBJECT, BASELINE_DURATION_S, COL_MARKER, COLS_EEG, FS_HZ,
                        IMAGERY_DURATION_S, N_RECALLS_PER_FILE, START_GLITCH_SAMPLES)

FILENAME_RE = re.compile(r"^(?P<alias>[A-Za-z]+\d*)_(?P<index>\d+)_(?P<session>\d+)\.txt$")
IMAGERY_SAMPLES = int(IMAGERY_DURATION_S * FS_HZ)
BASELINE_SAMPLES = int(BASELINE_DURATION_S * FS_HZ)


@dataclass
class Recording:
    subject: str
    phoneme_index: int
    session: int
    path: Path
    eeg: np.ndarray  # (n_samples, 16), raw file units, start glitch cropped
    onsets: np.ndarray  # imagery onset samples, relative to the cropped array
    offsets: np.ndarray  # imagery end markers (onset + ~2 s), same reference

    def wait_segments(self):
        """List of (n_k, 16) arrays: the wait screen between each recall's end marker and the next onset."""
        return [self.eeg[e:s] for e, s in zip(self.offsets[:-1], self.onsets[1:])]

    def imagery_windows(self):
        """(n_recalls, IMAGERY_SAMPLES, 16): each 2 s imagery period from its onset marker."""
        return np.stack([self.eeg[s:s + IMAGERY_SAMPLES] for s in self.onsets])

    def baseline_windows(self):
        """(n_recalls, BASELINE_SAMPLES, 16): the 1 s of wait screen immediately before each onset."""
        return np.stack([self.eeg[s - BASELINE_SAMPLES:s] for s in self.onsets])


def parse_name(path):
    m = FILENAME_RE.match(Path(path).name)
    if not m or m["alias"] not in ALIAS_TO_SUBJECT:
        raise ValueError(f"not a GhostTalker phoneme file: {path}")
    return ALIAS_TO_SUBJECT[m["alias"]], int(m["index"]), int(m["session"])


def marker_pairs(marker):
    """(onsets, offsets) from paired markers 1,1,2,2,...,5,5; raises if the structure is wrong."""
    idx = np.flatnonzero(marker)
    vals = marker[idx].astype(int).tolist()
    expected = [v for i in range(1, N_RECALLS_PER_FILE + 1) for v in (i, i)]
    if vals != expected:
        raise ValueError(f"unexpected marker sequence {vals}")
    return idx[0::2], idx[1::2]


def load(path, transform=None):
    """Read one file. `transform(eeg) -> eeg` (e.g. preprocess.clean) is applied after cropping."""
    subject, index, session = parse_name(path)
    a = pd.read_csv(path, sep="\t", header=None, dtype=np.float64).to_numpy()
    onsets, offsets = (m - START_GLITCH_SAMPLES for m in marker_pairs(a[:, COL_MARKER]))
    if onsets[0] < BASELINE_SAMPLES:
        raise ValueError(f"first onset too close to the cropped start in {path}")
    eeg = a[START_GLITCH_SAMPLES:, list(COLS_EEG)]
    if transform is not None:
        eeg = transform(eeg)
    return Recording(subject, index, session, Path(path), eeg, onsets, offsets)


def usable_files(manifest_csv):
    """Paths of non-excluded phoneme recordings from the audit manifest, in a fixed order."""
    m = pd.read_csv(manifest_csv)
    m = m[m["subject"].notna() & ~m["excluded"]]
    return [Path(p) for p in m.sort_values(["subject", "session", "phoneme_idx"])["path"]]
