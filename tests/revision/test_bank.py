import numpy as np
import pytest

from src.revision import bank
from src.revision.constants import COL_MARKER, START_GLITCH_SAMPLES


def write_fake(path, onsets, n_samples=5200, gap=500, values=None):
    a = np.zeros((n_samples, 32))
    a[:, 0] = np.arange(n_samples) % 256
    a[:, 1:17] = np.arange(n_samples)[:, None] + np.arange(16)[None, :] * 1e4  # traceable values
    vals = values or [v for i in range(1, 6) for v in (i, i)]
    pos = [p for s in onsets for p in (s, s + gap)]
    a[pos, COL_MARKER] = vals
    np.savetxt(path, a, delimiter="\t", fmt="%.6f")
    return path


ONSETS = [900, 1800, 2700, 3600, 4500]


def test_parse_name_maps_aliases_to_subjects():
    assert bank.parse_name("DLR_27_1.txt") == ("GTP000", 27, 1)
    assert bank.parse_name("GT007_3_2.txt") == ("GTP007", 3, 2)
    with pytest.raises(ValueError):
        bank.parse_name("mapo.txt")


def test_windows_are_locked_to_markers(tmp_path):
    rec = bank.load(write_fake(tmp_path / "DLR_5_1.txt", ONSETS))
    imagery, baseline = rec.imagery_windows(), rec.baseline_windows()
    assert imagery.shape == (5, 500, 16) and baseline.shape == (5, 250, 16)
    # channel 0 holds the original row index, so windows can be checked exactly
    assert imagery[0, 0, 0] == ONSETS[0]
    assert baseline[2, -1, 0] == ONSETS[2] - 1
    assert rec.onsets[0] == ONSETS[0] - START_GLITCH_SAMPLES


def test_wait_segments_span_end_marker_to_next_onset(tmp_path):
    rec = bank.load(write_fake(tmp_path / "DLR_5_1.txt", ONSETS))
    waits = rec.wait_segments()
    assert len(waits) == 4
    assert waits[0][0, 0] == ONSETS[0] + 500 and waits[0][-1, 0] == ONSETS[1] - 1


def test_bad_marker_sequence_raises(tmp_path):
    path = write_fake(tmp_path / "DLR_5_1.txt", ONSETS, values=[1, 1, 2, 2, 3, 3, 4, 4, 5, 6])
    with pytest.raises(ValueError):
        bank.load(path)
