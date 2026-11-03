import numpy as np
import pytest

from src.revision import synthesis
from src.revision.synthesis import (UNIT_OFFSET_SAMPLES, UNIT_SAMPLES, Bank, phoneme_sequence,
                                    shuffled, synthesize, unit_selection_rows, words)

SEED = 20261102


@pytest.fixture
def bank(tmp_path):
    """Tiny fake bank: phoneme i's recalls hold the constant value 1000*i + recall + session/10."""
    rows = [(i, s, r) for s in (1, 2) for i in range(44) for r in range(2)]
    imagery = np.zeros((len(rows), 500, 16), np.float32)
    for k, (i, s, r) in enumerate(rows):
        imagery[k] = 1000 * i + r + s / 10
    waits = [np.full((400, 16), -1.0 - k, np.float32) for k in range(6)]
    path = tmp_path / "GTP999_bank.npz"
    np.savez(path, imagery=imagery, baseline=imagery[:, :250],
             phoneme_index=np.array([i for i, _, _ in rows]), session=np.array([s for _, s, _ in rows]),
             recall=np.array([r for _, _, r in rows]), source_file=np.array([f"f{i}_{s}" for i, s, _ in rows]),
             wait_eeg=np.concatenate(waits), wait_bounds=np.arange(0, 2401, 400),
             wait_session=np.array([1, 1, 1, 2, 2, 2]), wait_phoneme_index=np.zeros(6, int))
    return path


def test_words_normalise_curly_apostrophes():
    assert words("It’s a tangible bridge.") == ["it's", "a", "tangible", "bridge"]


def test_phoneme_sequence_uses_stress_aware_crosswalk():
    lex = {"bridge": ["B", "R", "IH1", "JH"], "a": ["AH0"]}
    assert phoneme_sequence("a bridge", lex) == [[5], [28, 40, 1, 32]]  # ə | b r ɪ dʒ


def test_stream_is_traceable_to_the_right_recordings(bank):
    b = Bank(bank)
    seq = [[28, 40], [1]]
    syn = synthesize(seq, b, np.random.default_rng(SEED))
    phon = [s for s in syn.segments if s.kind == "phoneme"]
    assert [s.phoneme_index for s in phon] == [28, 40, 1]
    for s in phon:
        assert np.all(np.floor(syn.eeg[s.start:s.stop, 0] / 1000) == s.phoneme_index)
        assert s.stop - s.start == UNIT_SAMPLES and s.source_offset == UNIT_OFFSET_SAMPLES
    gaps = [s for s in syn.segments if s.kind == "gap"]
    assert gaps and all(np.all(syn.eeg[g.start:g.stop, 0] < 0) for g in gaps)
    assert len(syn.eeg) == syn.segments[-1].stop


def test_session_restriction_is_respected(bank):
    b = Bank(bank, sessions=[2])
    syn = synthesize([[3, 4, 5]], b, np.random.default_rng(SEED))
    assert np.allclose(syn.eeg[:, 0] % 1, 0.2, atol=1e-3)  # session 2 encodes +0.2 (float32)


def test_same_seed_same_stream(bank):
    b = Bank(bank)
    seq = [[1, 2], [3], [4, 5]]
    a = synthesize(seq, b, np.random.default_rng(SEED)).eeg
    c = synthesize(seq, b, np.random.default_rng(SEED)).eeg
    np.testing.assert_array_equal(a, c)


def test_no_gaps_option_and_shuffled_control_keep_structure(bank):
    b = Bank(bank)
    seq = [[1, 2], [3]]
    syn = synthesize(seq, b, np.random.default_rng(SEED), gaps=False)
    assert len(syn.eeg) == 3 * UNIT_SAMPLES
    sh = shuffled(seq, np.random.default_rng(SEED))
    assert [len(w) for w in sh] == [2, 1]


def test_crossfade_shortens_stream_and_blends_joins(bank):
    b = Bank(bank)
    seq = [[1, 2, 3]]
    k = 12
    plain = synthesize(seq, b, np.random.default_rng(SEED), gaps=False)
    xf = synthesize(seq, b, np.random.default_rng(SEED), gaps=False, xfade_samples=k)
    assert len(xf.eeg) == len(plain.eeg) - 2 * k
    join = xf.segments[1].start  # overlap starts here
    blend = xf.eeg[join:join + k, 0]
    assert blend.min() > 1000 and blend.max() < 3000 and np.all(np.diff(blend) > 0)  # smooth 1xxx -> 2xxx


def test_unit_selection_prefers_typical_units_and_smooth_joins(bank):
    b = Bank(bank)
    n = len(b.phoneme_index)
    feats = np.zeros((n, 2))
    feats[b.by_phoneme[5][0], 0] = 10.0  # one atypical recall of phoneme 5
    first = np.zeros((n, 16)); last = np.zeros((n, 16))
    last[b.by_phoneme[4], :] = 0.0
    first[b.by_phoneme[5][1:], :] = 5.0  # all but one candidate of 5 join badly
    first[b.by_phoneme[5][0], :] = 0.0
    edges = {"first": first, "last": last, "step_sd": np.ones(16),
             "head": np.zeros((n, 3)), "tail": np.zeros((n, 3))}
    rows = unit_selection_rows([[4, 5]], b, feats, edges, weight_join=0.0)
    assert rows[0][1] != b.by_phoneme[5][0]  # target cost alone avoids the atypical unit
    rows = unit_selection_rows([[4, 5]], b, feats, edges, weight_join=10.0)
    assert rows[0][1] == b.by_phoneme[5][0]  # a heavy join cost picks the smooth join instead


def test_missing_phoneme_raises(bank):
    b = Bank(bank)
    b.by_phoneme[7] = np.array([], int)
    with pytest.raises(ValueError):
        synthesize([[7]], b, np.random.default_rng(SEED))
