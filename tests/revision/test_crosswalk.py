import pytest

from src.revision.crosswalk import (ARPABET_TO_INDEX, INVENTORY, IPA, N_PHONEMES,
                                    arpabet_to_index, backoff_chain)

# CMUdict phoneme -> expected IPA in the RP recording set
EXPECTED_IPA = {
    "AA": "ɑː", "AE": "æ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "EH": "e", "EY": "eɪ",
    "IH": "ɪ", "IY": "iː", "OW": "əʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "uː",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "r", "S": "s",
    "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}

# v1 table (src/gui/phonemizer_V2.py), kept to document the defect
V1_ALPHABETICAL = {p: i for i, p in enumerate(
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split())}


def test_inventory_has_44_unique_phonemes_in_stimpres_order():
    assert N_PHONEMES == 44
    assert len(set(IPA)) == 44
    assert INVENTORY[0][0] == "i_colon" and INVENTORY[28][0] == "b" and INVENTORY[43][0] == "j"


@pytest.mark.parametrize("arpabet,ipa", sorted(EXPECTED_IPA.items()))
def test_each_arpabet_phoneme_maps_to_its_own_recording(arpabet, ipa):
    assert IPA[arpabet_to_index(arpabet + "1")] == ipa


def test_stress_selects_ah_and_er_vowels():
    assert IPA[arpabet_to_index("AH1")] == "ʌ"
    assert IPA[arpabet_to_index("AH0")] == "ə"
    assert IPA[arpabet_to_index("ER1")] == "ɜː"
    assert IPA[arpabet_to_index("ER0")] == "ə"


def test_unknown_token_raises():
    with pytest.raises(KeyError):
        arpabet_to_index("QQ")


def test_v1_table_matched_no_phoneme_to_its_recording():
    matches = [p for p, i in V1_ALPHABETICAL.items() if p in ARPABET_TO_INDEX and ARPABET_TO_INDEX[p] == i]
    assert matches == []


def test_backoff_goes_phoneme_then_manner_then_subject():
    assert backoff_chain(28) == (("phoneme", 28), ("manner", "stop"), ("subject", None))
