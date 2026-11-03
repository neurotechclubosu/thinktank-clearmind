"""Recording index <-> phoneme crosswalk and articulatory features.

Recording indices 0-43 follow the order of the `slides` list in StimPres.py
(British RP 44-phoneme inventory). v1 instead numbered ARPAbet alphabetically,
so no phoneme was mapped to its own recording; this module replaces that table.
"""

# index: (StimPres slide label, IPA, manner, voiced, place)
# manner in {"monophthong", "diphthong", "stop", "fricative", "affricate", "nasal", "approximant"}
# place for vowels is "front" / "central" / "back" (tongue position); for diphthongs, of the onset.
INVENTORY = (
    ("i_colon", "iː", "monophthong", True, "front"),
    ("I", "ɪ", "monophthong", True, "front"),
    ("hsu", "ʊ", "monophthong", True, "back"),
    ("bar_u", "uː", "monophthong", True, "back"),
    ("e", "e", "monophthong", True, "front"),
    ("rot_e", "ə", "monophthong", True, "central"),
    ("uhr", "ɜː", "monophthong", True, "central"),
    ("oa", "ɔː", "monophthong", True, "back"),
    ("ae", "æ", "monophthong", True, "front"),
    ("arch", "ʌ", "monophthong", True, "central"),
    ("ar", "ɑː", "monophthong", True, "back"),
    ("rot_c", "ɒ", "monophthong", True, "back"),
    ("ie", "ɪə", "diphthong", True, "front"),
    ("ei", "eɪ", "diphthong", True, "front"),
    ("omega_e", "ʊə", "diphthong", True, "back"),
    ("ci", "ɔɪ", "diphthong", True, "back"),
    ("e_omega", "əʊ", "diphthong", True, "central"),
    ("ee", "eə", "diphthong", True, "front"),
    ("ai", "aɪ", "diphthong", True, "front"),
    ("a_omega", "aʊ", "diphthong", True, "front"),
    ("p", "p", "stop", False, "bilabial"),
    ("f", "f", "fricative", False, "labiodental"),
    ("t", "t", "stop", False, "alveolar"),
    ("theta", "θ", "fricative", False, "dental"),
    ("t_integral", "tʃ", "affricate", False, "postalveolar"),
    ("s", "s", "fricative", False, "alveolar"),
    ("integral", "ʃ", "fricative", False, "postalveolar"),
    ("k", "k", "stop", False, "velar"),
    ("b", "b", "stop", True, "bilabial"),
    ("v", "v", "fricative", True, "labiodental"),
    ("d", "d", "stop", True, "alveolar"),
    ("eth", "ð", "fricative", True, "dental"),
    ("d3", "dʒ", "affricate", True, "postalveolar"),
    ("z", "z", "fricative", True, "alveolar"),
    ("3", "ʒ", "fricative", True, "postalveolar"),
    ("g", "ɡ", "stop", True, "velar"),
    ("h", "h", "fricative", False, "glottal"),
    ("m", "m", "nasal", True, "bilabial"),
    ("n", "n", "nasal", True, "alveolar"),
    ("nn", "ŋ", "nasal", True, "velar"),
    ("r", "r", "approximant", True, "alveolar"),
    ("l", "l", "approximant", True, "alveolar"),
    ("w", "w", "approximant", True, "bilabial"),
    ("j", "j", "approximant", True, "palatal"),
)
N_PHONEMES = len(INVENTORY)
IPA = tuple(row[1] for row in INVENTORY)
MANNER = tuple(row[2] for row in INVENTORY)

# ARPAbet (CMUdict, stress-stripped) -> recording index. General American vs RP
# mismatches are resolved to the nearest RP recording; AH and ER depend on stress.
ARPABET_TO_INDEX = {
    "AA": 10, "AE": 8, "AO": 7, "AW": 19, "AY": 18, "EH": 4, "EY": 13,
    "IH": 1, "IY": 0, "OW": 16, "OY": 15, "UH": 2, "UW": 3,
    "B": 28, "CH": 24, "D": 30, "DH": 31, "F": 21, "G": 35, "HH": 36,
    "JH": 32, "K": 27, "L": 41, "M": 37, "N": 38, "NG": 39, "P": 20,
    "R": 40, "S": 25, "SH": 26, "T": 22, "TH": 23, "V": 29, "W": 42,
    "Y": 43, "Z": 33, "ZH": 34,
}
STRESSED_AH, UNSTRESSED_AH = 9, 5  # ʌ (AH1/AH2) vs ə (AH0)
STRESSED_ER, UNSTRESSED_ER = 6, 5  # ɜː (ER1/ER2) vs ə (ER0, non-rhotic RP)


def arpabet_to_index(token):
    """Map one CMUdict token (with or without stress digit) to a recording index."""
    base, stress = token.rstrip("012"), token[len(token.rstrip("012")):]
    if base == "AH":
        return UNSTRESSED_AH if stress == "0" else STRESSED_AH
    if base == "ER":
        return UNSTRESSED_ER if stress == "0" else STRESSED_ER
    if base not in ARPABET_TO_INDEX:
        raise KeyError(f"unknown ARPAbet phoneme {token!r}")
    return ARPABET_TO_INDEX[base]


def backoff_chain(index):
    """Template backoff order for shrinkage: phoneme -> manner class -> subject mean."""
    return (("phoneme", index), ("manner", MANNER[index]), ("subject", None))
