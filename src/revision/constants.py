"""Protocol constants for the GhostTalker imagined-phoneme bank.

Every value names its unit and its source. Sources:
  StimPres.py  - J. LaRocco's acquisition script (shared Oct 2026)
  AUDIT        - paper_revisions/john_data_audit/AUTHOR_CLARIFICATIONS_2026-10-06.md
  DATA         - measured from the recordings by scripts/audit_data.py (Nov 2026)
"""

FS_HZ = 250.0  # StimPres.py board.config_board("~6"); DATA: marker spacing median 250.0 Hz
IMAGERY_DURATION_S = 2.0  # StimPres.py time.sleep(2) between paired markers
N_RECALLS_PER_FILE = 5  # StimPres.py `for i in range(1, 6)`
BASELINE_DURATION_S = 1.0  # wait slide shown >= 1 s before each onset (StimPres.py time.sleep(1))
START_GLITCH_SAMPLES = 300  # DATA: one 2-sample stream-start glitch near sample 10; first marker >= 817

COL_COUNTER = 0
COLS_EEG = tuple(range(1, 17))
COL_MARKER = 31  # "column 32" per J. LaRocco

# Physical channel order of columns 1-16 (AUDIT; supersedes the order in the v1 README)
CHANNEL_NAMES = ("Fp1", "Fp2", "F7", "F3", "F4", "F8", "T3", "C3",
                 "C4", "T4", "T5", "T6", "P3", "P4", "O1", "O2")

LINE_FREQ_HZ = 60.0  # US mains
COMB_FUNDAMENTAL_DEFAULT_HZ = FS_HZ * 5 / 128  # DATA: 9.7656 Hz in all four subjects, drifting to ~9.78
COMB_SEARCH_RANGE_HZ = (9.70, 9.85)

ALIAS_TO_SUBJECT = {"DLR": "GTP000", "GTP003": "GTP003", "GTP004": "GTP004", "GT007": "GTP007"}
