# Analysis plan: searching for task-related signal (fixed before running)

Written 2026-11-02, before any of these analyses were run. Each analysis runs once with the
settings below; every outcome is reported, including nulls. Changes after seeing results are
logged as deviations with a reason. Data: the cleaned bank (`../outputs/bank/`, glitches
interpolated, comb and 60 Hz notched), 4 subjects, 3,500 recalls. Subject is the unit of
analysis; per-subject results are reported separately (n = 4 is too small for population claims).
All randomness uses seed 20261102.

Context: the imagery-vs-wait band-power comparison (equal-length windows) was null in all 4
subjects (CHANGELOG, 2026-11-02). Aniket's 44-way decoding was at chance. These analyses ask
whether any task-related signal is detectable with more sensitive, standard methods.

**Confound shared by A-C:** imagery onset coincides with the phoneme slide replacing the wait
slide. A positive A or C shows a stimulus/task-state response, not imagery-specific activity.

## A. Positive control: visual evoked response at slide onset

- Epoch −0.3 to +0.8 s around each onset (baseline window end + imagery window start).
- Common average reference; 1–30 Hz band-pass (zero-phase); baseline-correct on −0.3 to 0 s.
- Statistic: peak global field power (GFP, spatial SD across channels) of the subject's average
  ERP in 50–300 ms.
- Null: 1,000 sign-flip permutations of single-trial epochs (seeded); p = share of null peak GFP
  ≥ observed.
- Success: p < 0.05 in ≥ 3 of 4 subjects. Also report the peak latency and the channels of the
  largest amplitude (expected occipital/parietal, 80–250 ms).
- Reading: success = the pipeline detects brain responses, so the imagery null is specific.
  Failure = a data-quality limit to report.

## B. Event-locked time-frequency (ERSP)

- Epoch −1.0 to +2.0 s (1 s baseline window + 2 s imagery), common average reference.
- Morlet wavelets 4–40 Hz (1 Hz steps), n_cycles = freq / 2; power in dB relative to −0.8 to
  −0.2 s (keeps clear of wavelet edges and of onset).
- Per subject: one-sample cluster permutation test over time (0–1.8 s) × frequency on the
  channel-averaged single-trial dB maps; 1,000 permutations; cluster-forming threshold
  p = 0.001 (two-sided); cluster p < 0.05.
- Success: a significant cluster in ≥ 3 of 4 subjects. Report each cluster's time, frequency
  range and sign.

## C. Binary decoding: imagery vs wait

- Windows: imagery 0.5–1.5 s after onset (avoids the onset transient, as in Aniket's protocol)
  vs the 1 s wait baseline before the same onset.
- Features: log band power (theta 4–8, alpha 8–13, beta 13–30, low gamma 30–45 Hz) × 16
  channels after common average reference = 64 features.
- Model: standardization fitted on training data + shrinkage LDA (sklearn, solver lsqr,
  shrinkage auto). No tuning.
- Validation: leave-one-session-out within subject; all recalls of a file stay on one side.
- Metric: balanced accuracy, averaged over held-out sessions. Chance 0.50.
- Null: 200 permutations shuffling imagery/wait labels within each recall pair (seeded).
- Success: p < 0.05 in ≥ 3 of 4 subjects. If successful, the LDA pattern may be used as a
  data-driven EEG drive (logged as a design change).

## D. Broad phoneme class: vowel vs consonant

- Indices 0–19 (vowels, diphthongs) vs 20–43 (consonants), imagery 0.5–1.5 s windows.
- Same features, model, leave-one-session-out validation, metric and null as C (permutations
  shuffle class labels across files within a session).
- Success: p < 0.05 in ≥ 3 of 4 subjects.

## E. Baseline sensitivity (optional)

- Repeat the equal-length imagery-vs-baseline drive with the first 1 s after the cropped stream
  start (before the first wait slide), closer to rest than the inter-trial wait. Requires
  re-cutting from the cleaned raw files.

## Step 5. Synthetic vs real (reviewer 3, comment 2) — fixed 2026-11-02 before running

- Per subject, hold out the last session. Synthetic sentences (S1–S3, 50 seeds each, word gaps
  on) are built only from the other sessions; the real reference is the held-out session.
- Unit of comparison: 1 s windows. Synthetic = phoneme units; real = central 1 s of held-out
  recalls (same cut as synthesis units).
- Metrics, each with a **ceiling** (real vs real: held-out recalls split by odd/even file) and a
  **floor** (synthetic built from a different subject vs this subject's held-out real data,
  next subject in alphabetical order):
  - Spectral (time-frequency, averaged): mean absolute difference of mean log10 PSD, 1–45 Hz,
    all channels (dB).
  - Temporal variability (time-frequency, dynamics): mean absolute difference of the SD of
    0.25 s band power (theta, alpha, beta, gamma) across windows, in log10 units.
  - Spatial (source-space proxy): 1 − correlation between upper triangles of the mean 16×16
    channel correlation matrices. Source localization is not used: 16 channels with a smeared
    common signal cannot support an inverse solution; stated as a limitation.
  - Metabolic (model to model): absolute difference in the mean modeled ΔCMRO₂ per unit
    (primary outcome mapping below) between synthetic and real units.
- Consistency index per metric = (floor − synthetic) / (floor − ceiling). Criterion: index
  ≥ 0.5 (closer to the real-real ceiling than to the cross-subject floor) in ≥ 3 of 4 subjects.
  Expected: met, because units are real recordings; the floor tests that the comparison can
  discriminate at all.

## Steps 5b and 5c — ADDED AFTER SEEING STEP 5 (fixed 2026-11-02 before running)

Step 5 failed because recordings differ strongly between sessions of the same person (power
level up to 11 dB, spectral shape 4.7–6.5 dB). These two follow-ups were added in response;
they are labeled post hoc in any report. Same subjects, sentences, held-out session, metrics,
ceiling, floor and consistency criterion as step 5; 50 seeds.

- **5b — same-session synthesis.** Split the held-out session's files into odd and even
  (sorted by name). Synthesize only from even files; compare with real odd-file units. Ceiling
  and floor as in step 5. Question: does synthesis itself distort EEG properties?
- **5c — session-aligned synthesis.** As step 5 (synthesis from the other sessions), then
  re-colour every unit and gap from its source session's reference covariance to the held-out
  session's (Euclidean-alignment style: A = C_target^{1/2} C_source^{-1/2}; He & Wu 2019,
  IEEE TBME 67:399, doi:10.1109/TBME.2019.2913914). Reference covariances: mean of shrunk 1 s
  covariances of each session's **wait** EEG only, so the held-out imagery units used for
  testing never inform the alignment (in practice a short rest recording at the start of a
  session). Question: does alignment move cross-session synthesis toward the ceiling?
- Report the change in each consistency index relative to step 5. Alignment is adopted for
  steps 7–10 only if 5c meets the step 5 criterion (index ≥ 0.5 in ≥ 3 of 4 subjects) for
  the spectral metric.

## Step 6. Null benchmark: correct vs shuffled phonemes (reviewer 4, comment 1) — fixed 2026-11-02

- Per subject, all sessions; per sentence, 100 seeds with the correct phoneme sequence and
  100 with shuffled phoneme identities (same word/length structure, `synthesis.shuffled`).
- Sentence features: mean over phoneme units of log band power (theta, alpha, beta, gamma) ×
  16 channels (64 features).
- Test: 5-fold cross-validated shrinkage LDA, correct vs shuffled, seeds as the units;
  balanced accuracy vs 200 label permutations. Criterion for "phoneme identity changes the
  synthetic EEG": p < 0.05 in ≥ 3 of 4 subjects (per sentence, reported for all three).
- Primary metabolic outcome per sentence: mean modeled ΔCMRO₂ over the stream. Unit demand =
  f_sig × gain × alpha/beta drive of that recall vs its own baseline (central 1 s, equal-length);
  gaps have zero demand; balloon model at 25 Hz; f_sig = 0.8, gain = 0.41 (geometric centre of
  the prior). Report correct − shuffled and gaps − no-gaps as mean difference with the central
  95% interval across seeds. These are simulation intervals over construction choices, not
  population confidence intervals.

## Step 6b. Recording-block identity — ADDED AFTER SEEING STEP 6 (fixed before running)

Step 6 separated correct from shuffled sentences almost perfectly; each phoneme is a separate
recording block (file), so phoneme and block are confounded. Diagnostic, labeled post hoc:

- Per subject and session: features = the step 6 per-recall features (64 log band powers of
  the central 1 s). Classes = the session's files (≈44, one per phoneme).
- 5-fold cross-validation by recall number (train on 4 recalls of every file, test on the
  fifth); shrinkage LDA; accuracy vs chance 1/n_files; 100 permutations shuffling file labels
  across recalls within the session.
- Report per subject: mean accuracy over sessions and the share of sessions with p < 0.05.
- Reading: high within-session block accuracy together with chance-level cross-session phoneme
  decoding (Aniket, 2.08–2.17% vs 2.27%) means step 6 reflects block identity, not phonetic
  content. Recalls of one file are adjacent in time, so block identity includes slow drift.

## Step 9. Ground truth and SNR requirement (fixed 2026-11-02 before running)

Synthesis copies recorded units, so it preserves whatever the units contain by construction.
The open question is how strong phoneme-specific signal must be for it to be recoverable in a
way that generalizes across sessions, given this bank's noise and block/session drift.

- Planted signal: 7 articulatory manner classes (crosswalk.MANNER). Class c gets a fixed,
  seeded, unit-norm spatial pattern (16 channels); every recall of a phoneme in class c receives
  8–30 Hz band-limited noise (new random draw per recall) projected onto that pattern, added to
  the central 1 s unit. Amplitude: SNR = 20·log10(RMS added / RMS unit) per recall. Grid −30,
  −25, −20, −15, −10, −5, 0 dB, same noise realizations scaled across levels.
- Features: the 64 log band powers used in steps 6/6b. Classifier: shrinkage LDA.
- Two read-outs per subject and SNR (balanced accuracy, chance 1/7):
  - cross-session: leave-one-session-out;
  - within-session: 5-fold by recall number (block-confounded, as in 6b).
- Null: 50 permutations of file-level class labels within each session, per SNR.
- Minimum detectable SNR = lowest level at which cross-session accuracy exceeds its null 95th
  percentile in ≥ 3 of 4 subjects. Also reported: the within-session accuracy at 0 planted
  signal (the block-identity inflation).

## Step 8. Synthesis benchmark: how natural are the joins? (fixed 2026-11-02 before running)

- Strategies (all from the same subject bank, all sessions, sentences S1–S3, 20 seeds):
  1. `v1_microgaps`: random recall per phoneme; 1–2 s gaps cut from phoneme recordings 39–43
     (the /ŋ r l w j/ files v1 used as "noise"), reproducing v1's design with the corrected bank;
  2. `random_concat`: random recall per phoneme, no gaps;
  3. `random_waitgaps`: random recall, gaps from recorded waits (current pipeline);
  4. `unit_selection`: Viterbi over each phoneme's recalls minimizing target cost (z-scored
     feature distance to the phoneme's mean) + join cost (robust z of the amplitude step at the
     join plus the log-spectral distance between the 0.5 s before and after it), equal weights;
     recorded-wait gaps;
  5. `unit_selection_xfade`: as 4, with a 48 ms raised-cosine crossfade at every join.
- Reference: natural continuity in real recordings = the midpoint of each 2 s imagery window
  (0.5 s either side), where nothing was joined.
- Join statistics at every phoneme-to-phoneme join (and the same statistics at reference points):
  (a) amplitude step: |x(t) − x(t−1)| over the local SD of first differences (median over
  channels); (b) spectral change: mean |Δ log10 PSD| (2–45 Hz) between the 0.5 s before and after.
- Primary metric: Kolmogorov–Smirnov distance between the strategy's join-step distribution and
  the reference distribution (0 = indistinguishable); secondary: KS distance for spectral change.
- Reported per subject; the strategy with the lowest primary KS in ≥ 3 of 4 subjects is
  recommended. No significance test (descriptive benchmark).

## Step 8b. Independent join check — ADDED AFTER STEP 8 (fixed before running)

Step 8's join cost and evaluation share two statistics (amplitude step, channel-averaged
spectral change), so its result is partly circular. This check uses features the join cost
never saw.

- Per subject: 1 s windows centred on (a) natural continuity points (imagery-window midpoints,
  label 0) and (b) phoneme-to-phoneme joins (label 1) from `random_waitgaps`, `unit_selection`
  and `unit_selection_xfade` (same synthesis settings and seeds as step 8, up to 3,000 joins each).
- Features (none used in the join cost): per channel, the change from the first to the second
  half of the window in Hjorth activity, mobility and complexity and in 4-band log power
  (theta, alpha, beta, gamma); the change in the 16×16 channel covariance (log-Euclidean
  distance); and the alpha-band (8–13 Hz) instantaneous phase jump across the centre
  (median over channels).
- Classifier: standardization + shrinkage LDA, 5-fold stratified cross-validation; balanced
  accuracy (0.5 = joins indistinguishable from natural continuity).
- Criterion: unit-selection accuracy closer to 0.5 than random-join accuracy in ≥ 3 of 4 subjects.

## Step 10. What drives the metabolic outputs, and how noise biases them (fixed 2026-11-02 before running)

**10a — variance decomposition (Sobol).** Inputs: the EEG alpha/beta drive (sampled from the
empirical distribution of all 3,500 recalls' equal-length drives), the mapping (gain
log-uniform 0.2–0.85, f_sig uniform 0.7–0.9) and the 11 DiNuzzo Table 1 parameters with SDs
(normal). Model: drive → demand → steady-state chemistry (`physiology.steady_state`). Outputs:
activation-induced changes (value minus the same parameter set's rest value) in CMRO₂, CBF,
OEF, venous pH, venous pCO₂, capillary pO₂ and tissue pO₂; plus their absolute values.
Saltelli sampling, N = 4,096 base samples, first-order (Saltelli 2010) and total-order (Jansen
1999) indices, 200 bootstrap resamples for 95% intervals; estimator verified on the Ishigami
function. Report, per output, the share of variance due to the EEG drive vs the mapping vs
physiology. No hypothesis test.

**10b — noise bias.** Per subject, add noise to the imagery units only (task-locked: e.g.
subvocal muscle) or to both imagery and baseline windows (stationary), at SNR −20 to +10 dB
relative to each window's RMS; noise types white, pink (1/f) and muscle-like (30–115 Hz
band-limited). Recompute the drives (alpha/beta, gamma, spectral shift) and mean modeled
ΔCMRO₂ (gain 0.41, f_sig 0.8). Report bias = noisy − clean mean ΔCMRO₂ per drive, noise type
and SNR; seeded. Descriptive.

## Step P1. Subvocal muscle activity by articulator (fixed 2026-11-02 before running)

- Per recall: muscle-sensitive 65–115 Hz log power ratio (imagery vs its own wait baseline,
  equal-length chunks, `drive.band_log_ratios` "high" band), averaged over the lateral channels
  nearest jaw and face muscles (F7, F8, T3, T4, T5, T6).
- Contrast: labial consonants (/p b m w f v/) minus all other consonants; per subject, mean
  difference with a 95% cluster bootstrap over source files (2,000 resamples, seeded).
- Criterion: interval excludes 0 with the same sign in ≥ 3 of 4 subjects. Labial and other
  consonants come from different recording blocks, which the file-level bootstrap accounts for.
- Secondary (descriptive): consonants minus vowels, same method.

## Step P2. Smallest detectable effect at the level of individual phonemes (fixed before running)

- As step 9, but each of the 44 phonemes gets its own seeded spatial pattern (44 classes,
  chance 2.3%). Same SNR grid, features, classifier, cross-session read-out, null and criterion.

## Step 7. Person identity in synthetic EEG (fixed before running)

- Per subject, test session = last session containing all sentence phonemes (as in 5b).
  A 4-way subject classifier (64 log band powers per 1 s unit, shrinkage LDA) is trained on real
  units from every subject's other sessions.
- Test sets: (a) real units from the test session; (b) synthetic units (unit selection, S1–S3,
  20 seeds) built from the test session only.
- Criterion: synthetic accuracy above chance (25%) and within 5 percentage points of the real
  test-session accuracy, in ≥ 3 of 4 subjects.

## Step 11. Predicted BOLD (fixed before running)

- (a) Prediction from the data: each recall block (5 recalls; 2 s demand per recall, 1.6 s
  zero demand) through the balloon model at 25 Hz; demand per recall from its alpha/beta drive
  with 500 seeded (gain, f_sig) draws; report the distribution of block peak %BOLD per subject.
- (b) Inverse: the sustained fractional CMRO₂ demand during recalls needed to reach published
  covert-speech %BOLD in speech areas (values from a literature search, cited), with the
  balloon parameters at their defaults.
- Descriptive; compares the model's prediction with independent measurements.

## Deviations

1. **B, 2026-11-02 — baseline normalization bias.** The first run normalized each trial as
   10·log10(p(t) / mean_baseline p), which biases single-trial log power by about −2.5 dB
   (the mean of the log of exponentially distributed power) at every time-frequency point.
   It produced "significant" clusters spanning all of 4–40 Hz and 0–1.8 s in all 4 subjects
   (mean −2.1 to −2.9 dB), the signature of the bias, not of a neural response. Corrected to
   log power minus the baseline mean of log power; rerun once. The first run's output is kept
   as `analysis_b_biased.csv`.
2. **5b, 2026-11-02 — split changed before running.** An odd/even split by *file* cannot
   synthesize sentences, because each file holds one phoneme, so half the files lack half the
   phonemes. Split instead by recall number within every held-out-session file: synthesize from
   recalls 1, 3, 5; compare with real recalls 2, 4 (ceiling: real 1, 3, 5 vs real 2, 4). Recalls
   of one file are adjacent in time, so this is an optimistic within-session check, stated as such.
   5b uses each subject's last session that contains every phoneme the sentences need; this
   differs from step 5's held-out session only for GTP003 (session 2; session 3 lacks /aɪ/,
   the excluded GTP003_18_3).
3. **10a, 2026-11-02 — non-physical draws.** Some joint draws (strong deactivation with high
   coupling n) give CBF ≤ 0 or OEF ≥ 1, making the Hill term undefined; one such draw turned
   the pO₂ indices into NaN. Indices are now computed over samples whose outputs are finite in
   every Saltelli matrix (per output), and the excluded share is reported. Rerun once.
   That rerun showed the same non-physical draws also give finite but absurd pH and pCO₂
   (pCO₂ up to 454 torr), which dominated those outputs' variance (group totals summed to
   0.03–0.58). Corrected definition: a draw is invalid for **all** outputs if CBF/CBF₀ ≤ 0,
   OEF ∉ (0, 1) or tissue pO₂ ≤ 0 at rest or activation; rerun once more.
4. **Step 7, 2026-11-02 — test windows changed before running.** Synthetic phoneme units are
   copies of real recalls, so testing on them is trivially equivalent to testing on real units.
   Test set (b) is instead 1 s windows at uniformly random positions in the synthetic streams
   (crossing joins and gaps); 600 windows per subject.
5. **Step 11a, 2026-11-02 — sampling reduced before running.** 100 randomly chosen blocks per
   subject × 500 (gain, f_sig) draws, integrated in one vectorized batch, instead of every block.
