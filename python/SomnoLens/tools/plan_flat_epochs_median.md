# Plan: flat epochs in the comparison with the median channel

Status: **confirmed (2026-11-23), phases 1 to 3 written (2026-11-24)**: the targeted standard level passes on the
synthetic nights (312 tests, the synthetic reference unchanged); on the real nights only tool 6 differs from the reference,
as expected (the two shares on the 4 nights, 7 epochs of 934 left out, one alert reworded), tools 7, 8bis, 8, 9 the same.
The real reference taken again on 2026-11-24 (the former one in `%TEMP%\dtk_golden_real_bak` until confirmed): it differs
from the former one on these 5 files only, and the real comparison passes (14 tests). **Done**, to delete once committed. Closes the TODO *Flat epochs in the comparison with the median
channel* (SPEC, *Planned modules*). One change while writing it: with no epoch holding a signal, `vs_median_epochs` is 0
(not NaN), so the report line says it (`on 0 of 980 epochs`).

## 1. The need

At the flat end of a real night (electrodes removed before the recording stops, the signal at numerical zero), the median
channel's standard deviation is rounding noise (4e-20 µV on the test night 731). `channel_check_lib.compared_with_median`
divides one rounding noise by another, so `noisy_vs_median_pct` / `flat_vs_median_pct` count epochs that hold no signal,
and the count moves with the numerical libraries (Fp1 of 731: 0 % with MKL, 0.54 % with OpenBLAS). Up to 12 channels it
is a comparison column only; above 12, tool 6 flags a channel from it (`quality_lib.comparison_flag`), so a long flat
stretch could flag channels. The same holds for an end where the converter toggles one bit (0.006 to 0.1 µV depending on
the format): the ratio of two quantization noises is just as random.

Two callers, every tool that compares with the median channel follows:
- `quality_lib.compare_channels`: tool 6, and tool 0's step 5 (same function), every epoch of the night;
- `channel_check_lib.channel_quality_warnings`: tool 3bis (each model's channels), tool 0's step 3, tool 7 (the reference
  channels), on 60 sampled epochs.

## 2. Decisions (answered on 2026-11-23)

- **Floor = `FLAT_UV` (1 µV)**, the constant `channel_check_lib` already uses for *flat* (no EEG, EOG or EMG is that
  small): an epoch whose **median channel** (filtered 0.3-35 Hz, 30 s) is under it holds no signal and is left out of the
  comparison. The shares are counted over the epochs that hold a signal; NaN when none does (no alert, no flag).
- **Said durably**: a new additive column in tool 6's tables, and the texts say it when epochs are left out (no real study
  is processed yet, so the long-term option wins over byte-identical tables).
- **Tool 9 untouched**: its noise on these epochs stays a separate choice (they are flagged and rejected, nothing reaches
  its aggregates). The remark moves from the TODO to §9.

Proposed in this plan, confirmed on 2026-11-23:
- **P1. Column name `vs_median_epochs`**: the number of 30-s epochs the two shares are counted over (those whose median
  channel holds a signal), beside its two siblings: `noisy_vs_median_pct`, `flat_vs_median_pct`, `vs_median_epochs`,
  `comparison_alert`. NaN with fewer than 3 channels, like the others. In `{file_id}_quality_metrics.tsv` and
  `quality_summary.tsv` (built from them). A table written before has it blank until reprocessed.
- **P2. Texts, only when epochs are left out** (otherwise every text is unchanged):
  - tool 6's alert (`comparison_alert`): `noisy on 40% of the 868 epochs holding a signal (over 3 times the median
    channel)` in place of `noisy on 40% of the epochs (...)`;
  - tool 6's report Overview (under *Signal preparation*) and its log, tool 0's step-5 notes: one line, `Compared with the
    other channels on 868 of 980 epochs: 112 hold no signal (median channel under 1 µV), left out.` One function of
    `quality_lib` writes it, both tools call it;
  - tools 3bis / 7 / 0 (step 3) warnings: `noisy on 40% of the 54 epochs holding a signal, of 60 spread over the recording
    (...)` in place of `of 60 epochs spread over the recording`.
  - `comparison_flag`'s reason (`noisy_vs_median=100% of the epochs > 20% ...`, above 12 channels) keeps its text: it is
    built from the stored columns, and `settings_differences` compares only the criterion names.
- **P3. All epochs flat for a channel check of tool 3bis / 7**: the comparison gives NaN, so the existing *flat* line
  (`flat on X% of 60 epochs ... (standard deviation under 1 uV): disconnected?`) says it, as it already does with fewer
  than 3 EEG channels.

## 3. Changes

### Phase 1: the libraries
- `channel_check_lib.compared_with_median(stds, pool)` returns `(noisy share, dead share, number of epochs compared)`
  (still None under 3 channels). Epochs whose pool median is under `FLAT_UV` are left out before the ratio; none left =
  NaN shares and 0. When no epoch is left out, the arithmetic is the same rows and the same division: the shares are
  byte-identical. Docstring + module docstring say it.
- `channel_check_lib.channel_quality_warnings`: the texts of P2 (the count from the third value).
- `quality_lib.compare_channels`: the column of P1 and the alert text of P2. New `quality_lib.comparison_epochs_note(rows,
  n_epochs)`: the Overview / log / notes line of P2, `''` when nothing is left out.

### Phase 2: the pages
- Tool 6 (rename-to-`.txt` method): the Overview line and the log line (the note function); the intro's *Compared with the
  other channels* paragraph gains one sentence (epochs without signal left out, the column).
- Tool 0's step 5: the note into its `notes` list. Steps 3 (3bis's checks) and tools 3bis, 7: nothing (the library texts).

### Phase 3: the documentation
- SPEC: *Cross-cutting → Channel checks* (the floor, the third value), §6 *Compared with the other channels* (the floor,
  the column, the texts), §9 (the remark on its noise at numerical zero, as a known behaviour), *Planned modules* (the TODO
  removed, the order list updated), *Conda environment* refresh paragraph (its pointer to the TODO now points to §6).
- TESTS.md: the new tests. CLAUDE.md: no change (no rule or sync constraint moves).

## 4. Tests

- **quick** (new / extended):
  - `test_autoscoring_formats.py::test_the_median_comparison`: a flat end at 0 and at 1e-20 µV is left out, the other
    shares unchanged, the count returned; every epoch flat = NaN and 0.
  - `test_autoscoring_formats.py`: a recording whose last minutes are zero on every channel: a noisy electrode is said
    `of the N epochs holding a signal, of 60`; every channel zero: the *flat* line, no comparison line.
  - `test_quality_lib.py`: a recording with a flat end on every channel: `vs_median_epochs` = the epochs with signal, the
    noisy channel still at 100 %, the alert and the note texts; all flat: NaN, no alert, no note.
- **standard on the synthetic chain** (tools 6, 0, 3bis, 7 + `test_high_density`): the synthetic nights have no flat end,
  so their values are unchanged and the new column is additive (`snapshot.compare_tables` accepts an added column).
- **Real nights (to approve before running, GDPR)**: tool 6 from the chain cache on the real data, then the comparison
  with the real golden. Expected: the two `_vs_median_pct` columns move on the nights with a flat end (and only there),
  nothing downstream (up to 12 channels no flag moves, tool 7 unticks the same channels). Then the real golden retaken,
  backed up first, only with your go.
- The level to run is proposed with a recommendation at implementation time.

## 5. Before implementing

The *Recent studies* work is staged and not committed, and it touches the same files (SPEC.md, TESTS.md, tools 0 and 6).
It is finished and committed first, then this plan is staged and committed on its own, then the implementation starts:
the two changes stay apart in the history.
