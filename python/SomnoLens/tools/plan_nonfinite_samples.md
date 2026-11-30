# Plan: samples that are not numbers (NaN, infinite) in a recording

Status: **confirmed (2026-11-30)**, implemented (steps 1 to 5), standard test level passed (553). Two changes from the table of §4 while
implementing: the channel checks and page 6bis check each epoch they read (no extra pass over the file), and tool 0's
context channels became optional like tool 7's (the night shown without them, ⚠). Decided with the user: tool 6 fails the participant
with a clear message (no partial analysis), and the same check runs in every tool that reads the signal.

## 1. The need

Tool 6 stopped on a BrainVision study (`Doze_snippet`) with numpy's *autodetected range of [nan, nan] is not finite*:
`np.histogram` (`quality_lib.compute_signal_metrics`) meets one NaN, and the error left the per-participant loop, which
had no catch-all: the whole run stopped.

What 001RZ holds (counts and positions only, no signal value printed):
- 70 channels, 500 Hz, float32 (`IEEE_FLOAT_32`, multiplexed), 2.68 h, written by BrainVision Recorder 1.24.
- 0 to 1587.9 s: clean (no NaN, no value above 10 mV, no exact zero).
- From 1587.902 s: every channel NaN for 22 s, then no EEG: 55 to 65 % exact zeros, about 20 % values under 1e-6 µV,
  about 10 % above 10 mV, 6 to 12 % NaN, on every channel. Reading the bytes 1, 2 or 3 bytes later changes nothing.
- The break falls at byte 222 306 304 = 54 274 × 4096, a 4-KiB disk page, inside a sample (its first 6 channels intact).

So a **damaged copy** (disk, interrupted copy or sync), not a gap of the recording: Recorder writes no NaN. The user
copies the file again from its source (size and `certutil -hashfile … SHA256` compared).

Why every tool must say it: a float format (BrainVision `IEEE_FLOAT_32`, Curry) can store NaN or infinite values, and an
EDF can produce them too when its header is broken (digital min = max: the scaling divides by zero). Today only tool 6
stops, with numpy's message. Elsewhere a NaN passes silently: in tool 7 `NaN > threshold` is False, so a NaN epoch is
never flagged and the `.fif` carries the NaN; tool 3bis's models score whatever they get; tool 5's Light channel reads
NaN as OFF.

## 2. Done already (this session, before the plan)

Tool 6: a catch-all per participant, as tool 7 has (`except Exception` around the whole loop body, re-indented only:
`git diff -w` shows the `try:`, the `except` and one line). A failure prints `❌ <id>: analysis failed: …`, goes to
`failed_files.tsv` with the reason `analysis: <error>`, and the run goes on. The end-of-run line says
`Participants failed : N (see failed_files.tsv)` (was `Files failed to load`).

Audit of the other per-participant loops: 3bis (per participant and model), 5, 6bis, 7, 8bis and 9 already catch a
participant's failure; tools 1 and 2 protect their header read. Tool 6 was the only one without.

## 3. The check (`tools/recording_lib.py`)

- `nonfinite_text(raw)`: None when every sample is a number. Else one sentence: the channels hit (count / total, the
  first five named), the share of their samples, the time of the first one from the recording start (h:mm:ss), and
  *the file is probably damaged: copy it again from its source*.
- `check_finite(raw)`: raises `ValueError(nonfinite_text(raw))`, so each tool's existing fatal handling applies.
- The Raw is read by blocks of 60 s of every channel: no copy of the whole array when it is in memory, one pass over the
  file when it is not.
- Every format (the rule comes from the data): on finite data the check returns None and nothing else changes, so
  **every output stays byte-identical** (the goldens hold no NaN).

Cost, measured on synthetic data: 3.6 s for 64 channels × 2.7 h in memory (2.5 GB); on a lazy BrainVision read,
about one more read of the file (1.7 s for 0.23 GB, where `load_data` takes 1.2 s). Hence the check goes **after the
tool has loaded its data** wherever it does.

## 4. Where it is called

| Tool | Place | When samples are not numbers |
|---|---|---|
| 6 | notebook, inside the loading `try`, after `RL.read_raw(…, preload=True)` | participant failed (`BrainVision loading: samples that are not numbers …`), the run goes on |
| 7 | notebook, after `raw.load_data()` inside its `try` | participant failed (its existing `EDF data loading:` reason), the run goes on |
| 7, 0 | `edf_io_lib.read_context_raw`, after `ctx_raw.load_data()` | no context companion, ⚠ (the companion is optional, non-fatal) |
| 0 | notebook, after `raw.load_data()` (step loading the montage) | the step stops with the message (one participant) |
| 0 | `edf_io_lib.read_eeg_raw`, after its load | its caller's fatal path |
| 3bis | `autoscoring_lib`: where each model's channels are loaded (EEG montage, EOG, Score_EDF's read) | that model fails for that participant (`failed_autoscoring.tsv`), the others go on |
| 3bis, 7 | `channel_check_lib`: each epoch it reads (`epoch_std_uV`, `context_amplitude`), not `_read` (a whole pass for 60 sampled epochs) | that check step fails, ⚠ (the checks warn, they never decide) |
| 5 | `macrostructure_lib.detect_lights_from_channel` | falls back to the next lights source, with a check row naming the damage (already in a `try`) |
| 5 | `macrostructure_lib.load_spo2_signal` | T90 not computed, warning naming the damage (already in a `try`). Its current tolerance (`finite = x[np.isfinite(x)]`) goes: a NaN means a damaged file, whose other values are not trustworthy either |
| 6bis | `channel_check_lib.epoch_distances_uV2`, each epoch it reads (it reads them all: no extra pass) | recording failed, the run goes on |
| 2 | notebook, the re-reference test (data preloaded) | ⚠ line naming the participant (tool 2 configures, it fails nobody) |

Not checked: `autoscoring_lib`'s read of the channel names only (SleepFM respiratory aliases), tools 1, 1bis, 3 and 4
(headers, hypnograms, events), tools 8, 8bis and 9 (they read tool 7's `.fif`, refused upstream).

## 5. Tests (level proposed before running)

- quick (`test_recording_lib` or `test_brainvision_lib`): `nonfinite_text` on a Raw built in memory: finite → None; NaN
  on two channels from a given time → the text names them, the share and the time; an infinite value alone counts.
- standard (`test_brainvision_tools`, markers `tool6` and `tool7`): two hand-written BrainVision recordings
  (`brainvision_files.write_brainvision`), one with NaN from mid-recording. Tool 6 processes the healthy one, puts the
  damaged one in `failed_files.tsv` with the message, writes its summary. The same for tool 7. A third test for the
  catch-all of §2: an error forced in the analysis of one participant, the next one still processed.
- The goldens are compared as usual and must not move.

## 6. Documentation

- SPEC *Recording formats*: a paragraph *Samples that are not numbers* (why, `check_finite`, where, what each tool does).
- SPEC §6: `failed_files.tsv` reasons (`analysis: …`, the damaged-file sentence), the catch-all.
- CLAUDE.md, *Three recording formats, one reader*: one line, *every signal read is checked by `RL.check_finite` after
  loading (NaN / infinite = damaged file → participant failed)*.

## 7. Order

1. `recording_lib` + the quick test.
2. Tool 6 + its test (with §2).
3. Tool 7 + `read_context_raw` + test.
4. Tools 0, 3bis, 5, 6bis, 2.
5. SPEC, CLAUDE.md.
6. Test run at the level the user chooses; staged for the user's commit; this plan deleted at the end (own commit).
