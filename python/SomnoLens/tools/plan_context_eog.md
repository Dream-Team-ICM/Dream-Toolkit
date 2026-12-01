# Plan: tool 2's context channels: the amplitude check on demand, horizontal and vertical EOG

Status: **implemented (2026-11-30)**, the questions of section 9 answered (Q1 to Q5 at its end). The measure of section 4: SPEC §3bis (YASA: hEOG by default; SleepFM: neutral). Tests to run.

## 1. The need

Reported on 2026-11-30 while using tool 2 on Curry recordings:

1. **Section 2 looks frozen.** *Save selection* does nothing until the amplitude check of the ECG and chin EMG (Section 3)
   ends. The cause is the order of the work, not a broken button. *Scan* builds Section 2, then runs `context_choosing()` in
   the same callback, and that function reads the signal right away (`amplitude_measure` on the first 3 recordings of each
   configuration). While the callback runs, the kernel queues the click and runs it only at the end. On Curry, opening a
   `.cdt` loads the whole file (about 15 s for 7 GB, `curry_lib`), and the check opens each recording once per channel (ECG,
   then EMG): 6 openings per configuration. Meanwhile the page shows a still grey text, against the rule *a bar never stays
   still while a step works*.
2. **Horizontal and vertical EOG.** The Curry recordings hold **bipolar** EOG channels (one channel per pair, e.g. `HEO`,
   `VEO`), not one electrode per eye. Section 3 has only *EOG Left* / *EOG Right*. Today, two such channels whose names say
   neither left nor right fill those two menus in file order (`detect_context_channels`), so tool 3bis's default GSSC mode
   (`L − R bipolar`) would compute `HEO − VEO`, a meaningless signal.

Decided on 2026-11-30:
- **An explicit button** runs the amplitude check (sections 2 and 3 usable as soon as the scan ends).
- **Scope**: the fix + horizontal / vertical EOG, with every consumer. EMG by site and several ECG stay a TODO.
- **Tool 3bis**: the hEOG by default for every model when no left / right EOG is declared, the vEOG offered but never chosen
  by default. YASA's default is **measured first** (section 4): with vs without the hEOG.

## 2. Part A: the amplitude check on demand (tool 2, Section 3)

- *Scan* builds Section 3 **without reading any signal**: the menus, the *Divide by* fields, and under them a line *ECG and
  chin EMG amplitude not checked yet* (muted).
- A **Check amplitude** button (role `read`) under the accordion, before *Save context selection*. It reads the first
  `AMPLITUDE_CHECK_RECORDINGS` (3) recordings of each configuration, with a `UI.progress_bar` over the recordings to read
  (`config. 2: recording 2/3`), then fills every configuration's line as today (`CC.context_gain_advice`).
- **One opening per recording**: a new `channel_check_lib.context_amplitudes(path, wanted, divisors=None)` (`wanted` =
  `{role: original name}`) opens the recording once and measures each role with the current code. `context_amplitude(path,
  orig, role, divide_by)` becomes a call to it with one role: **same numbers**. `context_amplitude_warnings` (tool 7's context
  check, tool 3bis's channel checks) uses it too: one opening instead of two per participant, same warnings.
- After the check, a *Divide by* change updates the line from the cache, as today (no read). A menu changed to a channel the
  check has not read shows *not checked: click Check amplitude* (no automatic read, so no hidden wait).
- The check stays optional: *Save context selection* never waits for it.

## 3. Part B: two new context roles

### 3.1 The channel configuration (`channel_config.json`)

Two **additive, optional** keys in the `context_channels` block, after the EOG keys:

| Role | Menu | What it holds | Label in tools 7 / 8 / 0 |
|---|---|---|---|
| `eog_left`, `eog_right` | EOG Left / EOG Right | one electrode per eye (unchanged) | `EOG-L`, `EOG-R` |
| `eog_horizontal` | EOG Horizontal | one **bipolar** channel, outer canthi (left − right or right − left) | `hEOG` |
| `eog_vertical` | EOG Vertical | one **bipolar** channel, above − below one eye | `vEOG` |

`(none)` entries are dropped as today, so a JSON without the new keys stays **byte-identical**. Both kinds can be declared
together (e.g. LOC, ROC and VEOG). *Divide by* works for the new roles like for the others (`context_gain`).

A bipolar channel holds no reference term: `recording_lib.eog_reference` is never applied to it (it stays as recorded, like
the `L − R` derivation of two EOG today).

### 3.2 Detection by name

- `edf_io_lib.detect_context_channels` (one copy: **tool 2 imports it** and its notebook copy goes, tool 0 already imports
  it) gains `eog_horizontal` / `eog_vertical`:
  horizontal = `^(H[-_ ]?EOG?|EOG[-_ ]?H)$`, vertical = `^(V[-_ ]?EOG?|EOG[-_ ]?V)$` (case-insensitive). To confirm on the
  real names (section 9, Q1).
- The fill of *EOG Left* / *EOG Right* with the EOG left over **skips** the channels taken as horizontal / vertical. The rest
  of the rule is unchanged (`IO` in the BrainVision study still falls into *EOG Right*, Q5).
- **EOG typing by name**, so that `HEO` / `VEO` (no `eog` in the name) count as EOG everywhere:
  `brainvision_lib.EOG_NAME_RE` (BrainVision and Curry readers), `recording_lib.EOG_NAME_RE` (never an EEG electrode in tool
  3bis, never in an average reference) and `edf_io_lib.detect_channel_types` (tool 1 inspects them as EOG) gain `^[HV]EO$`.
  `HEOG` / `VEOG` already match through `eog`.
- Monopolar Neuroscan names (`HEOL`, `HEOR`, `VEOU`, `VEOL`) are out of scope: they are declared by hand in the menus.

### 3.3 Tool 2, Section 3

`CTX_SLOTS` gains *EOG Horizontal* and *EOG Vertical* after *EOG Right*. A help line says: *Left / Right = one electrode
per eye; Horizontal / Vertical = one bipolar channel per pair (e.g. HEO, VEO)*. Nothing else changes in the save (Section 6
fans the block out per participant).

### 3.4 Consumers

| Tool / library | Change |
|---|---|
| `edf_io_lib` (`CONTEXT_ROLES`, `CONTEXT_ROLE_TYPE`, `CONTEXT_ROLE_LABEL`, `read_context_raw`) | the two roles, type `eog`, labels `hEOG` / `vEOG`, the EOG display band-pass 0.3-35 Hz, **never** `eog_reference`. Order: EOG-L, EOG-R, hEOG, vEOG, EMG, ECG. Tool 7's `[H]` companion and tool 0's context channels follow. |
| `qc_rejected_epochs_lib.CTX_COLOR` (tools 8, 0) | `hEOG`, `vEOG` in the EOG teal. The scale is by type (`DISPLAY_SCALE_UV['EOG']` = 300 µV): unchanged. |
| `autoscoring_lib`, GSSC | `EOG_MODES` + `GSSC_EOG_ROLES`: `Horizontal (hEOG)` → (`eog_horizontal`,), `Vertical (vEOG)` → (`eog_vertical`,). `GSSC_EOG_PREFERRED` = `L − R bipolar`, `Horizontal (hEOG)`, then the current ones: the hEOG is the default when no left + right pair is declared (it is the same signal as `L − R`), the vEOG never. `load_eog` reads the one channel, divides it, no reference. |
| `autoscoring_lib`, YASA | `YASA_EOG_ROLES` + `Horizontal`, `Vertical`. `YASA_EOG_PREFERRED` = `Left`, `Right`, then `Horizontal` **if section 4 says so** (else the default is `None` and the hEOG stays in the menu). `score_night_yasa` reads it as recorded, with a note *horizontal bipolar EOG, not the LOC-M2 YASA was trained on*. |
| `autoscoring_lib`, SleepFM | when no left / right EOG is declared, the hEOG goes in as `EOG1` (noted), the vEOG never. To check against SleepFM's channel groups while implementing. |
| `autoscoring_lib` (`MODEL_CONTEXT_ROLES`, `eog_used`, `sleepfm_channels_text`, `missing_channel_lines`) | the new roles where the model may receive them (so *Divide by* is recorded and compared at Skip). |
| Tool 3bis notebook | the EOG count of the scan (`eog_left or eog_right`) counts the new roles. The report's EOG names (`EOG-L` / `EOG-R` / `EOG L-R`) gain `hEOG` / `vEOG`. Menus: built from the roles (`eog_counts`, `menu_options`), nothing else. |
| `channel_check_lib` | the EOG checks (`channel_quality_warnings`, `{label: original}`) take the new labels as they are. `eeg_pool` and `identical_channels_lib` already leave out every declared context channel. |
| Tools 5, 6, 6bis, 8bis, 9 | nothing (they do not read the context roles). |

## 4. YASA with and without the hEOG (before choosing YASA's default)

A measure, **on real recordings: only run after the user's go** (only kappa / F1 per night reach Claude, never the signal).
A script in the scratchpad (not in the repository), that scores like `score_night_yasa` (same EEG, chin EMG, YASA 0.8.1) and
compares with the expert hypnogram through `autoscoring_compare_lib` (Section 4's computation):

- **PSG EDF nights with an expert hypnogram** (E1, E2, M1, M2 present), three EOG inputs, the rest identical:
  `E1-M2` (what YASA was trained on), `E1 − E2` (a horizontal bipolar EOG built from the two electrodes), none.
- **Curry nights with an expert hypnogram**, if there are some: `HEO` as recorded vs none.
- Per night: Cohen's kappa, accuracy, F1 per stage. Then the paired difference per night (hEOG − none, and `E1-M2` − hEOG).

Limit: AASM E1 / E2 sit 1 cm below / above the outer canthi, so `E1 − E2` also holds a vertical part, unlike a true HEO.
Rule for the default: hEOG if its kappa is not lower than *none* on average and no stage F1 drops markedly (N3, N1, R
watched first), else `None`. The numbers go to SPEC §3bis.

## 5. Backward compatibility

- A JSON without the new keys: same reads, same outputs everywhere (tool 7's companion, tool 3bis's inputs and parameters,
  tool 8's display).
- Tool 2: the same JSON for the same choices. Only the moment of the amplitude check changes (a button).
- `context_amplitude` and `context_amplitude_warnings`: same numbers, same texts, one opening fewer.
- Detection: the prefill changes only for channels named like `HEO` / `VEO` / `HEOG` / `VEOG` (they no longer fill *EOG
  Left* / *EOG Right*). The EOG typing changes only for `HEO` / `VEO`.
- Tool 3bis: the defaults stay the same when a left + right pair is declared. A night scored before and rescanned keeps its
  recorded EOG mode (Skip compares the settings as today).

## 6. Tests

- `test_edf_io_lib`: detection with `HEO` / `VEO` / `HEOG` / `VEOG` (and with LOC, ROC + VEOG), current cases unchanged.
- `test_context_gain`: `context_amplitudes` gives the same numbers as one `context_amplitude` per role. The two tool-2 tests
  click **Check amplitude** before reading the lines, plus one test: after the scan, no recording has been read
  (the line says *not checked yet*) and *Save selection* works right away.
- `read_context_raw` with `eog_horizontal` / `eog_vertical` on a synthetic recording: labels, type, filter, no reference.
- `autoscoring_lib`: `load_eog` in `Horizontal (hEOG)` mode, the menus (`eog_counts`, `menu_default`) with only a hEOG
  declared, `eog_used`.
- Test level: proposed at implementation (likely *standard* with `tool2`, `tool3bis`, `tool7`, `tool8`, `tool0`,
  `edf_io_lib`). The golden data should not change (no new key in their JSONs): to confirm by the tests.

## 7. Documentation

- SPEC §2 (Section 3: the button, the new roles, the JSON example), *Cross-cutting* (context channels), §3bis (EOG modes,
  the YASA measure), §7 (`[H]` labels), §8 (`CTX_COLOR`), *Recording formats* (`HEO` / `VEO` typed EOG). The TODO *Tool 2:
  richer context channels* keeps only EMG by site and several ECG.
- CLAUDE.md: the context-channel reminder lists the two new roles (and `hEOG` / `vEOG` in the `[H]` labels).
- TESTS.md: the new tests.

## 8. Order of work

1. Part A (tool 2's button, `context_amplitudes`) + its tests: it fixes the reported freeze on its own.
2. Section 4's measure (after the user's go on the data), to set YASA's default.
3. Part B: detection + typing, tool 2's menus, `edf_io_lib` roles (tools 7, 8, 0), tool 3bis, tests.
4. Documentation, then a check on a Curry recording in tool 2 (by the user, or by Claude with the user's go).

## 9. Open questions

- **Q1**: the exact names of the bipolar EOG in the Curry recordings (`HEO` / `VEO`?), and whether the `.dpo` lists them in
  the EEG group or with the *others*. Or may Claude read the channel names of one Curry header (names only)?
- **Q2**: which nights for section 4? The local PSG EDF nights with an expert hypnogram (how many?), and Curry nights with an
  expert hypnogram if there are some.
- **Q3**: the role names `eog_horizontal` / `eog_vertical` and the labels `HEOG` / `VEOG`: OK?
- **Q4**: SleepFM with only a hEOG: give it as `EOG1` (proposed) or no EOG?
- **Q5**: `IO` (infra-orbital, a vertical electrode against the online reference) is declared as *EOG Right* in the BrainVision
  study. Keep it so (proposed: unchanged, it is a monopolar electrode, not a bipolar vEOG)?

Answers (2026-11-30):
- **Q1**: the channels are named `hEOG` and `vEOG` in the current Curry study, but bipolar EOG are not a Curry matter: the
  roles must work for **every format** (EDF, BrainVision, Curry), declared by hand when the detection does not find them.
  The tests cover the three formats.
- **Q2**: Curry: `MemoAge_pierre/data/y_S005` (outside the repository, read only). EDF: `tools/ICEBERG_snippet/117.edf`.
- **Q3**: JSON keys `eog_horizontal` / `eog_vertical` OK; the labels shown are **`hEOG` / `vEOG`** (not HEOG / VEOG).
- **Q4**: SleepFM gets the hEOG, **measured like YASA** (with vs without, section 4).
- **Q5**: `IO` stays *EOG Right*.
