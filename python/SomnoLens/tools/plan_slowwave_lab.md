# Plan: a lab page to compare slow-wave detectors on simulated signals

Status (2026-12-03): **phases 1 to 6 done** (the lab page, its libraries, the real mode, the documentation: SPEC.md
*Tool descriptions → Lab* and *Planned modules → Slow-wave lab: follow-ups*, TESTS.md section 14). This plan is deleted
once the user confirms phase 6.

## 1. Goal

Before a slow-wave tool enters the chain, compare the detection algorithms on signals whose slow waves are known (a ground
truth), then on real recordings. The page is a lab: it decides which methods the future chain tool offers, it is not
part of the chain itself.

- **Simulated mode** (phases 1 to 5): a generator of sleep EEG datasets with discrete slow waves whose every parameter is
  set by the user (or taken from a **scenario**: younger adult, older adult, …) and previewed live (trace, average
  waveform, time-frequency, topography), one **dataset** per condition on a **PSG montage** (3 electrodes + mastoids) or a
  **32-electrode** montage, every chosen method run on every dataset, scored against the ground truth.
- **Real mode** (phase 6, last task of v1): the same methods on a recording of a study, without ground truth (agreement
  between methods, distributions, overlay on the trace).
- **Bipolar derivations**: a later TODO, out of v1 (section 10).

The synthetic recordings of the tests (`tests/synthetic.py`) are not used: their N3 slow activity is coloured noise
(1/f^3), with no discrete wave and no position known, and changing them would change the goldens. Their background model
is reused (copied, see phase 1).

## 2. The methods compared (the catalogue)

A method = a **detector** (finds candidate waves) + a **selection rule** (keeps some), run on a **reference** (each
method's default is its paper's, editable). Philosophies are those of the recap table
(`tools/example_slowwave_scripts/Algorithmes de détection des ondes lentes – récap par philosophie.xlsx`).

### Detectors

| Id | Source | Default reference | What it does |
|---|---|---|---|
| `yasa` | `yasa.sw_detect` (YASA 0.8) | contralateral mastoid | Continuous signal, FIR band-pass, negative peaks found with an amplitude range, paired with the next positive peak, zero crossings for durations. Thresholds built in (philosophy **1**). Presets below |
| `inventory` | Port of Claudia's `2_allw_detect.py` (itself from Arthur's `05_01`, Riedner-type MATLAB code) | contralateral mastoid (Claudia: `-A2`) | Band-pass (0.5–4 Hz default, Arthur's 0.5–8 Hz as a variant), 100 Hz, a wave = negative-going zero crossing to the next one, peaks from a 5-sample smoothed derivative, no amplitude criterion (philosophy **3**). Two modes: **per 30 s epoch** (as the scripts) and **continuous** (stage = the stage under the negative peak, a wave crossing an epoch boundary kept and flagged `crosses_epoch_boundary`, as Claudia's `3b_` expects) |
| `andrillon` | Andrillon et al. 2021, *Methods → Detection of slow waves* (algorithm of G. Bernardi) | linked mastoids (TP9 / TP10) | 128 Hz, type-2 Chebyshev band-pass (< 3 dB in 1–10 Hz, ≥ 25 dB attenuation below 0.1 and above 15 Hz), every negative peak, start / end = zero crossings before the negative peak / after the positive peak; excluded: positive peak > 75 µV, within 1 s of a sample > 150 µV, shorter than 143 ms (philosophy **3** before selection) |
| `muehlroth` | Muehlroth et al. 2019 (Sci Rep), *Methods → Slow oscillation detection* (after Mölle 2002, Ngo 2013) | linked mastoids (A1 / A2) | Frontal channels in the paper, NREM (N2 + N3) only, 6th-order Butterworth 0.2–4 Hz forward and backward, the signal cut into half-waves at the zero crossings, a negative half-wave + the next positive one = a putative SO when its frequency is 0.5–1 Hz (1–2 s). Kept: trough deeper than 1.25 × the mean trough **and** PTP above 1.25 × the mean PTP of all putative SOs, per participant and channel, over the whole NREM, not per stage (philosophy **2**). Artefacts in the paper: 1 s segments with a range > 500 µV or a z-score > 5 |

On the 32-electrode montage, the average reference is offered too.

YASA presets (amplitudes in µV, durations in s):

| Preset | Band | Negative phase | Positive phase | Negative peak | PTP |
|---|---|---|---|---|---|
| `yasa_default` | 0.3–1.5 | 0.3–1.5 | 0.1–1 | 40–200 | 75–350 |
| `carrier2011` | 0.3–4 | 0.125–1.5 | 0.1–1 | ≥ 40 (cap 200) | ≥ 75 (cap 350) |
| `massimini2004` | 0.3–4 (*) | 0.3–1 | 0.1–1 | ≥ 80 (cap 200) | ≥ 140 (cap 350) |
| `thomas_carl` | 0.5–4 | 0.3–1.5 | 0.1–1 | 40–200 | 75–350 |
| `thomas_noemie` | 0.5–4 | 0.125–1 | 0.125–1 | 40–200 | 75–350 |

(*) Massimini filtered from ~0.1 Hz: to check whether YASA's filter (0.2 Hz transition band) accepts a lower bound
below 0.3 Hz. Every value is editable in the page's Advanced box.

### Selection rules (applied to the `inventory` or `andrillon` candidates)

| Id | Rule | Philosophy | Source |
|---|---|---|---|
| `none` | All candidates | 3 | Riedner-type inventory |
| `morphology` | Negative half-wave 0.25–1 s, period 0.5–2 s, \|negative peak\| 10–200 µV, positive peak 10–150 µV | 3 | Claudia `3_sw_select.py` (Bernardi 2018, Siclari 2024) |
| `ptp75` | `morphology` + PTP ≥ 75 µV | 1 | Claudia `3_` / `3b_` (Carrier's PTP part only) |
| `p80`, `p90` | `morphology` + PTP > 80th / 90th percentile | 3 + 2 | Claudia `3b_` |
| `top10` | PTP in the top 10 % (Andrillon's rule, after its own exclusions) | 3 + 2 | Andrillon 2021 |
| `mean125` | `morphology` + PTP > 1.25 × mean PTP | 2 | Claudia `3b_` (`adjusted`), Muehlroth's factor |
| `exgauss` | PTP < 150 µV (N3: 250), negative half-wave 0.25–1 s, PTP > 2 × mode of an ex-Gaussian fitted on the PTP (N3: threshold capped at 75 µV) | 3 + 2 (with 1 in N3) | Arthur `05_02` |

Relative rules are computed **per channel × stage** by default (as Claudia), or per channel over the whole recording (as
Andrillon in wakefulness, Muehlroth over the NREM): a choice in the page.

Not reproduced, on purpose: the bugs found in the scripts (×10^6 of a flat epoch in Arthur `05_01`, channel list of the
last stage in Arthur `05_02`, `sw.summary()` on `None` in Thomas4Noemie). Amplitudes are the true extremes of each
half-wave (Claudia's `*_minmax`), the derivative-based ones are kept as additional columns.

**Bernardi 2018** (spatial extent, type I / II waves) needs high-density EEG: a TODO in SPEC, not in v1. The 32-electrode
montage of the generator (local and global waves, section 3) will be its test bench.

All detectors return one table with the same columns: `channel`, `start_s`, `neg_peak_s`, `mid_crossing_s`, `pos_peak_s`,
`end_s`, `neg_amp_uV`, `pos_amp_uV`, `ptp_uV`, `neg_dur_s`, `period_s`, `slope_down`, `slope_up`, `stage`, plus the
method id and the reference used.

## 3. The generator (phase 1, `tools/slowwave_sim_lib.py`)

A **dataset** = one simulated recording (one condition), 256 Hz by default.

- **Montage** (a choice per dataset):
  - *PSG*: F3, C3, O1 + M1, M2 (3 EEG electrodes + the two mastoids, a usual low-density PSG);
  - *32 electrodes*: the Brain Products 32-channel layout (Fp1, Fp2, F7, F3, Fz, F4, F8, FC5, FC1, FC2, FC6, T7, C3, Cz,
    C4, T8, TP9, CP5, CP1, CP2, CP6, TP10, P7, P3, Pz, P4, P8, PO9, O1, Oz, O2, PO10), TP9 / TP10 as the mastoids.

  Positions from MNE's `colin27_1005` montage (the former `standard_1005`), so the page can draw topographies.
- **Spatial model**: every source (a slow wave, the alpha, the spindles, a blink) has an origin on the scalp and a
  Gaussian spread; its amplitude on an electrode decreases with the distance to the origin. The mastoids are electrodes
  like the others: they see a fraction of each wave, as in a real recording, so a mastoid reference shrinks the wave a
  little.
  - *global* slow waves: broad spread, origin frontocentral (around Fz / FCz) with a jitter;
  - *local* slow waves: narrow spread, random origin (32 electrodes mainly);
  - an optional propagation delay (distance / speed, Massimini 2004), off by default.
- **Stage blocks**: a dataset is a list of blocks (stage, minutes, slow-wave density, amplitude scale), e.g. 20 min N2 +
  20 min N3. A 30 s hypnogram is written with it.
- **Background**: per channel, Gaussian noise with a 1/f^β spectrum (β and amplitude set) plus a spatially smooth part
  (a few random sources with the spatial model, "spatial correlation" setting), optional alpha (occipital), optional
  spindles (centroparietal, density, 12–14 Hz, 0.5–2 s), white floor 0.7 µV. The smooth spectral shapes of
  `tests/synthetic.py` (`_shaped_noise`, `_power_law`, `_peak`) are **copied** into the library (a tool never imports from
  `tests/`). Sharing one copy is the existing TODO *Simulated recording generator in tool 0*, with its golden
  regeneration.
- **Slow wave template**: a negative half-wave (half-cosine, duration `d_neg`, depth `A_neg`) then a positive half-wave
  (`d_pos`, height `r × A_neg`), at the origin. Each wave draws its own values: `A_neg` mean ± sd, `r` mean ± sd, `d_neg`
  and `d_pos` mean ± sd (truncated to positive values).
- **Placement**:
  - *isolated*: waves at random times (density in waves/min), a minimal gap between two waves;
  - *trains*: trains at random times (density in trains/min), `n` waves per train (min–max), each wave starting where the
    previous one ends (rhythm ≈ 1 / (d_neg + d_pos), ~0.8 Hz), optional jitter between waves;
  - *mixed*: a share of the waves in trains.
- **Distractors** (labelled in the ground truth, not slow waves): sub-threshold delta waves (same template, smaller,
  shorter), to see what each method counts beside the true waves.
- **Artefacts** (optional, labelled): blinks / eye movements (large positive deflections, frontal), sweat drift
  (< 0.5 Hz), movement bursts (`generate_test_data.inject_movement_bursts`).
- **Scenarios**: a menu that fills every widget with a documented set of values, then editable. First set (values to
  check, section 11):
  - *Younger adult* (Muehlroth et al. 2019 / Muehlroth & Werkle-Bergner 2020): SO PTP ~123 µV, ~0.79 Hz, ~3.8 SO/min
    of NREM;
  - *Older adult* (same papers): PTP ~75 µV, ~0.78 Hz, ~3.6 SO/min;
  - *No slow waves*: the background alone (negative control: what each method "finds" in noise);
  - *Trains in N3* and *Isolated waves in N2* (K-complex-like);
  - *Wake local sleep* (Andrillon 2021): wake background with alpha, small waves (top-10 % threshold ~30 µV), 3–8 /min.

  The scenarios live in one dictionary of the library (`SCENARIOS`), each with its source, so a new one is a few lines.
- **Ground truth**:
  - `<name>_truth.tsv`, one row per injected event: `event_id`, `kind` (`sw`, `distractor`, `artefact`), `extent`
    (`global` / `local`), `train_id`, `train_pos`, `stage`, origin, spread, the times at the origin (`start_s`,
    `neg_peak_s`, `mid_crossing_s`, `pos_peak_s`, `end_s`), `d_neg_s`, `d_pos_s`, `neg_amp_uV`, `r`;
  - `<name>_truth_channels.tsv`, one row per event × channel: gain, delay, negative-peak time on that channel.
  - The true amplitudes and slopes **in a given reference** are measured at scoring on the noise-free slow-wave signal,
    re-referenced like the detection: exact for any reference, delays included.
- **Recording reference** (a setting, default *ideal*): *ideal* = each electrode written as its potential against a
  point at infinity (no real amplifier records that, harmless since each method re-references before detecting:
  (C3 − R) − (M2 − R) = C3 − M2 for any R); option *an electrode* (FCz or Cz, the usual online references, or any
  position of `colin27_1005`): its simulated potential is subtracted from every channel and it is not written, as in a
  real recording, so the datasets also exercise the re-referencing of the chain (tools 2 and 7). Said in the JSON.
- **Files**: `<name>.edf` (edfio, against the recording reference above) + `<name>_Hypnogram_remapped.txt` + the truth TSVs + `<name>.json` (montage, scenario,
  parameters, seed, library version). So a dataset can also be opened in the other tools. Reproducible from its JSON.

## 4. Scoring (phase 3, `tools/slowwave_compare_lib.py`)

- **Matching** per channel (one-to-one, closest first): a detection matches an injected slow wave when its negative peak
  lies within **±tolerance** of the wave's negative peak on that channel. Default ±150 ms, editable, to refine from the
  first results. A detection matching no slow wave is counted on a distractor, an artefact, or the background.
- **Metrics per method × dataset (× channel)**: recall, precision, F1, detected vs injected density (/min), median error
  of the negative-peak time, measured / true PTP (median), measured / true negative half-wave, detections on distractors,
  on artefacts, and false detections per minute of background.
- **Figures**: recall against the true PTP (binned) per method, with the 75 / 140 µV lines; the average waveform of the
  detected waves vs the injected ones (aligned on the negative peak, as Andrillon Fig. 3a / Muehlroth Fig. 3b); a
  method × dataset F1 table; per-channel metrics as topographies (32 electrodes) or bars (PSG); for a sweep (section 5),
  each metric against the swept parameter.
- The reference scenarios: *Younger* vs *Older adult*, same true density, as in Muehlroth & Werkle-Bergner 2020 (Table 2):
  expected, `ptp75` loses many waves in *Older* (density 1.1 vs 4.3 /min there), `muehlroth` / `mean125` much less
  (3.5 vs 3.8 /min).

## 5. The page (phase 4, `tools/lab_slowwave_detectors_voila.ipynb`)

Follows `tools/ui_lib.py` (sections, buttons by role, progress bars, Advanced boxes, messages). Each dataset × method is
wrapped: a failure records that pair as failed and the run goes on. No participant, so no Skip: a run writes its own
folder.

1. **Lab folder** (where datasets and results are kept; an exception like 1bis, the study folder picker comes with the
   real mode).
2. **Generator**: the montage, the recording reference, the scenario menu, the stage blocks, then the parameter widgets grouped as in section 3,
   and a **live preview** recomputed when a slider is released (`continuous_update=False`), on a short excerpt (2 min)
   so it stays fast (**replaced by a preview on demand of the whole dataset at phase 4b, section 12**):
   - the trace of a chosen channel (30 s window, a slider to move it), fixed clinical scale (`DISPLAY_SCALE_UV`: EEG
     150 µV per row), the ground truth shaded (slow waves, distractors, artefacts);
   - the injected slow waves on that channel aligned on their negative peak (each wave thin, the mean thick) = the "ERP"
     of the template;
   - the topography of the average wave at its negative peak (32 electrodes), the amplitude per electrode (PSG);
   - the time-frequency map of the excerpt (viridis, `dB (µV²/Hz)`, display convention) and the PSD (µV²/Hz, log guarded
     with `np.where(psd > 0, psd, np.nan)`);
   - the PTP and `d_neg` histograms of the injected waves, with the 75 and 140 µV lines (what an absolute threshold cuts).
3. **Datasets**: *Add dataset* (a name + the montage + the current parameters), duplicate, remove, the list of the
   datasets of the lab folder; *Sweep*: one parameter and a list of values → one dataset per value.
4. **Methods**: checkboxes grouped by philosophy (detector + rule), the reference of each, the editable values in an
   Advanced box, the scope of relative rules (channel × stage / channel), the matching tolerance.
5. **Run**: progress bar over dataset × method, then the metrics table (`metrics.tsv`), the detections
   (`detections/<dataset>_<method>.tsv`), the figures and an HTML report.

## 6. Phases

1. `slowwave_sim_lib.py`: montages, spatial model, generator, scenarios, ground truth (section 3). Quick tests.
2. `slowwave_lib.py`: detectors + selection rules + re-referencing (section 2), one function each, same output table.
   Quick tests. It is meant to be reused by the future chain tool.
3. `slowwave_compare_lib.py`: matching, metrics, figures (section 4). Quick tests.
4. The page (section 5). Standard test.
4b. Slopes, trough position, trough-locked time-frequency, preview on demand (section 12). Quick + standard tests.
4c. Night structure in cycles, the Mean / SD table, the preview's window and hypnospectrogram (section 13). Quick +
    standard tests.
4d. Free stage columns in a cycle, the preview's controls, the size of a dataset, the slow-wave shape described, a
    table of the datasets to compare (section 14). Quick + standard tests.
4e. The background by stage, generator version 3 (section 14). Quick + standard tests.
4f. Fewer methods shown (8, the others in a closed box), their thresholds and bands as fields (section 15). Quick +
    standard tests.
4g. One YASA algorithm with presets, variants, two philosophies (section 16). Quick + standard tests.
5. Documentation: SPEC (the page and its libraries, the catalogue, *Tests*; *Planned modules → Slow-wave and spindle
   extraction* updated; two TODOs: *Bernardi 2018 on high-density montages* and *Slow waves on bipolar derivations*,
   section 10), CLAUDE.md one line (to confirm).
6. **Real mode** (last task of v1): a study folder, a participant, the channels (tool 2's configuration and reference),
   the hypnogram (`pick_hypno_suffix`), the stages. Every method run, no ground truth: pairwise agreement between methods
   (same matching), densities and PTP distributions per stage, average waveforms, the trace with each method's detections.
   Its own questions (tool 7's filtering and flagged epochs used or not, as SPEC asks for the chain tool) are settled at
   that phase. No run on real data without asking first.

## 7. Tests (synthetic only)

- Quick, new marker `toolsw`: generator reproducible from its seed, ground truth consistent with the signal (a wave on a
  zero background found at its exact place on each channel, the mastoid fraction as the spatial model says); each
  detector finds an isolated clean wave; re-referencing (contralateral, linked mastoids, average); selection rules on
  hand-made tables (percentile, 1.25 × mean, ex-Gaussian); matching on hand-made cases.
- Standard: the page driven headlessly on a 1-minute PSG dataset with two methods, outputs present.
- No existing tool changes: `tests/test_ui_lib.py` (the new page follows the conventions) and
  `tests/test_environment_files.py` (no new package: YASA, scipy, mne, edfio are already in the three files).

Level proposed when implementing: quick for phases 1 to 3, standard at phase 4. To confirm then.

## 8. Decisions (2026-12-01)

- A Voila page, `tools/lab_slowwave_detectors_voila.ipynb`, with `slowwave_sim_lib.py`, `slowwave_lib.py`,
  `slowwave_compare_lib.py` (Q1). A **Lab folder** picker first, the study folder picker with the real mode (Q2).
- The catalogue of section 2 accepted (Muehlroth 2019 and Andrillon 2021 from their papers). The real mode is the last
  task of v1. Bernardi 2018 = a TODO note (high-density montages).
- **One dataset per condition**, on a PSG montage (3 electrodes + mastoids) or a 32-electrode montage, created / added
  with a widget, with **scenarios** that fill the parameters (younger, older adult, …) (Q3).
- **Matching with a time tolerance** around the negative peak, to refine from the results (Q4).
- **Bipolar derivations out of v1**: a later TODO, after the user has looked at the data (whether a classical montage
  can be rebuilt) (section 10).
- `2_allw_detect_continuous.py` and `explore_yasa_sw_detect.py` will not be available and are not needed: the
  continuous mode is the same detector on the whole night, YASA is covered by its presets.

## 9. Not in v1

- Spindles (the same lab could compare spindle detectors later: the generator already writes discrete spindles, their
  positions only need to go in the ground truth).
- Bernardi's spatial classification (TODO), bipolar derivations (TODO, section 10).
- **Spindle / slow-wave coupling in the generator** (TODO with spindle extraction, decided 2026-12-01): a share of the
  slow waves carrying a spindle at a set delay after the trough. In real sleep the spindles gather on the up state that
  follows the trough (Mölle 2002, Staresina 2015) and the coupling changes with age (Helfrich 2018). The trough-locked
  time-frequency map of section 12 would then show it. Today the spindles are placed at random, so that map stays flat
  in the spindle band.
- **A custom method** (noted 2026-12-01, at the end of the implementation, probably for the chain tool): start from an
  existing method and change a few of its settings, under a name of one's own. The lab's Advanced box already takes
  per-method JSON overrides; a named, saved variant is the step after. The user also found the page dense with 15
  methods for now: the default selection may be narrowed then.

## 10. Later TODO: slow waves on bipolar derivations

To write in SPEC at phase 5. The absolute thresholds (Carrier, Massimini, AASM's 75 µV) were set on referential
derivations (mastoid). A slow wave is spatially broad: a bipolar derivation between two neighbouring electrodes keeps
only their difference, so the wave is much smaller, and its polarity depends on which electrode sees it more.
Thomas4Carl applies YASA's 40 / 75 µV to `F3-C3`, `C3-O1`, `C3-T7/T3`, …: most waves are missed, differently on each
derivation. To do, once the user has looked at such data:
1. If the file allows a referential derivation (a mastoid sharing the reference part, the rule of
   `tools/plan_bipolar_montages.md`), use it with the usual thresholds.
2. Otherwise: detect on the longest antero-posterior chain, rebuilt exactly by summing the chain (`F3-C3` + `C3-O1` =
   `F3-O1`); no transverse derivation (polarity uncertain); a relative rule instead of absolute thresholds; a note that
   densities and amplitudes compare only within a study using the same montage.
3. A bipolar option in the generator to choose that relative rule, then a copy of Thomas4Carl's script with it, beside
   the original in `tools/example_slowwave_scripts/`.

## 11. Defaults to check (annotate if needed)

- PSG montage: F3, C3, O1 + M1, M2 (left electrodes, M2 contralateral), no right electrodes (decided 2026-12-01).
- 32 electrodes: the Brain Products 32-channel layout above, TP9 / TP10 as mastoids.
- Spatial spread of global / local waves: set so a mastoid sees **about a quarter** of a frontal global wave (decided
  2026-12-01, for now), shown in the preview.
- Propagation delay off by default.
- Scenario values (section 3): only *Younger* / *Older adult* come from measured values, the others are first guesses to
  correct.
- Matching tolerance ±150 ms.
- The EDF written against the ideal reference by default, a recording reference (FCz, Cz, any electrode) as an option
  (decided 2026-12-01).

## 12. Phase 4b: slopes, trough position, trough-locked time-frequency, preview on demand (decided 2026-12-01)

Asked while the user tests the page. Implemented once the user's tests are done.

### Slopes (`slowwave_lib`)

Three slopes in the common columns, in µV/s, for every detector:
- `slope_down` = negative amplitude / (negative peak − start): the descent from the down-going zero crossing to the
  trough (Riedner 2007, first segment);
- `slope_up_zc` (new) = negative amplitude / (mid crossing − negative peak): the rise from the trough to the zero
  crossing (Riedner 2007, second segment). It is YASA's `Slope` (checked in YASA's code:
  `sw_pt / (sw_midcrossing − sw_idx_neg)`, `sw_pt` = the absolute value at the trough);
- `slope_up` = PTP / (positive peak − negative peak): from the trough to the positive peak.

`yasa_slope` is removed (equal to `slope_up_zc`, a test checks it). The inventory keeps its script's instantaneous slopes
(`max_down_slope`, `max_up_slope`).

### The truth and the metrics (`slowwave_compare_lib`)

- `true_waves` gains `true_slope_down`, `true_slope_up_zc`, `true_slope_up`, measured like the true PTP on the
  noise-free signal in the method's reference: the trough = the minimum of the wave's window on that channel, the mid
  crossing = the first sample ≥ 0 after it, the positive peak = the maximum after the mid crossing. NaN for an
  `inverted` wave.
- `metrics` gains `slope_down_ratio`, `slope_up_zc_ratio`, `slope_up_ratio` (median measured / true over the matched
  waves, like `ptp_ratio`). The report's summary table adds the first two.
- Each detector measures on its own filtered signal and the truth is unfiltered: the ratios show how much each filter
  softens the slopes (YASA's default 0.3–1.5 Hz band much more than Andrillon's 1–10 Hz).

### Trough position (`slowwave_sim_lib`)

- New settings `sw_trough_pos` (where the trough lies in the negative half-wave, 0 to 1, default 0.5) and
  `sw_trough_pos_sd` (default 0). Each wave draws its own value, kept within [0.15, 0.85].
- The negative half-wave becomes two quarter-sines meeting at the trough: the descent over `pos × d_neg`, the rise over
  `(1 − pos) × d_neg`. With the half-sine, the true descending slope and the true rise to the zero crossing are always
  equal (2 × depth / `d_neg`), so a detector that mixed them up could not be caught.
- An existing dataset regenerates from its JSON identically: at 0.5 the former half-sine expression is used as is, and
  a value is drawn only when the sd is above 0, from a 7th random stream (`SeedSequence.spawn` gives the same first six).
  A test compares the signal of a scenario with a hash taken before the change.
- The truth gains a `trough_pos` column, and its `neg_peak_s` (event and per channel) becomes start + pos × `d_neg`.
  `LIB_VERSION` 2. The distractors keep the half-sine.
- In the page: two fields in the slow-wave group, sweepable like the others.
- The scenarios keep 0.5. The user's hypothesis (the descent steeper than the rise, so a trough before the middle) is
  checked on real recordings at phase 6, where the detection tables give the position ((trough − start) / negative
  half-wave). Those values then set the scenarios.

### Trough-locked time-frequency (`plot_preview`)

- The channel's signal as written (background, alpha, spindles, noise), in the preview reference (linked mastoids).
- Morlet wavelets, 2 to 30 Hz (log-spaced), computed on the whole signal then cut around each true trough of the
  channel, from −1 to +1.5 s like the waveform panel beside it: no edge effect inside a window, a window too close to
  the edge of the recording left out. Computed frequency by frequency, keeping only the windows (memory).
- Power in dB against the mean power of the stages where slow waves were injected, frequency by frequency. Not a
  baseline before the trough (in a train, the "before" holds a wave), not the whole signal (the W / N1 / REM blocks with
  alpha would show a false alpha drop around the troughs).
- A diverging colour map (`RdBu_r`, 0 dB white, symmetric limits), colour bar `dB vs <stages>`. The exception to viridis
  (which stays for absolute power) goes in SPEC *Display conventions* at phase 5.
- With the current generator it shows the waves' own power below ~4 Hz. The spindle band stays flat (section 9).

### Preview on demand (the page)

- No automatic update any more: a **Preview** button (role `read`) under the settings generates the **whole** dataset,
  the one *Add* writes (same seed), with the turning sign. Measured: PSG 20–35 min 2.5–4 s, 32 electrodes 5–9.5 s, plus
  about 1 s for the new map.
- A setting changed after a preview: an orange note *Settings changed since the preview*, the figure kept.
- Two images:
  1. the timeline and the trace, redrawn alone when the window slider or the channel changes (a fraction of a second);
  2. the summaries, drawn by the button and on a channel change, without regenerating. Rows: waveforms aligned on the
     trough | trough-locked time-frequency; topography (or bars), PSD, spectrogram; histograms of the true PTP, the
     negative half-wave, the true descending slope and the true rise to the zero crossing.
- The page draws nothing during its own execution any more: the Voila trap of commit 1a6def8 disappears at its root (the
  Image widgets stay).
- `PREVIEW_MINUTES` is removed. `max_minutes` / `scaled_blocks` stay in the library: the tests shorten the scenarios
  with them.

### Done (2026-12-01)

Implemented as above. The fingerprints of two version-1 datasets (PSG and 32 electrodes, every kind of event) were
taken before the change and are unchanged after it. Voila renders the page in 3 s. Seen on the first maps, to keep in
mind for phase 6: the template starts from a flat line with an angle, which puts a little broadband power at the
wave's start on the trough-locked map, more with an early trough (a steeper descent). Real waves rise out of the
background, so this is a limit of the template. Smoothing the onset would change the version-1 datasets: left as is.

### Tests

- Quick: `slope_up_zc` equal to YASA's `Slope`; the true slopes of a lone wave against their formula (2 × depth / `d_neg`
  at 0.5; depth / (pos × `d_neg`) and depth / ((1 − pos) × `d_neg`) with an asymmetric trough); the signal of a scenario
  unchanged (hash taken before); the trough-locked map on waves carrying a 10 Hz burst after their trough shows the
  burst; the slope ratios on hand-made matches.
- Standard: the page test follows the Preview button, the stale note and the slider redraw.

## 13. Phase 4c: night structure, the Mean / SD table, the preview's window and hypnospectrogram (asked 2026-12-02)

Asked after the user's checks of phase 4b on *Younger adult* and *No slow waves*. To confirm before implementing.

### Night structure (section 2.2 of the page, was *Stage blocks*)

- The night is a list of **cycles**. Each cycle has, for each stage in the order W, N1, N2, N3, REM: its minutes, its slow
  waves per minute and its amplitude factor (all per cycle and per stage, the user's choice). A stage at 0 min is left
  out of that cycle. The order of the stages within a cycle is the section's order (for now).
- Layout, one compact grid per cycle (the same content as one row per stage, in 4 lines instead of 6):

  ```
  Cycle 1            W      N1     N2     N3     REM
    minutes        [ 5 ]  [2.5]  [17.5] [ 15 ]  [ 5 ]
    slow waves/min [ 0 ]  [ 0 ]  [ 2.1] [ 5.8]  [ 0 ]
    amplitude ×    [ 1 ]  [ 1 ]  [ 1  ] [ 1  ]  [ 1 ]    [Remove]
  [+ Add a cycle]
  ```

- **Default: one cycle of 45 min**, half a classical cycle, so the preview stays fast (the user's request). A help line
  says it: *a classical cycle lasts about 90 min; these defaults are halved to keep the preview fast, double the minutes
  for a realistic night*.
- **Add a cycle** follows a typical night, less N3 and more REM from cycle to cycle (minutes, on the same 45 min base),
  the densities and amplitude factors copied from the last cycle (a decline of the amplitude across the night is left to
  the user):

  | cycle | W | N1 | N2 | N3 | REM |
  |---|---|---|---|---|---|
  | 1 (default) | 5 | 2.5 | 17.5 | 15 | 5 |
  | 2 | 1 | 1.5 | 22.5 | 10 | 10 |
  | 3 | 1 | 1.5 | 25 | 5 | 12.5 |
  | 4 and beyond | 1 | 1.5 | 27.5 | 0 | 15 |

  Five cycles (3.75 h here, 7.5 h doubled): N2 ~55 %, N3 ~14 %, REM ~26 % of sleep. The W of cycle 1 is the sleep
  latency, the later ones a brief awakening between cycles. Values to annotate.
- **The generator does not change**: it keeps its list of blocks. Two small functions in `slowwave_sim_lib`:
  `cycles_to_blocks(cycles)` (each cycle × stage with minutes > 0 becomes a block, in order) and
  `blocks_to_cycles(blocks)` (a new cycle starts when a block's stage does not come after the previous one's in W, N1, N2,
  N3, REM), plus `CYCLE_DEFAULTS` (the table above). So **every dataset already written regenerates identically, its JSON
  unchanged**, and *Load settings* shows an older dataset's blocks as cycles (N2 25 + N3 10 = one cycle). One limit:
  two cycles that only follow each other in the stage order (a cycle with N2 alone, then one with N3 alone) are shown
  back as one cycle. The signal is the same.
- Checks named by cycle and stage (*cycle 2, N2: 0.7 min is not a multiple of 0.5*; *cycle 3 is empty*), said by
  Preview and Add like the other wrong settings.
- The info line of the preview: *45 min (1 cycle: W 5, N1 2.5, N2 17.5, N3 15, REM 5): …*.
- A long night on 32 electrodes takes memory (7.5 h = ~1.8 GB of signal, the preview copies part of it): an orange note
  when a dataset holds more than 1 GB of signal (channels × samples × 8 bytes), computed from the settings before
  generating. Nothing is blocked.

### Scenarios

- *Younger adult*: the default cycle, N2 2.1 and N3 5.8 slow waves/min, so the night keeps the measured ~3.8 /min of
  N2 + N3 (2.1 × 17.5 + 5.8 × 15 = 123.75 waves over 32.5 min) and the former N3 / N2 density ratio (2.8).
- *Older adult*: W 5, N1 4, N2 26.5, N3 1.5, REM 8 (N3 = 3.75 % of sleep, the measured ~3.8 % of TST), N2 3.4 and N3
  6.5 /min as now: 3.57 /min of N2 + N3 (measured ~3.6).
- *No slow waves*: the *Younger adult* cycle with no slow wave.
- *Trains in N3*, *Isolated waves in N2*, *Wake local sleep*: unchanged (one cycle with their single stage).
- `DEFAULT_PARAMS['blocks']` = the default cycle (the *Younger adult* scenario is the defaults plus its distractors). The
  sources of the scenarios say what changed (one 45 min cycle, densities recomputed).

### Slow waves (section 2.3): the Mean / SD table

- The five shape settings in a table titled once (the user's choice):

  ```
                         Mean      SD between waves
  PTP on F3 (µV)        [ 123 ]   [ 30   ]
  Positive / negative   [ 0.6 ]   [ 0.1  ]
  Negative half (s)     [ 0.55]   [ 0.1  ]
  Positive half (s)     [ 0.72]   [ 0.15 ]
  Trough position       [ 0.5 ]   [ 0    ]
  ```

- A help line under it: each slow wave draws its own value from a normal distribution (mean, SD between waves), kept
  within limits (PTP ≥ 1 µV, ratio ≥ 0, half-waves ≥ 0.05 s, trough position within 0.15–0.85); SD 0 = every wave the
  same. The trough-position line stays, shortened.
- The fields of the table lose their own description, so the sweep menu of section 3 names them in full (*PTP on F3
  (µV)*, *PTP on F3, SD between waves (µV)*, …): today it shows four identical *its sd*.

### The preview

- **Window**: a *Window (s)* menu (5, 10, 20, 30, 60, 120 s, default 30) beside the channel; the slider moves by a third
  of the window (10 s at 30 s, as now) and stops one window before the end.
- **The first image, top to bottom**, the night panels sharing one time axis (minutes):
  1. the hypnogram (`edf_io_lib.draw_hypnogram`, REM in red), a thin strip;
  2. the spectrogram of the channel, multitaper on 30 s columns (`quality_lib.compute_hypnospectrogram_sxx`), 0.5–30 Hz,
     coloured by `quality_lib.spectrogram_colour_scale` (viridis, colour bar *dB (µV²/Hz)*): the toolkit's
     hypnospectrogram (SPEC *Display conventions*), kept small next to the rest;
  3. the three rows of injected events, thinner (the stage names written on them today go: the hypnogram shows them);
  4. the trace of the window, lower than today.
  The frame of the trace's window is drawn on panels 1 to 3. The whole image about 13 × 4.2 in (today 13 × 4.6 without
  the hypnospectrogram), so it fits on the screen together with the controls right above it (Preview, channel, window,
  slider; the turning sign moves above the controls so they do not jump when it empties). *Lower* is how "réduire la
  largeur" was read: the height, so everything stays visible while the sliders move. To correct if the width was meant.
- The spectrogram is computed once per preview and channel (0.1–0.2 s, kept in the page's state); the slider and the
  window only redraw.
- **The summaries**: the time-frequency map of the whole dataset leaves the second image (it is the hypnospectrogram
  now); its row keeps the topography (or the bars) and the PSD, each two columns wide.
- **Fluidity**, measured on the 45 min default cycle: PSG generation 1.0 s, trace 0.2–0.5 s, summaries 5 s; 32
  electrodes 3.7 s, 0.2 s, 4.8 s. The trace appears first (~1.5 s in PSG, ~4 s in 32 electrodes), the summaries follow.
  In the summaries, the trough-locked map takes ~2 s (24 Morlet convolutions on the whole signal): taking the signal's
  FFT once saves only 20 % (measured), not worth it. The generator itself is left alone (any change there changes the
  datasets).

### Tests

- Quick: `cycles_to_blocks` / `blocks_to_cycles` there and back on the scenarios and on a former block list; the checks
  named by cycle and stage; `CYCLE_DEFAULTS` (cycle 4 and beyond); the scenario densities (~3.8 and ~3.6 /min of
  N2 + N3); the version-1 fingerprints unchanged (the generator is untouched); the first image with the hypnospectrogram
  for each window, on PSG and 32 electrodes.
- Standard: the page test follows the cycles (Add a cycle gives cycle 2 of the table, Remove), the 0.7 min error on a
  cycle field, the Window menu (trace redrawn, slider step and end), the sweep menu's full names.
- The tests built on the *Younger adult* scenario are rerun: its night changes (W, N1, REM added), their expected values
  may need it.

### Done (2026-12-02)

Implemented as above (confirmed by the user on 2026-12-02). The version-1 fingerprints are unchanged, Voila renders the
page in 4 s. Measured on the 45 min default cycle: the spectrogram 0.1 s (once per preview and channel), the first image
0.3 s. The night's length and a wrong cycle value are said under the cycles as they are typed. Seen on the first night,
to keep in mind: the distractors are placed per minute of the whole night, so W, N1 and REM get them too (their density
is one setting for every stage, as before the cycles).

## 14. Phases 4d and 4e: free stage columns, the datasets of a run, a background by stage (asked 2026-12-02)

Eight remarks after phase 4c, settled with the user on 2026-12-02. Two phases, each its own commit: **4d** the page
(points 1 to 5 and 7), **4e** version 3 of the generator (point 8). Point 6 (where the slow waves start) is not done
now: a SPEC TODO at phase 5.

### 4d.1 Night structure: free stage columns (point 1)

- Each column of a cycle has its own stage menu (W, N1, N2, N3, REM) on top and a × under it (greyed when the cycle has
  one column left). Under each cycle, **Add a stage** (a column at the end of the cycle) and **Remove cycle** (was
  *Remove*). Any sequence can be typed (N3 → N2 → REM, an awakening in the middle of a cycle).

  ```
  Cycle 1          [W ▾]  [N1 ▾]  [N2 ▾]  [N3 ▾]  [REM ▾]
  minutes            5     2.5    17.5     15      5
  slow waves /min    0      0      2.1     5.8     0
  amplitude ×        1      1       1       1      1
                     ×      ×       ×       ×      ×
  [+ Add a stage]  [- Remove cycle]
  ```

- A new column: N2, 5 min, the slow waves per minute and the amplitude factor of the cycle's last N2 column (0 and 1
  when it has none). To annotate if another default suits better.
- A cycle becomes an ordered list of columns ({stage, minutes, sw_density, amp_scale}), the generator's stage blocks in
  a row. `cycles_to_blocks` keeps the columns above 0 min in their order and writes in each block the number of its
  cycle (`'cycle': k`, a key the generator does not read). `blocks_to_cycles` groups by that key, so a night comes back
  exactly as typed (the former limit, two cycles shown back as one, goes). Blocks without the key (every dataset
  written so far, the scenarios) keep today's rule: a new cycle when a stage does not come after the previous one in
  W, N1, N2, N3, REM. **Every dataset already written regenerates identically**: the blocks the generator reads do not
  change.
- *Add a cycle* as today: the columns of the next row of `CYCLE_DEFAULTS` in the order W, N1, N2, N3, REM, each stage
  with the slow waves per minute and amplitude of the last cycle (its last column of that stage).
- The checks name the cycle and the column (*cycle 2, column 6 (N2): 0.7 min is not a multiple of 0.5*). The help line
  under the cycles says how the columns work.

### 4d.2 Preview controls (points 2 and 3)

- The orange *Settings changed since the preview* line moves above the Preview button.
- The window becomes a slider: *Window (s)* over 5, 10, 20, 30, 60, 120 (`SelectionSlider`, default 30), under the
  channel menu and above *Trace from (s)*. The trace is redrawn when it is released, like the other slider.

### 4d.3 The size of a dataset (point 4)

Not a bug: the note appeared above 1 GB of signal, 4.5 h on 32 electrodes at 256 Hz (6 cycles of 45 min; 4 cycles =
0.7 GB). Measured: simulating takes about 3 times the signal in memory (45 min on 32 electrodes: 0.18 GB of signal,
0.54 GB at the peak, 3.6 s). So:
- the line under the cycles always gives the size: *The night: 180 min in 4 cycles, 0.71 GB of signal (32
  electrodes).*;
- the orange note from 0.5 GB of signal (`MEMORY_NOTE_GB = 0.5`): *about 3 times as much memory while it is
  simulated: the preview and the run take memory and time.* Measured again after phase 4e.

### 4d.4 The slow-wave shape described (point 5)

- A fourth column in the Mean / SD table, short:
  - PTP on F3 (µV): *trough to positive peak, F3 against linked mastoids*;
  - Positive / negative: *positive peak height / trough depth (0.6 = 60 %)*;
  - Negative half (s): *from the down-going to the up-going zero crossing*;
  - Positive half (s): *from the up-going zero crossing to the end of the wave*;
  - Trough position: *where the trough lies in the negative half (0.5 = the middle, lower = a steeper descent)*.
- A small schematic of the mean wave beside the table (`slowwave_compare_lib.plot_wave_shape(params)`, about 4 × 2 in,
  in an Image widget): the wave of the means (`wave_template`), the PTP as a vertical arrow, the two half-waves as
  brackets with their durations, the trough marked with its position, the positive peak with the ratio. Fixed axes
  (±200 µV, 2.5 s, widened when the wave is larger), so changing a mean changes the drawing. Redrawn when a mean
  changes (about 0.1 s, to measure). Drawn when the page opens: one small image in an Image widget (the Output widget
  is what stopped Voila).

### 4d.5 The datasets of a run (point 7)

- Section 3's list only serves *Load its settings* and *Remove datasets* (nothing selected by default). Section 5 gets
  its own table, **5.1 Datasets to compare**, one row per dataset of the lab folder:

  ```
  [✓] young               PSG, 45 min, Younger adult        compared in run_20261202_1530 (carrier2011, muehlroth2019)
  [✓] young_sw_ptp_uV_60  PSG, 45 min, sweep sw_ptp_uV = 60
  [ ] cap_local           32 electrodes, 20 min, Wake local sleep
  [Tick all] [Untick all]    2 of 3 datasets ticked.
  ⚠ young was already compared with ticked methods, the same tolerance and the same values (run_20261202_1530): the
    run computes it again in its own folder.
  ```

- Ticks: all ticked when the lab folder is picked, a dataset added later is ticked, the ticks are kept otherwise.
- *Compared in*: the runs of `results/` holding the detections of that dataset by a ticked method
  (`detections/<dataset>__<method>.tsv`: a method that failed does not count), with the same tolerance and the same
  values for that method (`settings.json`). Two functions in `slowwave_compare_lib`: `previous_comparisons(lab_folder)`
  (one row per run × dataset × method; an unreadable `settings.json` is said in orange) and `already_compared(...)`.
  Updated when the datasets, the ticked methods, the tolerance or the Advanced values change, and after a run.
  Informative only: it blocks nothing (each run is a folder of its own).
- *Run comparison* takes the ticked datasets, in the order of the table.

### 4e. The background by stage (point 8, generator version 3)

Today the background is the same in every stage (one 1/f noise, alpha only in W and only at Oz, spindles faint from
F3): the hypnospectrogram shows the slow waves and little else.

- A new setting `background`: `'by stage'` (the scenarios and the page) or `'uniform'` (versions 1 and 2: `bg_uV`,
  `bg_exponent`, `alpha_uV`, `spindle_density`, `spindle_uV`, `distractor_density`, the same in every stage).
  `DEFAULT_PARAMS['background'] = 'uniform'`: a dataset written before version 3 has no such key and **regenerates
  identically** (the version-1 fingerprints, plus a version-2 one taken before the change). `LIB_VERSION = 3`.
- In 2.4, a *Background* menu: *by stage*, or *the same in every stage (versions 1–2)* for a dataset loaded from
  before. *By stage* shows a table, stages in columns, each value at the source's origin:

  ```
                                W     N1    N2    N3    REM
  1/f noise (µV)               10    10    12    14     8
  1/f exponent                 1.6   2.0   2.4   2.8   2.2
  alpha at Oz (µV, 8-12 Hz)    12     4     0     0     2
  theta at Cz (µV, 4-7 Hz)      2     8     4     2     6
  beta at Cz (µV, 15-30 Hz)     4     2     1    0.5    2
  spindles (/min)               0     0     4     2     0
  spindle amplitude (µV)       20    20    20    15    20
  distractors (/min)            0     2     6    10     1
  ```

  First guesses to annotate, guided by the AASM stage definitions (alpha in W, theta in N1 and REM, spindles in N2,
  delta in N3) and Lendner et al. 2020 (the aperiodic slope is steeper in sleep than in wake). They are tuned on the
  hypnospectrogram of the default night, compared by eye with the user's example, and that image is shown to the user
  before staging. *Shared between sites*, *Amplifier floor* and the distractors' amplitude × and duration × stay one
  value each.
- How it is built:
  - the 1/f noise is generated block by block with the spectrum of its stage (the same spatial model: 8 smooth sources
    whose origins are drawn once, an independent part per electrode), blended over 1 s at each stage change with
    equal-power weights, so its amplitude has neither a dip nor a step;
  - alpha, theta and beta: one smooth spectral bump each (10, 5.5 and 20 Hz) over the night, multiplied by the
    amplitude of the stage, ramped over 1 s at a change. Alpha from Oz with an 8 cm spread (O1 71 %, F3 14 % through
    the mastoids), theta from Cz (8 cm: C3 59 %, F3 41 %), beta from Cz (10 cm, broad);
  - spindles per stage, half slow and frontal (11–13 Hz, Fz, 6 cm: F3 64 %), half fast and central (13–15 Hz, Cz,
    6 cm): the sigma band shows on F3 as on C3;
  - distractors per minute of each stage (none in W: the remark of phase 4c);
  - two more random streams (theta, beta): `spawn(9)` keeps the seven of today, so a sweep still compares like with
    like.
- Scenarios: all take `'by stage'` and the table. *Younger adult*, *Older adult*, *No slow waves*: their 6 distractors
  per minute of the whole night give way to the distractors row (265 instead of 270 on the default night). *Wake local
  sleep*: its W column keeps its current values (1/f 8 µV, alpha 10 µV). *Trains in N3* and *Isolated waves in N2* get
  the distractors of their stage (10 and 6 /min, today 0): to annotate if they should stay without.
- Not in this phase: sweeping a cell of the stage table (the sweep menu keeps the single settings).

### Point 6 (where the slow waves start): later

Global waves start around FCz (± 1 cm), local waves around a random electrode of the cap (`local_share`, 0 by default).
A setting for the origin of the global waves and a region for the local ones goes to SPEC as a TODO (phase 5).

### A slow-wave shape closer to physiology: later (asked 2026-12-02)

A second SPEC TODO (phase 5): rework the shape settings so the simulated waves look more like the recorded ones. The
user's reference is Andrillon et al. 2021 (Nat Commun, Fig. 2a-b, the average wake and sleep slow waves and their
topographies):
- a sleep slow wave starts from a positive deflection before its trough (about +20 µV, 0.1 s before), then a steep
  descent to the trough (about −55 µV, 0.15 s after the alignment point) and a slower return to a positive phase near
  0.6 s; the generator's wave today starts at a down-going zero crossing, with no positive phase before it;
- a wake slow wave is small (about −12 µV) and sharp: a brief positive peak just before a fast descent, then a slow
  return;
- their topographies differ: a central maximum in wake, a broad frontal one in sleep (with the TODO above on where the
  waves start).
To settle then: a positive phase before the trough (its height and duration, mean and SD between waves), possibly an
asymmetric return, and scenario values read on the published averages.

### Tests (proposed level: quick + the page, `-m toolsw`, plus the page conventions and its execution, a Voila render)

- 4d: cycles as columns there and back (the `cycle` key; former blocks still by the order rule; a cycle N3 → N2 → REM),
  the new column's default, the checks naming the column, `signal_gb` and the note at 0.5 GB,
  `previous_comparisons` / `already_compared` on a results folder built by hand (a failed method does not count, nor
  another tolerance), `plot_wave_shape`. The page: Add a stage, a column's menu and its ×, the window slider, the run
  table (ticks, the note after a run, a run on the ticked datasets only), section 3's selection apart.
- 4e: version-1 and version-2 fingerprints unchanged; `'uniform'` written = absent; by stage: the PSD slope steeper in
  N3 than in W, alpha on O1 in W, sigma on F3 in N2 above REM, no step at a stage change (the sd over 1 s windows
  around it), a sweep over `sw_ptp_uV` keeps the background; every scenario valid; the page's background menu (the
  table or the single fields).

### Done: phase 4d (2026-12-02)

Implemented as above (confirmed by the user on 2026-12-02: a new column is N2, the background table and the
distractors of the scenarios as proposed). Every dataset already written regenerates identically (the version-1
fingerprints pass, the blocks the generator reads are unchanged). The mean-wave drawing takes 0.2-0.3 s; its marks are
short words on the wave (negative half, positive half, trough, PTP) and the values sit in a panel on its right, so
nothing overlaps on a small wake wave nor on a wide one. Voila renders the page in 3 s.

### Done: phase 4e (2026-12-02)

Implemented as above, with what tuning on the hypnospectrogram changed (shown to the user before staging):
- the 1/f noise by stage is flat below 1 Hz (`STAGE_NOISE_FLOOR_HZ`): floored at 0.3 Hz like the uniform one, an exponent
  of 2.4-2.8 put most of it under 1 Hz, a drift of about 40 µV that bent the slow waves;
- its SD is W 4.5, N1 5, N2 6, N3 6.5, REM 4.5 µV (the table above said 10, 10, 12, 14, 8), so its power at 2 Hz stays
  that of the uniform background. At the planned values the noise made waves of its own (Carrier's precision 0.65) and
  hid the effect of a fixed threshold. With these, on whole 45 min nights (seeds 1 and 2), Carrier's recall goes from
  0.70-0.73 in younger to 0.31-0.42 in older adults while Muehlroth's stays at 0.88-0.92 and 0.89-0.90 (the finding of
  Muehlroth & Werkle-Bergner 2020), precision about 1;
- theta's bump is wider (± 1.5 Hz, a narrow line before); *Wake local sleep* keeps the default 1/f of W, alpha 10 µV;
- each source and electrode of the noise draws from its own stream (a recording-reference electrode added last leaves
  the montage's noise, tested), each piece on a fast FFT length (`next_fast_len`), then cut;
- the sweep menu leaves out the single settings of the uniform background when the background is by stage.

Versions 1 and 2 regenerate identically (their fingerprints, the version-2 ones taken before the change). The test of
the fixed threshold in older adults now runs on whole nights (12 min held about 30 waves: the gap depended on the draw).
Measured on 45 min: generation PSG 1.0 s (uniform 0.8 s), 32 electrodes 6.6 s (4.1 s); memory still about 3 times the
signal. Asked on the way: the true PTP spreads beyond the mean ± SD because the SD is that of a normal draw (a third of
the waves beyond it) and the origin jitter moves what F3 sees (0.88-1.11 of the drawn PTP, exactly 1 without jitter),
not because of the noise (the true PTP is measured on the noise-free signal): said in the help line of 2.3.

## 15. Phase 4f: fewer methods shown, their values in the page (asked 2026-12-02)

Settled with the user on 2026-12-02. Fifteen methods on four detectors made section 4 long and many differed only by
their values: the page shows eight, the others stay at hand, and each method's thresholds and bands become fields.

### The catalogue

- **Shown and ticked by default (8)**: Carrier 2011 (YASA); Thomas, Carl and Thomas, Noemie (YASA, the team's pipelines
  as they run today); Inventory + morphology (Claudia); **Inventory + top X %** (Claudia, new id `inventory_top`, X = 10
  by default, it replaces p80 and p90: X = 20 gives the former p80); Arthur (inventory 0.5-8 Hz per epoch + ex-Gaussian);
  Andrillon 2021; Muehlroth 2019. Each can be unticked.
- **Other methods**: a closed box under them (like Advanced), its methods unticked, any of them can be ticked: YASA
  defaults, Massimini 2004, Inventory all waves, Inventory per 30 s epoch + morphology, Inventory + PTP >= 75 µV,
  Inventory + 1.25 x mean PTP. Its title says how many of its methods are ticked. Nothing leaves `slowwave_lib`: the
  detectors and the rules stay, only `inventory_p80` / `inventory_p90` become `inventory_top`.
- *Tick all* / *Untick all* act on the eight; the method table (reference, stages, rule, source) stays.
- Adding a method of one's own is the *Add a variant* TODO below.

### The values of a method

- Under each ticked method, a closed box **Values** (as Advanced) holding its thresholds and bands, filled with its
  paper's values, a min and a max side by side. A changed value is said in the box's title (`⚠️ default changed: PTP
  min`), **Paper values** puts them all back. The box is hidden while the method is unticked.
- Thresholds and bands only (the user's choice):
  - YASA methods: band (Hz); negative and positive half-waves (s); negative peak, positive peak, PTP (µV); min and max;
  - inventory: band (Hz); the morphology rule: negative half-wave (s), period (s), negative peak, positive peak (µV),
    min and max; top X %: X; PTP >= 75: the threshold; 1.25 x mean: the factor;
  - Arthur: band (Hz); the PTP caps (150 µV, N3 250); negative half-wave (0.25-1 s); the factor (2 x the mode); the N3
    cap of the threshold (75 µV);
  - Andrillon: pass band (1-10 Hz); the exclusions (positive peak 75 µV, a sample above 150 µV within 1 s, a wave
    shorter than 0.143 s); the top %;
  - Muehlroth: band (0.2-4 Hz); cycle frequency (0.5-1 Hz); the factor (1.25, on the trough and the PTP); the artefact
    thresholds (range 500 µV, z 5).
- The rules take their values as arguments whose defaults are the papers' (`rule_settings` in a method's spec, beside
  the detector's `settings`): with the papers' values every output stays identical (the existing tests).
- A run records, per method, only the values that differ from the paper's (`overrides` in `settings.json`, as today),
  so 5.1's *compared in* tells a run with the papers' values from one with changed values. Checked at Run: a min above
  its max or a negative value is said in red, naming the method and the value, and nothing runs.
- The JSON box of section 4's Advanced goes (the fields replace it); its reference and relative-rule menus stay.

### TODO (SPEC, phase 5)

- **Add a variant**: the same method under another name with other values, compared in the same run (Carrier 75 µV and
  Carrier 60 µV).
- **An algorithm editor**: every parameter of a detector and a rule (filter type and order, resampling, ...).

### Tests (proposed level: quick + the page, `-m toolsw`, plus the page conventions and its execution, a Voila render)

- Quick: each rule with the papers' values gives what it gave (the existing tests); a changed value changes what it
  should (top X with X = 20 = the former p80, the mean factor, a morphology bound, a YASA threshold); `run_method` with
  `rule_settings`; the catalogue (8 shown, 6 others).
- Page: Carrier's Values box (a changed PTP min said in its title, Paper values puts it back), a min above its max
  refused at Run, a method of the Other methods box ticked and run, a run with a changed value recorded in
  `settings.json` and not *compared in* the run with the papers' values.

### Done: phase 4f (2026-12-02)

Implemented as above (confirmed by the user on 2026-12-02: X = 10 by default, Tick all / Untick all on the eight). In
`slowwave_lib`: `DEFAULT_METHODS` (the eight), `paper_values(method)` (each value the page offers, at its paper's value:
YASA's preset, `INVENTORY_BAND`, `ANDRILLON`, `MUEHLROTH`, the rules' defaults), `DETECTOR_VALUES` / `RULE_VALUES` (what
can be changed), a `rule_settings` part in each method's spec passed to its rule. The rules `p80` / `p90` / `top10`
became `top` (morphology + top X %) and `top_all` (Andrillon's, no morphology): X = 20 gives exactly the former p80
(tested), the papers' values give what they gave (the existing tests pass unchanged). A test checks that each offered
value is the default the rule uses. Section 2's catalogue tables (above) still name p80, p90 and top10: SPEC (phase 5)
takes the new names. Voila renders the page in 4 s.

## 16. Phase 4g: one YASA algorithm with presets, variants, two philosophies (asked 2026-12-02)

Settled with the user on 2026-12-02, after phase 4f. Carrier 2011, Thomas Carl, Thomas Noemie, Massimini 2004 and YASA
defaults are one detector with other values (Thomas Noemie with other stages too); the inventory alone or with its
morphology is only the first step of an algorithm, never a selection of its own.

### Two philosophies, and the inventory as a recall ceiling

- The methods are grouped by how they select: **1. Absolute threshold** (YASA, inventory + PTP >= 75 µV) and
  **2. Relative threshold** (inventory + top X %, Arthur's ex-Gaussian, Andrillon 2021, Muehlroth 2019, inventory +
  1.25 x mean PTP). The former "3. Exhaustive inventory" and "3 + 2" groups go: their selections are relative ones.
- The inventory without selection (all waves, + morphology, per 30 s epoch + morphology) becomes **No selection (recall
  ceiling)**, in Other methods: what any inventory-based method could find at most.
- `philosophy` in the catalogue and in `metrics.tsv` takes these codes (`1`, `2`, `none`); the figures follow
  (`PHILOSOPHY_ORDER`, one panel per group in the recall-by-PTP figure).

### One YASA algorithm with presets

- Section 4 shows **YASA (absolute thresholds)** once. Its Values box starts with a **Preset** menu: Carrier 2011 (the
  default), Massimini 2004, YASA defaults, Thomas Carl, Thomas Noemie. A preset fills the values and the stages it
  searches (Thomas Noemie: N1, N2, N3, REM), every value stays editable, the method's line names the preset (*YASA:
  Carrier 2011*). The presets are the catalogue's five YASA entries, so their ids and the runs already made do not
  change.

### Variants

- **Add a variant** under each shown method (YASA, top X %, Arthur, Andrillon, Muehlroth): the same method again with
  its own tick, Values box (and preset menu for YASA) and a Remove button. One run compares them side by side (Carrier
  and Thomas Carl, or Carrier at 75 µV and at 60 µV).
- Ids, stable whatever is ticked: in the order of the page, the first line of a base method keeps its id
  (`carrier2011`), the next ones of the same base get `carrier2011_v2`, `_v3`... with the label `Carrier 2011 (YASA)
  #2`. Two lines on different presets need no number (`carrier2011`, `thomas_carl`).
- `slowwave_lib.set_variants({id: (base, label)})` puts the page's variants in the catalogue before a run (the former
  ones removed), so scoring, figures and colours treat them as methods. `settings.json` gains `variants` ({id: base,
  label}) to know what a run compared; *compared in* keeps comparing id and changed values.

### Defaults to annotate

- Ticked at opening: YASA on Carrier 2011, top X %, Arthur, Andrillon, Muehlroth (five lines). Thomas Carl and Thomas
  Noemie come back as variants of YASA when wanted. **Or** open with three YASA lines (Carrier, Thomas Carl, Thomas
  Noemie) as today.

### Tests (proposed level: quick + the page, `-m toolsw`, plus the page conventions and its execution, a Voila render)

- Quick: `set_variants` (a variant scored like its base with its values, former variants removed), the philosophy
  codes, every preset's values and stages.
- Page: the preset menu (values and stages follow, the line's name), Add a variant / Remove (the ids and labels), a run
  of Carrier and a Thomas Carl variant side by side (both in `metrics.tsv`, `variants` in `settings.json`), the
  inventory without selection in Other methods.

### Done: phase 4g (2026-12-02)

Implemented as above (confirmed by the user on 2026-12-02: one YASA line at opening, five lines in all). In
`slowwave_lib`: the philosophy codes `1`, `2`, `none`, `DEFAULT_METHODS` (YASA on Carrier, top X %, Arthur, Andrillon,
Muehlroth), `YASA_METHODS` (the presets, Carrier first), `variant_id` and `set_variants` (a variant = its base method
under another id and label, the former variants removed at each call). The page keeps one line per method compared
(its tick, its Values box, the Preset menu for YASA, Add a variant under the shown methods, Remove on a variant); the
ids follow the order of the page, and every change reaches section 5's table through `METHOD_HOOKS`. A run calls
`set_variants` before scoring and writes `variants` in `settings.json`. Voila renders the page in 4 s.
Then (asked the same day): every YASA line is named `YASA`, its preset beside it by the paper's name
(`PRESET_NAMES`: Carrier 2011, Massimini 2004, YASA defaults, Thomas, Carl, Thomas, Noemie, the Preset menu too); the
catalogue labels, which name the methods in figures and tables, read `YASA (Carrier 2011)` and so on.

## 17. Phase 6: the real mode (asked 2026-12-02)

Settled with the user on 2026-12-02 (answers below), examples given by the user: `tools/ICEBERG_snippet/117.edf` (PSG,
four channels renamed F, C, O, M by tool 2, referenced to one mastoid `M` of unknown side) and
`MemoAge_pierre/data/y_S005/y_S005.cdt` (Curry, 32 electrodes with M1 and M2, no re-reference in tool 2). Both are
SomnoLens studies (tool 2's `channel_config.json`, remapped hypnograms, tool 7's epochs; ICEBERG also tool 8 / 8bis
decisions).

### The signal: the raw recording, as the papers detect

- What the methods' papers and the team's scripts do before detecting: a reference, sometimes a resampling, the
  **rejection of the artefacted segments** (visual or automatic: Muehlroth's 500 µV / z > 5 rule, Andrillon's
  exclusions, which the detectors already apply), and the band-pass of the detection itself. No broad band-pass or
  notch before. So the methods run on the **raw recording**, each with its own filter, as in the simulated mode (tool
  7's signal would be filtered twice).
- Read with `recording_lib` (EDF, BrainVision, Curry) and tool 2's configuration (`edf_io_lib.participant_config`): its
  names, its channels only (the deselected ones out), the context channels (EOG / EMG / ECG) left out, `check_finite`
  after the load.
- **Memory**: a 32-electrode night at 1000 Hz is 7 GB of signal. The recording is resampled at load to 256 Hz when its
  rate is higher (anti-aliased, well above every method's band and resampling: 100 to 128 Hz), said in the run's
  settings. To annotate if a method needs more.
- **Rejected epochs**: when the study has a decision of tool 8 or 8bis (`_epoch_decision.tsv`, `_channel_decision.tsv`,
  the most recent pre-chosen, *none* offered, as tool 9 does), every detection is still computed and kept, flagged
  `rejected` (its epoch rejected) or `channel_dropped`, and left out of the summaries and figures (the toolkit's
  rejected-data policy). The participants excluded in the registry are run, flagged, left out of the pooled summaries.

### The reference (the user's choice: the method's own when possible)

- Each method's own reference (contralateral mastoid, linked mastoids) when **both mastoids are recognized by name**
  after tool 2's renaming (M1 / M2, A1 / A2, TP9 / TP10); otherwise every method runs on **tool 2's reference** (its
  `ref_channels` subtracted, as tool 7 does) and the page says so per participant (ICEBERG 117: tool 2's `M`). The
  Advanced *Reference* menu of section 4 still forces one reference for all.
- The electrodes without a side in their name (`F`, `C`, `O`) are treated as midline by the contralateral reference.

### The page: a section 6 on real recordings

- **6.1 Study and participants**: the study folder picker (with the *Recent studies* row), its inputs found (tool 2's
  configuration, the hypnogram by `pick_hypno_suffix`, the decision folder), the participants with the toolkit's
  `ParticipantSelector` (all or a subset).
- **6.2 Run on the study**: the methods ticked in section 4 (values, variants, presets, tolerance), a run name, a
  progress bar over participant × method; a participant or a method that fails is said, the others go on. Outputs **in
  the lab folder** (the user's choice): `results/<run>/` with `settings.json` (the study, the participants, the
  methods, the values, the decision folder, the resampling), `detections/<participant>__<method>.tsv` (with
  `rejected` / `channel_dropped`), the summary tables, `figures/`, `report.html`. These are derived participant data: the
  lab folder stays on this PC, like the study.
- **6.3 Results**, for the participants pooled and per participant (a menu):
  - **agreement between methods**: for each pair, the share of A's detections that B also finds (the same one-to-one
    matching within the tolerance), a matrix per channel and all channels pooled;
  - **densities and distributions**: density per stage and method (a topography on a cap, bars on a PSG), the
    distributions of the PTP, the negative half-wave, the three slopes and the trough position;
  - **the average detected wave of each method** (its "ERP"), aligned on the trough, on the recording in one display
    reference (linked mastoids when found, else tool 2's), unfiltered;
  - **the trough-locked time-frequency map of each method** (Morlet 2-30 Hz, dB against the stages it searches,
    `RdBu_r`), on a chosen channel;
  - **the trace with the detections**: as the simulated preview (hypnogram, hypnospectrogram, the window's trace) with
    one row of marks per method, a channel menu, window and start sliders; the participant's signal loaded once and kept
    while it is shown.
- The simulated sections stay as they are; section 4's methods serve both modes.

### Tests (synthetic only; the real examples by hand)

- A small study folder written by the test from lab datasets (EDF + tool 2's configuration + hypnogram + an 8bis-like
  decision table): the real mode gives the **same detections as the simulated mode** on the same signal; the reference
  falls back to tool 2's when a mastoid is missing; a rejected epoch's detections are flagged and left out of the
  summaries; the agreement of a method with itself is 1; the page driven (6.1 to 6.3).
- The two examples given by the user: run by hand on this PC, printing only counts, timings and error messages (no
  signal, no figure read back here); the user looks at the figures. Level proposed: quick + the page (`toolsw`).

### Open, to annotate

- The resampling to 256 Hz at load (memory), the display reference of the average waves, the default channel of the
  maps (F3 when present, else the first frontal channel).

### Done: phase 6 (2026-12-03)

Implemented as above (the open points confirmed by the user on 2026-12-02), in a fourth library,
`tools/slowwave_real_lib.py` (reading, methods per channel, decisions, summaries, figures, the run's files), and a
section 6 of the page. Differences with the text above:
- **A 0.1 Hz high-pass at load** (the user's choice on 2026-12-03, `HIGHPASS_HZ`, 0.3 Hz or none in the Advanced box,
  recorded as `highpass_hz`): the raw MemoAge recording (DC-coupled) drifts by hundreds of µV, YASA refused every channel
  (its amplitude rule) and Andrillon's 150 µV exclusion kept 2 980 waves. With it: YASA (Carrier 2011) 75 731,
  Andrillon 328 402, the three others within 0.1 %; on ICEBERG 117 (filtered at acquisition) within 0.5 %.
- The loaded signal is kept in **float32** (1.4 GB for MemoAge), each channel back in float64 when a method runs.
- The outputs go to `real_results/<run>/` (not `results/`, which holds the simulated runs).
- Muehlroth's artefact segments are computed over every channel first and passed to the detector (`artefact_mask`,
  a new optional argument of `slowwave_lib.detect_muehlroth`), so a channel-at-a-time run gives what a whole-montage
  run gives (tested for every method).
- The two examples, counts and timings only: ICEBERG 117 in 97 s (92 s with the high-pass, peak 0.66 GB); MemoAge
  y_S005 in 26 min, then 80 min with the high-pass on a PC with about 2 GB free (the methods' code unchanged between the
  two, the high-pass costs 30 s at load), both with a 7.6 GB peak while MNE opens the Curry file. That peak is a TODO
  of SPEC.md (*Curry: opening a recording loads it whole*, the user's choice).

Then (asked on 2026-12-03, after a look at ICEBERG 117): no legend on the trace (the rows of marks name the colours);
6.3 showed no figure for a participant named 117 (the run's tables read back with the names as numbers), fixed in
`read_run`; the trace low-passed for reading (`Display low-pass`, 30 Hz by default, 15, 8, none) and, under it, the
signal one method detects on (`Detection signal of`, the user's choice of one row and a menu): its reference, the
high-pass at load and the detector's own filter (`slowwave_lib.detection_signal`, a copy of the detectors' filtering
lines checked by test), at most 1.3 s per channel and method on a night of 11.8 h.
