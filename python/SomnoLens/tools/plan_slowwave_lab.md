# Plan: a lab page to compare slow-wave detectors on simulated signals

Status: **questions answered (2026-12-01), waiting for confirmation before implementing.** The defaults of section 11
can be annotated. SPEC.md, *Planned modules → Slow-wave and spindle extraction*, will point here.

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
