# Plan: a lab page to compare slow-wave detectors on simulated signals

Status: **draft (2026-12-01), questions in section 10 to answer before implementing.** SPEC.md, *Planned modules →
Slow-wave and spindle extraction*, will point here.

## 1. Goal

Before a slow-wave tool enters the chain, compare the detection algorithms on signals whose slow waves are known (a ground
truth), then on real recordings. The page is a lab: it decides which methods the future chain tool offers, it is not
part of the chain itself.

- **Simulated mode** (phases 1 to 5): a generator of single-channel sleep EEG with discrete slow waves whose every
  parameter is set by the user and previewed live (trace, average waveform, time-frequency), several named **conditions**
  (parameter sets), every chosen method run on every condition, scored against the ground truth.
- **Real mode** (phase 6, last task of v1): the same methods on a recording of a study, without ground truth (agreement
  between methods, distributions, overlay on the trace).
- After v1 (phase 7): a copy of Thomas4Carl's script with a detection suited to bipolar derivations.

The synthetic recordings of the tests (`tests/synthetic.py`) are not used: their N3 slow activity is coloured noise
(1/f^3), with no discrete wave and no position known, and changing them would change the goldens. Their background model
is reused (copied, see phase 1).

## 2. The methods compared (the catalogue)

A method = a **detector** (finds candidate waves) + a **selection rule** (keeps some). Philosophies are those of the
recap table (`tools/example_slowwave_scripts/Algorithmes de détection des ondes lentes – récap par philosophie.xlsx`).

### Detectors

| Id | Source | What it does |
|---|---|---|
| `yasa` | `yasa.sw_detect` (YASA 0.8) | Continuous signal, FIR band-pass, negative peaks found with an amplitude range, paired with the next positive peak, zero crossings for durations. Thresholds built in (philosophy **1**). Presets below |
| `inventory` | Port of Claudia's `2_allw_detect.py` (itself from Arthur's `05_01`, Riedner-type MATLAB code) | Band-pass (0.5–4 Hz default, Arthur's 0.5–8 Hz as a variant), 100 Hz, a wave = negative-going zero crossing to the next one, peaks from a 5-sample smoothed derivative, no amplitude criterion (philosophy **3**). Two modes: **per 30 s epoch** (as the scripts) and **continuous** (stage = the stage under the negative peak) |
| `andrillon` | Andrillon et al. 2021, *Methods → Detection of slow waves* (algorithm of G. Bernardi) | 128 Hz, type-2 Chebyshev band-pass (< 3 dB in 1–10 Hz, ≥ 25 dB attenuation below 0.1 and above 15 Hz), every negative peak, start / end = zero crossings before the negative peak / after the positive peak; excluded: positive peak > 75 µV, within 1 s of a sample > 150 µV, shorter than 143 ms (philosophy **3** before selection) |
| `muehlroth` | Muehlroth et al. 2019 (Sci Rep), *Methods → Slow oscillation detection* (after Mölle 2002, Ngo 2013) | Frontal channels referenced to linked mastoids, NREM (N2 + N3) only, 6th-order Butterworth 0.2–4 Hz forward and backward, the signal cut into half-waves at the zero crossings, a negative half-wave + the next positive one = a putative SO when its frequency is 0.5–1 Hz (1–2 s). Kept: trough deeper than 1.25 × the mean trough **and** PTP above 1.25 × the mean PTP of all putative SOs, per participant (and channel), over the whole NREM, not per stage (philosophy **2**). Artefacts in the paper: 1 s segments with a range > 500 µV or a z-score > 5 |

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
Andrillon, in wakefulness): a choice in the page.

Not reproduced, on purpose: the bugs found in the scripts (×10^6 of a flat epoch in Arthur `05_01`, channel list of the
last stage in Arthur `05_02`, `sw.summary()` on `None` in Thomas4Noemie). Amplitudes are the true extremes of each
half-wave (Claudia's `*_minmax`), the derivative-based ones are kept as additional columns.

**Bernardi 2018** (spatial extent, type I / II waves) needs high-density EEG: a TODO in SPEC, not in v1.

All detectors return one table with the same columns: `start_s`, `neg_peak_s`, `mid_crossing_s`, `pos_peak_s`, `end_s`,
`neg_amp_uV`, `pos_amp_uV`, `ptp_uV`, `neg_dur_s`, `period_s`, `slope_down`, `slope_up`, `stage`, plus the method id.

## 3. The generator (phase 1, `tools/slowwave_sim_lib.py`)

One channel per condition, in µV, at 256 Hz by default, one stage label for the whole condition (N3 by default).

- **Background**: Gaussian noise with a 1/f^β spectrum (β and amplitude set), optional alpha bump, optional spindles
  (density, 12–14 Hz, 0.5–2 s), white floor 0.7 µV. The smooth spectral shapes of `tests/synthetic.py` (`_shaped_noise`,
  `_power_law`, `_peak`) are **copied** into the library (a tool never imports from `tests/`). Sharing one copy is the
  existing TODO *Simulated recording generator in tool 0*, with its golden regeneration.
- **Slow wave template**: a negative half-wave (half-cosine, duration `d_neg`, depth `A_neg`) then a positive half-wave
  (`d_pos`, height `r × A_neg`). Each wave draws its own values: `A_neg` mean ± sd, `r` mean ± sd, `d_neg` and `d_pos`
  mean ± sd (truncated to positive values).
- **Placement**:
  - *isolated*: waves at random times (density in waves/min), a minimal gap between two waves;
  - *trains*: trains at random times (density in trains/min), `n` waves per train (min–max), each wave starting where the
    previous one ends (rhythm ≈ 1 / (d_neg + d_pos), ~0.8 Hz), optional jitter between waves;
  - *mixed*: a share of the waves in trains.
- **Distractors** (labelled in the ground truth, not slow waves): sub-threshold delta waves (same template, smaller,
  shorter), to see what each method counts beside the true waves.
- **Artefacts** (optional, labelled): blinks / eye movements (large positive deflections), sweat drift (< 0.5 Hz),
  movement bursts (`generate_test_data.inject_movement_bursts`).
- **Derivation**: *referential* (the wave as generated) or *bipolar* (two sites seeing the same wave with gains `g_a`,
  `g_b`, each with its own background, the channel = a − b). Shows what a bipolar derivation does to each method (phase 7).
- **Ground truth**: one row per injected event: `event_id`, `kind` (`sw`, `distractor`, `artefact`), `train_id`,
  `train_pos`, `start_s`, `neg_peak_s`, `mid_crossing_s`, `pos_peak_s`, `end_s`, `neg_amp_uV`, `pos_amp_uV`, `ptp_uV`,
  `d_neg_s`, `d_pos_s`, `slope_down`, `slope_up`. Amplitudes are those of the channel (after the bipolar difference).
- Reproducible: a condition = its parameters + a seed.

## 4. Scoring (phase 3, `tools/slowwave_compare_lib.py`)

- **Matching** (one-to-one, closest negative peak first): a detection matches an injected slow wave when its negative
  peak falls inside the wave's negative half-wave (`start_s` to `mid_crossing_s`). A detection matching no slow wave is
  counted on a distractor, an artefact, or the background.
- **Metrics per method × condition**: recall, precision, F1, detected vs injected density (/min), median error of the
  negative-peak time, measured / true PTP (median), measured / true negative half-wave, detections on distractors, on
  artefacts, and false detections per minute of background.
- **Figures**: recall against the injected PTP (binned) per method, with the 75 / 140 µV lines; the average waveform of
  the detected waves vs the injected ones (aligned on the negative peak, as Andrillon Fig. 3a / Muehlroth Fig. 3b); a
  method × condition F1 table; for a sweep (section 5), each metric against the swept parameter.
- A reference scenario taken from Muehlroth et al. 2019 (*Results*) and Muehlroth & Werkle-Bergner 2020 (Table 2,
  Fig. 3): two conditions with the same true density (~3.8 SO/min of NREM) and frequency (~0.79 Hz), amplitudes
  ~123 µV ("younger") vs ~75 µV ("older"). Expected, as in their Table 2: `ptp75` loses many waves in "older" (density
  1.1 vs 4.3 /min), `muehlroth` / `mean125` much less (3.5 vs 3.8 /min).

## 5. The page (phase 4, Voila)

Follows `tools/ui_lib.py` (sections, buttons by role, progress bars, Advanced boxes, messages). Each condition × method
is wrapped: a failure records that pair as failed and the run goes on. No participant, so no Skip: a run writes its own
folder.

1. **Lab folder** (where conditions and results are kept). See Q2.
2. **Generator**: the parameter widgets grouped as in section 3, and a **live preview** recomputed when a slider is
   released (`continuous_update=False`), on a short excerpt (2 min) so it stays fast:
   - the trace (30 s window, a slider to move it), fixed clinical scale (`DISPLAY_SCALE_UV`: EEG 150 µV per row), the
     ground truth shaded (slow waves, distractors, artefacts);
   - the injected slow waves aligned on their negative peak (each wave thin, the mean thick) = the "ERP" of the template;
   - the time-frequency map of the excerpt (viridis, `dB (µV²/Hz)`, display convention) and the PSD (µV²/Hz, log guarded
     with `np.where(psd > 0, psd, np.nan)`);
   - the PTP and `d_neg` histograms of the injected waves, with the 75 and 140 µV lines (what an absolute threshold cuts).
3. **Conditions**: *Add condition* (name + the current parameters), duplicate, remove; *Sweep*: one parameter and a list
   of values → one condition per value. Each condition saved as `<name>.edf` (edfio) + `<name>_truth.tsv` +
   `<name>.json` (parameters, seed, library version), so it can also be opened in other tools.
4. **Methods**: checkboxes grouped by philosophy (detector + rule), the editable values in an Advanced box, the scope of
   relative rules (channel × stage / channel).
5. **Run**: progress bar over condition × method, then the metrics table (`metrics.tsv`), the detections
   (`detections/<condition>_<method>.tsv`), the figures and an HTML report.

## 6. Phases

1. `slowwave_sim_lib.py`: generator + ground truth (section 3). Quick tests.
2. `slowwave_lib.py`: detectors + selection rules (section 2), one function each, same output table. Quick tests. It is
   meant to be reused by the future chain tool.
3. `slowwave_compare_lib.py`: matching, metrics, figures (section 4). Quick tests.
4. The page (section 5), with the reference scenario of section 4 as the first conditions offered. Standard test.
5. Documentation: SPEC (the page and its libraries, the catalogue, *Tests*; *Planned modules → Slow-wave and spindle
   extraction* updated; a TODO *Bernardi 2018 on high-density montages*), CLAUDE.md one line (to confirm).
6. **Real mode** (last task of v1): a study folder, a participant, a channel (tool 2's configuration and reference), the
   hypnogram (`pick_hypno_suffix`), the stages. Every method run, no ground truth: pairwise agreement between methods
   (same matching), densities and PTP distributions per stage, average waveforms, the trace with each method's detections.
   Its own questions (tool 7's filtering and flagged epochs used or not, as SPEC asks for the chain tool) are settled at
   that phase. No run on real data without asking first.
7. After v1: a copy of `Thomas4Carl_extract_features_l775-l801_yasa.py` with a detection suited to bipolar derivations
   (section 7), beside the original in `tools/example_slowwave_scripts/`.

## 7. Bipolar derivations (for phase 7)

The absolute thresholds (Carrier, Massimini, AASM's 75 µV) were set on referential derivations (mastoid). A slow wave is
spatially broad: a bipolar derivation between two neighbouring electrodes keeps only their difference, so the wave is
much smaller, and its polarity depends on which electrode sees it more. Thomas4Carl applies YASA's 40 / 75 µV to `F3-C3`,
`C3-O1`, `C3-T7/T3`, …: most waves are missed, differently on each derivation.

What the copy would do:
1. If the file allows a referential derivation (a mastoid sharing the reference part, the rule of
   `tools/plan_bipolar_montages.md`), use it with the usual thresholds.
2. Otherwise:
   - detect on the longest antero-posterior chain, rebuilt exactly by summing the chain (`F3-C3` + `C3-O1` = `F3-O1`,
     same for the right side): the anterior electrode sees the wave most, so the negative half-wave stays negative and
     the amplitude is the largest available. No transverse derivation (`C3-T7`, `T7-O1`, polarity uncertain);
   - no absolute amplitude threshold: a relative rule per channel × stage (the one phases 1 to 5 show to be the most
     robust on simulated bipolar conditions);
   - a note in the outputs: densities and amplitudes are not comparable with referential values from the literature,
     only within a study using the same montage.

## 8. Tests (synthetic only)

- Quick, new marker `toolsw`: generator reproducible from its seed, ground truth consistent with the signal (a wave on a
  zero background found at its exact place); each detector finds an isolated clean wave; selection rules on hand-made
  tables (percentile, 1.25 × mean, ex-Gaussian); matching on hand-made cases.
- Standard: the page driven headlessly on a 1-minute condition with two methods, outputs present.
- No existing tool changes: `tests/test_ui_lib.py` (the new page follows the conventions) and
  `tests/test_environment_files.py` (no new package: YASA, scipy, mne, edfio are already in the three files).

Level proposed when implementing: quick for phases 1 to 3, standard at phase 4. To confirm then.

## 9. Decisions (2026-12-01)

- A Voila page. The catalogue of section 2 accepted (Muehlroth and Andrillon from their papers, received). The real mode
  is the last task of v1. Bernardi 2018 = a TODO note (high-density montages).
- `2_allw_detect_continuous.py` and `explore_yasa_sw_detect.py` will not be available and are not needed: the
  continuous mode is the same detector on the whole night (stage = the stage under the negative peak, a wave crossing an
  epoch boundary kept, flagged `crosses_epoch_boundary` as Claudia's `3b_` expects), YASA is covered by its presets.

## 10. Questions

- **Q1, names**: page `tools/lab_slowwave_detectors_voila.ipynb` (outside the numbered chain, listed after the tools),
  libraries `slowwave_sim_lib.py`, `slowwave_lib.py`, `slowwave_compare_lib.py`. Or a number (e.g. `10a_`)?
- **Q2, first picker**: in simulated mode there is no study. A **Lab folder** picker (an exception like 1bis), the study
  folder picker added in phase 6 for the real mode?
- **Q3, one channel per condition** in v1, with the bipolar option of section 3 (two sites → one derivation), rather than
  a multi-channel generator?
- **Q4, matching**: a detection matches when its negative peak lies in the injected negative half-wave. Or a time
  tolerance (e.g. ±150 ms around the negative peak)?
