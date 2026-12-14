# Plan: the slow-wave generator calibrated on real nights (ANPHY)

Asked on 2026-12-11. Nothing of the toolkit is changed yet: the measures and the prototype below ran outside the
repository. To annotate, then confirm before any implementation.

## 1. The data

ANPHY-Sleep (Wei et al. 2024, CC0), healthy adults, one night each, 83 EEG at 1000 Hz. Measures on F3 against the linked
mastoids (TP9 / TP10), the convention of `sw_ptp_uV`, and on the 69 electrodes that have a standard position.

- **The authors' cleaning matrices are applied**, per (epoch, channel): a wave counts only when its electrode and both
  mastoids are clean in its epoch. Their rows follow **the order of the EDF file (CP5 last)**, not the order of the
  position file, although the latter looks more natural: with the EDF order the marks fall on the abnormal cells.
- **22 participants kept of 29.** Left out: EPCTL05 (its matrix is a copy of EPCTL04's), 06 and 08 (user's choice), 14,
  16 and 23 (frontal electrodes popping, unmarked: 37 to 45 % of their N2 waves on 1 or 2 channels, 15 to 30 % in the
  others), 18 (massive drifts in N2). Left out on signs of bad signal only, never because their waves are large or small.

## 2. What the real nights say

Median of the 22 participants [quartiles], the scenario *Younger adult* of today measured by the same functions.

| On F3 | N2 real | N2 today | N3 real | N3 today |
|---|---|---|---|---|
| Waves of 75 µV and more, per min | 5.3 [4.1-6.3] | 2.0 | **26.5 [20.5-32.9]** | 5.3 |
| Waves of 140 µV and more, per min | 1.7 [0.9-2.3] | 0.6 | 5.8 [3.6-9.6] | 1.5 |
| Kept by Muehlroth 2019, per min | 1.7 [1.4-2.1] | 2.3 | 8.3 [7.5-9.5] | 5.7 |
| Their PTP (µV) | 144 [119-161] | 113 | 135 [118-149] | 118 |
| Kept by YASA Carrier, per min | 2.3 [2.0-2.9] | 1.5 | **16.1 [11.2-19.7]** | 3.8 |
| Theta power, 4-7 Hz (µV²/Hz) | 5.5 | 1.2 | 10.0 | 0.6 |

![Real nights, the generator today and the prototype](plan_slowwave_calibration.png)

1. **Today's values copy what Muehlroth's method detects** (2.1 and 5.8 per min, 123 µV), and the real nights agree with
   the paper. But a method's detections are not the waves of the signal: real N3 holds five times more waves of 75 µV.
2. **No gap between small and large waves.** The real amplitudes fall continuously. Today's generator makes a group
   around 120 µV, a group of distractors around 35 µV and almost nothing between them, which makes sorting them too easy.
3. **In N3 the waves follow each other**: the next one comes 1 to 1.25 s later most often. Today: never under 2 s.
4. **Their shape**: a narrower trough than a half-sine, a smaller positive phase (more so in N2), durations twice as
   variable (SD about 0.2 s, not 0.1). The positive phase *before* the trough (SPEC TODO) appears by itself in N3 once
   the waves come in trains. It is small in N2 (+5 µV before a trough of -160).
5. **The background is too quiet**: 5 times in N2 and 16 times in N3 for the theta band. Its slope breaks near 12 Hz, which
   one exponent cannot give.
6. **In space**: the waves start anywhere on a wide region around Fz (today: within 1 to 2 cm of FCz), spread wider (11 to 13 cm,
   not 9.7) and travel (about 2.5 m/s as measured, close to Massimini 2004's 2.7). Fast spindles are parietal, not
   central.

**A caution for the truth.** The same epochs with shuffled phases (same spectrum, no wave) hold as many waves of 75 µV:
28.5 per min against 23.8 in N3, 6.5 against 4.6 in N2. Only the large ones go beyond chance (200 µV and more: 1.8
against 0.4 in N3, 0.8 against 0.01 in N2), above all by their trough. Below about 100 µV, "a real slow wave" and "a
fluctuation of the delta activity" cannot be told apart on one channel, and no detector should be blamed for it.

## 3. The prototype

Four tries, adjusted by hand on F3, 4 simulated nights. It gives most of the curves of the figure (blue), and:

| Waves per min on F3 | N2 real | N2 today | N2 prototype | N3 real | N3 today | N3 prototype |
|---|---|---|---|---|---|---|
| YASA Carrier | 2.3 | 1.5 | 2.6 | 16.1 | 4.0 | 15.7 |
| Inventory + top 10 % | 1.8 | 1.2 | 2.3 | 3.8 | 1.8 | 3.7 |
| Arthur ex-Gaussian * | 10.0 | 11.0 | **5.8** | 23.8 | 20.4 | **18.7** |
| Andrillon 2021 * | 12.8 | 15.6 | 9.6 | 44.0 | 26.8 | 41.8 |
| Muehlroth 2019 | 1.7 | 2.3 | 2.1 | 8.3 | 5.8 | 7.8 |

(* these two played no part in the adjustment.)

**It changes the lab's answers.** Waves of 75 µV and more in N3: Muehlroth finds 44 % of them, not 89 %. Of YASA
Carrier's detections, 68 % are such waves, not 99 %. The scores of today are flattering, and not by the same amount for
each method.

**Not matched yet**: N2 for Arthur and Andrillon (further from the real nights than today for Arthur); N1, REM and wake
(the small waves are too few: Andrillon 1.0 per min in N1 against 5.1); the waves are not deep enough at Fp1 and over the
parietal electrodes; the large waves of wake, mostly eye and body movements, are left to the artefacts.

## 4. Proposed changes (generator version 4)

Gated by a new setting `slow_waves` = `'by stage'`, absent = the former behaviour: **every dataset already made
regenerates identically** (fingerprints of versions 1 to 3 taken first).

1. **A table of the slow waves by stage**, as the background has one. First values (prototype):

   | | N1 | N2 | N3 |
   |---|---|---|---|
   | Waves per min (all sizes) | 1.5 | 8 | 44 |
   | PTP, median (µV) and spread of its log | 80, 0.5 | 80, 0.68 | 70, 0.58 |
   | Positive / negative phase | 0.35 | 0.22 | 0.45 |
   | Negative, positive half-wave (s) | 0.50, 0.60 | 0.50, 0.65 | 0.46, 0.50 |
   | Waves that follow the previous one at once | 10 % | 15 % | 70 % |

   The amplitude follows a log-normal law (many small waves, a few very large), which replaces the distractors.
2. **Placement**: the waves in order, with no gap inside a train and random gaps elsewhere. 44 waves per min fit, where
   today's random search gives up.
3. **Shape**: a sharpness setting (1 = the half-sine, 1.5 proposed), the positive peak at 42 % of its phase.
4. **Space**: origin around Fz (SD 4 to 5.5 cm, kept on the scalp), spread of 14 cm varying from wave to wave, 4.5 m/s set
   (the measure then gives 2.3 to 2.4: the noise on each trough lowers it).
5. **Background**: a second exponent above 12 Hz and a floor in Hz per stage, new values in every stage, fast spindles at
   Pz.
6. **Scenarios**: a new one, *Healthy adult (ANPHY)*, pre-chosen. *Younger* and *Older adult* stay as they are.
7. **The calibration kept as a script**, run by hand as `score_edf_equivalence.py` is: the values stay traceable, and it
   can be run again on other nights.

## 5. Decisions for you

- **D1. What counts as a slow wave in the truth?** With 44 waves per min of every size, today's rule (every wave is a
  target) would blame the methods for waves of 20 µV.
  - **Recommended:** a target = a true PTP of at least **75 µV** on the channel scored (the AASM criterion), a value you can
    change in the page. A smaller wave is *neutral*: finding it is neither a hit nor a false alarm, but it is counted.
  - Other way: every wave is a target and the scores are only read by amplitude class.
  ==> ok
- **D2. The amplitude on other scenarios**: *Wake local sleep* (40 µV) needs its own threshold. Proposed: 20 µV there.
==> ok
- **D3. Older adult**: ANPHY stops at 44 years. Proposed: left as it is, said in its source line. Other way: the new
values with the amplitudes x 0.61 (75 / 123, Muehlroth).
==> ok to keep young adult and older aldult as they are, and create a new scénario based on ANPHY for young adult (and the target of true PTP of 75 µV for targets), and another one ANPHY for older adult by taking into account the values from Mueltroth (on the decrease of amplitude (and any other changes (e.g. in density if any ?)))
- **D4. The page**: the table by stage in section 2.3, the density staying in the night structure's columns (as today).
==> ok

## 6. Phases

1. Generator version 4 in `slowwave_sim_lib`, its fingerprints and tests.
2. A finer adjustment: N2, N1, REM, wake, the parietal electrodes. Half of the participants to adjust, the other half to
   check.
3. Scoring with the neutral waves (D1) in `slowwave_compare_lib`.
4. The page, SPEC, TESTS.md.

Tests proposed: `-m "quick or toolsw"` at each phase, standard at the end (the page).
=> ok pour les tests