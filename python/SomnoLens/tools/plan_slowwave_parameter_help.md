# Plan: a help panel for the slow-wave table (lab, section 2.3)

Asked on 2026-12-14: say better what each row of the slow-wave table means, in a panel that opens, with a figure.
Decided with the user: a **fixed illustration** (the ANPHY values, drawn once, it does not follow the table), showing
**an annotated wave** and **what the ratio does to the methods' thresholds**. The background table (2.4) gets its panel
later (a SPEC TODO).

## 1. Where

Section 2.3, right under the table by stage and its help line: a closed panel (an `Accordion`, as the other pages
use) titled **What the rows of the table mean**. Shown with the table (`slow_waves` = 'by stage'), hidden with it
(`show_slow_waves`). The figure is drawn once when the page opens, in an Image widget (the page convention); nothing
is redrawn when the table changes.

## 2. The figure (`slowwave_compare_lib.plot_wave_parameters()`, from `STAGE_WAVES` and the ANPHY shape)

Three panels, one row:

1. **N2** and 2. **N3**: the median wave of the stage (its PTP, ratio, half-waves, trough position, the ANPHY shape:
   trough sharpness 1.5, positive sharpness 1.2, positive peak at 0.42), annotated:
   - the PTP, from the trough to the positive peak (N2: 80 µV);
   - the trough and the peak measured from zero (N2: −61 and +19 µV), and the ratio = peak / trough (0.32);
   - the negative and positive half-waves, from one zero crossing to the next (0.50 and 0.50 s);
   - where the trough lies in the negative half-wave (0.42 = a little before its middle).
   N3 beside it (65 µV, ratio 0.62: −40 and +25 µV), on the same scale, so the two ratios can be compared.
3. **What the ratio does**: for a wave of a given PTP, its trough = PTP / (1 + ratio). The trough of a wave of 75 µV
   (the target) and of 140 µV against the ratio (0.1 to 2); the negative thresholds of the lab's methods as
   horizontal lines (40 µV: YASA's presets, Carrier 2011 among them; 80 µV: Massimini 2004); a dot at the median ratio
   of each stage. Under it, per stage, the share of its targets (PTP ≥ 75 µV) whose trough reaches 40 µV, from the laws
   of the table (100 000 draws, a fixed seed): the reason two waves of the same PTP are not found the same by a
   method with a negative threshold (the AASM criterion, a PTP, does not see the ratio).

The caption says these are the waves as drawn, before the noise and the neighbouring waves: measured on the signal the
ratio comes out larger (N3: 0.62 set, 0.78 measured, 0.79 on the real nights), which is why the table was set until
the measures agreed, not copied from them.

## 3. The names of the rows (asked on 2026-12-15)

"positive / negative, median" then "ratio, SD of its log" read as two different things, and "negative half, mean (s)"
says a duration only through its unit. New names (chosen by the user), the label column widened to keep one line:

| Key | Before | Now |
|---|---|---|
| `ratio` | positive / negative, median | peak / trough amplitude, median |
| `ratio_log_sd` | ratio, SD of its log | peak / trough amplitude, SD of its log |
| `d_neg_s`, `d_neg_sd_s` | negative half, mean (s) / SD (s) | negative half-wave duration, mean (s) / SD (s) |
| `d_pos_s`, `d_pos_sd_s` | positive half, mean (s) / SD (s) | positive half-wave duration, mean (s) / SD (s) |

The same words in the table of the single law (versions 1-3: *Peak / trough amplitude*, *Negative half-wave
duration*, *Positive half-wave duration*) and in the drawing beside the tables (`plot_wave_shape`). Only the labels
change: the keys, the JSON of the datasets and the values stay.

## 4. The text of the panel (one line per row, English)

- *PTP on F3, median*: the trough-to-peak amplitude on F3 against linked mastoids of a wave starting at the origin
  with the median spread; half of the waves above, half below.
- *PTP, SD of its log*: how far the waves spread around it (log-normal: 0.6 puts half of them between 0.67 and 1.5
  times the median, a few far above). The share of targets of the stage follows from both.
- *peak / trough amplitude, median and SD of its log*: the height of the positive peak after the trough divided by
  the depth of the trough, both from zero, drawn per wave apart from its PTP (log-normal). The PTP is their sum, so
  trough = PTP / (1 + ratio): the same PTP with a lower ratio has a deeper trough (panel 3).
- *negative half-wave duration, mean and SD*: from the zero crossing going down to the one going up, the trough
  between them (normal law, kept within 0.1-2 s). In the figure: the arrow above the negative half-wave.
- *positive half-wave duration, mean and SD*: from that zero crossing going up to the end of the wave, the positive
  peak between them (the same law). In the figure: the arrow under the positive half-wave. Their sum is the period.
- *trough position, mean and SD*: where the trough lies in the negative half-wave, as a share of its duration (0.5 =
  its middle, lower = a steeper descent).
- *share following the previous wave*: the share of the waves that follow the previous one at once (a train); the
  others come after a random pause. In N3 the density alone puts the waves close; in N2 0.45 gives the trains of the
  real nights.
- The waves per minute are not in the table: they are the night structure's (2.2).

## 5. Files

- `tools/slowwave_sim_lib.py`: the labels of `STAGE_WAVE_ROWS`.
- `tools/slowwave_compare_lib.py`: `plot_wave_parameters()` and `target_trough_shares(stage_waves, threshold_uV,
  target_uV)` (the shares of panel 3); the words of `plot_wave_shape`.
- `tools/lab_slowwave_detectors_voila.ipynb` (cell 5): the panel, its image and text, `show_slow_waves`, the labels
  of the single-law table and the widths of both tables. JSON surgery, as before.
- `SPEC.md`: the page's section 2.3; the TODO *a help panel for the background table (2.4)*. `TESTS.md`: section 14.
- Tests: `test_slowwave_compare_lib.py` (the figure renders, three panels; the shares: a law with no spread gives 100 %
  or 0 % on either side of the threshold, N2's share above N3's); `test_slowwave_lab_page.py` (the panel is there,
  closed, holds an image, hidden with the uniform law).

## 6. Tests to run

Proposed: `-m "quick or toolsw"` (the page test is in it). Recommended: that level; the change touches only the lab.
