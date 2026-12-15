# Plan: a help panel for the slow-wave table (lab, section 2.3)

Asked on 2026-12-14: say better what each row of the slow-wave table means, in a panel that opens, with a figure.
Decided with the user: a **fixed illustration** (the ANPHY values, drawn once, it does not follow the table), showing
**an annotated wave** and **what the ratio does to the methods' thresholds** (the second pass keeps the N3 wave alone,
section 2). The background table (2.4) gets its panel later (a SPEC TODO).

## 1. Where

Section 2.3, right under the table by stage and its help line: a closed panel (an `Accordion`, as the other pages
use) titled **What the rows of the table mean**. Shown with the table (`slow_waves` = 'by stage'), hidden with it
(`show_slow_waves`). The figure is drawn once when the page opens, in an Image widget (the page convention); nothing
is redrawn when the table changes.

## 2. The figure (`slowwave_compare_lib.plot_wave_parameters()`, from `STAGE_WAVES` and the ANPHY shape)

Second pass (2026-12-15, the user: the first figure, N2 + N3 + a panel on the ratio and the YASA thresholds, gave too
much at once): **the N3 wave alone**, and on its left the values that give it (its column of the table under the
rows' names, then the shape settings common to every stage: trough sharpness 1.5, positive sharpness 1.2, positive
peak at 0.42). The wave is annotated:
- the PTP, from the trough to the positive peak (65 µV);
- the trough and the peak measured from zero (−40 and +25 µV), and the ratio = peak / trough (0.62);
- the negative and positive half-waves, from one zero crossing to the next (0.46 and 0.46 s);
- where the trough lies in the negative half-wave (0.36).

What the ratio does stays in the text (two waves of 75 µV: ratio 0.32, a trough of −57 µV; ratio 1, −37.5 µV, short
of the 40 µV of the YASA presets). The ratio panel and its shares (`target_trough_shares`) are dropped.

The text says these are the waves as drawn, before the noise and the neighbouring waves: measured on the signal the
ratio comes out larger (N3: 0.62 set, 0.78 measured, 0.79 on the real nights), which is why the table was set until
the measures agreed, not copied from them.

## 2bis. The laws beside the table (second pass, 2026-12-15)

The drawing beside the table by stage (`plot_stage_wave_shapes`, redrawn when a value changes) keeps the median wave
of each stage and gains, on its right, the law each row gives the waves, drawn from the table with the stage colours:
the densities of the PTP (log-normal, the target as a dashed line), of the ratio (log-normal), of the trough position
and of the two half-wave durations (normal kept within the generator's limits, as `_truncated_normal` draws them), and
the share in trains as bars. A law with no spread is a line at its value. Its former panel of values goes (the table
holds them), the stage names go to a legend.

## 2ter. Two sub-titles in section 2.3 (second pass, 2026-12-15, the user's names)

Over the table: **The waves of each stage** (one law: *The waves (one law for every stage)*). Over the settings that
follow (sharpness, origin and spread, local waves, target): **Shape, space and target (for every stage)** (one law:
*Shape, placement, space and target (for every stage)*, the placement being among them). Set by `show_slow_waves`.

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
  trough = PTP / (1 + ratio): the same PTP with a lower ratio has a deeper trough (two waves of 75 µV: ratio 0.32,
  −57 µV; ratio 1, −37.5 µV, short of the 40 µV of the YASA presets).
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
- `tools/slowwave_compare_lib.py`: `plot_wave_parameters()`; `plot_stage_wave_shapes` with the laws
  (`_lognormal_pdf`, `_truncated_normal_pdf`, `_law_panel`); the words of `plot_wave_shape`.
- `tools/lab_slowwave_detectors_voila.ipynb` (cell 5): the panel, its image and text, the two sub-titles,
  `show_slow_waves`, the labels of the single-law table and the widths of both tables. JSON surgery, as before.
- `SPEC.md`: the page's section 2.3; the TODO *a help panel for the background table (2.4)*. `TESTS.md`: section 14.
- Tests: `test_slowwave_compare_lib.py` (the densities sum to 1 and have the mean of the generator's draws; the
  drawing beside the table, seven panels, a PTP curve per stage and the target; the help figure, two panels);
  `test_slowwave_lab_page.py` (the panel is there, closed, holds an image, hidden with the uniform law; the
  sub-titles follow the menu).

## 6. Tests to run

Proposed: `-m "quick or toolsw"` (the page test is in it). Recommended: that level; the change touches only the lab.
