# Plan: near-identical channels (page 6bis and tool 6's alert)

Status: **confirmed (2026-11-24), phases 1 and 2 done** (the library; the page, its library `identical_channels_lib.py`,
its tests: quick + the page test pass) and the documentation of the page (SPEC §6bis, *Channel checks*, the libraries,
the tests; README, TESTS.md, CLAUDE.md). Next: the user runs the page on the large dataset; phase 3 if kept (a TODO in
SPEC *Planned modules*). P1 to P7 answered (section 9). Phase 3 (tools 6, 0 and 7) is
decided after the page has run on the large dataset: the check may stay on the page only.

## 1. The need

Two electrodes that record the same signal are invisible to every current check: their amplitude is normal, their
impedance can be excellent. The classic cause is a gel bridge between neighbours, and the literature measures it with the
**electrical distance** (ED = variance of the difference of two channels, µV², Tenke & Kayser 2001). The reference cancels
in a difference, so it does not depend on the online reference. Correlation does not separate a bridge from two healthy
neighbours on a dense cap: they are highly correlated anyway.

A quick check on the local high-density data (2026-11-24) found, in two of three BrainVision naps (62 EEG), groups of
channels with near-identical signals (median ED 0.1 to 3.6 µV², 90 to 99 % of the recording) between electrodes 7 to 19 cm
apart in the file's own coordinates, at 1 to 5 kΩ. In most groups one electrode matches its own neighbours (the **host**)
and the others, far from it, carry its signal (**carried**): they do not record their own site. In one group the merge
appears during the nap (left and right mastoids, ED 25 then 0.2 µV²). The cause is open (a wet pillowcase linking
electrodes outside the scalp, a hardware short, an electrode in a wrong holder). These naps are a sample of a larger
dataset the user wants to check fully.

Decided on 2026-11-24:
- **Cutoff 3 µV²**, changeable in a field.
- **Tool 6: an alert, never a flag**, saying that the choice is made in tool 7.
- **Every montage, EEG channels only** (mastoids included, never EOG, EMG, ECG).
- **A dedicated Voila page** (groups, host, the method explained, thresholds to play with), run on the whole dataset.

## 2. The measure and the rule

- **EEG channels**: the toolkit's convention, transducer type OR known 10-10 name (`edf_io_lib.detect_channel_types`), plus
  the channels the reader types EEG in BrainVision and Curry. Never EOG, EMG, ECG, a context channel of tool 2, the online
  reference. Why: EMG (legs, chin) is nearly empty on 0.5-30 Hz, so two EMG look close without being identical (8 false
  alerts on one local PSG).
- **Per 30-s epoch holding a signal** (median channel at least 1 µV on 0.3-35 Hz, the floor of `compared_with_median`):
  filtered 0.5-30 Hz, cut into 15 epochs of 2 s, ED of every pair on each, the epoch's value = the median of its 15.
  Result: one (epochs × pairs) matrix, small enough to keep (a 64-channel night: about 8 MB).
- **Near-identical pair**: epoch value under the cutoff (3 µV²) on more than 50 % of the epochs holding a signal, over the
  whole recording. The share per third of the recording is shown, never used to decide (it added false alerts).
- **Groups**: the channels linked by near-identical pairs (a chain A-B, B-C makes one group A, B, C).

Calibration (2-s shares, 2026-11-24; three BrainVision naps 62 EEG, two Curry nights 32 EEG, twelve local PSG EDF):

| Cutoff | Worst healthy pair (share of 2-s epochs) | False alerts | Suspect channels found |
|---|---|---|---|
| 16 µV² (MNE's cutoff, fixed) | 80 % | many | all |
| 5 µV² (EEGLAB) | 48 % (two adjacent electrodes 3 cm apart, a nap) | 0, thin margin | all |
| **3 µV²** | 22 % (naps), 5 % (Curry nights) | 0 | all but one partial member |

PSG EEG pairs never come near (lowest median ED 16.6 µV², the injected defects give no alert). MNE's adaptive local
minimum fell at 1.4 and 2.8 µV² on the two affected naps (it needs the whole night in memory: not used).
**Re-checked in phase 1** with the library (the rule on the 30-s medians) on the same recordings: the same pairs in the
two affected naps (every channel of the groups but one partial member), the highest healthy pair at 3 µV² down to 18 %
(naps, from 22 %), 1 % (Curry nights), 0 % (PSG EEG). At 5 µV² one healthy pair of a nap reaches 51 %: 3 µV² stays.

## 3. The host electrode

Only with more than 12 EEG channels that have a position (the file's coordinates, else the standard 10-05 position of the
name, else none: `host unknown`). For each member m of a group: D(m) = median ED of the group's members to the 4 nearest
healthy electrodes of m. **Healthy** (`healthy_channels`): no pair near-identical on more than 20 % of the epochs (`SHARE`,
even under the alert) and not flagged by the median comparison: a neighbour that partly carries a group's signal made
a member near it look like the host (phase 1). Baseline B = median ED of the healthy electrodes to their own 4 nearest.
- **host**: D(m) at most 1.3 × the smallest D of the group, or under B (two bridged neighbours both record their own
  site), and that smallest D at most 1.5 × B;
- **carried**: the other members, whose own neighbours match the group worse than B (`does not record its own site: its
  signal matches the neighbours of F8`);
- **undecided**: every member is a host (their neighbourhoods overlap, or a mixture), or no member matches its neighbours.

On the two affected naps (phase 1): 6 of 10 groups with a host and carried members, as the manual analysis found them, 4
undecided. The two factors (1.3, 1.5) are fields of the page.

## 4. The page `6bis_identical_channels_voila.ipynb`

Its intro explains the method (what the ED is, why not the correlation, the rule, the host, what to do next: the choice
is made in tool 7) with its references (Tenke & Kayser 2001, Greischar et al. 2004, Alschuler et al. 2014, MNE's
`compute_bridged_electrodes`). It decides nothing and knows nothing of exclusions (like tool 5): no registry row.

1. **Study folder** (picker, *Recent studies*), *Inputs found*: tool 2's channel configuration (optional: harmonized names
   and context channels), the recordings.
2. **Settings**: cutoff (3 µV²), share (50 %), host margin (1.3), host baseline factor (1.5), neighbours (4). Participant
   selector, Skip.
3. **Run**: per recording, the ED matrix → `derivatives/identical_channels/{file_id}_identical_channels.npz` (written
   first), then the tables and the report. Skip = `.npz` and report on disk. **With Skip ticked, a recording already
   processed is not read again: its thresholds are applied to the `.npz`** (tables and report rebuilt, a few seconds), so
   no separate *Apply the thresholds again* button (proposed on 2026-11-24, phase 2: one button less, the same effect).
   The summary says when the recordings were not all read with the same thresholds.

Outputs:
- `derivatives/identical_channels/{file_id}_identical_pairs.tsv`: channel_a, channel_b, distance_cm, median_ed_uV2,
  share_pct, share by third, group, and the pairs **partly** near-identical (over 20 % of the epochs, under the alert:
  6 such channels in one affected nap, a link building up or weaker). `{file_id}_identical_channels.tsv`: every EEG
  channel, its group, role, partners, D of its own neighbourhood, the thresholds used.
- `reports_identical_channels/{file_id}_identical_channels_report.html`: the method in a box, the groups and roles, the ED
  matrix (log colour scale), a head map (lines between near-identical electrodes, coloured by role), the ED of each alerted
  pair over the night (cutoff line, the hypnogram above when found, `draw_hypnogram`), the neighbourhood table.
- **Study summary** (globbed from the per-recording tables): `identical_channels_summary.tsv` + `.html`: per recording
  the groups and channels involved, then the **channels and pairs that recur across recordings** (a systematic cap or
  hardware problem shows there first).

Time: about 25 s per 62-channel nap, 2 min per 32-channel night at 1024 Hz.

## 5. Tool 6 (and tool 0's step 5): the alert

- `compare_channels` adds the ED of the EEG channels (same epochs). Additive columns of `{file_id}_quality_metrics.tsv`
  and `quality_summary.tsv`: `near_identical_to` (`F8 99 %, FC6 98 %`), `identical_alert` (`near-identical to F8, FC6
  on 99 % of the epochs: one of them may not record its own site; choose in tool 7 (page 6bis names which)`), and the
  recorded setting `identical_cutoff_uV2`. Empty for a non-EEG channel or without alert. Never in `suspect_reason` /
  `exclude`.
- **Advanced box field**: *Near-identical channels: electrical distance under [3] µV²*. Recorded, so `settings_differences`
  counts a different cutoff (*Reprocess / Keep*), and `recorded_settings` puts it back.
- Report: an amber *Near-identical channels* box in the Overview and one line in each channel's metrics; the log (⚠).
- Tool 0's step 5 gets it through the same function (its notes).

## 6. Tool 7: where the choice is made

The channel editor shows tool 6's alerts as an amber line above the channel boxes (`PO8: near-identical to F8, FC6 (tool
6). Untick the channel(s) that do not record their own site; page 6bis names them.`). Nothing is unticked on its own, no
output changes.

## 7. Phases

1. **Library** (`channel_check_lib`): the ED per epoch, the pairs, the groups, the roles. Quick tests. Then the rule on the
   30-s medians re-checked on the local data (real data: with your go).
2. **Page 6bis** and its tests. You run it on the large dataset; the thresholds may move before phase 3.
3. **Tools 6, 0 and 7.**
4. **Docs**: SPEC (new §6bis, *Channel checks*, §6, §7, *How to run* tool list, *Planned modules*), README, TESTS.md,
   CLAUDE.md (one line in the *Channel checks warn* reminder), `pytest.ini` (marker `tool6bis`).

## 8. Tests

- **quick**: a copy plus noise caught at 3 µV², two neighbours at 10 µV² not; low-amplitude EMG-named channels left out;
  epochs without signal left out; a chain makes one group; on a synthetic positioned cap a distant carried copy gets its
  host, overlapping neighbourhoods give *undecided*; without positions, *host unknown*.
- **page 6bis** (synthetic BrainVision 62-channel cap with one carried channel, `tests/brainvision_files.py`): tables,
  report, summary, *Apply the thresholds again*, Skip; `test_ui_lib` guards the page (found by its name).
- **standard on the synthetic chain** (tools 6, 0, 7, `test_high_density`): additive columns, no alert on the synthetic
  data, every former value unchanged.
- **real data** (with your go): tool 6 from the chain cache, only the new columns move; the real golden retaken only with
  your go, backed up first.
- The level to run is proposed at each phase.

## 9. Decisions (answered on 2026-11-24)

- **P1**. Name `6bis_identical_channels_voila.ipynb` (the untracked `tools/6bis_metrics_correlation.py` stays as it is).
- **P2**. The rule on the 30-s epoch medians (section 2), kept as a small matrix so the thresholds apply again at once.
- **P3**. The host rule and its defaults (section 3), **host only on the page**: tool 6's alert points to it. The host costs
  almost nothing (it reuses the distance matrix); the reason is that it needs the page's head map and neighbourhood table
  to be checked, and a PSG has no host anyway. The library is shared, so tool 6 can name it later if wanted.
- **P4**. The page's five fields; band (0.5-30 Hz), 2-s epochs and the 1 µV floor fixed.
- **P5**. Column names of tool 6 (`near_identical_to`, `identical_alert`, `identical_cutoff_uV2`).
- **P6**. Tool 7's amber line (section 6).
- **P7**. Order: the page first, tools 6 / 0 / 7 after the run on the large dataset (and only if the user keeps them).
