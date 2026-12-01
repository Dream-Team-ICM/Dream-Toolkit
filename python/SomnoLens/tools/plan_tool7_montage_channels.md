# Plan: tool 7's channel editor follows tool 2's montage

Status: **confirmed and implemented (2026-12-01)**, the extension of 2.4 (a channel added to the montage) included.
Questions answered by the user (section 5). Standard tests of tool 7 run on the synthetic data.

## 1. What was seen

On MemoAge (Curry, 6 participants), after tool 2 was run again on 2026-12-01 (hEOG / vEOG moved from the EEG remap to the
context roles `eog_horizontal` / `eog_vertical`), tool 7's editor (Section 3) listed hEOG and vEOG among the EEG channels,
unticked, so the summary table said "deselected channels (saved as bad)".

Checked on the study (channel names only):
- `channel_config.json` (09:52): 32 EEG per participant, no hEOG / vEOG in the remap.
- `quality_summary.tsv` of tool 6 (11:57, run after tool 2): 32 channels, no hEOG / vEOG.
- Tool 7's params sidecars written by the run of 14:45-15:19: 32 channels kept, `bad_channels` empty. The `.fif` of today
  hold no hEOG / vEOG: tool 7 reads only the remap channels (`include=` = the remap keys).

So the two channels came from the **params sidecar of the former run of tool 7** (2026-11-30, overwritten since), where they
were deselected: `preprocessing_lib.recorded_channels` adds every channel a sidecar names, even one tool 2's montage no
longer holds (`state.setdefault(ch, ch in kept)`). A stale `quality_summary.tsv` does the same (the editor lists tool 6's
table, the montage is only the fallback when the participant is not in it). The display lies, the outputs do not.

The other way round, a channel added to the remap after tool 6 ran is not listed, and the Run drops it without a word
(`to_drop`). Tool 0 is not concerned (its checkboxes are the channels it loaded).

## 2. The change

### 2.1 The editor's list = tool 2's montage (`on_load_participants`, tool 7 cell 8)

For a participant in the channel configuration, the editor lists exactly the remap values of tool 2 (minus the flat
BrainVision online reference, left out as today):
- tool 6's table only **pre-fills** the ticks: a channel it names outside the montage is left out, a montage channel it does
  not name is added, **ticked**, after the others (tool 6's order first, then the remap order: the usual case keeps today's
  order);
- the `elif in_quality:` branch that adds the BrainVision online reference becomes useless (the montage holds it) and goes;
- `participant_flag_reason` keeps only the montage channels (no reason shown for a channel the editor does not list);
- a participant absent from the configuration: unchanged (empty, not processed).

### 2.2 A participant already processed (`recorded_channels`, `preprocessing_lib.py`)

The sidecar decides the ticks of the channels the montage holds. **A channel it names outside `start` is left out** (the
`setdefault` loop goes, docstring updated). `start` is now the full montage, so the loop only ever added channels that left
it. The explicit `_flat` pop of `start_channels` becomes redundant (the flat reference is no longer in `start`) and goes.

### 2.3 What the Scan says (`show_run_counts`)

Two lines, kept in `_last_scan` like `online_left_out`:
- info: *Channels no longer in tool 2's montage, left out: y_S005 (hEOG, vEOG); …* (from tool 6's table or from the run's
  sidecar; the flat online reference is not repeated there, it has its own line);
- warning: *Channels of tool 2's montage missing from tool 6's table (ticked, not checked by tool 6: run tool 6 again on
  them): o_S001 (Fz); …*. The BrainVision online reference is not counted (tool 6 always leaves it out).

### 2.4 Skip (`settings_differences`, `preprocessing_lib.py`)

`find_other_settings` passes `montage` = the editor's channels of the participant. In `settings_differences`, when
`current` holds `montage` (absent = not compared, so the existing calls and tests are unchanged):
- `gone` = the channels the sidecar names (kept **or** deselected) outside the montage →
  row `('channels no longer in the montage', 'hEOG, vEOG', 'left out')`;
- `added` = the montage channels the sidecar does not name, minus the reference channels (`current['reference']` when a
  list: the reference has left the epochs before the sidecar is written) →
  row `('channels added to the montage', 'not processed', 'Fz')`. Only when the sidecar holds `bad_channels` (always written
  since the bads policy; before it, a deselected channel was dropped and not named, so it would look added).

`channels kept` is unchanged. A kept channel that leaves the montage gives two rows (*channels kept* and *no longer in the
montage*): accepted, both are true.

The question is the usual one (`ask_other_settings`): *Reprocess*, *Keep*, *Use the recorded settings* (which puts back
nothing for the channels, as today: the editor already starts from the sidecar).

## 3. What does not change

- Every output of tool 7 when tool 6's table, the sidecar and the montage agree (the chain of the tests, the real dataset):
  goldens untouched, no `INTENDED_CHANGES`.
- Tools 0, 6, 8, 8bis, 9.
- A channel added to the montage is processed at the next Run of a participant not yet processed (today it is dropped):
  intended, this is the fix.

## 4. Tests

- `tests/test_preprocessing_lib.py` (quick, tool7):
  - `recorded_channels`: the assertion *A channel only the sidecar names is added* becomes *is left out*;
  - `settings_differences`: a kept channel gone, a deselected channel gone, a channel added, the reference not counted as
    added, an older sidecar without `bad_channels` (no *added* row), `montage` absent (nothing compared).
- `tests/test_settings_skip.py` (standard, tool7, synthetic chain on a copy):
  - O1 removed from the remap of one participant (tool 6's table and the sidecar still name it): the editor does not list
    it, the Scan names it, Run with Skip asks *channels no longer in the montage*;
  - O1's rows removed from `quality_summary.tsv` for a participant not processed yet: the editor lists it ticked, the Scan
    warns;
  - O1 left out of a participant's sidecar (`channels` and `bad_channels`): Run with Skip asks *channels added to the
    montage*.

Level proposed: **standard on tool 7** (`-m "tool7 and not full"`), synthetic only. The libraries changed are used by tool 7
only (`recorded_channels`, `settings_differences`).

## 5. Answered

1. A montage channel missing from tool 6's table: listed, ticked, with a warning (yes, 2026-12-01).
2. Skip asks when the sidecar names a channel that left the montage, kept or deselected (yes, 2026-12-01), and for a
   channel **added** to the montage (2.4 `added`, yes, 2026-12-01).

## 6. Documentation

- SPEC §7 *Section 3 UI*: the list = tool 2's montage, tool 6's table and the sidecar pre-fill it, the two Scan lines.
- SPEC §7 *Skip and the settings*: the two rows, `recorded_channels` no longer adds a channel.
- SPEC *Skip: see what changed upstream* (audit table): tool 7, *an EEG channel removed from the remap* = ask (kept or
  deselected), *added* = ask; the lead *the added channels in tool 7's comparison* done.
- TESTS.md: the new tests. CLAUDE.md: nothing (no cross-cutting rule changes).
