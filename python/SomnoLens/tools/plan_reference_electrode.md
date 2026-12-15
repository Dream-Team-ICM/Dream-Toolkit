# Plan: the reference electrode (tools 6, 7, 0) and the epoch threshold said in channels (tool 8bis)

Asked on 2026-12-15, while checking how the tools treat tool 2's reference. Found: when tool 2 declares a reference
(`ref_channels`, *Custom*: one or two channels, e.g. `["M2"]`) and that channel is **unticked** in tool 7's editor (it
starts unticked when tool 6 flags it), tool 7 leaves it out of the reference (`preprocessing_lib.preprocess_raw`, [D]:
`ref_present` keeps the good channels only) and so applies **no re-reference at all**, without a word. The sidecar still
records `reference: ["M2"]` (the declared value). The EEG of that participant stays in the recording reference: no
longer comparable with the other participants, and nothing downstream says so.

Decided with the user: such a participant **fails** with a clear message (decisions A and B below: yes, 2026-12-15).
Also: tool 6 points at the reference electrode, tool 7 gets a button that ticks again the channels unticked from tool
6's flags (asked on 2026-12-15, section 1bis), tool 8bis says its epoch threshold in channels, and a SPEC TODO for the
exclusion of an (epoch, channel) pair in tool 9.

## 0. Before any code: done on 2026-12-15

No participant of the test chain has its reference unticked, so no golden moves. Read (with the user's permission for
the real data: channel names and flags only, no signal) from the goldens' tool-7 sidecars and tool 6's
`quality_summary.tsv`: synthetic and real, the 4 participants are referenced to `M2`, M2 is never in `bad_channels` and
tool 6 flags only Fp1 (clipping) and C3 (dead channel). No test unticks a reference either (`pipeline.run_tool7`'s
`channels`, tool 0's `CH6`, the BrainVision chain's TP9). The page tests of section 6 still run at implementation.

## 1. Tool 7 (and tool 0's step 6): a reference that cannot be applied = the participant fails

New function `preprocessing_lib.reference_problem(sub_config, ch_names, bads)`: None, or the text of the problem. Shared
by tool 7's Scan, tool 7's Run and tool 0's step 6 (through `preprocess_raw`).
- `ref_channels` a list, one of its channels **unticked** (in `bads`): `M2 (the reference declared in tool 2) is unticked`.
- one of its channels **absent** from the montage (not in the recording): `M2 (the reference declared in tool 2) is not in
  the recording`.
- `'average'` or `[]`: None (the average reference keeps averaging the good channels, as now).

**Run**: `preprocess_raw` checks it first, before the resampling, and raises
`StepFailed('reference: M2 unticked', '[id] ❌ The reference M2 declared in tool 2 is unticked: the EEG would stay in the
recording reference. Tick it again in Section 3 if you judge it good, or choose another reference in tool 2 (the other
mastoid, both, the average).')`. The reason goes to `preprocessing_failed.tsv`, the run goes on (tool 7 already catches
`StepFailed` there; tool 0's step 6 too).

**Decision A** (decided: yes): two channels declared (linked mastoids M1 + M2) and **one** unticked also fails. Today
the other one is used alone: a silent change from linked mastoids to one mastoid.

**Decision B** (decided: yes): an error during the re-reference becomes fatal (today: `⚠ Error during
re-referencing: …, skipped.` and the participant goes on, not re-referenced). Same reason.

**Scan** (Section 3): a ⚠ line for the participants whose reference starts unticked (tool 6's flag) or is missing:
`⚠️ Reference declared in tool 2 unticked (flagged by tool 6): id (M2). Tick it again if you judge it good, or choose
another reference in tool 2: otherwise these participants fail at Run.` In the editor, under the checkboxes
(`lbl_flag_reason`), the reference is named before tool 6's reason (`M2: the reference of every EEG channel (tool 2)`),
and a red line says `unticked: this participant fails at Run` while it is unticked (refreshed when a box of the
participant shown changes).

**Participants already processed without their reference** (sidecar: a channel of `reference` also in `bad_channels`):
the Scan says so (`⚠️ Processed without its reference (M2 unticked, no re-reference applied): id. Untick Skip to
reprocess them.`). A warning only: nothing deleted, Skip unchanged.

**Outputs**: unchanged for every participant whose reference is applied (the whole test chain, step 0). The sidecar's
`reference` is now always the reference applied.

## 1bis. Tool 7: a button that ticks again the channels unticked from tool 6's flags

In Section 3, beside *Reset channels to defaults* (which also acts on every participant): **Re-tick tool 6's flagged
channels** (`btn_retick_tool6`, role `caution`, like Reset). For **every participant listed**, it ticks the channels
tool 6 flagged (`participant_flag_reason`, the rows with `exclude`) that are unticked now. A channel the user unticked
by hand, and not flagged by tool 6, stays unticked. Then the editor and the summary table are refreshed.

A message under the two buttons (`lbl_retick`):
- `✅ 3 channels flagged by tool 6 ticked again, 2 participants: sim01 (Fp1), sim02 (C3).`
- **a reference among them**: `⚠️ References ticked again (the reference of every EEG channel, tool 2): id (M2). Check
  them in tool 6's reports: a bad reference spreads its noise to every channel.`
- **participants already processed in the run chosen** (their channels come from their sidecar): `ℹ️ Already processed in
  this run with these channels unticked: id. With Skip ticked, Run asks whether to reprocess them.` (the settings check
  that exists: the channels differ from what they were processed with).
- nothing to tick again: `No channel is unticked from tool 6's flags.`; no tool-6 table selected in Section 1: `No
  quality_summary.tsv selected in Section 1: no tool 6 flag to tick again.`

Page only: the button changes the ticks, the outputs follow from the ticks as before. The Section 3 help gains one
sentence on it.

## 2. Tool 6: point at the reference electrode

Tool 6 analyses the reference like any channel (as recorded: it is in tool 2's remap) but does not say it is the
reference. When `sub_config['ref_channels']` is a list:
- **participant report, Overview**: in the red *Suspicious channels* box (and in the amber *Compared with the other
  channels* box, up to 12 channels), the reference gets `reference of every EEG channel (tool 2)` after its name, and a
  line under the boxes: `M2 is the reference declared in tool 2: its noise enters every EEG channel once tool 7
  re-references. Unticked in tool 7 (its default when flagged), the participant fails there: decide in tool 7's
  editor.`
- **log**: `⚠️ id: the reference M2 (tool 2) is flagged`.
- **dataset_overview.html**: a box listing the participants whose reference is flagged (or has an alert of the
  comparison with the other channels), with the reason (`generate_dataset_overview` gains an optional
  `references={file_id: [channels]}`).
- **No table changes** (`_quality_metrics.tsv`, `quality_summary.tsv`): tool 7 reads the reference from tool 2's JSON
  itself. An average reference has no electrode to point at: nothing shown.

## 3. Tool 8bis: the epoch threshold said in channels

Under `Epoch reject > (%)` (`ft_ep_pct`), a help line refreshed at Scan and when the value changes, for the numbers of
channels of the participants scanned (tool 7's good channels, read from the TSVs):
`With 3 good channels an epoch is rejected as soon as 1 of them is flagged; with 6, as soon as 2. A dropped channel (by
the rule above, or unticked in tool 7) does not count.` (smallest k with k / N > threshold). Before the Scan, nothing.
Defaults unchanged (20 %). Page only: no output changes.

## 4. SPEC TODO: tool 9, an (epoch, channel) pair left out of that channel only

New section in *Planned modules*, proposed in item 2's features of the order list: today an epoch is rejected for every
channel at once (8bis's epoch rule, tool 9's `kept` mask per epoch). With up to 4 good channels and 20 %, one flagged
channel rejects the epoch for all of them; with a more tolerant threshold the artefact of that channel would enter its
averages. With the pairs left out channel by channel, a more tolerant 8bis threshold on small montages (the user's idea
of 2026-12-15: 40 % up to 12 channels, 20 % above) becomes sound. To settle then: where the pairs come from (the ticked
methods of 8bis, an additive pair table beside `_epoch_decision.tsv`), tool 8 (its per-(epoch, channel) override is
already a long-term TODO), the minimum of epochs per channel, the per-channel epoch counts in tool 9's tables.

## 5. Docs (proposed for confirmation)

- SPEC §7: the re-reference step and *Deselected channels* (the lines saying a deselected reference channel is not
  used), the Scan and editor lines, `reference_problem`, the *Re-tick tool 6's flagged channels* button (Section 3
  UI). §0 step 6 (same failure). §6 (the pointer). §8bis (the help
  line). *Planned modules* (section 4 above).
- CLAUDE.md, the tool 7 bullet: one short reminder (`a reference declared in tool 2 that is unticked or missing = the
  participant fails`).
- TESTS.md for the new tests.

## 6. Tests (level proposed at implementation)

- `test_preprocessing_lib.py`: `reference_problem` (unticked, absent, one of two, average, empty), `preprocess_raw` raises
  `StepFailed` before the resampling, an error of the re-reference is fatal (decision B).
- tool 7 page: a copy of the chain whose `quality_summary.tsv` flags M2 for one participant. M2 starts unticked, the
  Scan warns, the editor shows the red line; Run: that participant fails with its reason, the other participants'
  outputs byte-identical. Then *Re-tick tool 6's flagged channels*: M2, Fp1 and C3 ticked again, the reference warning
  shown, a channel unticked by hand left unticked.
- tool 6: the Overview text and the dataset-overview box (a helper tested alone, plus the page on a participant whose
  reference is flagged).
- tool 8bis: the help line for (3 channels, 20 %) → 1, (5, 20 %) → 2 (1/5 is not over 20 %), (6, 20 %) → 2, (3, 40 %) → 2.
- tool 0's step 6: the failure shown.

## Not in this plan

Tool 2's *Custom* with one channel references every EEG channel to it (C4-M2 is ipsilateral): there is no per-channel
contralateral option in tool 2 (tool 3bis has one, for the models). Said to the user on 2026-12-15; a TODO only if asked.
