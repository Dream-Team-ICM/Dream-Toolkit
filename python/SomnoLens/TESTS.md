# Tests: what is checked, and why the outputs can be trusted

The toolkit's notebooks are long and are edited often. A change made for one purpose can silently move a
number somewhere else: a sleep efficiency, a flagged-epoch rate, a band power. The test suite in `tests/`
catches that before it reaches a dataset. This page explains, without code, **what the tests check and how**.
The technical details (commands, file layout, how to add a test) are in SPEC.md, *How to run → Tests*.

## In one paragraph

The tests run the **real notebooks** (the same code you run in Voila) on two small test databases. They
click through the tools as a user would: **5 → 5bis → 6 → 7 → 8bis → 8 → 9**, the full chain from sleep
metrics to spectral features. Then they check three things: the results are **the same numbers as a reference
run** taken before the code changed, each new behaviour does **exactly what it claims**, and on artificial
nights whose content is known, the tools **find what was put in** (the injected defects, the generated sleep
rhythms). No part of the tools is copied or simulated: if a test passes, the notebook itself produced the result.

## How it works

- **The notebooks are driven, not copied.** Each tool runs in its own Jupyter kernel. A small driver picks
  the folders in the file choosers, sets the widgets (thresholds, criteria, subsets) and clicks the buttons.
  The results are read back from the files the tool wrote on disk.
- **Two test databases**, with the same layout and the same four defects:

  | | Synthetic | Real |
  |---|---|---|
  | What | 4 nights of 4 h, generated from fixed random seeds | 4 full nights (7.8 h) from `tools/test_data` |
  | Signal | artificial EEG: 1/f background, alpha in wake, theta in N1/REM, spindles in N2, slow activity in N3 | a real person's PSG, with defects injected |
  | Defects | clipped Fp1, dead C3, 50 Hz on O1, movement bursts on Fp1 | the same |
  | Reference | M2 (mastoid), as in a clinical montage | the same |
  | Shared? | yes: generated on any machine, its reference results are versioned | **no**: real participant data, never leaves this machine |

  The synthetic nights were tuned until every tool sees them as plausible sleep EEG: tool 6 flags the same
  channels, tool 7 flags a similar share of epochs (0 to 14 % per stage), and the aperiodic exponent sits
  around 2.2. A test on a signal the tools find absurd would prove little.
- **A reference run** ("golden snapshot") is taken once, on code known to be good, before a change. Each
  later run is compared to it, table by table and value by value.
- **The computer stays awake during a run.** Once the screen turns off, a Windows laptop enters "connected
  standby" (even on mains power) and pauses the programs: a run then becomes several times slower, and once
  a notebook waited forever for an answer lost during the pause. A test run therefore asks Windows to keep
  the screen on until it ends (the power settings are not changed).
- **A run never waits forever.** Even with the computer awake, a test occasionally waited forever: the
  notebook had finished and its answer had arrived, but the signal meant to wake the test up was lost. The
  test now looks for the answer again every 2 seconds instead of waiting for that signal. As a last safety
  net, a step still running after 30 minutes fails its test instead of blocking the whole run.

## Three levels: run what the change needs

Not every change needs every test. The suite has three levels, from the fastest to the most thorough:

| Level | What it runs | Duration | When |
|---|---|---|---|
| **Quick** | small checks of the shared code, and every Voila notebook opened and run from top to bottom without clicking anything | about 2 min | a change that touches no tool's results (a test, a text) |
| **Standard** | quick + the full chain on the synthetic nights (comparison with the reference run, every check below) + the known answers + tools 1, 3, 4 | about 32 min (28 when the chain is reused, measured on 2026-11-06) | a change to a tool |
| **Full** | standard + the chain on the real nights + the parameter variants | about 1 h 20 (measured on 2026-11-06) | before merging a branch, or after a change to code shared by several tools |

Two things keep the runs short:

- **Only the tools concerned.** Each test is labelled with the tool it checks. A change to tool 7 runs the tests
  of tool 7 and of the tools that use its outputs (8bis, 8, 9), not those of tools 5 or 6. A change to code
  shared by several tools runs the tests of every tool that uses it.
- **The chain is not rerun when nothing changed.** The test run remembers which version of each tool produced
  the current results. If only tool 9 changed, tools 5 to 8 keep their results and only tool 9 is rerun (about
  2 minutes instead of 4.5). A change to the test machinery itself reruns everything, and so does another Python
  environment (another folder, another version of a package that computes the results, another library for numpy's
  matrix computations): results made with other packages are never reused.

At each change, the level to run is proposed with a recommendation, and you choose.

## The main checks

### 1. Nothing changed by accident

For every tool, every table it writes (TSV) and every settings file (JSON) is compared with the reference
run. A changed value, a removed column or a missing file fails the test, and the message names the first
value that differs (for example `column 'tst_min': 1 value differs, first at row 2: 265.5 -> 266.0`).
Adding a column or a file is allowed, so a new feature does not break the comparison as long as it leaves
the existing numbers alone. Two runs of the chain on the same data and the same installation were checked to
give byte-identical results, so any difference is real, not noise. Changing the math library underneath numpy
(as when pytorch was installed for tool 3bis) can move the last digits of fitted values, which is why numbers
are compared to within one part in a million. The power left once tool 9 removes the 1/f background
(`*_ap_removed_db`, per epoch and in the per-stage summaries such as `*_ap_removed_db_from_log_median`) is compared
to within 0.00001 dB instead: it is the difference of two nearly equal numbers, often around 0.01 dB, so the last
digits of the 1/f fit weigh heavily on it.

When a change is *meant* to move numbers, that output is listed as an intended change and gets its own dedicated
test instead, or, once the change is checked, the reference run is taken again.

### 2. The reference run was taken again on 2026-11-19

Until then the reference run dated from before the exclusion refactor, and three tests compared the new results with
what the former method gave: tool 9 on the kept epochs of the kept channels against its former run on a cleaned copy
of the epochs, the decision tables of tools 8 and 8bis against those cleaned copies, and tool 6 against its values
before the 50-ms flat rule. They proved that the refactor changed the organisation of the data, not the science.
When tool 7's band-pass became one zero-phase pass, the reference run was taken again with the current tools, and
these three comparisons retired with the former run (they remain in the project's history). The rules they relied on
are still checked: tool 8bis's decision rule on every epoch (`test_exclusion_tools.py`), the 50-ms flat rule
(`test_quality_lib.py`), tool 9's every epoch and channel and its re-aggregation (`test_tool9.py`).

On 2026-11-20 the package versions were refreshed (Python 3.14, numpy 2.5, YASA 0.8...). The whole suite ran in the
new environment against the reference runs. On the synthetic nights everything still matched, so that reference
was kept. On the real nights, no flag, rejection, exclusion or sleep metric changed, but two tools differed on the
last minutes of each night, where the recording is flat (a signal at zero to the computer's precision): there every
measure is rounding noise, which changes with the computing libraries, and these epochs are rejected anyway. The
real reference run was taken again in the new environment (the former one kept aside), after checking that it
differed on these flat epochs only.

On 2026-11-24 the epochs without signal were left out of tool 6's comparison with the median channel. The synthetic
reference still matched (its nights have no flat end; the new column `vs_median_epochs` is an addition). On the real
nights only tool 6's two comparison shares moved, on the 4 nights (7 epochs of 934 left out), with one alert reworded, and
nothing in tools 7, 8bis, 8 and 9: the real reference run was taken again (the former one kept aside until confirmed).

### 3. A deselected channel is referenced like the others

Tool 7 now keeps a channel you deselect (for example a dead C3 found by tool 6), marked "bad", so that its
features can still be computed later. MNE, the signal library, leaves bad channels in their original
reference, so tool 7 re-references them itself. Two tests check that this is exactly right:

- **M2 reference**: the clipping participant is processed twice, once with Fp1 deselected and once with Fp1
  kept. Every channel, Fp1 included, must be identical in the two runs: the deselected channel received the
  same reference and the same filtering, and the good channels did not depend on it.
- **Average reference** (used for high-density montages): with Fp1 deselected, the good channels must
  average to zero without Fp1 (the dead channel never entered the reference). And the bipolar difference
  Fp1 − C3 must be the same whether Fp1 was deselected or not: any common reference cancels in a
  difference, so this proves Fp1 carries the same reference as the others.

The flagging tables of tool 7 are also unchanged by keeping these channels (check 1).

**The reference itself deselected** (since 2026-12-15, `test_reference_electrode.py`): the reference declared in tool 2 is
subtracted from every channel, so it cannot be deselected like the others. Until then tool 7 then applied no reference at
all, without a word. In a copy of the chain, the clipping participant declares its clipped Fp1 (flagged by tool 6, so it
starts unticked) as its reference: the Scan, the channel editor and the summary say it cannot be applied, the participant
fails at Run with the reason `reference: Fp1 unticked`, and the button *Re-tick tool 6's flagged channels* ticks Fp1 and the
dead C3 of the other participant again (with a warning for the reference) but leaves alone a channel unticked by hand.
`test_preprocessing_lib.py` (quick) checks the rule itself: one of two mastoids unticked fails too, an average reference
never does, the failure comes before the resampling, and an error of the re-reference stops the participant (it was a
warning). No participant of the test chain has its reference deselected, so nothing else changes.

### 4. "Re-aggregate only" gives the same result as a full computation

Tool 9 can rebuild its stage averages and reports after a decision change without recomputing any spectrum
(a few seconds instead of minutes). The test rejects 25 more epochs in a decision table, runs
*Re-aggregate only*, then runs the full computation with the same decision: every table must match. This
test found two real bugs during development.

### 5. Exclusion decisions behave as documented

A participant can be excluded from several places: tool 5bis (criteria, or by hand), tool 7, tool 8, and
tool 8bis automatically. The tests check the rules of the shared exclusion registry:

- each tool only replaces its **own** decisions, never another tool's;
- a **forced inclusion** (5bis, with a mandatory comment) overrides every exclusion;
- an excluded participant is **still processed** everywhere: present in every table, flagged
  `participant_excluded`, left out of the group statistics and figures, with a red banner on its own report;
- tool 5 knows nothing of exclusions: it extracts the raw sleep metrics, 5bis takes the decisions;
- a decision taken after a tool ran is picked up when the tool is run again, and the tool warns at scan time
  that its tables are out of date;
- an absent, empty or damaged registry never blocks a run (a damaged one is reported and never overwritten).

### 6. Running a subset only touches that subset

Re-running one participant must leave the others alone. The test runs a subset with *Skip already
processed* ticked (nothing must run, and the orange warning must name the skipped participants), then
unticked (only the chosen participant's files change, checked through their modification dates), and checks
that the database tables still cover everyone.

### 7. The tools find what was put in the synthetic nights (known answers)

Comparing with a reference run proves that nothing **changed**, not that the result was right in the first
place: a mistake present when the reference was taken would pass forever. On the synthetic nights the truth is
known, because the test machinery generated it, so these tests recompute the expected answer from the
generator itself:

- **Tool 5**: total sleep time, sleep efficiency, sleep onset latency, WASO, time and percentage in each stage,
  stage latencies: all recomputed from the generated hypnogram, and **exactly** equal.
- **Tool 6**: exactly two channels flagged, the clipped Fp1 and the dead C3. Nothing else. Run with its defaults,
  it records its signal preparation as `none` in the tables, in every report and in `dataset_overview.html`.
- **Tool 7**: the 10 movement bursts are re-created with the same random seed on a silent signal, which gives
  their exact position. Every epoch holding at least 1 s of burst is flagged on Fp1, and no other Fp1 epoch.
- **Tool 9**, the generated physiology:
  - occipital **alpha** stronger in wake than in N2 (about 15 dB), and stronger on O1 than on Fp1 in wake
    (about 11 dB);
  - a **spindle peak** in N2 on C3: 12–14 Hz above both 9–11 Hz (about 3.7 dB) and 16–20 Hz (about 10 dB).
    The dead C3 of one participant is skipped, as it should be;
  - a steeper **aperiodic slope** (higher exponent) in N3 than in wake.

  The test thresholds are set well below these measured differences (for example 6 dB for a 15 dB effect),
  so a genuine change of method fails while ordinary variation passes.

### 8. The preparation tools 1, 3 and 4

The chain starts from data already prepared by tools 1 to 4. Three short runs check them on a fresh
synthetic database:

- **Tool 1** (header inspection): 4 files of 4 channels at 256 Hz, the Fp1 recorded with a ±50 µV range
  reported as a too-narrow dynamic range, every header anonymous. The same files placed in two sub-folders, then
  in one folder with a `group` column in `participants.tsv`: both runs write the full table with the right groups
  and a single session (both stopped before the 2026-11-19 fix).
- **Tool 3** (hypnogram remapping): a raw hypnogram in the Compumedics style (stages coded `0` to `5`, N3
  sometimes coded `4` as in the old R&K stage 4, unscored `?` epochs) is remapped. The result must give back
  the generated AASM stages epoch by epoch, and the `?` in the middle of the night must be listed for review.
- **Tool 4** (event labels): the raw labels are listed with their files; the harmonised file gets the
  canonical names, a French label (`Hypopnée`) is recognised, a label ticked "ignore" is saved as ignored, and
  a mapping saved earlier is kept.

Tools 0 and 2 are too interactive for a useful run: they are only checked to open and run (quick level).
Tool 1bis (anonymisation) checks its own work on every file (the signal part of the file must stay
byte-identical) and is not part of the routine tests.

### 9. Options other than the defaults (parameter variants)

The chain runs every tool with its default settings. The full level also runs the main options, each on a
copy of the database:

| Tool | Option | What must happen |
|---|---|---|
| 7 | epochs of **10 s** | 3 times more epochs, each inheriting the stage of its 30 s epoch; tools 8bis and 9 then work on them |
| 7 | **resampling** to 128 Hz | the saved epochs and the settings file are at 128 Hz |
| 7 | **notch off** | the 50 Hz line noise of one participant stays more than 10 dB above the notched run |
| 7 | a **custom stage** `N4` | N4 gets its own amplitude threshold, the saved epochs read back whole, N4 reaches tools 8bis and 9 |
| 6 | **resampling + high-pass** | the dead channel stays flagged, no healthy channel is flagged |
| 9 | **multitaper** spectrum | band powers within 3 dB of the default (Welch) |
| 9 | **knee** aperiodic mode | the knee is estimated and the fits are good |
| 8 | **rescue** an epoch in the navigator | it is saved as kept, marked as a manual rescue |
| 8 → 7 | a **manual annotation** | added in tool 8, re-read by tool 7 when its option is ticked, and it flags its epoch |

The custom-stage variant found a real bug when it was written: an epoch with a stage outside W/N1/N2/N3/R made
the saved epochs file of tool 7 unreadable for tools 8 and 9. It is fixed, and this test keeps it fixed.

The tool 6 variant also documents a deliberate choice: tool 6 measures the signal **after** its optional
filtering (a high-pass can rescue a channel worth keeping). The filtering smooths the flat tops of a clipped
channel, so with these options the clipped Fp1 of the synthetic set is no longer flagged. The same variant
checks that this preparation is recorded (tables and report).

### 10. Moving code into a shared library changes nothing (before / after check)

The computations of the batch tools live in shared libraries (`tools/*_lib.py`) that the batch tools and
tool 0 both use (the redesign of tool 0 moved them there, October 2026). Moving code into a library must
change **nothing at all** in what the tools write, so it gets a stricter check than the comparison with the reference run (which looks at tables and
settings files only). `tests/refactor_check.py` keeps a copy of everything the test chain wrote just before
the move, and after the move compares **every file**: tables, settings, the signal and metadata of every
`.fif` epoch file, the spectrum files, the Excel workbooks, the figures and the HTML reports (once the date
and time written in them are masked). The expected result is "no difference". Any difference stops the work
until it is explained. The tools that are not part of the chain (tool 1, the header inspection; tool 3, the
hypnogram remapping; tool 3bis, the automatic scoring), and the
options the chain leaves off when the moved code depends on them (tool 6 with resampling and high-pass, tool 7
with resampling, 10 s epochs, no notch and another PSD smoothing), are
run for this check on a copy of the test nights (`tests/outside_chain.py`). The same check serves a change
meant to alter only figures (e.g. the 2026-10-13 harmonization of the hypnogram and spectrogram colours):
every table must stay identical, and each figure or report that differs must be one the change announced.
The checker is itself tested (`test_refactor_check.py`, quick level): it must see a
changed value, setting, report line, figure, array, a missing or an added file, and must not report a mere
change of date in a report.

### 11. "Skip already processed" does not hide other settings

With *Skip* ticked, tools 6, 7, 8bis and 9 must not silently keep a participant made with other settings, and must not
overwrite it on their own either. `test_settings_skip.py` opens a **new session** on a study already processed, the real
case, on a light copy of the test chain's outputs. It checks, for each of the four tools:

- the same settings: nobody is reprocessed, no question, no file touched;
- other settings: the run stops and asks **before anything is written** (the dates of the files prove it);
- *Keep* only rebuilds the tables, *Reprocess* makes again only the participants concerned, and the next session finds nothing
  left to ask about them;
- *Use the recorded settings* launches nothing and puts the page back, and a new participant is then made like the
  others, whose files do not move. What cannot be put back is named;
- a setting without effect asks nothing (a threshold that moves no flag, the bandwidth with Welch, the threshold of a method
  that did not run);
- tool 7 run again with other settings: 8bis and 9 ask, 8 only warns, and with the same settings or an older record nothing
  happens. A re-aggregation of tool 9 does not make old spectra look up to date;
- tool 9 takes the path each setting needs (full computation or re-aggregation), and a re-aggregation gives the same tables
  as a full computation.

Tool 7's editor is checked too: a channel unticked by hand comes back unticked, and the reference channel stays ticked, without
which a reprocessing would change the reference. The editor lists tool 2's montage (2026-12-01, found on a study where tool 2
moved two EOG channels from the EEG to the context channels): a channel removed from the remap is no longer listed although
tool 6's table and the sidecar still name it, the Scan says so and the run asks (*channels no longer in the montage*); a
channel added to the remap after tool 6 ran is listed ticked with a warning; a channel added after tool 7 ran makes the run
ask (*channels added to the montage*). `test_preprocessing_lib.py` (quick) checks the two rows on small examples: the
reference is never an added channel, and a sidecar written before `bad_channels` existed reports none.

A study processed before tool 7's band-pass became one zero-phase pass (2026-11-19) has sidecars without a phase: the run asks
(*0.1-50 Hz, zero-double → 0.1-50 Hz, zero*), *Use the recorded settings* says the former phase is no longer offered, and the
question comes back. `test_preprocessing_lib.py` (quick) checks the comparison and that tool 7's band-pass gives exactly MNE's
zero-phase filter, not the former one.

### 12. BrainVision recordings

A BrainVision recording is three files (`.vhdr`, `.vmrk`, `.eeg`). The tests write such recordings themselves, with invented
values, so no real recording is needed. `test_brainvision_lib.py` checks the reader: the signal comes back at the right scale in
every data format, and a `[Comment]` that is missing, cut short or written differently never costs the recording.
`test_brainvision_tools.py` runs the inspection tools:

- **Same signal, same result**: the same two synthetic nights go through tool 6 as EDF and as BrainVision. Every metric agrees
  within 0.1 %, and the same channels are flagged for the same reasons. Only the *at EDF bounds* metric differs, as it should: the
  format declares no physical range, so it is blank rather than 0 %;
- **Tool 1** reads the filters, the resolution and the impedances, flags an electrode above the threshold or without a measure (as the
  file says it: *Out of Range!*, *not connected*), names the online reference and a recording pause, and says *not applicable* for what
  the format does not have instead of reporting that all is well;
- **A broken recording stops nothing**: with its `.eeg` gone, it is listed as failed with a clear message, and the others are read
  (tools 1 and 2);
- **Tool 2** goes through its whole page: the online reference is listed, a warning appears when it would stay flat, and the JSON test
  recreates it on the signal;
- **Tool 6** ticks its high-pass only when the header says the recording has no high-pass at all, and leaves out the online reference.

`test_autoscoring_formats.py` does the same for the automatic scoring (tool 3bis):

- **Same signal, same scoring**: one synthetic night scored by GSSC as EDF and as BrainVision gives the same stages and the same
  probabilities (to the float32 precision of the BrainVision file);
- **The derivations the models were trained on**: on a 10-10 cap, TP9 and TP10 stand for the mastoids (C3-M2 is C3 minus TP10), but
  a recording with M1 / M2 keeps them; the online reference (Cz) is recreated only for a derivation that needs it; an eye electrode
  recorded against Cz gets the reference of the EEG (IO minus TP9), while an EOG of an auxiliary input, an EDF, or the left-minus-right
  derivation of two EOG are used as recorded. Each signal is checked value by value against what was written;
- **Channel checks**: a noisy electrode, a dead mastoid and a noisy EOG are said (a clean recording says nothing); an ECG 100 times
  too large, a chin EMG dominated by the mains, and a noise on the ECG input are said too. Nothing is changed. The epochs without
  signal (the end of a night at zero, or at a rounding noise one channel 25 times another) are left out of the comparison with
  the median channel: the noisy electrode is counted over the epochs holding a signal, and a recording at zero on every channel
  is said flat, with no comparison;
- **Tool 3bis** scores two BrainVision recordings with GSSC and YASA: the hypnograms are written beside the `.vhdr`, the parameters
  file names the derivations and the EOG reference, and holds the channel warnings only when there is something to say.

`test_brainvision_chain.py` goes down the rest of the chain on a small study of two naps:

- **Tool 4** finds the scored-event exports beside the `.vhdr` and reads their labels;
- **Tool 5** computes the macrostructure, the recording start taken from the `.vmrk`;
- **Tool 7** epochs the naps, places the scored events at the right time (the export gives clock times), keeps the online
  reference (Cz) once re-referenced, writes the EOG of the companion with the reference of the EEG, and runs the channel checks;
- **Tool 8bis** pre-ticks every stage as a reference stage when the participants have few N2 / N3 / R epochs (a night study
  keeps N2 / N3 / R);
- **A paused recording**: its clock no longer follows the samples, so the clock times of an event export are not placed on it;
- **The online reference** (Cz) is left out by tools 7 and 0 when tool 2 declares no reference (it would stay flat and be flagged
  in every epoch), and kept, re-referenced, when it declares one;
- **The event files declared in tool 4**: a study with a text export only gets no CSV / XML / summary field in tools 5 and 7, and the
  same tool-5 table as without the declaration; a study declared without scored events gets no event method in tool 7 and one
  information line in tool 5.

`test_high_density.py` checks the display of a high-density cap (62 channels) against the same figure at 4 channels: tool 7's
hypnogram strip keeps about one inch, tool 9's figures become a grid of 8 columns, the topomaps are drawn on the electrodes that
have a position (an eye electrode without one no longer removes them), tool 6's overlays name only the flagged channels and its
scatter by electrode writes the names upright; then tool 6 on a 20-channel study details only the dead electrode and draws one
figure per metric in the database report. That nothing moves at 12 channels or fewer is proven by `refactor_check.py`.
Since phase 5 bis it also checks that tool 7's hypnogram spans exactly the epochs of its heatmap (4 and 62 channels), that tool
8bis's decision figure is smaller at 62 channels, that the detail table of tools 8 and 0 lists every channel in a box that scrolls
(the detail panel has four topomaps), that tool 6 flags a channel ten times larger than the others above 12 channels and not at
12, and asks about a participant made before, that tool 9 writes the shares of clean epochs (both reports, any montage) and, at
62 channels, overlays the PSD with the panels in a section that opens. Tool 6 on the 20-channel study shows the box above Run.
`test_ui_lib.py` checks that a pipeline bar and its legend line up with the bar above, and that no page builds its own bar;
`test_brainvision_chain.py` checks tool 0's menu of scored-event files, its step 5 starting as tool 6 prepared the participant,
and the explorer showing the channels ticked in step 6.

Phase 5 ter (the second visual inspection) adds, in quick: `test_preprocessing_lib.py`, a channel unticked on a nap without N3
(MNE refused it, in tool 7 and in tool 0's step 6); `test_ui_lib.py`, the text of a bar going under it on a narrow page, the
turning sign of a step at work and its stop at the end of the run, a log line in the colour of its symbol; `test_high_density.py`,
the topomaps scaled on their thresholds (a flat electrode ringed cyan, a huge one red), the clean reference drawn over the
channels, tool 9's per-channel figures drawn on the mean of the channels at 62 and alone at 4, a long title wrapping on a narrow
figure, the line of the minimum of epochs and the stages absent from the database figures, tool 6's overlays saying why a channel
is flagged; `test_autoscoring_menus.py`, tool 3bis's menus (only the EOG tool 2 declares, `(n/N)`, the default after a scan, what a
recording lacking a channel gets, the channels SleepFM reads). In standard: `test_autoscoring_formats.py`, the EOG menus of tool
3bis on BrainVision recordings with a single right EOG; `test_brainvision_chain.py`, tool 0 on a nap without N3 (the orange box
before step 6, another hypnogram shown read only, *Tick all* / *Untick all*, step 6 with a channel unticked).
Tool 0's loading after its measurements: in quick, `test_high_density.py` checks the explorer's signal in float32 (equal to the
float64 values rounded once, tool 8 still float64), the PSD of a few epochs equal to the PSD of every epoch (raw and with tool 7's
smoothing), and the clean reference of the detail panel (every clean epoch of the stage on a PSG, 48 spread over the night at 62
channels, the legend saying `n=48 of 412`). In standard, `test_tool0.py` checks after step 1 that only the epoch shown, its
reference and the next epoch (prepared ahead) have a PSD, and `test_brainvision_chain.py` the preprocessed display with a channel
unticked (kept aside by step 6 and left out of the display, step 6's epochs shown without a copy, the PSD computed on demand equal
to a PSD of every epoch).
The faster explorer (`plan_explorer_refresh`), in standard, `test_brainvision_chain.py`: a montage setting changes the montage's
image and leaves the navigator's and the detail panel's as they were; an epoch change draws no new navigator and its image (the
cursor drawn over the kept picture) has the pixels of the navigator drawn whole; the 1/f fits kept for an epoch, the next one's
prepared ahead, give the values computed without them, after a rescoring too (new thresholds, same fits); a rescoring draws the
navigator again; no refresh creates a widget. In quick, `test_high_density.py`: above 12 channels the montage draws each trace
as the minimum and maximum of its groups of samples, in their time order (every extreme kept, far fewer points), and at 12
channels every sample.

The third visual inspection (phase 5 quater), in quick:
- `test_ui_lib.py`: a short step of a pipeline bar keeps its whole name in the legend (tool 8's *Figures* and *HTML*), the bar
  shown reaches the end of each segment when the tool ends that step, and the texts beside both bars take the same block.
- `test_high_density.py`: on a 62-channel night where every epoch has one flagged channel, the PSD of the shown epoch says why it
  has no clean reference with the epochs rule, and with the clean channels of each epoch draws the median of their means (the
  value checked), the legend under the plot; tool 8's Section 2 and tool 0's sample follow the same rule; the clean pairs flag
  the whole epoch for an event and never keep a dropped channel; every hypnogram of tools 3bis, 5, 6 / 0, 7, 8, 8bis and 9 is
  drawn the same way (grey line, REM red at the same width, no frame at the top and on the right, tool 7's title on its
  hypnogram); tool 9's aperiodic and band figures draw a filled point per participant, no box.
In standard, `test_exclusion_tools.py` builds tool 8's report and checks it ends on `Done ✅` without the turning sign, and
`test_settings_skip.py` reads tool 6's end in its step text (the extra participant label is gone).

`test_context_gain.py` checks the **Divide by** of tool 2 (an ECG and a chin EMG recorded through an adapter that amplifies them
100 times, which the file does not say):

- **The reading**: the models' EOG, chin EMG and ECG, and the context channels of tools 7 and 0, are divided before the EOG gets
  the reference of the EEG; the channel checks judge the divided signal and say so; a factor of 1, a negative number or a text
  is no correction;
- **Tool 2** measures the ECG and the chin EMG of the first recordings only when **Check amplitude** is clicked (after the scan
  the lines say *not checked yet*: no section waits for the check), in one opening per recording (the same numbers as one
  reading per channel), proposes 100 without ever filling the field, and saves the factor in the channel configuration, only
  when it is not 1 (a configuration without a correction stays the same); the field goes up to 1 000 000 and a channel a
  million times too large (an EDF unit `?` read as volts) gets *Set Divide by to 1000000?* with its cause, never `1e+06`;
- **Tools 3bis, 7 and 0** on two recordings of the same signal, the second 100 times too large on its ECG and EMG and corrected
  in tool 2: YASA gives the same hypnogram, tool 7's companion and tool 0's traces are the same, and the parameters files say
  what was divided;
- **Skip** in tools 3bis and 7 counts the factor as a setting (`test_preprocessing_lib.py` for tool 7).

`test_bipolar_eog.py` checks the **horizontal and vertical bipolar EOG** of tool 2 (`eog_horizontal`, `eog_vertical`, shown
hEOG / vEOG):

- **The detection**: hEOG / vEOG (and HEO / VEO, typed EOG by every tool) go to their own roles, never to EOG left / right;
  one electrode of a pair is not taken for a bipolar channel;
- **The reading, on EDF, BrainVision and Curry**: tool 3bis's GSSC (modes *Horizontal (hEOG)*, *Vertical (vEOG)*), YASA's and
  SleepFM's read, tool 7's companion and tool 0's traces take the channel as recorded (never referenced), divided by tool 2's
  factor, labelled hEOG / vEOG and typed EOG; the channel checks take them like any EOG;
- **Tool 3bis's menus**: with only a hEOG / vEOG declared, GSSC and YASA get the hEOG by default (never the vEOG), SleepFM the
  hEOG as EOG1; a left + right pair keeps the former defaults;
- **Tool 2** (standard, a Curry recording) saves the two roles in the channel configuration.

`test_channel_names.py` checks the **names taken for EEG electrodes** when a recording declares no transducer type (an EDF
written by MNE, the open ANPHY database):

- **Tool 2's scan rule** (`edf_io_lib.EEG_LABEL_RE`, quick): the 10-10 / 10-05 electrodes with one or two digits (TP10, F11,
  Nz), with an `EEG ` prefix or a reference suffix (`Fp1-Ref`, `F4-`, `C3-M2`), never the other channels of the test
  recordings (SpO2, PTT, RCC1, Pleth...), a derivation between two electrodes or the face's SO1 / ZY1; every name the former
  rule of the notebook took still passes;
- **The channel types of tools 0 and 1** (quick): the same extended rows are EEG, and tool 1's three copies of its list (the
  page and the two batch scripts) are the same;
- **Tool 2** (standard, an EDF named like ANPHY, EOG2 before EOG1 and ECG2 before ECG1 as in 28 of its 29 recordings): the
  scan keeps `Fp1-Ref`, `FZ-Ref`, `F4-`, TP10, F11, leaves SO1, the ECG and the chin EMG out of the EEG selection, and the
  channel configuration renames them Fp1, Fz, F4, TP10, F11. Section 3 guesses EOG Left = EOG1, EOG Right = EOG2, EMG =
  ChEMG1, ECG = ECG1. Section 7 opens the recording without its signal, loads its first 30 s only, and the remapping works.
  With a channel configuration already on disk and every participant in it, the Scan stops early and section 7 tests that
  file without sections 2 to 6 (renamed channels, the mastoids gone with the reference); a file name with no JSON says to
  save it in section 6 first.

`test_edf_io_lib.py` (quick) checks the **guess of the context channels** of tool 2 (`detect_context_channels`): the same
names in any order give the same guess (ANPHY gave EOG Left = EOG1 in one configuration, EOG2 in the others). The side is
read in the name (E1, LOC, EOG1, EOG L, L-EOG for the left eye, the same with 2 / R), the rest in alphabetical order;
`EOG-Ref` or `EOG12` say no side.

Tool 6's comparison of each channel with the median channel of the same epoch (`test_quality_lib.py`): a channel 10 times larger
than the others is said in its own columns, never as a flag, so tool 7 unticks nothing more. A night whose last minute is at
numerical zero on every channel is compared over the epochs holding a signal (`vs_median_epochs`), and the report's line says how
many were left out; a night without any signal gets no comparison and no alert. Its flat measure counts only what
holds still for 50 ms: a quiet channel at a high sampling rate is not flat, a 6-s flat stretch is, at any rate. Since this changed
the flat values on purpose, `test_pipeline.py` compared tool 6 with the former reference run on everything else (only the flat
values and that one reason moved, the channels tool 7 unticks stayed the same), until that run was taken again on 2026-11-19.

**A damaged recording** (since 2026-11-30): a copy whose samples are not numbers (NaN) from some point on, as found on a real
BrainVision study whose file had lost its end:

- **The reader** (`test_brainvision_lib.py`, quick) names the channels hit, the share of their samples and the time of the first
  one, whether the recording is read in memory or from the disk; a single bad sample in an hour is still found; a recording of
  numbers passes, and the check never loads a recording that was only opened;
- **Every read of the signal refuses it** (`test_brainvision_chain.py` and `test_autoscoring_formats.py`, quick): tools 7 and 0
  (EEG and context channels), tool 5's Light and SpO2 channels, the reads of the three scoring models, the channel checks and
  page 6bis (which say the first damaged epoch they meet). A healthy recording reads as before;
- **One participant's failure stops nothing** (standard): tool 6 and tool 7 put the damaged participant in their failed table with
  that message and process the next one; in tool 6, an error forced in the analysis of one participant also costs that
  participant only (the run used to stop there).

These tests do not replace a look at real data: at each phase the tools were also run on real recordings, which never enter the
repository.

### 13. Near-identical channels (page 6bis)

`test_identical_channels.py` checks the search for channels that record the same signal, on signals and BrainVision naps written
by the test (no real recording):

- **The distance**: a channel copied from another with 0.3 µV of noise is at about 0.05 µV², two independent channels at about
  470 µV²; the flat end of a night is left out; only the EEG channels are compared (never an EMG, an EOG, an ECG or a belt);
- **The groups**: a chain of pairs is one group; a channel partly near-identical to another is not used as a neighbour;
- **The host**: on a 33-electrode cap, a far electrode that carries another's signal is named *carried* and the other *host*;
  two bridged neighbours are both hosts; two electrodes carrying the mean of their sites are *undecided*; without positions, or
  with 12 electrodes or fewer, no host is named;
- **Bridge or distant**: on the same cap, F8-FC6 (4.4 cm) is a bridge and F8-PO8 (14 cm) distant; FC1-FC2 (6.9 cm, more than
  1.5 times the spacing of 4.35 cm) is distant alone and a bridge when both are joined to Cz; a position missing, or 12 placed
  electrodes or fewer, gives *unknown*; an electrode in a bridge and near-identical to a distant one is counted once, bridged;
- **The page's library**: a nap read once, its distances kept and read back equal, a stricter cutoff applied without reading the
  nap again, tool 2's names followed and its EOG left out, the report written; over four naps the summary counts the channels
  and pairs that recur, the bridges (FC1-Cz-FC2: three) and the distant pairs (F8-PO8, O1-Fp1); a pairs table written before
  the count leaves that nap's counts empty, with a warning;
- **The page** (standard level), on two naps: the tables, the reports and the study summary (PO8 named carried by F8, the pair
  distant); then a
  stricter cutoff and Run with *Skip* ticked: the naps are not read again (their distances unchanged on disk) and the tables
  follow the new cutoff.

The thresholds themselves were set on local recordings (three 62-channel naps, two 32-channel nights, twelve PSG nights), which
never enter the repository.

### 14. The slow-wave lab

The lab page compares slow-wave detection methods on simulated recordings whose slow waves are known. Its four test files
(marker `toolsw`, about 30 seconds, simulated signals only) check:

- **The simulation says what it holds**: the same seed gives the same recording; each injected wave is in the signal
  exactly where its ground truth says, with the asked amplitude on F3 in linked-mastoid reference; a mastoid sees a
  quarter of a frontal wave; trains, local waves, the propagation delay and the recording reference behave as set;
  changing the slow waves leaves the background untouched, so a sweep compares like with like.
- **A dataset written earlier comes back identical**: the lab recomputes every dataset from its settings at each run, so
  two datasets of each former version of the generator were fingerprinted before each change and must regenerate bit for
  bit.
- **The background by stage**: the aperiodic slope steeper in N3 than in N2 and in wake, more high frequencies awake,
  the spindles in N2 on F3, theta in REM, alpha on O1 awake; no jump or dip of the noise at a stage change; a second
  slope above 12 Hz where set (one exponent gives exactly the former noise); the fast spindles largest where they are set.
- **The slow waves by stage** (calibrated on real nights): a wave of the median of its stage has its amplitude on F3, its
  trough and positive peak where the truth says, starts on the scalp under its origin, and the truth rebuilds the signal
  sample for sample; the waves of a block stay in it, in order and without overlapping, all in one train, none, or the
  share asked, and the ones that do not fit are said; over many waves the amplitudes, durations, trains and origins
  follow their laws; changing a value of the table moves no wave; the sphere of the scalp fits the electrodes; the
  sharper trough keeps the depth and the zero crossings; the two scenarios of the real nights (the older one = the
  younger one with the age differences of Muehlroth's papers), and the former scenarios with every wave a target. The
  laws drawn beside the table are the generator's: each density sums to 1 and has the mean of the waves it draws.
- **The detectors and rules**: each detector finds clean waves at their place; each selection rule keeps what it should on
  small tables worked by hand (the top 20 % gives exactly Claudia's former p80); a value changed in the page reaches its
  detector or rule, and the papers' values give what the methods gave before; a variant is scored like its method with
  its own values; every method has its own short name for the figures, on one line (a variant's carries its number).
- **The scoring**: the matching, the metrics and the true slopes on hand-made cases; a slow wave under the dataset's
  target is neither found nor missed, a detection on it counted apart and out of the precision (on a hand-made case and
  on a night of the real nights' scenario, which with every wave a target counts them all); and a published result
  reproduced: on whole simulated nights, a fixed 75 µV threshold loses many of the older adults' waves while the 1.25 ×
  mean rule does not (Muehlroth & Werkle-Bergner 2020).
- **The page**, driven as a user would (standard level): the scenario of the real nights chosen at opening (its table by
  stage, its target, the sweep menu without the settings it leaves unused, the closed help panel of the table with its
  figure, hidden with the table for the one law, the two sub-titles of 2.3 following the menu), a cell of the table
  drawn at once, the
  exponent above 12 Hz following the exponent, the night in cycles, the background menu, the preview, datasets and a
  sweep written, the datasets to compare (each with its target), a changed value said and refused when wrong, YASA
  presets and variants compared side by side, the run's tables and settings, a dataset of the real nights' scenario
  scored with its neutral waves.
- **Against real nights**, by hand (`tests/slowwave_calibration.py`): the open ANPHY nights and simulated ones measured
  the same way, half of the participants to adjust the scenario, the other half to check it.
- **The real mode** (section 6), on small studies the tests write from simulated nights: a recording resampled by
  chunks gives what a resampling of the whole night gives; running the methods one channel at a time (to keep the memory
  low) gives exactly the detections of a run on every channel at once; without two mastoids, every method runs on the
  study's own reference (tool 2); on a night that drifts (a DC-coupled recording), YASA finds nothing without the 0.1 Hz
  high-pass and, with it, about what it finds on the same night without drift; the waves in an epoch rejected by tool 8
  or 8bis, or on a dropped channel, are kept but flagged and left out of the counts; a method agrees fully with itself;
  a participant named with digits only (117) keeps its figures once the run is read back; the signal shown under the
  trace is the one each detector detects on (every detection's trough found on it, at the amplitude the detector
  measured, in its own reference, a forced average one and tool 2's); the trace's low-pass gives on the window what it
  gives on the whole night; the page runs two participants, draws nothing before *Show the results*, then the trace of
  the first participant kept (the one excluded in the study's registry left out of the pooled figures) and the figures
  in their rows (the average wave alone without a cap, the maps, agreement beside density, the measures); another view
  takes the results away until the next click, without reading the same recording again; the trace is redrawn when a
  method is ticked or unticked (a row under the trace each, the image taller with two) or the low-pass changes, and
  another channel lets the former channel's detection signals go (before any run, the empty Run menu and *Show the
  results* say what to do, without the turning sign); the agreement matrix has square cells; a run still working in
  another tab (its settings alone) is marked *unfinished* in the Run menu, not chosen first, and said when chosen.

## Smaller checks

| Area | What is checked |
|---|---|
| Every Voila notebook | Opens and runs from top to bottom without error (quick level) |
| Page look | Every Voila page takes its look from the shared style module (title, section lines, button styles), so no page drifts back to its own style (quick level) |
| Inputs found | With the study folder only, each tool finds its files and says where each comes from, the new and the recorded names are followed, a file chosen by hand wins and a wrong one is said on its line, Scan or Run refuses when a required file is missing, the Advanced box says when a default was changed; the runs of tool 7 come with a menu and their own reports, tool 9 pre-chooses the most recent decision and offers none; on the chain's study, the files found are the ones the chain picks by hand |
| Recent studies | Every page (but tool 1bis) offers the study folders picked lately and a field to paste a path; a study chosen there is selected exactly as with the folder dialog (in tool 9: the inputs are found, the study goes on top of the list); an unreachable, relative or file path is refused; the list keeps 8 studies, each once, and an unreadable list is never overwritten. The tests never touch the user's own list (quick level, tool 9's page at standard level) |
| Suffix menus | The menu of the suffixes found lists each one with its number of recordings, follows its text field both ways (the field is what the tool reads), shows the field for a suffix typed by hand ("Other suffix…"), names the recordings that miss the chosen suffix and empties itself for another folder (quick level) |
| Every tool | No Python error appears in any tool's output during the chain |
| Every tool | Every reference file is owned by a tool (none escapes the comparison) |
| Tool 5bis | Validating writes the criteria exclusions to the registry; a new validation replaces them but keeps the manual decisions; a forced inclusion is refused without a comment; the exclusion columns are never mistaken for sleep metrics |
| Tool 5 | One report per recording (the night with its scored events, the metrics, the checks), each linked from the database report; a recording whose report is missing counts as not processed: it is the only one run again |
| Tool 6 | The quality tables flag the excluded participants; `dataset_overview.html` counts only the others and names the excluded one; the excluded participant's report shows the banner |
| Tool 7 | Deselected channels are in the `.fif` (marked bad) and in the settings file, absent from the flagging tables; the per-stage summary is pooled over the non-excluded participants only; a manual exclusion needs a reason; a re-run with nobody to process still refreshes the tables |
| The reference electrode | Tool 6 names the reference declared in tool 2 when it is flagged, in the participant report, the log and `dataset_overview.html` (`test_reference_electrode.py`, and `test_quality_lib.py` for the texts); tool 7 fails a participant whose reference is unticked (section 3 of the main checks); tool 8bis says its epoch threshold in channels after the Scan (`1 of 2, 1 of 3` at 20 %, `1 of 2, 2 of 3` at 40 %; `test_autoreject_settings.py` for the rule: 1 of 5 is not over 20 %) |
| Tool 8bis | Every epoch is decided, by one rule (rejected when more than 20 % of the good channels flag it), and the reference-stage counts are those of the reference stages; tool-7 deselected channels are recorded as dropped; an event-count threshold excludes a participant, a re-run without it lifts the exclusion; with *Skip* ticked, a participant decided with the same settings is skipped and one decided with another threshold is decided again |
| Tool 8 | The decision tables cover every epoch and every channel of the epochs; the *Exclude* / *Remove my exclusion* button writes and deletes the decision |
| Tool 9 | Every epoch × channel is in the tables with the right decision flags; dropped channels are still computed; the per-epoch spectrum file exists; night-third counts (rejected, out of scope, % rejected) are those of each stage × third cell |
| The settings of *Skip* | Each comparison, record and fingerprint on small examples: both values reported, older records compared only on what they hold, the most frequent set at equal count (`test_quality_lib.py`, `test_preprocessing_lib.py`, `test_autoreject_settings.py`, `test_spectral_settings.py`, `test_study_files_lib.py`) |
| Participant selector | Skip applies in both modes; a subset with already-processed participants shows the warning; the add box only offers participants not yet selected; pasted and clicked ids switch to subset mode; unknown ids are refused; a rescan drops vanished ids |
| Registry details | Ids match regardless of case; no temporary file is left behind; rewriting the same decisions does not touch the file (their dates stay); the orange "registry changed" box compares what the tables say with the registry: a decision of the run shows it, a decision on another run or a decision lifted since then does not |
| Several runs of tool 7 | Each run reads tool 5bis's decisions and its own; a decision on one run leaves the other's alone; on empty files: tool 7's line of the run, *New version* under Skip, the suffix proposed, typed, refused or already taken, who is already processed followed without a new Scan; tools 8, 8bis and 9 pre-choose the most recent run, tool 9 only its decisions. On the synthetic database (full level): a `_v2` of tool 7 then 8bis, 8 and 9 on it, each writing its own folders, the first run untouched and unaware of its exclusion |
| Hypnogram choice | When the study folder is picked, tools 3, 3bis, 5, 6 and 7 pre-choose the right hypnogram even with the toolkit's own hypnograms beside the recordings (tool 3bis's automatic ones, tool 0's rescored one): tool 3 the raw export, the others the remapped one; participants 1 and 10 are not mixed up; a name a tool recorded in `config_param/file_names.json` is followed; a study keeps its output names (shorter names for new studies only); only automatic hypnograms present = nothing pre-chosen; the names file keeps the other tools' entries and is never overwritten when unreadable |
| Curry recordings | Curry 9 recordings written by the tests (a `.cdt` and its `.cdt.dpo`, invented values): the header, the impedances in kOhm, the start to the millisecond and the signal read back as written (quick level); tools 1, 4, 5, 6, 7 and 0 on a small Curry nap study (standard level) |
| Environment files | The light, full and developer environment files agree (each holds the one below it, with the same versions), every version is pinned, and every package a tool imports is declared: in the light file, except the packages of automatic scoring (GSSC, SleepFM), which only the full file holds (`test_environment_files.py`, quick level) |
| Voila's settings file | An answer of a kernel whose zmq signal is lost (made on purpose on a real connection) is never read without `tools/voila.py` and is read with it, and Voila launched from `tools/` or from `SomnoLens/` does read that file (`test_voila_server.py`, quick level) |
| Shared EDF reading | Tools 2, 4, 6 and 7 and the quality library import the shared reading functions instead of keeping copies (the Curry twins that rewrote those copies are gone): a copy that comes back fails this check, and the two kept on purpose stay the same code as the shared library's (quick level) |
| Scored-event files not read | A text export, CSV or XML found but unreadable, without any event, or a text export without a recording start, is named in one line with the reason and the file read instead (tools 0, 5, 7, and tool 4's own reader, which now passes an export without events to the CSV like the others); nothing is said when every file is read; a broken manual-annotation file leaves the scored events; tool 5's header reader finds the same channel fields as tool 1's (`test_event_sources.py`, quick level) |
| Agreement with the expert (tool 3bis) | One function gives every metric from the confusion matrix, for a night and for every night pooled: a nap worked by hand (macro-F1 0.875 over the two stages the expert scored, not 0.583 over the stages of both sides), a night where the expert scored a single stage flagged (its kappa undefined or 0, its MCC 0 whatever the model), the same values as sklearn when every stage is present, the pooled values equal to the summed matrix, the labels tool 3 does not write listed for the warning (`test_autoscoring_metrics.py`, quick level). Step 1's database report with such a night and a night compared before these metrics, both ways of the Section 1 option; Section 4 on two synthetic nights: its files in the toolkit's layout, the same metrics as step 1, the last epoch GSSC leaves out on a night of a whole number of 30-s epochs said and counted, a second comparison replacing the first, an expert label tool 3 does not write warned in step 1 and in Section 4 (`test_autoscoring_compare.py`, standard level). Against Score_EDF: `score_edf_equivalence.py`, run by hand |
| Stage labels tool 3 does not write | One rule for tools 3bis, 7 and 9: a hypnogram that skipped tool 3 (`Wake`, `REM`, `S1`...) gets a warning, MT, `?` and a declared custom stage do not. In tool 7, where the hypnogram enters the epochs, the label stays a stage of its own (`test_preprocessing_lib.py`, quick level). In tool 9's scan, on a copy of tool 7's epochs where 5 epochs are given `Wake` (`test_tool9.py`, standard level). Tool 3bis: the row above |
| Tool 0 | On every participant, loading gives exactly tool 7's epochs, sleep stages, EEG channels and scored events; a hypnogram the detection misses (renamed, in another folder) loads through "Other file…" with the same stages; the EOG / EMG traces are tool 7's, sample for sample; the header step flags the ±50 µV Fp1 like tool 1 and shows one channel table per detected type; the scoring step counts every scored event under its tool-4 label; its automatic scoring (read from tool 3bis's files, or redone in tool 0) gives tool 3bis's stages, probabilities and kappa; its macrostructure step gives tool 5's value for every metric and the same lights-off / lights-on source, on every participant; its signal-quality step gives tool 6's value for every metric of every channel, over the whole night and per sleep stage, and the same flagged channels, on every participant; its preprocessing step gives tool 7's flag for every epoch and channel and the same per-epoch information, on every participant, and then shows that signal in the explorer; its decision step gives tool 8bis's epoch table, channel table and decision record, on every participant, and reads tool 8's and 8bis's tables back unchanged; its spectral step gives every per-participant table of tool 9, on every participant; rescoring and annotations write only their documented files (the annotation in tool 8's format, read back by tool 7's event reading; the rescored hypnogram's name in `config_param/file_names.json`) and touch nothing else in the study |

## What the tests do not check

- **The look of the notebooks and reports.** Widgets are driven and HTML reports are written, but nobody
  looks at them: layout, colours and figure readability still need a human eye in Voila.
- **Figures.** Only the tables behind them are compared (except around a move of code into a shared library,
  where the before / after check of section 10 compares the figures too).
- **Real Curry recordings.** The tools run on Curry recordings written by the tests, not on the two real ones (17 GB).
  Those were read once, by hand, with the former Curry twins' code and with the new reader: the same channels, signal,
  positions, start, impedances, hypnograms and events (phase 6 of `tools/plan_brainvision.md`).
- **Tool 2** on an EDF study is only opened (too interactive for a useful run; section 12 goes through its page on BrainVision),
  **tool 1bis** checks itself. Tool 0 is
  checked step by step as its steps are built (tool-0 redesign).
- **Every option.** The variants cover the main options of tools 6 to 9, not every combination.
- **The science of the methods.** The tests prove the tools compute what they computed before, or what a
  change intends. Whether a threshold or a method is the right choice for a study remains a scientific
  decision.

## When a test fails

Read the message: it names the tool, the file, the column and the first value that differs. Either the
change broke something (fix the code), or the change is meant to move that value (then it must be declared
as an intended change, with its own test explaining what the new value should be). The reference run is
regenerated **only** on code known to be good, before starting a change, never to make a failing test pass.
