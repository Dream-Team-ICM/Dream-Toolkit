# Dream-Toolkit: SomnoLens

For the full project description, tool inventory, design rationale, byte offsets, verification notes, and
planned modules, see [SPEC.md](SPEC.md). **Read SPEC.md once at the start of each task**: the decisions
below are short reminders. The rationale, exact offsets/thresholds, widget names, defaults, and per-tool
specifics live in SPEC.md (each reminder points to the relevant SPEC section).

## Key design decisions

The "what to do / what not to break" reminders, grouped by theme. Each points to SPEC.md for the detail.

**Loading & parsing** (→ SPEC *Cross-cutting procedures* + §1)
- **EDF headers = header-only custom binary parser**: read headers with the hand-written binary parser
  (robust to encoding edge cases), **never** for signal data. Derive `sampling_frequency =
  samples_per_record / duration_data_record` (the 8-byte field is samples *per record*, not the rate).
  One copy in `tools/edf_io_lib.py`, imported by tools 0 and 1 (Voila + batch scripts); tool 2's copy (and 1bis's
  `detect_encoding`) are kept identical by `tests/test_edf_io_sync.py`.
- **Signal = MNE, export = edfio**: load signal with `mne.io.read_raw_edf()` (never pyedflib). Write EDF
  with `edfio.EdfSignal()`/`edfio.Edf()` directly (not `mne.export.export_raw()`) for per-channel
  physical-range control.
- **MNE duplicate-channel suffixes**: MNE ≥ 1.8 appends `-0`/`-1` to duplicate names. After every
  `read_raw_edf` call `drop_suffix_duplicates()`, plus `adapt_remap_dict_to_suffixes()` when a remap dict
  is involved.

**Channel typing** (→ SPEC *Cross-cutting procedures* + §1)
- **`detect_channel_types`**: classify non-EEG channels by transducer type OR name (incl. `chin|menton`
  for EMG). Import it from `tools/edf_io_lib.py`, pre-filled as an editable selection so the user
  can correct misses. Tool 1 inspects EEG/EOG/ECG/EMG with the same *transducer-type OR curated
  name-list* convention, **default selection = EEG + EOG** (ECG/EMG opt-in) in the Voila app and both batch scripts.
- **Context channels declared once in tool 2 (`2_select&remap_channels_edf*`, Section 3)**: identifies,
  **per channel configuration**, the non-EEG *context* channels (`eog_left`, `eog_right`: one electrode per eye;
  `eog_horizontal`, `eog_vertical`: one bipolar channel, shown `hEOG` / `vEOG`, **never referenced**, any format; `emg`, `ecg`)
  via a dataframe-based `detect_context_channels(df_sub)` (same *transducer-type OR name* convention, but on
  the header scan, **not** the raw-based `detect_channel_types`). It **must tolerate a missing `transducer_type`
  column** (name-only then). Auto-detected into editable dropdowns
  (`(none)` if absent), fanned out to participants like `remap`/`ref_channels`, and saved in an **additive,
  optional** `context_channels` block of the channel configuration (`channel_config.json`; a study keeps
  `remap_reref_persubject.json`, **`study_files_lib.find_input`** finds either) (**omitted when empty** → JSONs
  without context stay byte-identical). Analysis tools 6/7 ignore it. Only tools that explicitly ask (e.g.
  tool 8's per-epoch inspector) load these channels on demand. Tool 2's **Divide by** (an input gain the file does not
  declare, e.g. BIP2AUX ×100) is a second additive block, `context_gain` (`{role: factor}`, omitted when all 1): **every
  reader of a context channel divides it first, before any derivation** (`edf_io_lib.context_gain` / `context_divisors`;
  `read_context_raw`, `autoscoring_lib`, `channel_check_lib` already do), and records the factor it applied. → SPEC §2.
- **`get_phys_bounds_uV`**: scale MNE's physical bounds by `units[ch]*1e6`, otherwise mV channels
  (Compumedics EOG/EMG/ECG) falsely flag ~100 % `bounds_pct`. In `edf_io_lib` (`get_phys_bounds_uV` +
  `phys_bounds_for_remap`, tool 0's step 5); tool 6 imports it.
- **Shared computation libraries (`tools/*_lib.py`)**: the batch tools' computation lives in libraries that the
  batch notebook and tool 0 both import (`edf_io_lib` = EDF reading + custom stages, `autoscoring_lib` 3bis,
  `macrostructure_lib` 5, `quality_lib` 6, `identical_channels_lib` 6bis, `preprocessing_lib` 7, `autoreject_lib` 8bis,
  `spectral_lib` 9, `qc_rejected_epochs_lib` 8): **edit the library, never the notebook**, and tool 0 never re-implements a
  computation. Moving code into a library = verbatim, proven output-neutral with `tests/refactor_check.py` (save
  before / compare after: every file of the chain, + `tests/outside_chain.py`). `tests/test_tool0.py` compares
  each tool-0 step with the batch tool it mirrors. The reading blocks of tools 2, 4, 6, 7 import `edf_io_lib` (since
  phase 6 of `tools/plan_brainvision.md`); the few copies left on purpose are kept identical by
  **`tests/test_edf_io_sync.py`**. → SPEC *Cross-cutting → Shared computation libraries* + §0 + *Tests*.
- **Three recording formats, one reader (`tools/recording_lib.py`)**: EDF (`.edf`), BrainVision (`.vhdr`,
  `brainvision_lib`) and Curry 9 (`.cdt` + `.cdt.dpo`, `curry_lib`). Every tool reads a recording through it
  (`read_header`, `read_raw`, `read_start_datetime`, `read_acquisition`), and `study_files_lib.list_recordings` finds
  them. A rule is deduced from the data, never from the format (no declared range → no `bounds_pct`, ±500 µV cap;
  DC-coupled → tool 6's high-pass ticked). **Every signal a tool loads goes through `RL.check_finite`** right after the load
  (NaN / infinite = a damaged file → that participant fails, the run goes on; `channel_check_lib` checks the epochs it
  reads): a new read of the signal does the same. → SPEC *Recording formats* (*Samples that are not numbers*).

**Shared conventions** (→ SPEC *Cross-cutting procedures*)
- **Rejected data is computed, flagged, left out of the outputs** (→ SPEC *Cross-cutting → Rejected-data
  policy* + *Participant exclusion registry* + *Participant selector*): no tool skips a rejected participant,
  epoch or channel. Tables of tools 6-9 carry `participant_excluded` / `participant_exclude_reason` (**tool 5
  knows nothing of exclusions**: raw extraction, the decisions belong to 5bis), and tool 9's per-epoch
  tables `in_scope` / `rejected` / `channel_dropped`; only group statistics and figures (and per-participant
  figures) use the kept data. Participant exclusions live in **one registry**
  (`config_param/participant_exclusions.tsv`, `tools/participant_selection_lib.py`, shared module): each tool
  rewrites **only its own `source` rows**, a forced inclusion (5bis manual) overrides every exclusion, an
  unreadable registry is never overwritten, identical rows are never rewritten. A decision of 5bis holds for the
  study, one taken from tool 7 on belongs to its run (*Runs of tool 7* below). A registry change reaches a tool's tables
  at its next run (Skip ticked = rebuild only); tools 6/7/8bis/9 warn at scan when their tables do not say what the
  registry says (`tables_out_of_date`: the contents are compared, not the dates). Epoch / channel decisions are **tables** (`derivatives/rejection_auto|manual/`
  `_epoch_decision.tsv` + `_channel_decision.tsv`): **no `clean-epo.fif` any more**, tool 9 joins them to
  tool 7's `_all-epo.fif`. Tools 5/6/7/8bis/9 use the shared **`ParticipantSelector`** (all / subset;
  Skip applies to a subset too, with an orange warning box), never one checkbox per participant.
- **Study folder = the root picker** (→ SPEC *How to run → Study folder layout*): every tool's first
  picker says **Study folder** (never "data folder": `data/` is where the recordings sit), the root holding
  `config_param/`, `derivatives/`, `reports_*/`; recordings are scanned recursively. It is the only picker to use: each
  tool finds the rest (`study_files_lib`, *Inputs found*; a test that drives a picker still wins, *Choose another…*). Tools 5/7: output folder
  optional, default = study folder, ⚠ when different (tool 7 `out_root_path()`). Tool 1bis is the exception
  (original EDF folder, outside the study). Tool 1 writes `reports_inspection/`. Variable names (`fc_data`,
  `data_root`, `find_data_folder`) stay: the tests drive widgets by name.
- **Runs of tool 7 (→ SPEC *Cross-cutting → Runs of tool 7*)**: a run = `derivatives/preproc_epo<suffix>/` +
  `reports_preproc<suffix>/`, the first one without a suffix, so **a study with one run stays byte-identical**. Tool 7's
  *New version* (a box under Skip, never an *Overwrite*: reprocessing = Skip unticked) writes `_v2`; tools 8, 8bis, 9
  put the suffix (`SF.run_suffix`) on every output and on their registry sources (`8bis_auto_v2`), and read
  `PSL.effective_status(reg, run)` (5bis rows + the run's own). A new output folder or a new registry source of these
  tools carries the suffix too.
- **Skip only what was made with the current settings (→ SPEC *Cross-cutting → Skip + cumulative-merge*)**: with Skip ticked, tools
  6, 7, 8bis, 9 compare what each participant recorded with the page at Run, **before any analysis and any write**. A difference
  stops the run and asks (`ParticipantSelector.ask_other_settings`): *Reprocess*, *Keep*, *Use the recorded settings* (puts
  the widgets back, launches nothing). **A setting added to these tools must be recorded additively and added to its
  `settings_differences` and `recorded_settings`**, or it is silently skipped again. No record = no difference. What follows
  tool 7 carries `SF.preproc_fingerprint` (a fixed list of sidecar keys): 8bis and 9 ask, 8 only warns, a re-aggregation of tool 9
  keeps it.
- **Companion suffixes + names registry = `tools/study_files_lib.py`** (no EDF reading, imported next to `ui_lib`):
  the hypnogram pre-choice of tools 0, 3, 3bis, 5, 6, 7 is **one function**, `pick_hypno_suffix` (intent `scored`
  for tool 3, `expert` elsewhere): never re-implement it in a notebook. Each tool notes the names it **wrote** in
  `config_param/file_names.json` (only its own keys, never at a scan, an unreadable file never overwritten); the
  pre-choice follows them first, and never pre-chooses a hypnogram the toolkit wrote (3bis, tool 0's `_rescored`).
  A study keeps its names (`output_suffix`): the short defaults `_hypno_remapped.txt` / `_hypno_<algo>.txt` are for
  new studies, the test data keep the former ones. Tool 4 **declares the event files of the study** (`event_files`:
  text export, CSV, XML, summary export): tools 4, 5, 7, 0 look only for those (`declared_event_files`; no declaration
  = every kind, unchanged). → SPEC *Cross-cutting → Names registry* + *Hypnogram-suffix auto-detection* + *Event
  sourcing → Declared event files*.
- **Scored events (`load_events`)**: tool 4 reads three Compumedics companions **TXT-first**: the
  `*_ScoredEvents_Export.txt` text export (French, UTF-16-or-UTF-8, no header, clock-time, parsed inline like
  `edf_io_lib._events_df_from_txt`), then `*_event_xml.csv`, then the `<ScoredEvents>` of `*.edf.XML`. The scan
  needs **only names** (Start/Duration left NaN, no EDF-header read). `read_edf_start_datetime` (header
  offsets 168/176) converts `.txt` clock times to seconds **only** in the 1bis check, which compares the
  primary text source vs XML **language-robustly**: `_canon_events` normalizes names to the canonical vocab
  (so EN/FR compare equal) + floors starts to the second, then `_match_events` greedily pairs events
  **within ±`tol` s** (editable `Match tol (s)`, default 1, 0=strict, same-label pass then any-label pass)
  classifying them as matched / cooccur-difflabel (paired in time, different name: cross-language
  discovery aid, or two distinct events within tol) / only-in-one-source. French
  labels get `FRENCH_EVENT_RULES`/`suggest_canonical`. **Tool 7 joins
  the same TXT-first / CSV / XML `load_events`** but returns a DataFrame and (because it flags epochs by
  event **onset**, not just names) **reads the recording start (`read_start_datetime`, any format: EDF header, `.vmrk`,
  `.dpo` to the millisecond) to convert `.txt` clock times to real `Start` seconds** (two suffix widgets: Event TXT +
  Event CSV). **Tools 0 and 5 import the chain from `edf_io_lib`**, tool 7 imports it but keeps its own XML parser.
  Labels harmonized to canonical via `config_param/event_remap.json`. → SPEC *Cross-cutting → Event sourcing* + §4.
- **Manual annotations (`{id}_manual_events.tsv`, tool 8)**: events added by hand in tool 8's navigator go
  **beside the recording**, next to the scored companions (an annotation belongs to the *recording*, not to
  one tool-7 run): a **sibling** file, never inside tool 7's `{id}_event_onsets.tsv`. First three columns =
  `_event_onsets.tsv`'s, so the two concatenate. Tool 7 **appends** them only when `cb_manual_events` is
  ticked (**off by default** → byte-identical). Their labels are already canonical, so
  `augment_remap_for_manual` identity-maps **only** the rows tagged `Source='manual'` (an unmapped *scored*
  label must stay unmapped). Tool 0's explorer writes the same file (`source = manual_tool0`); tool 4
  untouched. → SPEC *Cross-cutting → Event sourcing → Manual annotations* + §8.
- **Per-event-type persistence (tool 7 → 8bis/8)**: when event flagging runs on a file that has events, tool 7
  writes two **optional/additive** sidecars beside `_epoch_channel_rejection.tsv`: `{id}_event_epoch_flags.tsv`
  (per-epoch `evt_<type>` flags, for 8bis event sub-selection) and `{id}_event_counts.tsv` (raw `n_events` per
  type, for 8bis's per-event participant-exclusion threshold). It **also** adds the same `evt_<type>` columns to
  the `.fif` epoch metadata (so tool 8's inspector names the culprit event). All three derive from
  `event_type_masks` (`build_event_epoch_flags`/`build_event_counts`). **No events → nothing written, outputs
  byte-identical**.
- **Rejection-method palette = single source in `qc_rejected_epochs_lib.HEATMAP_COLORS`** (CVD-validated,
  index 0 `none` dark, `multiple` cyan, `CTX_COLOR` deliberately outside the six method hues). Duplicated
  **verbatim** in tool 7's `plot_rejection_heatmap`. 8bis and tool 0 import the lib. Six
  categories can't be told apart by colour alone → always ship a legend / method-coloured labels. Changing
  it changes rendered PNGs. → SPEC *Cross-cutting → Rejection-method colour palette*.
- **Event onsets (tool 7 → tool 8)**: tool 7 persists `{file_id}_event_onsets.tsv` (`type`, `onset_s`,
  `duration_s`) so tool 8 can mark event onsets *inside* an epoch without reloading the raw. It is a
  **montage companion** → written **beside the `.fif` in `derivatives/preproc_epo/`** (like `_context-epo.fif`),
  **not** in `reports_preproc/` (tool 8 never reads the reports tree). Optional/additive. → SPEC *Cross-cutting →
  Event-onset sidecar* + §7.
- **High-density montages (32–64 ch) = channel-count-keyed, never format-keyed**: one threshold,
  `HD_CHANNEL_THRESHOLD` (12, in `edf_io_lib`, re-exported by `qc_rejected_epochs_lib`), for every display library
  (qc, preprocessing, spectral, quality: tools 0, 6, 7, 8, 9), each adaptation **inert at or below it**, so the 3–6
  channel PSG path stays byte-identical (prove it with `tests/refactor_check.py`): keep it that way when touching the
  montage geometry, the detail panel, the channel triage, the flagging heatmap, the 1/f subsample or a per-channel figure. Two traps: `recompute_reject` must reproduce
  tool 7's `reject_flag` exactly when every channel is kept and the rule is `any` (methods with no
  per-channel column are **broadcast** across kept channels, else the 1/f contribution vanishes on the
  recomputed fallback), and the channel layer must be engaged **only** when the user actually uses it (the
  fallback flags depend on thresholds that differ from the tool-7 run when no params JSON exists).
  → SPEC *Cross-cutting → High-density montage support* + §8.
- **Channel checks warn, they never decide (`tools/channel_check_lib.py`)**: each channel against the median channel of the
  same epoch (noisy / nearly flat), the EOG, the ECG / chin EMG amplitude and mains. Tool 3bis checks each model's channels
  (additive `channel_quality_warnings`), tool 6 shows the comparison in its own columns, **not a flag up to 12 channels**
  (tool 7 unticks nothing more). **The one exception: above 12 channels tool 6 flags it** (`quality_lib.comparison_flag`,
  a cap's median channel is a sound reference and a disconnected electrode clips nothing) → SPEC §6. An EOG recorded against a BrainVision online reference gets the EEG's reference in 3bis (`eog_reference`).
  **Near-identical channels** (page 6bis: electrical distance, EEG only, 3 µV² on > 50 % of the epochs, the host of a group)
  warn too: the page decides nothing, the choice is made in tool 7.
  → SPEC *Cross-cutting → Channel checks* + §3bis + §6 + §6bis.
- **Per-epoch montage scales are FIXED, never autoscaled** (`DISPLAY_SCALE_UV` = EEG 150 / EOG 300 /
  EMG 100 / ECG 1000 µV per row, clinical conventions): window-based autoscaling made the same waveform
  change height between epochs and destroyed visual amplitude criteria. Overflow into the neighbouring row
  is intended (clinical-viewer behaviour): never clip or hide amplitude. → SPEC *Cross-cutting → Fixed
  clinical display scales*.
- **Custom (non-AASM) sleep stages**: declared once in `config_param/custom_stages.json` (written only by
  `3_remap_hypno`, read by tools 6/7/8). Its helpers (`load_custom_stages`, `parse_custom_field`,
  `custom_stage_style`) have one copy, in `edf_io_lib` (tool 3 and the libraries import it). Tools 6/8 use a custom
  `plot_hypnospectrogram()` because
  YASA's plotting hard-rejects non-AASM labels. Reading the JSON is non-fatal.
- **Flat/dead-epoch colour scaling (`plot_hypnospectrogram()`)**: exclude near-zero (dead-epoch) columns
  from the vmin/vmax percentiles and render them grey, **then cap the colour span
  (`vmin = max(vmin, vmax − 45)`)** so a continuum of partly-flat/clipped low-power epochs can't drag
  `vmin` and squeeze the sleep structure into a few colours (clean channels span < 45 dB → untouched). One
  function, `quality_lib.spectrogram_colour_scale`, colours **every** hypnospectrogram (tool 6, tool 0's step 5
  and explorer navigator). → SPEC *Cross-cutting → Flat/dead-epoch colour scaling*.
- **Display conventions = one style everywhere** (2026-10-13): REM in red **at the hypnogram line's own
  width** (never bold; custom stages too) on every hypnogram (tools 0, 3bis, 5, 6, 7, 8, 8bis, 9); every
  hypnospectrogram in `viridis` with a colour scale `dB (µV²/Hz)`; scored events coloured by family
  (`macrostructure_lib.EVENT_COLORS`). **Every hypnogram is drawn by `edf_io_lib.draw_hypnogram`** (2026-11-18; only
  an overlay on a coloured image keeps its contrasting colour). A new figure follows them. → SPEC *Cross-cutting →
  Display conventions*.
- **Time-series display cap for data without a declared range**: a format that declares no physical range
  (BrainVision, Curry: often DC, never clipped) → cap the shared amplitude limit at `y_lim = min(max_p999, 500.0)`
  (`DISPLAY_YLIM_UV = 500.0`), never a fixed window. EDF keeps the uncapped autoscale on purpose (full range helps spot
  export clipping).
- **Distribution `n_peaks` histogram = robust-clipped**: in tool 6 (`quality_lib`) the histogram feeding the Savitzky-Golay
  curve + `find_peaks` is bounded to robust percentiles (`HIST_CLIP_PCT`, **every format**) so rare
  extremes don't over-smooth the curve into a dome/flat line on DC data. `hist_extreme_pct` stays on a
  **separate full-range** histogram (only `n_peaks` changes, now more sensitive). → SPEC §6 *Distribution histogram
  (robust range for peak detection)*.
- **Checkbox-revealed widgets**: a parameter box shown/hidden by a checkbox must derive its **initial**
  `display` from that checkbox (`display='' if cb.value else 'none'`), never hard-code `'none'`: the
  `observe` handler only fires on a *change*, so a pre-ticked checkbox would leave its box hidden (as it did once
  for tool 6's `hp_check`, ticked for a DC-coupled recording). Applies to tools 6 & 7. Use it for any new one.
- **Single delivery = the Voila app**: every user-facing tool is one code-hidden Voila notebook
  (`tools/*_voila.ipynb`), the only version maintained. Some add a batch `.py` (tools 1, 8). The former
  code-visible Jupyter versions of tools 0–4 are **archived, frozen** in `tools/jupyter_notebook/` (since
  2026-10-08): never edit or sync them, never create a Jupyter version for a new tool. Outputs are TSV
  (machine) + HTML (human). → SPEC *Cross-cutting → Single delivery*.
- **Voila page conventions = `tools/ui_lib.py`** (imported as `UI` by every page): intro template
  + References, `section_html` / `subsection_html` (continuous numbering), message colours, buttons by role
  (`run` / `save` green, `read` blue = **Scan** as the entry button, `caution`, `helper`), widths, **every progress bar**
  (`progress_bar`, and `phase_bar` for a pipeline bar with its legend of steps: never an `IntProgress` in a page). **A bar
  never stays still while a step works**: a loop reports through an optional `progress(done, total)` of the library, a step
  that cannot gets the turning sign (`working_text` / `working`, stopped by `finish_progress` / `stop_working`: write a
  bar's last text **before** `finish_progress`). A log
  line with a symbol goes through `UI.log` (coloured), `picker_title`
  / `help_html` / `text_block` (a long widget text needs one: a widget HTML spaces wrapped lines by 28 px),
  progress bars, suffix menus (`suffix_menu`: the field stays what the tool reads), the **Inputs found** list
  (`input_row`: the study folder is the only picker to use, the tool finds the rest, **the picker stays what the run
  reads**), the **Advanced** box (`advanced_box`), the **Recent studies** row under every study folder picker but 1bis's
  (`recent_studies_row` + `SF.remember_study` first in the picker's callback; the list is the user's, tests set it `off`).
  **No button that only reveals widgets**: a section builds itself after the step it
  needs (`waiting_html` until then). A figure drawn while the page runs goes in an Image widget, never an Output
  (Voila 0.5 hangs there). A new page or widget follows it; `tests/test_ui_lib.py` guards the pages.
  → SPEC *Cross-cutting → Voila page conventions*.

**Per-tool** (→ SPEC §1bis / §5 / §7 / §8 / §8bis / §9)
- **Anonymization (`1bis_anonymize_edf*`)**: copy the file, then overwrite **only** `patient_id` and
  `recording_id` in the 256-byte header. Everything from byte 256 on stays byte-identical (verified by
  `sha256(file[256:])`). Originals are **never** modified.
- **Automatic scoring (`3bis_autoscoring_voila`)**: GSSC, YASA, SleepFM (step 1) + their comparison
  with the expert (Section 4, Score_EDF's computation ported 2026-10-27), Voila only, knows nothing of
  exclusions. Channels from tool 2's JSON (EOG/EMG/ECG = `context_channels`), but the **EEG reference given
  to the models is the contralateral mastoid by default** (what they were trained on), not tool 2's (option).
  Defaults (GSSC alone) keep GSSC's former outputs. Consensus = gssc's native `loudest_vote`. gssc 0.0.9's
  `mne_infer` returns no probabilities, so `gssc_combination_logits` **reproduces its loop** (verified identical
  stages): **gssc is pinned to 0.0.9**, re-check that loop before any upgrade. `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`
  for torch ≥ 2.6. Each model's hypnogram goes beside the EDF (tool-3 format, one suffix per model). SleepFM runs
  in the `somnolens` env too; its 9 model files are downloaded and checked by SHA-256 (`sleepfm_lib`). **Computation +
  figures: `tools/autoscoring_lib.py` (step 1, shared with tool 0's step 3), `sleepfm_lib.py`,
  `autoscoring_compare_lib.py` (step 2)**: edit the libraries, not the notebook. Section 4 must keep reproducing
  Score_EDF with its settings: re-run `tests/score_edf_equivalence.py` after changing it. → SPEC §3bis.
- **Sleep macrostructure (`5_compute_sleep_macrostructure_voila`)**: hypnogram + scored events + **EDF header only**
  (never the epochs, never the EEG signal, single-channel `include=` reads for the optional `Light`/`SpO2`
  only): the documented exception to *feature tools start from the clean epochs*. Binary header read, **not
  edfio** (crashes on 73.edf). Policies live in SPEC §5 (do not re-derive them): 0-based epochs with an
  **exclusive** lights-on, stage durations within SPT, no sleep → NaN (never 0). **MT/custom = YASA
  convention** (in TIB, out of TST/WASO, `SPT = TST + WASO + other`, `OTHER_STAGE_POLICY` commented alt).
  Lights source order txt → `Light` channel → participant table → bounds with `lights_source` provenance and
  the *last-ON-before-first-sleep / first-ON-after-last-sleep* rule. `hypopnea*`/`arousal*` matched by prefix.
  Unmapped labels **not counted** + warned. Uses tool 7's event chain from `edf_io_lib` (its XML parser gains an
  additive `Desaturation` column). Per recording: checks TSV, metrics TSV, then **last** a
  `{file_id}_macrostructure_report.html` (the night with its scored events, the metrics, the checks; linked from
  the database report); skip gate = metrics TSV **and** that report. Globals globbed. Every metric is declared once in the `METRICS` registry: add there, never ad hoc. **Registry,
  computations (`compute_recording`) and figures live in `tools/macrostructure_lib.py`** (shared with 5bis and
  tool 0): edit the library, not the notebook.
- **Participant selection (`5bis_exclude_sleep_macrostructure_voila`)**: reads only tool 5's `global_sleep_metrics.tsv`,
  writes a decision record (`participant_selection.tsv`) beside it **and the registry**: Validate replaces all
  `5bis_criteria` rows, Section 3 saves `5bis_manual` exclusions / forced inclusions at once. Tool 5 stays
  decision-free. `METRICS` / `PROVENANCE_KEYS` / `REFERENCE_RANGES` are **imported from
  `macrostructure_lib`** (no copy any more). The unicorn GIF on Validate is deliberate (`SHOW_UNICORN`). → SPEC §5bis.
- **Preprocessing (`7_preprocessing`)**: `METHOD_ORDER` is the single source of truth so optional
  additions (event rejection, notch, resample, configurable 1/f fit range) keep event/feature-free runs
  **byte-compatible**. Writes the `{file_id}_preprocessing_params.json` sidecar (thresholds actually used
  + `1f_fit_range_hz` + `methods_run`), read back by tool 8. Notch (`cb_notch`, MNE default FIR method,
  50 Hz) now **defaults ON** (a power-line notch is the norm). Untick it to reproduce the byte-identical no-notch
  output, whose `methods_run` entry keeps tool 8 consistent. Resampling (also in tool 6, `cb_resample`) and
  the 1/f fit range (default 2–45 Hz) stay optional and **off/neutral by default**. **PSD smoothing before
  the 1/f fit** (`cb_ssmatch` + optional `cb_ss_median`, two-stage median→LOWESS on the linear Welch PSD,
  oscip parity) is built in and **defaults ON** (the one *not* byte-neutral default: untick it to reproduce the
  pre-smoothing output, and reprocess to homogenise), recorded in the additive `psd_smoothing` sidecar block and
  **honoured by tool 8** when it recomputes PSDs (`smooth_psd_median`/`smooth_psd_lowess` live in `preprocessing_lib`,
  which `qc_rejected_epochs_lib.py` imports. 8bis is untouched since it never recomputes a PSD). In the 1/f box the
  **fit parameters** (fit range + smoothing) are grouped one indent shallower than the **thresholds**, and all
  methods' thresholds share that deeper indent so they stay aligned (Variant A, layout-only). `compute_rejection_masks`
  reads the signal **one channel at a
  time** from `epochs` (+ `del raw` after epoching) to bound memory on dense montages. The formulas are unchanged, so
  every output is **byte-identical** to the former full-array version, and the code is format-agnostic. Keep the
  formulas in sync with tool 8's `qc_rejected_epochs_lib.py`.
  **Tool 7's computation = `tools/preprocessing_lib.py`** (shared with tool 0's step 6):
  edit the library, never the notebook. Its fatal steps raise `StepFailed(reason, message)` (the former
  `preprocessing_failed.tsv` reasons). The reading (through `recording_lib`), the `[H]` companion and the saves stay in
  the notebook. → SPEC §7 *Shared library*.
  **Configurable epoch length** (`dd_epoch_len`, divisors of 30 ≥ 5 s, **default 30 = classic**): the 30 s
  hypnogram is validated/trimmed at 30 s then **expanded** (`np.repeat(expert_hypno, 30 // epoch_sec)`) so each
  sub-epoch inherits its parent stage. `make_fixed_length_epochs(duration=epoch_sec)`, event mask + context
  companion + Welch window (`min(4, epoch_sec)·sf`) all take `epoch_sec`, sidecar gains `epoch_length_s`
  (30 when absent). Event flagging stays onset-only with an **amber warning** when ≠ 30 s. Thread `epoch_sec`
  consistently across tool 7 → context companion → sidecar → tools 8/8bis/`qc_rejected_epochs_lib`. → SPEC §7
  *Epoching (configurable epoch length)*.
  **Output location**: tool 7 writes its `.fif`/sidecar/context under **`derivatives/preproc_epo/<subtree>/`**
  (+ the suffix of a later run; sibling of tool 8's `rejection_manual/` and 8bis's `rejection_auto/`), and deletes stale
  same-id copies at the old `derivatives/<subtree>/` location on reprocess (first run only). A former `derivatives/raw_epo/` is renamed once
  at Run (the former `reports_preprocessing/` is not migrated): the remaining `'raw_epo'` strings in tool 7 are
  that migration, keep them. → SPEC §7 *Migration notes*.
  **A BrainVision online reference left flat** (tool 2 declares no reference: `recording_lib.flat_online_reference`) is
  left out of the montage, never read nor flagged (tools 7 and 0); with a declared reference it is kept, re-referenced.
  **Deselected channels are kept as `bads`** (→ SPEC §7): in the `.fif` and the sidecar (`bad_channels`),
  out of the average reference and of the flagging (dropped right after epoching, put back at save), but
  **re-referenced by hand** (MNE leaves bads in their original reference). Every tool-7 table stays
  byte-identical. **A reference declared in tool 2 that is unticked or missing = the participant fails**
  (`preprocessing_lib.reference_problem`, tools 7 and 0; until 2026-12-15 no reference was applied, silently).
- **Context-channels companion (`7_preprocessing` block `[H]`, → tool 8)**: when the participant's
  `sub_config` carries a tool-2 `context_channels` block, tool 7 reads **only** those declared EOG/EMG/ECG
  channels from the raw EDF, renames them to role labels (`EOG-L`/`EOG-R`/`hEOG`/`vEOG`/`EMG`/`ECG`), sets MNE channel
  types, applies the same optional resample, **display-filters per role** (EOG band-pass 0.3–35 Hz, EMG
  high-pass 10 Hz, ECG band-pass 0.5–40 Hz: it is a display companion, so filtering in place is fine and
  makes the tool-8 epoch montage readable), epochs them **identically to the EEG** (`make_fixed_length_epochs`
  duration=30 from t=0: same epoch count regardless of sfreq, hence 1:1 index alignment), and saves
  `{file_id}_context-epo.fif`. **Optional + non-fatal**: no `context_channels` → no companion written, all
  other outputs byte-identical. Since 2026-11-12 the block calls `edf_io_lib.read_context_raw` (the same lines, any
  format; given `sub_config`, an EOG recorded against a BrainVision online reference gets tool 2's reference): edit it
  there.
- **Manually reject flagged epochs (`8_reject_manually*`)**: reads tool-7 `{file_id}_all-epo.fif`
  (+ optional params JSON), **never reloads the raw EDF**, **never modifies tool-7 outputs**. **Section 1 =
  the study folder; the run of tool 7 is found from it** (like 8bis, the reports folder paired by name is optional here).
  `find_participants` runs on the chosen epochs folder so versioned tool-7 runs stay
  apart on the participant dropdown. `data_root` = the selected study folder, else the `derivatives/`
  ancestor's parent. An **"already processed" badge** (`_epoch_decision.tsv` **and** a review/decision TSV on
  disk) is informative only: it blocks nothing. The **Exclude this participant** button writes `8_manual`.
  **The decision is RECOMPOSED, not read**: Section 1 checkboxes (methods / event types, all on by
  default) feed `recompute_reject`, which rebuilds `base_reject` + `reject_method` the way 8bis's
  `build_pair_matrix` does: all ticked ⇒ **identical to tool 7's `reject_flag`** (keep it that way). **The
  decision covers every epoch** (`in_scope` always True): the stage checkboxes are only the review **focus**
  (`S['focus']`: navigator, Section 2, channel-badness reference, `fit_mask=focus`; `do_1f=False` when no 1/f
  method is ticked), and a focus-only Apply keeps the manual overrides. → SPEC §8 *Rejection redefinition*.
  Per-channel attribution is **recomputed** with tool-7 formulas + persisted thresholds. Section 4 also
  writes an **8bis-style decision record** (`_manualreject_decision.tsv` → `_manualreject_report.html` →
  `global_manualreject_summary.tsv` **rebuilt by globbing the per-file TSVs**, data written before the report). Analysis + plotting live in a **shared module
  `qc_rejected_epochs_lib.py`**: a deliberate exception to the "duplicate helpers" rule. The copied bits
  (`METHOD_ORDER`, palette, custom-stage helpers, Welch-PSD, 1/f fit) must stay in sync with tool 7; the PSD
  smoothing `smooth_psd_median`/`smooth_psd_lowess` is imported from `preprocessing_lib` (no copy any more), and
  `DEFAULT_THRESHOLDS` (fallback without a sidecar) must equal tool 7's widget defaults. `compute_psds(…, smoothing=info['psd_smoothing'])` re-applies the
  tool-7 smoothing so the recomputed plots/attribution match the flags (`smoothing=None` → byte-identical).
  **Epoch identity**: the UI shows `Epoch 123 (#124) — 01:01:30 — 23:23:54`. Compumedics numbers from 1 at
  the recording start and tool 7 epochs from t=0 with no crop, so `#N = index + 1` (editable offset). The
  clock comes from the `.fif`'s `meas_date` (**no raw reload**). `epoch_idx` **stays the 0-based MNE index**
  everywhere: it is the join key with tools 7/8bis/9. **Review tracking**: `visited` feeds a status banner
  (loud when the decision was *changed*), a `reviewed n/N` HTML strip and the Section-4 strip
  (`plot_review_strip(..., visited=)`, `None` ⇒ byte-identical), persisted as the additive `seen` column +
  `n_seen`/`pct_seen` and re-read at load. The navigator's **`Show`** (`flagged` default = classic list /
  `kept` / `all`, within the focus stages) is the only UI path to `manual_added`. Lists come from
  `base_reject`, never the final decision. **Sections 2–4 are cleared on every load / Apply selection**
  (`_RESET_HOOKS`) behind an unsaved-changes guard: a stale list would toggle the wrong participant's epochs.
  Section 3 order: navigator right above the plots, decision right under them, display settings last
  (detail panel height `DETAIL_FIG_HEIGHT_IN`). An **optional "Show EOG/EMG context" toggle** (**default ON**, a no-op when tool 7 wrote no companion) stacks the EOG-L/EOG-R/EMG traces under the
  per-epoch montage, loaded on demand from the `{file_id}_context-epo.fif` companion (`load_context_epochs`,
  aligned by epoch index): still no raw-EDF reload. Absent companion → toggle is a no-op. The navigator
  header names the **event type(s)** that flagged the epoch, read from the `.fif` `evt_<type>` metadata
  columns (no reports-folder access, present only when tool-7 event flagging ran). **Data/reports
  split** (both folders precomputed at load: `S['out_folder']` / `S['reports_folder']`): decision tables →
  **`derivatives/rejection_manual/<subtree>/`**. Reviewed TSVs + `qc2b_report.html` → **`reports_rejection_manual/`**
  (`deriv_root.parent/…`, beside `reports_preproc/`).
- **Automatic epoch rejection (`8bis_reject_automatically_voila`)**: **flagging → rejection** decision tool
  (naming scheme: 7 flag → 8 manual → 8bis auto, where 8 and 8bis are alternatives). Voila app. It reads only
  format-agnostic `.fif` + `{file_id}_epoch_channel_rejection.tsv`. **Channel-first then epoch**
  (`auto_reject_decision`): drop a channel flagged in
  > `channel_pct` of in-scope epochs, then reject an in-scope epoch flagged in > `epoch_pct` of the *remaining
  good* channels (both default 20 %, editable). The stage checkboxes are **reference stages** (channel
  badness + participant exclusion); the epoch rule then decides **every** epoch (`in_scope` always True,
  `_ref` columns keep the reference-stage counts). Reads tool-7
  outputs **read-only**. **Section 2 selectable flagging methods + event sub-selection**: `build_pair_matrix`
  recomposes the (epoch×channel) matrix from the ticked `flag_<method>` columns (all on = the stored
  `reject_any`, byte-identical default). Ticking `event` reveals per-canonical-type rows (checkbox +
  `exclude if > N events` threshold + a mean/median-per-file hint) fed by the tool-7 `_event_epoch_flags.tsv`
  (per-type epoch flags, absent → fall back to `flag_event`) and `_event_counts.tsv` (raw counts). A ticked
  type over its threshold **excludes the whole participant** (registry `8bis_auto`, like all-channels-dropped /
  all-epochs-rejected; a re-run replaces these rows). Provenance columns
  `methods_used`/`event_types_used`/`excluded`/`exclude_reason`. Run tally gains `excluded`. **The decision rule, its
  tables and figures = `tools/autoreject_lib.py`** (shared with tool 0's step 7): edit the library, never the notebook. → SPEC §8bis *Shared library*. **Section 1 = the study folder, the run of tool 7 found from it (preprocessed-epochs + reports paired by name, a menu with several runs) + a Scan button**:
  *not* one root scanned recursively, so
  renamed/versioned tool-7 runs (`preproc_epo_v2`, `reports_preproc_v2`) stay apart. **Data/reports split**:
  `_epoch_decision.tsv` + `_channel_decision.tsv` → **`rejection_auto/`** (`raw_root.parent/…`, beside the raw
  folder; 8bis no longer reads the `.fif`). `_autoreject_decision.tsv` (durable record + global-summary source, written **before**
  the report) + `_autoreject_report.html` + the global summary/report → **`reports_rejection_auto/`**
  (`reports_root.parent/…`, beside the reports folder). No interpolation (channels are dropped, interpolation is deferred). Skip gate
  = `_epoch_decision.tsv` **and** decision TSV present. Global summary rebuilt by globbing the per-file decision TSVs.
  All-channels-/all-epochs-rejected → still get tables + row + report (100 % in the summary). See SPEC §8bis.

- **Spectral features (`9_spectral_features_voila`)**: first **feature tool**: it reads tool 7's `_all-epo.fif`
  + a tool 8/8bis decision folder (the most recent pre-chosen from the study folder, `none` in its menu), never the raw, and computes **every** epoch and channel (aggregates over the
  kept epochs). It saves `_psd_epoch.npz` so **Re-aggregate only** rebuilds everything after a decision change
  without PSD / fit; `finish_participant` is shared by both paths. Night thirds span the whole night. Tool 7's params sidecar is **provenance only** (auto-located, absence
  non-fatal). Three invariants: the **PSD smoothing feeds the specparam fit only** (band powers always use
  the raw PSD). **Band integrals are rectangular sums** (`Σ PSD × df`, so tiling bands give relative powers
  summing to 1). And the **peak model follows specparam's defaults** (`[0.5, 12]`, `min_peak_height 0.1`),
  *not* tool 7's wider `[0.5, 20]` / `0.3`: this divergence is **deliberate, do not align them** (tool 7
  uses the fit as an artefact detector, tool 9 as a decomposition. Aligning them moves 9–12 % of tool 7's
  (epoch × channel) 1/f flags and forces a full reprocess). Tool 9 is **not** part of tool 7's three-copy
  `SpectralModel` sync constraint. Outputs split data → `derivatives/features_spectral/`, reports
  → `reports_features_spectral/`. Database tables are globbed from disk and **padded to the channel union**
  (database figures: `figure_rows` = not excluded, not dropped). **Its computation, figures and report pieces =
  `tools/spectral_lib.py`** (shared with tool 0's step 8): edit the library, never the notebook. → SPEC §9.
- **Any tool computing a PSD**: work in **µV²/Hz** and guard logs with `np.where(psd > 0, psd, np.nan)`,
  and **never** with `psd + 1e-10` on a V²/Hz array (that is a 100 µV²/Hz floor, above most of the sleep spectrum).
  With **multitaper**, pass `normalization='full'`: MNE's `'length'` default is not a density (off by
  `sfreq`, so recordings at different rates stop being comparable). → SPEC *Cross-cutting → PSD units and
  log guards*.
- **Slow-wave lab (`lab_slowwave_detectors_voila`)**: outside the chain, compares slow-wave detectors on simulated
  datasets with a ground truth, then on a study's participants (section 6). Computation in `slowwave_sim_lib`
  (generator), `slowwave_lib` (detectors, rules, catalogue: meant for the chain tool), `slowwave_compare_lib` (scoring,
  figures), `slowwave_real_lib` (real recordings: raw signal high-passed at 0.1 Hz, own reference when two mastoids, a
  channel at a time, 8/8bis decisions flagged): edit the libraries, never the notebook. `slowwave_lib.detection_signal`
  copies the detectors' filters (the trace's last row): change both, `tests/test_slowwave_real_lib.py` checks them.
  **A dataset regenerates identically from its JSON**: a generator change is gated by a setting whose
  absence means the former behaviour, the former version fingerprinted before (`tests/test_slowwave_sim_lib.py`).
  → SPEC *Tool descriptions → Lab*.

**Recording formats and launch** (→ SPEC *Recording formats*)
- **No twin per format** (the Curry twins, their generators and `tools_curry/` were removed on 2026-11-18, phase 6 of
  `tools/plan_brainvision.md`): one notebook per tool reads EDF, BrainVision and Curry through `tools/recording_lib.py`.
  A format-specific need goes into the reader (`brainvision_lib`, `curry_lib`), never into a copy of a tool.
- **Tool 6's computation = `tools/quality_lib.py`** (shared with tool 0's step 5): edit the library, never the
  notebook. → SPEC §6.
- **Launch = `voila` from `tools/` (the list of the tools) or `voila tools/<app>.ipynb` from `SomnoLens/`, and
  shared-module imports must be cwd-independent**: Voila runs every page's kernel in `tools/`, the tests run it from
  `SomnoLens/` (see SPEC *How to run*), so each page probes `cwd`, `cwd/tools` and `dirname(cwd)/tools`, never the old
  `os.path.dirname(os.path.abspath('__file__'))` (= cwd only, breaks from the repo root).

## Working agreements

- **Developer background**: sleep research engineer, PSG/EEG expert, limited software-engineering experience.
  Prioritize readability and correctness over abstraction or cleverness.
- **No unnecessary abstraction**: explicit, readable functions, three clear lines beat a clever one-liner.
  No new helpers/classes unless the complexity clearly justifies it.
- **Comments**: only where the EEG/PSG domain logic isn't obvious to a non-sleep-researcher (e.g. why a
  500 µV threshold flags clipping, or why stage 4 is remapped to N3).
- **Proactive error handling**: add `try/except` in every new feature/notebook. Fatal step (file I/O,
  epoching) → add to a `failed` list and `continue`. Non-fatal step (re-referencing, report) → `⚠` warning
  and continue. In Voila, wrap every button callback and per-item loop so one failure never crashes the run
  or freezes the UI. Always surface errors via a widget or `print()`.
- **Skip + cumulative-merge**: every per-participant processing tool has a "Skip already processed" checkbox
  (on by default), an "N / M already done" info line, and merge/replace output semantics (cumulative per-row
  files merged on the item id, aggregated summaries regenerated from all per-item files). **Interruption-safe**:
  skip an item only when **both** its report **and** its durable per-item data are on disk (mismatch → ⚠ warn +
  reprocess). Write per-item data **before** the report. Rebuild every cumulative/aggregated table by **globbing
  the per-item files on disk**, never from an in-memory `attempted_ids` merge. See *Cross-cutting procedures* in
  SPEC.md. Reference impls: tools 6 & 7.
- **Normalize path comparisons**: wrap **both** sides of any path/stem/filename string comparison
  (`==`, `in`, `.isin()`, set/dict membership) in `os.path.normcase(...)` **at the comparison only** (keep
  the stored/displayed value original). Prevents skip checks silently failing on `C:`/`c:` and `/`/`\`.
- **Language**: all user-facing strings in notebooks and all of SPEC.md must be in English.
- **Tests** (`tests/`, pytest, → SPEC *How to run → Tests*): the notebooks are driven headlessly through
  their widgets on two datasets. **synthetic** (generated, golden versioned) and **real** (tools/test_data, a
  real participant's PSG: **never versioned**, `tests/golden/real/` git-ignored). Three levels: **quick**
  (`-m quick`), **standard** (`-m "not full"`), **full** (everything). **At each implementation, propose a level
  with a recommendation before running**, and select the tools concerned with the `toolN` markers (modified tool
  + downstream + users of a modified shared module). The chain is reused and rerun from the first changed tool
  (`tests/chaincache.py`): a writing test works on a **copy**, never on the chain's folders. Regenerate a golden
  (`tests/make_golden.py`) **only on trusted code, before** a change, and list an intended output change in
  `INTENDED_CHANGES` with its own dedicated test. Beyond that, validate on real EDF files; no new test framework.

## Operational notes (this machine)

- **OS**: Windows 10 + Conda, PowerShell default. Use forward slashes in Python path strings (MNE/pathlib
  handle them on Windows).
- **Running Python**: `conda` is **not** on PATH. miniforge3 is at `$env:LOCALAPPDATA\miniforge3`. Always use
  the explicit interpreter, not `conda run`, `conda activate`, or bare `python`:
  ```powershell
  & "$env:LOCALAPPDATA\miniforge3\envs\somnolens\python.exe" tools/my_script.py
  ```
  Here `somnolens` is made from `environment-dev.yml` (the tests need it). numpy runs on OpenBLAS and torch comes
  from PyPI: MKL 2026 crashes numpy on Windows (SPEC *Conda environment → Windows gotchas*).
- **Editing large notebooks**: `Read`/`Edit`/`NotebookEdit` are blocked or size-capped on big `.ipynb`
  files: use the **rename-to-`.txt`** method (and the JSON-surgery fallback) in SPEC.md →
  *Repository structure → Editing the larger notebooks*.

## Process for new tasks

- **Read SPEC.md first**, then **ask clarifying questions** (inputs/outputs, edge cases, UI layout, backward
  compatibility, interaction with existing tools, output file names) before planning: resolve ambiguities
  first.
- **Plan-first**: draft the plan with the most capable available model, write it to a temporary
  `tools/plan_<task>.md` for the user to read/annotate, and start implementing **only** after explicit
  confirmation. **Stage the plan with `git add` as soon as it is written** (the user commits it, then its later
  versions), so it stays in the git history. Delete the plan file when the task is done and confirmed (staged
  as its own deletion commit): it can always be recovered from the history.
- **Keep docs in sync (details go to SPEC.md, not CLAUDE.md)**: add any directly-imported package to the
  **three environment files** with the same pin (`environment.yml` light ⊂ `environment-full.yml` ⊂
  `environment-dev.yml`; an autoscoring package to full + dev only), conda-forge if available, else pip:
  `tests/test_environment_files.py` checks it. Versions are pinned and refreshed only between two studies (SPEC
  *Conda environment*). Put the *details* of any design decision (offsets,
  thresholds, widget names, defaults, output files) in **SPEC.md** (the *Cross-cutting procedures* section
  or the relevant tool section) and **propose** those SPEC edits for confirmation. Only update **CLAUDE.md**
  when a *cross-cutting rule* or a *sync constraint* changes, and then only as a short reminder + pointer to
  SPEC (keep CLAUDE.md short).
