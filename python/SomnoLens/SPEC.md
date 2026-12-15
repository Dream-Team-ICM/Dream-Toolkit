# Dream-Toolkit (SomnoLens) Project Specification

## Project overview

**SomnoLens** is a research toolkit for sleep scientists to **inspect, harmonize, preprocess and extract measures from EEG/PSG databases**, recorded in EDF, BrainVision or Curry 9 (see *Recording formats*), without requiring programming expertise: header inspection and anonymization, channel / hypnogram / event harmonization, automatic sleep scoring, sleep macrostructure, signal-quality overview, near-identical channels, preprocessing with epoch flagging and rejection, spectral features. A lab page, outside the chain, compares slow-wave detection methods on simulated recordings (*Tool descriptions → Lab*). The target users are sleep researchers who work with polysomnography (PSG) data and need to perform quality control, preprocessing and feature extraction across multi-subject, multi-session datasets. The user-facing presentation (installation, quick start) is `README.md`.

**Name**: SomnoLens since 2026-10-29, formerly `Inspect_EDF` (the name of its first tool; the tool-1 files `1_inspect_edf_*` keep it). The conda environment was renamed `inspect_edf` → `somnolens` at the same time. Always write "SomnoLens" next to "EEG" or "sleep": "somnolens" is a common word (sleepiness in Danish, Swedish, Norwegian). Reports written before the rename keep the former absolute paths.

Each tool is delivered as (see *Cross-cutting → Single delivery*):
- **a Voila notebook** (`tools/*_voila.ipynb`, launched with `voila`): hides all code and exposes a clean interactive GUI for non-programmers. The only maintained version of each tool
- **optionally a Python script** (`.py`): batch processing on full datasets (tools 1 and 8)

The former code-visible Jupyter versions of tools 0–4 are archived, frozen, in `tools/jupyter_notebook/`.

## Repository structure

```
SomnoLens/
├── README.md                    # User-facing presentation: tools, installation, quick start (start here)
├── environment.yml              # Conda environment somnolens, light: every tool, YASA alone in tool 3bis
├── environment-full.yml         # light + GSSC and SleepFM (tool 3bis)
├── environment-dev.yml          # full + pytest, notebook (developers, the test suite)
├── CLAUDE.md                    # Development rules and design decisions
├── SPEC.md                      # This file: project specification
├── TESTS.md                     # What the test suite checks, in plain words (for researchers)
├── pytest.ini                   # pytest settings: test folder, markers (quick / full levels, toolN)
├── tutorials/                   # Word guides: 1 install Python, 2 create the EEG montage in Profusion,
│                                # 3 export EDF with that montage, 3bis export EDF by hand (not recommended)
├── tools/
│   ├── 0_live_explore_1file_voila.ipynb         # One participant through the whole pipeline (Voila GUI, being rebuilt)
│   ├── edf_io_lib.py                            # Shared EDF reading (header, channel types, hypnogram, events, context) + custom stages: tools 0, 1, 1bis, 3 and the libraries
│   ├── brainvision_lib.py                       # BrainVision reading (.vhdr + .vmrk + .eeg), in the shape of the EDF header: every tool that reads a recording (tools/plan_brainvision.md)
│   ├── curry_lib.py                             # Curry 9 reading (.cdt + .cdt.dpo), in the shape of the EDF header (formerly tools_curry/curry_header.py + curry_io.py)
│   ├── recording_lib.py                         # One way to read a recording, EDF, BrainVision or Curry: header, channel table, start, acquisition, signal, online reference, EOG reference: tools 0-7 and the libraries (edf_io_lib imports it at call time)
│   ├── channel_check_lib.py                     # Checks of the channels given to a tool (noisy / dead electrode, mastoid, EOG; ECG and chin EMG amplitude; near-identical channels): warnings only, tools 0, 3bis, 6 (comparison columns), 6bis, 7 (log)
│   ├── identical_channels_lib.py                # Page 6bis: a recording read once, its distances kept (.npz), the thresholds applied, tables, figures, reports, study summary
│   ├── study_files_lib.py                       # Names registry (config_param/file_names.json), choice of the companion suffixes, where each input is found: tools 0, 2, 3, 3bis, 4, 5, 5bis, 6, 7 (no EDF reading)
│   ├── autoscoring_lib.py                       # Tool 3bis step 1 (GSSC, YASA, SleepFM scoring + figures), shared with tool 0
│   ├── sleepfm_lib.py                           # SleepFM-Clinical for tool 3bis: model download/locate, montage, inference
│   ├── autoscoring_compare_lib.py               # Tool 3bis step 2: comparison of the models (Score_EDF's computation)
│   ├── macrostructure_lib.py                    # Tool 5's metric registry, computations + figures, shared with 5bis and 0
│   ├── quality_lib.py                           # Tool 6's signal-quality metrics, computation + figures, shared with 0
│   ├── preprocessing_lib.py                     # Tool 7's preprocessing, flagging, tables + figures, shared with 0 (+ 8 via qc lib)
│   ├── autoreject_lib.py                        # Tool 8bis's decision rule, tables + figures, shared with 0
│   ├── spectral_lib.py                          # Tool 9's spectral features, tables, figures + report pieces, shared with 0
│   ├── slowwave_sim_lib.py                      # Slow-wave lab: simulated datasets with a known ground truth (generator, scenarios)
│   ├── slowwave_lib.py                          # Slow-wave lab: re-referencing, detectors, selection rules, catalogue of methods
│   ├── slowwave_compare_lib.py                  # Slow-wave lab: scoring against the truth, metrics, figures, report
│   ├── slowwave_real_lib.py                     # Slow-wave lab: the methods on real recordings, agreement, figures
│   ├── 1_inspect_edf_voila.ipynb                # EDF parameter inspector (Voila GUI)
│   ├── 1_inspect_edf_perdataset.py              # Batch EDF inspection per dataset
│   ├── 1_inspect_edf_perparticipant.py          # Batch EDF inspection per participant
│   ├── 1bis_anonymize_edf_voila.ipynb              # EDF header anonymizer (Voila GUI)
│   ├── 2_select&remap_channels_edf_voila.ipynb  # Channel selection & harmonization (Voila)
│   ├── check_hypno_config.py                  # Hypnogram validation (legacy script)
│   ├── 3_remap_hypno_voila.ipynb                # Hypnogram label remapping (Voila GUI)
│   ├── 3bis_autoscoring_voila.ipynb        # Automatic sleep scoring (GSSC, YASA, SleepFM) + comparison of the models with the expert (Voila GUI)
│   ├── 4_remap_events_edf_voila.ipynb           # Event label harmonization (Voila GUI)
│   ├── 5_compute_sleep_macrostructure_voila.ipynb   # Sleep macrostructure metrics: TIB/SOL/TST/WASO/SE, latencies, AHI, PLM, ODI, T90 (Voila GUI)
│   ├── 5bis_exclude_sleep_macrostructure_voila.ipynb # Participant selection on macrostructure criteria, live distributions (Voila GUI)
│   ├── 6_quality_overview_voila.ipynb           # Quality overview (Voila GUI)
│   ├── 6bis_identical_channels_voila.ipynb      # Near-identical channels: electrode bridges, shorts, an electrode picking up another site (Voila GUI)
│   ├── 7_preprocessing_voila.ipynb             # Preprocessing + epoch rejection, incl. optional PSD smoothing before the 1/f fit (Voila GUI)
│   ├── 8_reject_manually_voila.ipynb           # Manually reject flagged epochs, Phase 2b (Voila GUI)
│   ├── 8_reject_manually_batch.py              # Manually reject flagged epochs, database-level batch report
│   ├── qc_rejected_epochs_lib.py                # Shared analysis/plotting for tool 8 (notebook + batch)
│   ├── participant_selection_lib.py             # Shared exclusion registry + participant selector (tools 5-9)
│   ├── ui_lib.py                                # The look of every Voila page: headers, colours, buttons, widths, progress bars
│   ├── voila.py                                 # Settings file of the Voila server, read when `voila` is launched from tools/; SomnoLens/voila.py refers to it (see "How to run")
│   ├── 8bis_reject_automatically_voila.ipynb   # Automatic epoch rejection (channel-first then epoch, Voila GUI)
│   ├── 9_spectral_features_voila.ipynb        # Spectral features: band power + aperiodic fit (Voila GUI)
│   ├── lab_slowwave_detectors_voila.ipynb     # Lab, outside the chain: slow-wave detectors compared on simulated signals
│   ├── generate_test_data.py                  # Inject controlled defects into a clean EDF (test fixtures; its
│   │                                          # injectors are reused by tests/synthetic.py)
│   ├── test_data/                             # Real EDF fixtures + generated defective files + manifest (local
│   │                                          # only: derived from a real PSG, never versioned)
│   ├── test_data/test_spectral/               # Former tool-9 fixture (clean_epo_auto, pre-decision-table layout)
│   ├── images/                                # Reference images for quality checks + tool 5bis's unicorn_wink.gif
│   ├── jupyter_notebook/                      # Archived code-visible Jupyter versions of tools 0, 1, 1bis, 2, 3, 4
│   │                                          # (frozen since 2026-10-08, not maintained, see "Single delivery")
│   └── old/                                   # Versioned development notebooks (archive), incl.
│                                              # 9_SpectralPower_&_AperiodicFit_PSG.py (tool 9's raw-EDF ancestor)
tests/                                         # pytest suite: the Voila notebooks driven headlessly (see "Tests")
├── nbdriver.py                                # runs a notebook in a real kernel, sets widgets, clicks buttons
├── minidb.py / synthetic.py                   # the two test databases (real local copy / generated from seeds)
├── pipeline.py                                # the chain 5 -> 5bis -> 6 -> 7 -> 8bis -> 8 -> 9, tool by tool
├── chaincache.py                              # chain reuse: rerun only from the first changed tool
├── snapshot.py / make_golden.py               # snapshot of the outputs, comparison to the golden one
├── outside_chain.py / refactor_check.py       # scripts: what the chain does not run + before / after
│                                              # comparison of a code move into a library
├── score_edf_equivalence.py                   # script: tool 3bis against python/Score_EDF (run by hand)
├── slowwave_calibration.py                    # script: the lab's generator against real nights (run by hand)
├── test_*.py                                  # golden, known answers, tools 1/3/4, variants, invariants, notebooks execute,
│                                              # the environment files
└── golden/synthetic/ (versioned), golden/real/ (git-ignored: real participant data)
```

**Sibling directory** `../Check_EDF/` contains exploratory notebooks used during development (not production tools).

### Editing the larger notebooks (agent procedure)

`Read` ignores `offset`/`limit` on `.ipynb` and fails once total size passes ~25 k tokens. `Edit` is
blocked on the `.ipynb` extension and `NotebookEdit` needs a prior whole-file `Read`. So for the large
notebooks, rename around the extension blocks (**rename-to-`.txt`** method):

1. `mv "<nb>.ipynb" "<nb>.ipynb.txt"` (Bash tool).
2. Edit the **raw notebook JSON** with Grep / Read (`offset`/`limit`) / Edit: each source line is a
   `"…\n",` array element. Preserve escaping (`\"`, `\\`, `\n`) and array commas (the last element of a
   `source` array has no trailing comma).
3. Validate:
   `& "$env:LOCALAPPDATA\miniforge3\envs\somnolens\python.exe" -c "import json; json.load(open(r'<nb>.ipynb.txt', encoding='utf-8'))"`.
4. `mv "<nb>.ipynb.txt" "<nb>.ipynb"`: keep the whole rename in one task so the git diff stays byte-exact.

- **Small notebooks** (`1bis_anonymize_edf*`, `4_remap_events_edf*`): normal `Read` + `NotebookEdit`, no
  rename needed.
- **JSON-surgery fallback** (many repetitive / escaping-heavy edits): a one-shot Python script that
  `json.load`s, string-replaces inside the parsed cell `source` (assert each pattern matches exactly once),
  and `json.dump`s back with `indent=1, ensure_ascii=False` + trailing newline. **Preserve the original
  type of `cell["source"]`**: a single string must stay a single string (assigning a list back
  re-serializes one physical line into ~1500, exploding the diff). If you must write a list, split with
  `splitlines(keepends=True)` (never `split("\n")`) and re-`compile()` the joined source as a syntax gate.
  An open IDE may re-serialize the notebook between calls: re-read before each pass. Prefer rename-to-`.txt`
  when diff minimality matters.
- **Pitfalls of the scripted patches** (met during the display harmonization, 2026-11-02):
  - A Bash heredoc collapses `\\` to `\`: write a patch script that holds backslashes or `\n` escapes with the
    file-writing tool, not through a heredoc.
  - The file-writing tool strips the spaces at the end of a physical line: a pattern that matches a notebook line
    ending with spaces (several lines of tools 1 and 2 do) must be a one-line string with an explicit `\n`.
  - `rm -rf "$VAR/…"` is refused by a safety check (an empty variable would target the root): delete temporary
    folders by their literal absolute path.
  - Never edit `tools/*.ipynb` or a library while a pytest run is going: the suite executes the notebooks, and
    `tests/chaincache.py` fingerprints them to decide which tools of the chain to rerun.

## Conda environment

Three files, one environment name, `somnolens` (since 2026-11-20, `tools/plan_bandpass_and_envs.md` in the git history):
- **`environment.yml`, light** (1.3 GB): every tool. Tool 3bis scores with YASA alone: GSSC and SleepFM are greyed out,
  their message points to the full installation.
- **`environment-full.yml`, full** (2 GB): light + GSSC and SleepFM for tool 3bis (torch, gssc, h5py, einops, loguru,
  pyyaml, importlib_resources).
- **`environment-dev.yml`, developers**: full + `pytest` (the test suite runs in it) and `notebook` (the archived
  code-visible notebooks). The former single environment weighed 4.6 GB (`mne` metapackage with its 3D / Qt stack,
  Spyder, conda's torch with MKL).

**Why two user installations** (discussed on 2026-11-23, the split kept for now): not the size, since 0.7 GB more
changes nothing on today's computers. The reasons:
- **The light one is the fallback when torch does not install.** torch is the fragile dependency on Windows: every
  environment problem so far came from it (the retired `pytorch` channel, libtorch's DLLs that stopped loading, the
  rename that broke it, MKL 2026 with llvm-openmp, *Windows gotchas* below). In a single environment, a torch
  failure would stop every user, even those who never score automatically. With the split, only the full
  installation is affected: a user whose full install fails installs the light one and has every tool, tool 3bis
  with YASA.
- **GSSC (AGPL-3.0) stays an optional install** until the licence is decided (*Distribution and licensing*). Not a
  full protection: `autoscoring_lib.gssc_combination_logits` reproduces its loop whatever the installation.

The cost is a choice for the user (and GSSC / SleepFM greyed out for whoever took the light one without knowing);
keeping the three files in step costs nothing (`test_environment_files.py`). Considered and not done for now: the
full installation as the default of the README and the tutorial (the light one documented as the fallback), or a
single user file (full) + the dev one.

From the SomnoLens folder (on ICM's network, `CONDA_SSL_VERIFY=truststore` for the command):
```powershell
conda env create -n somnolens -f environment.yml        # light
conda env create -n somnolens -f environment-full.yml   # full
conda env update -n somnolens -f environment-full.yml   # a light environment becomes full
```
Replace an environment by removing it and creating it again: a clone or a rename breaks torch and the pip launchers.

conda has no include: each file repeats the list of the one below it. **`tests/test_environment_files.py`** (quick)
checks that light ⊂ full ⊂ dev with the same pins, that every pin is set, and that every third-party import of the
tools (Voila pages, `*_lib.py`, batch scripts) is declared: in the light file, except the autoscoring packages, which
belong to the full file and never to the light one. A tool that imports a new package adds it to the three files (to
the full and dev files only for the autoscoring).

**Versions: pinned, refreshed deliberately** (user decision, 2026-10-29). Each pin is `x.y.*` (the pip ones `==`),
refreshed one or two times a year or when a need arises, a few weeks after a release (not the day it comes out),
between two studies (a study is processed from start to end with one version), each refresh validated by the full
test suite and noted here. Not "always the latest" (results can change silently, as antropy 0.2 moves YASA's stages,
and one update drags others along), nor frozen for good (old versions vanish from the channels, as the `pytorch` one
did, and a late jump of several versions costs more than following them). **Refresh of 2026-11-20**: python 3.14,
numpy 2.5, pandas 2.3 (pandas 3: its own task), scipy 1.18, mne-base 1.13, matplotlib-base 3.11, YASA 0.8, statsmodels
0.15, scikit-learn 1.9, torch 2.14. Measured against the former environment: no flag, decision, exclusion or
macrostructure metric changes, on the synthetic and on the real nights; a float noise in tool 9 (up to 2e-7 dB) and on
the flat end of the real nights (rounding noise, every epoch rejected; left out of the comparison with the median channel
since 2026-11-24, §6 *Epochs without signal*); tool 3bis's stages identical (night 100: YASA 0.8.1 = 0.6.5, GSSC and SleepFM the same
941 stages); the images redrawn. Code adapted: YASA 0.8 (§3bis), `np.trapz` → `np.trapezoid` (numpy 2.5),
`boxplot(tick_labels=)` and `with_extremes(bad=)` (matplotlib 3.11). The real goldens were taken again.

Key packages:
- **mne-base**: EDF reading, epoching, signal processing. The `mne` metapackage adds a 3D / GUI stack (PySide6,
  VTK, PyVista...) that no tool uses.
- **YASA 0.8** with **antropy 0.1.9**: sleep staging, hypnogram handling. YASA's stages depend on antropy's version:
  its classifiers were trained with antropy < 0.2 (§3bis, *Same models in the user environment*), recorded as
  `antropy_version` in YASA's `_scoring_params.json`. **lspopt**: tool 6's multitaper hypnospectrograms (the
  function `yasa.plotting` re-exports, imported directly).
- **numpy, pandas, scipy, statsmodels** (LOWESS smoother of the PSD before the 1/f fit, tools 7, 8, 9), **scikit-learn**.
- **numpy's BLAS = OpenBLAS** (`libblas=*=*openblas`), see the Windows gotchas below.
- **voila 0.5, ipywidgets 8.1, ipyfilechooser 0.6, ipyevents**: the interactive layer. **ipykernel 6** (not 7:
  `tests/nbdriver.py` and the planned Stop button depend on its event loop).
- **chardet 5.2**: encoding detection for EDF headers. **Not 7**: its confidence on latin-1 / cp1252 headers falls to
  0.01-0.04, so tool 1 (which asks 0.6) would refuse the Compumedics exports with accents.
- **edfio**: EDF read/write (used directly for export with per-channel physical range control).
- **specparam** (pip, `2.0.0rc7`: still no final 2.0): aperiodic/periodic spectral decomposition (1/f fitting).
- **curryreader** (pip): MNE's reader of Curry recordings.
- **openpyxl 3.1**: writes tool 9's `.xlsx` workbook (via `pandas.ExcelWriter`). Its absence is non-fatal (the TSV
  tables stay complete). **tk**: the folder dialog of tool 1's batch scripts.
- *Full*: **torch** (pip, the CPU wheel of PyPI) + **gssc 0.0.9** (pip, pinned: tool 3bis reproduces its scoring
  loop). **h5py, einops, loguru, pyyaml**: tool 3bis's SleepFM (imported by its official code). Its model files are
  not a package: tool 3bis downloads them. Without these packages the tool greys GSSC / SleepFM out with an install
  message. SleepFM's official code starts a multiprocessing pool: from a plain Python script on Windows, the calling
  code must sit under `if __name__ == '__main__':` (no issue in Voila / Jupyter).
- The **`autoscore`** environment (python 3.10, Score_EDF's versions, `python/Score_EDF/environment_autoscore_debugyn.yml`)
  only runs `tests/score_edf_equivalence.py`.

**Windows gotchas**:
- **MKL 2026 crashes numpy**: on Windows conda-forge picks the MKL BLAS by default, and MKL 2026.1 with llvm-openmp
  crashes Python at the first matrix product (`0xc06d007f`: `mkl_intel_thread.3.dll` delay-imports
  `__atomic_compare_exchange` / `__atomic_load`, which llvm-openmp's `libiomp5md.dll` does not export; 23.1.4 to 23.1.6
  alike, found 2026-11-20). Hence `libblas=*=*openblas` in every file (no MKL, no OpenMP in the BLAS, lighter). A
  change of BLAS moves the results by a float noise only.
- **torch from PyPI**: every Windows build of conda-forge's torch is `cpu_mkl` / `cuda_mkl` and needs MKL 2026. The
  PyPI CPU wheel carries its own MKL and Intel OpenMP; checked in one process with YASA's lightgbm (MSVC's `vcomp`):
  one Intel OpenMP loaded, no `OMP Error #15`. Torch's pip requirements (sympy, networkx, filelock, fsspec,
  setuptools, typing_extensions, jinja2) come from conda, so pip installs torch alone.
- The `pytorch` conda channel is retired (HTTP 403).
- When an env's `Scripts` folder is on the user PATH (here `somnolens\Scripts`), a bare `voila` runs that env
  whatever env the user meant: launchers must call the env's own Voila.

## How to run the tools

**Two ways to launch, the same pages.** From `tools/`, `voila` alone opens the browser on the list of the tools, and a
click opens one (in its own tab, with its own kernel): what the README and `tutorials/1_install_python.docx` teach.
From the repo root (`SomnoLens/`), `voila tools/<app>.ipynb` opens one tool (the list below). Either way Voila runs
each page's kernel in the notebook's own folder, `tools/` (checked in Voila 0.5.13: `handler.py` starts the kernel in
the notebook's directory). Nothing of a study depends on that folder: every input and output is found from the study
folder the user picks (*Study folder layout*), and the working directory only sets where the file pickers open. The
tests start their kernels from the repo root (`tests/nbdriver.py`), so each page finds the shared modules of `tools/`
from either folder (it probes `cwd`, `cwd/tools` and `dirname(cwd)/tools`).

**A page that stays on its loading screen (`tools/voila.py`, 2026-12-10).** On Windows a page sometimes never opened, its
kernel idle: 6 loads of tool 2's page of 40, with no data and no browser. The kernel has run the cell and its reply sits
in the server's shell socket (zmq says a message is there), but the wake-up of zmq never came, and nbclient waits for it
with `get_msg(timeout=None)`. The signal is lost below Python (libzmq 4.3.5), so any page can be hit. It is also what made
the test kernels hang in October (`nbdriver._repoll_channel`). `tools/voila.py` makes the server look at the socket again
every 2 s (`REPOLL_MS`), without a time limit on the cell: 150 loads of 150 opened. Voila (0.5.13) reads a `voila.py` from
the folder it is launched from, so `SomnoLens/voila.py` (2026-12-11) refers to the one of `tools/` (`load_subconfig`): the
settings are the same from either folder, and are edited in `tools/voila.py` only. Launched from **any other folder**,
Voila keeps the former behaviour: reload the page when it does not open within about 20 s. These files are not modules:
no page imports them, and `python -m voila` launched from either folder would run them instead of the package. A page that
hangs leaves its kernel behind (about 1.8 GB reserved) until Voila is stopped. Not covered: the messages of the widgets
once a page is open, which take another path (no loss seen there). `tests/test_voila_server.py`.

### Study folder layout

Every tool's first folder picker asks for the **study folder**: the root that holds (or receives)
`config_param/`, `derivatives/` and the `reports_*/` folders. The recordings are found by a **recursive**
scan, so they can sit in a subfolder:

```
my_study/                               <- pick this folder in every tool
├── data/                               <- recordings + their companions (any sub-folder tree)
│   ├── sub1.edf, sub1_hypno.txt, *_ScoredEvents_Export.txt / *_event_xml.csv / *.edf.XML
│   ├── sub1_hypno_remapped.txt         (tool 3; _Hypnogram_remapped.txt in a study begun before 2026-11-03)
│   ├── sub1_hypno_gssc.txt             (tool 3bis; formerly _hypnogram_gssc.txt)
│   └── sub1_manual_events.tsv          (tool 8)
├── config_param/                       <- tools 2, 3, 4 (JSON), the exclusion registry, the names registry
├── derivatives/
│   ├── autoscoring_gssc/data/          (tool 3bis)
│   ├── features_macrostructure/data/   (tool 5)
│   ├── identical_channels/data/        (page 6bis)
│   ├── preproc_epo/data/                   (tool 7)
│   ├── rejection_manual/data/          (tool 8)
│   ├── rejection_auto/data/            (tool 8bis)
│   └── features_spectral/data/         (tool 9)
├── reports_inspection/                 <- tool 1
└── reports_<step>/data/                <- one per tool (3bis, 5, 6, 6bis, 7, 8, 8bis, 9)
```

- **Pick the study folder, never `data/`**, in every tool. Tools 1, 2, 3, 3bis, 4 and 6 have no separate
  output folder: given `data/`, they would write `config_param/` and their reports inside it. Tools 5 and 7
  have an optional **output folder** (in their *Advanced* box) that defaults to the study folder; a different one is
  allowed but warned about (⚠), since tool 7 reads `custom_stages.json` / `event_remap.json` from
  `<study>/config_param/` but writes the exclusion registry to `<output>/config_param/` (and tool 5bis
  keeps its registry beside tool 5's outputs).
- **The outputs mirror the recordings' tree relative to the study folder**: `data/sub1.edf` gives
  `derivatives/preproc_epo/data/sub1_all-epo.fif`. Harmless (tools 8 / 8bis / 9 read one epochs folder, with
  recursive globs), and useful with group sub-folders (`data/group1/`, `data/group2/`).
- **Companions stay beside the recording** by design: the hypnograms are found by suffix next to the EDF,
  and an annotation belongs to the recording. `derivatives/autoscoring_gssc/` holds only the
  hypnodensity + parameters. (Tools 5, 6 and 7 also find a hypnogram elsewhere in the study, by its file name.)
- **The names a tool chose are recorded** in `config_param/file_names.json` (*Cross-cutting → Names registry*),
  so the later tools follow a suffix the user changed. A study keeps its names: the short defaults of 2026-11-03
  (`_hypno_remapped.txt`, `_hypno_<algo>.txt`) apply to a new study only.
- **The study folder is the only thing to pick** (phase 3 of the file selection, 2026-11-04; every tool but 1 and 1bis):
  each tool finds its inputs in it and lists them (*Cross-cutting → Voila page conventions → Inputs found*). Tool 2's file is now called `config_param/channel_config.json`; a study already processed keeps
  `remap_reref_persubject.json`, and every reader finds either (`study_files_lib.find_input`).
- **The study folders are remembered** (2026-11-23): under the study folder's picker of every tool (but 1bis), a
  **Recent studies** menu gives the studies picked lately in one click, and **Or paste a path** reaches a folder far from
  the toolkit, a network share included. The list is the user's, outside every study (*Cross-cutting → Voila page
  conventions → Recent studies*).
- **Several runs of tool 7**: tool 7's *New version* keeps what exists and writes `derivatives/preproc_epo_v2/` +
  `reports_preproc_v2/`, then tools 8, 8bis and 9 write `rejection_manual_v2`, `rejection_auto_v2`, `features_spectral_v2`
  and their reports (*Cross-cutting → Runs of tool 7*). A study with one run sees none of this.
- **Exact names**: `config_param` and `derivatives`. Tools 8 / 8bis / 9 find the registry through
  `find_data_folder` (first ancestor holding `config_param/`, else the parent of `derivatives/` or
  `reports_*`).
- **Identifying originals outside the study**: run tool 1bis on them; its `anonymized/` output (written
  inside the originals folder) becomes `my_study/data/`. Inside the study, the recursive scans would find
  each participant twice (the original + the anonymized copy under its new name).
- **Keep the study path short** (Windows 260-character limit): the mirrored `data/` level adds a few
  characters to already long OneDrive paths.
- The code keeps its historical names (`fc_data`, `data_root`, `find_data_folder`, `<DATA>` in the tests)
  for the study folder: the tests drive the widgets by these names.

### Interactive Voila apps (no-code mode)
```bash
conda activate somnolens
cd path/to/SomnoLens/tools
voila                     # the list of the tools in the browser: click one
```

One tool at a time, from `SomnoLens/` (quote the names that contain a `&`):
```bash
voila tools/0_live_explore_1file_voila.ipynb
voila tools/1_inspect_edf_voila.ipynb
voila tools/1bis_anonymize_edf_voila.ipynb
voila "tools/2_select&remap_channels_edf_voila.ipynb"
voila tools/3_remap_hypno_voila.ipynb
voila tools/3bis_autoscoring_voila.ipynb
voila tools/4_remap_events_edf_voila.ipynb
voila tools/5_compute_sleep_macrostructure_voila.ipynb
voila tools/5bis_exclude_sleep_macrostructure_voila.ipynb
voila tools/6_quality_overview_voila.ipynb
voila tools/6bis_identical_channels_voila.ipynb
voila tools/7_preprocessing_voila.ipynb
voila tools/8_reject_manually_voila.ipynb
voila tools/8bis_reject_automatically_voila.ipynb
voila tools/9_spectral_features_voila.ipynb
```

A BrainVision or Curry 9 study is opened with the same tools (*Recording formats*).

### Archived Jupyter notebooks (frozen, not maintained)
```bash
conda activate somnolens
jupyter notebook tools/jupyter_notebook/1_inspect_edf.ipynb
```
They may lag behind their Voila version (no fix or feature since 2026-10-08): use them only to read the
code cell by cell, the Voila app is the reference.

### Batch Python scripts
```bash
conda activate somnolens
python tools/1_inspect_edf_perdataset.py
python tools/1_inspect_edf_perparticipant.py
```

### Tests (`tests/`)
```powershell
$py = "$env:LOCALAPPDATA\miniforge3\envs\somnolens\python.exe"
& $py -m pytest -m quick                                # quick: unit tests + every Voila notebook executes
& $py -m pytest -m "not full"                           # standard: quick + synthetic chain + known answers + tools 1/3/4
& $py -m pytest                                         # full: standard + real chain + parameter variants
& $py -m pytest -m "(tool7 or tool8bis or tool8 or tool9) and not full"   # only some tools (see below)
& $py -m pytest --fresh-chain                           # rerun the chain from scratch instead of reusing it
& $py tests/make_golden.py --dataset synthetic          # golden snapshot, on trusted code only
```
A plain-language description of every check, for researchers, is in **`TESTS.md`** (keep it in step when
a test is added or changed).

**Three levels** (markers declared in `pytest.ini`, `--strict-markers` refuses an unknown one):
- **quick** (`-m quick`, ~2 min): unit tests (registry, selector, chain cache, the BrainVision and Curry readers, the
  environment files: `test_environment_files.py`, *Conda environment*), and
  `test_notebooks_execute.py`, which runs every `tools/*_voila.ipynb` top to
  bottom without clicking anything (no traceback, no `Import error`). The archived Jupyter notebooks (`tools/jupyter_notebook/`) are not run.
- **standard** (`-m "not full"`, ~32 min from scratch, ~28 min with the chain reused, measured on 2026-11-06): quick + the chain on the **synthetic** database (golden
  comparison, invariants), the known-answer tests and the small runs of tools 1, 3, 4.
- **full** (no `-m`, ~1 h 20, measured on 2026-11-06): standard + the chain on the **real** database (skipped on a machine without
  `tools/test_data`) + the parameter variants. `full` is put on the `real` parameter of the `chain` fixture
  and on `test_variants.py`.

**Which level to run.** At each implementation the level is proposed to the user with a recommendation (a
change that only adds tests or touches no tool: quick; a change to a tool: standard on that tool and its
downstream ones; before a merge or after a change to a shared module: full). **Tool markers** `tool0`, `tool1`,
`tool3`, `tool3bis`, `tool4`, `tool5`, `tool5bis`, `tool6`, `tool6bis`, `tool7`, `tool8`, `tool8bis`, `tool9` select the tests
of the tools concerned (`toolsw`: the slow-wave lab, outside the chain, ~30 s). Selection rule: the modified tool + every tool downstream in the chain
(5 → 5bis → 6 → 7 → 8bis → 8 → 9) + every tool importing a modified shared module
(`participant_selection_lib` → 5 to 9, `qc_rejected_epochs_lib` → 0, 8, 8bis, 9, `edf_io_lib` → 0, 1, 1bis, 3, 3bis,
5 to 9 (every library imports it: custom stages, the hypnogram), `recording_lib` / `brainvision_lib` / `curry_lib` → every tool
that reads a recording (0 to 7, `test_brainvision_*.py`, `test_curry_*.py`),
`autoscoring_lib` → 0, 3bis, `sleepfm_lib` / `autoscoring_compare_lib` → 3bis, `macrostructure_lib` → 0, 5, 5bis, `quality_lib` → 0, 5, 6,
`preprocessing_lib` → 0, 7, 8, 8bis (the last two through `qc_rejected_epochs_lib`), `autoreject_lib` → 0, 8bis,
`spectral_lib` → 0, 9, `channel_check_lib` → 0, 3bis, 6, 6bis, 7, `identical_channels_lib` → 6bis; `chaincache.TOOL_DEPS`
lists them for tools 5 to 9, page 6bis is outside the chain). Tool 0 mirrors the
batch tools, so a change to a tool it mirrors also runs `tool0` (`test_tool0.py` compares them).

**Chain reuse** (`tests/chaincache.py`): the chain fixture does not rerun the whole chain each session. It
fingerprints (sha256) the test harness (`BASE_DEPS`: `nbdriver`, `pipeline`, `minidb`, `synthetic`,
`chaincache`, `tools/generate_test_data.py`), the Python environment (`chaincache.environment()`: its folder, the
versions of the packages that compute the outputs, `ENV_PACKAGES`, and numpy's BLAS, read from the `libblas` record of
`conda-meta`: a chain made in another environment is rerun, never reused) and each tool's notebook + the shared modules
it imports (`TOOL_DEPS`), stored in `%TEMP%/dtk_tests/<dataset>/chain_state.json` after each tool. Next session, it
reruns **from the first tool whose fingerprint changed** (a harness change: from scratch), after deleting
that tool's and the later tools' outputs (`TOOL_OUTPUTS`) and their own registry rows
(`TOOL_REGISTRY_SOURCES`). `--fresh-chain` forces a full rerun. A test that writes must therefore work on a
**copy** (`data_copy` / `inputs_copy` fixtures), never on the chain's folders. Trap: tool 9 writes its data
beside the **preprocessed-epochs folder** it reads (`derivatives/features_spectral/`), not in the study folder, so a
test must point it at a copied `preproc_epo`.

**Test files**:
- `test_pipeline.py`: every tool's outputs vs the golden snapshot (see below).
- `test_known_answers.py` (standard, synthetic only): the truth recomputed from the generator, not read from
  a golden. Tool 5: sleep metrics from the generated hypnogram (exact). Tool 6: exactly the two injected
  defective channels. Tool 7: the 10 movement bursts re-created with the generator's own function and seed on
  a silent signal, every epoch with ≥ 1 s of burst flagged on Fp1 and no other. Tool 9: alpha W > N2 on O1
  and O1 > Fp1 in W, the N2 spindle peak on C3 (12–14 Hz above 9–11 and 16–20 Hz, dropped channels skipped),
  aperiodic exponent N3 > W. Thresholds sit well under the measured margins (commented in the file).
- `test_identical_channels.py` (quick + 1 standard, marker `tool6bis`, signals and BrainVision naps written by the test with
  `tests/brainvision_files.py`, positions from the standard names): `channel_check_lib`'s near-identical functions (the
  distance of a noisy copy and of independent channels, the epochs without signal left out, EEG only, a chain = one group, the
  healthy neighbours, the positions, the host on a 33-electrode cap: carried, two bridged neighbours both hosts, a mixture
  undecided, no positions or a PSG unknown), `identical_channels_lib` (a nap read once, kept, its thresholds applied, tool 2's
  names, the report; the study summary over three naps), then the page on two naps (standard): tables, reports, summary, and a
  stricter cutoff with Skip ticked that reads nothing again.
- `test_brainvision_lib.py` (quick, recordings written by hand, `tests/brainvision_files.py`): the reader. `test_brainvision_tools.py`
  (standard, markers `tool1`, `tool2`, `tool3`, `tool6`): the tools on BrainVision. Tool 1: filters, resolution, impedances, the
  checks *not applicable*, Section 1.3, a recording whose `.eeg` is gone goes to the failed list and the others are read, a pause.
  Tool 2: the whole page with its default choices (scan, online reference, context menus, *Preview & Save*, Section 7) and a
  recording it cannot read. Tool 3: hypnograms beside `.vhdr`. Tool 6: the same two nights in EDF and in BrainVision give the same
  metrics and flags; the high-pass of a DC-coupled recording; a damaged recording (samples that are not numbers,
  `brainvision_files.damage_from`) and an error forced in one participant's analysis each fail that participant only (*Recording
  formats → Samples that are not numbers*). They write their recordings themselves, **never `synthetic.py`**:
  it belongs to `BASE_DEPS`, and changing it would rerun the chain. `test_autoscoring_formats.py` (quick + 2 standard, markers
  `tool3bis`, `tool0`): the reading of `autoscoring_lib` (TP9 / TP10, the online reference recreated only when needed, the EOG
  reference, each signal against what was written), `channel_check_lib`'s checks, tool 3bis on BrainVision (GSSC + YASA), the
  same night scored the same in EDF and in BrainVision. Tool 3bis on EDF, before / after the change: `score_edf_equivalence`'s two
  studies, every output compared file by file (`refactor_check.compare_file`). `test_brainvision_chain.py` (quick + standard,
  markers `tool0`, `tool4`, `tool5`, `tool7`, `tool8bis`): the reads of `edf_io_lib` / `macrostructure_lib` for any format (a
  paused recording's clock not used), the reference stages of 8bis, then tools 4, 5, 6, 7 and 8bis on a two-nap study (events
  placed from the `.vmrk` start, the online reference kept and re-referenced, the EOG of the companion referenced like the EEG,
  every stage pre-ticked). Phase 4 bis: `flat_online_reference`, the event kinds declared absent not looked for (quick); tool 7
  and tool 0 leave a flat online reference out (no reference declared) and keep it re-referenced (TP9); a study declared with a
  text export only (tool 4's boxes and its saved declaration, the CSV / XML / summary fields hidden in tools 5 and 7, tool 5's
  table equal to the same study without a declaration) and one declared without scored events (tool 4 *nothing to scan*, tool 7
  without its event method, tool 5's line and check). `test_high_density.py` (quick + 1 standard, markers `tool0`, `tool6`,
  `tool7`, `tool8`, `tool9`, phase 5): each figure changed, at 62 channels against 4 (tool 7's hypnogram strip about 1 in,
  tool 9's grid of 8 columns, the topomaps drawn without the eye electrode IO and absent without positions, tool 6's overlays
  naming the flagged channel only, its scatter by electrode), then tool 6 on a 20-channel BrainVision study (the dead electrode
  alone detailed, one figure per metric in the database report). That nothing moves at 12 channels or fewer: `refactor_check.py`
  on the chain and on `outside_chain.py 6variant 7variant`.
- `test_tools_1_3_4.py` (standard): on a fresh synthetic database. Tool 1: 4 files × 4 channels at 256 Hz,
  the ±50 µV Fp1 of sim01 as bad dynamic range, headers anonymous. Tool 3: a raw Compumedics-style export
  (`0-5 / W / R / ?`, N3 coded `3` or `4`) remaps back to the generated stages, the mid-night `?` listed in
  `mid_uncertain_epochs_to_verify.tsv` (the scan opens the review, *Save corrections and continue* builds the remapping:
  the sections build themselves). Tool 4: raw labels listed, a French label suggested, an ignored label
  saved as `null`, an existing mapping kept. Tool 2 stays at "executes" (too interactive), tool 1bis
  verifies itself (`sha256(file[256:])`).
- `test_ui_lib.py` (quick): `ui_lib`'s messages, section headers, picker titles, text blocks, button roles,
  progress bar, suffix menu (it follows its text field both ways, *Other suffix…*, the recordings missing), input row
  (found / not found / chosen by hand, the other pickers stay visible), inputs list, custom stages line, Advanced box,
  the Recent studies row (a study chosen in the menu or pasted between quotes runs the picker's callback; an unreachable,
  relative or file path refused, the picker unchanged), and the guard that every Voila page keeps to the conventions
  (imports `ui_lib`, opens on `# Tool `, no `info` button, the same section rule; every page but 1bis builds the Recent
  studies row, places it and remembers its study folder).
- `test_tool0.py` (marker `tool0`, standard on synthetic, full adds real; each test on a copy of the study
  inputs): step 1 gives tool 7's epoch count, stage sequence, EEG channels (tool 7 minus the dropped M2
  reference) and mapped event onsets for every participant; a hypnogram moved and renamed out of the detection
  loads through "Other file…" with tool 7's stages (refused while no file is chosen; the log says "chosen by
  hand"); step 2 flags sim01's ±50 µV Fp1 (tool 1's known answer) and splits its channel table by detected
  type; the explorer writes only its documented files (rescored hypnogram + log, `manual_events.tsv` with
  `source = manual_tool0`, read back by `load_manual_events` and by the TXT/CSV/XML chain with
  `include_manual`, inspection log + report, the rescored suffix in `config_param/file_names.json`) and modifies
  nothing else; the context traces equal tool 7's
  `_context-epo.fif` (tool 7 run on a copy whose JSON declares Fp1 / O1 as EOG-L / EMG, the test montage
  having no EOG / EMG; float32 tolerance); step 3 counts every scored event under its tool-4 label; step 3's
  automatic scoring equals tool 3bis's (marker `tool3bis`, synthetic, skipped without gssc: tool 3bis run on a
  copy for one participant, then tool 0 reads its outputs and scores again: same stages, probabilities within
  the TSV's 4 decimals, same κ); step 4 equals tool 5 (marker `tool5`, both datasets: every registered metric
  and the lights source of every participant, against tool 5's `_sleep_metrics.tsv`); step 5 equals tool 6
  (marker `tool6`, both datasets: every column of tool 6's `_quality_metrics.tsv` and `_quality_by_stage.tsv`,
  flags included, for every participant, on tool 6's default hypnogram suffix and thresholds); step 6 equals
  tool 7 (marker `tool7`, both datasets: with the chain's tool-7 settings, events on and tool 6's flagged
  channels deselected, every column of `_epoch_channel_rejection.tsv` and the `.fif` metadata, for every
  participant; the explorer then offers the preprocessed signal); step 7 equals tool 8bis (marker `tool8bis`,
  both datasets: on step 6's flags with tool 8bis's defaults, the epoch table, the channel table and the
  decision record of every participant; the tables of tool 8 and 8bis on disk are offered as sources and read
  back with the same decision); step 8 equals tool 9 (marker `tool9`, both datasets: on step 6's epochs and step
  7's decision, with the chain's tool-9 settings (both averaging spaces, night thirds), every per-participant
  table of every participant: stage, PSD, aperiodic, night thirds, per-epoch band power and aperiodic, peaks). `test_subset_selection.py` also checks tool 5's per-recording report: one per participant with its
  sections, linked from the database report, and part of the skip gate (a recording whose report was deleted
  is the only one reprocessed). `test_edf_io_lib.py`
  (quick): the rules lifted into `edf_io_lib`
  (tool 7's hypnogram length rule, tool 3's mid-night `?`, tool 2's context guess, tool 1's
  header table). `test_study_files_lib.py` (quick): the names registry (other tools' keys and dates kept, an
  unreadable file never overwritten), the counting of the companion suffixes (participants 1, 2, 10, 20: no false
  `0_…` suffix) and the hypnogram pre-choice (the toolkit's own hypnograms never win, a recorded name is followed,
  a study keeps its output names), where each input is found, the light read of each input, the name a tool writes
  in `config_param/`, the recent studies (the latest on top, a folder once whatever its case and slashes, 8 kept, an
  unreadable list never overwritten, `off`, the default file under `LOCALAPPDATA`). `test_inputs_found.py` (standard,
  markers `tool0` to `tool9`): Section 1 of each tool in its
  notebook on empty `.edf` files: the inputs found, a recorded name followed, a file chosen by hand, the refusal
  when a required input is missing, the Advanced box; on the chain's study, the files found are the ones the chain
  picks by hand (so the outputs are the chain's); tool 5's table noted when written outside the study, and found by
  tool 5bis; the runs of tool 7 (menu, reports paired by name), the most recent decision pre-chosen by tool 9, `none`;
  a study chosen in tool 9's *Recent studies* menu finds the inputs like a pick and goes on top of the list (a file of
  the test). `test_hypno_prechoice.py` (standard, markers `tool3`, `tool3bis`, `tool5` to
  `tool7`): the same pre-choice in the five notebooks, on empty `.edf` files beside the raw export, the remapped
  hypnogram, tool 3bis's and tool 0's outputs. `test_quality_lib.py` (quick): tool 6's signal-preparation label and the rule that warns on a
  skipped participant prepared differently.
- `outside_chain.py` (a script): what the chain does not run, on a fresh copy of a chain dataset's inputs in
  `%TEMP%/dtk_outside_chain/<dataset>/data`, so `refactor_check.py` can compare its outputs before / after a
  move (`DTK_TEST_ROOT` / `DTK_REFACTOR_ROOT` pointed at that folder and a save folder): `1` (tool 1, its
  defaults), `3` (tool 3 on the raw hypnogram exports when there are some, written under `_Hypnogram_tool3.txt`),
  `3bis` (tool 3bis, the default, then its Section 4 on every night), `6variant` (tool 6 with resampling to 128 Hz + high-pass 0.5 Hz, options the chain leaves
  off) and `7variant` (tool 7 with resampling to 128 Hz, 10 s epochs, no notch, LOWESS-only smoothing, events
  on, channels from the configuration), e.g. `outside_chain.py 6variant 7variant`. `refactor_check` also ignores tool 3bis's `scored_at` date.
- `score_edf_equivalence.py` (a script, run with the **`autoscore`** python): tool 3bis against
  `python/Score_EDF` in the same environment (§3bis *Validation against Score_EDF*). `build` (3 simulated 2-h
  nights with a full PSG montage + night 100 of `tools/test_data`, in `%TEMP%/dtk_scoreedf`), `baseline-sim`
  (Score_EDF's notebook, untouched), `baseline-real` (its functions on night 100, timed), `run-3bis-sim`,
  `run-3bis-real`, `compare` (→ `compare_report.md`). With Score_EDF's settings every predicted stage must be identical,
  and Score_EDF's epochs scored the way tool 3bis does (an epoch a model did not predict left out) must give tool 3bis's
  metrics; tool 3bis's tables are mapped back to Score_EDF's names (its comparison is in the SomnoLens layout since
  2026-11-23).
- `slowwave_calibration.py` (a script, run by hand with the `somnolens` python): the slow-wave lab's generator against
  real nights (*Tool descriptions → Lab*, *The calibration on real nights*). `extract` (each night of a study with its
  cleaning matrices at 125 Hz, high-passed at 0.1 Hz, int16, in a work folder out of OneDrive: about 16 GB for ANPHY's
  29 nights), `measure` (the measures of each real night, about 2 min each, 3 at a time), `simulate` (a scenario or a
  JSON of settings, 4 nights of 104.5 min on the 32-electrode cap, its stages in the shares of the real nights), `compare` (the real nights of one half, `adjust` or
  `check`, or `all`, against groups of simulated nights: three tables and a figure in the work folder).
- `test_autoscoring_metrics.py` (quick, markers `tool3bis`, `tool0`): `autoscoring_lib.agreement_metrics`, a nap worked
  by hand (macro-F1 0.875 over the expert's two stages, 0.583 with the union), a single-stage night (κ undefined or 0,
  MCC 0, flagged, the note of the metrics table), MT / `?` left out, equality with sklearn when every stage is present,
  the pooled values = the summed matrix. `test_autoscoring_compare.py` (standard, marker `tool3bis`): step 1's
  database report with a single-stage nap and a night compared before these metrics (both positions of
  `cb_single_stage_out`), then Section 4 with GSSC on two synthetic nights: the SomnoLens layout, its metrics = step 1's,
  gssc's dropped last epoch said and counted, a second *Compare* on one night replacing the two-night comparison.
- `test_edf_io_sync.py` (quick): the copies of `edf_io_lib`'s functions that tools still carry (tool 1bis's
  `detect_encoding`; tool 2's header parser; tool 4's start datetime / companions; tool 6's suffix helpers and
  physical bounds; tool 7's event chain and suffix helpers; `quality_lib`'s custom-stage helpers) are the same code
  as the library's (docstrings and comments aside); a failure names the copy to update. The copies that differ on
  purpose are listed in its docstring.
- `test_variants.py` (full, synthetic, each on a light copy: inputs + only the needed outputs): tool 7 10 s
  epochs (then 8bis, 9), resampling to 128 Hz, notch off (50 Hz on sim03 > 10 dB above the chain), custom
  stage N4 (the `.fif` reads back, N4 reaches 8bis and 9); tool 6 resampling + high-pass (the metrics are
  computed on the filtered signal on purpose, so the clipped Fp1 may no longer be flagged; the synthetic M2
  may cross the 3.5 % flat limit); tool 9 multitaper (< 3 dB from Welch per band) and `knee`; tool 8 a
  rescue in the navigator (`manual_rescued`) and a manual annotation re-read by tool 7 (`cb_manual_events`).
- the exclusion-refactor invariants: `test_participant_selection_lib.py`, `test_exclusion_5bis.py`,
  `test_exclusion_tools.py`, `test_exclusion_tools_5_6.py`,
  `test_subset_selection.py`, `test_tool9.py`; `test_chaincache.py` for the chain reuse.
- the reference electrode of tool 2 (§6 and §7 *The reference electrode of tool 2*, §8bis *The epoch threshold said in
  channels*): `test_reference_electrode.py` (standard, tools 6, 7, 8bis on a copy of the chain whose clipping participant
  declares its clipped Fp1 as reference), the rules in `test_preprocessing_lib.py`, `test_quality_lib.py`,
  `test_autoreject_settings.py` (quick).
- the formats: `test_brainvision_lib.py`, `test_brainvision_tools.py`, `test_brainvision_chain.py` (BrainVision, recordings
  written by `brainvision_files.py`), `test_curry_lib.py` (quick) and `test_curry_chain.py` (tools 1, 4, 5, 6, 7, 0 on
  Curry recordings written by `curry_files.py`), `test_edf_io_sync.py` (no copy of `edf_io_lib` comes back).
- `test_event_sources.py` (quick): `load_events` (edf_io_lib, and tool 4's taken from its notebook) names each event
  file found but not read, why, and the file read instead, says nothing when every file is read, and the value returned
  is unchanged (*Cross-cutting → Event sourcing*); `read_edf_header_info`'s channel fields against
  `read_edf_header_custom`'s (code review #20).
- *Skip* and the settings (*Cross-cutting → Skip + cumulative-merge*): `test_settings_skip.py` (standard, tools 6, 7, 8bis, 8, 9, each
  scenario in a **new session** on a light copy of the chain's outputs: same settings skipped, other settings stop before
  anything is written, the three answers, what follows tool 7, a new participant made like the others, a study whose
  band-pass ran twice before 2026-11-19), `test_quality_lib.py`, `test_preprocessing_lib.py` (+ tool 7's band-pass equal to
  MNE's zero-phase filter), `test_autoreject_settings.py`, `test_spectral_settings.py` and `test_study_files_lib.py` (quick:
  the comparisons, the records, the fingerprint).
- the slow-wave lab (marker `toolsw`, synthetic signals only, *Tool descriptions → Lab*): `test_slowwave_sim_lib.py`
  (quick: the seed, the truth against the signal, the F3 amplitude in linked mastoids, the mastoid fraction, trains, local
  waves, propagation, the recording reference, the files read back, the cycles and blocks there and back, the versions-1
  and -2 fingerprints taken before each change, the background by stage: each stage's spectrum, no step at a change, the
  noise kept when a reference electrode is added), `test_slowwave_lib.py` (quick: each detector finds clean waves, the
  re-references, YASA's slope, the rules on hand-made tables, Claudia's inventory loop, the papers' values equal to the
  rules' defaults, a changed value reaching its detector or rule, the presets, the philosophies, the variants),
  `test_slowwave_compare_lib.py` (quick: the truth in each reference, the matching, the metrics, the true slopes,
  Muehlroth's finding on whole nights: a fixed 75 µV threshold loses the older adults' waves, the 1.25 × mean rule does
  not; the trough-locked map, the figures, the runs already made), `test_slowwave_real_lib.py` (quick, on studies the
  test writes from simulated nights: the chunked resampling equal to the whole signal's, the mastoids by name, the
  methods a channel at a time equal to a run on every channel, tool 2's reference without two mastoids, the rejected
  epochs and dropped channels flagged and left out, the agreement of a method with itself 1, a run written, read back and
  drawn, a cap's topographies), `test_slowwave_lab_page.py` (standard: the page driven from the cycles to two runs,
  presets and variants side by side; section 6 on a two-participant study with a decision and an exclusion).
- `refactor_check.py` (a script, not a test) + `test_refactor_check.py` (quick): the **before / after check**
  of the tool-0 redesign, which moves code into shared libraries. `save <label>` copies every output of the
  chain folders (`%TEMP%/dtk_tests/<dataset>/data`, recordings excluded) to `%TEMP%/dtk_refactor/<label>/`;
  `compare <label>` compares every file with the current chain: tables / JSON value by value (numbers exact,
  else reported as within the golden tolerance), `-epo.fif` signal + metadata + channels + bads + sfreq,
  `.npz` arrays, xlsx sheets, PNG bytes, HTML / text with the written clock times masked (`MASKS`). Exit
  code 1 on any difference. Calibrated on 2026-10-12: two identical fresh runs give "no difference" on all
  302 files (once tool 6's jitter was seeded, §6). A tool the chain did not rerun is trivially identical,
  so the check covers the tools rerun after the change.

**Keeping Windows awake**: `conftest.py` calls `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED |
ES_DISPLAY_REQUIRED)` at `pytest_sessionstart` and resets it at `pytest_sessionfinish` (no-op elsewhere, never
fatal). Without it, a laptop whose screen turns off enters *connected standby* (even on AC, Kernel-Power events
506/507), which paused a full run (3× slower) and left an nbclient kernel waiting forever. Measured with the
PC awake: both chains from scratch + `test_pipeline.py` = 8 min, full suite with the chains reused = 17 min.

**No silent hang (`nbdriver`)**: even with the PC awake, a cell occasionally waited forever (seen 4 times, in
tools 5, 5bis and 8, never reproducible alone). A `py-spy dump` of a hung run showed both sides idle: the
kernel had finished the cell, the client sat in its event loop. The reply was queued but zmq's single
asynchronous wake-up was lost. nbclient waits with one `get_msg(timeout=None)`, so it never looked again.
`nbdriver.py` therefore wraps the shell and iopub channels' `get_msg` (`_repoll_channel`): it polls in
`REPOLL_S` (2 s) rounds up to the caller's deadline, and each new poll reads the socket's real state
(pyzmq checks `EVENTS` on entry), so a queued reply is picked up at the next round. Two lesser
guards: the Selector event loop on Windows (`asyncio.WindowsSelectorEventLoopPolicy()`, zmq's native loop,
no extra selector thread; it alone did not cure the hangs) and `timeout=CELL_TIMEOUT_S` (1800 s, the
slowest real cells take a few minutes), so any other hang fails its test after 30 min instead of stopping
the run. Changing `nbdriver.py` changes `BASE_DEPS`, so the chain reruns once.

`nbdriver.click_labelled(description)` clicks a button built inside a callback (no global name), found by
its label like a user would (the most recent `Button` with that description).

A pytest suite (added for the exclusion refactor, at the user's request; pytest comes with
`environment-dev.yml`) runs the chain **5 → 5bis → 6 → 7 → 8bis → 8 →
9** through the **real notebook widgets**: `nbdriver.py` executes every cell in a Jupyter kernel
(`nbclient`), then injects driver cells that pick folders in the FileChoosers (`reset` + the dialog's
Select, callbacks included), set widget values and click buttons. Results are read from the files the
tools write. Two datasets, same layout and same four defects (clipping, dead channel, line noise, movement
bursts; every recording uses the M2 reference of a clinical montage):
- **synthetic**: four 4-h nights generated from fixed seeds by `tests/synthetic.py` (1/f² background, stage
  rhythms, spindles, smooth spectral shapes so the tool-7 1/f flag behaves as on real data, an amplifier
  noise floor, defects injected with `tools/generate_test_data.py`). No real data, nothing large in git:
  its golden snapshot `tests/golden/synthetic/` **is versioned**.
- **real**: tools/test_data 731/734/736/737, copied to a temp folder. Pseudonymised headers but a real
  person's signal: **local only**, `tests/golden/real/` is git-ignored, the dataset is skipped when absent.
A golden snapshot (TSV/JSON outputs gzipped with a fixed timestamp, `.fif` summarised as channels + bads +
metadata, run paths replaced by `<DATA>`) is taken with `make_golden.py` **on trusted code only, before a
change**. `test_pipeline.py` compares every tool's outputs to it (added columns/files allowed, a removed
column/file or a changed value fails, naming the first differing value; tool 9's `*_ap_removed_db` columns within
1e-5 dB, `snapshot.AP_REMOVED_ATOL_DB`); intended changes are listed in `INTENDED_CHANGES` / `EXPECTED_MISSING` and
each has its own dedicated test. **`make_golden.py` replaces the whole folder** (`snapshot.take`): copy the real golden
aside first (not versioned). Both goldens were taken again on 2026-11-19 (tool 7's band-pass phase, measured first with
`refactor_check`): until then they dated from before the exclusion refactor, and three checks compared with that
former content (the clean-epo copies of tools 8 / 8bis, tool 9's former route, tool 6 before the 50-ms flat rule); they
retired with it (git history), and `INTENDED_CHANGES` / `EXPECTED_MISSING` are empty.

## Cross-cutting procedures (shared across tools)

Conventions and helpers reused by several tools. The tool sections below reference these by name
instead of restating them. Only tool-specific deltas are kept inline.

- **Single delivery (Voila + optional batch `.py`)**: every user-facing tool is one code-hidden Voila app
  (`tools/*_voila.ipynb`), the only version maintained. Tools 1 and 8 also ship a batch `.py` twin, kept in
  sync with the Voila app when the tool changes. Keeping a code-visible Jupyter twin of every tool in sync
  cost more than it gave, so the Jupyter versions of tools 0, 1, 1bis, 2, 3, 4 were moved to
  `tools/jupyter_notebook/` on 2026-10-08 and **frozen**: never edited, never synced, never run by the tests,
  and no new tool gets one. A *keep in sync* rule elsewhere in this file (e.g. `0_live_explore_1file*`)
  therefore covers the Voila app (and the batch `.py` where one exists), never the archive.
- **Voila page conventions (`tools/ui_lib.py`)** (display harmonization, 2026-10-29 → 11-02): every Voila page
  takes its look from one small module, imported as `UI` (the usual `tools/` probe;
  `participant_selection_lib` uses it for the selector's screen colours). Constants and small functions only, no
  computation; it is the one library that builds widgets (buttons, progress bars), on purpose: it is the look. A
  new page or widget follows it:
  - **Intro cell**: `# Tool N: <title>`, one paragraph, then *Inputs*, *Outputs*, *Sections*; the long background
    in a collapsed `<details><summary>Details</summary>`; a **References** section closes the page.
  - **Sections**: `UI.section_html(n, title, intro)` (thick black rule + `N. Title`), `UI.subsection_html('N.M',
    …)` (thin rule; `None` = an unnumbered optional sub-section, e.g. tool 4's text/CSV vs XML check). A Markdown
    section cell starts with `UI.SECTION_RULE` then `## N. Title`. Numbering is continuous (no `2bis`).
  - **Messages**: `UI.msg(kind, text)` / `UI.box(kind, html)`, `kind` = ok / warn / error / info / muted
    (`#2e7d32`, `#e65100`, `#c62828`, `#1565c0`, `#666`), symbols ✅ ⚠️ ❌ ℹ️. The error red stays distinct from
    the REM red of the figures. A log written to a file and the HTML reports keep their own text (an output).
    **The run logs too (2026-11-17, phase 5 ter of `tools/plan_brainvision.md`)**: a `print` line of a page holding a
    symbol is written by `UI.log(text, kind=None)`, in the colour of its first symbol (❌ red, ⚠ orange, ✅ green, the
    text unchanged) with the ANSI codes Voila shows in colour; a log written as HTML lines (tools 5 and 9) goes through
    `UI.log_html`. No tool writes its log to a file, so no output changes. The `print` of an import error stays (before
    `ui_lib` is imported).
  - **Buttons by role**: `UI.button(label, role)`: `run` (green, play: computes and writes the tool's outputs,
    e.g. *Run inspection*), `save` (green: records a choice or a file), `read` (blue, search: reads or lists,
    writes nothing; the entry button is **Scan** in tools 2, 3, 3bis, 4, 5, 5bis, 7, 8bis, 9), `caution` (orange:
    changes many things at once, or excludes), `helper` (grey: *Tick all*, *Prev* / *Next*). No `info` style, no
    `▶` in a label; a label is a verb + object, capital only at the start.
  - **Fields**: label width `LABEL_WIDTH` (170 px), field widths `FIELD_WIDTH` 460, `SHORT_WIDTH` 260,
    `WIDE_WIDTH` 620 px. **Picker titles**: `UI.picker_title(name, detail)`, the name in bold and the detail in
    small grey on its own line (under ~85 characters: the picker is 500 px wide). **Help lines**:
    `UI.help_html(text)`. **Any other long text of a widget HTML** (one that can wrap): `UI.text_block(html)`.
    The three, and the boxes, set their own line height (1.4): a widget HTML otherwise spaces wrapped lines like
    one-line fields (28 px, kept on purpose for a short label beside a field).
  - **A figure drawn while the page runs goes in an Image widget** (PNG bytes), never in an Output widget capturing
    during the run: Voila 0.5 stopped there for good, the next cell never sent (the slow-wave lab, commit 1a6def8;
    nbclient, which the tests use, does not have the problem, so only a Voila render shows it). After a click, an Output
    is fine.
  - **Suffix menus** (2026-11-03): `menu, fill = UI.suffix_menu(field, info)` puts a menu of the companion
    suffixes found in front of a suffix text field (tools 3, 3bis, 4, 5, 6, 7;
    tool 0 keeps its per-recording hypnogram menu with *Other file…*). Each option is `suffix  (n/N)`, n = the
    recordings having it; a last option **Other suffix…** shows the field (relabelled *Other suffix:*) for a
    suffix typed by hand. The **field stays the value the tool reads** and keeps its name, so the tests that set
    it, and the tool's own pre-choice, still work: the menu follows the field both ways. Under it, `info` says
    `n/N recordings have it` (green) or names the ones that miss it (orange, `MISSING_SHOWN` = 10 names, then
    `… (+k)`), followed by the notes of the pre-choice. The menu stays hidden until a detection calls
    `fill(owners, recordings, notes)` (`owners` = `study_files_lib.companion_suffix_owners`), and `fill({}, [])`
    empties it (another folder, nothing found: the plain field is back).
  - **Inputs found** (2026-11-04, tools 3bis, 4 to 9; tools 2 and 3 have no input file beyond their
    menu and keep only the Advanced box, tool 0 keeps its summary line): the study folder is the only picker the user has
    to use. `inputs_list, show = UI.inputs_list(children)` holds the list, hidden behind a
    grey line until the study folder is picked. `row, locate = UI.input_row(picker, name, need, absent, check, on_change)`
    is one line: the file found, how (*default location*, *recorded by tool N*, *chosen by hand*), what a light read
    found (`check`: *11 participants*) or what is missing, with **Choose another…**, which shows the tool's own
    `FileChooser` and opens its file list. The picker keeps its name and **stays the value the run reads**, so the
    tests that pick a file still work. `need` = `required` (❌, Scan and Run refuse with the line's message), `recommended`
    (⚠️) or `optional` (ℹ️). The tool calls `locate(study, *SF.find_input(study, names, key))` when the study folder is
    picked and `locate(None)` when there is none. The picker's only callback is the row's: `on_change(picker)` replaces
    `register_callback`. A wrong file chosen by hand is said on its line (⚠️, `not a channel configuration: …`) and the
    run still goes: what it cannot read fails with the usual message. **ipyfilechooser trap**: every `FileChooser` built
    without a `layout` shares one `Layout` object (a default argument), so `input_row` gives its picker its own before
    hiding it, otherwise the study folder's picker hides too. Custom stages are a line without a button
    (`UI.custom_stages_html(stages, loaded)`). A picker of folders works the same (`locate` selects the folder itself).
    `menu, fill = UI.choice_menu(description, on_choose)` goes in front of a row when the study holds several candidates
    (the runs of tool 7, the decisions): hidden with fewer than two options, `fill` selects the first without calling
    `on_choose`. `locate(..., note=…)` replaces *not found: …* when having no file is the user's choice (*none*).
  - **Recent studies** (2026-11-23, every page but 1bis, whose folder holds the identifying originals): right under the
    study folder's picker, `recent_row, recent_note = UI.recent_studies_row(picker, *SF.recent_studies())` puts a menu
    **Recent studies** (hidden while the list is empty, on `(choose)` when the page opens: nothing is chosen or scanned on
    its own) and a field **Or paste a path** + *Use* (a path copied from the Windows Explorer, the quotes of *Copy as
    path* removed; the only way to reach a network share `\\server\share\...` not mapped to a drive letter). Choosing a
    study or pasting a folder selects it in the picker the way its dialog does (`reset`, open, *Select*), so the tool's own
    callback runs unchanged, and the menu goes back to `(choose)`. The study callback's first line is
    `recent_note(SF.remember_study(picker.selected_path, '<tool>'))`: a folder enters the list as soon as it is picked
    (dialog, menu or pasted path). The list (`study_files_lib`) is one file per Windows user,
    `%LOCALAPPDATA%/DreamToolkit/recent_studies.json` (beside SleepFM's cache, `~/.cache/DreamToolkit` without
    `LOCALAPPDATA`): `{"studies": [{"path", "last_used", "tool"}]}`, the most recent first, at most `RECENT_STUDIES_MAX` = 8,
    a folder once (`normcase` + `abspath`). Only folder paths: nothing leaves the PC, nothing is written in a study. The
    folders are **not checked when the page opens** (Windows can take tens of seconds to answer about a disconnected share):
    a study that cannot be reached is refused when chosen (`❌ not reachable: …`, the picker unchanged), like a pasted path
    that is relative or not a folder. The list is a convenience, never a step: an unreadable file gives an empty menu and a
    ⚠ line, and is never overwritten; a failed save is a ⚠ line, the tool goes on. The list is read when the page opens (a
    study remembered by another page meanwhile shows after a reload). The picker itself still opens on the launch folder:
    opened on the last study, ipyfilechooser would list it while the page is built (an unreachable share would freeze or
    break the page). The variable `SOMNOLENS_RECENT_STUDIES` names another file, or `off` (nothing read nor remembered;
    not an empty value, which Windows drops from some child processes): `tests/nbdriver.py` sets `off` for every kernel it
    starts, so no test or script touches the user's list.
  - **Advanced box** (2026-11-04): `box, mark = UI.advanced_box(children)`, closed by default, holds what most studies
    leave alone (tool 2: the JSON file name; 3: the output suffix and the custom stages field, whose stages in use stay
    shown on a line outside the box; 3bis: the three output suffixes; 4: the mapping file
    name; 5, 7: the output folder and the custom stages field; 0, 6, 9: the custom stages field; tool 8 keeps its field
    beside the participant, tool 8bis has none). `mark(['output folder'])`
    puts `⚠️ default changed: output folder` in its title, so a change is not forgotten; the tool compares with the value
    it proposed for this study.
  - **Progress**: `UI.progress_bar(description)` → (bar, row with `i / N`), `UI.finish_progress(bar, n_failed)`
    (green, orange when something failed). Tools 1, 1bis, 2, 3 and 4 have one over their files. **Since 2026-11-13**
    (phase 5 bis of `tools/plan_brainvision.md`, the user saw them misaligned and of four styles): every bar of every page
    is built by `ui_lib`, at one width (`PROGRESS_WIDTH` = 620 px, label included), its label in a column of `LABEL_WIDTH`
    and its text on the right; the bar itself carries no label (its inner margins shifted a legend placed by calculation).
    The second bar of a run is `UI.phase_bar(description)` → (bar, row, `set_phases`, step text): the legend of its steps
    is glued under the bar in the same column, so they line up by construction; `set_phases([(label, cost, tooltip),
    ...])` sizes a segment per step (colours `PHASE_COLORS` in turn), `[]` hides it. Tools 5, 6, 7, 9 (participants +
    pipeline), 8 (its report bar) and 3bis (its SleepFM download) use them; `test_ui_lib.py` refuses an `IntProgress`
    built in a page. `progress_bar`'s `width` is ignored (it served the Curry twins, removed in phase 6).
    **Since 2026-11-18** (phase 5 quater, the user saw *Figur* and *HTM*): a segment is at least as wide as its name
    (`LEGEND_CHAR_PX` = 5.5 px a letter + 8 px, `_legend_widths`), the others share the rest by cost. The `bar` a tool sets
    counts in its own units and is not shown: the bar shown (`SHOWN_STEPS` = 1000) follows it on the legend's widths, so it
    reaches the end of a step's segment when the tool ends that step (its `bar_style` follows too). Nothing changes in the
    tools. The texts beside both bars take one block (`_BAR_TEXT_BLOCK`: 12 px, a `<small>` written by a tool dropped, the
    first line centred on the 28-px bar), so the `i / N` of the participants and the step below line up (checked on a Voila
    screenshot); tools 6 and 7 no longer add a `Participant X (i/N)` label after the bar (the step text names the
    participant, their end says `Done ✅` / `Done in … ✅` there). A tool writes its last step text **before**
    `finish_progress`: written after, it got the turning sign again (tool 8's report said *Done.* with a turning sign).
    **A bar never stays still while a step works (rule, 2026-11-17, phase 5 ter: the user thought tool 9 and 3bis had
    hung).** A step that loops (channels, epochs, chunks, combinations, figures) moves its bar at each item: the library
    function takes an optional `progress(done, total)` callback (none = the former behaviour, the same numbers), called
    at most every half second when the items are fast. A step that cannot report (one MNE read, YASA's prediction, the
    writing of a report) relies on the **turning sign** (`UI.SPINNER`, an SVG the browser animates itself, so it turns while
    Python is busy): the step text of a `phase_bar` gets it before any text written there (`UI.working_text`, a text ending
    with ✅ gets none, `''` empties it), and `finish_progress` / `UI.stop_working()` stop it (the Run callbacks call the
    latter when they fail). A status line replaced when its step ends shows `UI.working(text)` (tool 0's steps, whose lines
    are `UI.working_text` too). A new step follows this rule. Where: tool 3bis (a *Models* bar under *Participants*, a
    segment per model, GSSC's signal combinations and SleepFM's 5-min chunks move it: `score_night_gssc` / `run_gssc` /
    `gssc_combination_logits` and `score_night_sleepfm` / `sleepfm_lib.score_signals` / `score_montage` / `run_pass` take
    `progress`), tool 9 (the smoothing then the fit of the 1/f step, by blocks of `SMOOTH_BLOCK` epochs and per chunk of
    the parallel fit: `smooth_for_fit`, `fit_spectra`, `fit_aperiodic`; the report figure by figure:
    `participant_report_items(progress=)`), tool 0 (the turning sign on every step line, GSSC's combinations in step 3).
    **The text of a bar is never cut** on a narrow page: its row wraps (`flex_flow='row wrap'`), the text goes under the
    bar below `PROGRESS_TEXT_MIN` (180 px) and wraps as a block.
  - **Details blocks** (2026-11-04): a `<details>` of a Markdown cell opens with the line `UI.details_open(title, hint)`
    returns (a box with a bold title and *(click to open)*, otherwise nothing shows that the small arrow can be clicked),
    written out since a Markdown cell cannot call Python, then a blank line. Guarded by `tests/test_ui_lib.py`. The HTML
    reports keep their own style, and so do the blocks tool 0 builds inside its steps.
  - **No button that only reveals widgets**: a section builds itself once the step it needs is done (tool 4's
    model, adopted by tools 2 and 3); until then it shows `UI.waiting_html(n)` (*Complete section n first.*), and
    a change upstream puts the sections after it back on hold (`invalidate_after`). (*Choose another…* is not one:
    it opens a file list, for a choice most users never have to make.)
  - Guarded by `tests/test_ui_lib.py`: every page imports `ui_lib`, opens on `# Tool `, uses no `info` button and
    the same section rule; every page but 1bis has the Recent studies row and remembers its study folder.
- **Shared computation libraries (`tools/*_lib.py`)**: the computation of the batch tools lives in libraries
  that the batch notebook and tool 0 both import (the tool-0 redesign, 2026-10-09 → 15), so tool 0 shows the
  batch tools' numbers by construction and a fix reaches every tool at once. **Edit the library, never a
  notebook**; a library holds functions and constants only (no widget, no file picker), the notebooks keep the UI,
  the run loops, the writes, the reports and the Skip / cumulative logic.

  | Library | Computation of | Imported by |
  |---|---|---|
  | `edf_io_lib` | EDF reading (header parser, channel types, hypnogram length rule, scored-event chain, context channels), the custom stages (*Study configuration*) and the hypnogram (`draw_hypnogram`) | 0 to 7, 1bis, 5bis, and every library below |
  | `recording_lib` (+ `brainvision_lib`, `curry_lib`) | one way to read a recording of any format (*Recording formats*) | 0 to 7, `edf_io_lib`, `macrostructure_lib`, `autoscoring_lib`, `channel_check_lib` |
  | `study_files_lib` | no EDF reading: the list of the recordings, the names registry `config_param/file_names.json` and the choice of the companion suffixes (*Hypnogram-suffix auto-detection* below) | 0 to 9 |
  | `autoscoring_lib` | tool 3bis step 1 (GSSC, YASA, SleepFM scoring, EEG reference, agreement, figures) | 0, 3bis |
  | `sleepfm_lib` | SleepFM-Clinical (model download / location, input montage, inference) | `autoscoring_lib` (3bis) |
  | `autoscoring_compare_lib` | tool 3bis step 2 (Score_EDF's alignment, recalibrations, agreement, figures) | 3bis |
  | `macrostructure_lib` | tool 5 (`METRICS` registry, `compute_recording`, night report) | 0, 5, 5bis |
  | `quality_lib` | tool 6 (channel metrics, flags, hypnospectrogram colour rule, figures) | 0, 6 |
  | `identical_channels_lib` | page 6bis (a recording read once, its distances kept, the thresholds applied, tables, figures, reports, study summary; the rule is `channel_check_lib`'s) | 6bis |
  | `preprocessing_lib` | tool 7 (preprocessing, flagging methods, tables, heatmap) | 0, 7, `qc_rejected_epochs_lib` |
  | `autoreject_lib` | tool 8bis (channel-first then epoch rule, decision tables) | 0, 8bis |
  | `spectral_lib` | tool 9 (PSD, specparam fit, band measures, aggregates, report pieces) | 0, 9 |
  | `qc_rejected_epochs_lib` | tool 8 (montage, detail panel, recomposed decision) | 0, 8, 8bis, 9 |
  | `participant_selection_lib` | the exclusion registry and the participant selector | 5 to 9 |
  | `ui_lib` | no computation: the look of the Voila pages (*Voila page conventions* above) | every Voila tool, `participant_selection_lib` |

  The code was moved **verbatim**; the lines lifted out of a run loop became small functions whose progress
  and log lines are callbacks (`status`, `warn`, `progress`) and whose fatal paths raise (e.g.
  `preprocessing_lib.StepFailed`). Each move was proven output-neutral by **`tests/refactor_check.py`**
  (every file the chain writes, before / after, both datasets, plus `tests/outside_chain.py` for the tools and
  options the chain does not run): use the same check for any later move. Since phase 6 of
  `tools/plan_brainvision.md` (2026-11-18) the reading blocks of tools 2, 4, 6 and 7 and `quality_lib`'s custom-stage
  helpers import `edf_io_lib` (they were copies the Curry generators rewrote; proven output-neutral by
  `refactor_check`); **`tests/test_edf_io_sync.py`** checks that no copy comes back and that the few kept on purpose (tool
  1bis's `detect_encoding`, tool 7's `load_events`) stay identical. `tests/chaincache.TOOL_DEPS` lists the libraries each tool of the chain
  imports, so a library edit reruns the right part of the chain. The details of each library are in its tool's
  section (*Shared library* paragraph).
- **Custom EDF header parser + sampling-frequency derivation**: EDF headers are read with a hand-written
  binary parser (robust to encoding/header edge cases, **never** used for signal data).
  `sampling_frequency = samples_per_record / duration_data_record` (the per-channel 8-byte field is the
  *number of samples per data record*, not the rate, the two coincide only when `duration_data_record == 1 s`).
  Kept as a string to preserve `sorted(set(...))` grouping. **One copy, in `tools/edf_io_lib.py`** (tool 1's
  parser plus tool 0's optional `fallback_encoding`, off by default), imported by tool 1 (Voila and both batch
  scripts, phase 8 of the tool-0 redesign), tool 0 and tool 2 (an import since phase 6); tool 1bis keeps its
  `detect_encoding` (plus its own short reader of the identity fields), **kept identical by `tests/test_edf_io_sync.py`**. (Tool 1 carries the worked EDF+ examples.) Trap kept as is in every copy: the
  per-channel `reserved` list overwrites the global 44-byte `reserved` field (EDF+C / EDF+D), so the parser
  never returns the EDF+ type.
- **MNE EDF signal loading pattern**: when actual signal is needed, load with
  `mne.io.read_raw_edf(..., preload=False, include=list(remap.keys()))`, `include=` evaluated **at read
  time** (not a lazy `pick` afterwards) to avoid MNE's partial-read `AssertionError` when the highest-rate
  channel is excluded and to preserve the native EEG rate, then `drop_suffix_duplicates(raw)` and
  `raw.rename_channels(adapt_remap_dict_to_suffixes(raw, remap))`. The two helpers handle MNE ≥ 1.8's
  `-0`/`-1` suffixes on duplicate channel names. Shared by tools 6, 7 and `edf_io_lib.read_eeg_raw`
  (tool 0) (tool 7 documents the full rationale and its channel-deselection delta).
- **Path comparison normalization (`os.path.normcase`)**: whenever two filesystem paths, stems, or
  filenames are compared as strings (equality, `in`, `.isin()`, set/dict membership) **and the two sides
  can come from different sources** (one from disk, one from a stored TSV/JSON/widget), both sides are
  wrapped in `os.path.normcase(...)` **at the comparison only**: the stored/displayed value keeps its
  original case. On Windows this removes drive-letter case and `/`↔`\` mismatches (a no-op on POSIX).
  Applied across the skip/merge filters, EDF and hypnogram lookups, participant-id matching, and
  hypnogram-suffix matching of every tool that mixes disk paths with stored configuration.
- **Rejected-data policy: compute everything, flag what is rejected, leave it out of the outputs**:
  a rejected participant, epoch or channel is **never** skipped by a downstream tool. Every tool computes
  on the whole database and marks what is rejected with a column; only the **outputs** (descriptive
  statistics, group figures, per-participant figures) use the non-rejected data. Any exclusion can thus
  be revisited without reprocessing. **Tool 5 is outside this policy on purpose**: it extracts the raw
  macrostructure of every recording and knows nothing of exclusions (no column, every participant in its
  figures); tool 5bis takes the decisions from its table and is where they are shown (its selection files,
  its report, the registry). The boundary for the processing tools 6 to 9:

  | Level | Content |
  |---|---|
  | per-epoch tables (tool 9 `_bandpower_epoch`, `_aperiodic_epoch`, `_periodic_peaks`) | **every** epoch and channel, with `in_scope`, `rejected`, `channel_dropped` |
  | per-participant × stage aggregates (tool 9 `_spectral_stage`, `_aperiodic_stage`, `_psd_stage`) | computed over the **kept** epochs (in scope, not rejected), for **every** channel (`channel_dropped` flags the dropped ones), with `n_epochs_rejected` / `n_epochs_out_of_scope` (the latter is 0 with current decisions, which cover every epoch: it counts the out-of-scope epochs of decision tables written before 2026-10-05) |
  | database tables (`global_*.tsv`, workbooks) of tools 6, 7, 8, 8bis, 9 | **every** participant, with `participant_excluded` / `participant_exclude_reason` (named so to stay distinct from tool 6's per-channel `exclude`) |
  | database figures / statistics (tool 6 / 9 database reports, tool 7 `global_rejection_by_stage.tsv`, tool 8bis bar plot) | non-excluded participants and kept channels only; the excluded ones are named |
  | an excluded participant's own report | still written, with a red `EXCLUDED: reason` banner (`excluded_banner_html`) |
- **Participant exclusion registry (`<study_folder>/config_param/participant_exclusions.tsv`)**: one row
  per decision, `file_id, source, decision, reason, comment, decided_at`, written through
  `tools/participant_selection_lib.py` (a shared module, deliberate exception to the duplicated-helpers
  rule like `qc_rejected_epochs_lib`, imported with the cwd-independent probe `cwd`, `cwd/tools`,
  `dirname(cwd)/tools`, `cwd/../tools`). Sources: `5bis_criteria` (5bis Validate, replaced as a whole at
  each validation), `5bis_manual` (5bis Section 3, one decision per participant), `7_manual` (tool 7
  editor), `8_manual` (tool 8 button), `8bis_auto` (event-count threshold, every channel dropped, or every
  reference-stage epoch rejected; a re-run replaces the participant's rows, so it can lift an exclusion).
  **Each tool rewrites only its own rows** (`write_registry_rows(folder, source, rows, replace_ids)`).
  **A decision belongs to the study or to a run of tool 7** (2026-11-04): `STUDY_SOURCES` (5bis: decided on the
  macrostructure, before the preprocessing) hold for the whole study, forced inclusions included; `RUN_SOURCES` (`7_manual`,
  `8_manual`, `8bis_auto`: decided from tool 7 on) carry the suffix of their run (`8bis_auto_v2`, no suffix for the
  first run, so a study with one run reads and writes what it always did). `effective_status(registry, run='')` keeps the
  study's rows and the run's own (`rows_of_run`): a tool on a run ignores the others, the tools with no choice of run
  (0, 5bis, 6) read the first run. One file, so the decisions of the runs can be compared side by side.
  `decision` is `exclude`, or `include` = a **forced inclusion**, written only by 5bis's manual editor
  (comment required): it overrides every exclusion. **Effective status** (`effective_status`): forced
  inclusion → included, else any exclusion → excluded with the reasons joined as `source: reason | …`,
  else included. Ids compare through `id_key` (normcase). Absent file, header-only file or 0-byte file →
  nobody excluded, no warning. An unreadable registry → everyone included + a `⚠` warning, and
  `write_registry_rows` **refuses to overwrite it** (decisions it could not read). Writes are atomic
  (temporary file + `os.replace`). The study folder is the one holding `derivatives/` + `reports_*/` (the
  output folder of tools 5 / 7, by default their study folder, the study folder of tool 6,
  `find_data_folder` from the preprocessed-epochs folder for tools 8 / 8bis / 9; see *How to run → Study folder
  layout*). **A decision taken after a tool ran reaches its tables at its next run**: run it again
  with *Skip already processed* ticked (nobody is reprocessed, the database tables are rebuilt with the
  current registry, tool 7 included when it has nobody to process), or tool 9's *Re-aggregate only*.
  **Stale-table warning** (tools 6, 7, 8bis, 9): at scan / load, `tables_out_of_date(status, *tables)` compares what
  the tool's database table says (`participant_excluded`, `participant_exclude_reason` of each `file_id`; 6
  `quality_summary.tsv`, 7 `global_epoch_rejection.tsv`, 8bis `global_autoreject_summary.tsv`, 9
  `global_spectral_stage.tsv`) with the effective status for its run and, when they differ, shows an orange box
  (`stale_tables_html`) saying how to refresh (Run with Skip ticked, or Re-aggregate only for tool 9). The **contents**
  are compared, not the dates (2026-11-04): a decision on another run does not concern these tables, a decision of 5bis
  concerns every run, a decision lifted since then gives no alert. A table absent, unreadable or without the columns:
  nothing to compare. Not shown while the registry is unreadable (its own warning is). `write_registry_rows` **leaves the
  file untouched when the rows it would write equal those recorded** (same `file_id, decision, reason, comment`; the
  original `decided_at` is kept).
- **Runs of tool 7 (`study_files_lib`, 2026-11-04)**: a run = `derivatives/preproc_epo<suffix>/` +
  `reports_preproc<suffix>/`, the first one without a suffix. To run the analyses with other parameters (or another channel
  configuration, chosen with *Choose another…*) and keep what exists: tool 7's *New version*, nothing to rename by hand.
  **The suffix** is read from the epochs folder (`run_suffix`: `preproc_epo_v2` → `_v2`, `''` for a folder named otherwise);
  the next one is proposed by `next_run_suffix` (the first `_vN` from `_v2` with no folder and not named in the registry,
  `runs_in_registry`: a run deleted by hand must not hand its exclusions to a new one); a typed one goes through
  `run_suffix_from_text` (letters, digits, `-`, `_`, `MAX_RUN_SUFFIX` = 20 characters: it goes into folder names).
  **The next tools follow**: every output carries the suffix.

  | Tool | First run | Run `_v2` |
  |---|---|---|
  | 7 | `derivatives/preproc_epo/`, `reports_preproc/` | `derivatives/preproc_epo_v2/`, `reports_preproc_v2/` |
  | 8bis | `derivatives/rejection_auto/`, `reports_rejection_auto/` | `derivatives/rejection_auto_v2/`, `reports_rejection_auto_v2/` |
  | 8 | `derivatives/rejection_manual/`, `reports_rejection_manual/` | `derivatives/rejection_manual_v2/`, `reports_rejection_manual_v2/` |
  | 9 | `derivatives/features_spectral/`, `reports_features_spectral/` | `derivatives/features_spectral_v2/`, `reports_features_spectral_v2/` |

  `epoch_folders` lists the runs **the most recent first** (the date of their latest `*_all-epo.fif`), the menu of tools 7,
  8, 8bis and 9 pre-chooses it. `decision_folders` lists **only the decisions of the run** (exact name, suffix included:
  decisions made on other epochs must never be pre-chosen), *Choose another…* stays possible. Tools 5, 5bis, 6 and 0 know
  no runs (their outputs do not depend on the preprocessing; tool 0 computes its own chain). **Folders renamed by hand**
  (`preproc_epo_v2` with its decisions in `rejection_auto`): the run is recognised, its new decisions go to
  `rejection_auto_v2`, the former ones stay reachable with *Choose another…*, their registry rows stay the first run's.
  Nothing is migrated.
- **Participant selector (`ParticipantSelector`, tools 5, 6, 6bis, 7, 8bis, 9)**: replaces the one-checkbox-per-
  participant lists (unreadable on a large database). Mode **All participants** / **Subset only**; in
  subset mode an **add box** (`Combobox`, autocompletion offering only the participants not selected yet,
  validated on Enter) feeds a **tag box** (`TagsInput`: shows the subset, `x` removes; an unknown typed id is
  removed and named), plus a **paste-a-list** field and a **Show participant list** toggle (every id with its
  status: processed / not processed / excluded + reason; a click adds it). `TagsInput`'s own autocompletion
  is not used: its validator rejects any value outside `allowed_tags`, so that list cannot shrink as ids
  are picked. **Skip already processed** applies to a subset too: when the subset holds already-processed
  participants and Skip is ticked, an **orange box** names those that will NOT run and says to untick Skip
  (repeated at the top of the run log). A summary line gives `N participants, M already processed, K
  excluded → R will run`. Excluded participants stay selectable: they are processed like the others. Tool
  8 (one participant at a time) keeps its dropdown. In tool 7 the per-participant channel checkboxes move to
  a per-participant **editor** (see §7).
- **Skip + cumulative-merge workflow**: processing tools decouple folder selection from running, show an
  "N / M already done" info line, offer a **"Skip already processed"** checkbox (on by default), and write
  outputs with **merge/replace** semantics (rows for the items processed this run replace their previous
  rows, all others kept) so the tables stay the full cumulative dataset across runs. Aggregated summary
  files are regenerated from every per-item file present, not just the current run. Shared by tools 1, 2,
  6, 7 (and the hypno/event variants), each keyed on its own identifier (`path`, participant id, `file_id`).
  - **Interruption-safety (the skip gate requires data, not just a report)**: an item is skipped only when
    **both** its human report **and** its durable per-item data are on disk. If exactly one is present
    (run interrupted between the two, or a manual delete) the item is **reprocessed** and a `⚠` mismatch
    warning is surfaced (tool 6: in the loop output + the folder-selection info line, tool 7: in the
    Section 3 participant-loading `load_info`). Per-item data is written **before** the report so
    "report ⇒ data" always holds going forward, and every cumulative/aggregated table is rebuilt by
    **globbing the per-item files on disk**, never from an in-memory list keyed on the current run's
    `attempted_ids`. This closes the failure where an interrupted-then-skipped item's rows were lost
    forever. Tool 5 markers: `{file_id}_sleep_metrics.tsv` + `{file_id}_macrostructure_report.html`. Tool 6
    markers: `{file_id}_quality_metrics.tsv`. Tool 7 skip marker: `{file_id}_epoch_channel_rejection.tsv`
    (the per-(epoch, channel) TSV (gated so files processed by an older version, which lack it, are
    reprocessed and back-filled, its `global_epoch_rejection.tsv` is globbed from disk like
    `global_rejection_by_stage.tsv`, excluding the global file itself since it shares the
    `_epoch_rejection.tsv` suffix, and the per-file `_epoch_channel_rejection.tsv` is *not* concatenated
    globally) per-file only).
  - **Only what was made with the current settings (tools 6, 7, 8bis, 9, 2026-11-06)**: with *Skip* ticked, a participant
    already processed with other settings is not skipped silently, and is not reprocessed on its own either: a Voila page
    restarts at its defaults at each launch, so that would overwrite a study. At the click on Run, **before any analysis and
    any output**, the tool compares what each participant chosen recorded with the page (candidates from the disk: the
    selector's list may date from the Scan). The comparison reads what the tools wrote, never the signal, and is done again
    at each click.
    - **A difference stops the run and asks, in its log** (`ParticipantSelector.ask_other_settings`): a box
      (`other_settings_html`) lists `(setting, recorded, this run)` rows grouped by identical values (`group_differences`,
      `DIFFERENCES_SHOWN` lines, `UI.MISSING_SHOWN` names), then three answers, each valid for this run only:
      `btn_redo_other` *Reprocess N participant(s)* (`+ run the K new one(s)`), `btn_keep_other` *Keep them, run the K new
      one(s)* (without a new one: *only rebuild the tables*, Run with Skip stays the way to carry a registry decision into
      the tables), `btn_use_recorded` *Use the recorded settings*. The box sits under the progress bars, possibly below the
      window: `run_note`, beside Run, says an answer is needed. Each page empties it and resets its bars at the start of a
      Run (`Done.` and a full bar stayed above *Nothing has run yet*).
    - **The end of the log** names those made again (`Made again (other settings): …`, `other_settings_list`) or kept
      (`kept_line`). It says *the tables mix settings* (and the box *Keeping them mixes settings*) only when someone else has
      this run's settings, already processed or about to be (`keeping_mixes_settings`); otherwise *with their recorded
      settings*.
    - **No record to compare is no difference**: an output written before its record stays skipped, without a box, and the
      log counts it in an `ℹ️` line. An unreadable record does appear in the box. The comparison never fails the run: a
      failure on one participant is an unreadable row, a failure of the whole pass a `⚠`.
    - **Unchanged**: *Skip* unticked and tool 9's *Re-aggregate only* are explicit requests, they ask nothing. The `R will
      run` of the selector does not count the settings, which can still change after the Scan.
    - **Each tool's comparison is in its library**: `quality_lib.settings_differences` (§6), `preprocessing_lib.settings_differences`
      (§7), `autoreject_lib.settings_differences` (§8bis), `spectral_lib.computation_differences` + `aggregation_differences`
      (§9). **A new setting of these tools must be recorded additively and added there**, or it is silently skipped again.
    - **Use the recorded settings** launches nothing: it puts the widgets back to the recorded values
      (`PSL.put_back`), says what changed and what could not be put back (`recorded_settings_html`, `show_recorded_settings`,
      a note beside Run), and the user clicks Run again; the comparison remains the safeguard. Typical case: reopening a
      study made with non-default settings to add participants. Among mixed participants, the **most frequent set**
      (`PSL.most_frequent_settings`, at equal count the first in participant order, the message says `27 of the 30`). Each
      tool reads its record with its `recorded_settings` and sets its own widgets (`put_back_recorded_settings`, in the
      notebook). Three things do not follow the vote, because a record does not keep all that was ticked: the stages of 8bis
      and 9, the event method and event types of 8bis (their **union**: a record only keeps what the participant has in
      its file; what no processed participant has stays as it is on the page), and the resampling of tool 6 (put back as
      soon as one participant used it: `none` may only mean that the file was already at the target rate). No filling at the
      Scan (the widgets would change unasked, erasing what was just typed), no permanent button.
    - **What follows tool 7**: `SF.preproc_fingerprint(sidecar_path)`, a short SHA-256 of a **fixed list** of the sidecar's
      keys (`PREPROC_SETTINGS`: without `sfreq_hz`, `file_id`, `custom_stages`, so that a key added later does not shift
      the fingerprints). Running tool 7 again with the same settings gives the same one: same flags, nothing out of date.
      Recorded by 8 and 8bis (column `preproc_fingerprint` of their decision record, `SF.recorded_preproc_fingerprint`) and by 9
      (key of `_spectral_settings.json`). `SF.preproc_changed` needs a fingerprint on both sides, so no alert and no massive
      reprocessing after the update. 8bis and 9 ask, 8 only warns. Limits: it follows the settings, so an EDF or a
      hypnogram replaced under the same name is not detected; a record written from a sidecar older than the keys
      `reference` / `manual_events` / `hypnogram_file` differs once when tool 7 is run again with the same settings.
- **Lenient JSON loader**: every read of a config JSON parses strictly first and, on failure, repairs a
  single trailing comma before a closing `}`/`]` (a common hand-edit mistake) before retrying. Shared by
  the config readers of tools 2 and 4.
- **Names registry (`config_param/file_names.json`, `study_files_lib`, 2026-11-03)**: each tool notes the
  names it wrote (or read), so the later tools follow a name the user changed. One JSON object, one key per
  name: `{"value": …, "tool": "3", "saved_at": "YYYY-MM-DD HH:MM:SS"}`. Keys today: `hypnogram_scored` (the
  raw export tool 3 read) and `hypnogram_remapped` (the suffix tool 3 wrote), written at *Save files*;
  `hypnogram_gssc` / `hypnogram_yasa` / `hypnogram_sleepfm` (tool 3bis, each model that wrote at least one
  hypnogram in the run); `hypnogram_rescored` (tool 0, the list of the rescored suffixes saved); `channel_config`
  (tool 2, at *Preview & Save*) and `event_remap` (tool 4, at *Preview & Save*), a path; `sleep_metrics_table` (tool 5,
  only when the table is outside its default place: an output folder other than the study folder, then kept up to date,
  so the chain's outputs gain no file); `preproc_output` (tool 7, the same rule, its output folder, for tools 8, 8bis, 9);
  `event_files` (tool 4, at *Preview & Save* or *Save the declaration*): the **event files of the study**,
  `{"txt": suffix or null, "csv": suffix or null, "xml": true/false, "summary": suffix or null}` (scored-event text
  export, event CSV, `<recording>.XML`, Profusion summary export of tool 5's lights). Read by
  `declared_event_files(names)` (None without a declaration) and `declares_no_events(declared)`: tools 4, 5, 7 and 0
  look only for the kinds declared, with the suffix recorded, before their detection rule; a kind declared absent is
  not looked for even when a file exists, and its suffix field and messages are hidden (*Event sourcing → Declared
  event files*). **No declaration = every kind looked for, as before.**
  A path is relative to the study folder when inside it, else absolute
  (`path_to_record`). Written only
  when a tool really writes its files, never at a scan. The rules of the exclusion registry: each tool rewrites
  only its own keys (`write_names(study, tool, values)`), an unchanged value keeps its date and the file is not
  rewritten, absent / empty = nothing recorded and no warning, unreadable = a ⚠ under the suffix, the detection
  rules below, and the file is **never overwritten**; atomic write. Read by `load_names(study)` /
  `recorded(names, key)`.
- **Hypnogram-suffix auto-detection** (one rule, `study_files_lib`, since 2026-11-03; tools 0, 3, 3bis, 5, 6,
  7): on folder selection, the `.txt` files of the study are scanned, the
  candidate suffixes counted by `companion_suffix_owners(recordings, files)`, and the suffix menu filled
  (*Voila page conventions → Suffix menus*: every suffix with its number of files, the pre-choice selected, the
  recordings missing it named under it). A file counts for the
  recording with the **longest** name it starts with (`10_hypno.txt` belongs to `10`, never to `1`: the former
  per-recording prefix test gave recording `1` a false suffix `0_hypno.txt`, which could win on a small study
  with ids 1, 2, 10, 20). The folder is not compared, since tools 5, 6 and 7 find a hypnogram anywhere in the
  study by its file name. The pre-choice is `pick_hypno_suffix(counts, intent, names, own_outputs)`:
  1. **the name recorded** for the intent in the names registry, when files with it exist;
  2. else the detection rule on the candidates left after setting aside: the `event` / `summary` / `studylog`
     exports; the **hypnograms the toolkit writes** (the names recorded by tools 3bis and 0, the default names of
     tool 3bis, current `_hypno_<algo>.txt` and former `_hypnogram_<algo>.txt`, and any suffix ending in
     `_rescored.txt`, tool 0's); the tool's own outputs (`own_outputs`: tool 3bis's three output suffixes, tool
     3's output suffix); for intent `scored`, the remapped hypnograms (recorded, `_hypno_remapped.txt`,
     `_Hypnogram_remapped.txt`); for intent `expert`, the raw export recorded by tool 3. Intent **`expert`**
     (tools 0, 3bis, 5, 6, 7: the hypnogram remapped by tool 3) = the **longest** among the candidates found for
     ≥ 50 % of the most frequent one (the more specific version; the threshold is computed within the candidates
     left, so a numerous export cannot disqualify a partially remapped hypnogram), count breaking ties. Intent
     **`scored`** (tool 3: the raw export of the scoring software) = the most frequent, the shortest on ties;
  3. nothing left (only exports, or only automatic hypnograms beside the recordings): **no pre-choice**, an
     orange note (`choice_notes`). Tools 5, 6, 7 and 3bis leave the field empty (3bis then scores without
     comparison), tool 3 puts back its default `_Hypnogram_Export.txt` (an empty field would read every `.txt`).
     Running the chain on an automatic hypnogram stays possible, by choosing its suffix by hand.

  Set aside from the **pre-choice only**: the menu keeps every `.txt` suffix found with its count, so a
  mis-detection stays visible and correctable by hand. A recorded name is noted under the
  field (*Pre-chosen: the name recorded in config_param/file_names.json*). Why the exports: Curry and Profusion
  write `*_ScoredEvents_Export.txt` (24 characters, longer than `_Hypnogram_remapped.txt`), `*_Summary_Export.txt`
  and `*_StudyLog_Export.txt` beside the hypnograms; read as a hypnogram, an event export makes `np.loadtxt` fail
  with a *column count changed* error. Excluding these words rather than requiring `hypno` leaves the hypnogram
  naming free. Why the toolkit's hypnograms (user report, 2026-11-02): tool 3 took `_hypnogram_gssc.txt` (19
  characters) over `_Hypnogram_Export.txt` (21), the other tools `_Hypnogram_remapped_rescored.txt` over
  `_Hypnogram_remapped.txt`. The same `event` convention, opposite polarity, in tool 4 (`"event" in name`: it
  *wants* the export). The event TXT / CSV suffixes (tools 0, 5, 7) use `select_event_suffix` (the most frequent,
  the shortest on ties), and tool 5 detects its `*_Summary_Export.txt` suffix the same way among the `.txt`
  whose name contains `summary` (lights off / on, §5).
  **Output names: a study keeps its names** (`output_suffix(names, key, counts, new, former)`). The short
  defaults of 2026-11-03 (tool 3 `_hypno_remapped.txt`, tool 3bis `_hypno_<algo>.txt`, instead of
  `_Hypnogram_remapped.txt` / `_hypnogram_<algo>.txt`) apply to a new study only: tools 3 and 3bis propose the
  recorded output suffix, else the former default when files with it exist, else the new one (otherwise a rerun of
  tool 3 on a study already processed would write a second remapped copy under the new name).
- **Event sourcing (TXT-first / CSV / XML-fallback)**: scored events are read via a shared `load_events()`.
  **Tool 4 (`4_remap_events_edf*`)** reads three Compumedics companions in priority order: the
  `*_ScoredEvents_Export.txt` **text export** (the "classic" Profusion/Curry French export: UTF-16-or-UTF-8
  comma-separated, **no header**, clock-time + `M:SS[.s]` duration, BOM-sniffed and parsed inline by
  `load_events_from_txt`), then the event CSV
  (`Name, Start, Duration`, default suffix `_event_xml.csv`), then the `<ScoredEvents>` of the `*.edf.XML`
  (`CMPStudyConfig`). Two editable, auto-detected suffix fields (**TXT suffix** + **CSV suffix**).
  `load_events(edf, txt_suffix, csv_suffix)` returns `(list-of-(name, start, duration), source∈{txt,csv,xml})`.
  For the `.txt` the harmonization scan needs **only the names**, so Start/Duration are left `NaN` (no EDF
  header read). The recording-start datetime (`read_edf_start_datetime`, EDF header offsets 168/176) is read
  **only** by the 1bis consistency check to convert the text-export clock times to seconds. A BrainVision or
  Curry study takes the same chain (its companions sit beside the recording, *Recording formats*).
  **Tool 7 (`7_preprocessing*`)** uses the **same TXT-first / CSV / XML-fallback** `load_events()`, but
  returning a `Name/Start/Duration` **DataFrame** (its `compute_event_epoch_mask` consumes a DataFrame).
  Crucially (unlike tool 4's harmonization scan, which needs only the event *names*) tool 7 flags an
  epoch by the event **onset (`Start`)**, so its `.txt` branch **reads the recording-start datetime
  (`read_edf_start_datetime`, EDF header offsets 168/176) and converts the export's clock times to real
  seconds** (`_events_df_from_txt`). A `.txt` present without a readable start datetime is skipped in favour
  of the CSV/XML companions. Two editable, auto-detected suffix fields (**Event TXT suffix** +
  **Event CSV suffix**). `load_events(edf, txt_suffix, csv_suffix)` returns `(DataFrame, source∈{txt,csv,xml})`.
  A BrainVision or Curry recording takes the same chain: its start comes from `read_start_datetime` (any format: the
  `.vmrk`, the `.dpo` to the millisecond, *Recording formats*).
  **Tool 0** imports tool 5's copy of the chain from `edf_io_lib` (TXT → CSV → XML, DataFrame with real
  onsets, + the `Desaturation` column), labels translated with `event_remap.json` for display.
  **Tool 5** uses tool 7's chain (TXT → CSV → XML, DataFrame with real onsets), whose `_events_df_from_xml`
  gains an **additive `Desaturation` column** (the XML `<Desaturation>` depth in %, NaN elsewhere) for the ODI
  threshold: tool 7 is unchanged. Since the tool-0 redesign (phase 3) tool 5 imports this chain from
  `edf_io_lib` (through `macrostructure_lib`); its former copy was identical, checked function by function.
  **A file found but not read is said** (code review of 2026-10-24, #10, done 2026-11-19): `load_events(…, warn=None)`
  (edf_io_lib, tool 7's copy, tool 4's own) keeps its fallback, and each companion found but not used gives its reason:
  *unreadable (Type: message)*, *no event line in the expected format* (TXT), *no Name / Start / Duration columns* (CSV),
  *no <ScoredEvent>* (XML), *not read: the recording start is unknown (or the recording was paused)* (TXT), a
  `_manual_events.tsv` *unreadable: the manual annotations are left out* (one emptied in tool 8, header only, says
  nothing). The reasons are joined in **one line per recording** that ends with what was read instead (*events read from
  `<file>` instead* / *no scored event read*), given to `warn`, else to the `logging` module. The value returned is
  unchanged and nothing is said when every file found is read, so a study whose files are readable keeps every output.
  Where the line goes: tool 7's run log (`[id] ⚠ …`) and *Count affected epochs*; tool 0's loading notes and step 6;
  tool 5's checks table (`event_file` warning, §5); tool 4's Scan log and `failed_event_read.tsv` (§4). Tool 4's loader
  follows the fallback of the others since then: a TXT without an event line (formerly kept as an empty list, 0 label,
  while tools 5 and 7 read the CSV, whose labels could then miss from `event_remap.json`) passes to the next file, and
  an XML without `<ScoredEvent>` gives no event.
  - **Declared event files (2026-11-12, `tools/plan_brainvision.md` phase 4 bis)**: tool 4 declares which kinds of
    companion the study has (*Names registry*, key `event_files`), so that a study with a text export only, or with
    no scored events at all, gets no message about the others. `event_companion_paths(edf, txt_suffix, csv_suffix,
    xml=True)` and `load_events(…, xml=True)` (edf_io_lib, tool 4's and tool 7's copies identical,
    `tests/test_edf_io_sync.py`) do not look for a kind given as a `None` suffix or `xml=False`; tool 5 passes
    `compute_recording(…, evt_xml=…)`. **Tool 4** (Section 1, under the inputs): *Event files of this study* = four
    boxes (*TXT export*, *CSV*, *XML*, *Summary export (lights)*), pre-ticked from the declaration saved, else from
    the files found (ticked = at least one recording has one; the counts are shown); a suffix field shows only for a
    box ticked (the summary export has its own field and menu); a box unticked while files exist is warned about.
    Saved with the mapping at *Preview & Save*, or alone with **Save the declaration** (a study without scored
    events: every box unticked, then save; its Scan then says *nothing to scan*). The Scan and the 1bis check read
    only the kinds ticked. **Tools 5, 7, 0**: the suffix recorded is pre-chosen; a kind declared absent is not looked
    for and its field is hidden (tools 5 and 7 say which kinds are left out). A study declared without scored
    events: tool 7 hides its *event* method (*no scored events in this study (declared in tool 4): the event method is
    not available*), tool 5 shows that line instead of its *no event_remap.json* warning and its checks table reads
    *no scored events in this study (declared in tool 4) - event indices are NaN*; tool 0 says it on its loading line.
  - **Event-onset sidecar (`{file_id}_event_onsets.tsv`, tool 7 → tool 8)**: alongside the per-epoch event
    flags, tool 7 persists the **onset of every scored event** that maps to a canonical type, columns
    `type`, `onset_s` (seconds from recording start), `duration_s`, via `build_event_onsets(events_df,
    event_remap)`. Tool 8 otherwise only has per-epoch booleans and could not place a marker *inside* an
    epoch. With this file its per-epoch montage draws each onset as a labelled vertical line **without
    reloading the raw recording** (`load_event_onsets`, non-fatal when absent). Counts **all** mapped events
    (not just the flagging-selected types), like `build_event_counts`. **Optional/additive**: no events → no
    file, every other output byte-identical. It is a **montage companion**, so (like `{file_id}_context-epo.fif`)
     it is written to the **preprocessed-epochs dir next to the `.fif`** (`derivatives/preproc_epo/<subtree>/`), *not* to
    `reports_preproc/`: tool 8 loads its companions from the fif's folder and never reads the reports
    tree. Format-agnostic.
  - **Manual annotations (`{file_id}_manual_events.tsv`, tool 8 → optionally back into tool 7)**: events a
    reviewer adds by hand in tool 8's navigator (a micro-arousal the scorer missed…). Written **beside the
    recording**, i.e. in the **data tree next to the scored-event companions** (`{id}_event_xml.csv`,
    `{id}_ScoredEvents_Export.txt`) (*not* in `derivatives/`) because an annotation belongs to the
    **recording**, not to one tool-7 run: it must survive a reprocess and be findable by any tool reading
    events. Tool 8 never touches the scored companions and never writes into `{id}_event_onsets.tsv`
    (tool-7 output, and a reprocess would erase the annotations). It is a **sibling file** whose first three
    columns are **exactly** `_event_onsets.tsv`'s (`type`, `onset_s`, `duration_s`) so the two concatenate,
    followed by `epoch_idx`, `epoch_number`, `clock_time`, `stage`, `comment`, `source` (`manual_tool7`) and
    `created_at` (`qc_rejected_epochs_lib.MANUAL_EVENT_COLUMNS`, I/O via `load_manual_events` /
    `save_manual_events`, both non-fatal, written on **every add/delete** so a dying Voila session never
    takes an annotation with it). Onset-only like the scored flagging (`duration_s` = NaN). **Tool 7 reads it
    only on request**: `load_events(..., include_manual=)` **appends** the rows to whichever source won the
    TXT→CSV→XML priority chain (source tag `csv+manual`, or `manual` alone when there is no scored
    companion): an *addition* to the corpus, never an alternative source, so the chain itself is untouched
    and `include_manual=False` (the default, checkbox `cb_manual_events` **off**) keeps every tool-7 output
    byte-identical. Manual rows carry a `Source='manual'` marker column so `augment_remap_for_manual` can
    give **only them** an identity entry in the remap (their labels are already canonical, and
    `compute_event_epoch_mask` would otherwise drop them as unknown): a *scored* label absent from
    `event_remap.json` stays unmapped on purpose, and `event_remap.json` is never rewritten. Tool 4 keeps
    its current `load_events` (it harmonizes *raw* labels): a documented extension point. Tool 0's explorer
    reads and writes the same file (`source = manual_tool0`, §0). Format-agnostic: the file is keyed on the recording's stem
    (beside the `.edf`, `.vhdr` or `.cdt`).
- **Rejection-method colour palette (single source, CVD-validated)**: the colour code for the six flagging
  methods is defined **once** in `qc_rejected_epochs_lib.HEATMAP_COLORS` (index = method code: `0 none`,
  `1 amplitude`, `2 gradient`, `3 flat`, `4 1/f R²`, `5 1/f error`, `6 event`, `7 multiple`) and duplicated
  **verbatim** in tool 7's `plot_rejection_heatmap`. 8bis and tool 0 import the lib, so they follow
  automatically. The six method hues were selected by running a colour-blind separation
  check (OKLab ΔE under simulated protan/deutan) over candidate sets: hand-made "intuitive" sets that pair
  red with orange or green with gold collapse to ΔE 1.5–3.3, whereas the retained set reaches ≈7.2: the
  best achievable for six simultaneous categories. Index 0 (`none`) stays **dark** so heatmap marks pop, and
  `multiple` is **cyan** (clearly outside the six method hues, it used to be a dark red confusable with
  `amplitude`). Six categories cannot reach the normal-vision ΔE floor of 15, so identity is **never carried
  by colour alone**: every plot ships a legend and/or method-coloured channel labels. `CTX_COLOR`
  (EOG/EMG/ECG context traces; `hEOG` / `vEOG` in the EOG teal, a label holding `EOG` is drawn at the EOG scale) deliberately
  sits **outside** the method hues (teal / olive / sienna) so a
  context trace never impersonates a rejection method. Changing the palette changes rendered PNGs (not
  byte-neutral).
- **Fixed clinical display scales for per-epoch montages (`DISPLAY_SCALE_UV`)**: the tool-8 per-epoch
  montage allocates a **fixed** µV peak-to-peak range per channel row, **per channel type**
  (`{EEG 150, EOG 300, EMG 100, ECG 1000}` µV) instead of auto-scaling to the displayed window. Auto-scaling
  made the same waveform change height from one epoch to the next, which destroys visual amplitude criteria.
  With fixed scales a 75 µV slow wave always draws at half an EEG row. Values follow clinical PSG display
  conventions (AASM ~7 µV/mm for EEG/EOG on a ~2 cm row, high-gain chin EMG, 1 mV for ECG). Each type also
  gets a **left-margin scale bar** labelled with its µV value, and the scales are echoed in the plot title.
  Traces exceeding their row **overflow into the neighbouring one** (as in a clinical viewer): amplitude is
  never clipped or hidden. The navigator exposes four editable fields (`Scale (µV/row)`) to widen a type
  temporarily. Overridable per call via `plot_epoch_montage(..., scales={...})`. **High-density montages
  change only the inches per row**, never the µV scale: `row_h` stays 1.0 in data units so
  `g = fill·row_h/type_scale` is untouched and a 75 µV slow wave still fills exactly half a row (see the
  next bullet).
- **High-density montage support (32–64 channel Curry / HD-EEG)**: every adaptation is keyed on the
  **channel count**, never on the file format (a dense EDF montage gets it, a sparse Curry one does not)
   and is **inert at or below `HD_CHANNEL_THRESHOLD` (12)**, so the 3–6 channel PSG tools render
  byte-identically. **One threshold for every display library**: `HD_CHANNEL_THRESHOLD` lives in `edf_io_lib`
  (every library imports it; `qc_rejected_epochs_lib` imports `preprocessing_lib`, so it could not live there) and
  `qc_rejected_epochs_lib` re-exports it (`L.HD_CHANNEL_THRESHOLD` in tools 0 and 8). The montage constants live in
  `qc_rejected_epochs_lib`: `MONTAGE_ROW_IN` (0.50 in/row), `MONTAGE_ROW_MIN_IN` (0.16), `MONTAGE_MAX_H_IN` (13.0),
  `N_1F_SUBSAMPLE_HD` (250), `DEFAULT_TABLE_ROWS` (8).
  - **Why it is not just a resize.** With 3 channels `reject = any channel flagged` is sound. With 32 it
    is pathological. Measured on the Curry test night (`o_S007`, 32 ch, 1314 epochs): **72.6 % of epochs
    rejected**, of which **451 (34 % of the file) are flagged on a SINGLE electrode out of 32**. Per-channel
    badness runs `CPz 59.3 %` then 12–22 % for the rest. Dropping `CPz` alone takes it to 42.3 %, and the
    tool-8bis rule (> 20 % of channels) to 19.2 %. Only **17.9 %** of (epoch × channel) *pairs* are flagged,
    and **89.4 %** of them come from the three cheap time-domain methods. Hence the channel layer below.
  - **Montage geometry** (`plot_epoch_montage`): `row_in = clip(MONTAGE_MAX_H_IN / n_rows,
    MONTAGE_ROW_MIN_IN, MONTAGE_ROW_IN)`: a no-op up to 26 rows. Label font and trace width follow
    `row_in`. Figure width 12 → 14 in above the threshold, keyed on the montage's **total** channel count
    so the figure does not resize when the displayed subset changes. **Traces as their extremes above the threshold**
    (2026-11-30, `plan_explorer_refresh` 3.6, tools 0 and 8): each trace (the window, the current epoch, the context
    rows) is drawn through `min_max_trace`, the samples that keep the minimum and maximum of each group of consecutive
    samples, in their time order, with `2 × 100 × figure width` groups across the window (about two per pixel column at
    the 100 dpi both tools show it at). The same lines to the eye (on a synthetic 64-channel montage, 5 % of the pixels
    differ, nearly all by one anti-aliasing level), about ten times fewer points at 500 Hz: the Agg drawing of a
    64-channel cap went from 1.2 to 0.35 s. The trace colours (`_epoch_channel_method`) and the boxed steepest jump are
    computed on every sample. At or below the threshold `n_groups=None`: every sample, the same plot calls as before.
  - **Channel display filter** (`select_montage_channels` + `plot_epoch_montage(show_channels=…)`):
    `all` / `flagged only` / `flagged + neighbours` / `worst N by p-p` / explicit list, always returned in
    **file order** (never re-sorted by badness, so the spatial reading survives). The title states
    `showing X/Y channels` whenever a subset is drawn: a hidden channel is never silent. Default
    `flagged` above the threshold, `all` below. `show_channels=None` is a plain gather over every channel,
    numerically identical to the former code.
  - **Detail panel** (`plot_epoch_detail`): unflagged channels collapse from one grey line each into a
    **p5–p95 band + median** (readability *and* legend size). Flagged-channel legend entries are capped at
    12 + a `… +N more` proxy. **The metric table is HTML beside the figure since 2026-11-13** (phase 5 bis,
    `epoch_metric_table_html`): every channel in file order, the value over its threshold in red bold and the channel name
    too, a header that stays, a box that scrolls past `DETAIL_TABLE_HEIGHT_PX` (340). Drawn in the figure, a 64-channel
    table had to be cut to the breaching channels + `table_rows` worst ones (tool 8's *Table rows* field, now removed;
    `table_rows` and `DEFAULT_TABLE_ROWS` stay, ignored: they served the Curry twin of tool 8, removed in phase 6). The values are computed once
    for the figure and the table (`epoch_channel_values`: p-p, gradient, 1/f MAE and R², the thresholds of the epoch's stage,
    `breached` per channel). For every montage: interactive only (tools 8 and 0), no output file changes.
  - **Topomaps** (`positioned_channels` + `_draw_channel_topomap`): **four small maps in 2 x 2** beside the PSD since
    2026-11-13 (peak-to-peak, gradient, 1/f MAE, 1/f R², the R² scale reversed so a bad electrode is bright on all four;
    before, two maps: peak-to-peak and 1/f MAE), each ringed in red on the channels over **its own** threshold (public
    `mask`/`mask_params` API, no private MNE call), the figure `DETAIL_TOPO_FIG_HEIGHT_IN` (4.4) tall. Auto-enabled when
    the montage is dense **and** more than `HD_CHANNEL_THRESHOLD` of its
    channels carry an electrode position; drawn on those channels, the others named under the title (`no position:
    IO`). Since 2026-11-12 (phase 5): it was every channel, and the eye electrode of a BrainVision cap recorded on an
    EEG input (no position in the file) removed the topomaps of the whole cap. Curry keeps a real `DigMontage`
    through tool 7 (verified: 32 channels + 3 fiducials, all `loc` finite): all its channels are drawn, as before.
    Position-less Compumedics EDF simply never gets the panel, and any layout failure prints a note in the
    panel instead of raising.
  - **The other figures (2026-11-12, `tools/plan_brainvision.md` phase 5, audited on a synthetic 62-channel BrainVision
    study)**, each inert at 12 channels or fewer: **tool 0's detail panel** keeps `DEFAULT_TABLE_ROWS` metric rows
    above the threshold, as tool 8 does; **tool 7's rejection heatmap** (`preprocessing_lib.plot_rejection_heatmap`)
    gives its hypnogram strip a fixed 1 in and each channel row 0.2 in (it followed the channel count: 0.12 in at 62
    channels, the stage labels overlapping); **tool 9's per-channel figures** (`spectral_lib`: PSD per stage, log-log
    with fit, aperiodic over the night, band power, and their database versions) become a grid of `HD_GRID_COLUMNS`
    (8) columns of 2.5 in panels, axes shared per measure (not for the per-stage aperiodic boxes), y label on the
    first panel of each row, x label under the last panel of each column, legend once (`_channel_grid`,
    `_finish_grid`), instead of one row squeezed into 20 in; **tool 6's overlays** (`quality_lib._overlay_styles`,
    `flagged=` argument, tools 6 and 0) draw the channels within thresholds in thin grey under one legend entry and
    only the flagged ones in colour, on top and named; **tool 6's scatter by electrode** writes the names upright in
    small type (and, for any montage, hides a metric without values, e.g. *At EDF bounds* without a declared range, as
    the pooled view next to it does); **tool 6's participant report** details only the flagged channels and those the
    comparison points at, unless *Per-channel detail for every channel* is ticked (Advanced box, a report choice, not a
    recorded setting); **tool 6's database report** draws one figure per metric with a box per electrode (each
    participant a dot) instead of the side-by-side comparison and the per-electrode sections. Tool 8bis's heatmap and
    tool 8's montage were already readable at 62 channels; tools 1, 2 and 3bis (lists and boxes of 64-71 channels)
    were checked by the user in Voila.
  - **After the user's visual inspection (2026-11-13, `tools/plan_brainvision.md` phase 5 bis)**, above 12 channels:
    **tool 7's heatmap** rows of 0.14 in (0.2 before) and **tool 8bis's decision figure** rows of 0.14 in (0.22), both at
    most 14 in wide, the fonts unchanged (a smaller figure on the page); **tool 9's two PSD figures** (*Mean PSD per
    stage*, *after removing the aperiodic component*, in both reports) become an overlay (`plot_psd_overlay`,
    `plot_group_psd_overlay`: one panel per stage, each channel in thin light grey `OVERLAY_CHANNEL_GREY`, the mean of the
    channels in the stage's colour), the grid of panels going to a section that opens (`figure_details_html`: a
    `<details>` with the PNG embedded, since MNE's report cannot fold a figure; `group_psd_items` builds the database
    items); the log-log panels of the grid drop the 30 Hz tick (it overlapped 45 Hz); **tool 6** flags a channel far from
    the median channel of its epochs (*Cross-cutting → Channel checks*, §6). For every montage: **tool 7's heatmap**
    gives its colour bar a column of its own (`plot_rejection_heatmap`, a 2 x 2 grid as tool 8's heatmap), so the
    hypnogram spans exactly the epochs of the matrix (taken from the matrix alone, the colour bar made the hypnogram
    wider: the figure of every tool-7 report, EDF included, changed).
  - **After the second visual inspection (2026-11-17, `tools/plan_brainvision.md` phase 5 ter)**. Above 12 channels:
    **tool 8bis's decision figure** keeps a hypnogram of 0.6 in and a decision strip of 0.2 in (1.0 and 0.4 before), so
    that it holds on one page; **tool 9's other per-channel figures** (log-log with the fit, aperiodic parameters across
    the night, band power per stage; band power and aperiodic parameters across participants) are drawn once on the
    mean of the kept channels (each epoch's mean, NaN left out: `loglog_items`, `aperiodic_night_items`,
    `band_power_items`; each participant's mean: `group_band_items`, `group_aperiodic_items`), the panels of each
    electrode in a section that opens (`hd_items`, as the PSD of phase 5 bis); at 12 channels or fewer each returns the
    former figure alone. For every montage: **the detail panel of tools 8 and 0** (`plot_epoch_detail`) draws the clean
    stage reference over the channels (black median, its IQR in two dotted black lines, no grey fill: at 62 channels the
    channels hid it, and its grey band was taken for the epoch's), and its four topomaps take a **colour scale centred on
    the threshold** (p-p, gradient, MAE: 0 to twice the threshold; R²: `2·thr − 1` to 1; a value beyond takes the colour
    of the end, drawn as an arrow; the threshold marked on the colour bar): scaled from the epoch's min to its max, one
    very bad electrode squeezed every other one into one colour and a ringed electrode looked like its neighbours. The
    p-p map rings in red the electrodes over the amplitude threshold and in cyan (`TOPO_FLAT_COLOR`) those under the flat
    threshold (their position from MNE's own `_find_topomap_coords`, private: on failure a red ring, as before); each
    title says its rule (`red > 250, cyan < 1`). **Tool 6's overlays** (and step 5 of tool 0) say why each coloured channel
    is flagged when they receive the reasons (`flagged={channel: reasons}`, `quality_lib.flag_legend`: `C3:
    flat_pct=5.0%`); a list of names keeps the former legend. **Tool 9's figure titles** wrap to the figure's width
    (`_wrap_suptitle` in `_tight`, a quarter of an inch more on top per added line): the overlay of a single stage cut
    *after removing the aperiodic component*. Reports change (tools 6, 9), no table.
  - **Phase 5 quater (2026-11-18, third visual inspection) — the clean reference of the PSD figures.** On a 62-channel
    nap tool 8's PSD showed no clean median: an epoch counted as clean only with no flagged channel (tool 7's `any` rule),
    and nearly no wake epoch of a cap passes; under 3 such epochs the figure drew nothing and said nothing. **Above
    `HD_CHANNEL_THRESHOLD` channels the reference is made of the clean channels of each epoch**: `clean_pairs(meta,
    methods_sel, event_types_sel, pair_flags, ch_names, dropped_channels)` gives the (epoch, channel) pairs no selected
    method flags (a method with no per-channel column, always `event`, flags every channel of its epochs, as in
    `recompute_reject`; a dropped channel is never clean); `reference_epochs` keeps the epochs of the stage with at least
    `REF_MIN_CLEAN_SHARE` (half) of their channels clean, and `reference_spectra` gives each the mean of its clean channels.
    The median and IQR are taken over those epochs, the legend says `clean W median (clean channels of 47 of 320
    epochs)`. Tool 8 computes `S['clean_pairs']` with its decision (`_recompute_reject`) for `plot_epoch_detail` and the
    Section-2 overlays (`build_participant_report_figs(clean_pairs=)` → `plot_psd_overlays_grid` → `_draw_psd_overlay`,
    the report too); tool 0 from step 6's flags (§0). At 12 channels or fewer nothing changes. **Every montage**: under 3
    reference epochs a line in the plot says so (`No clean N2 reference: 2 epochs with no flagged channel, 3 needed`), and
    the detail panel's legend is under the plot (inside, a 12-channel legend hid the spectra). The topomaps stay as they
    are (the user's choice after comparing them with discs per electrode and other colour scales).
  - **Channel triage** (`load_channel_flags` / `recompute_channel_flags` / `channel_badness` /
    `channels_over_threshold` + `recompute_reject`'s new optional arguments): per-(epoch, channel) flags,
    per-channel badness (% of **in-scope** epochs flagged, the same definition as 8bis, so both tools rank
    channels identically), a **channel-drop threshold** (drop the channels flagged in more than *P* % of
    the in-scope epochs, 8bis's channel-first rule, applied to per-channel checkboxes the user can still
    correct by hand, **0 = keep every channel**, the default), and an **epoch rule** `any` (classic) /
    `pct P` (8bis's rule). `count N` was removed: it has no counterpart in 8bis and made the shared value
    field ambiguous. Flags come from tool 7's `{file_id}_epoch_channel_rejection.tsv`
    when a reports folder is selected (**exact**, includes the per-channel 1/f flags), else are recomputed
    time-domain-only from the signal (**covers 89.4 % of flagged pairs, no 1/f**) with a visible ⚠.
    **Invariant** (verified on Curry + EDF, both flag sources): with every channel kept and rule `any`, the
    result is *identical* to tool 7's stored `reject_flag`. Selected methods with **no per-channel column**
    (always `event`, also the two 1/f methods on the recomputed fallback) keep their epoch-level flag
    **broadcast across every kept channel**, exactly as 8bis's `build_pair_matrix` does, without that the
    1/f contribution would silently vanish on the fallback path.
  - **Flagging heatmap** (`plot_channel_flag_heatmap`): channels × epochs coloured by method (single-source
    `HEATMAP_COLORS`) + a hypnogram strip + a per-channel badness bar, matrix height
    `clip(0.22·n_ch, 1.0, 12.0)` (8bis's formula), label size derived from the actual row height, dropped
    channels labelled red bold. Added to tool 8's Section-2 report for **both** formats (additive: the
    report HTML gains a figure, no data file changes).
  - **1/f cost** (`compute_epoch_metrics(subsample_n=…, n_jobs=…)`): the fit is per (in-scope epoch ×
    channel): ~1 min at 3 channels, **7.8 min at 32** (11.1 ms/fit measured), ~16 min at 64. Two levers:
    a **seeded random epoch subsample** (only the metric *distributions* consume these values, and the
    keep/reject flags always come from the `.fif`, so a subsample can never change a decision, it is
    stated in the figure title and in `n_fitted`/`n_candidates`) and **joblib parallelism** (exact, same
    numbers, verified, falls back to the serial loop on any failure, and the serial and parallel paths call
    the same `_worst_1f_of_epoch`). Defaults `subsample_n=0, n_jobs=1` keep the batch twin unchanged.
  - **Not changed on purpose**: the detail panel's 50 Hz-ratio Welch loop. It looked like a per-redraw cost
    but measures ~0.5 ms per channel (nperseg 1024 over one epoch), so restricting it would trade an exact
    "worst channel by line noise" for nothing.
- **Proactive error handling**: per-item `try/except` with a **fatal** (add to a `failed` list and
  `continue`) vs **non-fatal** (`⚠` warning, continue) distinction. In Voila, every button callback and
  per-item loop is wrapped so a single failure never crashes the run or freezes the UI, and errors are
  always surfaced via a widget or `print()`.
- **Feature tools read tool 7's epochs + a decision (`preproc_epo/` + `rejection_*`)**: every
  feature-extraction tool (9, then 10, 11 …) reads tool 7's `{file_id}_all-epo.fif` (every epoch; the
  channels deselected in tool 7 included, marked bad) from the **preprocessed-epochs folder** and the keep/reject
  decision from a **decision folder**, both found from the study folder or chosen by hand, one folder each (never a
  recursively-scanned root: versioned runs must stay apart, as in tools 8/8bis, *Runs of tool 7* in
  `study_files_lib`): `derivatives/rejection_auto/`
  (tool 8bis) or `derivatives/rejection_manual/` (tool 8), holding `{file_id}_epoch_decision.tsv` (`file_id,
  epoch_idx, stage, in_scope, rejected, reject_reason`, + `manual_override, seen` from tool 8) and
  `{file_id}_channel_decision.tsv` (`file_id, channel, dropped, drop_reason, badness_pct`; `drop_reason` =
  `tool7_deselected` / `badness x % > y %` / `unticked in tool 8`). **A decision covers every epoch**
  (since 2026-10-05: `in_scope` is always True in the tables tools 8/8bis write, kept as a column so older
  tables, whose unselected stages were `in_scope = False`, stay readable): it answers "is this epoch clean?",
  the choice of stages to analyse belongs to the feature tool (tool 9's stage checkboxes) and the
  statistics, so one review serves every analysis. **No cleaned copy of the epochs exists
  any more** (the former `clean_epo_manual/` / `clean_epo_auto/` `*_clean-epo.fif`): changing a decision never
  rewrites signal. Joined on `epoch_idx` (`load_decision`); an epoch missing from the table is out of scope
  (reported); the dropped channels are those of the channel table plus the `.fif` bads. Without a decision
  folder every epoch is kept, or only those tool 7 did not flag (`cb_exclude_flagged`), with an amber warning.
  The origin is recorded in a `source` column of every output (`manual` / `auto` / `raw` / `raw_tool7flags`).
  Tool 7's `{file_id}_preprocessing_params.json` sits beside the `.fif`, used for **provenance only** (and the
  fingerprint of its settings, *Skip + cumulative-merge*), its
  absence is **never fatal** (the epoch length then comes from the `.fif` itself). Outputs follow the
  data/reports split: data → `derivatives/features_<name>/<subtree>/`, reports →
  `reports_features_<name>/<subtree>/`. The database-level tables are **padded to the union of channels**
  (`n_epochs = 0` + NaN) so a channel missing for one participant is visible rather than silently absent
  (with every channel now computed, padding only happens across differing montages).
  **Exception: tool 5 (sleep macrostructure)** reads the *complete* scored hypnogram, the
  scored events and the EDF **header**, never the epochs (a rejected epoch is still a scored epoch of the
  night) and never the EEG signal, while keeping the same data/reports split (`features_macrostructure/` /
  `reports_features_macrostructure/`). See §5.
- **PSD units and log guards (any tool computing a spectrum)**: work in **µV²/Hz** (`get_data() * 1e12`)
  and guard every log with `np.where(psd > 0, psd, np.nan)`: **never** add an epsilon to a PSD left in
  V²/Hz. The classic `np.log10(psd + 1e-10)` idiom is a **100 µV²/Hz floor** once the PSD is in V²/Hz,
  i.e. above most of the sleep spectrum (245× the beta power on a real recording). It flattens the 1/f
  slope and distorts band ratios. And when using **multitaper**, pass `normalization='full'` explicitly:
  MNE defaults to `'length'`, which is not a power density (larger by a factor of `sfreq` (+23.5 dB at
  256 Hz) and the factor follows the sampling rate, so recordings at 256 and 512 Hz stop being
  comparable). With `'full'` the multitaper PSD matches Welch to within ~0.2 dB above 4 Hz. Both traps
  were found by comparing tool 9 against an external pipeline (`tools/Thomas4Carl_extract_features.py`,
  which has both). Tool 9's Welch path was never affected.
- **Channel checks (`tools/channel_check_lib.py`, 2026-11-12, `tools/plan_brainvision.md`)**: checks of the channels a tool
  receives, every format (read through `recording_lib`, without the online reference), no torch. **One exception since
  2026-11-13: above 12 channels, tool 6's comparison with the median channel is a flag** (§6, `quality_lib.comparison_flag`).
  Otherwise **they warn, they never decide
  or change anything.** Used by tool 3bis (each model's channels, §3bis) and tool 0's step 3; tool 7's reference channels in
  phase 4 of the plan.
  - `channel_quality_warnings(path, cfg_entry, pool, checked, eog)`: 60 epochs of 30 s spread over the recording
    (`sampled_epochs`), each filtered 0.3-35 Hz (what the models see), on the signal as recorded. An EEG channel is compared with
    the **median EEG channel of the same epoch** (`pool` = the EEG of tool 2's configuration, at least 3): *noisy* when its
    standard deviation exceeds 3 times that median on more than 20 % of the epochs, *nearly flat* under 0.1 times; with fewer
    than 3 EEG, only *flat* (under 1 µV on more than 20 % of the epochs). A movement that disturbs every channel does not count.
    The EOG, unlike the EEG because of the eye movements: *noisy* when its median standard deviation exceeds 100 µV, *flat*
    under 1 µV. A bad mastoid matters most: C3-M2 = C3 - M2, so its noise enters every derivation that uses it, unseen.
  - **Epochs without signal (2026-11-24, `tools/plan_flat_epochs_median.md`)**: `compared_with_median(stds, pool)` leaves out an
    epoch whose median channel is under `FLAT_UV` (1 µV, the library's *flat*; no EEG, EOG or EMG is that small) and returns
    `(noisy share, dead share, number of epochs compared)`, the shares counted over the epochs holding a signal (NaN when none
    does). At the flat end of a night (electrodes removed before the recording stops) every channel sits at numerical zero, or
    on one bit of the converter: the ratio of two rounding noises counted noisy or dead epochs at random, and the count moved
    with the numerical libraries (Fp1 of the real night 731: 0 % with MKL, 0.54 % with OpenBLAS). When epochs are left out,
    the warnings say over how many epochs they count (`noisy on 100% of the 17 epochs holding a signal, of 20 spread over the
    recording`); otherwise every text is unchanged. No epoch holding a signal = no comparison, and the *flat* line speaks, as
    with fewer than 3 EEG. Tool 6 follows (§6 *Epochs without signal*).
  - **Samples that are not numbers (2026-11-30)**: the checks read only their epochs (lazily), so instead of
    `recording_lib.check_finite` (a pass over the whole recording) each epoch they read goes through
    `_raise_if_not_numbers`: a NaN or infinite sample raises `ValueError('samples that are not numbers (NaN or infinite) in
    the epoch starting at h:mm:ss: the file is probably damaged, copy it again from its source')`, for the first such epoch
    met. `epoch_std_uV` (the EEG / EOG checks, tool 6's comparison), `context_amplitude` (ECG / EMG) and
    `epoch_distances_uV2` (page 6bis, every epoch) do it. Their callers already treat a raise as *check not done* (tools 3bis,
    7, 0: a warning) or as the failure of the recording (page 6bis). *Recording formats → Samples that are not numbers*.
  - **Near-identical channels (2026-11-24, `tools/plan_identical_channels.md`, page 6bis, §6bis)**: two EEG electrodes that
    record the same signal, by their **electrical distance** (the variance of their difference, µV², Tenke & Kayser 2001; the
    reference cancels in a difference). `eeg_channel_names` (EEG by `detect_channel_types`, never EOG, EMG, ECG: a leg or chin
    EMG is nearly empty on the band, two of them look close without being identical), `epoch_distances_uV2(raw, picks, epochs,
    progress)` (each 30-s epoch filtered 0.5-30 Hz, `IDENTICAL_BAND_HZ`, cut into 2-s epochs, `SEGMENT_S`, as MNE's
    `compute_bridged_electrodes`; the epoch's value = the median of its 15 distances; read epoch by epoch, since MNE's function
    loads the whole night: about 7 GB for 64 channels over 8 h at 500 Hz), `near_identical_shares` and `shares_by_third` (the
    epochs without signal left out, as `compared_with_median`), `median_distances`, `square`, `identical_groups` (a chain is one
    group), `healthy_channels`, `channel_positions` (the file's, else `colin27_1005` by name: MNE 1.13's name of
    `standard_1005`), `host_roles`. Near-identical = under `IDENTICAL_UV2` (3 µV²) on more than `IDENTICAL_SHARE` (50 %) of the
    epochs holding a signal. The calibration and the host rule: §6bis. Warns only: page 6bis decides nothing.
  - `context_amplitude_warnings(path, cfg_entry, roles)`: 30 epochs. ECG: R waves (found on 5-30 Hz, measured on 1-40 Hz)
    outside 0.1-5 mV, or no heart rate in 30-120 per minute (*does not look like an ECG*). Chin EMG: RMS 10-100 Hz with the mains
    notched over 100 µV. Both: the mains (50 or 60 Hz, ±1 Hz) holding more than half of the 1-100 Hz power. An amplitude out of
    range comes with its factor to the typical value (1 mV, 5 µV) rounded to a power of ten (`decade`): an order of magnitude,
    to confirm on the hardware (an auxiliary input with its own gain). The measures themselves are `context_amplitude(path,
    orig, role, divide_by)` (None for a channel absent from the recording), which tool 2's `context_gain_advice` also uses.
    `context_amplitudes(path, {role: orig}, divisors)` measures several of them with **one opening** of a BrainVision or
    Curry recording (opening a Curry recording loads its whole file), an EDF once per channel (its channels may have
    different rates, which one read would bring to the fastest): the same numbers. `context_amplitude` and
    `context_amplitude_warnings` go through it (2026-11-30): tool 7's and tool 3bis's checks open a Curry night once, not twice.
  - **After tool 2's correction (2026-11-13)**: a context channel (EOG, ECG, chin EMG) with a factor in tool 2's `context_gain`
    is judged divided by it, and its warning says so (`… after the correction set in tool 2 (divided by 100)`, `divided_text`).
    Without a factor every text is unchanged.
  - **Calibration (2026-11-12)**: 11 local EDF (4 to 12 EEG, the injected defects of `test_data_manifest.tsv`), 2 Curry nights
    (32 EEG), 3 BrainVision recordings (62 EEG). Clean channels: noisy on at most 10 % of the epochs (one Fp2 of an EDF at 53 %,
    an electrode no model uses); the dead C3 of `734` at 0.01 times the median; the electrodes next to an online reference down
    to 0.22 times (hence 0.1 for *nearly flat*); the BrainVision channels `Out of Range!` / `not connected` noisy on 100 % of the
    epochs. EOG: 7-14 µV (EDF), 8-51 µV (BrainVision), 334 µV for one out of range. ECG 0.31-0.57 mV and EMG 1.4-8.9 µV in the
    EDF, 59-124 mV and 320-1356 µV on the BrainVision auxiliary inputs (about 100 times). Mains: up to 46 % on an EDF chin EMG,
    61-70 % on one BrainVision recording.
- **Custom (non-AASM) sleep stages**: a project may intentionally keep stage labels outside the AASM set
  (`W/N1/N2/N3/R`), e.g. `N4` or a movement stage. They are declared **once** in a shared flat JSON
  `<study_folder>/config_param/custom_stages.json` (`{"custom_stages": ["N4", …]}`, order = display order),
  **written only by `3_remap_hypno`** and **read** by tools 0/6/7/8. Tools 0/6/7/8 each expose an editable
  `Custom stages` field **auto-filled from the JSON on folder/file selection**: a **volatile per-run
  override** that never rewrites the JSON (management stays in tool 3). Three helpers (+ the
  `BASE_STAGE_COLORS` / `CUSTOM_STAGE_PALETTE` they use) have **one copy, in `tools/edf_io_lib.py`** (section *Study
  configuration*, phase 8 of the tool-0 redesign), imported by tool 3 and the libraries (`macrostructure_lib`,
  `preprocessing_lib`, `qc_rejected_epochs_lib`, `spectral_lib`, `autoscoring_lib`, and `quality_lib` since phase 6 of `tools/plan_brainvision.md`):
  `load_custom_stages(folder)`, `parse_custom_field(text)`,
  and `custom_stage_style(custom_stages) -> (stage_y, stage_colors, ytick_pos, ytick_labels)`. The same section holds
  **the labels tool 3 does not write** (2026-11-23): `unexpected_stage_labels(labels, custom_stages) -> {label: epochs}`
  (anything but W/N1/N2/N3/R, MT, `?` and the custom stages: a hypnogram that skipped tool 3) and `labels_listing`
  (their text in a warning). Tools 3bis (§3bis *Comparison*), 7 (§7 *Stage event codes*) and 9 (§9 *Stages and
  aggregation*) warn with it. Tools 0, 5 and 6 had their own warning before and keep it. Custom
  stages stack **below N3** on every hypnogram axis (`N3=0 → -1, -2, …` in declaration order). The
  step-line stays gray with **REM in red** (YASA convention) and each custom stage in a fixed non-red
  palette (`#8dd3c7, #ffffb3, #bebada, #80b1d3, #fdb462, #b3de69, #fccde5, #d9d9d9`), all at the line's own
  width (see *Display conventions* below). Because
  `yasa.plot_spectrogram` / `yasa.Hypnogram` **hard-reject** any non-AASM label, tool 6 (and tool 0, both
  through `quality_lib`) plots the
  hypnospectrogram with a custom **`plot_hypnospectrogram()`** that keeps YASA's stage-agnostic
  spectrogram core (`from yasa.plotting import spectrogram_lspopt`) and draws the hypnogram band itself:
  no new dependency (`spectrogram_lspopt` ships with the already-required `yasa`). Reading the JSON is
  non-fatal (`[]` on absent/corrupt). An unregistered non-AASM label keeps the old behaviour (warning +
  per-stage exclusion), never a crash.
  - **Flat/dead-epoch colour scaling** (`quality_lib.spectrogram_colour_scale`, since 2026-10-13 the colour
    rule of **every** hypnospectrogram: tool 6's figures, tool 0's step 5 and its explorer navigator; the
    reds below describe the former `RdBu_r` palette, on today's `viridis` the same failure squeezes the sleep
    structure into the top colours, measured on a night with a 20 % gap: vmin −66 dB with a plain p5–p99,
    −24 dB with this rule): YASA's percentile-based colormap range (`np.percentile(Sxx_dB,
    [trimperc, 100-trimperc])` over all pixels) washes the spectrogram out (uniform red, dead-epoch
    stripes) once the fraction of **fully-flat 30 s epochs** (spectrogram columns, **not** the
    channel's sample-level `flat_pct`) exceeds `trimperc` (2.5 %): a flat/disconnected epoch has
    ~zero power → ≈ −400 dB after the display filter, dragging `vmin` to that floor. The shared
    `plot_hypnospectrogram()` therefore excludes near-zero columns from the `vmin/vmax` percentiles
    (a column is valid when its peak dB is within 60 dB of the median epoch peak) and renders the
    excluded columns grey (`#d9d9d9`, "no signal"). Clean channels (no dead epoch) are unaffected
    (byte-identical scale and image). **Dynamic-range cap (`vmin = max(vmin, vmax − 45)`)**: the
    60 dB column gate only removes *fully* dead epochs. A recording with a **continuum of partly-flat /
    clipped low-power epochs** (e.g. `1WIBE0543_N1`: ~20 % flat + ±500 µV clipping on every EEG channel)
    leaves degraded-but-valid columns whose peak dB sits ~20–60 dB below the median. Those survive the
    gate but still drag the pixel-percentile `vmin` to ≈ −59 dB, pushing RdBu_r's white midpoint down to
    ≈ −22 dB so all real EEG (> −20 dB) washes to red again. Capping the colour **span** at 45 dB after
    the percentile fixes this: a healthy hypnospectrogram's real structure fits within ~35 dB (measured
    max across all clean `test_data` channels = 34.6 dB), so the cap **never touches** clean channels
    (their span < 45 → `max()` is a no-op → still byte-identical) yet restores contrast on degraded ones.
    The degraded epochs stay **visible in blue** (low power), only the dead ones are greyed. The quantitative
    QC flags (`flat_pct`/`bounds_pct`/…/`exclude`) are independent of this colour scale, so detection is
    unaffected. **Absolute-dB colorbar** (`render_hypnospectrogram`, tool 6 per-channel + median):
    because the colour scale is *relative* (auto-scaled per channel), a **globally attenuated / low-gain**
    channel looks structurally normal: the within-channel greying/blue logic can't reveal a uniform
    problem. A `Power (dB, µV²/Hz)` colorbar (attached to **both** the hypnogram strip and spectrogram axes so
    they stay x-aligned) exposes it: e.g. the ×0.01 dead channel `734 C3` sits at −55…−23 dB vs a healthy
    channel's −15…+18 dB, an ~40 dB downward shift visible at a glance. This is a display-only change
    (it re-lays-out every per-channel figure, clean ones included, on purpose). The numeric `std_uV` /
    "All electrodes" figures remain the primary catch for globally-bad channels. Lives in
    **`quality_lib`** (tool 6 and tool 0's step 5 import it). Applied to the **across-channel median** spectrogram of tool 6's
    Overview (see §6), the very same criterion yields *majority-of-channels* semantics for free: a
    column is greyed only when most channels are dead at that epoch, since that is what makes the
    median drop: no separate majority-vote code. Tool 0's explorer navigator (30 s windows, 50 % overlap)
    uses the same function since 2026-10-13 (it had a plain p5–p99, not robust to a data gap). Diagnostic
    scripts: `tools/simple_hypnospectro_yasa_vs_fix.py` and `tools/compare_flat_spectrogram_fix.{py,ipynb}`.
- **Display conventions (hypnograms, spectrograms, events)**, harmonized on 2026-10-13 (user request), the
  same in every tool:
  - **REM in red (`#c0392b`) at the hypnogram line's own width** (discreet, the usual PSG convention),
    the custom stages in their colour at that width too: tools 0 (steps 3-4, explorer navigator), 3bis
    (expert and GSSC hypnograms, the expert line over the hypnodensity), 5 (night figure), 6
    (`render_hypnospectrogram`), 7 (preprocessing report), 8 (`qc_rejected_epochs_lib`: flag heatmap and
    review strip), 8bis (decision figure). One constant: `quality_lib.REM_COLOR`
    (the notebooks and `autoscoring_lib` write the same value).
  - **One hypnogram, drawn by one function** (2026-11-18, phase 5 quater of `tools/plan_brainvision.md`: the user found
    tool 8bis's framed hypnogram heavy beside tool 7's): `edf_io_lib.draw_hypnogram(ax, x_edges, stages, custom_stages,
    colors=None, x_axis=True, fontsize=8)` draws every hypnogram of the toolkit, whatever its time unit (epoch index, hours,
    minutes): a grey step line (`HYPNO_LINE_COLOR` `#555555`, `HYPNO_LINE_WIDTH` 1.2), REM (`HYPNO_REM_COLOR`) and each
    custom stage in its colour at that width, the stage names on the left axis (`custom_stage_style`: W at the top, N3 at the
    bottom, the custom stages below), no frame at the top and on the right, a gap for a label that is no stage (an epoch
    left out, an unknown label). `x_axis=False` for a strip above a panel that carries the time axis (no bottom frame, no x
    ticks, without touching a shared axis). Users: tool 7's heatmap (its title now on the hypnogram, as in tool 8: a figure
    title floated an inch above a dense figure), tool 8's flag heatmap and review strip, tool 8bis's decision figure (edges at
    ±0.5 under its centred cells, no more frame nor `stage` label), tools 6 and 0's hypnospectrogram, tool 5's night figure,
    tool 3bis's hypnograms (`colors` gives MT and other their grey; tick `REM` instead of `R`, no grid) and its comparison
    with the expert (Score_EDF's `Wake` / `REM` read as W / R), tool 9's hypnogram of the clean epochs (a line with gaps, no
    longer coloured dots). A new hypnogram uses it. Two overlays on a coloured image keep the contrasting colour they need
    there: tool 0's navigator line (white, outlined, over the spectrogram) and tool 3bis's expert line over the hypnodensity
    (black).
  - **One hypnospectrogram palette, `viridis`** (`quality_lib.SPECTROGRAM_CMAP`, tool 0's former choice; tool
    6 had `RdBu_r`), dead columns grey (`DEAD_EPOCH_COLOR`), the colour rule above, and **a colour scale on
    each** labelled `dB (µV²/Hz)` (tool 6's per-channel / median figures, tool 0's navigator).
  - **A change against a reference: a diverging map** (2026-12-01, the slow-wave lab's trough-locked time-frequency
    map): power in dB against a reference, `RdBu_r` with 0 dB white and symmetric limits, a colour scale `dB vs
    <reference>`. `viridis` stays for absolute power.
  - **Scored events**: one colour per family (`macrostructure_lib.EVENT_COLORS` / `event_family`: apnea red,
    hypopnea orange, arousal yellow, desaturation blue, limb / movement green, other violet), an event type
    not mapped by tool 4 grey on tool 5's night figure.
  The categorical colour images (flag / decision heatmaps of tools 7, 8, 8bis) are not spectrograms: they
  keep their method / decision legends.
- **Time-series display cap for data without a declared range (±500 µV physiological ceiling)**: a format
  that declares no physical range (BrainVision, Curry: often DC-coupled) carries no export clipping, so slow
  drift or artefacts can push the p99.9-based autoscale far past physiological range and crush the real
  EEG in a time-series / butterfly plot. For such tools the shared amplitude limit is **capped** at a wide
  physiological ceiling, `y_lim = min(max_p999, 500.0)` (constant `DISPLAY_YLIM_UV = 500.0`), never a
  hard fixed window, so clean low-amplitude channels still auto-zoom below the cap and the shared
  cross-channel scale is kept. Applied to the per-channel + butterfly time series **and** the histogram
  X-axis (`x_lim_hist` follows `y_lim_ts`): `quality_lib.display_limits(…, cap_uV=DISPLAY_YLIM_UV)` for a recording
  without a declared range (tool 6, tool 0's step 5). EDF keeps the uncapped autoscale on purpose (full range helps spot
  export clipping). A new figure of such data uses the same cap.
- **Physical bounds in µV (`get_phys_bounds_uV`)**: MNE stores an EDF channel's physical range as
  `physical_max + offset` in `raw._raw_extras` (not explicit `physical_min`/`physical_max`). The
  `units`/`physical_max`/`offsets` keys are present and identical on MNE 1.9 and 1.12.
  `get_phys_bounds_uV()` reconstructs the µV bounds and **must scale both `physical_max` and `offsets`
  by `extras['units'][ch_idx] * 1e6`**: MNE keeps them in the channel's *native* EDF unit (`1e-6` µV,
  `1e-3` mV, `1.0` V), while `raw.get_data() * 1e6` is always µV. Without the scaling, any channel
  declared in mV (typical for Compumedics EOG/EMG/ECG, `physical_max = 1.0 mV`) is compared against a
  1.0 µV bound (1000× too small) so `bounds_pct` flags ~98–100 % of a perfectly healthy signal. EEG
  (declared in µV) stays unaffected, which kept the bug latent until non-EEG channels were added.
  Defined in `tools/edf_io_lib.py` (with tool 6's bounds-reading lines, `phys_bounds_for_remap`, used by tool
  0's step 5); tool 6 imports it since phase 6 of `tools/plan_brainvision.md` (its copy removed).
  (Verified on ICEBERG 117: EOG/EMG/ECG `bounds_pct` 97–98 % → <0.4 %, EEG unchanged.)
- **EOG/EMG/ECG channel-type detection (`detect_channel_types`)**: non-EEG channels are classified by
  **transducer type OR channel name**: EOG = transducer `EOG` / name `eog`. ECG = transducer
  `ECG`/`EKG` / name `ecg`/`ekg`. EMG = transducer `EMG` / name `emg`/`chin`/`menton` (the `chin|menton`
  aliases cover Compumedics chin-EMG labels). EEG uses `KNOWN_EEG_CHANNEL_RE` (full 10-10 + mastoid /
  auricular references M1/M2 and A1/A2, as tool 1's `COMMON_EEG_label` and tool 2's pattern (A1/A2 added on
  2026-10-14: the A2 reference showed as "other" in tool 0) + literal `EEG`) or transducer `EEG`/`AGAGCL ELECTRODE`, excluding anything already matched as
  EOG/ECG/EMG. Defined in `tools/edf_io_lib.py` (moved from the former tool 0). Import it when a tool needs the scoring montage,
  pre-filled as an editable selection so the user can correct misses. **The extended rows of high-density caps** (AF9/AF10,
  F9-F12, FT9-FT12, T9/T10, TP9-TP12, P9-P12, PO9/PO10, O9/O10, I1/I2, Iz, Nz) were added on 2026-12-10, to this list and to
  tool 1's `COMMON_EEG_label` (its three copies: the page and the two batch scripts, kept the same by
  `tests/test_channel_names.py`): the open ANPHY database writes TP10 or F11 with no transducer type, and they were "other".
  An electrode outside the 10-10 / 10-05 system (the face's SO1 / ZY1) stays "other".
- **Context-channel detection (`detect_context_channels`, tool 2)**: a **header-scan** variant of the same
  *transducer-type OR name* convention, used by `2_select&remap_channels_edf*` Section 3 to declare
  per-configuration EOG-Left/EOG-Right/hEOG/vEOG/EMG/ECG "context" channels. Unlike `detect_channel_types` (which
  reads an MNE `Raw`), this one operates on the scanned header dataframe (`df_full`) because tool 2 never
  loads signal, and it **tolerates a missing `transducer_type` column** so a header without that field
  still works by channel name alone. One copy, in `edf_io_lib` (tools 2 and 0 import it). The bipolar EOG first, by name
  (`HEOG_NAME_RE`, `VEOG_NAME_RE`: hEOG / HEO / H-EOG / EOG-H, the same with V); then, among the other EOG, the sides read
  in the name (`EOG_LEFT_NAME_RE`, `EOG_RIGHT_NAME_RE`, AASM: E1 left, E2 right): `E1|LOC|left|gauche`, `EOG1`, `EOG L`,
  `L-EOG` → left, the same with 2 / R → right, the 1 / L / R standing alone (`EOG-Ref`, `EOG12` say no side). Any unsided
  EOG fills the first empty L/R slot, user can swap; a bipolar EOG never does. The names are taken in **alphabetical
  order** (that of the menus), **never in the order of the file** (2026-12-10): two configurations holding the same names
  get the same guess. ANPHY has EOG1 before EOG2 in one recording and after it in the 28 others, and the first recording of
  each configuration decided: EOG Left was EOG1 in one configuration, EOG2 in the others, the ECG ECG1 or ECG2.
  `detect_channel_types` types `HEO` / `VEO` EOG by name too.
- **ipywidgets `Box` stray per-row scrollbars**: jupyter-widgets ships
  `.widget-box { box-sizing: border-box; overflow: auto; }`, so any bordered + padded `HBox`/`VBox` row
  whose children overflow the content box by even 1–2 px renders a per-row ▲▼ vertical scrollbar the user
  can scroll by accident (shifting the row content). Fix: set `overflow='hidden'` explicitly on such row
  layouts (applied to the Section 3 "Harmonize labels" rows of `4_remap_events_edf*`). Keep the intended
  scroll only on the outer list container.
- **Checkbox-revealed parameter widgets (initial `display` follows the checkbox)**: the optional-parameter
  boxes (resampling target, high-pass corner, notch frequency) are hidden until their checkbox is ticked,
  via an `observe(..., names='value')` handler setting `w.layout.display = '' if change['new'] else 'none'`.
  An observer only fires on a **change**, so a box whose layout hard-codes `display='none'` stays invisible
  under a checkbox that *starts* ticked: the user has to untick and retick to reveal it. The initial
  visibility must therefore be **derived from the checkbox value** at construction:
  `layout=widgets.Layout(width='320px', display='' if cb_resample.value else 'none')` (the checkbox is
  defined just above, so its `.value` is available). This is invisible while every such checkbox defaults
  to `False`, but tool 6 ticks `hp_check` for DC-coupled data (*Recording formats*; the bug surfaced on
  the former Curry twin, which ticked it by default). Applied to all four boxes: `txt_target_freq`
  + `hp_freq` in `6_quality_overview_voila`, `txt_target_freq` + `txt_notch_freq` in `7_preprocessing_voila`
  (tool 7's bandpass `txt_l_freq`/`txt_h_freq` are always visible (no toggle) and are unaffected). Apply the same derivation to any new checkbox-revealed widget.

## Tool descriptions

### 0. One participant, the whole pipeline (`0_live_explore_1file_voila.ipynb`)

Walks **one participant** through every step of the pipeline (tools 1 to 9), each step in its own tab, every
result shown in the app. Purpose: **diagnose a participant** and **train a new user**. It is a viewer: it never
modifies a recording, a companion or a batch-tool output (it writes only a rescored hypnogram, manual
annotations and its inspection report, on an explicit action). Built by the tool-0 redesign (2026-10-09 → 15).

**BrainVision recordings (2026-11-12, `tools/plan_brainvision.md` phase 4)**: the study scan lists the `.vhdr` too
(`study_files_lib.list_recordings`), the header comes from `recording_lib.read_header`, and every signal read goes through
`edf_io_lib`'s reading functions, which read any format (`read_eeg_raw`, `read_context_raw` with the EOG referenced like
the EEG, `phys_bounds_for_remap`: no bounds for BrainVision, so step 5 caps its figures at ±500 µV like tool 6), and
`macrostructure_lib.read_header_info` for step 4. Step 3 shows the channel checks of tool 3bis with its notes. The
explorer and the other steps work on the loaded Raw, so they are unchanged.
**Phase 4 bis (2026-11-12)**: the **online reference** follows tools 6 and 7. Left out at loading when it would stay
flat (tool 2 declares no reference: `recording_lib.flat_online_reference`, a line in the loading notes), left out of
step 5 always (tool 6 never reads it), kept in step 6 when a reference is declared (re-referenced, a real signal, like
tool 7). The **event files declared in tool 4** are the only ones looked for (*Cross-cutting → Event sourcing →
Declared event files*). **Phase 5**: the topomaps use the electrodes that have a position, and step 5's overlays name only
the flagged channels (*High-density montage support*). **Phase 5 bis (2026-11-13, after the user's inspection)**:
- **Scored events in a menu** (`dd_events`, like the hypnogram's): *as tools 5 and 7* (the TXT → CSV → XML chain of the
  declared kinds, its file named, the default), every event file beside the recording (a `.txt` / `.csv` whose name holds
  `event`, a `.xml`), *(none)*, or *Other file…* (a picker, with the orange note that the batch tools will not find it).
  A file is read by `edf_io_lib.load_event_file` (by its kind; a text export needs the recording start). The choice is what
  the explorer marks; steps 4 and 6 read the events as tools 5 and 7 do, so that their results match theirs (said under
  the menu).
- **Step 5 starts as tool 6 prepared the participant** (`prefill_quality_preparation`, at the choice of the participant):
  the resampling and the high-pass of the `signal_preparation` of tool 6's table, else tool 6's own start (a high-pass at
  0.1 Hz for a DC-coupled recording, `brainvision_lib.read_vhdr_acquisition`), said in `html_prep5`, editable. Found on a
  real cap: tool 6 had run resampled to 256 Hz, step 5 at 500 Hz, and the histogram of one channel had 1 peak in one, 2 in
  the other (`n_peaks` depends on the number of samples through the width of the histogram's bins).
- **Step 6 laid out like tool 7**: one row per setting, the checkbox in a column of fixed width, then the field, then its
  unit (`row6`); the widgets and their names are unchanged.
- **The explorer's *Channels* menu** gains *ticked in step 6* (`step6`), in every display mode: a disconnected electrode,
  hundreds of times the scale of a row (the montage never clips a trace), is put aside before step 6 runs; the explorer
  redraws when a box of step 6 changes.
- The detail panel's table scrolls beside the figure (every channel, no 8-row limit), its four topomaps (*High-density
  montage support*).

**Phase 5 ter (2026-11-17, the second inspection)**:
- **The explorer's *Hypnogram* menu** (`dd_hyp_shown`, display settings): *in use (can be rescored)*, the default, or
  another hypnogram of the recording (step 1's list, the events files left out) or step 3's GSSC scoring, **read only**:
  the navigator draws it (`shown_labels`, cut or padded with `?` to the explorer's epochs), the status line gives its stage
  beside the one in use, and the stage buttons and keys are off until *in use* is chosen again (only the hypnogram in use
  is rescored and saved).
- **Until step 6 has run**, an orange box above the explorer says the montage is shown as recorded and how to read it
  (untick the bad channels and choose *Channels: ticked in step 6*, or run step 6 and choose *Signal: preprocessed*).
- **Step 6**: *Tick all* and *Untick all* (`btn_ch6_all`, `btn_ch6_none`) beside *Untick step 5's flagged channels*. A
  channel unticked on a recording without one of the stages (a nap without N3) failed (`No matching events found for N3`):
  `preprocessing_lib.set_bads_aside` recreated the epochs of the deselected channels with every stage code, and MNE refuses
  a code without an epoch; it now passes `on_missing='ignore'` (tool 7 had the same failure; every other case unchanged).
- **Step 5's overlays** say why each coloured channel is flagged (*High-density montage support*), and every step line
  turns while its step works (*Voila page conventions → Progress*).
- **Measured before any change of the loading** (the user found it slow on a 62-channel cap): see
  `tools/plan_brainvision.md`, phase 5 ter. The steps were not slower than the batch tools; step 1 computed the PSD of every
  epoch × channel for the detail panel and held the signal twice in float64. Two changes, display only (steps 2-8 read the
  recording as before):
  - **The detail panel's PSD on demand** (`ensure_psds`): `build_display` computes none, it keeps the settings (`psd_cfg`:
    `fmax`, and tool 7's smoothing in the preprocessed display). The PSD of an epoch is computed when it is shown, the clean
    reference of its stage when the stage is first shown (`qc_rejected_epochs_lib.detail_reference_epochs`: at most
    `DETAIL_REF_MAX_SPECTRA` = 3000 spectra, every clean epoch of a PSG stage up to 500, 48 spread over the night on a
    62-channel cap, the legend saying `n=48 of 412 epochs` through `plot_epoch_detail(n_clean=)`), kept until the signal
    changes. A turning sign says it while it works. Each spectrum depends on its epoch only (Welch, then the smoothing spectrum
    by spectrum), so the values are those of a PSD of every epoch.
  - **The explorer's signal in float32** (`participant_from_epochs(epochs, dtype=np.float32)`, read 50 epochs at a time: no
    float64 copy of the night); tool 8 keeps float64 (`dtype=None`). The preprocessed display shows step 6's epochs without a
    copy: step 6 has already set its unticked channels aside (`bad_epochs`), so `participant_from_epochs` drops nothing.
- **The clean reference of the detail PSD above 12 channels** (phase 5 quater): in the preprocessed display, the clean
  channels of each epoch (`STATE['clean_pairs']` = step 6's `combined == 0`, passed to `detail_reference_epochs` and
  `plot_epoch_detail`), as in tool 8 (§8 *The clean reference of the PSD figures*). The raw and band-passed displays flag
  nothing: every epoch of the stage.

**Core rule: never re-implement a computation.** Each step calls the very functions of the batch tool it
mirrors, which live in the shared libraries (see *Cross-cutting → Shared computation libraries*), so the numbers
are the batch tool's by construction; `tests/test_tool0.py` checks it, step by step, against the chain outputs
of every participant (see *Tests*). What tool 0 adds is display and navigation only.

**Header**: **Study folder** picker (`fc_data`, the same study folder as every tool; recordings found
recursively, `derivatives/` and `reports_*` skipped, a file name present twice is kept once with a ⚠),
**Participant** dropdown (`dd_part`, the EDF stems), the participant's **exclusion status** read from the
registry (`PSL.effective_status`, read-only), and **Keep an inspection report** (`cb_report`, on). The study
scan applies tool 7's companion rules study-wide (`study_files_lib.pick_hypno_suffix` with the names registry,
`select_event_suffix`), finds tool 2's channel configuration, tool 4's `event_remap.json` and the participant table
with `study_files_lib.find_input`, and reads `custom_stages.json` (tool 3). The custom stages field of step 1 sits in an
*Advanced* box.

**Steps** (`ipywidgets.Tab`; each tab = an *About this step* box (what it does / which batch tool runs it on
the whole database / what to look at), a status badge, a **Run** button, the results):

| Tab | Batch tool | Content |
|---|---|---|
| 1 Load | 2, 3, 4 | Header-only pre-fill on participant change (channels + detected types, tool 2's entry, context channels, hypnogram candidates, event companions); **Load the recording** reads the signal |
| 2 Header | 1 (1bis check) | Per-channel header table (tool 1's `res_theoretical`, filters) **split by detected type** (`detect_channel_types`: EEG, EOG, EMG, ECG, other, each with its count; an empty EEG / EOG / EMG / ECG group says "none detected", an empty "other" is left out), so a detection miss shows at a glance; a channel whose role here disagrees with its detected type (used as EEG by tool 2's remap, or put on a context role, but detected otherwise) gets a `check` column "⚠ used as …" and a line in the checks; dynamic range ≤ 500 µV flagged on EEG, mixed EEG rates, anonymization verdict (the name itself is never shown) |
| 3 Scoring & events | 3, 3bis, 4 | Hypnogram + events overview figure (tool 5's night figure, `macrostructure_lib.plot_night_overview`, with the manual annotations); hypnogram checks (length status, tool 3's mid-night `?` rule `edf_io_lib.mid_recording_unscored`, labels outside AASM / custom / MT, rescored count) and the epoch-by-epoch crosstab of every other hypnogram file of the recording against the one in use (e.g. raw export → tool 3's remapping); events: raw label → tool-4 label (unmapped flagged "tool 7 ignores it"), per type × stage at onset, onsets outside the recording. **Automatic scoring (GSSC, `autoscoring_lib`, imported on first use)**: *Read tool 3bis's scoring* (its `_hypnodensity.tsv` + params, when present) or *Score now with GSSC* (tool 3bis's one-electrode / consensus modes and EOG modes, `score_night_gssc` with its channel checks shown in the notes, model loaded once per session); tool 3bis's hypnograms, hypnodensity, agreement (κ, accuracy, F1) with the hypnogram in use (rescorings included), confusion matrix, non-AASM profile |
| 4 Macrostructure | 5, 5bis | `macrostructure_lib.compute_recording` with tool 5's default parameters (sleep-onset rule, ODI / T90 options exposed), on the hypnogram in use (`stages=None` = tool 5 reads the file when nothing is rescored, else the file with the rescored epochs replaced), the study's participant table (`participants.tsv/.csv/.xlsx` at the study root, join column guessed like tool 5) and summary-txt suffix (tool 5's rule). Shows tool 5's per-recording report (the same `macrostructure_lib` pieces): the night figure (hypnogram, time in bed shaded with its lights source, sleep onset, end of the sleep period, one row per scored-event type), the AHI severity band, the `METRICS` table with the indicative ranges (out-of-range rows light grey, `recording_metrics_html`) and a **"tool 5 on disk" column** (✓ same / ≠ value, read from `{file_id}_sleep_metrics.tsv` when tool 5 has run), tool 5's checks, the provenance, and tool 5bis's last decision for the participant (`participant_selection.tsv`). A recording tool 5 cannot compute shows tool 5's error ("listed in sleep_metrics_failed.tsv") |
| 5 Quality | 6 | Tool 6's run for this participant, `quality_lib`'s functions in tool 6's order: optional resampling then high-pass (`prepare_signal`, on a copy: the explorer's signal is never filtered), tool 6's hypnogram rules (`hypno_vector`, `check_hypno_length`) on the hypnogram file **whole** with the rescored epochs replaced (the scoring done here when there is no file), the EDF physical range of each channel (`edf_io_lib.phys_bounds_for_remap`: tool 6's bounds lines, header only), `compute_channel_metrics` (tool 6's thresholds and defaults exposed), `display_limits`, `compute_channel_spectrograms`. Shows tool 6's overview box (suspicious channels and why, hypnogram warning, what was analysed), the per-channel table (tool 6's columns, flagged rows shaded) with a **"tool 6 on disk" column** (✓ same / ≠ the columns that differ, against `{file_id}_quality_metrics.tsv` when tool 6 has run), the per-stage std / p99.9 / flat tables, and tool 6's Overview figures (butterfly, median spectrogram, PSD, amplitude distributions, averaged metrics). Tool 6's two **metric figures per electrode** (pooled box plots, metric by electrode) are large: they are drawn for the **inspection report only**, in a closed `<details>` ("Metrics per electrode"), and only when *Keep an inspection report* is ticked (the tab says where they are). **Per-channel inspection**: a closed `Accordion` (`acc_ch5`, shown once step 5 has run); a dropdown (the first flagged channel pre-selected) shows tool 6's channel section (metrics with the interpretation column, histogram, PSD, time series, spectrogram), **drawn ahead**: right after the overview figures are shown (they are not delayed), before the report's metric figures, so opening it is immediate; **Show in the explorer** puts the navigator spectrogram on that channel. The inspection report keeps the tables, the first two overview figures and the folded metric figures |
| 6 Preprocessing | 7 | Tool 7's run for this participant, `preprocessing_lib`'s functions in tool 7's order on a copy of the recording: `select_montage_channels` (one keep checkbox per EEG channel, pre-filled like tool 7 from tool 6's `quality_summary.tsv` on disk, unticked = deselected: kept marked bad, never flagged; *Untick step 5's flagged channels* applies the live step-5 flags), `preprocess_raw` (re-reference declared in tool 2, resampling, notch, band-pass; a reference unticked in step 6 fails, as in tool 7 since 2026-12-15), `hypnogram_epochs` on the hypnogram in use (the file whole with the rescorings, as tool 7 reads it), `make_epochs`, `set_bads_aside`, `epoch_psd_for_1f`, the event chain (`edf_io_lib.load_events` + `augment_remap_for_manual`, then `event_flags`), `compute_rejection_masks`, `epoch_metadata`. Every parameter exposed with **tool 7's widget defaults** (notch 50 Hz on, band-pass 0.1–50 Hz on, resampling off, epoch length 30 s, amplitude W 250 / N1 250 / N2 300 / N3 300 / R 250 / custom 250 µV, gradient 100 µV/sample, flat 1 µV, 1/f R² 0.95 / error 0.15 on 2–45 Hz, PSD smoothing median 3 + LOWESS 2 Hz on, events off with every event_remap.json type ticked, manual annotations off). Shows the headline rates (pairs and epochs flagged), the deselected channels, a **"tool 7 on disk" line** (✓ identical / ≠ against `{file_id}_epoch_channel_rejection.tsv`), tool 7's heatmap, per-stage × method and channel × stage tables, the event-type table and the settings. A fatal step shows "Tool 7 would skip this recording" with its `preprocessing_failed.tsv` reason. Nothing is written but the inspection report |
| 7 Decision | 8bis (8) | **Decision source** (`dd_src7`): **live** = tool 8bis's run for this participant, `autoreject_lib`'s functions in 8bis's order on step 6's flag table and event sidecars (`pair_matrix_from_tables`, `auto_reject_decision`, `event_exclusion_reason`, `registry_reason`, `build_epoch_decision` / `build_channel_decision` with step 6's deselected channels as tool 7's bads, `decision_summary_row`), with tool 8bis's widgets and defaults (channel / epoch reject > 20 %, the methods present all ticked, reference stages N2 / N3 / R, one row per event type with an exclusion threshold, 0 = off, and this recording's count); or **the tables of tool 8 / 8bis on disk** (`{file_id}_epoch_decision.tsv` + `_channel_decision.tsv` anywhere under `derivatives/`), offered only when their epoch count equals step 6's (else named with the reason). Shows the source, rejected epochs and dropped channels, tool 8bis's would-be exclusion (registry reason, nothing written), a **"tool 8bis on disk" line** (✓ same decision / ≠), tool 8bis's overview (per-stage table) and decision heatmap (on-disk source: step 6's flags with that decision). Requires step 6; re-running step 6 drops the decision (the tab is marked out of date) and re-fills the choices. The decision in force (`STATE['decision']`) feeds the explorer and step 8 |
| 8 Spectral | 9 | Tool 9's run for this participant, `spectral_lib`'s functions in tool 9's order on **step 6's epochs as tool 7 saves them** (`PL.put_bads_back`: the deselected channels back in, marked bad; then a round trip through a temporary `.fif`, single precision, deleted at once) and **step 7's decision** (`decision_from_tables` on its tables: source `auto` for tool 8bis's rule or tables, `manual` for tool 8's; without a decision `raw`, or `raw_tool7flags` with *leave out the epochs step 6 flagged*): `prepare_epochs`, `compute_psd_array`, `fit_aperiodic`, `usable_bands`, `compute_band_measures`, `participant_tables`, `participant_report_items`. Tool 9's settings with its defaults (PSD method / range / Welch window / multitaper bandwidth, 1/f fit on with its range, mode, R² / MAE bounds, poor fits in or out, smoothing median 3 + LOWESS 2 Hz, the measures, the stages present, log / linear averaging, min 20 epochs per cell, night thirds off); the bands and the peak model stay at tool 9's defaults; parallel fit as tool 9. Shows the kept epochs and dropped channels, tool 9's run-log lines, a **"tool 9 on disk" line** (✓ same `_spectral_stage.tsv` / ≠), the aperiodic exponent per stage × channel, and tool 9's per-participant report (figures, parameters, coverage). Nothing is written but the inspection report |

A step's status is *not run* / *up to date* / **OUT OF DATE** (badge + tab-title mark ✓ / ⚠). Nothing is
recomputed behind the user's back: a rescoring marks steps 3-8 out of date, an annotation 3, 6, 7, 8
(tools 5 and 6 never read the manual annotations), re-running
step 1 marks 3-8, step 6 marks 7-8, step 7 marks 8 (only steps that have results can become out of date).

**Step 1, loading** (mirrors tool 7): EEG = tool 2's remap when the participant has an entry
(`edf_io_lib.read_eeg_raw`: `include=` at read time, suffix dedup, rename), else the detected EEG channels as
editable checkboxes (names kept). **As recorded**: no re-reference, no filter (step 6 will preprocess). Context
channels (EOG left / right, EMG, ECG dropdowns) = tool 2's `context_channels`, else
`detect_context_channels` (editable, never saved), read by `edf_io_lib.read_context_raw` = tool 7's `[H]`
block (role labels, resample to the EEG rate, per-role display filters) and epoched like tool 7's companion. A channel
with a factor in tool 2's `context_gain` is divided by it (§2 *Divide by*), and a note says so.
Hypnogram: one of the `.txt` named after the recording (tool 7's suffix pre-selected, else the recording's first
`.txt` that is neither an export nor a toolkit hypnogram; pick tool 3bis's to look at the automatic scoring), or
**"Other file…"** (`OTHER_FILE`): a file chooser (`fc_hypno`, opened in the
recording's folder) for a hypnogram the detection missed (another name, another folder), with an orange note
that the batch tools will not find it (they read `<recording><suffix>.txt` beside the recording); nothing
chosen = loading refused with a message; the summary and the log say "chosen by hand", step 3's crosstab still
compares the detected files with it, a rescoring is saved beside it. Read and length-checked with tool 7's rule (`hypno_length_status`: equal / one extra
score trimmed / **mismatch**: shown in red as "tool 7 skips this participant", then cut or padded with `?` so
the night can still be viewed). No hypnogram: every epoch `?`. Labels outside AASM + custom + `MT`/`?` are
warned (run tool 3). Events: `edf_io_lib.load_events` (TXT → CSV → XML; a file found but not read is an orange
note, step 6 notes it too), labels translated with
`event_remap.json` (unmapped ones counted and named: tool 7 ignores them). Manual annotations:
`L.load_manual_events`. Epochs: `make_fixed_length_epochs(duration=30)` from t = 0 then `drop_bad()` (an epoch
over a BAD EDF annotation is dropped as in tool 7, with a ⚠), as many as the hypnogram, so **epoch indices
are tool 7's**; built lazily and handed to `qc_rejected_epochs_lib.participant_from_epochs` (the
`load_participant` split) in float32, the detail panel's `compute_psds` run on demand (*Phase 5 ter* above).

**Epoch explorer** (an Accordion under the tabs, not a step: it serves both the scoring review upstream of
steps 4-8 and the look at flagged / rejected epochs downstream of steps 6-7, and gains layers as steps run).
**Layout as tool 8's Section 3**: navigation right above the figures (prev / slider / next / next stage change
/ epoch n° offset + status line), the figures (navigator, montage, detail panel), the **keep / reject decision
right under them** (read-only, `box_decision`: KEPT, or REJECTED with its reason, the source, the dropped
channels and the would-be exclusion; shown once step 7 has decided on 30 s epochs), then the
**rescoring** box (stage buttons, GSSC buttons, save) and the **annotation** box, and the **display settings**
last (signal, spectrogram channel, channel subset, ± context, context traces, scales). The navigator is drawn
at the montage's width (12 in, 14 on a dense montage) with its left / right margins (17 % / 84 %); both are
rendered without a tight bounding box (the montage through `fig_to_png(tight=False)`, its bottom margin widened for
its time axis; the navigator from its kept pixels, *What a change redraws* below) and stretched to the page width
(max 1500 px), so the spectrogram and the traces line up and the traces get bigger. Content:
the navigator (tool 0's own: 30 s-window spectrogram of a chosen channel, log guarded with
`np.where(sxx > 0, sxx, nan)`, coloured with tool 6's rule `quality_lib.spectrogram_colour_scale` (viridis,
dead columns grey, robust to a data gap) and a colour scale `dB (µV²/Hz)` in the right margin; the hypnogram
as a white line, REM red at the line's width; **the scored events in their own thin strip above the
spectrogram** (ticks coloured by family, manual annotations as violet triangles: they no longer hide the low
frequencies); rescored epochs; cursor; a one-row legend above the strip), tool 8's montage (`plot_epoch_montage`: fixed clinical scales, editable per type,
context channels, scored onsets + manual annotations via `merge_onsets_for_display`, channel subset modes) and
detail panel (`plot_epoch_detail`: PSD against the same-stage epochs + per-channel metric table). Epoch identity
as in tool 8: `Epoch i (#N, clock)` via `L.epoch_labels` (editable offset), and the same clock row under the
montage's time axis (`clock_start`, montage bottom margin 0.8 in). **Trace colours**: tool 7's criteria at
the thresholds of the step-6 tab (tool 7's defaults unless changed; formerly `L.DEFAULT_THRESHOLDS`, whose
amplitude values are not tool 7's), a preview on the displayed signal, said so in the panel. Signal: **as
recorded**, a **display band-pass 0.3-35 Hz** (rebuilds the displayed epochs, never reaches a computation), or,
once step 6 has run with 30 s epochs, **preprocessed + flags (step 6)**: step 6's epochs (deselected channels
left out) shown as tool 8 shows tool 7's `.fif` (trace colours recomputed at step 6's thresholds, the montage
title from the epoch's `reject_method`, the detail-panel PSD smoothed like step 6). The navigator then gains a
**flags strip** under the events strip: each epoch's `reject_method` in the toolkit palette
(`qc_rejected_epochs_lib.HEATMAP_COLORS`, legend = the methods present), and once step 7 has decided a
**decision strip** under it: each epoch kept (green) or rejected (red), tool 8bis's report colours. A reload of step 1 drops step 6's
epochs (the option disappears until step 6 runs again); a step 6 with sub-30 s epochs keeps the flags in the
tab only (the explorer's grid is 30 s). Navigation: prev / next,
slider, next stage change, keyboard (`ipyevents`, optional: ←/→, w/0, 1, 2, 3, r/4/5, m), listened on the
figures only so the comment field stays typable. **Rescoring**: stage buttons / keys change the working
hypnogram (auto-advance optional); **Save** writes `<hypnogram stem>_rescored.txt` + `_rescore_log.tsv`
beside the hypnogram (beside the EDF when there is none), never overwriting the original, an existing
`_rescored.txt` only with *Overwrite* ticked; its suffix is added to `hypnogram_rescored` in the names registry
(when the file name starts with the recording's), so the batch tools never pre-choose it. **Annotations**: tool 8's dialog, written at once with
`L.save_manual_events` beside the recording, `source = manual_tool0`, so tool 7 (`cb_manual_events`) and tool 8
read them like tool 8's own. Unsaved rescoring is guarded (`guard_unsaved`): the first reload / participant
change is refused with a warning, the same action repeated discards it. **GSSC layer** (once step 3 has a
scoring): GSSC's hypnogram dashed orange on the navigator (in its legend; **"Show it on the navigator"**
checkbox `cb_gssc_nav`, on by default, in the GSSC row), `GSSC <stage> (p %)` in the status line (green =
same as the hypnogram in use, red = different), **Next disagreement** (next W/N1/N2/N3/R epoch where they
differ) and **Use GSSC's stage** (rescores the current epoch with it): the automatic scoring as a suggestion.

**What a change redraws** (2026-11-30, `tools/plan_explorer_refresh.md`; the lag was felt on 64-channel recordings):
- **One image widget per figure, created once** (`img_nav`, `img_montage`, `img_detail` + `html_detail_table`): a refresh
  replaces its picture, no widget is created (they piled up in the kernel and the browser) and nothing flickers. A figure
  that fails is hidden and its error written on a red line under it (`html_nav_msg`, `html_montage_msg`,
  `html_detail_msg`; the last one also says while the PSD of a stage's reference is computed).
- **Each change redraws only what it concerns.** An epoch change (`show_epoch`): the montage, the detail panel, the status
  line and the navigator's cursor only. A scale, *Channels*, `± context` (updated on release, as the epoch slider), *Show
  EOG/EMG/ECG*, a step-6 box with *Channels: ticked in step 6*: the montage only. *Epoch n° offset*: the montage and the
  status line. *Hypnogram*, *Show it on the navigator*, a new GSSC scoring: the navigator and the status line.
  *Spectrogram*: the navigator, its spectrogram computed again. An annotation added or deleted: the navigator, the
  montage and the list. A rescoring, a signal change, a load, steps 6 and 7: everything (`render_explorer`).
- **The navigator is drawn once** (`render_navigator`, outside pyplot: `Figure` + `FigureCanvasAgg` at 100 dpi) without
  its cursor, and its pixels are kept (`STATE['nav']`). An epoch change draws the red cursor over them (matplotlib's
  blitting: `restore_region`, `draw_artist`) and encodes them with `plt.imsave` (the very PNG `savefig` writes): the same
  image as the navigator drawn whole, cursor included (checked by a test). A rescoring marks it to be drawn again. Its
  spectrogram is an `imshow` of the regular grid (30 s windows every 15 s, 1/30 Hz: the cells of the former
  `pcolormesh`, about five times faster), and REM is one line, a segment per REM bout.
- **The 1/f fits of an epoch are computed once** (`qc_rejected_epochs_lib.epoch_fits`, given to
  `epoch_channel_values(fits=)`; `None`, tool 8's call, computes them there as before). They depend only on the epoch's
  PSD, so a rescoring keeps them; tool 0 keeps those of the current epoch and its two neighbours (`STATE['fits']`, emptied
  with the PSDs in `build_display`): each fit holds its specparam model, a night of them on a cap would fill the memory.
- **The next epoch is prepared ahead** (`prefetch_next`): once an epoch is on screen, the PSD and the fits of the next one
  are computed while it is looked at. A click that comes earlier waits for the rest of it, never longer than the drawing
  it saves.
- Measured through the notebook driver on synthetic recordings (the Python side of a refresh, this PC, the old and new
  page one after the other): an 8-channel PSG night at 256 Hz, next epoch 1.3 → 0.45 s, a montage setting 1.4 → 0.25 s,
  the hypnogram shown 1.3 → 0.25 s; a 64-channel cap at 500 Hz, next epoch 3.1 → 1.65 s (then 0.8 s prepared ahead), a
  montage setting 3.0 → 1.2 s, the hypnogram shown 3.4 → 0.15 s. The montage, then the slowest piece on a cap, is drawn
  with its traces' extremes above 12 channels (*Cross-cutting → High-density montage support*): 1.4 → 0.55 s. Times vary
  by up to a factor 3 with the PC's load (memory, other programs).

**Inspection report** (`cb_report`, on by default): `<study>/reports_live_explore/<subtree>/` holds
`{file_id}_inspection_log.tsv` (`file_id, time, step, action, details`, **appended across sessions**: step
runs, rescoring saved, annotation added / deleted) and `{file_id}_inspection_report.html` (**rewritten** after
each action: participant + exclusion status, step statuses, the whole log, each step's latest results and the
explorer's rescoring / annotations). Log first, report second; a write failure is a ⚠, never a crash.

**Outputs** (only on an explicit action): the rescored hypnogram + its log, `{file_id}_manual_events.tsv`, the
inspection log + report. The former `_live_rejection_mask.tsv` export is gone (no tool read it).

### 1. EDF Inspector (`1_inspect_edf_voila.ipynb`, `1_inspect_edf_perdataset.py`, `1_inspect_edf_perparticipant.py`)

Inspects EDF file parameters across an entire dataset **without loading signal data**. Reads EDF headers using a custom binary parser to handle encoding edge cases robustly (see design decisions in CLAUDE.md).

**Sampling frequency derivation**: the per-channel 8-byte header field is the *number of samples per data record*, **not** the sampling frequency. The parser stores it as `samples_per_record` and computes `sampling_frequency = samples_per_record / duration_data_record`. In classic EDF the data-record duration is 1 s, so the two values coincide. But EDF+ files frequently use a different record duration (e.g. `0.1 s` → `40 / 0.1 = 400 Hz`, or `2 s` → `512 / 2 = 256 Hz`), so dividing by `duration_data_record` is required to match the rate reported by MNE. The computed value is kept as a string (e.g. `'256'`, `'400'`) to preserve the existing `sorted(set(...))` grouping and avoid TSV round-trip type changes. This applies to every tool sharing the custom header parser: `1_inspect_edf_voila.ipynb`, `1_inspect_edf_perdataset.py`, `1_inspect_edf_perparticipant.py`, and `2_select&remap_channels_edf_voila.ipynb`.

**Checks performed for EEG, EOG, ECG, and EMG channels:**
- Channel configuration and montage consistency across participants
- Sampling frequency consistency
- Filter settings consistency
- Signal units
- Inverted polarity (physical_min > physical_max)
- Signal clipping (dynamic range ≤ 500 µV)
- Poor resolution (dynamic range ≥ 0.1 µV per digital unit)

**Channel-type selection + robust detection**: which types are inspected is user-selectable, **default
EEG + EOG** (ECG and EMG are opt-in). Detection is harmonized across all four files to the same
*transducer-type OR curated channel-name list* convention as the shared `detect_channel_types` (see
CLAUDE.md / *Cross-cutting procedures*): EEG = transducer `EEG`/`AGAGCL ELECTRODE` OR `KNOWN_EEG_CHANNEL_RE`,
then **subtract** any `emg|ecg|eog|ekg|chin|menton` channel name (drops non-EEG sensors captured via the
generic AGAGCL-ELECTRODE transducer). EOG adds `LOC|ROC|E1|E2` names. ECG adds `EKG`. EMG = transducer
`EMG` OR `emg|chin|menton` (the `chin|menton` aliases cover Compumedics chin-EMG labels). The selection
surface differs per delivery form:
- **Voila** (`1_inspect_edf_voila.ipynb`): four checkboxes (`EEG`/`EOG`/`ECG`/`EMG`, EEG+EOG ticked) shown
  right after the folder chooser. `run_inspection` gates each per-type section on them (section 5 = EMG),
  so a run only produces the selected types' tables/report blocks. General dataset info and the
  anonymization check are type-independent and always run.
- **Batch scripts**: a top-of-file `INCLUDE_TYPES` dict selects types. `perparticipant.py` supports all
  four (EMG block mirrors ECG). `perdataset.py` intentionally aggregates **EEG + EOG only**: ECG/EMG were
  deliberately left out of the dataset-level report to keep it light. Use `perparticipant.py` or the
  Voila app for per-participant ECG/EMG.

Selecting only the default types (or leaving EMG off) keeps outputs byte-compatible with the pre-selection
tool. The former standalone `inspect_edf_voila_EMG.ipynb` (a pre-skip/merge fork that hard-coded EMG) is
superseded by this and can be archived.

**Anonymization check** (section 1.3): inspects the EDF+ *Local Patient ID* field (80-byte header) to detect non-anonymized patient names. The EDF+ format encodes this field as `code sex birthdate name` (space-separated). Compumedics writes the name as `LASTNAME_FIRSTNAME` and replaces it with `X_X` on anonymized export. The check isolates the name sub-field (4th token onward), strips placeholder characters (`X`, `x`, `_`, `,`, `;`, whitespace), and flags the file if anything remains. The `,` and `;` separators are stripped so that headers anonymized by *other* systems using a `Lastname,Firstname` placeholder (e.g. `Xxxxxxx,Xxxx`) are still recognized as anonymized, not just the Compumedics `X_X` form. Additionally, each non-placeholder name token (≥ 3 characters, to avoid false positives from short codes or initials) is searched case-insensitively in the file stem to detect PII leaking into the file name. Two warning levels:
- `PII in header AND file name`: real name found in both header and file name.
- `header NOT anonymized (file name looks clean)`: real name in header but file name appears clean. The important case where the file was renamed but the header was forgotten.
Files where the check cannot be performed (read failures) are already captured in `failed_edf_read.tsv`. The `patient_name` field (raw name sub-field, before cleaning) is also stored as a column in `FULL_summary_table_edf.tsv` for quick cross-reference.

**Outputs** (all written to `<study_folder>/reports_inspection/`, created on first run with a `README.md`):
- `FULL_summary_table_edf.tsv`: all parameters for all channels/files, including `patient_name` column (raw name sub-field from the EDF+ `patient_id` field)
- `anonymization_check_edf.tsv`, per-file anonymization status. Columns: `subject`, `path`, `patient_id`, `name_subfield`, `patient_id_format`, `header_anonymized`, `name_in_filename`, `anon_warning`
- `EEG_summary_table.tsv`, `EOG_summary_table.tsv`, `ECG_summary_table.tsv`, `EMG_summary_table.tsv` (only the selected types are written, ECG/EMG only when enabled)
- `EEG_inverted_polarity_edf.tsv`, `EEG_bad_dynamic_range_edf.tsv`, `EEG_bad_resolution_edf.tsv` (and the matching `EOG_*`/`ECG_*`/`EMG_*` set per selected type, plus `<TYPE>_missing_edf.tsv`/`<TYPE>_suspect_edf.tsv`)
- `EDF_inspection_report.html`, `EDF_perParticipant_report.html`
- `failed_edf_read.tsv`: files that could not be read
- `README.md`: describes each output file and which tool generates it

**Skip + incremental workflow (`1_inspect_edf_voila.ipynb`)**: the Voila inspector decouples folder selection from running. Selecting the study folder only refreshes an info line ("N / M EDF file(s) already inspected": counted against `FULL_summary_table_edf.tsv`). The scan runs on an explicit **Run inspection** button. A **"Skip files already inspected"** checkbox (checked by default) limits the run to EDF files not already in `FULL_summary_table_edf.tsv` (matched on the `path` column, normalized with `os.path.normcase`). All output tables use **merge/replace** semantics instead of being overwritten: rows for files processed this run replace their previous rows and rows for other files are kept, so the tables stay the full cumulative dataset across runs (`FULL_summary_table_edf.tsv` and `failed_edf_read.tsv` merge on file path, the per-channel summary, polarity, dynamic-range, resolution and missing/suspect tables merge on `subject`). The in-notebook **display** (file/EEG counts, channel/sampling-frequency/unit configs, polarity/range/resolution sections) reflects only the files read this run, so a full re-run (skip off) shows everything while an incremental run shows only the new files. TSV outputs are written with `index=False`. The batch `.py` scripts are unchanged.

**BrainVision recordings (2026-11-06, `tools/plan_brainvision.md`)**: the page also lists the `.vhdr`
(`study_files_lib.list_recordings`) and reads them through `recording_lib.read_header`. The output names keep their `_edf`.
- The online reference is not inspected as a channel (`in_file` False): Section 1.3 names it.
- `FULL_summary_table_edf.tsv` gains `resolution`, `impedance_kohm` and `gradient` only when the study holds such a recording,
  so an EDF study keeps its columns.
- **Not applicable**, said on the page and flagging nothing: inverted polarity and dynamic range (no physical bounds declared),
  the resolution when samples are floats (`res_theoretical` is the declared resolution for integer samples only: a float32
  recording has no fixed step, and its auxiliary channels declare 1 mV), the anonymization check (no patient field, no row in
  `anonymization_check_edf.tsv`; the page recalls that the `.vmrk` holds the date and the `[Comment]` the amplifier's serial number).
- **Section 1.3 BrainVision recordings** (only when the study holds some): the online reference (in the file, not in the file,
  not named), recording pauses (several `New Segment`: the samples no longer follow the clock), no start date, a `[Comment]` MNE
  stops on, the line on the gain of ECG / EMG on an auxiliary input at `1 mV/mV` (the header does not know an adapter), the
  impedances (threshold 20 kΩ by default; a text instead of a number, `Out of Range!` or `not connected`, is always listed, as the
  file writes it, `impedance_text`). Outputs: `recording_notes.tsv`, `impedance_flags.tsv`, merged on `subject`.
- **A recording that fails is recorded and the run goes on**, as announced: in tools 1 and 2, `except ... as e` deleted the loop
  counter `e` (and tool 1 did not import `clear_output`), so the first unreadable file stopped the run. Fixed 2026-11-06.
- The file list is now sorted (`list_recordings`): `FULL_summary_table_edf.tsv` changes its row order only for a study with
  recordings both in the study folder and in a subfolder.

The `EOG_suspect_edf.tsv` / `ECG_suspect_edf.tsv` tables were renamed from `.csv` for consistency. The archived Jupyter version (`tools/jupyter_notebook/1_inspect_edf.ipynb`, frozen) had the same skip + cumulative-merge behaviour, adapted to its cell-by-cell model, when it was archived.

### 1bis. EDF Anonymizer (`1bis_anonymize_edf_voila.ipynb`)

Writes **header-anonymized copies** of EDF files in batch, so a non-anonymized dataset can be cleaned **without re-exporting** from the acquisition software (which is slow). It is the write-side companion to the EDF Inspector's anonymization check (section 1): the Inspector *detects* non-anonymized headers, this tool *fixes* them.

**Safety (signal integrity guaranteed)**: the tool never modifies an original file. For each file it does `shutil.copy2(src, dst)` then overwrites **only** the fixed-width identity fields of the 256-byte EDF general header. Every byte from offset 256 onward (per-channel headers + all signal data records) is left untouched. This is verified per file by comparing `sha256(file[256:])` of source vs. output **and** the total file size. Both are recorded in the log (`signal_identical`, `size_identical`). A re-read of the output confirms the header now passes the anonymization check (`verified_anonymized`).

**Fields rewritten** (matching the Compumedics anonymized-export format exactly, verified against real anonymized files in the dataset):
- `patient_id` (bytes 8–88) → `X X 30-DEC-1899 X_X`: removes both the name (`X_X`) and the birthdate (replaced by the `30-DEC-1899` placeholder). Code and sex become `X`.
- `recording_id` (bytes 88–168) → the real `Startdate <dd-MMM-yyyy>` token is **kept**, only the trailing admin-code / technician / equipment fields are blanked to `X X X`. If no `Startdate` token is present, the date is derived from the `start_date` header field. Toggled by a checkbox (on by default).
- `start_date` / `start_time` (bytes 168–184) → **left untouched**. Verified finding: Compumedics anonymization keeps the real recording night (it is not direct PII, and downstream sleep tools rely on it). Only the birthdate inside `patient_id` is anonymized.

**Filename anonymization**: when the patient name leaks into the file name (the `name_in_filename` case from the Inspector check), the tool proposes a new file name with the name token(s) (≥ 3 chars) stripped (e.g. `01016_DUPONT_N2` → `01016_N2`). The suggestion is editable per file in the review table. Files whose name is already clean keep their name.

**Companion files**: files sharing the EDF stem at a separator boundary (next char after the stem is `.`/`_`/`-`/space, so `73` does not match `731_...`) are copied and renamed to the new stem. Their **content is copied unchanged**: verified that Compumedics companions carry no patient name (`.edf.XML` is a `CMPStudyConfig` of scoring/montage settings, `*_event_xml.csv` and `_Hypnogram_*.txt` are event/stage data only). A warning reminds the user to re-check their own export profile.

**Workflow (Voila)**:
1. Select the **original EDF folder** (the identifying files, kept outside the study folder) → every EDF is scanned (headers only) and classified. An info line reports `N total, M not anonymized, K already anonymized`.
2. Review table, one row per file to process: an include checkbox (pre-ticked for non-anonymized files), an editable new-name field, and a colour-coded badge (`name in header AND file name` / `name in header only` / `already anonymized`). Options: anonymize `recording_id` trailing fields (on), skip files already in the output folder / recompute everything (on), also list already-anonymized files (off). **Interruption-safe skip** (see *Skip + cumulative-merge*): a file is skipped only when **both** its anonymized copy **and** its `anonymization_log.tsv` row exist. A copy present without a log row (run interrupted before the end-of-loop log write) is **re-anonymized** with a `⚠` warning to restore the audit trail (copy + header patch is idempotent), rather than skipped and lost forever.
3. Run → anonymized copies are written and the log is updated.

**Outputs** (under `<original_folder>/anonymized/`, mirroring the EDF sub-folder tree; this `anonymized/` folder then becomes the study's `data/`, see *How to run → Study folder layout*):
- `<subtree>/<new_stem>.edf`: header-anonymized copy (signal bytes identical to the original)
- `<subtree>/<companions>`: hypnogram / `.edf.XML` / event companions, copied + renamed, content unchanged
- `anonymization_log.tsv`, one row per processed file. Columns: `original_path`, `anonymized_path`, `renamed`, `patient_id_before`, `patient_id_after`, `recording_id_before`, `recording_id_after`, `name_subfield`, `companions_copied`, `signal_identical`, `size_identical`, `verified_anonymized`, `status`. Merged across runs on the normalized `original_path`.
- `anonymization_failed.tsv`: files that could not be anonymized (written only if any failed)
- `FILES_DESCRIPTION.md`: describes the output files

**Important**: originals are never modified. The tool explicitly instructs the user to **delete the original non-anonymized files themselves** after verifying the `anonymized/` folder.

### 2. Channel Selection & Remapping (`2_select&remap_channels_edf_voila.ipynb`)

Interactive tool to select channels of interest and harmonize their labels across a heterogeneous dataset. Produces a JSON remapping configuration consumed by downstream analysis tools.

**Sections and flow**: 1. Study folder (*Scan*, a progress bar over the files), 2. Select channels of interest,
3. Identify context channels (optional), 4. Rename channels, 5. Define the re-reference method, 6. Preview and save
the JSON file, 7. Test the JSON file. The sections build themselves (*Cross-cutting → Voila page conventions*):
the scan builds 2, 3 and 7; *Save selection* builds 4; *Save remapping* builds 5; *Save re-reference* builds 6.
Until then a section shows *Complete section n first.*; a new selection, remapping or re-reference puts the
sections after it back on hold. The context channels (3) depend on the scan only: a new selection keeps them.

**BrainVision recordings (2026-11-06)**: the scan reads the `.vhdr` through `recording_lib.read_header`, its `transducer_type`
filling the rule below (`IO` is EOG, the sensors of the auxiliary inputs have no type and stay out of the list). An **online
reference** the file does not hold (`Reference Channel Name` of the `[Comment]`) is listed as a channel of the configuration, with
a line saying so: it is recreated (`recording_lib.read_raw`, Section 7 too) when the JSON names it. *Save re-reference* warns
when it is kept with the method *None*, since it then stays flat. The local copies of `read_edf_header_custom` and
`detect_encoding` are gone (`tests/test_edf_io_sync.py` adapted).

**Channel detection robustness**: The EDF scan section uses a 3-condition mask to identify EEG/EOG channels:
1. `transducer_type` contains `EEG`, `AGAGCL ELECTRODE`, or `EOG` (standard acquisition systems)
2. Channel name contains `EOG` (fallback for EOG channels)
3. Channel name matches `edf_io_lib.EEG_LABEL_RE`: a regex anchored on the whole name, covering the 10-10 / 10-05 system
   with one or two digits (the extended rows of high-density caps: F9-F12, FT9-FT12, T9/T10, TP9-TP12, P9-P12, PO9/PO10,
   O9/O10, I1/I2, Iz, Nz), mastoids (M1/M2, A1/A2) and common EOG labels (LOC, ROC, E1/E2), with an optional `EEG ` prefix
   and an optional reference suffix (`-Ref`, `-M2`, `-A1`, or a bare `-`), the ones *Section 4*'s renaming strips
   (`normalize_label`: `Fp1-Ref` → `Fp1`, `FZ-Ref` → `Fz`, `F4-` → `F4`)

Condition 3 is required for EDFs exported by `mne.export.export_raw()`, which writes an empty `transducer_type` field. Until
2026-12-10 the notebook carried its own copy of the rule, one digit and nothing around the name: on the open ANPHY database
(no transducer type) it left out 17 of the 83 EEG electrodes of every participant (F10, T10, P10, FT10, TP10, the 11/12 row,
the face's SO / ZY) and, for the two recordings written `Fp1-Ref`, all but three. Every name the former rule accepted still
passes (`tests/test_channel_names.py`), so a study whose names it took keeps its configurations. An electrode outside the
system (SO1, ZY1) is not EEG: *Planned modules → Facial electrodes as response signals*.

**Section 5: Define the re-reference method**: Section 5 groups configurations by their post-remap canonical channel set (the channels resulting from the Section 4 harmonization), so a re-reference method is defined **once per unique harmonised montage** rather than once per raw configuration. Original configurations that become identical after remapping share a single panel (its title lists the original configs it covers, e.g. `config. 1 (n=26) + config. 3 (n=4)`). On save, the chosen method is fanned out to every original configuration in the group, so `reref_plan_by_config` stays keyed by the original config label and Sections 6/7 are unaffected.

**Section 3: Identify context channels (EOG, EMG, ECG)**: an **optional** step that declares, **per
channel configuration**, the non-EEG *context* channels (`eog_left`, `eog_right`, `eog_horizontal`, `eog_vertical`, `emg`,
`ecg`) so any downstream tool can pull them in on demand without re-detecting them ad hoc. The scan builds one accordion
panel per configuration, each with six editable `Dropdown`s auto-filled by
`edf_io_lib.detect_context_channels` (see *Cross-cutting procedures*, pick `(none)` if a channel is absent; tool 2's own
copy is gone since 2026-11-30, tool 0 already imported it). "Save
context selection" stores the choices in `context_by_config`, keyed by config label, which Section 6 fans out
to each participant like `remap`/`ref_channels`. The result is an **additive, backward-compatible**
`context_channels` block appended to each participant entry, its **keys the original EDF channel names** (so a
downstream tool can pass them straight to `include=` at read time):
```json
"73": { "config": "config. 1", "remap": {…}, "ref_channels": ["M2"],
        "context_channels": {"eog_left": "E1", "eog_right": "E2", "emg": "Menton", "ecg": "EKG"} }
```
The block is **omitted entirely when no context channel is selected**, so channel configuration files
produced without using Section 3 stay byte-identical. Absent/`null` entries mean "not declared" and every
consumer must treat that as non-fatal.

**Two kinds of EOG (2026-11-30, `tools/plan_context_eog.md`)**: *EOG Left* / *EOG Right* (`eog_left`, `eog_right`) hold one
electrode per eye (E1 / E2, LOC / ROC, an IO); *hEOG* / *vEOG* (`eog_horizontal`, `eog_vertical`) hold one **bipolar** channel
per pair of electrodes, horizontal (the two outer canthi) or vertical (above and below one eye), as many amplifiers record
them (`hEOG` / `vEOG` in a Curry study, `HEO` / `VEO` on a Neuroscan amplifier). One kind or both, any format (EDF,
BrainVision, Curry), picked by hand when the detection misses them. Additive keys, written after the EOG of one eye, so a JSON
without them stays byte-identical:
```json
"y_S005": { "config": "config. 1", "remap": {…}, "ref_channels": [],
            "context_channels": {"eog_horizontal": "hEOG", "eog_vertical": "vEOG", "emg": "EMG", "ecg": "ECG"} }
```
A bipolar channel holds no reference term: no tool references it (`recording_lib.eog_reference` concerns the EOG of one eye
only); it is divided by its *Divide by* like any context channel. The detection (`HEOG_NAME_RE` / `VEOG_NAME_RE` of
`edf_io_lib`: `hEOG`, `HEOG`, `H-EOG`, `EOG-H`, `HEO`, the same with V) never puts them in *EOG Left* / *EOG Right*: they used
to fill those two menus in file order (on a Curry study: *EOG Left* = vEOG, *EOG Right* = hEOG, so tool 3bis's `L − R bipolar`
gave GSSC vEOG − hEOG). `HEO` / `VEO` are typed EOG by name everywhere (`brainvision_lib.EOG_NAME_RE`, the BrainVision and Curry
readers; `recording_lib.EOG_NAME_RE`, never an EEG electrode in tool 3bis; `detect_channel_types`, tool 1). One electrode of
a pair (`HEOL`, `VEOU`…) is declared by hand. Tool 3bis (the EOG / EMG inputs of its models) and tool 7 (the context
companion shown under each epoch in tool 8) read it; the other tools ignore it (they read only the `remap` keys).

**Divide by: an input gain the file does not declare (2026-11-13, phase 4 ter of `tools/plan_brainvision.md`)**. A context
channel recorded through an input with its own gain reads that many times too large, and nothing in the file says so: on the
BrainVision study of the plan, the ECG and the chin EMG go through a BIP2AUX adapter (gain 100, confirmed on the hardware)
that the Recorder workspace does not compensate. Beside each context menu, a **Divide by** field (`BoundedFloatText`, 1 by
default = as recorded, 0.001-1 000 000), per configuration and fanned out like the menus. The ceiling was 10 000 until
2026-12-09: an EDF channel whose physical dimension is not a unit (`?`, the EOG1, ECG1, chin and leg EMG of the open ANPHY
database) is read by MNE as volts, a million times too large in µV, and the field corrects it like a gain (the line below
then says *its unit may be missing from the file*, and every factor is written as it is typed, `1000000`, never `1e+06`). Under the menus, a line per ECG / chin
EMG (`channel_check_lib.context_gain_advice`) gives their amplitude on the **first 3 recordings** of the configuration
(`AMPLITUDE_CHECK_RECORDINGS`), divided by the field. **Read on demand** (2026-11-30): the scan reads no signal and the lines
say *amplitude not checked yet*; the **Check amplitude** button (role `read`, beside *Save context selection*, a progress bar
over the recordings and the name of the one being read) reads the ECG and chin EMG chosen in the menus with
`context_amplitudes`, **one opening per recording** for both (an EDF once per channel: its channels may have different
rates, which one read would bring to the fastest), and keeps what it read: a *Divide by* change updates the line without a
read, a menu set to a channel not read yet says *not checked yet*, a second click reads only what is missing, an unreadable
recording gives its line a warning and the others go on. Why: the check ran inside the *Scan* callback, and opening a Curry
recording loads its whole file (about 40 s for a 7.6 GB night), so *Save selection* (Section 2) waited minutes for its turn
(the kernel runs one click at a time) and the page looked frozen. The line: green within the usual range (R waves 0.1-5 mV,
RMS up to 100 µV), amber outside it with the factor that brings
the median recording to the usual value, rounded to a power of ten (*… about 100 times the usual 1 mV: its input may have a
gain the file does not declare (an adapter such as BIP2AUX amplifies by 100). Set Divide by to 100?*). It proposes, it never
fills the field. The EOG fields have no amplitude line (tools 3bis and 7 check the EOG). Saved as an **additive, optional**
`context_gain` block after `context_channels`, `{role: factor}` for the factors other than 1 only (`100`, not `100.0`), **omitted
when every field is 1**, so a configuration without a correction stays byte-identical:
```json
"TT001": { "config": "config. 1", "remap": {…}, "ref_channels": [],
           "context_channels": {"eog_right": "IO", "emg": "EMG", "ecg": "ECG"},
           "context_gain": {"emg": 100, "ecg": 100} }
```
**Every tool that reads a context channel divides it first, before any derivation** (`edf_io_lib.context_gain` = the block
cleaned: only a positive number other than 1 for a declared channel; `context_divisors` = by channel name): tool 3bis
(`autoscoring_lib.load_eog`, `read_signals`: the models' EOG, chin EMG, ECG; the EOG divided before it gets the EEG's
reference), `edf_io_lib.read_context_raw` (tool 7's `[H]` companion, tool 0's context channels) and the channel checks
(*Cross-cutting → Channel checks*). The EEG channels are never divided.

**Section 6: Preview & save JSON**: section 6 exposes a single "Preview & Save" button. Clicking it builds the per-participant dict for the participants configured this session and **merges** it into any existing `<study_folder>/config_param/<file name>` (entries for re-configured participants are replaced, all others kept), so the file stays the full cumulative configuration. The saved file is sorted by participant id. The on-screen preview lists this session's participants first, then the previous ones, with a note of how many were added/updated and the new total. There is no separate save step. `mne_reref_plan.json` is no longer generated (it was redundant with the channel configuration, which already carries `ref_channels` per participant).

**File name** (2026-11-04): the file is `channel_config.json` in a new study. A study keeps its name
(`study_files_lib.config_file_name`): the name recorded under `channel_config` when it is in `config_param/`, else
`remap_reref_persubject.json` when the study has that file and not the new one, else the new one. The field (`fname_text`,
built once, in the *Advanced* box of Section 1) drives the info line, the scan filter and the save (`config_json_path`),
and the save records the path in `config_param/file_names.json`, where the later tools find it.

**Skip + incremental workflow**: like the EDF inspector, folder selection is decoupled from running. Selecting the folder refreshes an info line ("N / M participant(s) already configured": counted against the existing channel configuration). The scan runs on an explicit **Scan** button. A **"Skip participants already configured"** checkbox (checked by default) excludes participants already in the JSON from the scan, so the configurations and every downstream section involve only the new participants, whose entries are merged into the JSON on save (see Section 6). Participant ids and file paths are compared with `os.path.normcase` (case/separator-insensitive). `failed_edf_read.tsv` is merged on file path the same way, so it reflects the current config state rather than only the last scan.

**Robust JSON loading** (see *Cross-cutting procedures*): every read of the channel configuration (info line, scan filter, save-merge, section 7 test) goes through the shared lenient loader.

**Section 7: Test the JSON**: applies each participant's remap + re-reference and reports the resulting channel configurations (harmonization succeeds when a single configuration remains). It tests **the JSON on disk** (`config_json_path`: `config_param/` + the *File* of the Advanced box), saved in section 6 or in an earlier session, and is built by `show_test_section()` **after every Scan**, also when the scan stops because every participant is already configured (Skip ticked): a configuration saved earlier is tested without redoing sections 2 to 6 (2026-12-10; before, the section waited for section 6, which set `STATE.json_path`). No JSON under that name → *No channel configuration saved yet … save it in section 6 first*; no recording to test → said, nothing run. Each recording is opened without its signal (`preload=False`), then only its first 30 s (`TEST_EXCERPT_S`) are loaded, enough for `set_eeg_reference` (2026-12-10: the whole night of an ANPHY recording, 94 channels at 1000 Hz, took about 18 GB of memory and saturated the PC; a BrainVision online reference recreated still loads the night, `recreate_online_reference`). A **scope** toggle selects what to test: **Whole database** (default, every participant in the JSON that has an EDF in the folder, normcase-matched) or **New files (this session)**. The toggle and run button persist in their own area with results rendered below, so the test can be re-run with a changed scope (e.g. verify the just-modified participants, then the whole database) without redoing the workflow.

The archived Jupyter version (`tools/jupyter_notebook/2_select&remap_channels_edf.ipynb`, frozen) had the same skip + cumulative-merge workflow when it was archived.

### 3. Hypnogram Label Remapping (`3_remap_hypno_voila.ipynb`)

Interactive tool to harmonize sleep stage labels across a heterogeneous database, converting different scoring conventions (e.g. `0,1,2,3,4` or `W,S1,S2,S3,S4`) to the standard AASM format (`W`, `N1`, `N2`, `N3`, `R`).

**Workflow (5 sections)**, each built by the step before it (*Cross-cutting → Voila page conventions*): the scan
opens the review (2) when some epochs need it, otherwise builds section 3 directly; *Save corrections and continue*
(it writes the TSV; also needed when every epoch was corrected in an earlier session, section 3 says so)
builds 3; *Save remapping* builds 4; *Save files* shows again *Verify* (5), a real
button that reloads the written files. Until then a section shows *Complete section n first.*
1. **Scan** (a progress bar over the files; select study folder and hypnogram suffix, the output suffix being in the *Advanced* box → auto-detects files recursively, reports unique label configurations and flags problematic epochs in a **single combined message**) mid-recording `?` epochs and suspicious labels (any label not in `DEFAULT_MAPPING`, e.g. `U`/`M`) are listed together, one aligned row per label (`?` treated as a label), each showing the file count, epoch count, and the **affected file names** (the quoted label is left-padded so the columns align for multi-character labels). Boundary `?` epochs (first/last ~10) are not flagged here: they are mapped in Section 3 (the rule, index > 10 and < length − 10, lives in `edf_io_lib.mid_recording_unscored`, used by tool 3 and tool 0's step 3). Also reports: how many remapped files already exist with the output suffix. A list of `.txt` files matching neither suffix (informational, only when both suffixes are defined). Automatically exports `mid_uncertain_epochs_to_verify.tsv` if mid-recording `?` epochs or unexpected labels are found. If the TSV already exists (e.g. edited manually between sessions), it is loaded automatically and its corrections are pre-applied in memory. The flags are computed on the **original** labels (before applying the TSV), so the pre-corrected epochs still appear in Section 2 (pre-filled) instead of disappearing: the TSV file is never overwritten at scan time. Optional checkbox to exclude participants whose remapped file already exists from all downstream processing.
2. **Uncertain and unexpected epoch review**, A **single review widget** (shown whenever any mid-recording `?` or unexpected label is found) navigates all flagged epochs in one flat list, handling both kinds together: mid-recording `?` epochs and epochs carrying a label not in `DEFAULT_MAPPING` (e.g. `U`, `M`).
   - **Show** filter dropdown: *All issues* / *Mid-recording `?`* / one entry per unexpected label, to focus the navigation.
   - ±N context epochs (adjustable slider, default 5). The current epoch in red, already-corrected epochs in green ✓, other still-pending flagged epochs in orange.
   - **Apply to this epoch** (assign + auto-advance) and **Apply to all in this file** (batch-replace every flagged occurrence of the current label within the current participant: now works for mid-`?` too).
   - Combobox pre-filled from `DEFAULT_MAPPING` **only for unexpected labels**. Mid-recording `?` are left blank (a mid-night `?` is unlikely to be Wake, so the user picks explicitly from the full list).
   - The confirmation line shows `old → new` using the original flagged label (correct even when the epoch was pre-loaded from an existing TSV, where `hypno_data` already holds the new value).
   - Corrections update `hypno_data` in memory and a single internal `STATE.corrections` dict. Fully corrected labels disappear from Section 3 configs on next run. Clicking *Save corrections and continue* persists all corrections into `mid_uncertain_epochs_to_verify.tsv`.
3. **Remap labels**: Per-configuration accordion widget with combobox suggestions pre-filled from `DEFAULT_MAPPING`. Suspicious labels are highlighted in red with inline epoch context. Warns if the final mapping leaves non-AASM labels. Confirmation required before proceeding
4. **Save**: Writes remapped hypnograms next to originals using the output suffix defined in Section 1. End message confirms completion and recalls the suffix used
5. **Verify**, Before/after configuration summary. Verdict fails only if non-AASM labels remain (multiple configurations with valid AASM labels are acceptable, e.g. insomnia patients legitimately missing N3)

**Custom (non-AASM) stages** (see *Cross-cutting procedures*): tool 3 is the **only** writer of `config_param/custom_stages.json`. A `Custom stages` field (Section 1, comma-separated, auto-filled from any existing JSON) lists labels deliberately kept outside the AASM set. `current_acceptable()` = `STANDARD_LABELS | {MT} | <field>`, so those labels no longer trip the Section 5 verdict. Section 3's **Save remapping** detects non-AASM *target* labels and offers a **➕ Register** button that appends them to the field. Section 4's **Save files** then **merges** the declared stages that actually survive in the remapped output into `custom_stages.json`. Downstream, tools 0/6/7/8 auto-load this file so the kept labels are recognised (hypnospectrogram, per-stage tables, rejection) instead of being flagged as unrecognised.

**Declared custom stages are first-class, not errors** (UX): a label listed in the Section 1 `Custom stages` field is no longer treated as suspect/unexpected. **Section 1** reports it on its own info line (`'M' : N file(s), K epoch(s), ids…`) and excludes it from the **Section 2** review widget and the `mid_uncertain_epochs_to_verify.tsv`. **Section 3** suggests the *raw* custom label as its own target (identity, "keep": the user may still rename it), shown in blue with a "rename if needed" note rather than suspect-red, and offers it in the combobox options. **All post-remap reporting keys off the labels actually present in the OUTPUT, not the raw field**, so renaming e.g. `M→SD` reports and saves only `SD` (never the now-unused `M`): Section 3's save splits output non-AASM targets into *registered* (already in the field → green "kept" line) vs *unregistered* (→ the ➕ Register warning). **Section 4** shows declared custom stages as a green **info box** and only **genuine** non-AASM, non-custom labels block saving / require the confirm-checkbox (MT is treated as acceptable). The **conclusion** notes that tools 0/6/7/8 will recognise the kept stages. **Section 5**'s success line lists the custom stages actually present in the reloaded files. The Section 1 field is never auto-pruned of renamed-away labels (they may still be in use by another configuration), and `save_custom_stages` filters to output-present stages, so `custom_stages.json` stays correct regardless.

**Hypnogram suffix auto-detection** (see *Cross-cutting procedures*): tool 3 pre-fills the `Hypnogram suffix:` widget with intent `scored`: the raw export it recorded as its input in `config_param/file_names.json`, else the **most frequent** candidate, the **shortest** on ties, the remapped hypnograms (its own output suffix included) and the toolkit's hypnograms set aside (the reverse of tools 6/7, which prefer the longest). Nothing left: the field goes back to `_Hypnogram_Export.txt` with an orange note (an empty field would read every `.txt`). The output suffix field (`output_suffix_box`) is pre-filled with the recorded output suffix, else `_Hypnogram_remapped.txt` when the study already has it, else `_hypno_remapped.txt`. *Save files* records `hypnogram_scored` (the input suffix, when one is set) and `hypnogram_remapped` in the names registry.

**Key constants:**
- `DEFAULT_MAPPING`: `0→W`, `1→N1`, `2→N2`, `3→N3`, `4→N3`, `5→R`, `?→W`, `S1→N1`…
- `STANDARD_LABELS`: `{W, N1, N2, N3, R}`
- `ACCEPTABLE_LABELS`: `STANDARD_LABELS | {MT}`, used for AASM compliance warnings (MT = movement time is tolerated)

**Outputs**:
- One `.txt` file per participant with the output suffix (`_hypno_remapped.txt` in a new study, `_Hypnogram_remapped.txt` in a study begun before 2026-11-03), one label per line
- `config_param/file_names.json` (names registry): the suffixes read and written
- `mid_uncertain_epochs_to_verify.tsv`, written to `<study_folder>/` at scan time when mid-recording `?` epochs or unexpected labels are found. Columns: `participant_id`, `epoch_index`, `epoch_time_sec`, `total_epochs`, `original_label` (`?` for mid-recording unscored epochs, or the raw unexpected label e.g. `U`, `M`), `context` (±5 epochs), `corrected_label`. Updated with all corrections after *Save corrections and continue* is clicked. If the file already exists at scan time it is loaded and applied in memory instead of being overwritten. The pre-loaded corrections are shown in a summary panel (as `ep.N: old→new`) and also appear **pre-filled** in the Section 2 review widget (flags are computed on the original labels, so they are not hidden). Corrections whose `original_label` no longer matches the current hypnogram value (re-scored since the TSV was written) are flagged as conflicts and shown in a warning panel in Section 2.

- `config_param/custom_stages.json`: written/merged when the user keeps non-AASM labels as custom stages (see *Custom (non-AASM) stages* above). A flat `{"custom_stages": [...]}` list consumed by tools 0/6/7/8.

`check_hypno_config.py` is the legacy script that preceded this notebook. Kept for reference.

### 3bis. Automatic sleep scoring: GSSC, YASA, SleepFM and their comparison (`3bis_autoscoring_voila.ipynb`)

Scores every 30-s epoch automatically with up to three published models: **GSSC** (Greifswald Sleep Stage
Classifier, `gssc==0.0.9`, pip-only, PyPI's CPU torch), **YASA** (`SleepStaging`, 0.8 in `somnolens`, 0.7 in
`autoscore`) and **SleepFM-Clinical** (official checkpoints, `sleepfm_lib`), for nights without an expert
hypnogram and to compare with the expert one where it exists. Two steps: **step 1** (Sections 1-3) runs each
ticked model on each night and writes that model's outputs; **step 2** (Section 4) compares the models with the
expert hypnogram on every night together, the computation of `python/Score_EDF` ported on 2026-10-27
(plan `tools/plan_score_edf_fixes.md`, in the git history). **Voila only**: no batch `.py`. Like tool 5, it knows
nothing of exclusions (no registry read or write, `ParticipantSelector` called with `excluded=None`). Renamed
from `3bis_autoscoring_gssc_voila.ipynb` on 2026-10-27 (no longer GSSC only); its GSSC output folders keep
their names (`derivatives/autoscoring_gssc/`, `reports_autoscoring_gssc/`).

**Models (step 1, Section 2)**: checkboxes `cb_gssc` (ticked by default: the defaults give GSSC's former
outputs), `cb_yasa`, `cb_sleepfm` (disabled when the model's packages are missing: `GSSC_OK`, `YASA_OK`,
`sleepfm_lib.SLEEPFM_DEPS_OK`). Each model reads only the channels it needs, from tool 2's configuration:
- **GSSC**: unchanged (below), EOG modes `L − R bipolar` (default), `L and R separately`, `Left only`,
  `Right only`, `Horizontal (hEOG)`, `Vertical (vEOG)`, `None` (the single-side modes reproduce Score_EDF, which gave GSSC one
  EOG channel; the last two: tool 2's bipolar EOG, below).
- **YASA** (`score_night_yasa`, Score_EDF's `infer_yasa`): one EEG (`dd_yasa_eeg`, C4 by default, else C3, YASA's
  preference), one EOG (`dd_yasa_eog`: `Left` default, YASA's recommendation, `Right`, `Horizontal`, `Vertical`, `None`) and one chin EMG
  (`dd_yasa_emg`: `Chin EMG declared in tool 2` = `context_channels.emg`, default; `None`; or an EDF channel picked
  by hand, the list filled at scan with every channel name of the recordings, EMG / chin / menton names first,
  read from the headers; the same name for every recording, a recording without it scored without EMG, noted;
  recorded as `emg_choice` / `emg_used`), unfiltered (YASA filters itself and says not to filter before), the
  recording scored whole from t = 0 (epoch i = expert line i). No demographics.
- **SleepFM** (`score_night_sleepfm`): the AASM derivations present among F3, F4, C3, C4, O1, O2 (else up to 3
  other electrodes under generic BAS names), both EOG (`EOG1` = left, `EOG2` = right; without an EOG of one eye, tool 2's
  hEOG as `EOG1`, `sleepfm_eog_roles`), chin EMG and ECG from
  `context_channels`, the respiratory channels found by name with Score_EDF's aliases (`sleepfm_lib.RESP_ALIASES`:
  Thoracic, Abdominal, Flux/Airflow, SpO2, Pulse). At least one channel per modality (BAS, RESP, EKG, EMG), else
  the night is not scored (message). Score_EDF's montage: EEG/EOG band-passed 0.3-35 Hz, EMG 10-100 Hz, then
  SleepFM's own anti-alias + interpolation to 128 Hz + z-score, written to a temporary HDF5 (deleted after).
  YASA and SleepFM read their channels in **one** MNE read (`read_signals`, `include=` the channels needed): the
  same values as Score_EDF's all-channel read when the fastest of them is the file's fastest rate, at a fraction
  of its memory (Score_EDF read the 58 channels of a night at 512 Hz three times: 16-17 GB peak, `MemoryError`).
  **No channel choice for SleepFM, on purpose**: it takes every modality at once and pools the channels of a modality
  (its names must be in its `channel_groups.json`); trained on clinical PSG with a few EEG, 64 electrodes would bring it no
  spatial information and leave its training. The run log names what it reads, one line per set of channels
  (`sleepfm_channels_text`).

**Bipolar hEOG / vEOG (2026-11-30, `tools/plan_context_eog.md`)**: tool 2's `eog_horizontal` / `eog_vertical` (§2), one
bipolar channel each, reach the models **as recorded** (never `eog_reference`), divided by tool 2's factor
(`MODEL_CONTEXT_ROLES`). GSSC: `load_eog` with `SINGLE_EOG_MODES` (labels `hEOG` / `vEOG`, recorded as `eog_used`, shown with
the declared channel in the report); the hEOG is the signal of `L − R bipolar` on one channel, and GSSC learnt its EOG in both
polarities (`FLIP_` copies in `gssc/model_prepare.py`), so the sense of the derivation does not matter. YASA: `score_night_yasa`
reads it like an EOG of one eye but without a reference, with a note (*YASA learnt a left EOG against the mastoid (LOC-M2)*).
SleepFM: the hEOG as `EOG1` when no EOG of one eye is declared (noted), never the vEOG. The vEOG sees blinks more than the
eye movements of sleep: offered in the menus of GSSC and YASA, never chosen by default.
**Measured before choosing the defaults** (2026-11-30, a scratch script scoring like `score_night_yasa` /
`score_night_sleepfm`, Cohen's kappa against the expert, one EDF night of ICEBERG (117: `EOG G` / `EOG D` as recorded, EEG
C3-M2 for YASA, C3 / F3 / O1 for SleepFM, the electrodes tool 2 keeps in that study) and one Curry night of MemoAge (y_S005:
`hEOG` / `vEOG` bipolar, C4-M1 for YASA, the six AASM derivations for SleepFM):

| Night | Model | EOG of one eye (left / both) | hEOG | vEOG | no EOG |
|---|---|---|---|---|---|
| 117 (EDF) | YASA | 0.774 (left) | 0.780 (built `EOG G − EOG D`) | | 0.730 |
| 117 (EDF) | SleepFM | 0.834 (both) | 0.827 (built) | | 0.843 |
| y_S005 (Curry) | YASA | | 0.788 | 0.795 | 0.769 |
| y_S005 (Curry, first 11.25 h) | SleepFM | | 0.593 (hEOG + vEOG: 0.605) | | 0.592 |

The script reproduces tool 3bis (YASA on 117: 0.774, the kappa of the hypnogram 3bis wrote). For YASA the hEOG did better than
no EOG on both nights (+0.050, +0.019; no stage F1 lost more than 0.01), hence `YASA_EOG_PREFERRED` = left, right, **hEOG**.
SleepFM changes little with or without an EOG (within 0.02 on both nights): the hEOG as `EOG1` is neutral, kept as the
user asked. SleepFM had to be cut to 11.25 h on y_S005 (11.8 h, see the TODO *Tool 3bis: follow-ups*). One night per format: an indication, to re-check on
more nights with Section 4 (hEOG vs `None`). AASM E1 / E2 sit 1 cm below / above the outer canthi, so the built `EOG G − EOG D`
also holds a vertical part, unlike a true hEOG.

**The menus offer only what tool 2 declares (2026-11-17, phase 5 ter of `tools/plan_brainvision.md`)**: the EOG menus
(GSSC's modes, YASA's side) list only the choices the context channels allow (`eog_counts` with `GSSC_EOG_ROLES` /
`YASA_EOG_ROLES`, `menu_options`): a study whose single EOG is declared on the right gets *Right only* / *None* and *Right* /
*None*, where *L − R bipolar* and *Left* were the defaults. A choice that not every recording allows is marked `(n/N)`; so are
the EEG electrodes (`eeg_counts`) and YASA's chin EMG (the declared one, and each channel of the files). After a scan a menu
keeps its choice when every recording allows it, else takes the first that every recording allows (GSSC: L − R bipolar,
hEOG, left, right; YASA: left, right, hEOG; never the vEOG), else the one most recordings allow (`menu_default`). A line under the models
(`channels_info`, `missing_channel_lines`, also written in the run log) names the recordings lacking a chosen channel and
what they get, by the rules the models already follow (one-electrode GSSC and YASA's electrode: not scored; GSSC consensus:
without it; an EOG side missing: with the EOG declared, or EEG only; YASA's EOG or EMG missing: without it). A study without
an EOG declared now records `eog_mode` *None* (the same signals as before, when the bipolar default found no EOG).

**EEG reference given to the models** (`dd_ref`, user decision 2026-10-27: tool 2's reference serves the other
tools and is not imposed on the models): **`Contralateral mastoid (as the models were trained)`** (default,
`REFERENCE_CONTRALATERAL`): a left electrode (odd number) minus the right mastoid (M2/A2), a right one minus the
left mastoid (M1/A1), a midline one minus both averaged (`contralateral_refs`), Score_EDF's and the AASM
derivations; GSSC uses MNE's re-referencing when every chosen electrode is on the same side (the test
datasets: C3 on M2, outputs identical to the former ones). A participant without the mastoid needed falls back to
tool 2's reference (noted in the log, the notes and `eeg_reference`). **`As declared in tool 2`**
(`REFERENCE_DECLARED`): the former behaviour. Tool 0's step 3 (`score_night_gssc`) uses the same default.

**Any recording format (2026-11-12, `tools/plan_brainvision.md` phase 3)**: the recordings are found by
`study_files_lib.list_recordings` and read through `recording_lib` (EDF branch = the former reading, so an EDF study gives the
same outputs: checked file by file on `score_edf_equivalence`'s two studies, the three models). In the libraries:
- **Mastoids of a 10-10 cap**: `TP9` / `TP10` added at the end of `LEFT_MASTOIDS` / `RIGHT_MASTOIDS` (the first name found is
  used, so M1/M2 or A1/A2 keep their precedence). The derivation labels stay `C3-M2`; `eeg_reference` names the stand-ins:
  `contralateral mastoid: C3-M2, C4-M1 (M1 = TP9, M2 = TP10)`. `eeg_options` leaves out the mastoids and the channels tool 2
  declared as context channels (kept in the remap under another name).
- **Online reference** (a BrainVision reference absent from the file, e.g. Cz): the first lazy read leaves it out
  (`add_online_reference=False`: recreating it loads every channel), and it is recreated (`recording_lib.recreate_online_reference`)
  only when a derivation needs it: Cz on both mastoids, an average reference.
- **EOG recorded against the online reference** (`eog_reference`, GSSC's `load_eog`, YASA's and SleepFM's `read_signals`): an EOG
  channel of an EEG input (BrainVision: unit µV and no gradient in the `[Comment]`, `brainvision_lib.channels_on_online_reference`)
  also holds the EEG of the reference electrode, inverted. It gets the reference of the EEG: the mastoid of the other side with
  the contralateral reference (left eye on M2, right eye on M1), tool 2's reference otherwise (`average` = every EEG of the
  remap). Left as recorded: an EOG of an auxiliary input, any EDF (its header does not say), the L − R derivation of two EOG, tool 2
  declaring no reference, a missing mastoid (noted). Written in the additive `eog_reference` key of `_scoring_params.json` (e.g.
  `EOG-R = IO - TP9 (IO recorded against the online reference Cz)`) and an *EOG reference (model)* report row, absent otherwise.
- **SleepFM's belt**: `Respi`, `Resp`, `Respiration`, `Resp Belt`, `Belt` added to `RESP_ALIASES['Abdominal']` (a single belt
  with a generic name is taken as abdominal, a convention). SleepFM needs a channel in each modality: without them it could
  not score such a recording.
- **Channel checks** (see *Cross-cutting → Channel checks*): each model's channels are checked after it scored
  (`channel_checks`: its electrodes, their reference channels, its EOG, and the context channels it uses: YASA's chin EMG when
  it is tool 2's, SleepFM's ECG and EMG). Each warning is a `⚠️ channel check:` line of the log, a *Channel checks* report row
  (with the ways out: another electrode, tool 2's reference, EOG = None, the participant rescored alone) and the additive
  `channel_quality_warnings` list of `_scoring_params.json`, absent when there is nothing to say. Nothing is changed and the
  night is always scored. Tool 0's step 3 runs the same checks and shows them with its notes.

**SleepFM model files** (`sleepfm_lib`): not a Python package but 9 files of the official repository
(`zou-group/sleepfm-clinical`, commit `2bcbae04`, CC BY-NC 4.0), each listed with its SHA-256 (`SLEEPFM_FILES`,
~29 MB). Looked for in `SLEEPFM_ROOT` when that variable is set, else in `%LOCALAPPDATA%/DreamToolkit/
sleepfm-clinical-2bcbae04/`, where `download_sleepfm` fetches them (stdlib `urllib`, Windows certificate store:
works on the ICM network) the first time: from Run, or from the *Download SleepFM now* button, with a progress
bar and messages; a file is renamed into place only once its fingerprint matches. `torch.load(weights_only=False)`
(official weights, checked): runs on torch ≥ 2.6 too. The two models are loaded once per session. One pass gives
the 5-s probabilities **and** the staging head's BiLSTM output (captured by a hook, kept for recalibration B:
Score_EDF ran SleepFM a second time for it). The last incomplete 5-min chunk is covered by a second pass whose
chunks end at the recording end, on **30 min of context** (`TAIL_CONTEXT_CHUNKS` = 6; Score_EDF re-ran the encoder
on almost the whole night for those few minutes; `SLEEPFM_FULL_TAIL = True` in cell 8 restores it). The 5-s
probabilities are averaged over each 30-s epoch from t = 0 (overlap weights) for the hypnogram.

**Outputs per model** (`<algo>` = `gssc`, `yasa`, `sleepfm`; GSSC's below, unchanged except the added
`eeg_reference` field and report row): `{id}{output suffix}` beside the EDF (suffix widgets `out_suffix`,
`out_suffix_yasa`, `out_suffix_sleepfm`: `_hypno_<algo>.txt` in a new study, the former `_hypnogram_<algo>.txt` or
the recorded one kept in a study that has it; the run refuses two equal suffixes or one equal to the expert's; the
suffix of each model that wrote at least one hypnogram is recorded in `config_param/file_names.json`), `derivatives/autoscoring_<algo>/` and `reports_autoscoring_<algo>/` with the same files and
columns as GSSC's (`stage_<algo>`, `n_epochs_<algo>`, the long confusion's `<algo>` column, `pct_<algo>_*`; no
`winning_combination`), their own database report and `failed_autoscoring.tsv`. YASA's / SleepFM's
`_scoring_params.json` record the channels used, the reference, the versions (SleepFM: commit, folder, tail
context, band-pass, device). SleepFM adds `{id}_hypnodensity_5s.tsv` (`file_id, step_idx, start_s, stop_s, p_W …
p_R, source` primary/tail, full precision) and `{id}_sleepfm_features.npz` (`features`, `fc_weight`, `fc_bias`,
`start_s`). **Skip**: per model (a participant counts as processed when every ticked model's outputs are complete,
recomputed when the ticks change; at Run, a model already complete for a participant is skipped, the others run);
complete = hypnogram + hypnodensity + report (+ SleepFM's 5-s table and features). **A scoring kept by Skip although
made with other settings** (2026-10-28) is still skipped (the warning only names the change): its
`already scored, skipped.` line gets `⚠ made with other settings (then → this run): EEG C3, C4 → C3; EOG L − R bipolar → None (untick
Skip to redo it)` and the run ends with a count. The participants every ticked model already scored, left out by the
participant selector, are checked before the loop. The settings compared, read back from the night's
`_scoring_params.json` (`stored_scoring_settings`, nothing added to the file) against the notebook's `run_settings`
(`scoring_settings_mismatch`, `autoscoring_lib`): the EEG reference choice (a contralateral run that fell back to
tool 2's reference for want of a mastoid counts as contralateral, from its notes; a GSSC file without
`eeg_reference` predates the choice: tool 2's reference) and the expert hypnogram suffix (`none` when none was
found; compared like a path) for every model; GSSC's mode, electrodes (only those the night has: a ticked electrode
it lacks would not change its scoring) and EOG mode; YASA's electrode (its derivation `C4-M1` read back as `C4`), EOG
and chin-EMG choices; SleepFM's tail context (`SLEEPFM_FULL_TAIL`). The choice is compared, not its effect: an EOG
mode changed on a night without EOG is reported too. Since 2026-11-13, also tool 2's **Divide by** on the context channels
the model receives (`context channels divided by`, `MODEL_CONTEXT_ROLES`: GSSC the EOG, YASA the EOG and the chin EMG,
SleepFM the four; `model_context_gain`, `context_gain_text`); a file without `context_gain` was made without one.

**Context channels divided by tool 2's factor (2026-11-13, see §2 *Divide by*)**: the EOG, chin EMG and ECG a model receives
are divided before any derivation (`load_eog`, `read_signals`), each one noted (`EMG (EMG) divided by 100 (tool 2)` in the
`notes`). The part of tool 2's `context_gain` the model receives is written in the additive `context_gain` key of
`_scoring_params.json` and a *Context channels divided by (tool 2)* report row, both absent without a factor. The channel checks
judge the divided signal. On the BrainVision study of the plan, the EMG can then go back to YASA (it was left out while the gain
was unknown).

**Section 4, comparison of the models (step 2)** (`autoscoring_compare_lib`, Score_EDF's `sleephd/alignment.py`,
`recalibration.py`, `scoredf/plots.py`): reads only step 1's outputs and the expert hypnogram (Section 1 suffix,
tool-3 labels: W/N1/N2/N3/R scored, MT / custom / `?` unknown), for the participants chosen in Section 1 (Skip
ignored). *Find the scorings* (`btn_compare_find`) enables the models present (`cmp_checks`: YASA, GSSC, SleepFM,
SleepFM recal A with ≥ 2 nights, recal B with ≥ 3 nights having the features); *Compare the models*
(`btn_compare`). Window = first to last scored expert epoch; 30-s epochs anchored on it; each model's rows
averaged over each epoch (overlap weights); predicted = the most probable stage, except GSSC and YASA (30-s
models) whose own step-1 stage is taken (the same argmax, before the 4-decimal rounding of the TSV). **Recal A**:
temperature + biases (Wake reference), leave one recording out; **recal B**: refit of SleepFM's final layer on the
saved features, penalty by inner cross-validation, leave one out. Each model is given its own training channels, so two
models may not see the same EEG (night 100: YASA on C4-M1 fails, κ 0.11, a poor C4-A1; GSSC's consensus does not): to
compare them on equal inputs, give them the same electrode in Section 2.
Intended changes from Score_EDF: an epoch with no 5-s step is left out of the recalibration fit (Score_EDF divided
by 0); **N3 is fitted** by both recalibrations when the training nights have N3 (`RECAL_FREE_N3 = 'auto'` in
cell 10; Score_EDF fixed it, its naps had none; `False` reproduces it); torch's thread count is restored after
recal B (Score_EDF left it at 1, slowing a second run); **an epoch a model gave no probability for** (the incomplete
tail a 30-s model drops, the last epoch gssc drops on a night of a whole number of 30-s epochs) is **left out of its
metrics and counted** (`n_not_predicted`), as step 1 compares on the epochs both scored: Score_EDF counted it as a
disagreement (accuracy) and as a sixth class `Unknown` (κ). GSSC's metrics in Section 4 are then step 1's.

**Section 4's outputs in the SomnoLens layout** (`tools/plan_3bis_comparison.md`, 2026-11-23; Score_EDF's
`autoscore_outputs/` before: a former one is left as it is, one log line says it is no longer written). The ported
computation keeps Score_EDF's names inside (`Wake`, `REM`, the display names); the outputs use W / R and step 1's model
keys (`gssc`, `yasa`, `sleepfm`, `sleepfm_recal_a`, `sleepfm_recal_b`; `MODEL_KEY` / `MODEL_NAME`), Score_EDF's empty
`tet` column dropped:
- `derivatives/autoscoring_comparison/<subtree>/{id}_comparison_epochs.tsv` (`toolkit_epochs`): one row per epoch and
  model, `file_id, model, epoch_idx` (from the recording start, as step 1's: the window starts on a whole expert epoch),
  `onset_s, stage_expert, expert_coverage, stage_model, p_W … p_R` (full precision; a stage is empty where the expert
  scored no W/N1/N2/N3/R or the model gave no probability); `{id}_recal_b_layer.npz` (recal B's refitted final layer
  for that night, `weight` 5 × 128, `bias` 5); `derivatives/autoscoring_comparison/recalibration_params.tsv` (one row per
  method and held-out night: `training_nights`, A's temperature, `bias_N1 … bias_R`, train log-loss, convergence; B's
  penalty and inner log-loss per penalty; Score_EDF only logged them).
- `reports_autoscoring_comparison/<subtree>/{id}_comparison.tsv` (`night_agreement`, one row per model: `n_compared,
  n_excluded_expert, n_not_predicted`, every metric of step 1, `n_stages_expert, single_stage_expert`, then the channels
  used, read from step 1's `_scoring_params.json`: `eeg_used, eog_used, emg_used, other_channels` (GSSC: mode and number
  of combinations; SleepFM: ECG, respiration), `eeg_reference`; a recalibrated SleepFM gets SleepFM's), `{id}_confusion.tsv`
  (long `file_id, model, expert, predicted, n`) and `{id}_comparison_report.html` (agreement table, each model's
  hypnodensity over the expert hypnogram, confusion matrices, channels; the single-stage note when it applies).
- `reports_autoscoring_comparison/` root, rebuilt from the per-night files on disk: `global_comparison_summary.tsv`,
  `global_comparison_pooled.tsv` (`pooled_agreement`: per model, `n_nights` and the metrics of the summed confusion
  matrix), `global_confusion.tsv` (summed per model), `global_comparison_report.html` (pooled table, agreement figure: F1
  per stage pooled and κ of each night, single-stage nights left out when `cb_single_stage_out` is ticked; pooled
  confusion matrices; hypnogram grid in figures of `HYPNODENSITY_ROWS_PER_FIG` nights; per-night table; recalibration
  parameters), `failed_comparison.tsv` when a night could not be read.
- **A comparison is one set of nights, no Skip**: the recalibrations learn each night from the others, so a night's
  results belong to the nights compared with it. Each *Compare*, once the inputs are read, **empties both folders** and
  writes every chosen night (data, then per-night tables, then reports, then the database), so the database tables are
  that comparison. The page shows the database view (pooled table, agreement figure, confusion matrices, hypnogram grid)
  and where the reports are; the hypnodensities of each night are in its report.

**Validation against Score_EDF** (`tests/score_edf_equivalence.py`, run by hand in the `autoscore` environment,
2026-10-27): Score_EDF's untouched notebook on 3 simulated 2-h nights with a full PSG montage (every model, both
recalibrations) and its functions on night 100 (no F4: its notebook cannot run GSSC or SleepFM there), against
tool 3bis set to the same inputs (contralateral reference, GSSC on the same electrodes + the right EOG alone,
YASA on C4 + right EOG + chin EMG). Results: with Score_EDF's settings, the **same predicted stage on every epoch
for the 5 models** (720 simulated epochs, recalibrations included) and an identical `agreement_summary.csv`;
probabilities within 5e-5 (GSSC / YASA: step 1 stores 4 decimals). Night 100: GSSC and YASA identical, SleepFM's
primary pass identical on its 5,640 5-s steps, 1 epoch of 941 different in the last minutes (the 30-min tail
context, intended). With the defaults, recalibrations A and B change as intended (N3 fitted: κ 0.893 → 0.911 and
0.979 → 0.983 on the simulated nights). Night 100's copy drops its `DHR` channel: its only 512-Hz channel, which
made Score_EDF's all-channel read upsample every 256-Hz EEG channel to 512 Hz (tool 3bis reads them at 256 Hz; on
the original file 5 / 2 / 59 epochs differed for GSSC / YASA / SleepFM). Time on night 100: tool 3bis 89 s for the
three models (GSSC 43 s, YASA 7 s, SleepFM 39 s) against Score_EDF's 259 s (544 s and a 17-GB peak with `DHR`).
**Since the SomnoLens layout** (2026-11-23) the script maps tool 3bis's tables back to Score_EDF's names and compares
values: the epochs (stages, probabilities) as before, and the metrics through Score_EDF's own epochs scored the way
tool 3bis does (`agreement_metrics`, an epoch not predicted left out), which must give tool 3bis's pooled and per-night
values. Run on 2026-11-23: with Score_EDF's settings the same stages for the 5 models on the 720 simulated epochs
(probabilities within 5e-5, recal B identical), metrics identical except GSSC's: the simulated nights last exactly 2 h, so
gssc drops the last epoch of each (3 epochs not predicted; accuracy 0.7208 → 0.7238, κ 0.6245 → 0.6281; Score_EDF's
epochs scored like tool 3bis: within 5e-5, the 4 decimals of the TSV); the defaults' recalibrations as above; night
100: GSSC and YASA identical (no epoch not predicted), SleepFM 1 epoch (the tail context).

**Same models in the user environment** (`somnolens`: python 3.12, numpy 2.2, torch 2.8, YASA 0.6.5, antropy
0.1.9) against the `autoscore` run above (python 3.10, numpy 1.26, torch 2.5.1, YASA 0.7.0, antropy 0.2.3), night
100, same settings: SleepFM identical (5,652 5-s steps, max difference 2e-6, 2026-10-27), GSSC identical (same
stage on 941 / 941 epochs, probabilities equal to the 4 stored decimals, 2026-10-29), YASA **not quite**: 2 / 941
epochs differ on C3-M2 (κ 0.51 in both), 190 / 941 on this night's poor C4-A1 (an uncertain model, where a small
feature change flips the stage). The only cause is **antropy**: its 0.2 fixed an off-by-one in the Higuchi
fractal dimension (`range(1, n_max)` → `range(1, n_max + 1)`), one of YASA's features (the other 140 features
are equal), while YASA's classifiers (the `_0.5.0` files, 2021, byte-identical up to YASA 0.8.1) were trained
with the former computation. Hence **`antropy<0.2`** wherever YASA scores: the model then sees its features as
trained, and a study scores the same in every environment. YASA's results depend on that version, so it belongs
in the provenance: YASA's `_scoring_params.json` records `antropy_version` beside `yasa_version` (since 2026-11-20).

**YASA 0.8** (version refresh of 2026-11-20, *Conda environment*): `SleepStaging.predict_proba()` is removed, so
`score_night_yasa` takes the probabilities from `predict().proba` (a `yasa.Hypnogram`; its `WAKE` / `REM` columns
renamed `W` / `R` as before), and silences YASA through `logging.getLogger('yasa')` (`yasa.logger` is gone). Its
classifiers are the same `_0.5.0` files but its feature computation was rewritten; measured on night 100 with
`score_edf_equivalence`'s settings, former `somnolens` (YASA 0.6.5, torch 2.8) against the new one (YASA 0.8.1, torch
2.14 from PyPI): YASA identical on C4 and on C3 (stages and stored probabilities), GSSC and SleepFM the same 941 stages
(probabilities within 1e-4), the three hypnograms byte-identical; against Score_EDF, YASA still differs on 5 / 941
epochs (antropy 0.2). On the synthetic nights, YASA 0.8's probabilities move by at most 0.01 on 12 epochs, stages
unchanged. Time on night 100: 86 s for the three models (117 s before).

**Code location** (tool-0 redesign, phase 2): the computation and the figures live in
**`tools/autoscoring_lib.py`**, moved verbatim from the notebook's former cell 2, with the guarded GSSC import
(`GSSC_OK` / `GSSC_MSG` / `GSSC_VERSION` / `TORCH_VERSION`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`) and
**`score_night_gssc`**, the scoring steps of `score_one` (EEG + EOG + `run_gssc`, missing-electrode rule) lifted
unchanged (the former tuple wrapper `score_night` of tool 0 was removed on 2026-11-12: tool 0 reads the dict, checks
included). The notebook imports them by name (cell 2) and keeps its UI, its writes and its reports; tool 0's
step 3 calls the same functions. Move proven output-neutral (`tests/outside_chain.py` + `refactor_check.py`:
86 files, both datasets, no difference). Edit the library, not the notebook, for any scoring or figure change. Its
reading helpers (`drop_suffix_duplicates`, `adapt_remap_dict_to_suffixes`, `read_edf_start_datetime`,
`load_json_lenient`, `load_custom_stages`) come from `edf_io_lib` (phase 8, no copy any more).

**Inputs**: the EDF files (recursive scan of the study folder), tool 2's channel configuration, found by
`study_files_lib.find_input` and listed under *Inputs found* (`fc_config`, required: an EDF absent from it is listed and not
scored) and, optionally, the expert hypnogram (tool 3 format). The expert suffix is pre-chosen like tools 6/7
(`pick_hypno_suffix`, intent `expert`: the name tool 3 recorded, else the longest among ≥ 50 %), the exports, the
toolkit's hypnograms and the three output suffixes set aside (the output suffixes are pre-filled first);
empty or missing file = scored without comparison (non-fatal).

**Signals**: EEG = tool 2's harmonized names minus the reference channels and EOG-like names
(`EOG_NAME_RE`), read with `include=` (remap keys), `drop_suffix_duplicates` + `adapt_remap_dict_to_suffixes`,
then **referenced** as chosen in `dd_ref` (above: contralateral mastoid by default, or tool 2's `ref_channels`
list / `'average'`; GSSC was trained on referenced derivations such as C3-M2). EOG = tool 2's
`context_channels.eog_left/eog_right`, read **apart** from the
EEG (a joint read would upsample to the fastest rate), resampled to the EEG rate and cut/zero-padded to its
length. EOG mode: **`L − R bipolar`** (default, Thomas's example script) / `L and R separately` / `Left only` /
`Right only` / `None` (a side not declared: EEG only, noted).
No EOG declared → EEG only, with a ⚠. No other preprocessing: GSSC filters 0.3–30 Hz itself and cuts
2560-sample (30 s) epochs from t = 0, dropping the incomplete tail, so epoch *i* = expert line *i*. **A recording lasting
a whole number of 30-s epochs loses its last, complete, epoch** (found on 2026-11-23, the synthetic nights last exactly
480 epochs): gssc 0.0.9's `prepare_inst`, behind its own `mne_infer` too, takes the time of the last sample
(`raw.times[-1]`, one sample short of the duration) as the duration and crops the "overshoot" of 29.996 s; one sample
more and every epoch is kept. Not in gssc's documentation (its README never describes the cut, the `cut` docstring
of `EEGInfer` only says that time left over is cut); reported on its repository as issue #9, *Missing epoch when night
duration is divisible by 30s* (2025-08-25, still open and unanswered on 2026-11-23; `prepare_inst` unchanged on its
main branch). Said, not corrected, so the stages stay gssc's own (and Score_EDF's): `score_night_gssc`
adds a note (log, report, `_scoring_params.json`, tool 0) and that epoch stays out of the comparison (step 1 compares
on the shorter hypnogram, Section 4 counts it in `n_not_predicted`).

**Scoring mode** (`tb_mode`): **Several electrodes (consensus)** (default since 2026-10-27, Score_EDF's choice:
one checkbox per electrode, `eeg_checks`, ticked by default = the electrodes GSSC was mostly trained on,
`GSSC_TRAINED_EEG` = C3, C4, F3, F4, those present, else the first electrode; never every electrode, which on a
dense montage would multiply the combinations; *Tick all* / *Untick all* buttons; a hint under them,
`consensus_hint`, says why these are ticked, advises 2 to 4 electrodes and counts live the passes over the night,
`(n EEG + 1) × (EOG choices) − 1`, orange above 4 electrodes) or **One electrode (fast)**
(`dd_eeg`, C3 else C4 else the first; GSSC's authors advise 1-2 EEG for speed). A participant lacking the single
electrode is **not** scored (no silent substitution); in consensus mode the electrodes present are used. On the
test datasets (C3 the only one of the four) the consensus gives the former one-electrode results, only
`scoring_mode` changes.

**Consensus rule = GSSC's native `loudest_vote`**: every combination of the signals is scored (each EEG or
none × each EOG or none, minus "nothing": 3 combinations for 1 EEG + 1 EOG, 7 for 3 EEG + 1 EOG) and, **per
epoch, the most confident combination wins** (lowest entropy of its predicted stage). Not a majority vote nor
a mean. **Hypnodensity**: gssc 0.0.9's `mne_infer` returns only the stages (the GitHub version also returns
the probabilities but is not released), so `gssc_combination_logits` reproduces its loop step for step with
gssc's own functions (`prepare_inst`, `permute_sigs`, `epo_arr_zscore`, `check_flip_chan`, the two networks)
and keeps every combination's output. The stage is `gssc.utils.loudest_vote` of those outputs, the
probabilities the softmax of the winning combination (what the GitHub version returns), and a guard checks
that `argmax(probs)` equals the stages. **Verified identical to `mne_infer`** (941/941 epochs on night 100,
both modes). Re-check this loop before upgrading gssc (hence the pin). The per-combination outputs make other
consensus rules (mean of probabilities, majority vote) a later addition. Thomas's example script, which
averages the softmax over combinations while taking the stage from `loudest_vote`, is deliberately not followed.
torch ≥ 2.6 refuses the weights packaged with gssc (`weights_only=True`):
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` is set before the model loads.

**Comparison**: on `min(n_gssc, n_expert)` epochs (⚠ when they differ by > 1), restricted to expert labels
W/N1/N2/N3/R (MT, custom stages, `?` left out and counted). **One function, `autoscoring_lib.agreement_metrics(cm)`**
(`tools/plan_3bis_comparison.md`, 2026-11-23), gives every metric from the 5 × 5 confusion matrix (rows expert, columns
model): the same for one night, for every night pooled (the summed matrix) and in Section 4. Accuracy, Cohen's κ and
per-stage F1 (`sklearn`, `labels=` the five stages, on the pairs rebuilt from the counts: the values of the epochs
themselves), **MCC** (`matthews_corrcoef`, multiclass), **macro-F1** and **balanced accuracy** (mean F1, mean recall,
over the stages the **expert** scored), `n_stages_expert`, `single_stage_expert`. A stage the model gives but the expert
never scored has an F1 of 0, a stage absent from both sides an empty F1.
- **Macro-F1 over the expert's stages** (option A, user decision 2026-11-23). There is no standard: YASA's evaluation
  code (its validation notebooks) and U-Sleep's (U-Time's `evaluate.py`) take the 5 stages with a stage absent from both
  sides counted as F1 = 1 (sklearn's `zero_division=1`), YASA's second validation and U-Time's pooled `cm.py` the union
  of expert and model stages (sklearn's default), deep-learning benchmarks a macro-F1 pooled over every test epoch. On
  a night with the 5 stages the three agree; they part on naps and on nights without N3. Over the expert's stages the
  value stays stable (on a nap of 40 epochs, one epoch given to a stage the expert never scored costs 0.29 with the
  union, 0.008 when it goes to a stage the expert scored), every model of a night is averaged on the same stages, and it
  follows the balanced accuracy's logic. The per-stage columns keep the other conventions computable.
- **Single-stage nights**: the expert scored one stage only (strict rule, `n_stages_expert == 1`; a nap where the
  participant stays awake). κ is then 0 (undefined when the model gives that stage everywhere) and MCC 0 by construction,
  whatever the model; accuracy, balanced accuracy and macro-F1 all give the share of epochs given the expert's stage. Such
  a night is flagged (the column, a ⚠ log line, a note in its report and in tool 0's table), never left out of its own
  table. The literature meets the same wall on 40-min MWT recordings (Malafeev et al. 2021, *Front. Neurosci.*: no
  per-patient kappa, a pooled one only). The Section 1 option `cb_single_stage_out` (*Leave single-stage nights out of
  the kappa and MCC across nights*, ticked by default, under the expert suffix) acts only on what summarises several
  nights: the per-participant figure of the database report and Section 4's kappa of each night. The pooled values keep
  their epochs, and no per-night file changes (nothing to record, no Skip question).
- **Labels tool 3 does not write** (2026-11-23): anything but W/N1/N2/N3/R, MT, `?` and the declared custom stages
  (`edf_io_lib.unexpected_stage_labels`, the rule tools 7 and 9 use too), found in a hypnogram that skipped tool 3 (`Wake`, `REM`, `S1`, `0` to
  `5`...). Their epochs are left out like MT, so a night scored in `Wake` / `REM` would otherwise be compared on its NREM
  only, with no sign of it. Step 1 and Section 4 give a ⚠ that lists these labels and their epoch counts
  (`unexpected_labels_note`), in the log and in the report (step 1: in the participant's notes, so also in
  `_scoring_params.json`). Section 4's reader (`read_expert`, from Score_EDF) upper-cases the labels and reads `WAKE` /
  `REM` as W / R, so its warning lists only the labels it leaves out. A hypnogram written by tool 3 gets no warning and
  no output changes.

Confusion matrix (rows expert, columns GSSC; colour (full ColorBrewer Greens, white to `#00441b`; text white on the dark cells, luma < 0.5) and bold text = % of the expert row, the main reading,
comparable across stages and nights; the epoch count in small type below, in parentheses, says how many
epochs that % rests on).
Measured on two real test nights with C3 (+ EOG L−R for 100): κ 0.71 (100) and 0.79 (731).

**Expert stages outside W/N1/N2/N3/R** (custom stages declared in `config_param/custom_stages.json` by tool 3,
read at scan with the toolkit's `load_custom_stages`; MT; any other label grouped as `other`): GSSC cannot
produce them, so they **stay out of κ / accuracy / F1 / confusion matrices** (counted in `n_excluded_expert`).
Instead, a **dedicated section** (per-participant report, and pooled in the database report) shows, per such
stage, its number of epochs, its **mean hypnodensity** and the **% of its epochs per GSSC stage**
(`non_aasm_profile`), as horizontal stacked bars, next to the same bars for the five AASM expert stages
(reference rows above a line), to see which stage a custom one resembles. Present only when the night has such
epochs. Order: AASM, then the custom stages in `custom_stages.json` order, then MT, then other. The expert
hypnogram also draws them as rows below N3 (empty rows on the GSSC panel, same layout), custom stages in their
tools 6/7 colour (`CUSTOM_STAGE_PALETTE` by rank in `custom_stages.json`), MT / other grey. The hypnodensity
overlay keeps a gap on them.

**Clock time**: the recording start is read from the EDF header (`read_edf_start_datetime`, offsets
168/176, the toolkit's helper) through `recording_start`, which treats `01.01.85 00.00.00` (the EDF+ placeholder
of an anonymised, unknown start) as unknown. It is stored as `recording_start` (ISO, or null) in
`_scoring_params.json`; nights scored before that field fall back to their EDF header at report time
(`night_start_hours`). Clock hours use a **noon-to-noon scale** (`clock_hours`: before 12:00 → +24 h) so a
night crossing midnight stays continuous (a daytime nap falls to the left of the nights). The per-participant
hypnograms and hypnodensity keep their relative axis (hours from recording start) with a **second clock-time
axis under it** (`add_clock_axis`, ~0.65 inch below whatever the panel height). The database report's stacked
hypnodensities are drawn **on clock time** (one shared window, full hours around the earliest start and latest
end, `HH:MM` ticks every hour up to 12 h, else every 2 h, midnight dashed), so early and late sleepers stand
out; the nights with an unknown start go to a separate figure on the relative axis.

**Outputs** (data before report; skip gate = automatic hypnogram + hypnodensity + report, partial → ⚠ +
rescore; database tables rebuilt by globbing the per-file tables, **excluding the `global_*` files**, which
share the `_confusion.tsv` / `_custom_stages.tsv` suffixes and would otherwise be counted again; the run
refuses an output suffix equal to the expert one):
- beside the EDF: `{id}{output suffix}` (default `_hypno_gssc.txt`, formerly `_hypnogram_gssc.txt`), one label per line, tool-3
  format, so tools 5–9 can use it through their hypnogram suffix.
- `derivatives/autoscoring_gssc/<subtree>/{id}_hypnodensity.tsv`: `file_id, epoch_idx, onset_s,
  stage_gssc, p_W, p_N1, p_N2, p_N3, p_R, confidence` (max probability), `winning_combination`,
  `stage_expert` (empty without one), `agree` (empty when the expert label is not W/N1/N2/N3/R).
- `derivatives/autoscoring_gssc/<subtree>/{id}_scoring_params.json`: mode, rule, number of combinations,
  EEG/EOG used, EOG mode, reference, declared EOG, expert suffix, gssc/torch versions, device,
  `recording_start` (ISO or null), notes, date.
- `reports_autoscoring_gssc/<subtree>/{id}_autoscoring_comparison.tsv` (one row: epoch counts,
  `accuracy, kappa, f1_<stage>, macro_f1, balanced_accuracy, mcc, n_stages_expert, single_stage_expert, mean_confidence,
  scoring_mode, eeg_used, eog_used, status`; the five columns after `f1_R` added on 2026-11-23, absent from a night
  compared before: `–` in the database tables, which say how many such nights there are and point to Section 4 or to
  Skip unticked),
  `{id}_confusion.tsv` (long `file_id, expert, gssc, n`, removed when no comparison is possible) and
  `{id}_autoscoring_report.html` (parameters, hypnograms expert/GSSC (grey line, REM red at the line's width, as every tool),
  hypnodensity with the expert hypnogram as a black line over it (stage names on the right axis),
  agreement table, confusion matrix, then the non-AASM section when present). Stage colours = the toolkit's
  `BASE_STAGE_COLORS`.
- `reports_autoscoring_gssc/<subtree>/{id}_custom_stages.tsv` (only when the night has expert epochs outside
  W/N1/N2/N3/R; removed otherwise): one row per expert stage, `file_id, stage_expert, kind`
  (`aasm_reference` / `custom` / `MT` / `other`)`, n_epochs, p_W … p_R` (mean hypnodensity)`,
  pct_gssc_W … pct_gssc_R`, `labels` (the raw labels grouped in `other`).
- `reports_autoscoring_gssc/` root: `global_autoscoring_summary.tsv`, `global_confusion.tsv` (pooled),
  `global_autoscoring_pooled.tsv` (one row: `n_nights`, the counts and every metric of the pooled confusion matrix),
  `global_autoscoring_report.html` (the pooled metrics, pooled confusion matrix, κ / MCC / accuracy / balanced accuracy /
  macro-F1 per participant with their medians (single-stage nights out of κ and MCC when `cb_single_stage_out` is
  ticked, their number written under the figure), **every
  participant's hypnodensity stacked** on one shared **clock-time** axis with its κ (`κ –, 1 stage` for a single-stage
  night; see *Clock time*), the expert hypnogram drawn
  over it as a black step line when available (W on top, then R, N1, N2, N3; a gap where the expert label
  is outside W/N1/N2/N3/R), split into figures of `HYPNODENSITY_ROWS_PER_FIG` = 20 rows, read from the
  `_hypnodensity.tsv` files on disk; the pooled non-AASM section; then the table),
  `global_custom_stages.tsv` (per expert stage, the per-night means weighted by `n_epochs`, + `n_nights`;
  pooled over the nights that have non-AASM epochs, reference rows from the same nights),
  `failed_autoscoring.tsv` (merged on `file_id`: a participant rescored successfully leaves it).

### 4. Event Label Harmonization (`4_remap_events_edf_voila.ipynb`)

Interactive tool to **visualize** the scored-event configurations present across a heterogeneous database and **harmonize** their raw labels to a single canonical vocabulary: the event analogue of tool #2 (channel selection & remapping). Scored events are annotated during sleep scoring and exported by Profusion/Compumedics (apnea, hypopnea, arousals, limb movements, PLM, SpO2 desaturation…).

**Event sourcing (TXT-first / CSV / XML-fallback)**: a shared `load_events(edf_path, txt_suffix='_ScoredEvents_Export.txt', csv_suffix='_event_xml.csv')` helper reads three Compumedics companions in priority order, (1) the `*_ScoredEvents_Export.txt` **text export** (the "classic" Profusion/Curry French export: comma-separated, **no header**, `HH:MM:SS` clock time + `M:SS[.s]` duration + French label, **encoding sniffed**, UTF-16 with BOM or UTF-8/ANSI, and parsed inline by `load_events_from_txt`, mirroring `curry_io._parse_events_txt`), (2) the event CSV (`Name, Start, Duration` in seconds), (3) the `<ScoredEvents>` of the `*.edf.XML` (Profusion `CMPStudyConfig`, `<Input>` ignored). For the harmonization scan **only the names are needed**, so the `.txt` clock times are *not* converted (Start/Duration `NaN`, no EDF-header read). `read_edf_start_datetime()` (EDF header offsets 168/176, 2-digit-year clipping) supplies the recording-start datetime that converts them to seconds **only** in the 1bis check. CSV and XML were verified equivalent on ICEBERG. The `<ScoredEventSettings>` catalogue is **not** used for grouping.

**BrainVision recordings (2026-11-12, `tools/plan_brainvision.md` phase 4)**: the `.vhdr` are found by
`study_files_lib.list_recordings` (a conflict with an `.edf` of the same name is said), and the 1bis check takes the start
of the recording from `recording_lib.read_start_datetime` (the `.vmrk` for BrainVision; `None` for a recording paused,
its clock no longer following the samples: the line says so). A BrainVision recording has no `*.edf.XML`, so the check
lists it as *missing XML*. The tool's former copy of `read_edf_start_datetime` is gone (`test_edf_io_sync.py` updated).

**Event files of this study (2026-11-12, phase 4 bis)**: four boxes under the inputs (*TXT export*, *CSV*, *XML*,
*Summary export (lights)*), widgets `cb_files` / `suffix_boxes` / `save_files_button` / `out_files`, saved as the
`event_files` key of `config_param/file_names.json` with the mapping or alone (**Save the declaration**). Their rules:
*Cross-cutting → Event sourcing → Declared event files*. The summary export, read by tool 5 only, gets its own suffix
field here (`summary_suffix`, detection: the `.txt` whose name contains `summary`) so that the declaration carries it.

**Configurable event suffixes**: two editable text fields, **`TXT suffix:`** (default `_ScoredEvents_Export.txt`) and **`CSV suffix:`** (default `_event_xml.csv`), drive `event_companion_paths(edf_path, txt_suffix, csv_suffix)`, so datasets exported with different suffixes are supported. On folder selection **both** are **auto-detected** (mirroring the hypnogram-suffix detection of `6_quality_overview`, see *Cross-cutting procedures*): for the TXT the `.txt` files **whose name contains `event`** are scanned (so hypnogram `.txt` are not counted), for the CSV the `.csv` files. Candidate suffixes are counted and each suffix menu (*Voila page conventions → Suffix menus*) pre-set on the **most frequent** suffix (shortest on ties), with the number of recordings that have it and the ones that miss it under it. The XML fallback (`.edf.XML`) is auto-derived, no field.

**Existing mapping and file name** (2026-11-04): the existing mapping is a line of the *Inputs found* list (`fc_mapping`,
`find_input`, ℹ️ *a new mapping is started* when absent); *Choose another…* starts from another file, e.g. another cohort's.
`load_existing_mapping()` reads that selection, for the info line, the skip, the merge and Verify. The file Section 4 saves is
`config_param/<file name>` (`fname_text`, in the *Advanced* box of Section 1, a study keeps its name); the save records it
under `event_remap` in `config_param/file_names.json` and becomes the line's file (*saved by this tool*).

**Configuration grouping**: files are grouped by their `frozenset` of **unique event labels actually present**, two files with the same unique labels share one configuration even if their event counts/timing differ.

**Workflow (sections):**
1. **Scan**, select the study folder (recursive `rglob('*.edf')`). Selecting the folder only refreshes an info line **and auto-detects both the TXT and CSV suffixes** (editable `TXT suffix:` / `CSV suffix:` fields, colour-coded detection lines, see *Configurable event suffixes* above), the scan runs on an explicit **Run scan** button. The scan summary reports the per-source counts (`N from TXT, N from CSV, N from XML fallback`), then a `⚠️ [id] …` line for each recording whose event file was found but not read (*Cross-cutting → Event sourcing*: which file, why, what was read instead). A **"Skip labels already mapped"** checkbox (on by default) hides labels already present in an existing `event_remap.json` (incremental harmonization when a new cohort is added).
1bis. **(Optional) text/CSV vs XML consistency check** (on the page: an unnumbered optional sub-section at the end of
Section 1, button *Check text/CSV vs XML*): opt-in button. For every file having both a **primary text source** (the `.txt` if present, else the CSV) **and** the `*.edf.XML`, compares the two `<ScoredEvents>` descriptions **language-robustly** and writes `event_source_mismatch.tsv`. Both sources are first passed through `_canon_events()`: names normalized to the **canonical vocabulary** (`suggest_canonical`, raw-lowercase fallback) so English (XML) and French (`.txt`) labels compare equal, and start times floored to **whole seconds** (the `.txt` truncates clock times to the second, converted via `read_edf_start_datetime`). `_match_events()` then greedily pairs events **within ±`tol` seconds** (editable **`Match tol (s)`** `BoundedIntText`, default **1**, `0` = strict same-second) in two passes: (1) same canonical label within `tol` (nearest wins), (2) any leftover within `tol` → a **co-occurring pair with different labels**. Each event ends up **matched** (same label, within `tol`), **cooccur_difflabel** (paired in time but different canonical label, a candidate same-event whose names are not yet harmonized, e.g. a cross-language pair: the key discovery aid, if the paired labels are unrelated they may instead be two distinct events within `tol`), **only_in_primary** (no counterpart, e.g. an export that omits snoring) or **only_in_xml**. `status = match` only when all three "diff" buckets are empty. The default ±1 s absorbs the common case where the two Compumedics exports round a start one second apart (verified on ICEBERG: 2/53 hypopnea were exactly 1 s off). Opt-in because it reads both files per EDF.
2. **Visualize configurations**, because two files sharing the same label names can still form distinct configs (a config = the exact set of labels *present*, so a missing label splits it off), the configs are not stacked: a **dropdown** ("Show config:") selects one configuration to detail (its sorted unique labels + file/label counts), and a **"Show file ids" toggle button** (replacing the old `<details>` arrow) shows/hides that config's file-id list in a scrollable box. The global table of every raw label (file count + total occurrences + suggested canonical) is kept below.
3. **Harmonize labels**: one editable row per unique raw label (combobox pre-filled from `DEFAULT_EVENT_MAPPING`, free text allowed), with an **ignore** toggle (stored as `null`). Filtered by the skip checkbox. Each row is a bordered, column-aligned line for readability (the row layout forces `overflow='hidden'` so the jupyter-widgets default `.widget-box { overflow:auto }` does not raise a stray per-row scrollbar: see CLAUDE.md). A **"Validate mapping & ignores"** button summarizes the choices (N mapped / N ignored / N left empty, warning on empties) and **unlocks** the Section 4 save button (which starts disabled). Editing any row after validating (or re-running the scan / toggling the skip checkbox) re-locks Section 4 and clears the previous save preview, so the saved JSON always reflects the latest Section 3 selection.
4. **Preview & save**: enabled only after Section 3 validation. Builds a flat `{raw_label: canonical_label}` mapping and **merges** it into `config_param/event_remap.json` via the lenient JSON loader (labels mapped this session replace their old value, all others kept, keys sorted). Unmapped non-ignored labels are reported and not saved.
5. **Verify**: applies the saved mapping to every configuration, reports the resulting harmonized labels, and passes when no raw label is left unmapped (ignored labels count as handled). A scope dropdown can restrict the view to configs with unmapped labels.

**`DEFAULT_EVENT_MAPPING`** (editable suggestions, snake_case canonical vocabulary): apnea subtypes kept (`apnea_obstructive` / `apnea_central` / `apnea_mixed`), `hypopnea`, `spo2_desaturation`, arousal subtypes kept (`arousal_respiratory` / `arousal_spontaneous` / `arousal_limb` / `arousal`), limb laterality collapsed (`limb_movement`, `plm`), plus `snore` and `spo2_artifact` (from the French export's `Ronflement` / `Artéfact SpO2`). `suggest_canonical()` matches the English exact dict first (tolerating a trailing `(Left)`/`(Right)` marker), then falls back to **accent-insensitive French substring rules** (`FRENCH_EVENT_RULES`, via `_strip_accents`): informative tokens (`aro spont/res/plm`, `apnee obstructive/centrale/mixte`, `hypopnee`, `desaturation`, `artefact spo2`, `ronflement`, `plm`) so the variable-numbered `Micro-éveil N ARO …` labels still pre-fill. The French rules serve every format (the Curry exports are French too).

**Outputs** (under `<study_folder>/config_param/`):
- `event_remap.json`: global flat `{raw_label: canonical_label}` (`null` = ignore), merged across runs
- `event_source_mismatch.tsv`, only if the 1bis text/CSV-vs-XML check is run. Columns `file_id, primary_source` (`txt`/`csv`)`, match_tol_s` (the ±tolerance used)`, n_primary, n_xml, n_matched, n_cooccur_difflabel, only_in_primary` (per-type counts, e.g. `snore×426`, its total replaces the former `n_only_in_primary` column)`, only_in_xml, cooccur_label_pairs` (e.g. `bidule fr↔foobar en×1`)`, status` (`match` / `MISMATCH` / `missing text/CSV` / `missing XML` / `cannot read EDF start datetime` / `error: …`)
- `failed_event_read.tsv`: files with no readable event companion (only if any failed). `reason` = the line of
  `load_events` when a file was found but not read (each file and why), else *no readable event companion*.

### 5. Sleep macrostructure: the classical PSG summary metrics (`5_compute_sleep_macrostructure_voila.ipynb`)

Computes, per recording, the metrics printed on a clinical PSG report, **TIB, sleep onset, SOL, SPT, TST,
WASO, SE (+ SME), latency to N1/N2/N3/REM, stage duration and % of TST, AHI with its
OAI/CAI/MAI/HI sub-indices, PLM index, arousal index**, and optionally **ODI** and **T90 / T88**, from the
**complete scored hypnogram** (tool 3), the **scored events** (tool 4's `event_remap.json`) and the **EDF
header**. Each metric is defined once in the `METRICS` registry (glossary in the reports), its indicative range
and references in `REFERENCE_SOURCES` / `REFERENCES` (see *Glossary and indicative ranges* below). Voila only (no batch
`.py`): the outputs are per-recording TSVs + a **per-recording report** (since 2026-10-13, see
*Per-recording report* below) plus one database-level table / workbook / report. It is the documented **exception** to *Feature tools start
from the clean epochs*: macrostructure needs every scored epoch, not the ones that survived rejection.

**BrainVision recordings (2026-11-12, `tools/plan_brainvision.md` phase 4)**: `macrostructure_lib.read_header_info` gives the
header of any format in the shape of `read_edf_header_info` (an EDF by its binary header, unchanged; a BrainVision
recording through `recording_lib`: the start from the `.vmrk`, one sample per data record, the channels of the file only).
A recording without a usable start (no date, or paused: its clock no longer follows the samples) raises, like an
unreadable EDF header, since the lights and the event exports are clock times. The optional `Light` / `SpO2` reads go
through `recording_lib.read_raw`. The scored events come from `edf_io_lib.load_events`, whose recording start is now
`recording_lib.read_start_datetime`.

**Event files declared in tool 4 (2026-11-12, phase 4 bis)**: `event_files_in_use()` gives the scan and the run the
suffixes of the kinds declared (None for a kind declared absent, every kind without a declaration);
`compute_recording(…, evt_xml=…)`; the fields of the kinds declared absent are hidden (`event_file_boxes`,
`lbl_event_files` says which). A study declared without scored events: *no scored events in this study (declared in
tool 4)* in the scan header instead of the *no event_remap.json* warning, and the `events_source` check reads *no scored
events in this study (declared in tool 4) - event indices are NaN* (event indices NaN, as without events).

**Code location** (tool-0 redesign, phase 3): the constants and helpers (former setup cell: `METRICS`,
`METRIC_INFO`, `METRIC_KEYS`, `PROVENANCE_KEYS`, `REFERENCE_RANGES` / `_SOURCES`, `REFERENCES`,
`AHI_SEVERITY_BANDS`, `OTHER_STAGE_POLICY`, `EVENT_COUNT_WINDOW`, `COST_*`), the computations (former cell 3)
and the figures / HTML helpers (former cell 4) live in **`tools/macrostructure_lib.py`**, moved verbatim, plus
**`compute_recording(p, cfg, custom_stages, event_remap, subject, hypno_suffix, evt_txt_suffix, evt_csv_suffix,
phase=None, stages=None)`**: the computation part of `process_participant` lifted unchanged (header,
hypnogram, lights, macrostructure, events, ODI, T90, checks, provenance; writes nothing; `phase` = the progress
callback, `stages` = a hypnogram replacing the file, used by tool 0 for the rescored one). The notebook imports
its names explicitly (first cell) and keeps the UI, the per-recording writes, the database tables and
reports. The output folder names (`DATA_DIRNAME`, `REPORTS_DIRNAME`) stay in the notebook. Move proven
output-neutral (`refactor_check`, whole chain, both datasets). Edit the library for any metric or policy.

**Inputs and what is never read.** Per EDF (recursive scan of the study folder, `file_id` = EDF stem):
the remapped hypnogram `{file_id}<hypno suffix>` (one label per line, suffix pre-chosen with tool 7's rule,
`study_files_lib.pick_hypno_suffix`: the name tool 3 recorded, else the longest suffix among those present for
≥ 50 % of the max count, the exports and the toolkit's hypnograms set aside), the scored events through **tool 7's `load_events`
chain** (`edf_io_lib`, TXT → CSV → `.edf.XML`, the `.txt` clock times converted with
`read_edf_start_datetime`), and the **EDF header only**: `read_edf_header_info()` is a hand-written
binary read of the fixed header (offsets 168/176 start date-time with the 2-digit-year rule, 184 header
size, 236 record count, 244 record duration, 252 channel count, then the per-channel fields, each placed by
`EDF_CHANNEL_FIELDS`, their names and widths in file order: code review #20, 2026-11-19) giving the start
datetime, the duration (`n_records × record_duration`, file-size fallback when the count is −1) and the
channel names. **edfio is deliberately not used**: `edfio.read_edf(lazy_load_data=True)` crashes on
`tools/test_data/73.edf` (empty EDF+ annotation record). The binary read agrees with MNE's
`n_times / sfreq` on every fixture. The EEG signal is **never** loaded. The only signal reads are one
channel at a time via `mne.io.read_raw_edf(path, include=[ch], preload=True)` (cross-cutting *MNE EDF
signal loading pattern*, `include=` at read time) for the optional `Light` channel and the `SpO2`
channel: 1–4 s per file. The tool-7 copy of `_events_df_from_xml` gains an **additive `Desaturation`
column** (the `<Desaturation>` depth in %, NaN elsewhere) needed by the ODI threshold. Tool 7 itself is
unchanged.

**Epoch arithmetic.** Indices are **0-based**, `lights_on_idx` is **exclusive** (`n_in_bed = on − off`),
`ep = epoch_s / 60` (`Epoch length (s)`, default 30, editable). On `seg = stages[off:on]`:
`tib = n·ep`. `onset` from the sleep-onset rule (below). `last` = last sleep epoch.
`sol = onset·ep`. `spt = (last − onset + 1)·ep`. `tst = n(N1|N2|N3|R in [onset, last])·ep`.
`waso = n(W in [onset, last])·ep`. `other = n(neither in [onset, last])·ep`. `se = 100·tst/tib`.
`sme = 100·tst/spt`. `lat_X = (first X in [onset, last])·ep` (NaN when the stage never occurs).
`X_min = n(X in [onset, last])·ep`, `X_pct = 100·X_min/tst` (the former `slow_sleep = N2 + N3` metric was removed: too project-specific). Stage durations are
counted **within SPT**, which equals the whole-night count under the default onset rule. Under the
variants the sleep epochs before onset are excluded and reported (`sleep_before_onset` info check), so
the four percentages always sum to 100. **No sleep** between lights-off and lights-on → TIB only, every
other metric NaN (never 0), check `no_sleep = fail`, the TSV is still written (the participant stays
visible in the global table) and the recording is *not* listed as failed. Verified identical to
`yasa.sleep_statistics` on the sliced hypnogram (TIB/SPT/TST/WASO/SOL/SE/SME/% to 1e-6, YASA's
latencies are from the record start, so `lat_X = Lat_X − SOL`).

**Hypnogram vs EDF length** (`reconcile_hypno_length`): one extra scored epoch (recording ends
mid-epoch, the usual Compumedics case) → dropped with a warning. One missing → kept with a warning. Any
larger difference → **fatal** (`failed` list): a mismatch that large means a wrong hypnogram or epoch
length. A missing hypnogram is fatal too. Other recordings are unaffected.

**MT / custom / unknown stages** follow **YASA's convention**: counted in TIB (and in SPT when they fall
inside it, as `other_min`), **excluded from TST and WASO**. The consistency check is therefore
`SPT = TST + WASO + other`. Their presence raises the `mt_custom_present` warning, which states the policy
and points to tool 3 for re-mapping. `OTHER_STAGE_POLICY = 'exclude'` in the setup cell carries the
commented alternative `'wake'` (count them as wake, WASO inside SPT). The value used is written to the
`other_stage_policy` provenance column. Custom stages come from `config_param/custom_stages.json` /
the `Custom stages` field like tools 6–9. An unregistered label is treated as "other" and listed.

**Sleep-onset rule** (`dd_onset_rule`): `first non-W epoch` (default = the formulas file / AASM),
`first N2 epoch`, `first of 3 consecutive sleep epochs`. All latencies, SPT and TST follow the chosen
onset. The rule is recorded in `sleep_onset_rule`.

**Lights-off / lights-on** (`dd_lights_source`): `auto` tries, in order, (1) **`{file_id}_Summary_Export.txt`**
(Profusion per-epoch export, comma-separated, French header, UTF-16 with BOM or UTF-8, column
`Luminosité` (editable, matched accent/case-insensitively) **1 = lights ON, 0 = OFF**, suffix
auto-detected among the `.txt` whose name contains `summary`), (2) the **EDF `Light` channel** (per-epoch
median > 0.5 = ON, channel auto-detected by name, editable), (3) two **participant-table columns**
(`lights_off` / `lights_on`, editable names, clock time `HH:MM[:SS]` on the recording date rolled to
the next day when it precedes the start by more than 1 h (the tool-7 midnight idiom) or a bare epoch
index, a blank cell falls back to the recording bound), (4) the **recording start / end**, always with a
warning. Forcing one source that turns out unavailable falls back to (4) with a warning naming it. For
(1) and (2) the per-epoch ON/OFF array is aligned to the hypnogram (truncate a longer one, pad a
one-epoch-short one with its last value, reject a larger mismatch → next source) and the boundaries are
derived with a rule robust to a recording that starts with the light already off: **lights-off = the
first epoch after the last ON epoch preceding the first sleep epoch** (none → start + `no_lights_off`),
**lights-on = the first ON epoch after the last sleep epoch** (none → end + `no_lights_on`). ON epochs
inside the sleep period are counted and reported (`lights_on_inside_sleep`), never used. On the fixtures:
`1DEPA0756_N2` (summary txt, 926 rows vs 927 epochs, a single ON epoch at index 1) → off 2 / on 927.
`73.edf` (Light channel ON at 0–2) → off 3 / on 934. `100.edf` → off 11 / on 941. No fixture has an ON
epoch after the night, so the lights-on = recording-end warning is the normal case there. Every result
carries `lights_source` ∈ {`summary_txt`, `light_channel`, `participant_table`, `recording_bounds`},
the clock times and the epoch indices.

**Events.** Counted in the window `EVENT_COUNT_WINDOW = 'tib'` (onset between lights-off and lights-on,
commented alternative `'sleep_epochs'`) and divided by TST in hours. Canonical labels are classified by
`canonical_event_class`: `apnea_obstructive` / `apnea_central` / `apnea_mixed` / `plm` /
`spo2_desaturation` exactly, **`hypopnea*` and `arousal*` by prefix** (users type variants such as
`hypopnea_obstructive` in tool 4's free-text combobox, and every arousal subtype belongs to the arousal
index). A raw label **absent from `event_remap.json` is not counted** and reported once per recording
(`unmapped_events` warning with `label ×count`, `n_unmapped_events` column): the pointer is tool 4. A
label mapped to `null` is silently ignored. No companion → indices NaN + `events_source` info. A companion
found but not read → an `event_file` warning, its detail the line of `load_events` (each file, why, and the file
read instead: *Cross-cutting → Event sourcing*). No remap → NaN + `event_remap` warning. Never fatal. `ahi = oai + cai + mai + hi` by construction.
**ODI** (`cb_odi`, opt-in): desaturations with depth ≥ `Desaturation depth >= (%)` (default 3, the
current AASM rule, 4 in older studies). The depth exists only in the `.edf.XML`. When the events came from
the txt/csv the XML companion is re-read for the depths (`odi_rule = depth>=3%`), and without any depth
every scored desaturation is counted with a warning (`odi_rule = all_events`). A desaturation without a
depth value is counted regardless of the threshold and reported. **T90** (`cb_t90`, opt-in): the SpO2
channel (auto-detected `spo2|sao2`, editable) is read for the in-bed window. Samples ≤ 0 or below the
`Artefact floor (%)` (default 50) are discarded (`spo2_artifact_pct`, warning above 10 %). `t90_min` =
time < `SpO2 threshold (%)` (default 90), `t90_pct_tst = 100·t90/TST`, plus `spo2_mean_pct` and
`spo2_nadir_pct`. A channel stored as a fraction (max ≤ 1) is rescaled to % with a warning. A channel holding
samples that are not numbers (NaN, infinite: a damaged file, *Recording formats → Samples that are not numbers*) is
not used: T90 is not computed, with a `spo2_channel` warning that says where (until 2026-11-30 those samples were
dropped and T90 computed on the rest; the Light channel of the lights sources is refused the same way, and the next
source is tried). **T88**
(`t88_sleep_min`, same read, no extra cost): time with SpO2 **≤ 88 %** (fixed ICSD-3-TR adult threshold,
independent of the T90 widget) on the valid samples of the **sleep epochs only** (each sample mapped to its
epoch through `cls['sleep_mask']`, NaN without sleep): ICSD-3-TR sleep-related hypoxemia (G47.36),
criterion A = ≥ 5 min, raised as an `icsd_hypoxemia` **info** check (criterion B, not explained by
hypoventilation / OSA, is clinical). T90 itself is unchanged.

**Consistency checks** (`run_checks` + the checks raised along the way, `status` ∈ ok / info / warning /
fail): `spt_consistency` (SPT = TST + WASO + other), `se_range` (0–100), `tst_le_spt_le_tib`,
`sol_plus_spt_le_tib`, `stage_pct_sum` (±0.1), `latencies_range` ([0, SPT]), `stage_absent` (info),
`hypno_vs_edf_length`, `lights_txt_vs_hypno_length`, `lights_order`, `lights_fallback`, `no_lights_off` /
`no_lights_on`, `lights_on_inside_sleep`, `mt_custom_present`, `sleep_before_onset`, `no_sleep`,
`events_source`, `event_file`, `event_remap`, `unmapped_events`, `event_onsets_in_recording`, `events_outside_window`,
`odi_rule`, `spo2_channel`, `spo2_units`, `spo2_length`, `spo2_artifact`. `n_warnings` = warnings + fails.

**Sections.** **1** study folder (recursive), optional output folder (default = study folder, a `lbl_out_warn` ⚠ when
different: tool 5bis would keep its registry beside tool 5's outputs), event remap
(auto-pointed to `<study>/config_param/event_remap.json`, used when present even if the chooser is not
clicked), optional participant table (`.csv`/`.tsv`/`.xlsx`, join column), the four auto-detected
suffixes (hypnogram, summary txt, event TXT, event CSV), custom stages, **Scan** (header + hypnogram
length + companions + Light/SpO2 channel per EDF, `N / M already processed`, warnings for missing
hypnograms, length mismatches > 1, missing remap, paths > 245 characters). **2** epoch length, lights
source + column / channel names, sleep-onset rule, events on/off, ODI and T90 checkboxes (revealed
parameter boxes derive their initial `display` from the checkbox). **3** the shared participant selector
(*Cross-cutting → Participant selector*; all or a subset, `Skip already processed`, processed =
`{file_id}_sleep_metrics.tsv` **and** `{file_id}_macrostructure_report.html` on disk; a table without its
report is counted in one scan warning and reprocessed). **4** run with two progress bars
(*Header / Hypnogram / Lights / Events / SpO2 / Write*), per-recording `try/except` (fatal → `failed`,
non-fatal → check row), `_sleep_metrics_checks.tsv` written **before** `_sleep_metrics.tsv`, then the
per-recording report **last** (non-fatal: a failure is a ⚠ line and the recording is reprocessed next
time), then the database outputs rebuilt by **globbing the per-recording TSVs from disk**
(workbook and report non-fatal). **5** comparison with a reference table: one row per participant, id
column dropdown, one row per metric with a reference-column dropdown (auto-guessed by
`guess_metric_mapping`: an alias dictionary per metric, `%` normalised to `pct` so `N3 %` cannot match
`N3`, then `difflib` at cutoff 0.8, each column used once) and an absolute tolerance (default 1 min /
1 %-point / 1 event/h, exact for counts). `compare_with_reference` reads `global_sleep_metrics.tsv`
**from disk**, writes `comparison_with_reference.tsv` and rebuilds the report with a comparison section.
A systematic offset on one metric points to a definition difference (lights, onset rule, MT handling,
event window), an isolated one to a scoring / file problem.

**Glossary and indicative ranges.** A markdown glossary cell (definition, formula, typical use,
indicative healthy-adult range per metric) and the `REFERENCE_RANGES` dictionary in the setup cell
(editable, both must say the same thing). Values checked against **Ohayon et al. 2004** (Sleep 27:1255,
meta-analysis of healthy subjects, values read on the fitted age curves of its Fig. 1, R&K scoring) and the
**ICSD-3-TR**: SOL < 30 min, TST 360–480 min, WASO < 30 min (young adults, +10 min/decade from 30 y),
SE > 85 %, REM latency 50–110 min, N1 2–8 %, N2 45–58 %, N3 13–23 % (young adults), REM 18–25 %, AHI < 5
with the 5/15/30 bands (AASM 1999), PLM index < 15/h (ICSD-3-TR), T88 < 5 min (ICSD-3-TR hypoxemia). The
notes give the values at older ages. Arousal index < 15/h, ODI < 5/h, SME > 90 %, T90 < 10 % of TST, mean
SpO2 ≥ 94 % and nadir ≥ 88 % are labelled **convention** (no normative reference, T90 and the nadir are
explicitly *not* ICSD criteria). **Where each value comes from** lives in `REFERENCE_SOURCES` (metric,
value, source, remark) + `REFERENCES` (citations; a bulleted list at the normal size, as in the other tools'
References sections, since 2026-11-02) in the setup cell, rendered by `references_html()` both in a
**collapsible `<details>` section at the end of the notebook** (last cell) and in a *References* section of
the database report: edit a range in `REFERENCE_RANGES` **and** its row in `REFERENCE_SOURCES` + the
glossary cell. They are **indicative only** (age-, medication- and first-night-dependent), used to shade
the report figures and to fill the glossary, never as a diagnostic cut-off, which the notebook and the
report both state.

**Data outputs → `<root>/derivatives/features_macrostructure/<subtree>/`** (`<root>` = the output folder,
default the study folder, `<subtree>` = the EDF folder relative to the study folder):
`{file_id}_sleep_metrics_checks.tsv` (`file_id, check, status, detail`) and `{file_id}_sleep_metrics.tsv`
(long: `file_id, group, metric, value, unit, definition_short`, one row per registered metric, NaN when
not computed, plus the provenance rows `group = provenance`: `lights_source, lights_off_clock,
lights_on_clock, lights_off_epoch, lights_on_epoch, sleep_onset_rule, sleep_onset_epoch,
other_stage_policy, event_count_window, epoch_length_s, n_epochs_hypno, n_epochs_in_bed, n_mt_custom,
event_source, n_events_total, n_unmapped_events, n_events_outside_window, has_spo2, odi_threshold_pct,
odi_rule, spo2_channel, light_channel, recording_start, edf_duration_min, n_warnings`). Metric keys, by group:
`tib_min, sol_min, spt_min, tst_min, waso_min, other_min, se_pct, sme_pct, lat_n1_min, lat_n2_min,
lat_n3_min, lat_rem_min, n1_min, n2_min, n3_min, rem_min, n1_pct, n2_pct, n3_pct, rem_pct`
[macrostructure], `n_apnea_obstructive, n_apnea_central, n_apnea_mixed,
n_hypopnea, oai, cai, mai, hi, ahi` [respiratory], `n_plm, plm_index` [plm], `n_arousal, arousal_index`
[arousal], `n_desaturation, odi` [odi] and `t90_min, t90_pct_tst, t88_sleep_min, spo2_mean_pct, spo2_nadir_pct,
spo2_artifact_pct` [spo2]. All are declared once in the `METRICS` registry (the single source for the TSV,
the glossary, the workbook and the report).
**Per-recording report → `<root>/reports_features_macrostructure/<subtree>/{file_id}_macrostructure_report.html`**
(since 2026-10-13, user request; `macrostructure_lib.recording_report_items` + `save_report_html`): **the
night** (`plot_night_overview`: the hypnogram, REM red at the line's width, the time in bed shaded with its
lights source, sleep onset and the end of the sleep period, and under it **one row per scored-event type**
with its count, a bar per event as long as its duration, an event type not mapped by tool 4 grey and
labelled "not mapped"), the AHI severity band, the metrics with their indicative ranges
(`recording_metrics_html`, out-of-range rows shaded light grey `#e8e8e8`: the figure's yellow is the time in
bed, user choice), the checks (`recording_checks_html`) and where the numbers
come from (`recording_provenance_html`). The events come from `compute_recording`'s new `events` key (the
table as read, additive: nothing else changes) through `events_for_display` (toolkit label from
`event_remap.json`, `mapped` flag). The same figure and tables are tool 0's step 4 (its step 3 uses the
figure with the manual annotations, without the lights). The database report links every per-recording
report (*Per-recording reports* section, `recording_reports_html`, globbed from disk). Kept per recording
rather than in the database report: one figure per night would make that report heavy and force re-reading
every hypnogram and event file at every run.
**Database outputs → `<root>/reports_features_macrostructure/`**: **`global_sleep_metrics.tsv`** (the
table for statistics: `file_id` + every metric column as float in `METRICS` order + every provenance
column as text + the participant-info columns joined on the right, rebuilt from the per-recording files
at every run and by Section 5), `global_sleep_metrics_checks.tsv`, `sleep_metrics_database.xlsx` (sheets
`sleep_metrics`, `checks`, `glossary`, `parameters`, `failed`, openpyxl absence non-fatal),
`sleep_metrics_database_report.html` (summary, time-in-bed overview per recording coloured by lights
source with the sleep period overlaid, metric distributions with the indicative bands shaded (AHI/ODI
with the severity bands), checks summary, participant table, links to the per-recording reports,
comparison section when run, glossary,
**References**, **Where to look**), `sleep_metrics_failed.tsv` (always rewritten, header only when nothing failed) and
`comparison_with_reference.tsv` (`file_id, metric, ours, reference, ref_column, diff, tol, status` with
`status` ∈ match / mismatch / missing_ours / missing_reference / missing_both / not_in_reference_table).
The notebook's closing **Outputs: where to look** cell and the report's section of the same name
document every file (which question it answers, which column to read, what to check before trusting a
value).

**No notion of exclusion** (decided with the user): tool 5 extracts the raw macrostructure of **every**
recording; its tables, workbook and figures never carry or apply an exclusion. The decisions are taken by
tool 5bis **from this table** and shown by 5bis (its selection files, report and the shared registry), so tool
5's outputs are never "stale". The participant selector of Section 3 shows no exclusion status either.

**Validated** on the real fixtures (headless run of the notebook cells): `tools/test lights on_off/
1DEPA0756_N2` (summary-txt lights, French txt events, SpO2) → TIB 462.5, SOL 34.0, SPT 428.5, TST 387.5,
WASO 41.0, SE 83.78, lat N2/N3/REM 9.0/25.5/61.5, N1/N2/N3/REM 4.39/36.90/26.84/31.87 %, 49 arousals →
7.6/h, AHI/PLM/ODI 0, T90 ≈ 0. `tools/test_data/73` (Light channel, CSV events, depths re-read from the
XML) → SOL 49.5, TST 265.5, SE 57.04, REM latency 96.0, AHI 3.84, ODI 0.68 (3 desaturations ≥ 3 %, 2 ≥
4 %). `100` → SOL 106.0, TST 338.5, SE 72.80, REM latency 55.5. `8_N1` (no lights source → bounds, XML
events) → SOL 9.0, TST 316.0, WASO 230.0, SE 53.15, REM latency 298.0, OAI/CAI/MAI/HI 5.70/0.38/0.38/21.83
→ **AHI 28.3**, arousal index 7.8, ODI 23.7 (3 %) / 19.7 (4 %), T90 22.4 min. The 731–738 copies (no
lights source) reproduce 73 with TIB 467 and SOL 51.0 (+1.5 min). `1DRDO0358_N1` and
`739_not_anonymized` (no hypnogram) land in `sleep_metrics_failed.tsv` without stopping the run. Onset
rules on 8_N1: onsets 18 / 20 / 18 → SOL 9.0 / 10.0 / 9.0 with 2 sleep epochs before the N2 onset. The
participant-table source (`23:30` → epoch 110, `06:15` next day → epoch 920, bare indices `3` / `900`)
and the Section-5 flow (odd column names `TST (min)`, `Eff. sommeil %`, `IAH`, a deliberate mismatch,
an id absent from the results) behave as designed. Run from the repo root with the `somnolens`
interpreter. Keep the output folder short: the Windows 260-character path limit is reached by long
scratch paths (the scan warns above 245 characters).

### 5bis. Participant selection on macrostructure criteria (`5bis_exclude_sleep_macrostructure_voila.ipynb`)

Shows the distribution of every tool-5 metric across the database and records a **participant exclusion
decision** from clinical thresholds (e.g. `ahi > 15`, `tst_min < 240`). Voila only (no
batch `.py`; it reads only a tool-5 TSV, which is format-agnostic). Its exclusions reach
the other tools through the **exclusion registry** (*Cross-cutting → Participant exclusion registry*):
every tool still computes on every participant, flags the excluded ones (`participant_excluded`) and
leaves them out of its group statistics and figures.

**Input**: `reports_features_macrostructure/global_sleep_metrics.tsv`, found under the chosen study folder
(`fc_data`), found by `study_files_lib.find_input` (the path tool 5 noted when it wrote elsewhere, else the default
place) and listed under *Inputs found*, or chosen by hand with *Choose another…* (`fc_table`, for versioned report folders). Metric
columns = the registered tool-5 metrics present, in `METRICS` order, then every other fully-numeric
column that is not a provenance key (e.g. the old `slow_sleep_*` columns, or participant-table columns
such as `age`; never `participant_excluded` / `participant_exclude_reason`), grouped under `other`. The
study folder (for the registry) = the parent of the table's `reports_features_macrostructure*/` folder.
`METRICS`, `METRIC_KEYS`, `METRIC_INFO`, `PROVENANCE_KEYS` and `REFERENCE_RANGES` are **imported from
`tools/macrostructure_lib.py`** (tool 5's library) since the tool-0 redesign (phase 3): the two tools can no
longer disagree. They used to be verbatim copies (checked identical before the switch).

**Criteria (Section 2)**: one row per metric in an accordion per group: enable checkbox, `exclude if <`
and `exclude if >` (`widgets.Text`, blank = no bound, `,` accepted as decimal separator, invalid text
= red border, ignored), an `indicative range` button (fills the bounds from `REFERENCE_RANGES`, a lower
bound of 0 and an upper bound of 100 on a `_pct` metric are left blank since they bound nothing) and a
live `n excluded` label. Typing a valid bound in an unticked row ticks it. **Rule**: excluded when **any**
enabled criterion is violated, bounds strict (`value < min` or `value > max`, a value equal to the
threshold is kept). A NaN never violates a criterion unless `Missing value excludes` (`cb_nan`, **off by
default**) is ticked. `Preview` shows the distribution of any metric before its criterion is enabled.
`Clear all criteria` resets the rows.

**Live figure**: redrawn by `refresh()` on every widget change (`plot_distributions`, shared with the
report): one panel per enabled criterion (+ the previewed metric), histogram of all participants, a
jittered strip of one dot per participant under it (fixed seed so the dots do not move between redraws,
red = excluded by **any** criterion, so the exclusions of one criterion show on the other metrics), the
thresholds as dashed red lines with the excluded side shaded, tool 5's indicative range shaded green,
`n excluded by this criterion` per panel, a shared legend. The registry's **other** decisions are drawn
too (`registry_masks`, the `5bis_criteria` rows left out since the live criteria replace them): a **red
cross** for a participant excluded by another decision (Section 3, tools 7 / 8 / 8bis), a **green ring**
for a forced inclusion. Below it: `K kept / N`, combining the criteria, the other exclusions and the forced
inclusions (`final = (criteria | other) & ~forced`, detail line when the registry contributes), and the
excluded participants with their reasons (`ahi = 26.6 > 15; se_pct = 62.74 < 85`).

**Manual decisions (Section 3)**: participant dropdown, `Exclude` / `Force inclusion`, reason, comment,
*Save decision*: written **immediately** to the registry (`5bis_manual`, one decision per participant, a
new one replaces it). An exclusion needs a reason or a comment, a forced inclusion a comment (why the
exclusion does not hold). The list below shows **every** registry decision (source, reason, comment, date);
only the `5bis_manual` ones have a *Delete* button (the others are managed in their own tool).

**Validate (Section 4)**: optional comment, then three files written **beside the loaded table**
(overwriting a previous selection for that table), data first, and the registry:
- `participant_selection.tsv`: `file_id, excluded, n_criteria_violated, exclude_reason`, one
  `fail_<metric>` bool per criterion, then the criterion metrics' values (the criteria decision only).
- the registry's `5bis_criteria` rows: **replaced as a whole** by the participants the criteria exclude
  (reason = the violated criteria, comment = the Validate comment); the manual decisions and the other
  tools' rows are kept. A failure is reported in red, never fatal.
- `participant_selection_criteria.tsv`: `metric, label, unit, min, max, n_excluded_by, nan_excludes,
  source_table, validated_at, comment` (a single `(none)` row when validated without criteria). On the
  next Load it **pre-fills** the criteria (metrics absent from the table are reported and ignored).
- `participant_selection_report.html` (non-fatal): summary, criteria, distribution figure, excluded
  participants, the registry's other decisions (manual, tools 7 / 8 / 8bis), full table.

A pre-check refuses to write (red message, nothing written) when an output path reaches the Windows
260-character limit. On success, when `SHOW_UNICORN = True` (setup cell), a winking unicorn GIF
(`tools/images/unicorn_wink.gif`, probed from `cwd/tools/images`, `cwd/images`, `cwd/../tools/images`,
emoji fallback when missing) appears with the kept count. It is a joke for the lab, never shown on a
failed write. The GIF was drawn with Pillow by a local script (not versioned, no copyright issue).

**Validated** headless on `tools/ICEBERG_snippet/reports_features_macrostructure/global_sleep_metrics.tsv`
(6 participants, old `slow_sleep_*` columns present): `tst_min < 300`, `se_pct < 85` (indicative button),
`ahi > 15` → 3 excluded (165, 176, 283) with the right reasons, pre-fill on reload, a threshold equal to
a value keeps it, `Missing value excludes` behaves, and the notebook executes cleanly in a kernel.

### 6. Quality overview (`6_quality_overview_voila.ipynb`)

*(Stable tool: formerly “Phase 1” of the preprocessing pipeline.)*
Implemented as `tools/6_quality_overview_voila.ipynb`. Produces one `mne.Report` HTML per participant. For each EEG channel: signal amplitude histogram with Savitzky-Golay smooth + peak detection, time series, metrics table, and a YASA hypnospectrogram (0.1–40 Hz bandpass applied per-channel just before plotting, zero phase like tool 7's since 2026-11-19: figures only). Flags suspect channels for priority inspection. At the end of each run, generates `dataset_overview.html`: a single-page dataset-level summary with statistics and distribution plots per electrode, consumed by Phase 2 to identify channels to exclude.

**BrainVision recordings (2026-11-06)**: three rules, deduced from what the recording says and not from its format, so Curry will
follow them without anything of its own.
- **No physical bounds declared** (`phys_bounds_by_name` empty): `bounds_pct` does not exist, blank in the tables rather than 0 %,
  absent from the metrics and the report, and its threshold row is hidden when the study holds no EDF. The figures are capped at
  ±500 µV (`quality_lib.DISPLAY_YLIM_UV`, `display_limits(cap_uV=)`), since nothing clips drifts and artefacts.
- **The header says DC-coupled** (`dc_coupled`: `DC` in the hardware table and no software high-pass, on all the selected channels
  of a recording): the high-pass starts ticked at 0.1 Hz, its box shown, and a line says why. A blank filter field says nothing:
  an EDF that leaves it empty, or a `.vhdr` without `[Comment]` (`not stated`), stays unticked. Going back to a study that is not
  DC-coupled unticks it.
- **The online reference is left out** (`add_online_reference=False`): this tool does not re-reference, so it would be a flat channel,
  falsely flagged. The log says so.

Same signal, same metrics: `tests/test_brainvision_tools.py` runs the tool on the same two nights in EDF and in BrainVision (every
metric within 0.1 %, same `n_peaks`, same flags except `bounds_pct`).

**Compared with the other channels (2026-11-12, user request after phase 2 of `tools/plan_brainvision.md`)**: the flags judge each
channel alone, with thresholds set on PSG EDF. On a 62-channel cap they missed every `not connected` electrode (up to 18 000 µV of
standard deviation) but one. `quality_lib.compare_channels` (called at the end of `compute_channel_metrics`, so tool 0's step 5 has
it too) takes every 30-s epoch of the night, filtered 0.3-35 Hz, and compares each channel's standard deviation with the median
channel of that epoch (`channel_check_lib`, same rule and thresholds as tool 3bis's check: over 3 times on more than 20 % of the
epochs = noisy, under 0.1 times = nearly flat). Three additive columns of `{file_id}_quality_metrics.tsv` and `quality_summary.tsv`:
`noisy_vs_median_pct`, `flat_vs_median_pct`, `comparison_alert` (text, empty without alert; a fourth since 2026-11-24,
`vs_median_epochs`, *Epochs without signal* below); NaN with fewer than 3 channels. **Up to
12 channels, never a flag**: not in `suspect_reason` / `exclude`, so tool 7 unticks nothing more and the EDF flags are unchanged.
Shown in the report (an amber *Compared with the other channels* box in the Overview, two rows and a line in each channel's
metrics) and the log. A participant processed before has blank columns until reprocessed.

**Above 12 channels, also a flag (2026-11-13, `tools/plan_brainvision.md` phase 5 bis)**: on the BrainVision study of the plan,
10 channels of a cap were noisy on 100 % of the epochs (up to 7 000 µV of standard deviation) and tool 6 flagged none of them:
none of the five criteria aims at a channel too large, since a disconnected electrode of an EDF ends up clipped at its physical
bounds (`bounds_pct`) and a BrainVision recording has none. On a cap the median channel of an epoch is a sound reference, so
`quality_lib.comparison_flag` adds the comparison to `suspect_reason` / `exclude` (`noisy_vs_median=100% of the epochs > 20%
(over 3 times the median channel)`, or `flat_vs_median=…`), with the thresholds of `channel_check_lib` (no field). Tool 7 then
unticks the channel by default, the overlays colour it, the scatter by electrode and the database report draw it red; the amber
box and the *(not a flag)* lines are left out (the channel is in the flagged box). Up to 12 channels (a PSG, whose electrodes
differ more from one another) nothing changes. Skip: `settings_differences` runs `comparison_flag` on the stored columns with
`flag_channel`, so a participant processed with the alert apart has its flags compared (*Reprocess / Keep*). Tool 0's step 5
follows (same function). **A box above Run** (`hd_info`) says, as soon as the channel configuration names more than 12 channels,
that each report details only the flagged channels and that *Per-channel detail for every channel* (Advanced box) details them
all, and that a channel far from the median channel is flagged (it follows the box's tick).

**The reference electrode of tool 2 (2026-12-15, `tools/plan_reference_electrode.md`)**: tool 6 analyses the reference
(`ref_channels` a list, e.g. `M2`) like any channel, as recorded (it is in tool 2's remap), and now says it is the
reference: once tool 7 re-references, its noise is in every EEG channel, and a flagged reference starts unticked in tool 7,
where the participant then fails (§7 *The reference electrode of tool 2*). In the participant report's Overview the
reference gets `(the reference of every EEG channel, tool 2)` after its name, in the red *Suspicious channels* box and in the
amber *Compared with the other channels* box, and a red box under them gives `quality_lib.reference_note` (`M2 is the
reference declared in tool 2 and is flagged: …`, or `… and differs from the other channels: … Inspect it.`); the log
repeats it (`⚠️`). `dataset_overview.html` gains a red box, *Reference electrode of tool 2 flagged (n)*, one line per
participant (`quality_lib.flagged_references`: flagged, or pointed at by the comparison; `generate_dataset_overview`'s
`references`). Helpers in `quality_lib`: `REFERENCE_ROLE`, `reference_channels(cfg_entry)` (empty for an average
reference: no electrode to point at), `reference_note`, `flagged_references`. **No table changes**: tool 7 reads the
reference from tool 2's JSON itself.

**Epochs without signal (2026-11-24, `tools/plan_flat_epochs_median.md`)**: an epoch whose median channel is under 1 µV
(`channel_check_lib.FLAT_UV`) is left out of the comparison (*Cross-cutting → Channel checks*): at the flat end of a night every
channel sits at numerical zero, and the ratio of two rounding noises counted epochs at random (above 12 channels, a long flat
stretch could have flagged channels). A fourth additive column, **`vs_median_epochs`**: the 30-s epochs the two shares are counted
over (NaN with fewer than 3 channels, 0 when no epoch holds a signal, then the shares are NaN: no alert, no flag). Only when epochs
are left out: the alert says `noisy on 40% of the 868 epochs holding a signal (…)` (else `of the epochs`, unchanged), and one line
(`quality_lib.comparison_epochs_note`) goes under *Signal preparation* in the Overview, into the log (ℹ️) and into tool 0's step-5
notes: `Compared with the other channels on 868 of 980 epochs: 112 hold no signal (median channel under 1 µV), left out.`
`comparison_flag`'s reason keeps its text (built from the stored columns; Skip compares only the criterion names). A table
written before has `vs_median_epochs` blank until reprocessed. Checked on 2026-11-24: the synthetic nights (no flat end) keep
every value; on the 4 real test nights, 7 epochs of 934 at the flat end are left out, only the two shares moved (one alert
of the dead C3 of night 734 reworded, none appears or disappears), and nothing downstream (tools 7, 8bis, 8, 9) changed.

**Reports of a high-density cap (2026-11-12, `tools/plan_brainvision.md` phase 5)**: above `HD_CHANNEL_THRESHOLD` (12)
channels, measured on a synthetic 62-channel study (19.7 MB and 258 figures per participant report, 61 figures in the
database report). **Participant report**: the per-channel sections (histogram, PSD, time series, spectrogram, metrics) only for
the flagged channels and those `compare_channels` points at, an Overview line saying how many (*Per-channel detail below for X of
Y channels…*); the box **Per-channel detail for every channel** (`cb_all_channels`, Advanced box of Section 1, unticked, marks
the box *default changed* when ticked) restores every section. It changes only the reports, so it is not a recorded setting:
with Skip ticked, a report already made stays as it is. The overlays name only the flagged channels, the scatter by electrode
writes the names upright. **Database report** (`dataset_overview.html`): one figure per key metric with a box per electrode
(`_metric_by_electrode`, each participant a dot, red when flagged; a metric without values left out) replaces the
side-by-side comparison and the per-electrode sections (their values stay in `quality_summary.tsv`). At 12 channels or fewer
every report is unchanged (*Cross-cutting → High-density montage support*).

**Shared library (`tools/quality_lib.py`, tool-0 redesign phase 4)**: the computation and the figures live in
the library, **moved verbatim** and shared with tool 0's step 5 (same code, same numbers). It holds (a) the
former shared-function cell: `compute_signal_metrics`, `flag_channel`, `HIST_CLIP_PCT`, the per-channel and
overlay figures, `build_avg_metrics_html`, `METRIC_INTERPRETATIONS`, the custom-stage helpers, the
hypnospectrogram functions, `OVERVIEW_KEY_METRICS` / `OVERVIEW_METRIC_LABELS` and the two per-participant
"All electrodes" figures; (b) the computation lines of `run_analysis`, lifted into six functions whose
progress-bar updates became optional callbacks (`status`, `on_channel`) and whose prints a `warn` callback:
`hypno_vector` (labels → stage codes + the 10 % rule), `prepare_signal` (resampling then high-pass),
`check_hypno_length`, `compute_channel_metrics` (every channel, whole night + per stage → the rows of the two
per-file TSVs), `display_limits`, `compute_channel_spectrograms`. The notebook keeps the UI, the reading
(load block through `recording_lib`; `drop_suffix_duplicates`, `adapt_remap_dict_to_suffixes`, `get_phys_bounds_uV`
imported from `edf_io_lib` since phase 6 of `tools/plan_brainvision.md`), the report assembly, the Skip / cumulative logic and `generate_dataset_overview`
(dataset level, not needed by tool 0). Every output is identical to before the move (`refactor_check` on the
whole chain, plus the resampling + high-pass variant through `tests/outside_chain.py 6variant`). **Edit the
library, never a notebook.**

**Signal preparation (analysis only, not saved)**: a UI section (named *Signal preparation*, **not** *Preprocessing*, to make clear nothing is written to disk, unlike tool 7, the transforms are applied transiently, only to compute the overview). When the **config JSON is selected** (`update_acq_info`, registered on `fc_config`, needs both the folder and the config), an **acquisition scan** reads the EDF headers directly (byte parser `read_edf_sf_highpass`, the same header approach as `1_inspect_edf`, **no MNE**) and reports, grouped by unique value with file counts, each file's **sampling frequency** and **acquisition high-pass** **restricted to the selected channels** (the config `remap` keys, matched against the header channel labels, falls back to all channels for a file absent from the config). The value shown is **all distinct values** among the kept channels (joined by ` / `), **not** the most common one, so a montage whose EEG channels ended up at **different sampling frequencies (or high-passes) because of a bad export** is made visible, not hidden: such a mixed entry is rendered in red with a ⚠ and a "check the export!" note. Sampling frequency comes from the montage channels (MNE's file-level `info['sfreq']` would instead be the *max*, biased by faster non-EEG channels such as a 512 Hz ECG), and the high-pass is the `HP:` value of the `prefiltering` header field (`none/DC` when absent). Two optional transforms follow, applied per file **in this order**: (1) **resampling** (`raw.resample(target_freq, npad='auto')`, default **OFF**, `cb_resample`/`txt_target_freq`, guarded to never upsample) then (2) **high-pass** (`raw.filter(l_freq=…, h_freq=None)`, default **OFF**, `hp_check`/`hp_freq`, used to harmonise a heterogeneous dataset to a common corner (choose a target ≥ the max acquisition high-pass shown) or to centre DC-coupled data). Resampling is applied **before** the high-pass: `raw.resample` already anti-aliases (FFT method), so resampling first introduces no aliasing, and any resampling edge transients stay at the recording ends (wake). The order does **not** change the result: both transforms are linear, so the signal interior is identical to <0.2 µV either way (verified empirically), and the resampler's anti-alias step rings identically on an abrupt amplitude change regardless of order (a low-corner high-pass does not touch the sharp edge that produces the ring). High-passing the already-downsampled signal is chosen purely because it runs on far fewer samples (markedly faster). Both are analysis-only: no filtered/resampled signal is saved, only the resulting metrics/plots reflect them. Off by default keeps results byte-identical. **Every metric, the sample-level clipping detectors included (`flat_pct`, `bounds_pct`, `hist_extreme_pct`), is computed on the transformed signal, deliberately** (user decision, 2026-10-05): a high-pass can rescue a channel worth keeping, and the overview must judge the signal the analysis will use. The price, measured by the tool-6 variant test: filtering smooths clipping plateaus, so on synthetic data a channel clipped at ±50 µV (`bounds_pct` 2.28 %, `flat_pct` 4.9 % unfiltered) drops to 0.02 % / 2.6 % after resampling to 128 Hz + a 0.5 Hz high-pass and is no longer flagged. Tool 1 still reports the narrow physical range from the header. BrainVision and Curry go through `recording_lib.read_acquisition` (*Recording formats*): a recording stated DC-coupled gets the high-pass ticked at 0.1 Hz (no high-pass at acquisition, said under the box), a Curry recording states no filter and keeps it unticked.

**Recommended first run and recorded preparation** (2026-10-18): a hint under the *Signal preparation* title
(`signal_prep_hint`) recommends a **first run with both transforms unticked**, to see the data as recorded: a
high-pass attenuates or erases clipping, quantization, flat segments and DC drift. Measured on `tools/test_data`
with a 0.5 Hz high-pass: `731_clipping` Fp1 `bounds_pct` 1.22 % → 0.04 % and `hist_extreme_pct` 1.21 % → 0 % (no
longer flagged), the `733_dc_drift` shift vanishes, `738_quantization` C3 and `735_flat_segment` Fp1 `n_peaks`
3 → 1. The transforms are for a second run (harmonising the acquisition high-passes, judging the signal as tool 7
will filter it). The preparation actually applied is **recorded**: `prepare_signal`
returns `(sf, label)`, the label (`signal_preparation_label`) listing only the steps that ran: `none`,
`resampled to 128 Hz`, `high-pass 0.5 Hz`, or both joined by `, ` (a resampling skipped by the no-upsampling guard,
or a failed step, is not in it). It fills:
- a `signal_preparation` column of `{file_id}_quality_metrics.tsv` / `quality_summary.tsv` (after `n_peaks`). An
  empty cell = a table written before 2026-10-18 (not recorded), distinct from `none`. Tool 0's step 5 writes the
  same column through `compute_channel_metrics(..., signal_preparation=)` (its rows must equal tool 6's);
- a *Signal preparation* line under the flag box of each report's Overview, e.g.
  `none (the EEG as recorded) · analysed at 256 Hz, no re-reference`;
- a *Signal preparation* line in the `dataset_overview.html` header counting the participants per label, with an
  amber ⚠ *Mixed signal preparations* note when there is more than one (empty labels shown as `not recorded`);
- the Skip check (*Cross-cutting → Skip + cumulative-merge*, 2026-11-06, replaces the warning-only decision of 2026-10-16):
  `quality_lib.settings_differences` compares the label with the run (`signal_preparation_mismatch`): the high-pass and a
  stored resampling always; a file stored without resampling counts when this run would really resample it, the rate
  coming from the header (`acq_rates`, `native_sf`, an unknown rate counts as different, which only costs a question). An
  empty cell is not compared (`ℹ️` line).

**The flag thresholds** count **only through the flags**: `flag_channel` runs again on the stored metrics, and the criteria
triggered per channel are compared (`flag_criteria`), not the text of `suspect_reason`, which holds the threshold. A
threshold that moves no flag makes no difference, and the report keeps the former threshold in its text (accepted limit).
The additive column **`flag_thresholds`** (`bounds_pct:1+flat_pct:3.5+…`, `flag_thresholds_text`) triggers nothing: it gives
the former thresholds in the box when a flag moves, and lets *Use the recorded settings* put them back (`recorded_settings`:
resampling, high-pass, the five thresholds; `thresh_bounds` is hidden when the study holds no EDF, which alone declares a range). Tool 0 inherits the column.
Not compared: the hypnogram suffix, the custom stages, the channel configuration, not recorded and without effect on the
flags of the whole signal.

The columns are additive (the golden comparison allows added columns): every existing value is unchanged. Keeping a
raw run and a prepared run side by side (an output-folder suffix) is a planned follow-up.

**Per-participant pipeline progress bar**: below the participants bar (`i/N`) a second bar spans the *current participant's whole pipeline* in arbitrary "time-cost" units (`COST_LOAD_DATA` + optional `COST_HIGHPASS`/`COST_RESAMPLE`, `COST_ANALYSE_CH`×channels, `COST_RENDER_CH`×channels). It advances continuously (no per-channel reset) through three phases, **Load** (data, then one tick once the optional resampling + high-pass are done), **Per-channel** (one tick per analysed channel), **Report** (one tick per rendered channel), with a 3-segment legend **glued directly under the bar** (`VBox([progress_ch, phase_legend])`, the legend drawn with no top border and square top corners so it reads as the bar's own labelled track) whose segment widths are proportional to those costs (≈ each phase's share of the run time). The `progress_ch_label` also names the current activity (`loading EDF signal…`, `high-pass 0.5 Hz…`, `analysing C3…`, `building report…`).

**EDF scan**: recursive (`rglob('*.edf')`), so datasets organized in subfolders (e.g. `group1/`, `group2/`) are fully covered without needing to run the tool per subfolder.

**Hypnogram suffix auto-detection** (see *Cross-cutting procedures*): tools 6 and 7 pre-choose the name tool 3 recorded in `config_param/file_names.json`, else the **longest** suffix among candidates appearing for ≥ 50% of the maximum count (more specific = remapped/processed version, count breaks ties on equal length), the exports and the toolkit's hypnograms set aside. The 50% threshold prevents a rare accidental long suffix from winning when remapping is far from complete. Nothing left: the field stays empty with an orange note.

**Live output warnings**: if a hypnogram is not found, fails to load, has a length mismatch with the EDF, or contains unrecognised stage labels, a plain-text `⚠` warning is printed in the notebook output area immediately after the per-participant result line (in addition to the yellow banner already shown in the HTML report's Overview section).

**Hypnogram label validation**: after mapping labels to YASA integers (`W→0`, `N1→1`, `N2→2`, `N3→3`, `R→4`), the tool checks for unrecognised labels. `MT` (movement time) is silently tolerated, YASA treats it as an artifact epoch (NaN). Any other unrecognised label triggers a warning. Two severity levels: if > 10% of epochs are unrecognised, `hypno_vec` is set to `None` (spectrogram skipped, error-level warning pointing to `3_remap_hypno_voila`). If ≤ 10%, `hypno_vec` is kept but a warning lists the unrecognised labels and their count. This catches hypnograms that were not yet remapped to AASM convention (e.g. `S1/S2/S3/S4` or raw numeric labels).

**Custom (non-AASM) stages** (see *Cross-cutting procedures*): an editable `Custom stages` field (auto-filled from `config_param/custom_stages.json`) registers project-specific labels. Registered labels are treated as **recognised** (they no longer count toward the >10% skip and are not set to `None`) the YASA hypnospectrogram is replaced by the shared `plot_hypnospectrogram()` (custom labels stacked below N3, their own colours), and `quality_summary_by_stage.tsv` + the `dataset_overview.html` by-stage tables/boxplot insets iterate `['W','N1','N2','N3','R'] + custom_stages` (`stage_map` extends the YASA codes with `5+i`).

**Spectrogram fault tolerance**: the `yasa.hypno_upsample_to_data()` + `yasa.plot_spectrogram()` calls are wrapped in a `try/except`. If YASA raises an exception, the channel's spectrogram section in the HTML report shows the error message and processing continues to the next channel and participant without interruption.

**Report structure**: the MNE Report has one section per channel (e.g. "C3", "Fp1") plus an "Overview" section with the flag summary. The Overview section contains: flag summary (+ the *Signal preparation* line) → butterfly time series → PSD overlay → **across-channel median spectrogram** → amplitude-distribution overlay → averaged metrics table → **pooled metric distribution across channels** → **metric-by-electrode scatter**. Each channel section contains: histogram → time series → metrics table → spectrogram. The data-folder line shows how many participants already have an existing report (report + per-file data), and the shared **participant selector** (*Cross-cutting → Participant selector*: all participants or a subset, `Skip already processed`) decides who runs. An excluded participant (registry) is processed like the others; its report's Overview opens with the red `EXCLUDED` banner.

**Per-participant "All electrodes" figures** (`All electrodes: …`, Overview section): the per-participant analogue of `dataset_overview.html`'s pooled/grouped boxplots, restricted to the single recording's own channels so an outlier channel is spotted at a glance. Two figures, both over `OVERVIEW_KEY_METRICS` (`std_uV, flat_pct, bounds_pct, hist_extreme_pct, p99_abs_uV, p999_abs_uV`), each subplot one metric, each dot coloured **red = channel flagged**, grey = within thresholds:
- **Pooled metric distribution** (`plot_participant_pooled_boxplots`): one box per metric across the participant's channels (each dot = one channel), with a **per-stage inset** (box across channels per sleep stage, stage colours) when the participant has a valid hypnogram, built from the `file_stage_rows` collected during the run.
- **Metric-by-electrode scatter** (`plot_participant_electrode_scatter`): x-axis = electrode in **montage order**, one point per electrode (a boxplot would degenerate since each electrode carries a single value here). Purpose is fast outlier spotting, not distribution shape.

The dots of the pooled boxplots (here and in `dataset_overview.html`'s `_scatter_with_flag`) are jittered horizontally with a **fixed seed** (`np.random.default_rng(0)`, since 2026-10-12): two runs give byte-identical reports, which the before / after check (`tests/refactor_check.py`, see *Tests*) requires.

Both are built from the per-channel `file_rows` already collected for `quality_summary.tsv` (no recomputation), returned as matplotlib `Figure`s (added via `report.add_figure`, unlike the dataset-level functions which embed base64 `<img>`), and wrapped in non-fatal `try/except`. `KEY_METRICS`/`LABELS` were lifted to the module-level `OVERVIEW_KEY_METRICS`/`OVERVIEW_METRIC_LABELS` so `generate_dataset_overview` and these two functions share one source of truth. They live in `quality_lib`. A recording without a declared range has no `bounds_pct` (*Recording formats*).

**Across-channel median spectrogram** (`All channels: spectrogram`, Overview section): summarises the night's spectral structure for the whole montage, useful on dense 32/64-channel montages where reading one spectrogram per channel is impractical. **All channels are kept, flagged ones included**, like every other Overview plot. The other Overview plots are *overlays*, where a bad channel is an extra aberrant curve *beside* the good ones and the reader sees both. A spectrogram average is a single *aggregate* image with no such escape, so the robustness has to come from the estimator: the **median across channels of the dB spectrogram** tolerates up to half the channels being aberrant, which is what makes "keep everything" compatible with "still readable". Deliberately **not** normalised per channel (a dead channel has ~zero variance, so a z-score would explode instead of being absorbed) and taken in **dB, not linear power** (a linear mean is driven by the noisiest channels, the median of log-power is the scale-robust quantity, and absolute dB is the meaningful unit when inspecting *raw* data). The figure title reports the channel count and how many of them are flagged. Regional (frontal/central/posterior) panels were considered and rejected: the per-channel spectrograms already carry the topographic detail, and region assignment by channel name fails silently on non-10-20 exports.

- **`Sxx` computed once, used twice**: the median needs every channel's spectrogram simultaneously, so the stack is held in memory anyway (**~260 MB float32** on 58 ch / 7.9 h / 512 Hz, ~295 MB on 44 ch / 11.8 h / 1024 Hz, ~410 MB on 77 ch / 9.4 h / 2048 Hz). Given that, a dedicated pass placed **just before the Overview section is built** computes each channel's dB spectrogram into a `ch_sxx` cache, and the per-channel report figures **reuse** it: recomputing would cost ~8 min per file on a dense montage for no benefit. `plot_hypnospectrogram()` is therefore split into **`compute_hypnospectrogram_sxx()`** (signal → `(f, t, Sxx_dB)`) + **`render_hypnospectrogram()`** (`(f, t, Sxx_dB)` → Figure), with `plot_hypnospectrogram()` kept as a thin wrapper with an **unchanged signature**. Verified: the original function, the new wrapper, the explicit compute+render pair, and a float32 round-trip all produce **bit-identical PNGs** (float32 costs ≤ 1.5e-5 dB, four orders of magnitude below the ~0.2 dB colormap step). Failure to compute one channel's `Sxx` is non-fatal: that channel's report section shows a "computation failed" note and the median simply excludes it.
- **Frequency resolution is set by the 30 s window (1/30 Hz), not by `sfreq`**: the 0.5–40 Hz band always yields ~1186 bins, so **resampling shrinks the compute time (~6× from 1024 → 256 Hz) but not the stack size**. Frequency binning is the fallback if a much denser montage ever makes the stack too large.
- **Progress bar**: the spectrogram cost moves from the *Report* phase to the middle phase, which now covers per-channel metrics **then** the spectrogram pass (`COST_ANALYSE_CH = 1`, new `COST_SPECTRO_CH = 3`, `COST_RENDER_CH` lowered 3 → 2). The 3-segment legend still matches the three chronological phases.
- **Tool 0** no longer carries its own copy (tool-0 redesign): its step 5 imports tool 6's functions from `quality_lib`, so `quality_lib.render_hypnospectrogram()` is the only body to edit.

**Metrics table (interpretation column)**: for `Flat signal (%)`, `At EDF bounds (%)`, and `Extreme histogram (%)`, the interpretation cell shows the actual threshold value used for that run (read from the widget at run time, e.g. "flag if > 3.5%"), making each report self-documenting. The three threshold-based entries are generated dynamically inside `run_analysis` via a local `interpretations` dict that overrides the static `METRIC_INTERPRETATIONS` dict.

**Histogram axis scaling**: the shared Y-axis for histograms is computed from non-suspect channels only (those not flagged for `flat_pct` or `std_uV`). A flat or dead channel concentrates all samples in 1–2 bins and would otherwise crush healthy distributions. Fallback to global max if all channels are suspect. The shared X-axis is `±x_lim_hist` where `x_lim_hist = p99.9 of |amplitude| across all channels` (no cap on EDF, capped at `DISPLAY_YLIM_UV = 500 µV` for a recording without a declared range), this allows cross-channel comparison: a clipped channel appears compressed, a dead channel appears as a narrow central spike.

**Distribution histogram (robust range for peak detection)**: the histogram feeding the Savitzky-Golay smooth + `find_peaks` is bounded to robust percentiles (`HIST_CLIP_PCT = (0.5, 99.5)`), applied uniformly on EDF + Curry. Rare extreme samples (DC drift / non-clipped artifacts on DC-coupled Curry data, occasional spikes on EDF) otherwise stretch the amplitude range, inflating the Scott bin count and the `0.02·n_bins` smoothing window so the SG curve over-smooths into a dome or a flat line inside the display zoom. Clipping concentrates the bins on the bulk of the signal so the curve tracks the distribution and resolves genuine modes. `hist_extreme_pct` is deliberately kept on a **separate full-range histogram** (it is a clipping proxy on the outermost bins), so `flat_pct`/`bounds_pct`/`hist_extreme_pct` and all stats stay unchanged, **only `n_peaks` becomes more sensitive** (it now resolves bimodal/irregular channels the former over-smoothing hid). Degenerate/flat channels (`std < 1e-10` or `< 3` unique values) skip the clip. Because the bin count is set by Scott's rule on the *in-range* samples, its resolution scales with the recording's sample count and the shape of its bulk distribution: a higher-variance channel (e.g. a residually noisy DC recording after the high-pass) gets fewer, wider bins than a cleaner one. On DC-coupled data the high-pass (0.1 Hz, ticked by default) removes the DC drift before this metric.

**Flagging criteria and default thresholds:**

| Metric | Threshold | Detects |
|--------|-----------|---------|
| `flat_pct` | > 3.5% | Flat segments, dead channels |
| `bounds_pct` | > 1.0% | Saturation at EDF physical-range limits |
| `n_peaks` | ≥ 2 | Irregular / suspect amplitude distribution (bimodal or multimodal: inspect the channel) |
| `std_uV` | < 5.0 µV | Dead / near-dead channels |
| `hist_extreme_pct` | > 1.0% | In-range clipping (saturation within declared EDF range) |

`flat_pct` = share of the consecutive sample pairs with \|diff\| < `max(2×ADC_step, 0.06 µV)` **that belong to a still stretch of at
least 50 ms** (`FLAT_MIN_S`, since 2026-11-12, user decision after phase 3 of `tools/plan_brainvision.md`). Counting every still pair,
as before, depended on the sampling rate: at 500 Hz a quiet but clean channel has many neighbouring samples closer than 0.06 µV (9
clean channels of a BrainVision recording at 3.5-5.6 %, a quiet synthetic mastoid at 3.4 %). Measured: every injected defect stays
flagged (the 30-min flat segment 7.4 %, the dead channels 41-98 %, the quantization 99.6 %), the false alerts go to 0-1.7 %; on the
local EDF, 4 channels at 3.7-7.1 % lose the flag (no still stretch of 50 ms). The clipped Fp1 of the synthetic chain goes from 4.9 to
1.9 % and stays flagged by `bounds_pct` / `hist_extreme_pct`, so the `exclude` decision, and tool 7, are unchanged on the test chain
(checked against the former golden until it was taken again on 2026-11-19; the rule itself: `test_quality_lib.py`). A study processed before keeps its former values while Skip
keeps its tables: untick Skip to reprocess it. `bounds_pct` = fraction of samples within 0.5 µV of the EDF physical_min/max header limits, reconstructed in µV by `get_phys_bounds_uV()`. **Unit handling**: MNE keeps `_raw_extras['physical_max']`/`['offsets']` in each channel's *native* EDF physical unit (µV, mV, V…), not in µV, whereas the signal is read as `raw.get_data() * 1e6` (always µV). `get_phys_bounds_uV()` therefore multiplies both bounds by `extras['units'][ch_idx] * 1e6` (MNE's native-unit→volts factor: `1e-6` µV, `1e-3` mV, `1.0` V) so the comparison is unit-consistent. This is essential for non-EEG channels: Compumedics EOG/EMG/ECG are declared in **mV** (e.g. `physical_max = 1.0 mV`), so without the conversion they are compared against a 1.0 µV bound (1000× too small) and `bounds_pct` flags ~98–100 % of a perfectly healthy signal. EEG channels (declared in µV) are unaffected. `hist_extreme_pct` = fraction of samples in the outermost histogram bins (computed on a **full-range** histogram, independent of the percentile-clipped histogram that feeds the Savitzky-Golay curve + peak detection, see *Distribution histogram (robust range for peak detection)* above). **Kurtosis is intentionally NOT used as a flagging criterion**: normal PSG EEG has physiologically high kurtosis (spindles, K-complexes produce values of 100–500), making it unreliable without per-subject normalization. `p99_abs_uV` and `p999_abs_uV` (99th and 99.9th percentile of |amplitude|) are recorded as informational metrics in `quality_summary.tsv` but are not currently used for flagging. They are useful for cross-channel and cross-dataset amplitude comparison.

**`dataset_overview.html` (dataset-level summary)**: generated at the end of every run from the full cumulative `quality_summary.tsv` (reflects all participants processed to date, not just the current run) **minus the excluded participants** (exclusion registry): they stay in the TSV tables (`participant_excluded = True`) but are left out of every statistic and figure of the overview, whose header names them with their reason (`generate_dataset_overview(..., excluded=)`). Contains two levels:
- **Global section (all electrodes pooled)**: stats table (mean / median / p5 / p25 / p75 / p95 per metric), **mean (median) by sleep stage table** (metrics as rows (`mean_uV`, `std_uV`, `flat_pct`, `bounds_pct`, `hist_extreme_pct`, `p99_abs_uV`, `p999_abs_uV`) stages W/N1/N2/N3/R as columns, shown only when `quality_summary_by_stage.tsv` is present), n_peaks frequency table by electrode (flags DC drift and quantization cases), pooled boxplots (one subplot per key metric, each subplot contains a **stage inset** in its upper-right corner showing per-stage boxplots with stage colours W/N1/N2/N3/R, inset shown only when stage data is available, stage colours: W `#969696`, N1 `#9e9ac8`, N2 `#807dba`, N3 `#6a51a3`, R `#c994c7`), grouped boxplots (one subplot per key metric, x-axis = electrode, compares electrodes side by side).
- **Per-electrode sections**: stats table for that electrode only, boxplots of each metric's distribution across participants with individual data points overlaid (reveals outlier participants for that channel).

Key metrics shown in plots: `std_uV`, `flat_pct`, `bounds_pct`, `hist_extreme_pct`, `p99_abs_uV`, `p999_abs_uV`. All numeric metrics (`mean_uV`, `kurtosis`, `skewness` included) appear in the stats tables. HTML is standalone (figures embedded as base64 PNG, no external dependencies).

**Outputs per run**:
- `<study_folder>/reports_quality_overview/<relative_subfolder>/<file_id>_quality_overview.html`: HTML reports mirror the EDF subfolder structure under `reports_quality_overview/`
- `<study_folder>/reports_quality_overview/<relative_subfolder>/<file_id>_quality_metrics.tsv`: the **per-file** numeric-metrics table (same columns as `quality_summary.tsv`), written next to the HTML **before** it (so "report exists ⇒ data exists"). This is the durable per-item data and the skip gate's *data present* marker (see *Skip + cumulative-merge*).
- `<study_folder>/reports_quality_overview/<relative_subfolder>/<file_id>_quality_by_stage.tsv`: the **per-file** by-stage table (same columns as `quality_summary_by_stage.tsv`). Written only when the participant has a valid hypnogram.
- `<study_folder>/reports_quality_overview/quality_summary.tsv`, all numeric metrics for all channels, cumulative across runs (always at root). Columns: `file_id`, `channel`, `mean_uV`, `std_uV`, `kurtosis`, `skewness`, `p99_abs_uV`, `p999_abs_uV`, `flat_pct`, `bounds_pct`, `hist_extreme_pct`, `n_peaks`, `signal_preparation` (see *Recommended first run and recorded preparation*), `suspect_reason`, `exclude` (last two columns). Despite its name, `exclude` is a **flag, not a decision**: tool 7's Section 3 starts these channels unticked and shows their `suspect_reason`, and the user decides there (the intro and Section 3 of tool 6 say so; Section 3 also says in grey that the default thresholds are to be adapted to the dataset's quality). Then `participant_excluded` / `participant_exclude_reason` (exclusion registry, re-read at every rebuild; not to be confused with the per-channel `exclude`). `quality_summary_by_stage.tsv` gains the same two columns. **Regenerated each run from all `*_quality_metrics.tsv` on disk** (`rglob`, sorted by `file_id, channel`) (not an in-memory merge) so a file processed earlier and skipped now is never dropped (interruption-safe).
- `<study_folder>/reports_quality_overview/dataset_overview.html`: dataset-level statistics and plots (always at root, regenerated each run)
- `<study_folder>/reports_quality_overview/quality_summary_by_stage.tsv`, key metrics split by sleep stage, one row per `file_id × channel × stage`. Columns: `file_id`, `channel`, `stage`, `mean_uV`, `std_uV`, `flat_pct`, `bounds_pct`, `hist_extreme_pct`, `p99_abs_uV`, `p999_abs_uV`. Populated only for participants with a valid hypnogram. **Regenerated from all `*_quality_by_stage.tsv` on disk** (same rule as `quality_summary.tsv`, sorted by `file_id, channel, stage`).
- `<study_folder>/reports_quality_overview/failed_files.tsv`: the participants that failed (at root), `file_id` + `reason`: not in the channel configuration, `<format> loading: …` (the recording could not be read, or holds samples that are not numbers: *Recording formats → Samples that are not numbers*), `analysis: …` (any other error of that participant).

**One participant's failure never stops the run** (since 2026-11-30, as tool 7): the whole body of the per-participant loop sits in a catch-all (`except Exception`), which prints `❌ <id>: analysis failed: …`, writes the participant to `failed_files.tsv` and goes on with the next one. Before, an error out of the analysis (numpy's *autodetected range of [nan, nan] is not finite* on a damaged BrainVision copy) left the loop and stopped the run.

**End-of-run summary** (printed in the notebook output): participants processed, participants with ≥1 flagged channel, total flagged channels, participants failed (`see failed_files.tsv`), path to `dataset_overview.html`.

### 6bis. Near-identical channels (`6bis_identical_channels_voila.ipynb`, `identical_channels_lib.py`)

*(2026-11-24, `tools/plan_identical_channels.md`, user request: electrode bridges on high-density caps.)* Finds the EEG channels
of each recording that record **the same signal**: a gel bridge, a short in the cap or its cables, a wet pillow linking
electrodes, an electrode that picks up another site. Their amplitude and their impedance can be normal, so tool 6's flags and
its comparison with the median channel miss them, yet such a channel spoils every result tied to its site (tool 9's
topographies, the average reference). **It decides nothing** and knows nothing of exclusions (like tool 5): the channels to keep
are chosen in tool 7's channel editor.

**Why.** On the local high-density data (two of three BrainVision naps, 62 EEG), groups of channels at a median distance of 0.1
to 3.6 µV², on 90 to 99 % of the recording, between electrodes 7 to 19 cm apart in the file's own coordinates, at 1 to 5 kΩ:
invisible to every other check. In most groups one electrode matches its own neighbours and the others, far from it, carry its
signal; in one group the merge appears during the nap (the two mastoids, 25 then 0.2 µV²). Not a reader bug (the distance is
never 0, the third nap is clean with the same code), not a classic gel bridge (too far apart, the electrodes between them
untouched), not neighbouring connector pins (the channel numbers do not follow, but for the mastoids). The cause is open: a wet
pillowcase linking electrodes outside the scalp, a hardware short (a wet cap, a cable, a connector), an electrode in a wrong
holder bridged to its real neighbour.

**The measure** (`channel_check_lib`, *Cross-cutting → Channel checks*): the electrical distance of every pair of EEG channels
in every 30-s epoch (the median of its 15 epochs of 2 s, 0.5-30 Hz), the epochs whose median channel is under 1 µV left out. A
pair is **near-identical** under the **cutoff** (3 µV²) on more than the **share** (50 %) of the epochs; a chain of pairs is one
**group**; a pair over the cutoff on more than 20 % (`SHARE`) only is **partly** near-identical (shown, never a group: a link
building up, or weaker). The share per third of the recording is shown, never used to decide (a third alone alerted healthy
neighbours). Calibration (2-s shares, then the 30-s medians with the library, 2026-11-24; three BrainVision naps of 62 EEG, two
Curry nights of 32 EEG, twelve local PSG EDF):

| Cutoff | Worst healthy pair (share of the epochs) | False alerts | Suspect channels found |
|---|---|---|---|
| 16 µV² (MNE's cutoff, fixed) | 80 % | many | all |
| 5 µV² (EEGLAB) | 48-51 % (two adjacent electrodes 3 cm apart, a nap) | 0 to 1, thin margin | all |
| **3 µV²** | 18 % (naps), 1 % (Curry nights), 0 % (PSG EEG) | 0 | all but one partial member |

On the PSG the lowest EEG pair is at a median of 16.6 µV², and the injected defects (dead channel, flat segment, clipping, drift,
line noise, bursts, quantization) give no alert; the only close pairs are EMG, hence EEG only. MNE's adaptive local minimum
(not used) fell at 1.4 and 2.8 µV² on the two affected naps.

**Re-checked 2026-11-30** on two more studies, from the distances the page kept (five BrainVision naps of 62 EEG, six Curry
nights of 32 EEG): the near-identical pairs sit at the amplifier's noise (about 0.2 µV² per epoch), the healthy neighbours
(under 4 cm) at a median of 4.1 µV² and more in the naps (a small EEG, 6 to 9 µV per channel), 5.2 µV² in the nights. They
stay under 3 µV² on at most 18 % (naps) and 4 % (nights) of the epochs, under 5 µV² on up to 80 % and 45 %: the defaults hold,
a higher cutoff would alert on healthy neighbours of a nap. Every nap holds groups (15 to 55 of 62 channels, mostly
neighbours, the same positions from one participant to the next), no night does. Other host settings (margin 1.2 or 1.5,
factor 2, 6 neighbours) change some roles, the channels to untick by one or two at most.

**The host** (`host_roles`): only with electrode positions (the file's, else the standard 10-05 position of the name) and more
than `HD_CHANNEL_THRESHOLD` healthy electrodes; a **healthy** electrode (`healthy_channels`) is in no pair over 20 % of the
epochs and is not noisy or nearly flat against the median channel (a neighbour partly carrying a group's signal made a member
near it look like the host). For each member: own = the median distance of the group to its 4 nearest healthy electrodes
(`HOST_NEIGHBOURS`); the **baseline** = the same for a healthy electrode and its own nearest. **host**: own within 1.3 times
the best member (`HOST_MARGIN`) or under the baseline (two bridged neighbours both record their own site), the best within 1.5
times the baseline (`HOST_BASELINE`); **carried**: the others, whose neighbours match the group worse than the baseline;
**undecided**: every member is a host, or none matches (the best above 1.5 times the baseline); **unknown**: no positions, or
too few healthy electrodes (a PSG, or most of the cap in groups). `group_reading` says it in one sentence, with what to keep,
with the same baseline factor as the roles: an undecided group is read as *none matches its own neighbours* (even the best
member above the factor times the baseline: perhaps a mix of the sites, untick every member) or *each matches its own
neighbours* (close electrodes joined, a gel bridge: they repeat one signal, the mean of their sites, a little above the
baseline; keep the one whose own is the lowest, named). Until 2026-11-30 the reading compared with the baseline itself, so two
bridged neighbours at 1.1 to 1.3 times the baseline (many in 62-channel naps) were read *none matches* and both unticked;
MNE's `interpolate_bridged_electrodes` also takes a bridged pair's signal for the one between the two electrodes; **a group with several hosts**
(neighbours joined, a gel bridge, 2026-11-25 on the user's question: F8 and FC6, 4 cm apart, 2.4 µV², both under the
baseline, with a far PO8 carried) is read *they record their region but repeat one signal: keep one (named)*, so that two
hosts are not both kept (they would count twice in the average reference). On the two affected naps: 6 of 10 groups with a
host and carried members, as a manual analysis found them, 4 undecided.

**Bridge or distant** (2026-12-04, user request: how many bridges, how many near-identical electrodes are not neighbours).
The **spacing** of the cap (`cap_spacing`) is the median, over the compared electrodes with a position, of the distance from
each to its nearest one, in the file's own coordinates (their scale does not matter). It is known only with more than
`HD_CHANNEL_THRESHOLD` placed electrodes, as for the host. Two electrodes are **neighbours** within `NEIGHBOUR_FACTOR` = 1.5
times the spacing: about four neighbours each at any density (on standard positions, 4.6 cm on a 64-channel cap, 6.5 cm on
biosemi32, 8.9 cm on a 19-channel 10-20). F8-FC6 (4 cm on the 62-channel naps) are neighbours. MNE's Delaunay adjacency
(`find_ch_adjacency`) was set aside: it links electrodes up to 7.4 cm apart on the edge of a 64-channel cap. A near-identical
pair is a **bridge** when its two electrodes are joined by near-identical neighbours, directly or through a chain
(`pair_links`; a gel bridge spreading over A-B-C makes A-C a bridge too, two electrodes apart). It is **distant** when both
electrodes are placed and not joined that way (not a gel bridge: a short, a wet pillow, an electrode picking up another
site), and **unknown** otherwise (a position missing, no spacing). Counted per recording (`link_counts`, `LINK_COLUMNS`): the
bridge pairs and the electrodes in at least one, the distant pairs and the electrodes near-identical to distant ones only (an
electrode in a bridge and near-identical to a distant one, F8 bridged to FC6 and carried by PO8, is counted once, bridged; a
group F8-PO8 alone gives two distant electrodes), the unknown pairs. Nothing the page sets: no new field, no new Skip setting.

**The page.** 1. **Study folder**: the picker and *Recent studies*; *Inputs found*: tool 2's channel configuration (optional:
the entry of a participant, by `file_id`, gives tool 2's names and leaves its context channels out; without it, each file's EEG
under its own names) and the hypnogram suffix menu (optional, `pick_hypno_suffix` intent `expert`: drawn above the distances);
**Scan** (headers only) lists per recording the EEG compared, the channels not compared, whose names, the hypnogram, processed.
2. **Thresholds**: cutoff, share, host neighbours, margin, baseline factor (`identical_channels_lib.DEFAULTS`), *Reset to
defaults*, a line naming the ones changed. 3. **Participants**: the shared selector, a help line under Skip. 4. **Run**: a
participants bar and a `Recording:` phase bar (Read, Tables, Report; `epoch_distances_uV2` moves it). Then *Outputs: where to
look* and the References (Tenke & Kayser 2001, Greischar et al. 2004, Alschuler et al. 2014, MNE).

**Skip.** Processed = the `.npz` and the report on disk (the `.npz` written first). **With Skip ticked, a recording already
processed is not read again: the thresholds of the page are applied to its `.npz`** (tables and report rebuilt, a few
seconds), so there is no separate *Apply the thresholds again* button and no *other settings* question: the `.npz` depends on
nothing the page sets (the band, the epoch lengths and the floor are fixed, and recorded in it). Unticked: read again. An
unreadable `.npz` is read again, with a ⚠. The thresholds are recorded in every row of `_identical_channels.tsv`, and the
summary warns when the recordings were not all read with the same.

**Outputs.**
- `derivatives/identical_channels/<subtree>/{file_id}_identical_channels.npz`: `names`, `originals`, `distances` (epochs ×
  pairs, float32, `np.triu_indices` order), `stds` (0.3-35 Hz), `positions` (NaN without one), `sfreq`, `n_epochs`,
  `left_out`, and what it was computed with (`format_version`, `band_hz`, `segment_s`, `epoch_s`). About 8 MB for 64 channels
  over a night.
- `…/{file_id}_identical_pairs.tsv`: the pairs near-identical or partly (`channel_a`, `channel_b`, `status`, `group`,
  `distance_cm`, `link`, `median_ed_uV2`, `share_pct`, `share_third1_pct` … `share_third3_pct`). `link` (2026-12-04,
  additive): `bridge` / `distant` / `unknown` for a near-identical pair, empty for a partly one.
- `…/{file_id}_identical_channels.tsv`: every EEG channel compared (`group`, `role`, `near_identical_to`, `partly_to`,
  `own_neighbours_uV2`, `baseline_uV2`, `noisy_or_flat_vs_median`, `reading`, `epochs_compared`, the five thresholds).
- `reports_identical_channels/<subtree>/{file_id}_identical_channels_report.html`: the summary (with a group, the bridges
  and the distant pairs and the spacing, `links_html`), the groups (a column *pairs: bridge or distant*) and what to do in
  tool 7, the electrodes seen from above (MNE's `make_eeg_layout`: a line per pair, coloured by role), each group's distance
  over the recording under the hypnogram (log scale, the cutoff dashed, `TIMELINE_GROUPS_SHOWN` = 12 groups; in grey behind
  each panel, for comparison, the closest healthy neighbours: each healthy electrode with its nearest healthy one,
  `reference_pairs`, every healthy pair without positions, their median and 10-90 % band per epoch; 2026-11-25, user
  request), the host's numbers with how to read them, the matrix of every pair (fixed colour scale 0.3-1000 µV²,
  near-identical framed in red; about 10 px per channel, 910 × 770 px for 62 channels, so that it fits on a screen:
  2026-11-30, user request), the pairs with how to read them (`pairs_legend_html`: the share of the epochs is a
  **time**, the median distance a **resemblance**, the thirds in time order, the distance on the head), the method. The
  tables are spaced and centred (`TABLE_STYLE`), their titles in words (`PAIR_TITLES`, `HOST_TITLES`); the TSV files keep
  their column names.
- `reports_identical_channels/identical_channels_summary.tsv` / `_recurrence.tsv` / `identical_pairs_recurrence.tsv` and
  `identical_channels_summary.html` (rebuilt by globbing the per-recording tables): per recording the groups, the counts
  of *Bridge or distant* (`n_bridge_pairs`, `n_bridged_electrodes`, `n_distant_pairs`, `n_distant_electrodes`,
  `n_unknown_pairs`, after `n_channels_in_groups`) and the roles; per channel and per pair, in how many recordings (a
  channel or a pair that recurs points to the cap or the hardware); the recordings with a link to their report. Its summary
  gives the totals: the bridges and in how many recordings, the distant pairs (probably not a gel bridge) and the electrodes
  near-identical to distant ones only. A recording whose pairs table predates the count (no `link`, with near-identical
  pairs) gets empty counts and a ⚠ (the page run again with Skip ticked rewrites its tables without reading it).
  `identical_channels_failed.tsv`: the recordings that failed and why.

**Time**: about 25 s for a 62-channel nap and 2 min for a 32-channel night at 1024 Hz (reading included).

**Not done (phase 3 of the plan)**: tool 6's alert, tool 0's step 5 and an amber line in tool 7's channel editor, decided after
the page has run on the user's large dataset (*Planned modules*).

### 7. Preprocessing + epoch rejection (`7_preprocessing_voila.ipynb`)

*(Stable tool: formerly “Phase 2” of the preprocessing pipeline.)*

Implemented as a Voila notebook with four sections: (1) path configuration, (2) preprocessing and rejection parameters, (3) participant selection, (4) processing loop. **Section 2 is organised into two headed sub-sections**: **Preprocessing** (resampling + notch + bandpass filter) and **Epoch rejection** (peak-to-peak amplitude per stage, flat signal & gradient, 1/f fit quality, and the optional event-based rejection, see below).

**BrainVision recordings (2026-11-12, `tools/plan_brainvision.md` phase 4)**: the recordings are found by
`study_files_lib.list_recordings` (the 5 discovery sites), the `[load]` read is `recording_lib.read_raw` (same `include=`;
the EDF branch is the former call; the online reference of a BrainVision recording is recreated when the remap names it),
the `.txt` event export is placed with `edf_io_lib.read_start_datetime` (the `.vmrk` start; not converted for a paused
recording), and the `[H]` companion is `edf_io_lib.read_context_raw` (the former inline lines, lifted there for tool 0), with
`sub_config` so that an EOG recorded against the online reference gets tool 2's reference, like the EEG shown above it in
tool 8. **Since phase 4 ter (2026-11-13)** it also divides a context channel by tool 2's factor (§2 *Divide by*): the params
sidecar records it in an additive `context_gain` key (absent without one), a log line says it (`[id] Context channels
divided by the factor set in tool 2: emg 100, ecg 100`), and the Skip comparison counts it (`settings_differences`:
*context channels divided by*, absent = none, so a participant processed before a factor was set is asked about). **The online reference** is not in tool 6's table (flat as recorded, left out there): Load adds it to the channels
of the participant when tool 2 declares a reference (it is then a real signal, e.g. Cz − TP9), and leaves it out without one.
**Since phase 4 bis (2026-11-12)** the rule holds whatever the source of the channels: without a declared reference
(`recording_lib.flat_online_reference(path, cfg_entry)` = its harmonized name, None for an EDF, when tool 2 keeps it in the
montage or when a reference is declared), it is left out of the channels from the configuration too (it was then read flat
and flagged in every epoch), and of a participant's channels restored from an earlier run's sidecar (`start_channels`: the
settings check then asks). The Scan says *Online reference left out of the montage (flat: tool 2 declares no reference):
id (Cz)*, the log *[id] Online reference Cz left out of the montage…*. A declared reference is unchanged (Cz kept,
re-referenced, then the declared channels dropped by `preprocess_raw`: a reference channel is never flagged).
**Declared event files** (phase 4 bis): only the kinds declared in tool 4 are looked for (`event_files_in_use()`, the
fields `event_txt_box` / `event_csv_box` hidden for a kind declared absent, `event_files_info` says which); a study declared
without scored events hides `cb_event_reject` (unticked) with `event_none_info` (*Cross-cutting → Event sourcing*).
**Heatmap** (phase 5): above 12 channels the hypnogram strip of `plot_rejection_heatmap` keeps a fixed height. Phase 5 bis
(2026-11-13): the colour bar has its own column, so the hypnogram spans exactly the epochs of the matrix (every montage), and
above 12 channels the rows are 0.14 in and the figure at most 14 in wide (*High-density montage support*).
**Channel checks** (`channel_check_lib`, before the read): the reference channels declared in tool 2 against the median
EEG channel, and the amplitude / mains of the declared ECG and chin EMG, as `⚠ channel check:` lines of the log only (no
output changes). An EDF study gives the same outputs (the test chain's golden). The notebook's `load_events` is
`edf_io_lib`'s (`test_edf_io_sync.py`): an event file found but not read is a `[id] ⚠ …` line of the run log, and a
line under *Count affected epochs* (*Cross-cutting → Event sourcing*).

**Shared library (`tools/preprocessing_lib.py`, tool-0 redesign phase 5)**: the computation lives in the library,
**moved verbatim** and shared with tool 0's step 6 (same code, same flags). It holds (a) the former
shared-function cell minus the EDF reading: `METHOD_ORDER` / `METHOD_CODE` / `MULTIPLE_CODE` / `METHOD_LABEL`, the
custom-stage helpers, `compute_event_epoch_mask`, `smooth_psd_median` / `smooth_psd_lowess`,
`compute_rejection_masks`, `build_combined_method_matrix`, `plot_rejection_heatmap` and every `build_*` table / HTML
helper; (b) the computation lines of `run_preprocessing`, lifted into small functions whose progress-bar updates
became callbacks (`status`, `step_done`), whose run-log prints a `warn` callback, and whose fatal paths raise
**`StepFailed(reason, message)`** (the notebook prints `message` and writes `reason` to `preprocessing_failed.tsv`,
exactly the former strings): `preprocess_raw` ([B2] the reference can be applied (`reference_problem`, since
2026-12-15), [C] resampling, [D] re-reference, [D2] notch, [E] band-pass),
`prepare_hypnogram` (read) → `hypnogram_epochs` (length rule, sub-epochs, stage codes), `make_epochs` ([F]),
`set_bads_aside` ([F2]; with `on_missing='ignore'` since 2026-11-17: the stage codes list W to R even when a stage has
no epoch, and a deselected channel on a nap without N3 failed with MNE's `No matching events found for N3`),
`epoch_psd_for_1f` (Welch + smoothing), `event_flags` (masks, counts, onsets),
`epoch_metadata` (`reject_flag` / `reject_method` / `flag_*` / `evt_*`), `put_bads_back` (the save block's "bad
channels back in, original order, marked bad" lines, phase 7: tool 0's step 8 rebuilds the saved epochs with it). The notebook keeps the UI, the reading
(load block through `recording_lib`; the suffix helpers and the TXT/CSV/XML event chain imported from `edf_io_lib`
since phase 6 of `tools/plan_brainvision.md`, except its own `load_events`, kept identical by
`tests/test_edf_io_sync.py`, and its XML parser, without the `Desaturation` column), the `[H]` context companion, the
saves, the report and the Skip / cumulative logic. `select_montage_channels` is a copy of the load block's selection
lines, used by tool 0. `qc_rejected_epochs_lib` imports `smooth_psd_median` /
`smooth_psd_lowess` from the library instead of its former verbatim copy. Every output identical to before
(`refactor_check` on the whole chain, plus `outside_chain.py 7variant`: resampling 128 Hz, 10 s epochs, no notch,
LOWESS-only smoothing, events on). **Edit the library, never the notebook**.

**Inputs**:
- The **study folder** (`fc_edf`, recordings scanned recursively) and an **optional output folder**
  (`fc_out`): `out_root_path()` = the output folder when picked, else the study folder. It is the root of
  `derivatives/`, `reports_preproc/` and the exclusion registry (`registry_folder()`). An `out_warn` ⚠
  says when the output folder differs from the study folder: the custom stages and `event_remap.json` come
  from `<study>/config_param/`, the registry goes to `<output>/config_param/`.
- `quality_summary.tsv` from Phase 1: **optional** (strongly encouraged). Its `exclude` column pre-fills the per-channel drop selection. Its `FileChooser` shows only `quality_summary.tsv` (`filter_pattern`), not the per-file `*_quality_metrics.tsv` that quality_overview also writes in that folder.
- Tool 2's channel configuration (`channel_config.json`, or `remap_reref_persubject.json` in a study already processed): drives channel remapping and re-referencing per participant, **and is the fallback channel source** for participants absent from `quality_summary.tsv` (see *Section 3 discovery* below)
- Raw EDF files and remapped hypnograms (suffix pre-chosen, see above: `_hypno_remapped.txt` or `_Hypnogram_remapped.txt`)

**Section 3 participant discovery (EDF folder = ground truth)**: the participant list is built from the **EDF files on disk** (`fc_edf` folder, recursive), *not* from `quality_summary.tsv`, so a recording present on disk with a config entry is never hidden just because it is missing from the QC file. Per participant, the channel list + `exclude` pre-selection comes from `quality_summary.tsv` if present, else from the config **`remap` values** (remapped names, nothing pre-excluded), else empty (shown, flagged *not found in JSON config*, unchecked). `quality_summary.tsv` is optional (removed from the Run guard). When absent or partial, `load_info` surfaces `⚠` warnings for every discrepancy: EDF-count vs quality-count, EDFs missing from quality (loaded from config), EDFs missing from config (unprocessable), and stale quality entries with no EDF on disk. All cross-source id matching is `os.path.normcase`-wrapped at the comparison only.

**Section 3 UI (who runs, which channels, manual exclusion)**: *Scan* (`btn_load`) fills the shared
**participant selector** (*Cross-cutting → Participant selector*; done = report + `_epoch_channel_rejection.tsv`
on disk; `skip_existing` is the selector's tick, no longer a Section-1 widget) and a **per-participant editor**
instead of one block of checkboxes per participant: a `dd_edit` dropdown shows the chosen participant's
**channel checkboxes** (**the EEG montage of tool 2**, its remap values, pre-ticked from `quality_summary.tsv`'s `exclude`, or,
for a participant already processed in the run chosen, from its params sidecar: see *Skip and the settings* below and *The
editor follows tool 2's montage* just after; state kept in
`participant_channels`, *Tick all* / *Untick all* for the participant shown, `Reset channels to defaults`
restores the loaded state of every participant, *Re-tick tool 6's flagged channels* ticks tool 6's flags again for every
participant, see *The reference electrode of tool 2* below) and an **`Exclude this
participant`** checkbox + reason + *Save exclusion decision* (writes / removes the registry's `7_manual` row
immediately, a reason is required; the participant is still processed). **This editor is where tool 6's flags
are decided** (tool 6 flags, decides nothing): under the checkboxes, `lbl_flag_reason` gives tool 6's
`suspect_reason` of each channel it flagged (`participant_flag_reason`, read at Scan), so the user inspects them
in the tool-6 reports and re-ticks the ones judged good. A summary table (`html_edits`) lists
only the participants with a deselected channel or an exclusion. Participants absent from the JSON config are
listed but never run (reported at Run). *Count affected epochs* counts over the chosen participants. When
nobody is left to process, the run still rebuilds the database tables (so they pick up a registry change).

**The editor follows tool 2's montage (2026-12-01, `tools/plan_tool7_montage_channels.md`)**: for a participant in the
channel configuration, the checkboxes are exactly its remap values (minus the flat online reference, see above). Tool 6's
table and the run's sidecar only pre-tick them. Found on MemoAge: tool 2 run again with hEOG / vEOG declared as context
channels (`eog_horizontal` / `eog_vertical`) and out of the remap, the editor still listed them unticked, taken from the
sidecar of the former run (`recorded_channels` added every channel a sidecar named). The outputs were right (the Run reads
only the remap channels), the editor and the summary table were not. Now:
- a channel tool 6's table or the sidecar names outside the montage is left out, and the Scan says so (info, `ℹ️ Channels no
  longer in tool 2's montage, left out: id (hEOG, vEOG)`), the flat online reference keeping its own line;
- a montage channel tool 6's table does not name (added to the remap after tool 6 ran) is listed **ticked**, after the
  others, and the Scan warns (`⚠️ Channels of tool 2's montage missing from tool 6's table (ticked, not checked by tool 6: run
  tool 6 again on them): id (Fz)`). It used to be dropped at Run without a word. The BrainVision online reference is not
  counted (tool 6 always leaves it out of its table);
- tool 6's reasons (`participant_flag_reason`) are kept for the montage channels only;
- the Section 3 help says the list is tool 2's EEG montage (a context channel is not in it).
When tool 6's table, the sidecar and the montage agree (the usual case, the test chain), nothing changes: same list, same
order (tool 6's), same outputs.
- *(optional, for event-based rejection)* `config_param/event_remap.json` from `4_remap_events_edf` and the per-EDF scored-event companions (`*_event_xml.csv` / `*.edf.XML`), plus (**only when `cb_manual_events` is ticked, off by default**) the tool-8 manual annotations `*_manual_events.tsv` sitting beside them (see *Cross-cutting → Event sourcing → Manual annotations*: they are **appended** to the source that won the priority chain, so the default run stays byte-identical). Section 1 has an explicit `event_remap.json` `FileChooser` (auto-pointed at `<edf_folder>/config_param/` when present) and an editable **`Event CSV suffix:`** field auto-detected from the `.csv` companions next to the EDFs (most frequent suffix, shortest on ties, colour-coded info line), mirroring the suffix auto-detection of tools 4 / 6.

**Channel-name handling when loading EDF data from notebook outputs** (critical):

The EDF files on disk carry their **original** acquisition channel names (e.g. `Fp1, C3, O1, A2`), usually alongside non-montage channels (ECG, respiration, SpO2, position) that may be sampled at a **higher rate** than the EEG (e.g. ECG at 512 Hz while EEG is at 256 Hz). The config/report files refer to channels by their **harmonized (remapped)** names:
- The channel configuration stores the mapping original → remapped, e.g. `{"Fp1":"F","C3":"C","O1":"O","A2":"M"}`. Its **keys are the original EDF names**, its values the harmonized names.
- `quality_summary.tsv` lists each channel under its **remapped** name, because `6_quality_overview_voila` renames the channels (`raw.rename_channels`) *before* computing per-channel metrics. So the `exclude` flags and the channel checkboxes derived from it are expressed in remapped names.

Both tools load the EDF with the same robust pattern, `include=` evaluated **at read time** using the **original** names taken straight from the remap keys, with `preload=False` so no signal is read yet:
```python
raw = mne.io.read_raw_edf(str(edf_path), preload=False, encoding='latin-1',
                          include=list(sub_config['remap'].keys()), verbose=False)
raw, _ = drop_suffix_duplicates(raw)
raw.rename_channels(adapt_remap_dict_to_suffixes(raw, sub_config['remap']))
```
Why `include=` at read time (and **not** a lazy `raw.pick(...)` after loading):
- **Avoids an MNE EDF-reader bug**: reading a channel *subset* lazily (`read_raw_edf(preload=False)` with no `include`, then `pick`, then `load_data`) raises a bare `AssertionError` (`max(n_smp_read) == smp_exp` in `mne/io/edf/edf.py`) whenever the subset **excludes the file's highest-sampling-rate channel**, exactly the case for a PSG where the ECG (512 Hz) is dropped and only EEG (256 Hz) is kept. Passing `include=` at read time rebuilds the record structure for the included set, so the assertion never fires. (This is why a bare, message-less error surfaced during development.)
- **Preserves the native sampling rate**: with only EEG channels included, MNE's common sampling rate stays at the EEG rate (256 Hz). Loading *all* channels first (`preload=True` on the full montage) would upsample the EEG to the file max (512 Hz): a silent change of semantics.
- **No inverse-remap dictionary**: the include list is `list(remap.keys())` directly, identical to `6_quality_overview_voila`, the two tools stay consistent.

The two tools then differ only in what follows:
- `6_quality_overview_voila` analyses **every** remap channel, so it keeps them all (uses `preload=True`, no further selection).
- `7_preprocessing_voila` lets the user deselect channels in the UI (selection in **remapped** names). A
  deselected channel is **kept, marked bad** (*Cross-cutting → Rejected-data policy*: tools 8/8bis/9 can still
  compute its features); only channels outside the montage selection are dropped before `raw.load_data()`:
  ```python
  present = [ch for ch in selected_channels if ch in raw.ch_names]          # remapped namespace, post-rename
  bad_present = [ch for ch in deselected_channels if ch in raw.ch_names]
  raw.drop_channels([ch for ch in raw.ch_names if ch not in present and ch not in bad_present])
  raw.info['bads'] = bad_present
  raw.load_data()
  ```
  A `present`-empty guard (e.g. if the rename failed) marks the participant as failed and skips it, so a single bad file never crashes the run.
  **The bad channels never change a good channel's numbers**: MNE's average reference averages the good channels
  only, and a deselected reference channel fails the participant (*The reference electrode of tool 2* below; until
  2026-12-15 it was not used, and no reference was applied at all). Resampling, notch and band-pass
  apply to the bad channels too. **MNE does not re-reference the bad channels** (neither the average nor a list
  reference touches them, verified), so tool 7 subtracts the same reference signal from them
  (`raw.apply_function(lambda x: x - ref_signal, picks=bads)`): their features are comparable with the good
  channels'. Right after epoching, the bad channels' data is copied aside (`mne.EpochsArray` of the bads only, no
  full copy) and `epochs.drop_channels(bads)`: the PSD, the flagging, every table and the report work on the good
  channels exactly as before, so a dead channel never flags every epoch and **all tool-7 tables stay
  byte-identical**. At save time the bads are put back (`add_channels`, original order, `info['bads']`), the
  `.fif` written, then dropped again. Verified by tests: with Fp1 deselected vs kept, every channel (Fp1 included)
  is identical under the M2 reference; under the average reference the good channels average to zero without Fp1
  and the bipolar Fp1 − C3 is identical (a common reference cancels in a difference).

**Shared utility functions** (`drop_suffix_duplicates(raw)` → `(raw, dropped_list)`, and `adapt_remap_dict_to_suffixes(raw, remap_dict)`): defined identically in `6_quality_overview_voila` and `7_preprocessing_voila`, used right after `read_raw_edf`, see *Cross-cutting procedures → MNE EDF signal loading pattern*.

**Preprocessing steps** (applied in this order, each optional via widget):
1. **Resampling**: `raw.resample(target_freq, npad='auto')`. Target frequency chosen by user. Applied **before** filtering. `raw.resample` already anti-aliases (FFT method), so resampling first introduces no aliasing. The order is chosen because filtering the already-downsampled signal runs on far fewer samples (faster), not to prevent aliasing (both steps are linear, so the order does not change the result). Step is skipped if checkbox is unchecked.
2. **Re-referencing**, applied as specified in JSON config per participant: `'average'` → common average reference (over the good channels). `[list]` → subtract listed channel(s) then drop them (every one ticked and in the recording, else the participant fails before the resampling: *The reference electrode of tool 2* below). Empty → no re-referencing. The bad (deselected) channels get the same reference signal subtracted (see above). **Fatal** on error since 2026-12-15 (it was a warning, and the participant went on without its reference).

**The reference electrode of tool 2 (2026-12-15, `tools/plan_reference_electrode.md`)**: a reference declared as a list
(`ref_channels`, tool 2's *Custom*: one mastoid, or two averaged) is subtracted from every EEG channel, so its noise is in
all of them. Found on 2026-12-15: tool 6 flags it like any channel, so it started unticked in the editor, and a reference
unticked was left out of the reference: **no re-reference at all**, without a word, the sidecar still recording
`reference: ["M2"]`. The EEG of that participant stayed in the recording reference, not comparable with the others. Now:
- `preprocessing_lib.reference_problem(sub_config, ch_names, bads)`: `'M2 unticked'`, `'M2 not in the recording'` (both
  when two channels are), or None (an average reference, no reference). With **two mastoids declared and one unticked**,
  the participant fails too (the other one used alone would be one mastoid instead of both).
- `preprocess_raw` checks it first ([B2], before the resampling) and raises `reference_failure`: reason `reference: M2
  unticked` in `preprocessing_failed.tsv`, log line `[id] ❌ The reference declared in tool 2 (M2) cannot be applied: M2
  unticked. The EEG would stay in the recording reference, unlike the other participants. Tick it again if you judge it
  good, or choose another reference in tool 2 (the other mastoid, both, the average).` Tool 0's step 6 shows the same
  (*Tool 7 would skip this recording*). The sidecar's `reference` is now always the reference applied.
- **Scan** (`reference_issue(fid)`: the same rule on the editor's ticks): `⚠️ Reference declared in tool 2 cannot be
  applied: id (M2 unticked). Unticked from tool 6's flags: tick it again if you judge it good, or choose another reference
  in tool 2. Otherwise these participants fail at Run.` A participant **already processed that way** (its sidecar has a
  reference channel in `bad_channels`, `participant_ref_not_applied`) has its own line: `⚠️ Processed without its reference
  (unticked, no re-reference applied): id (M2). Tick it again (or choose another reference in tool 2) and reprocess them
  (untick Skip).` (a warning: nothing deleted, Skip unchanged).
- **Editor** (`editor_note`): tool 6's reason of the reference reads `M2 (the reference of every EEG channel, tool 2;
  …)`, and while it is unticked a red line says `M2 unticked: the reference declared in tool 2 cannot be applied, this
  participant fails when it is processed. …` (refreshed at each tick). The summary table marks it `M2 (the reference:
  fails)`.
- **Re-tick tool 6's flagged channels** (`btn_retick_tool6`, role `caution`, beside *Reset channels to defaults*, asked on
  2026-12-15): for every participant listed, ticks the channels tool 6 flagged (`participant_flag_reason`) that are
  unticked now; a channel unticked by hand and not flagged stays unticked. `lbl_retick` says which (`✅ 3 channel(s)
  flagged by tool 6 ticked again, 2 participant(s): …`), warns when a reference is among them (`⚠️ References ticked again
  (the reference of every EEG channel, tool 2): id (M2). Check them in tool 6's reports: a bad reference spreads its noise
  to every channel.`) and names the participants already processed in the run chosen (`ℹ️ … With Skip ticked, Run asks
  whether to reprocess them.`: the settings check, their channels differ). Page only: the outputs follow from the ticks.
- An average reference has no electrode: nothing changes for it. Tool 2's *Custom* with one channel references every EEG
  channel to it (C4-M2 is ipsilateral): tool 2 has no per-channel contralateral option (tool 3bis has one, for the models).
- No participant of the test chain has its reference unticked (synthetic and real, M2 never flagged): every output is
  unchanged. `tests/test_reference_electrode.py`.
3. **Notch filter** *(optional, **ON by default**)*: removes power-line noise via `raw.notch_filter(freqs=notch_freq_val)` using **MNE's default method** (FIR, `method=` is left unset). Single editable frequency (`cb_notch` / `txt_notch_freq`, default **50 Hz**). Applied **after re-referencing, before the bandpass** ("notch then band-pass" convention). **Fatal** on failure (like the bandpass step). Defaults ON because a power-line notch is the norm for most databases. Untick `cb_notch` to reproduce the former byte-identical no-notch output. The frequency box's initial visibility follows `cb_notch.value` (checkbox-revealed-widgets rule), so the pre-ticked box shows correctly.
4. **Bandpass filter**: FIR Hamming window applied once, zero phase (MNE's default), defaults `l_freq=0.1 Hz, h_freq=50 Hz`. Applied via `raw.filter(..., method='fir', phase=BANDPASS_PHASE, fir_window='hamming', fir_design='firwin')`, `preprocessing_lib.BANDPASS_PHASE = 'zero'`.

Section 2.1 states each filter's method in a grey help line under it (band-pass: FIR, Hamming, `firwin`, automatic
length, applied once, zero phase; notch: FIR with MNE's `notch_filter` defaults, zero phase), and the report's parameter
table names the phase.

**The band-pass phase (changed on 2026-11-19)**: until then the band-pass ran with `phase='zero-double'` (forward then
backward: the designed filter applied twice, its magnitude response squared), MNE's default before MNE 0.13. It now runs
once with `phase='zero'`, like the notch and every other filter of the toolkit (tool 6's display filter followed, §6), with
no choice on the page. At the defaults (0.1–50 Hz, 256 or 512 Hz, 33 s filter) the two differ by less than 0.1 dB between
0.15 and 48 Hz (the 1/f fit band, the slow waves, every band of tool 9). Only the transition bands move: −23 dB instead
of −45 dB at 0.02 Hz (a very slow drift is attenuated about half as much in dB: for a DC-coupled recording with a large
drift, the lever is `l_freq`), −6 instead of −12 dB at 56 Hz, and an impulse response half as long (a shorter edge effect
at the start and end of the night). Measured on the test chains (`refactor_check`): on the synthetic nights no flag
changes and tool 9 moves by less than 0.03 dB; on the real nights 0.5–1.5 % more (epoch, channel) pairs are flagged,
spread over the night and almost only added (gradient +10 to +30 pairs a night: more of 50–64 Hz passes; amplitude +8 to
+13: more infra-slow drift; 1/f +6 to +8), and tool 8bis rejects 2 to 4 more epochs a night. **A study processed before is reprocessed once**: its sidecars hold no phase (=
`zero-double`), so with *Skip* ticked the run asks (answer *Reprocess*), and *Use the recorded settings* cannot put the
former phase back (named: *no longer offered, reprocess these participants*). Tools 8bis and 9 see the fingerprint change.

**Epoching (configurable epoch length)**: epochs are created with `mne.make_fixed_length_epochs(raw, duration=epoch_sec)`. `epoch_sec` is user-selectable via a Section-2 **`Epoch length`** dropdown (`dd_epoch_len`) offering the **divisors of 30 ≥ 5 s** (`30 (classic, default) / 15 / 10 / 6 / 5`) so the classic 30 s scored epoch re-cuts into a whole number of sub-epochs and the 4 s Welch window used by the 1/f fit still fits. The hypnogram is scored at 30 s (one label per 30 s epoch): the 30 s length validation/trim against the recording is **unchanged**, then each 30 s label is **expanded** to fill its sub-epochs (`hypno_sub = np.repeat(expert_hypno, epoch_factor)` with `epoch_factor = 30 // epoch_sec`) so each sub-epoch simply inherits its parent 30 s stage (no re-scoring, no interpolation). All flagging/summary/plot code keys on `hypno_epochs`/`n_epochs` generically, so it adapts automatically. The Welch window is `n_per_seg = int(min(4, epoch_sec) * sf)` (byte-identical to `4·sf` for every allowed size). Amplitude p-p thresholds stay the **same absolute µV** across sizes (artefact p-p does not scale with window length). Default 30 s keeps every output byte-identical to the pre-feature tool. Sleep stage assigned to each epoch from the (expanded) hypnogram. Epochs at the tail beyond the hypnogram length are discarded.

**Stage event codes**: each epoch's MNE event code is its stage (`stage_mapping`: `W 0, N1 1, N2 2, N3 3, R 4`), and
**every other label present** in the hypnogram gets its own code from 5 on: the declared custom stages first (in the
`Custom stages` order), then any other label (e.g. `MT`) sorted. This is required, not cosmetic: MNE keeps only the
epochs whose code is in `event_id` when it **reads a `.fif` back**, so a stage left without a code (formerly `-1`)
produced a `.fif` that saved fine but could not be re-read (`selection must be shape (402,) got shape (480,)`),
breaking tools 8 and 9 on any participant with a custom stage or MT. AASM-only hypnograms keep the same five codes,
so their outputs are byte-identical. No downstream tool reads the codes (they all use the metadata `stage` column).
Covered by the custom-stage variant test (`tests/test_variants.py`).
A label tool 3 does not write (`edf_io_lib.unexpected_stage_labels`: not W/N1/N2/N3/R, MT, `?` or a custom stage, so a
hypnogram that skipped tool 3) gets its code like any other, and a ⚠ in the run log (2026-11-23, `hypnogram_epochs`,
so also in tool 0's step-6 notes): tools 8, 8bis and 9 then take it for a stage, and tool 9's database figures leave
it out. The outputs do not change.

**Event flagging when epoch length ≠ 30 s** (see the event method below): the onset-only rule is **kept** (`compute_event_epoch_mask` takes `epoch_sec`, an event flags only the sub-epoch containing its `Start`), and a **prominent amber warning** (`epoch_warn`, shown whenever `dd_epoch_len.value != 30`, plus a per-file `⚠` printed in the run log when event flagging is on) reminds the user that (because annotated durations are unreliable) an event spanning several sub-epochs leaves the others un-flagged, a risk that grows as epochs shrink.

**Epoch rejection (six methods, each individually enable/disable-able)** (the four signal-quality methods default ON, *Event overlap* is optional and off by default, see *Per-method enable/disable* below):

**Vocabulary (flagging, not rejection)**: tool 7 only *flags* (epoch, channel) pairs. The actual **rejection**
(and channel interpolation) is delegated to the downstream decision tool (`8bis_reject_automatically`, see
§8.1 of the task plan). All **user-facing** strings (UI section headers, HTML report titles, progress phases,
prints) therefore say *flagged/flagging*. The **machine** identifiers are left unchanged for backward
compatibility (`.fif` `reject_flag`/`reject_method`, TSV columns `n_rejected`/`pct_rejected`/`reject_any`,
function names `compute_rejection_masks`/`build_rejection_summary`, file names `*_rejection*.tsv`, sidecar key
`rejection_thresholds`).

All methods operate on the epoch data in µV. The time-domain methods (amplitude / flat / gradient) read the signal **one channel at a time** from `epochs` (`epochs.get_data(picks=[ci])[:, 0, :] * 1e6`) so a high-density montage is never materialised as a second full `n_epochs × n_channels × n_times` float64 array (the same code for every format). The 1/f method works on the small precomputed Welch PSD array. Flagging masks are boolean arrays of shape `(n_epochs, n_channels)`: a `True` entry means that (epoch, channel) pair was flagged. These per-(epoch, channel) masks are now **persisted** to `{file_id}_epoch_channel_rejection.tsv` (the fine-grained source of truth for the decision tool). The `.fif` per-epoch `reject_flag` still uses the naive rule *an epoch is flagged if any channel is flagged by any method*: a default flag, **not** the final rejection. The per-stage / global **flagging percentages are computed over (epoch × channel) pairs** (`pct = flagged_pairs / (n_epochs_in_stage × n_channels)`), replacing the former "≥1 bad channel ⇒ whole epoch" rate that saturated at ~100% as soon as every epoch had one bad channel. A single ordered registry (`METHOD_ORDER = ['amplitude', 'gradient', 'flat', '1f_r2', '1f_error', 'event']` with `METHOD_CODE`/`MULTIPLE_CODE`) is the one source of truth shared by the mask builder, heatmap, per-epoch log, per-(epoch, channel) log, per-stage summary and global table. Every consumer selects `[m for m in METHOD_ORDER if m in mask_dict]`, so **any method the user disables** (see *Per-method enable/disable* below) (like `event` when off) is simply absent from `mask_dict`, `methods_run`, and every downstream column/row. Older or method-subset outputs keep their own column set. The order is **display-oriented**: gradient sits next to amplitude (both are amplitude/jump measures) and R² precedes error (read the 0–1 fit quality first, then its absolute MAE). The heatmap `COLORS`/`LABELS` and `qc_rejected_epochs_lib`'s `HEATMAP_COLORS`/`HEATMAP_LABELS` are re-ordered in lock-step so **each method keeps its colour** (amplitude red, gradient orange, flat blue, 1/f R² green, 1/f error yellow, event magenta). **Method codes are positional** (`METHOD_CODE`), so this reordering renumbers flat/gradient/1f in `{file_id}_epoch_channel_rejection.tsv`. Reprocess a dataset so old and new files' heatmap legends stay aligned (the keep/reject decision itself is unaffected).

**Per-method enable/disable** (checkboxes `cb_amplitude` / `cb_gradient` / `cb_flat` / `cb_1f` / `cb_event_reject`): each flagging method is its own UI subsection, a checkbox, a grey one-line description, and its threshold widget(s), the latter shown/hidden from the checkbox (checkbox-revealed-widgets rule, initial `display` derived from the value). The four signal-quality methods default **ON** (a default run stays byte-identical to before), `event` **OFF**. A disabled method is not computed and not added to `mask_dict` (so it vanishes from every table, exactly like `event`), and `methods_run` in the sidecar records the true subset. **Unticking `cb_1f` skips `compute_psd` entirely** (the caller passes `psds=None`): the whole Welch-PSD + specparam fit is the dominant cost on short epochs, so this is the main speed-up (the fit scales ~linearly with epoch count *and* each fit is slower on the noisy short-epoch PSD). One checkbox `cb_1f` governs **both** `1f_error` and `1f_r2` (they share the single fit). A **guard** blocks the run (red message) if no method is ticked. `1f_error` and `1f_r2` remain gated by PSD presence (`do_1f = psds is not None`). The three time-domain methods take `do_amplitude`/`do_flat`/`do_gradient` args in `compute_rejection_masks` (default `True`, so any old caller passes through). **Mixed-method safeguard**: at run start tool 7 reads `methods_run` from every existing `{file_id}_preprocessing_params.json` under `derivatives/` and, comparing the **signal-quality** subset only (`event` excluded, its presence legitimately varies per file with the annotations), shows a **non-blocking amber warning** if any already-processed file used a different method set, since mixing sets makes the per-method rates in `global_rejection_by_stage.tsv` non-comparable across files (see that file's `n_part_{m}` canary below).

| Method | Signal feature | Default threshold | Notes |
|--------|---------------|-------------------|-------|
| **Amplitude** | Peak-to-peak = `max(epoch) − min(epoch)` | W: 250, N1: 250, N2/N3: 300, REM: 250 µV, custom stages 250 (tool 7's widgets; corrected here on 2026-10-14, this table said W 300 / N2-N3 200, the values `qc_rejected_epochs_lib.DEFAULT_THRESHOLDS`, tool 8's fallback when a participant has no sidecar, also held until that day: now equal to tool 7's, keep them so) | Per-stage threshold, W/REM more lenient because muscle and eye-movement artefacts are physiologically common in those stages. Equivalent to MNE's `drop_bad(reject=...)` criterion. |
| **Gradient** | `max(|diff(epoch)|)` across time | 100 µV/sample | Maximum sample-to-sample absolute difference, sensitive to sudden jumps, electrode pops, and movement artefacts not captured by peak-to-peak. `diff` and `max` both operate on `axis=-1` (time axis) of the per-channel `(n_epochs, n_times)` slice. Placed next to Amplitude in the UI/tables because both are amplitude/jump measures. |
| **Flat signal** | Peak-to-peak < threshold | 1 µV | Detects disconnected electrodes or amplifier saturation within a single epoch. Logically identical to MNE's `drop_bad(flat=...)` criterion: both compare `ptp` against a low-amplitude threshold. |
| **1/f fit quality** | Specparam aperiodic fit on Welch PSD (4 s windows, **configurable fit range, default 2–45 Hz**: see below, `aperiodic_mode='fixed'`, `peak_width_limits=[0.5, 20]`, `min_peak_height=0.3`, **`max_n_peaks=8`**) | MAE > 0.15 OR R² < 0.95 | Fit lower bound ≥ 2 Hz limits slow-wave influence. A **capped peak model is used** (`max_n_peaks=8`): periodic components (spindles, alpha…) are still modelled and removed *before* assessing the aperiodic fit quality, but the peak search is **bounded** so a noisy short-epoch PSD (e.g. 6 s epochs → only ~2 Welch segments) cannot send specparam into a runaway peak-fitting loop that made each fit ~2–3× slower. 8 ≥ the realistic neural peak count on 2–45 Hz, so this is **not** the `max_n_peaks=0` case, which would push all peak power into the aperiodic component, degrading R² and over-rejecting nearly every N2/REM epoch. **⚠ Not byte-neutral**: capping at 8 changes MAE/R² (hence the 1/f flag) wherever specparam previously fit > 8 peaks, on clean 30 s PSDs it usually fits few, so existing outputs are *nearly* unchanged, but **reprocess a dataset once to homogenise**. **Sync constraint**: the `SpectralModel(...)` lives in **two copies that must change together**, `preprocessing_lib.compute_rejection_masks` (tool 7 and tool 0 since phase 5 of the tool-0 redesign; formerly the notebook and its Curry twin, two copies) and `qc_rejected_epochs_lib.py` (tools 8/8bis recompute attribution with it), else tool 8's recomputed attribution diverges from tool 7's flags. **Tool 9's copy is deliberately NOT part of this set** and carries different peak settings on purpose (artefact detection vs faithful decomposition): see §9. Metrics read via `get_metrics('error','mae')` / `get_metrics('gof','squared')` (specparam 2.x). A failed fit is treated as a double flag (both error and R²). The UI shows the two thresholds **R² first, then error** with an inline note (`f1_metric_desc`) contrasting them: **R²** (relative, 0–1) captures *shape* mismatch (e.g. wrong 1/f slope), **error** (MAE, absolute log-power) captures *absolute* misfit (e.g. broadband noise or line ridges). |
| **Event containment** *(optional, off by default)* | 30 s epoch **containing the onset** of any **selected** canonical scored-event type (arousal, apnea, hypopnea, limb movement, SpO2 desaturation…) | **onset-only**: the epoch holding the event `Start`, the annotated `Duration` is **intentionally ignored** (clinicians often score only the onset without a reliable duration), so each event flags exactly one epoch | **Epoch-level** flag, replicated across all channels → single `flag_event` column. Events read with the shared CSV-first / XML-fallback `load_events(edf, csv_suffix)`, raw labels mapped to canonical via `event_remap.json` (tool 4). UI: a checkbox to activate, **a wrapping row of checkboxes for the canonical types** (all shown at once, populated from the chosen `event_remap.json`, **all ticked by default**, activating event flagging with nothing selected would silently be a no-op, so the useful default is "flag on every known type, then untick"), and an inline note explaining the onset-only rule so the choice is informed. A **"Count affected epochs"** button reports, over the participants currently checked in Section 3, how many epochs each selected type would flag (overall + per stage) using only the hypnogram length/stages and events: no signal is read. Missing/unreadable event companions are non-fatal (the file keeps the other 5 methods, never added to `failed`). |

**Configurable 1/f fit range**: the aperiodic fit window is user-editable via two widgets
(`txt_1f_fmin` / `txt_1f_fmax`, **default 2–45 Hz**). The fit uses
`freq_mask = (psd_freqs >= fit_fmin) & (psd_freqs <= fit_fmax)`. The Welch PSD ceiling **follows the fit
max** (`fmax_psd = min(fit_fmax_val, sf/2 - 0.5)`, was hardcoded 30 Hz), and the default bandpass is
**0.1–50 Hz** so the whole fit band is preserved. The range is persisted in the sidecar as
`rejection_thresholds.1f_fit_range_hz` and **read back by tool 8** (`qc_rejected_epochs_lib.load_params`
→ `info['fit_range']`, threaded into `compute_psds(fmax=)` / `fit_1f(fmin=)`, fallback `(2.0, 45.0)`), so
tool 8's recomputed per-channel attribution matches tool 7's. Wired across tool 7 (EDF + Curry),
`qc_rejected_epochs_lib.py`, and the tool-8 batch + Voila.

**PSD smoothing before the 1/f fit (built into tool 7, ON by default)**: tool 7 applies an
**optional two-stage smoothing of the Welch PSD before the specparam fit** (a running **median** then a
**LOWESS mean**), reproducing `oscip.smooth_spectrum_median` + `oscip.smooth_spectrum` from the Snipes
MATLAB pipeline (`episl-preprocessing` / `eeg-oscillations` / `sleep-prep`). Formerly a standalone
`SSmatch` twin. After it was validated on real data it was **folded into the canonical tool 7** (EDF +
Curry twin) and the twin deleted. *Motivation*: the Welch PSD is
averaged over `1 + floor((epoch_sec − 4)/2)` 4 s segments (**14** at 30 s but only **~2** at 6 s) so on
short epochs the PSD is very noisy, the specparam fit degrades (high MAE, low R²), and the
`1f_error`/`1f_r2` methods reject nearly every epoch. The colleague's pipeline (`calculate_spectral_power.m`
→ `specparam_artefact_detection.m`) uses the **same** Welch config (4 s window, 50 % overlap) but fits FOOOF
on the **smoothed** spectrum (`SmoothPower`), not the raw one: the single differentiator on the 1/f fit.
*Exact oscip order*: `SmoothPower = smooth_spectrum_median(EpochPower, freqs, MedianSmoothSpan=3)` then
`smooth_spectrum(SmoothPower, freqs, MeanSmoothSpan=2)`, so **median 3 Hz first, LOWESS 2 Hz second**.
*Implementation*: two helpers, applied in that order per (epoch, channel) on the **linear** power (matching
oscip, specparam logs it afterwards), each Hz span converted to a point count `span_pts =
round(span_hz/freq_res)`:
- `smooth_psd_median(psds_uV2, freqs, span_hz=3.0)`: `pandas.Series(...).rolling(window=span_pts,
  center=True, min_periods=1).median()` reproduces MATLAB `movmedian` (centred, truncated-window edges). It
  removes narrow spikes (residual line-noise harmonics, single-bin artefacts) that the LOWESS local-linear
  fit alone doesn't fully suppress. Uses **pandas** (already imported: no new dependency).
- `smooth_psd_lowess(psds_uV2, freqs, span_hz=2.0)`: `statsmodels …smoothers_lowess.lowess(y, freqs,
  frac=span_pts/n_freqs, it=0)` (~8 pts at 0.25 Hz), `it=0` = non-robust (MATLAB `'lowess'`, **not**
  `'rlowess'`).

Both are non-fatal per spectrum and applied to `psds_data_uV2` **immediately after the Welch PSD is
computed, before `compute_rejection_masks`**, so both 1/f masks see the smoothed spectrum.
`compute_rejection_masks` is otherwise unchanged. *UI*: a master checkbox `cb_ssmatch` (**ON by default**)
gating all smoothing + a `txt_ss_span` LOWESS-span box (default 2.0). A sub-checkbox
`cb_ss_median` (**ON**) + `txt_ss_median_span` (default 3.0) for the median pre-step: all revealed per the
checkbox-revealed-widgets rule and placed in the **fit-parameters group** of `f1_box` (see the *1/f box
indentation* note below). **⚠ Not byte-neutral by default**: because smoothing is now ON by default, a plain
tool-7 run no longer matches the pre-smoothing output: untick `cb_ssmatch` to reproduce the old
byte-identical numbers, and reprocess a dataset once to homogenise. *Sidecar*: an additive block
`psd_smoothing: {enabled, method: 'median+lowess'|'lowess', median_span_hz, lowess_span_hz}` in
`{file_id}_preprocessing_params.json` (omission-safe: absent in older sidecars), plus a
report-table row. **Note**, the colleague's `specparam_artefact_detection.m` additionally rejects on
aperiodic-**exponent** range `[0.5, 4]`, **offset** range `[-1, 5]`, exponent-variance outliers and
exponent↔offset correlation-residual outliers (z>10), and uses a stricter **R² ≥ 0.95**. Tool 7
matches only the *smoothing* (MAE 0.15 / R² kept editable), not those extra decision criteria,
out of scope here. *Tool-8 consistency*: the per-epoch reject **decision** comes from the `.fif` metadata
(authoritative), and tool 8's **recomputed per-channel attribution / report PSDs now honour the smoothing**:
 `qc_rejected_epochs_lib.py` imports tool 7's two helpers from `preprocessing_lib` (a verbatim copy until the tool-0
redesign's phase 5), `load_params` reads
the `psd_smoothing` block into `info['psd_smoothing']`, and `compute_psds(epochs, fmax, smoothing=…)`
smooths the recomputed PSD (median-then-LOWESS) before the fit. All four tool-8 call sites (batch +
Voila cells 5/7) pass `info.get('psd_smoothing')`. `smoothing=None` (older sidecars) is byte-identical.
**Tool 8bis is untouched**: it reads only the flag TSV, never recomputes a PSD. The smoothing is
format-agnostic. Validated on synthetic short-epoch PSDs: a 2-segment "6 s" spectrum
with injected narrow spikes went MAE 0.24 / R² 0.73 → **rejected** raw, to MAE 0.07 / R² 0.97 (LOWESS only)
and MAE 0.06 / R² 0.98 (**median 3 + LOWESS 2**) → **kept**: the median pre-step further cleans the spikes.
A 14-segment "30 s" spectrum barely changed. **Performance**: the smoothing cost is ~2 ms/spectrum, but a
clean spectrum makes specparam converge far faster (the dominant cost), so the whole 1/f step runs **~3×
faster** on short epochs than fitting the raw noisy PSD.

**Flagging-method indentation (Variant A)**: each grey **description sits at the same indent as the widgets
it introduces**, so its "belonging" reads at a glance. Two indent levels: a shallower **fit-param** level
(`_indent_fit`, 14 px) and a deeper **threshold** level (`_indent_thresh`, 44 px). The amplitude/flat/gradient
descriptions sit **with their thresholds** at 44 px. Inside the *1/f fit quality* box, `f1_desc` + the fit
range (`txt_1f_fmin`/`txt_1f_fmax`) and `ss_desc` + the smoothing controls sit at 14 px, while `f1_metric_desc`
+ the **R²/error thresholds** (`txt_1f_r2`/`txt_1f_error`) sit at 44 px, so all methods' thresholds stay
aligned and the 1/f fit parameters stand out as a shallower group. Each outer method box keeps its **own**
layout (only its `display` is toggled), and the shared `_indent_fit`/`_indent_thresh` `Layout` objects are
never mutated. The description text is wrapped in a block `<div style="line-height:1.2">` (not a bare inline
`<small>`) so its line spacing is actually controllable: an inline `line-height` can't shrink a line box
below the widget container's own strut. Layout-only: no effect on any numeric output.

**Custom (non-AASM) stages** (see *Cross-cutting procedures*): an editable `Custom stages` field (Section 1, auto-filled from `config_param/custom_stages.json`) extends the per-stage logic. Each custom stage gets its **own amplitude-threshold widget** (default 250 µV, generated dynamically when the field changes) feeding `ptp_thresholds`. The per-participant summary, `global_rejection_by_stage.tsv`, the heatmap hypnogram strip and the **"Count affected epochs"** estimate all iterate `['W','N1','N2','N3','R'] + custom_stages`. Custom-stage epochs are still rejected by the other (stage-independent) methods regardless.

**Heatmap** (rendered into `{file_id}_preprocessing_report.html`, **not** saved as a standalone PNG): channels (Y-axis) × epochs (X-axis). Each cell coloured by the flagging method with priority encoding when multiple methods fire. A hypnogram strip is drawn above the main heatmap. Colour scheme: dark purple = none, red = amplitude, blue = flat, orange = gradient, yellow = 1/f error, green = 1/f R², **magenta = event**, dark red = multiple. Title shows the overall **pair-based** flagging percentage (`(combined_matrix > 0).mean()`, i.e. fraction of (epoch × channel) cells flagged: matches the per-stage table denominator).

**Two-step QC approach**: Phase 2 does **not** drop epochs. It saves ALL epochs (including flagged ones) with an MNE `metadata` DataFrame attached, so downstream Phase 2b can inspect rejected epochs before finalising the rejection.

**Per-participant pipeline progress bar**: below the participants bar (`i/N` + the current phase from `set_phase`, e.g. `loading EDF…`, `resampling…`, `epoching…`, `flagging epochs…`, `building report…`) a second `IntProgress` (`progress_step`) spans the *current participant's whole pipeline* in arbitrary "time-cost" units (`COST_LOAD` + optional `COST_RESAMPLE`/`COST_NOTCH`/`COST_FILTER` for the *Load* group, then `COST_EPOCH`, `COST_REJECT`, `COST_SAVE`, `COST_REPORT`). It is sized per participant (the optional steps only count when enabled) and advanced **cumulatively** at each phase (`_reject_base` marks where the *Flag* segment begins), with a **4-segment legend** (`build_step_legend` → **Load / Epoch / Flag / Report**, Report = save+report) glued directly under the bar (`VBox([progress_step, step_legend])`, no top border, square top corners) whose widths are proportional to those costs. Mirrors tool 6's pipeline bar. UI-only, so all outputs stay byte-identical. Its *Reject* segment is **animated** by the per-channel/per-epoch `compute_rejection_masks` callback (`_rej_progress` → `progress_step`, per channel for the time-domain pass then per epoch for the 1/f fit, filling `[_reject_base, _reject_base + COST_REJECT]`), so a slow high-density participant is not mistaken for a crash: the same for every format, since the rejection runs per channel.

**The run (Section 3, 2026-11-04, *Cross-cutting → Runs of tool 7*)**: a line under the Scan button (`run_line`): `preproc_epo
(first run)`, `preproc_epo (11 participants): continues…`, or a menu (`run_menu`, `UI.choice_menu`) with several runs, the
most recent pre-chosen. Under *Skip already processed* (`ParticipantSelector.add_under_skip`), the box **New version
(another run)** (`cb_new_version`, shown once a run exists; its help says what it is for): ticked, the field `txt_run_suffix`
proposes the next free suffix and the line under it says what will be written, and which manual exclusions are not carried
over. **Reprocessing an existing run stays *Skip* unticked**: no *Overwrite* choice (decided on 2026-11-04). A suffix that
is not a folder name, or a run with epochs: a ⚠ under the field, Run and the manual exclusion refuse (a new version
interrupted before its first epochs is in no menu: its suffix can be typed again). `chosen_run()` is read
wherever the tool reads or writes the run's folders; `run_preprocessing` fixes it at its start. **Changing the run needs no
new Scan** (`_on_run_changed` → `show_run_counts`): who is already processed or excluded follows, and so do the channels of
the editor, except for a participant modified in this session (`start_channels`). After a run, the run written becomes the run chosen and the next suffix is proposed (`refresh_runs`). The
`raw_epo` migration and the removal of stale copies of former layouts are for the first run only. A manual exclusion
(`7_manual` + suffix) belongs to the run: one that holds for every run goes in tool 5bis.

**Skip and the settings (2026-11-06, *Cross-cutting → Skip + cumulative-merge*)**: `preprocessing_lib.settings_differences(sidecar,
current)` compares the sidecar with the page: `epoch_length_s` (absent = 30), `resample` and `filter` (the values asked for,
the band-pass with its phase: absent = `zero-double`, see *The band-pass phase* above),
`notch` and `psd_smoothing` (absent = off: they did not exist), the methods (`methods_run` without `event`, which varies with
each file's annotations: the events are compared through `event_rejection`), the thresholds only if their method ran on both
sides (the 1/f ones, the fit range and the smoothing with the 1/f method; amplitude: only the stages both sides know, a custom
stage declared later does not concern this participant), `manual_events`, the channels kept (only those the sidecar names:
a reference channel has left the epochs before it is written), `reference` and `hypnogram_file` (absent in an older sidecar = not
compared). `run_settings` is built once before the loop: the question compares it, the sidecar writes it.
**Tool 2's montage** (2026-12-01): `find_other_settings` also passes `montage` = the editor's channels of the participant (tool
2's remap values). A channel the sidecar names, kept or deselected, outside it gives the row *channels no longer in the
montage* (`hEOG, vEOG` → `left out`); a montage channel the sidecar does not name, other than the reference channels (a list
`reference`: they leave the epochs before the sidecar is written), gives *channels added to the montage* (`not processed` →
`Fz`), only when the sidecar holds `bad_channels` (before the bads policy a deselected channel was dropped without being
named, it would look added). A kept channel that leaves the montage gives both *channels kept* and *channels no longer in the
montage*. `montage` absent from `current` = not compared.
**The editor starts from the sidecar** of a participant already processed in the run chosen (`start_channels`,
`recorded_channels`), the others from tool 6's flags, and *Reset channels to defaults* goes back to that state. A channel the
sidecar does not name keeps its value (`M2`, the reference, must stay ticked: unticked, the participant fails, *The
reference electrode of tool 2* below). A channel it names outside the montage is left out (since 2026-12-01: it used to be added, see
*The editor follows tool 2's montage*). Accepted limits: a new flag of tool 6 no longer unticks anything for a participant already
processed; with a sidecar without
`bad_channels`, a channel unticked by hand comes back ticked if tool 6 does not flag it. *Use the recorded settings*
(`recorded_settings`, `put_back_recorded_settings`) puts back all of Section 2 and the hypnogram suffix, and names what it cannot:
the reference (tool 2's configuration, a file, the question comes back if it differs), the channels changed in the editor,
an event type absent from the menu, the threshold of a stage not declared on the page. The mixed-method warning reads the run
chosen only (a run `_v2` raised a false alert), without those about to be made again.

**Outputs per participant**: the `.fif` + its params sidecar + the optional context companion under `<output_folder>/derivatives/preproc_epo/<edf_subtree>/` (a **sibling of the `rejection_manual/`** decision tables written by tool 8 and **`rejection_auto/`** written by tool 8bis, so the epochs and their decisions sit side by side under `derivatives/`). The per-file TSV/HTML reports under `<output_folder>/reports_preproc/<edf_subtree>/`, **both mirror the EDF subfolder tree** (as `6_quality_overview` does for `reports_quality_overview/<edf_subtree>/`, an EDF sitting in the data-folder root has `<edf_subtree> == '.'` so its reports collapse back to the flat root, keeping subfolder-less datasets byte-identical to the pre-mirror tool). The skip-checks and the global-table rebuild therefore search **recursively** (`reports_dir.rglob(...)`), so a report written in a subfolder is still found. When a file previously processed by the old **flat** layout is reprocessed into its subfolder, tool 7 first deletes any stale **root-level** copies of that file_id's three report files (only when `<edf_subtree> != '.'`) so the globbed globals never double-count it:
- `{file_id}_all-epo.fif`, all epochs **and every montage channel** (the deselected ones included, listed in `info['bads']`, never flagged) with `epochs.metadata` DataFrame (columns: `epoch_idx`, `stage`, `reject_flag`, `reject_method`, `flag_amplitude`, `flag_flat`, `flag_gradient`, `flag_1f_error`, `flag_1f_r2`, plus `flag_event` **when event flagging ran**, and one `evt_<canonical>` bool per canonical event type **when event flagging ran**, a per-epoch flag naming *which* event type flagged the epoch, since `flag_event` is only the OR, read by **tool 8**'s per-epoch inspector to show the culprit event(s)). The `flag_<method>` columns are **per-epoch "any channel" booleans** (the naive epoch-level decision, read by tool 8). The full per-(epoch, channel) mask **is** now persisted separately, in `{file_id}_epoch_channel_rejection.tsv` (below). The per-epoch/per-stage TSVs and `global_rejection_by_stage.tsv` gain the matching `flag_event` / `event` entries the same way: additively, so event-free runs stay byte-compatible with earlier outputs.
- `{file_id}_preprocessing_params.json`: `channels` (the flagged ones) + the additive `bad_channels` (deselected: in the `.fif` marked bad, never flagged) + the resampling / notch / bandpass filter settings (the notch as an additive `notch: {applied, freq_hz}` key, provenance only; the band-pass's additive `filter.phase`, `zero` since 2026-11-19, absent = `zero-double`) + the additive `epoch_length_s` (the selected epoch length, **30 assumed when absent**, so older sidecars stay compatible) + the per-stage rejection thresholds actually used (amplitude p-p per stage, flat, gradient, 1/f MAE/R²) + `methods_run` + the optional additive `psd_smoothing` block (see above, omitted-safe on older sidecars) + the additive `manual_events`, `reference` (tool 2's `ref_channels`) and `hypnogram_file`, for the Skip check. Read back by **tool 8** (QC of rejected epochs) to draw threshold reference lines, recompute per-channel margins, label the epoch length (`qc_rejected_epochs_lib.load_params → info['epoch_length_s']`), and honour the PSD smoothing when recomputing PSDs (`info['psd_smoothing']`). Written non-fatally.

  *Why `preproc_epo`*: these epochs are **preprocessed** (re-referenced, notch, band-pass, optional resampling) and all kept: nothing is rejected in them (the decisions are tables in `rejection_manual/` / `rejection_auto/`). The folder was called `raw_epo/` ("before rejection") when tools 8/8bis still wrote `clean-epo.fif` files; the reports folder was `reports_preprocessing/`.

  *Migration notes*: (1) at Run, when `derivatives/raw_epo/` exists and `derivatives/preproc_epo/` does not, tool 7 **renames the folder once** (`ℹ` line in the run log; a failure is a `⚠` and the run goes on into `preproc_epo/`), so a study never has its participants split across two folders. When both exist, the stale same-id copies in `raw_epo/<subtree>/` are deleted at reprocessing, like below. The former `reports_preprocessing/` is **not** migrated: its participants count as not processed (Skip finds no report in `reports_preproc/`) and are reprocessed; the old folder can be deleted by hand. (2) Even earlier tool-7 versions wrote the `.fif`/sidecar/context directly under `derivatives/<edf_subtree>/`. When reprocessing such a file, tool 7 deletes the stale same-id copies at that old location so tools 8/8bis (which discover participants by recursively globbing `*_all-epo.fif`) never see the id twice. Tools 8/8bis compute `<subtree>/` relative to the folder the user picked, so the folder name itself never matters to them.
- `{file_id}_context-epo.fif`: **optional** EOG/EMG/ECG "context" companion (block `[H]`), written **only** when the participant's `sub_config` carries a tool-2 `context_channels` block. Tool 7 reads just those declared channels from the raw EDF **with `include=` at read time** (exactly like the EEG read, otherwise MNE upsamples every channel in the file to its file-wide max rate, which raised a `bad allocation` on mixed-rate montages), renames them to role labels (`EOG-L`/`EOG-R`/`hEOG`/`vEOG`/`EMG`/`ECG`, `edf_io_lib.CONTEXT_ROLE_LABEL`; a bipolar hEOG / vEOG is never referenced), sets MNE channel types, then **unifies the sampling rate to the EEG working rate** (`epochs.info['sfreq']`, native, or the explicit resample target: a single `.fif` requires one rate for all channels, so EOG/EMG/ECG at different native rates are brought to the EEG's rate, display companion only), **display-filters per role** (AASM-like: EOG band-pass 0.3–35 Hz, EMG high-pass 10 Hz, ECG band-pass 0.5–40 Hz, so the tool-8 epoch montage is readable), and epochs them **identically to the EEG** (`make_fixed_length_epochs`, duration 30 s from t=0 → same epoch count regardless of sfreq, so 1:1 index alignment with `{file_id}_all-epo.fif`). Non-fatal: when no context is declared no companion is written and all other outputs stay byte-identical. Read on demand by **tool 8**'s per-epoch view (`load_context_epochs`).
- `{file_id}_epoch_rejection.tsv`, per-epoch flagging table (columns: `file_id`, `epoch_idx`, `stage`, `reject_flag`, one `flag_<method>` bool per method, incl. `flag_event` when event flagging ran). Unchanged (epoch-level "any channel" mirror of the `.fif` decision), kept for human/downstream convenience.
- `{file_id}_epoch_channel_rejection.tsv`: **per-(epoch, channel)** flagging table = the fine-grained **source of truth** for the decision tool. Dense (one row per (epoch, channel) pair, **epoch-major**: all channels of epoch 0, then epoch 1, …), columns: `file_id`, `epoch_idx`, `stage`, `channel`, one `flag_<method>` bool per method (incl. `flag_event` when event flagging ran, **replicated across all channels** of a flagged epoch, since `mask_dict['event']` is tiled), and `reject_any` (OR over the methods present). Self-sufficient: all channels appear for every epoch, so channel list and denominators are derivable without loading the `.fif`. Built by `build_epoch_channel_rejection_log()` (vectorised from the `(n_epochs, n_channels)` masks), written non-fatally before the report. **Per-file only**: no global concatenation (volume). It **also gates the skip check** (see below).
- `{file_id}_event_epoch_flags.tsv`: **optional, additive** per-epoch event-type flag table, written **only when event flagging ran on a file that has events**. One row per epoch, columns `file_id`, `epoch_idx`, `stage`, then one `evt_<canonical>` 0/1 per canonical event type selected for flagging (from the in-memory `event_type_masks`). Persists which event **type** flagged which epoch (the `_epoch_channel_rejection.tsv` only keeps the OR'd `flag_event`) so **tool 8bis** can re-select a subset of event types without reloading the raw events. Built by `build_event_epoch_flags()`. Absent → tool 8bis falls back to the OR'd `flag_event` (no sub-selection).
- `{file_id}_event_counts.tsv`: **optional, additive** per-canonical-type raw event count for the file (columns `event_type`, `n_events`, `n_epochs_flagged`), written under the same condition. `n_events` counts **all** scored events of that category in the recording (independent of which types were selected for flagging), so a downstream threshold can key on any category. `n_epochs_flagged` (from the mask) is reference-only (NaN for a type present in the file but not selected). Built by `build_event_counts()`. Drives **tool 8bis**'s per-event participant-exclusion threshold. These sidecars are **format-agnostic** (`event_type_masks`/`events_df` are format-neutral).
- `{file_id}_event_onsets.tsv`: **optional, additive** per-event onset table (columns `type`, `onset_s`, `duration_s`, one row per scored event that maps to a canonical type, counting **all** mapped events like `_event_counts.tsv`), written under the same condition. Built by `build_event_onsets(events_df, event_remap)`. Lets **tool 8** draw event-onset markers *inside* an epoch on its per-epoch montage (the per-epoch flags alone cannot place a marker in time) **without reloading the raw recording**. Unlike the two sidecars above it is a **montage companion**, so it is written **beside the `.fif` in the preprocessed-epochs dir** (`derivatives/preproc_epo/<subtree>/`, like `{file_id}_context-epo.fif`), *not* under `reports_preproc/`: tool 8 loads companions from the fif's folder and never reads the reports tree. Also added to the stale-copy cleanup of the old flat `derivatives/<subtree>/` layout. Read on demand by `qc_rejected_epochs_lib.load_event_onsets` (non-fatal when absent → montage simply has no event markers).
- `{file_id}_rejection_summary.tsv`, per stage per method flagging counts, now **over (epoch × channel) pairs** (columns unchanged: `file_id`, `stage`, `method`, `n_total`, `n_rejected`, `pct_rejected`, **values redefined**: `n_total = n_epochs_in_stage × n_channels`, `n_rejected` = flagged pairs, `pct_rejected` their ratio). Not byte-identical to the pre-change file: reprocess the dataset once to homogenise.
- `{file_id}_preprocessing_report.html`: MNE HTML report with the heatmap and the flagging tables. An excluded participant's report opens with the red `EXCLUDED` banner, and the deselected channels are named (*Deselected channels*). Its **"Flagged summary"** section opens with three global lines, `Total epochs: N`, `Flagged (epoch×channel): X%` (pair-based), `Epochs with ≥1 flagged channel: Y%` (epoch-level), then a **per-stage table** titled *Summary per sleep stage and method* (glued grey subtitle *"(% (n) of flagged epoch×channel within each sleep stage)"*). That table has one row per stage (W/N1/N2/N3/R + custom). Its **second column is `epochs×channels`** = the any-method pair-based rate for the stage, followed by one column per method (Amplitude, Flat, Gradient, 1/f error, 1/f R², and Event when event flagging ran). Every cell shows **`% (n)` over (epoch × channel) pairs** (same denominator as `global_rejection_by_stage.tsv`). When event flagging is enabled, a second **"Event-based flagging by type"** table lists one row per selected canonical event type (+ a bold `(any selected)` union row) with the flagged epoch count, % of all epochs, then `%(n)` per stage, so event types that flag too many epochs can be spotted and de-selected. All tables are report-only (HTML). No TSV schema changes. Built by `build_stage_method_html()` / `build_event_type_html()`, with per-type epoch masks computed in the run loop via `compute_event_epoch_mask(..., [t], ...)`.

**Global output** (always at the `<output_folder>/reports_preproc/` **root**, not in a subfolder):
- `global_epoch_rejection.tsv`, concatenation of all `{file_id}_epoch_rejection.tsv` across participants (+ `participant_excluded` / `participant_exclude_reason` from the registry: every row kept, flagged), **regenerated by recursively globbing them from disk each run** (`rglob`, so the per-file tables in the `<edf_subtree>/` subfolders are all found, excluding the global file itself, which shares the `_epoch_rejection.tsv` suffix), not an in-memory merge, so an interrupted-then-skipped participant is never dropped (see *Skip + cumulative-merge*)
- `global_rejection_by_stage.tsv`: concatenation of all `{file_id}_rejection_summary.tsv` across participants (also `rglob`-ed from disk each run), **pooled over the non-excluded participants only** (a database-level statistic, *Cross-cutting → Rejected-data policy*), with the additive `n_participants_excluded` column; the per-file summaries of the excluded participants stay on disk, so an exclusion can be revisited at the next run. Counts are **pair-based** (inherited from the per-file summaries: `build_global_summary_table` sums `n_total`/`n_rejected` and recomputes the pooled `pct`). Each method also gets an additive **`n_part_{m}`** column = the number of participants that actually ran method `m`. It is a **canary, not a correction**: `pct_rej_{m}` keeps the pooled denominator `n_total` (summed over **all** participants), so when a method was run on only part of the database `pct_rej_{m}` is **diluted** and `n_part_{m} < n_participants` makes that visible. On a uniformly-processed database `n_part_{m} == n_participants` (constant column, no interpretation change). The mixed-method start-of-run warning above is meant to keep it that way.
- `preprocessing_failed.tsv`: participants that could not be processed (EDF not found, config missing, hypno mismatch, samples that are not numbers in the loaded data (`EDF data loading: samples that are not numbers …`, whatever the format: *Recording formats → Samples that are not numbers*), etc.)

### 8. Manually reject flagged epochs: Phase 2b (`8_reject_manually_voila.ipynb`, `8_reject_manually_curry_voila.ipynb`, `8_reject_manually_batch.py`, `qc_rejected_epochs_lib.py`)

Manual quality control of the epochs that `7_preprocessing_voila` flagged: inspect each rejected epoch (and, on request, the kept ones), override the keep/reject decision, and save it as two **decision tables** (`{file_id}_epoch_decision.tsv`, `{file_id}_channel_decision.tsv`, *Cross-cutting → Feature tools read tool 7's epochs + a decision*): no epoch is copied, tool 9 joins them to tool 7's `.fif`. The channels tool 7 kept as bad are dropped from the analysis at load (`load_participant` → `P['bad_channels']`) and recorded as dropped (`tool7_deselected`). Reads one participant's tool-7 outputs (`{file_id}_all-epo.fif` + optional `{file_id}_preprocessing_params.json`, and the optional `{file_id}_context-epo.fif` context companion): **the raw EDF is never reloaded** (the EOG/EMG/ECG context traces come from tool 7's companion `.fif`, not the raw). The analysis channel set is exactly what the `.fif` holds (EEG-only in practice). Tool-7 outputs are never modified. The Voila app is the only interactive delivery. The `.py` batch twin produces the Section-2 report over a whole database. **High-density montages (32–64 channels) are supported throughout**: see *Cross-cutting → High-density montage support* for the constants, the measured motivation and the byte-identity guarantee below the channel threshold.

**Shared library (`qc_rejected_epochs_lib.py`)**: the analysis + plotting used by both the notebook and the batch live in one module (imported by both) to avoid drift, `METHOD_ORDER`, the **rejection-method colour palette** (single source, see *Cross-cutting*), `DISPLAY_SCALE_UV`, the custom-stage helpers, the Welch-PSD config and the specparam 1/f fit are copied from tool 7 and kept in sync. The **per-epoch flags are authoritative from `epochs.metadata`**, but the **decision** built on them is recomposed from the user's method/stage/event-type selection (`recompute_reject`, see below) rather than read from the stored `reject_flag`. The **per-channel attribution** shown here (which channel drove a flag, margins to threshold) is **recomputed** from the signal with the same formulas + the persisted thresholds (fallback: tool-7 defaults when no params JSON is present). The notebook-only helpers (`recompute_reject`, `plot_psd_overlays_grid`, `plot_epoch_montage`, `plot_epoch_detail`, `load_event_onsets`, `build_manual_decision_row`, `manual_decision_html`) take **optional** parameters with backward-compatible defaults, so the batch twin keeps calling them unchanged. Tool 7 now *does* persist the per-(epoch, channel) boolean masks (`{file_id}_epoch_channel_rejection.tsv`), but tool 8 still recomputes because it needs the **continuous metric values** (p-p, gradient, 1/f MAE/R²) for its plots, not just the booleans: a future refactor could let it read the booleans from that TSV for the attribution while still recomputing the values (see task plan §8.3).

**Section 1: Load + selection** (2026-11-04): the **Study folder** (`fc_data`, holds `derivatives/` + `reports_preproc/`) and the *Inputs found* list: the **Preprocessed-epochs folder** (`fc_raw`, the tool-7 `*_all-epo.fif`, found by `study_files_lib.epoch_folders`: the `derivatives/preproc_epo*` of the study and of the output folder tool 7 noted) and the **Reports folder** (`fc_reports`, paired by name, `preproc_epo_v2` → `reports_preproc_v2`, **optional** here, used only for the per-channel flags, see below). Several runs: a menu (`run_menu`) with their number of participants; *Choose another…* for a run elsewhere. One epochs folder at a time (instead of one derivatives root scanned recursively) keeps renamed/versioned tool-7 runs apart on the participant dropdown. Without a study folder the pickers still work by hand (the tests). `find_participants(raw_root)` fills the dropdown. The params JSON + custom stages are read from the fif's folder / the study folder. **Output derivation** (data vs reports split, precomputed at load): decision tables → `raw_root.parent/rejection_manual/<subtree>/` (beside the raw folder), reports → `<data_root>/reports_rejection_manual/<subtree>/` (beside `reports_preproc/`), where `<subtree>` is the participant path relative to the raw folder and `data_root` is the selected Study folder or, if unset, derived by finding the `derivatives/` ancestor of the raw folder (its parent). Two additions on top of the pickers:
- **"Already processed" badge**: the scan counts, and the participant dropdown annotates, the files already reviewed manually: "done" = **both** the `rejection_manual/` `_epoch_decision.tsv` **and** a review record (`_epoch_rejection_reviewed.tsv` or `_manualreject_decision.tsv`) on disk, the same data-and-report gate as the toolkit's skip convention. Purely **informative**: it never blocks reloading or re-saving (tool 8 is interactive and handles one participant at a time, re-saving overwrites, which the load summary states explicitly).
- **Tool 7 run again with other settings** (2026-11-06, *Cross-cutting → Skip + cumulative-merge*): under the badge, a warning when the `preproc_fingerprint` of the decision record differs from the sidecar's (`SF.recorded_preproc_fingerprint`, `SF.preproc_fingerprint`). It **only warns**: a manual review is never made again in the user's place, and a record without a fingerprint is never out of date. Saving a review refreshes the badge.
- **Sections 2–4 are cleared on every participant load and every "Apply selection"** (`_reset_sections`, fed by one `_RESET_HOOKS[<section>]` entry per section, keyed so a re-run Jupyter cell replaces its entry): the report output, the navigator (list, slider, labels, `Show` back to `flagged`, filters, a pending Apply-to-all confirmation) and the review output, each with a `Participant X loaded: click "…"` line. Before this, a navigator list built for the previous participant survived until "Start navigator" was clicked again, so a Keep/Reject toggle in between acted on the **wrong epochs** of the new participant. **Unsaved-changes guard** (`_unsaved_guard`): manual Keep/Reject changes live in memory until Section 4 saves them (`S['dirty']`, cleared once the decision record is written), so a Load or Apply that would discard them first only prints `⚠ Unsaved manual changes on X (n epoch(s) changed…)` and a second click goes ahead. Annotations are written immediately and never count as unsaved.
- **Selection = what counts as "rejected"** (the manual analogue of 8bis's Section 2): checkbox rows for **stages to review** (AASM + custom, all ticked: the review **focus**, not a part of the decision, see below) and **flagging methods** (`METHOD_ORDER`, all ticked, methods absent from the `.fif` are disabled at load), plus (revealed by the `event` method checkbox, per the *checkbox-revealed widgets* rule) one checkbox per **canonical event type**, populated at load from the `.fif`'s `evt_<type>` metadata columns (all ticked). See *Rejection redefinition* below.
- **Optional reports folder** (`fc_reports`, paired with the epochs folder): the **only** thing tool 8 reads from `reports_preproc/`, `{file_id}_epoch_channel_rejection.tsv`, located by `rglob` **within that folder only** (so versioned tool-7 runs never mix). It gives the **exact** per-(epoch, channel) flags including the per-channel 1/f ones, which tool 8 would otherwise have to refit (~8 min on a 32-channel night). Absent → automatic fallback to `recompute_channel_flags` (time-domain only) with a visible ⚠ in the badness line. This narrows the former "tool 8 never reads `reports_preproc/`" invariant, exactly as anticipated above.
- **Channel triage** (`box_triage`, matters on a high-density montage, see *Cross-cutting → High-density montage support* for the measured motivation): a **guided two-question block**, tool 7 judged no whole epoch, it flagged **(epoch × channel) pairs**, so the UI asks *(1) which electrodes do I keep?* then *(2) how many of the kept ones must be flagged to throw the epoch away?*, in that order (a dropped electrode no longer counts in (2)), each with a worked example and the "when to use it" that a non-expert needs (a sparse PSG montage keeps everything and rejects epochs, a dense one drops the electrode rather than half the night) (a **single threshold field** `Drop channels flagged in more than (%) of the epochs`) **default 0 = keep every channel**, so the decision out of the box is exactly tool 7's, which **auto-applies** (on every value change and at every participant load, since an `observe` handler only fires on a change) to the **per-channel checkboxes**, each labelled with its badness (`CPz: 59 %`) and still correctable by hand: 8bis's channel-first rule applied as a *suggestion*, tool 8 never drops a channel on its own, and re-editing the threshold re-applies the rule and discards the manual corrections. Then a **flag-source line** (`reports TSV` vs the time-domain fallback + its ⚠) and an **epoch-rule dropdown** (`any flagged channel` (classic) / `> P % of the kept channels`, value field `P (%)`) whose value box follows the *checkbox-revealed widgets* rule. When a channel exceeds 20 % (8bis's value) the load log names it and points at the field. An unticked channel no longer flags any epoch **and is recorded as dropped in the saved channel decision** (`unticked in tool 8`; tool 9 still computes it, flagged `channel_dropped`). The channel layer is engaged **only when the user actually uses it** (a channel dropped, or a rule ≠ `any`). Otherwise `pair_flags` is not passed to `recompute_reject` at all, so the decision is exactly tool 7's stored flags, which matters because the recomputed fallback depends on thresholds that differ from the tool-7 run when no params JSON is present. Unticking **every** channel is refused at save time with a message (the same edge case as 8bis's channel-first step on a sparse montage, where a 20 % threshold can exceed every channel). Provenance: `dropped_channels` / `epoch_rule` / `epoch_rule_value` / `channel_flags_source` are **additive** columns of `_manualreject_decision.tsv` (constant on the classic path) plus `manual_dropped_channels` / `manual_epoch_rule` in the `.fif` metadata.

**Rejection redefinition (`recompute_reject`, the core of Sections 2–4)**: instead of consuming tool 7's stored `reject_flag`, tool 8 **recomposes** the rejected set from the ticked selection, `base_reject[e] = ⋁ selected flag_<method>[e]` on **every** epoch, and the review focus `focus[e] = stage[e] ∈ stages_sel` (notebook state `S['focus']`), where the `event` method contributes the **OR of the ticked `evt_<type>` columns** (falling back to `flag_event` on pre-feature data). It also returns a recomputed `reject_method` (`'multiple'` when ≥2 selected methods hit). With every present method and event type ticked this reproduces tool 7's `reject_flag` **exactly**, whatever the ticked stages (verified on a real 911-epoch file: 260 = 260), so the default run is unchanged. Unticking lets the user drop a method after reading the tool-7 reports. A **"Apply selection"** button recomputes it after load (event types are only known once the `.fif` is read). It resets the manual overrides **only when the decision inputs changed** (methods, event types, dropped channels, epoch rule: `_decision_key()`); a change of the stages alone only moves the focus and **keeps the overrides, even unsaved ones** (no unsaved-changes guard, `S['dirty']` preserved), otherwise widening the focus to W after reviewing N2/N3 would silently discard the N2/N3 review. **Load and Apply print the very same block** (`_print_decision`), the rejected share alone on its emphasised line (`==> REJECTED 582 / 941 epochs (all stages) = 61.8 %`), then the same share in the review focus (`in the review focus (N2, N3): …`), methods / events / channels + epoch rule, because the two used to be a multi-line dump versus one long sentence, which made a re-decision impossible to compare with the previous one. The load block keeps the file facts (epoch count and length, channels, sfreq, methods and event types **present in the file**, companions, numbering, thresholds) above it, and "Apply" prints a **blank line first** since that output area is never cleared between runs. **The decision covers every epoch** (since 2026-10-05; before, the unticked stages were saved `in_scope = False` and a review done for an N2/N3 study had to be redone for a REM one): the focus stages are what the navigator walks and the Section-2 report shows, a flagged epoch of a stage outside the focus (never reviewed) keeps the automatic decision (rejected), and the saved tables carry `in_scope = True` everywhere. The focus is also the **reference of the channel badness** (`channel_badness(..., focus)`, like 8bis's reference stages: wake movement artefacts would otherwise suggest dropping a channel that is clean in sleep) and it **gates the expensive work**: the 1/f fit runs only on focus epochs (`compute_epoch_metrics(..., fit_mask=focus)`) and is **skipped entirely** when neither `1f_r2` nor `1f_error` is selected (`do_1f=False`).

**Section 2: Global per-stage report**: a **channels × epochs flagging heatmap + per-channel badness bar** (`plot_channel_flag_heatmap`, prepended when per-channel flags are available, see *Cross-cutting → High-density montage support*, it is what makes "`CPz` is bad on 59 % of the night, from epoch ~430 on" visible before reviewing a single epoch). The two report buttons sit on one row, *Build, show & save HTML* **or** *Save HTML only (no inline)* (same steps, only the inline display differs), with one **report bar** right under them (`prog_report`, its numbered step beside it in `lbl_report_step`) over the whole section, in shares after the costs (`BAR_PSD` / `BAR_METRICS` / `BAR_FIGS` / `BAR_HTML` = 100 / 100 / 10 / 10): Welch PSDs + smoothing (the slow part: `compute_psds(..., progress=)` smooths by blocks of `PSD_SMOOTH_BLOCK` = 100 epochs, the same numbers as one pass), epoch metrics + 1/f fit, figures, HTML. The badness bar's axis always spans **0-100 %** (2026-11-02: a badness is read against the whole night, not against the other channels), and the channel-drop field of Section 1 (`ft_drop_pct`, when > 0) is drawn as a dashed line (`drop_pct=` of `plot_channel_flag_heatmap` / `build_participant_report_figs`; `None` in the batch script). Then **PSD overlays for all stages in ONE 2-column grid figure** (`plot_psd_overlays_grid`, one axis per in-scope stage, shorter notebook *and* report than one figure per stage) where the **clean median + IQR band are drawn in the foreground** and both the individual clean traces (kept on purpose) and the method-coloured rejected traces sit attenuated behind. **Metric distributions** (p-p, gradient, 1/f MAE, 1/f R², clean vs rejected, threshold lines) with each **rejected point coloured by the method that flagged it** inside the red box. And a **stage × method rejection table** whose "Any"/"All" columns follow the **recomputed** decision and whose total is taken over the in-scope stages only. The thresholds are **tool 7's** (params JSON, or tool-7 defaults) and are **read-only** unless `Override thresholds (advanced)` is ticked: they drive the reference lines, the Section-3 per-channel attribution and (when no reports folder is selected) the per-channel flags recomputed from the signal, which *do* feed the decision as soon as the channel layer is engaged. Hence a provenance line, an amber ⚠ as soon as a value drifts away from the tool-7 run, and a `Reset to tool-7 values` button. The **p-p vs gradient scatter was removed** from the per-participant report (the metric distributions already show both metrics with their thresholds, and it never drove a decision). It survives **pooled over the database** in `8_reject_manually_batch.py`. The flagging heatmap's title now sits **above the hypnogram strip**: on the matrix axis it was drawn in the inter-axis gap, over the hypnogram. **"Build, show & save HTML"** renders inline **and** writes `{file_id}_qc2b_report.html` in the same click (the figures are rendered with `show_fig(fig, close=False)` so they survive into the `mne.Report`): previously showing and saving were two clicks, the second recomputing everything and dropping the inline output. A **"Save HTML only (no inline)"** button is kept for a light run. Both buttons share `_ensure_metrics` / `_build_figs` so the growing argument list is written once. A **`1/f fit:` row** carries the two cost levers (see *Cross-cutting*): **`Subsample 1/f epochs`** (ticked by default) + its revealed **`max`** field, set at load to `N_1F_SUBSAMPLE_HD` (250) **above** the channel threshold and **0 = every epoch below it, so the sparse EDF report is unchanged**, and **`Parallel fit`** (joblib, exact).

**Epoch identity (index, scoring number, clock time)**: the navigator names each epoch `Epoch 123 (#124),
01:01:30, 23:23:54`. Tool 7 epochs the recording with `make_fixed_length_epochs` **from t = 0 of the file,
no crop** (the hypnogram is only trimmed at the *end* of the night), and Compumedics/Profusion numbers
epochs **from 1 at that same origin**, so the scoring-software number is simply `index + 1`. That `+1` is an
editable field (`ft_epoch_offset`, default 1) because a recording re-exported from a longer study (or a
setup numbering from elsewhere) breaks it. The load log states the convention in force
(`epoch numbering: index 0 = #1 = 00:00:00 = 22:22:24`) so a mismatch is caught before half a night is
reviewed. The wall-clock time comes from `epochs.info['meas_date']`, carried into the `.fif` by MNE from the
EDF/Curry header: **no raw reload**, and an absent `meas_date` simply blanks the clock. Sub-30 s epoch
lengths number the **scored** epoch and suffix the sub-epoch (`#124.2`). `epoch_labels(ei, epoch_len_s,
meas_date, offset) -> (number, elapsed, clock)` lives in the shared lib; **`epoch_idx` itself stays the
0-based MNE index everywhere** (it is the join key with tools 7/8bis/9), the number is display + additive
columns (`epoch_number`, `onset_s`, `clock_time` in the reviewed TSV, `epoch_number_offset` in the decision
record). **Clock row under the montage** (2026-10-12, user request): `plot_epoch_montage(..., clock_start=)`
draws a discreet second row under the seconds axis, the clock time `HH:MM:SS` (seconds included: two epoch
boundaries 30 s apart would otherwise show the same minute) at the epoch boundaries of the window, 7-pt grey,
`Time (s)` moved one line lower, so the reviewer reads where the window sits in the night without looking up.
Tool 8 and tool 0's explorer pass `P['meas_date']`; `clock_start=None` (default) keeps the
classic figure, and a failure to draw it never costs the montage. Display only: no output file changes (the
montage is in no report).

**Review tracking ("changed" vs "merely seen"**: an override marked a *changed* decision, but nothing
distinguished an epoch **confirmed** after inspection from one **never opened**) the two are very different
QC statements. `S['visited']` collects the epochs the navigator actually drew, and three displays carry it:
a **status banner** above the montage (solid green/red + `KEEP: CHANGED from reject` when the reviewer
changed it, a discreet border + `unchanged` otherwise, `• first view` on the first display), a
**`reviewed n/N` counter + pure-HTML/CSS strip** under the slider (one cell per epoch of the current filter:
colour = decision, pale = not yet seen, black cap = changed, outline = current position: HTML, not
matplotlib, so navigating stays instant), and the **Section-4 review strip**, where unreviewed in-scope
epochs are washed out + hatched (`plot_review_strip(..., visited=)`, `None` ⇒ figure byte-identical).
Persisted as an additive `seen` column in `{file_id}_epoch_rejection_reviewed.tsv` and `n_seen`/`pct_seen`
in the decision record (counted over the **review set** = focus ∧ flagged, the only denominator that can
reach 100 %). At load the `seen` column of a previous review is **read back** (guarded on the epoch count)
so an interrupted session resumes: decisions are *not* read back, they stay recomposed from the selection.

**Manual annotations**: a deliberately rudimentary dialog under the decision row, label dropdown +
optional offset in seconds inside the epoch + free-text comment + *Add*, then one line per annotation of the
current epoch with its delete button. The vocabulary is the union of the file's `evt_<type>` columns, the
canonical values of `config_param/event_remap.json` when reachable, and a fixed fallback
(`MANUAL_EVENT_LABELS`). `other` takes the event name from the comment field. Annotating **never** changes
the keep/reject decision and is allowed on any epoch (kept, rejected or out-of-scope). Each add/delete
writes `{file_id}_manual_events.tsv` **beside the recording** immediately (see *Cross-cutting → Event
sourcing → Manual annotations* for the file, its location rationale and tool 7's opt-in merge). The folder
is resolved from the Data-folder picker + the participant subtree (recognised by holding a file named after
the participant, so it is format-agnostic), falling back to the `.fif` folder with a ⚠ when the Study folder
was not selected. The annotations of the displayed window are drawn on the montage as **dashed** vertical
lines in `MANUAL_COLOR` (dark violet, outside the six method hues and the three context hues) with their own
legend entry, and `merge_onsets_for_display` drops the ones tool 7 already merged into `_event_onsets.tsv`
so a mark is never drawn twice. The count lands in the decision record (`n_manual_annotations`) and the
annotations are listed in `{file_id}_manualreject_report.html`.

**Section 3: Per-epoch navigator**: walks the recomputed rejected set through **two combinable dropdowns**, **Stage** and **Method**, the latter listing the non-event methods, then `event (any)` and **one entry per event type** (`event: hypopnea`, …). Per-event-type filtering is the enabler for the common workflow *"check a few hypopnea-flagged epochs, see the EEG is unaffected, keep them all"*: the **"Apply to all shown"** button sets the current Keep/Reject toggle on **every epoch of the active filter**, with a homogeneity hint beside it (`all keep` / `all reject` / `MIXED: n keep / m reject`) so the bulk action is taken knowingly. The header line shows the recomputed `reject_method` (resolving `multiple` to **the actual method names**) plus `events: <type(s)>` from the `evt_<type>` metadata columns. The **keep / reject** toggle still overrides one epoch at a time in both directions.
- **`Show` dropdown** (`dd_show`, before Stage): which epochs the navigator walks, built from the **automatic** decision (`base_reject`, never the final one, so the list does not shift while toggling), always **within the focus stages**. `flagged` (**default**: the classic list, outputs unchanged) = focus ∧ flagged. `kept` = focus ∧ not flagged: rejecting one is saved as **`manual_added`** (review-log `action = added`), the only UI path to it. `all` = every focus epoch. (The former `out of scope (view only)` mode, its grey banner and grey strip cells are gone: since the decision covers every epoch there is no out-of-scope epoch left; tick a stage and click Apply to review it.) The Method dropdown follows the mode: on `flagged`/`all` the selected methods (and event types) that flagged a focus epoch, on `kept` it lists `not counted: <method>` for the methods unticked in Section 1 that tool 7 still flagged on a kept epoch (`flag_<m>` metadata). A **`Contains event`** dropdown (every mode, default `(any)` = no filtering) keeps the epochs holding the **onset** of an event of that type, from `_event_onsets.tsv` (every mapped event, not only the flagging types) + the manual annotations. Outside `flagged`, **Apply to all shown** takes a confirming second click (`Confirm: set N epochs to reject/keep`, + Cancel; any re-render cancels it), since `all` + Reject would reject every focus epoch. What each output uses, stated in the Section-2 and Section-4 introductions: the Section-2 report = the **automatic** flags of the selection; Section 4, the saved decision tables and tool 9 = the **final** decision on **every** epoch. `n_seen` / `pct_seen` keep their denominator (focus ∧ flagged); the per-epoch `seen` column records kept epochs opened too.
- **Widget order** (one screen for montage + PSD + table while navigating): navigator row (`Start navigator`, Show / Stage / Method / Contains event) + help line, then `◀ Prev` / slider / `Next ▶` / `Epoch n° offset` with the position line and the `reviewed n/N` strip **right above the plots** (montage, then detail panel), then the **Decision** row (Keep / Reject / Apply to all shown) + the status banner **right under them** (the most visible control), then the annotation box, then a *Display settings* group (`± context` + `Show EOG/EMG context`, `Channels`, `Scale (µV/row)`), rarely touched during a review. The detail panel shows the figure and, beside it, the metric table of every channel in a box that scrolls (*High-density montage support*, 2026-11-13: the former `Table rows` field is gone). At load, the channel list says how many there are (`channels (62) = [...]`).
- **Montage** (± context): stacked traces with the current epoch shaded, each current-epoch trace coloured by its recomputed flagging method, the steepest-gradient jump boxed, and method-coloured channel labels. **Fixed clinical display scales per channel type** with a left-margin **scale bar** each (see *Cross-cutting → Fixed clinical display scales*, four editable `Scale (µV/row)` fields). **Scored-event onsets** are drawn as vertical lines labelled **horizontally under the top border**, read from the `{file_id}_event_onsets.tsv` companion (no raw reload). A **right-side legend** gives the colour code (methods present in this epoch + context types + event onset). The **"Show EOG/EMG context"** checkbox now defaults **ON** (no-op when the `{file_id}_context-epo.fif` companion is absent). A high-density control sits on its own row: a **`Channels:`** dropdown (`all` / `flagged only` / `flagged + neighbours` / `worst 16`, defaulting to `flagged only` above the channel threshold). Channels unticked in the Section-1 triage are removed from the montage too: a dropped channel is out of the decision, so it must not appear as flagging the epoch.
- **Detail panel** (one row): **PSD** (left) in **semilogy (the same units and scale as the Section-2 overlay**, so a non-expert reads both the same way) with the **median + IQR of the clean epochs of the current stage** drawn behind as a reference, the channels whose 1/f fit breaches a threshold drawn in their **method colour** with their **aperiodic fit dashed** (and their exponent in the legend) while unflagged channels stay grey and labelled once (*"this epoch, channels not flagged"*). There is deliberately **no "worst channel" emphasis** anymore: what matters is which channels actually breach a threshold. The **per-channel metric table** sits **right beside the PSD** (right), each value shown with its threshold and printed **red + bold when it breaches it**. The two topomaps take the remaining columns on a dense montage. The former **bottom row, mean band power (δ/θ/α/σ/β) + the 50 Hz / 40–47 Hz ratio, and the epoch spectrogram, is COMMENTED OUT** (with its channel selector in the navigator): neither drove the call on a single epoch, the band bars restating what the PSD above already shows and the spectrogram needing its own selector to say what the montage says faster. The code is kept verbatim in `plot_epoch_detail` behind a restore note (put back the 2-row gridspec, uncomment `ax_band`/`ax_spec` and blocks (c)/(d), and the selector row in the notebook). `spectro_ch_idx` stays in the signature, unused, so every caller keeps working. The figure is 13×3.3 in (18×3.3 with topomaps), height `DETAIL_FIG_HEIGHT_IN` in the lib (4.8 before 2026-10-05), low enough that the montage, the PSD and the table fit on one screen; the metric-table rows have a fixed height in points, so up to the 12-channel threshold the table still fits, and above it `Table rows` (default 8) keeps it short.

**Section 4: Manual override, save & decision report**: a review strip (hypnogram + final keep/reject for **every** epoch, overridden epochs marked; `plot_review_strip(in_scope=None)`, the parameter only greys something for callers that still pass a mask) and counts (every epoch, the review focus, kept / rejected / rescued / newly-rejected). **Save** follows the toolkit's **`derivatives/` (data) vs `reports_*` (reports) split**, both output folders are precomputed once at participant load (`S['out_folder']` / `S['reports_folder']`), and writes **data before reports**:
- These folders and the source of the exclusion button (`8_manual`) carry the suffix of the run under review (`_run()`,
  *Cross-cutting → Runs of tool 7*).
- **DATA** → **`derivatives/rejection_manual/<edf_subtree>/`** (sibling of tool 8bis's `rejection_auto/`, mirrors the tool-7 subtree, stripping a leading `preproc_epo/`): `{file_id}_epoch_decision.tsv` (every epoch: `in_scope` = always True, `rejected` = final decision, `reject_reason` = the recomputed method(s) / `manual_added` / `manual_rescued`, `manual_override`, `seen`) and `{file_id}_channel_decision.tsv` (every channel: `dropped` = unticked in the Section-1 triage (`unticked in tool 8`) or deselected in tool 7 (`tool7_deselected`), `badness_pct`). The former `clean_epo_manual/*_clean-epo.fif` is no longer written.
- **REPORTS** → **`reports_rejection_manual/<edf_subtree>/`** (beside `reports_preproc/`, sibling of 8bis's `reports_rejection_auto/`): `{file_id}_epoch_rejection_reviewed.tsv` (per-epoch metadata + the decision columns, `in_scope` always True, + the additive `review_focus` / `seen` / `epoch_number` / `onset_s` / `clock_time`), `{file_id}_qc2b_review_log.tsv` (one row per overridden epoch: `epoch_idx`, `stage`, `orig_reject`, `final_reject`, `action` ∈ rescued/added), the Section-2 `{file_id}_qc2b_report.html`, and (mirroring 8bis's decision record) **`{file_id}_manualreject_decision.tsv`** + **`{file_id}_manualreject_report.html`**.
- **Decision record** (`build_manual_decision_row`): one durable row per participant, `n_epochs`, `n_in_scope` / `n_out_of_scope` (kept for schema continuity: = `n_epochs` / 0), `n_rejected`, `n_kept`, `pct_rejected` (of **every** epoch), `n_flagged_by_selection` (every epoch), the additive focus counts `n_epochs_ref` / `n_rejected_ref` / `pct_rejected_ref` / `n_flagged_ref` (the review set), `n_overrides` / `n_rescued` / `n_added`, the additive `n_seen` / `pct_seen` / `n_manual_annotations` / `epoch_number_offset` (how thorough the review was and how it was numbered, 5 % rejected after opening every flagged epoch is not the same result as 5 % rejected without opening one), `stages_used` (= the focus stages) / `methods_used` / `event_types_used`, channels, sfreq, `epoch_length_s`, the thresholds used, `reviewed_at`, the additive `preproc_fingerprint` (the settings of the tool 7 run it was reviewed from), plus `n_<stage>` / `n_rejected_<stage>` for the selected stages then every other stage present. Written **before** the report, exactly like 8bis's `_autoreject_decision.tsv`, and it is what the "already processed" badge looks for.
- **Decision report** (`manual_decision_html`): the headline counts + parameters used, the stage × method table computed on the **final** decision, and the review strip.
- **Global summary**: `global_manualreject_summary.tsv` at the root of `reports_rejection_manual/`, **rebuilt at every save by globbing the per-file `_manualreject_decision.tsv` on disk** (interruption-safe, never from an in-memory list, same convention as 8bis), with a compact table echoed in the notebook.

Override granularity is **whole-epoch** (only 3–4 EEG channels, and the epoch decision is per epoch anyway).

**Participant exclusion** (Section 1): a badge reads the registry (`EXCLUDED participant: reason` or `not excluded`) and an **`Exclude this participant`** button + reason writes the registry's `8_manual` row (it turns into **`Remove my exclusion`**, which deletes it). A night found unusable during the review is excluded there; it stays reviewable and saveable, and `global_manualreject_summary.tsv` gains `participant_excluded` / `participant_exclude_reason`.

**Batch twin (`8_reject_manually_batch.py`)**: `python 8_reject_manually_batch.py <derivatives_root> [--no-1f] [--limit N] [--out DIR]`. Runs Section 2 for every participant (writing each `{file_id}_qc2b_report.html`) plus a **database-level aggregate** (rejection rate per participant, rejection rate by stage across participants, pooled metric distributions + scatter) in `qc2b_database_report.html`, alongside `qc2b_database_rejection_summary.tsv` (one row per `file_id × stage`: `n_total`, `n_rejected`, per-method counts, `pct_rejected`). `--no-1f` skips the slow 1/f fitting. The batch is report-only (no `.fif`/override written). Outputs default to `<derivatives_root>/qc2b_reports/`.

**Naming scheme (the three post-flagging tools)**: `7_preprocessing` (**flagging** only, no rejection) →
`8_reject_manually` (**manual** rejection, this section) → `8bis_reject_automatically` (**automatic**
rejection by thresholds, next section). Tools 8 and 8bis are **alternative** decisions on the same tool-7
epochs, written as decision tables to sibling folders (`rejection_manual/` vs `rejection_auto/`) so both can
coexist; tool 9 is pointed at one of them.

### 8bis. Automatic epoch rejection: channel-first then epoch (`8bis_reject_automatically_voila.ipynb`)

Automatically cleans the epochs `7_preprocessing` flagged, with a **channel-first then epoch** decision (as in
PREP / FASTER, cited in the page's references): a globally-bad channel is **dropped before** the epoch vote, so it
no longer condemns every epoch it appears in. Section 2 says in grey that the 20 % defaults are to be adapted to
the dataset's quality. Voila-only (no batch twin: the run loop already processes the whole database). It is a
pure **decision + write** tool: it reads tool-7 outputs **read-only** and never modifies them.

**Few reference epochs (2026-11-12, `tools/plan_brainvision.md` decision 13)**: the scan counts each participant's epochs
in N2 / N3 / R (its `_epoch_channel_rejection.tsv`, one row per epoch). When the median participant has fewer than
`MIN_REFERENCE_EPOCHS` (30), as in naps, every stage is pre-ticked as a reference stage
(`default_reference_stages(ordered, n_reference_epochs)`), and an amber line of the scan says why: channel badness judged on
4 or 10 epochs would be unstable. The choice stays editable; a night study keeps N2 / N3 / R (the median rule, so one
short night does not change the study's default).

**Shared library (`tools/autoreject_lib.py`, tool-0 redesign phase 6)**: the decision rule, its tables and figures
live in the library, **moved verbatim** from the notebook's shared-function cell and shared with tool 0's step 7
(same code, same decision): `AASM_STAGES`, `DEFAULT_CHANNEL_REJECT_PCT` / `DEFAULT_EPOCH_REJECT_PCT`,
`read_event_counts`, `build_pair_matrix`, `auto_reject_decision`, `stages_in_order`, `decision_summary_row`,
`read_tool7_bad_channels`, `build_epoch_decision`, `build_channel_decision`, `wrap_scroll`, `per_stage_table_html`,
`decision_overview_html`, `plot_decision_heatmap`. Two readers are split so tool 0 can pass tables already in memory
(its step 6's): `build_pair_matrix(tsv_path, …)` reads the files then calls **`pair_matrix_from_tables(df, …,
event_flags)`** (the event-flags file is read only when the event method is selected, as before), and
`read_event_counts(path)` calls **`event_counts_from_table(d)`**. A few lines of the Scan and Run cells became
functions: `ordered_stages` (AASM order then custom), `default_reference_stages` (N2 / N3 / R, else all),
`event_exclusion_reason` (the per-type count threshold), `registry_reason` (the `8bis_auto` reason: event
exclusion, else all channels dropped, else all reference-stage epochs rejected). The notebook keeps the UI, the
run loop, the writes, `DECISION_DIRNAME`, `registry_folder` and the global summary. Proven output-neutral by
`tests/refactor_check.py` on the whole chain. Edit the library, never a copy.

**Inputs (Section 1 finds two folders from the study folder, then a `Scan` button)** (deliberately *not* one root
scanned recursively, tool 7 is often re-run with different parameters (*New version*) and its outputs kept side
by side, e.g. `preproc_epo`, `preproc_epo_v2`, `reports_preproc_v2`, a recursive `rglob` on `derivatives/`
would mix every version, duplicating `file_id`s):
- **Study folder** (`fc_data`, first picker, holds `derivatives/` + `reports_preproc/` as in tool 7): the tool finds
  tool 7's run in it and lists it under *Inputs found* (`study_files_lib.epoch_folders`, the `derivatives/preproc_epo*`
  of the study and of the output folder tool 7 noted). Several runs: a menu (`run_menu`) with their number of
  participants, the most recent pre-chosen. Without a study folder the two pickers still work by hand (the tests).
- **Preprocessed-epochs folder** (`fc_raw`): holds the tool-7 `{file_id}_all-epo.fif` (e.g. `derivatives/preproc_epo`).
  Participants are `qc_rejected_epochs_lib.find_participants(raw_root)` and each participant's subtree is
  `fif.parent.relative_to(raw_root)`.
- **Reports folder** (`fc_reports`, paired by name with the epochs folder, `paired_reports_folder`: `preproc_epo_v2` →
  `reports_preproc_v2`, never another run's; required, the scan refuses without it): holds
  `{file_id}_epoch_channel_rejection.tsv` (e.g. `reports_preproc`). Each TSV is located by `reports_root.rglob(...)` **within this folder only**
  (cached at scan time as `S['tsv_by_fid']`, reused by the run). The optional tool-7 event sidecars
  (`{file_id}_event_epoch_flags.tsv`, `{file_id}_event_counts.tsv`) are also located here and cached
  (`S['flags_by_fid']` / `S['counts_by_fid']`).
- **Scan** lists the participants, warns (orange) when some have no matching TSV in the reports folder
  (version mismatch), and **derives the stage set from the TSVs' `stage` column** (self-sufficient, AASM +
  any custom stage: no `custom_stages.json` needed), populating one checkbox per stage. It also populates
  the **flagging-method checkboxes** (from the `flag_<method>` columns present, union across files) and the
  **event-type rows** (from the sidecars' `evt_<type>` columns + `_event_counts.tsv`).

**Section 2: methods, thresholds & stages** (populated at Scan), besides the two threshold fields and the
stage checkboxes, one **checkbox per flagging method** (`amplitude/gradient/flat/1f_r2/1f_error/event`, all
ON by default = the previous `reject_any` behaviour) lets the user drop a method after reviewing the tool-7
reports. Ticking the **`event`** master reveals nested **event-type rows** (checkbox-revealed-widgets rule:
initial `display` derived from the checkbox value): one row per canonical type = `[✓] <type>` + an
`exclude if > N events` **IntText** + a `mean X (median Y) events/file, n=…` hint (aggregated at Scan from
the `_event_counts.tsv` counts across files that have the type: guides the threshold). Sub-select which
types may reject an epoch and set a per-type threshold to **exclude the whole participant** (0 = off).
Layout: the two threshold fields (`Channel reject > (%)` / `Epoch reject > (%)`) **open the section** (the
flagging-methods and event-types explanations live in the widget labels *below* them, not in the markdown
cell above) and the three group headers (*Flagging methods*, *Event types*, *Reference stages*) share
one type size (`Event types` used to be wrapped in `<small>`).
**The epoch threshold said in channels (2026-12-15, `tools/plan_reference_electrode.md`)**: under the two fields,
`html_ep_channels` (refreshed at Scan and when `ft_ep_pct` changes, empty before the Scan) gives
`autoreject_lib.epoch_threshold_text` for the numbers of tool 7's good channels of the participants scanned
(`S['channel_counts']`, the `channel` column of each TSV; more than four different numbers: the smallest and the largest):
`Said in channels: an epoch is rejected as soon as this many of its good channels are flagged: 1 of 2, 1 of 3. A dropped
channel (by the channel rule, or unticked in tool 7) is not counted.` (`channels_to_reject_epoch`: the smallest k with k / n
over the threshold, the rule of `auto_reject_decision`). On a PSG of 3 channels, 20 % = one flagged channel, the *any* rule of
tool 7's `reject_flag`. Defaults unchanged: a more tolerant threshold on small montages needs the pairs left out channel by
channel first (*Planned modules → Tool 9: an (epoch, channel) pair left out of that channel only*).
- **Output root** = `raw_root.parent / rejection_auto/`, i.e. the decision tables are written **beside the
  chosen preprocessed-epochs folder** (so it lands next to `preproc_epo/` under `derivatives/`, and versioned raw folders
  keep their outputs separate). No `resolve_tool6_roots` / `preproc_epo`-stripping is needed anymore: the subtree
  is relative to the explicitly-chosen raw folder.

**Decision** (`auto_reject_decision`, both thresholds editable, defaults **20 %** via
`DEFAULT_CHANNEL_REJECT_PCT` / `DEFAULT_EPOCH_REJECT_PCT`). The stage checkboxes (default N2/N3/R, column
`stages_of_interest` kept under that name so older summaries still concatenate) are the **reference
stages**: they judge the channels and the participant exclusion, the decision itself covers **every** epoch
(since 2026-10-05; before, the other stages were written `in_scope = False`):
1. **Channel-first**: `badness[c] = fraction of reference-stage epochs where (e, c) is flagged`. A channel
   with `badness > channel_pct` is **dropped**. Judged on the reference stages so that wake movement / EMG
   artefacts do not drop a channel that is clean in sleep.
2. **Epoch**: among the **remaining good** channels, **any** epoch (every stage) with
   `fraction of good channels flagged > epoch_pct` is **rejected**. On the reference stages the result is
   exactly the former one.

No interpolation: bad channels are dropped (interpolation needs an electrode montage tool 7 does not set,
deferred). The (epoch × channel) matrix fed to `auto_reject_decision` is **recomposed by
`build_pair_matrix(methods, event_master, event_types, event_flags_path)`** from the ticked methods rather
than read straight from `reject_any`: it ORs the selected `flag_<method>` columns, and for the `event`
method ORs the ticked `evt_<type>` columns of `{file_id}_event_epoch_flags.tsv` (epoch-level, broadcast
across channels like `flag_event`). With all methods + all event types on, the union equals the stored
`reject_any`, so the **default run is byte-identical** to the previous tool. If the event sidecar is absent
(pre-feature data), it **falls back** to the OR'd `flag_event` (all event types, no sub-selection) + a warning.

**Per-event participant exclusion** (before the write): for each ticked event type with a positive
threshold, `read_event_counts()` reads `{file_id}_event_counts.tsv`. If the file's raw `n_events` for that
type **exceeds** the threshold the **whole participant is excluded**: its tables + a decision row + report
marked `excluded=True` with the reason (e.g. `312 arousal events > 200`), counted in a new `excluded` tally,
and an `8bis_auto` row in the exclusion registry. So are a participant whose **every channel** is dropped
(`all channels dropped`) and one whose **every reference-stage epoch** is rejected (`all reference-stage epochs rejected`).
Each run replaces the participant's `8bis_auto` rows, so a re-run with other thresholds lifts an exclusion
that no longer holds. The participants are chosen with the shared **participant selector** (all or a subset;
done = `_epoch_decision.tsv` + `_autoreject_decision.tsv`), `cb_skip` being its tick. Tool-7 bad channels
(read from the sidecar's `bad_channels`) are dropped up front (`tool7_deselected`).

**Provenance**: the decision TSV / global summary gain `methods_used`, `event_types_used`, `excluded`,
`exclude_reason`.

**Edge cases**: none of the reference stages present (badness undefined), no method ticked → added to
`failed`, nothing written. **All channels** dropped or **all reference-stage epochs** rejected → tables + row + report written (100 % in the
summary) and the participant is excluded in the registry (above). (On sparse 3-channel montages with high
flagging the 20 % channel threshold can drop every channel: expected, the thresholds are editable.)

**Outputs, the toolkit's `derivatives/` (data) vs `reports_*` (reports) split** (`<subtree>` = the
participant path relative to the chosen raw folder; these folders and the source `8bis_auto` of the registry carry the
suffix of the run, *Cross-cutting → Runs of tool 7*):
- **DATA**: `<raw_root.parent>/rejection_auto/<subtree>/`: `{file_id}_epoch_decision.tsv` (every epoch:
  `in_scope` = always True, `rejected`, `reject_reason` = `k/n good channels flagged`) and
  `{file_id}_channel_decision.tsv` (every channel incl. the tool-7 bads: `dropped`, `drop_reason`,
  `badness_pct`), written **before** the report. When `raw_root == derivatives/preproc_epo` they land in
  `derivatives/rejection_auto/` (a sibling of tool 7's `preproc_epo/` and tool 8's `rejection_manual/`). **No
  epoch is copied** (the former `clean_epo_auto/*_clean-epo.fif` is gone, so tool 8bis no longer reads the
  `.fif` at all): the thresholds / stages / methods provenance lives in `_autoreject_decision.tsv`.
- **REPORTS**: `<reports_root.parent>/reports_rejection_auto/<subtree>/`: `reports_rejection_auto/` beside
  the chosen reports folder (i.e. next to `reports_preproc/`). Per participant:
  - `{file_id}_autoreject_decision.tsv`: one-row durable record **and** the global-summary row source
    (thresholds, stages, `methods_used`, `event_types_used`, `event_thresholds`, `preproc_fingerprint`, `excluded`, `exclude_reason`,
    `rejected_channels`, per-channel `channel_badness_pct` (over the reference stages), `n_epochs` /
    `n_epochs_rejected` / `n_epochs_kept` / `pct_epochs_rejected` over **every** epoch (over the reference
    stages before 2026-10-05), the additive `n_epochs_ref` / `n_epochs_rejected_ref` /
    `pct_epochs_rejected_ref` (the former values) and `n_<stage>` / `n_rejected_<stage>` for every stage
    present, reference stages first). Written **before** the report.
  - `{file_id}_autoreject_report.html`, an `mne.Report`: a channels × epochs flagged-pair heatmap (dropped
    channels' flagged cells greyed + a red bold label, a rejected-epoch strip, a hypnogram strip, the matrix
    height scales with the channel count while the two strips keep a fixed height; the rejected-epoch
    strip covers every epoch) + the per-stage table (every stage present, reference stages marked).

**Global** (at the `reports_rejection_auto/` root): `global_autoreject_summary.tsv` (full schema, **rebuilt
each run by globbing the per-file `_autoreject_decision.tsv` from disk**: interruption-safe), an end-of-run
**compact summary table** shown in the notebook (`file_id`, `n_channels`, `n_channels_rejected` and
`n_epochs_rejected` each with the % in parentheses, `n_epochs`, `% rejected (reference stages)`, plus an
`excluded` column with the reason when any participant is excluded in the registry, whatever the source) +
a `% reference-stage epochs rejected per participant` bar (comparable across participants whatever their
amount of wake; older records fall back to `pct_epochs_rejected`; excluded participants left out, counted in
the title) and the **full** table (+
`participant_excluded` / `participant_exclude_reason`) in `autoreject_database_report.html`, and
`autoreject_failed.tsv`. The end-of-run line tallies `decided / all-rejected / excluded / skipped / failed`.
**Skip + cumulative-merge**: a participant is skipped when **both** its `_epoch_decision.tsv` (in
`rejection_auto/`) and its decision TSV (in `reports_rejection_auto/`) exist **and** that decision TSV was made
with the current settings (uncheck *Skip* to reprocess everyone). User report of 2026-11-02: a re-run with other
thresholds silently kept the old decisions. Since 2026-11-06 (*Cross-cutting → Skip + cumulative-merge*) a pass before the
loop computes the settings the run would record (`read_flags`, shared with the loop:
`autoreject_lib.DECISION_SETTINGS`: `channel_reject_pct`, `epoch_reject_pct`, `stages_of_interest`, `methods_used`,
`event_types_used`, `event_thresholds`, `preproc_fingerprint`), and `settings_differences(decision_tsv, settings)` gives the
rows of the box: the run stops before any decision and asks, like the other tools. The Scan says how many participants were
decided before tool 7 was run again with other settings. The additive **`event_thresholds`** column (`type:n+type:n`,
`event_thresholds_text`, empty when the `event` method is off) records the per-type exclusion thresholds; a record written
before it reads as empty there. A participant whose reports TSV is gone keeps its decision (nothing to compare, `ℹ️` line).
*Use the recorded settings* (`recorded_settings`, `put_back_recorded_settings`) puts back the two percentages, the
reference stages, the methods, the event types and their thresholds, and names the settings of tool 7, which belong to tool 7.

### 9. Spectral features: band power + aperiodic/periodic decomposition (`9_spectral_features_voila.ipynb`)

First tool of the **feature-extraction family** (10, 11 … will follow the same skeleton: folder pickers →
parameters → participant selection → run loop → per-file TSV/HTML → global Excel/TSV/HTML). Voila only for
now (no batch `.py`). **Its computation lives in `tools/spectral_lib.py`** (see *Shared library* below). Replaces the raw-EDF batch script
`9_SpectralPower_&_AperiodicFit_PSG.py`, now archived in `tools/old/`. Unlike its ancestor it **starts from
tool 7's epochs and the tool 8 / 8bis decision** and never re-does the preprocessing. It computes **every
epoch and every channel** (*Cross-cutting → Rejected-data policy*): the decision only says which epochs enter
the stage averages and which channels are flagged dropped, so a decision can be revisited without a new
computation (**Re-aggregate only**, Section 4).

**Shared library (`tools/spectral_lib.py`, tool-0 redesign phase 7)**: the setup constants (`AASM_STAGES`, stage
colours, `DEFAULT_BANDS`, `MEASURES`, `DEF_PSD` / `DEF_FIT` / `DEF_SMOOTH` / `DEF_MIN_EPOCHS`, `PARALLEL_MIN_FITS`,
`KNEE_DEGENERATE`, the optional-dependency probes `HAS_SPECPARAM` / `HAS_LOWESS` / `HAS_JOBLIB`), the whole former
computation cell (discovery, sidecar, PSD, smoothing, specparam fit, band measures, long tables, aggregation) and
plotting / report cell are **moved verbatim** and shared with tool 0's step 8 (same code, same features). Split so
tool 0 can pass tables in memory: `load_decision(p, …)` reads the decision files then calls
**`decision_from_tables(meta, ch_names, bads, source, epoch_table, channel_table)`**. Lifted from the run cell into
functions (logs through a `warn` callback, progress through a `progress` callback): `stage_order` (the stage
checkboxes' order), `prepare_epochs` (metadata + `epoch_idx`, bads cleared so the PSD keeps them), `fit_aperiodic`
(smoothed copy, `fit_spectra`, aperiodic model, degenerate-knee warning), `usable_bands` (bins inside the PSD range),
**`participant_tables`** (decision columns, stage / PSD / aperiodic aggregates, per-epoch tables, night thirds) and
**`participant_report_items`** (figures, parameters, coverage). The notebook keeps the UI, the scan, the run loop,
the writes (data before the report, `_spectral_stage.tsv` last), Re-aggregate only and the database outputs; its
two former computation / plotting cells are gone. Proven output-neutral by `tests/refactor_check.py` on the whole
chain. Edit the library, never a copy.

**Figures of a high-density cap (2026-11-12, `tools/plan_brainvision.md` phase 5)**: above `HD_CHANNEL_THRESHOLD` (12)
channels, every per-channel figure, of the participant and of the database, is a grid of 8 columns of small panels
(`_channel_grid` / `_finish_grid`, *Cross-cutting → High-density montage support*): at 62 channels the single row gave
32 pixels per channel, titles and axes overlapping. At 12 channels or fewer, one row as before. (Observed on the same
synthetic study: 15 min for 2 naps of 2 h at 62 channels; nothing changed for the run time.)

**Section 1: Study folder and scan** (2026-11-04): the **Study folder** (supplies `config_param/custom_stages.json` and
the exclusion registry) and the *Inputs found* list: the required **Preprocessed-epochs folder** (tool 7 `*_all-epo.fif`,
`fc_raw`, `study_files_lib.epoch_folders`, a menu with several runs), the **Decision folder** (`fc_decision`, the
`rejection_auto*` / `rejection_manual*` beside the epochs folder: a menu, `decision_menu`, **the most recent pre-chosen**
by the date of its latest `_epoch_decision.tsv`, the line saying which and why, and `none`, with which every epoch is
kept or only those tool 7 did not flag, `cb_exclude_flagged`, with an amber warning; without a study folder, nothing is
pre-chosen), an optional **Participant info** (`participants.tsv` / `.csv` / `.xlsx` at the root) joined on a chosen
column (`os.path.normcase` on both sides), and the custom stages, whose field sits in the *Advanced* box. `Scan` reads each `.fif` header + metadata **without loading the signal**, joins the decision
tables (`load_decision`), shows the participant table (epochs, **kept** epochs, channels, **dropped**
channels, sfreq, epoch length, stages with kept epochs, sidecar found or not, **excluded** + reason), the
**N / M already processed** count, the **channel-coverage table** (participants keeping each channel), and
warns about: a participant without a decision table in the chosen decision folder (it fails at Run), a missing tool-7 sidecar, mixed sampling rates or epoch lengths, a data/report
mismatch (interrupted run → reprocessed), and an output path within 15 characters of the **260-character
Windows limit**. The stage checkboxes list the stages that have kept epochs. See *Cross-cutting → Feature
tools read tool 7's epochs + a decision* for the decision tables, the sidecar lookup and the output layout.

**Section 2: Parameters** (all echoed in the report and in the workbook's `parameters` sheet),
- **PSD**: `welch` (default) or `multitaper`. `fmin` 0.5 / `fmax` 45 Hz (capped at Nyquist per file).
  Welch window 4 s (→ 0.25 Hz resolution), 50 % overlap, `hann` (window clipped to the epoch length when
  shorter). Multitaper `bandwidth` 2 Hz **with `normalization='full'`** (see the *PSD units and log guards*
  cross-cutting bullet: the MNE default is not a density). `average='mean'` is not exposed.
- **Aperiodic/periodic fit (specparam), per epoch × channel**, behind a master checkbox `cb_do_fit` (ON,
  unticking skips specparam entirely and disables the three 1/f-based measures): fit range **2–45 Hz**,
  independent of the PSD range (starting at 2 Hz keeps slow waves from dragging the slope: the dominant
  bias when fitting from 0.5 Hz in `fixed` mode), `aperiodic_mode` `fixed` (default) or `knee`,
  `peak_width_limits` **[0.5, 12]**, `min_peak_height` **0.1**, `max_n_peaks` 8, `peak_threshold` 2.0. The
  peak model deliberately follows **specparam's own defaults** rather than tool 7's wider settings
  (`[0.5, 20]` / `0.3`): a 20 Hz-wide "peak" absorbs part of the aperiodic slope, and a 0.3 height
  threshold discards small oscillations whose power then leaks into the fit. Measured effect of the
  change: **exponent and offset move by < 0.01**, ~1 more peak is modelled per spectrum, R² moves by
  ±0.01 either way (a wide peak used to flatter the fit).
  **This divergence from tool 7 is deliberate: do not "fix" it by aligning the two.** The two tools use
  specparam for different purposes: tool 9 wants a *faithful decomposition* of the aperiodic component,
  while tool 7 uses the fit quality as an *artefact detector* ("does this spectrum look like a normal EEG
  spectrum?"), where a more permissive peak model hugs artefacts and detects fewer of them. No sync
  constraint links them either: tool 7's three-copy constraint exists so tool 8 can **recompute** its flags
  (see §7), and tool 9 never feeds back into any rejection decision. Aligning tool 7 on these values was
  measured on the test data and would move **9–12 % of (epoch × channel) pairs** across the 1/f flagging
  threshold, in *opposite* directions per file (8_N1: 55.3 → 58.1 % of pairs flagged, 100: 60.4 → 50.2 %),
   and would require reprocessing every already-processed database. Quality bounds `R² ≥ 0.90` / `MAE ≤ 0.15` set
  `fit_ok`: poorly-fitted epochs are **kept** and counted, with an opt-in `cb_exclude_bad_fit` (OFF) to
  drop them from the aggregates only. The report explains, next to the `fit_ok` rate, **why some spectra
  fail even though tool 7 already rejected on a 1/f criterion** (tool 7 flags (epoch, channel) pairs while
  8/8bis decide per epoch, and the fit is recomputed here), and `fit_settings_diff()` names the 1/f
  settings that differ from the tool-7 run when its sidecar is available.
  **Smoothing** (median then LOWESS, tool 7's helpers) applies to the copy of the spectrum that feeds the
  fit **ONLY**: the band powers always use the raw PSD. Master checkbox + one checkbox per filter, so
  each can be used alone. Unticking both sets `enabled = False` so the report never claims a smoothing
  that did not run. `cb_parallel` (joblib, exact: verified bit-identical to the serial loop) is
  auto-skipped below `PARALLEL_MIN_FITS` (5000 fits), where worker start-up costs more than it saves.
  **No epoch subsampling** (unlike tool 8's QC distributions: a feature table with holes is unusable).
- **Bands**: editable rows (name, fmin, fmax) + *Add band*. Defaults `delta 0.5–4 / theta 4–8 /
  alpha 8–12 / sigma 12–16 / beta 16–30 / gamma 30–45`. Half-open `[fmin, fmax)`, so adjacent bands never
  share a bin and tiling bands give relative powers summing to 1. A band with < 2 bins inside the PSD
  range is skipped (warning). A partly covered band is kept with a warning that its power is not
  comparable to a fully covered one. *(γ 30–45 in sleep is exposed to muscle contamination in W and REM:
  interpret with care or untick it.)*
- **Measures** (checkbox + one-line description each): `power_mean_uV2_Hz`, `power_abs_uV2`, `power_db`,
  `power_rel` (all ON), `power_ap_removed_db` (ON), `power_ratio_over_aperiodic` and `power_rel_periodic`
  (OFF). **`power_abs_uV2` is a rectangular sum `Σ PSD × df`**, not a trapezoidal rule over the band's own
  bins: the latter drops the half-bin at each edge and made the six bands sum to 0.971 instead of 1.
  `power_rel` = band absolute power ÷ absolute power of the whole PSD range (**fixing the old script**,
  which divided a *mean* by a *sum*). `power_ap_removed_db` and `power_ratio_over_aperiodic` are **not**
  re-expressions of each other (the mean of a ratio is not the ratio of the means). The aperiodic model is
  evaluated **analytically over the whole PSD axis** (`fixed`: `offset − exponent·log10(f)`, `knee`:
  `offset − log10(knee + f^exponent)`), so it is extrapolated below the fit's lower bound, which is why
  delta sits *below* the fit and its 1/f-corrected value must be read with care.
- **Stages and aggregation**: one checkbox per stage actually present in the files (AASM + custom, all
  ON). A label tool 3 does not write (`edf_io_lib.unexpected_stage_labels`, from a hypnogram that skipped it) also gets
  a checkbox and its rows in the tables, but the database figures show only AASM + custom: the scan warns with the
  participants and the epochs per label (2026-11-23). **No derived groups** (NREM, whole-night…): they are one `groupby` away in the exported tables and
  doubled the table size. `Min epochs per cell` (default 20 → the cell is NaN but `n_epochs` is kept, so a
  shortage is visible). It holds **per participant** (a cell = participant × stage × channel): a participant under it
  is missing from the group figure of that stage. **Said before the run (2026-11-17, phase 5 ter)**: after the scan, a
  line under the field (`min_epochs_info`, `spectral_lib.min_epochs_html`, from the kept epochs of each stage counted at
  scan: `kept_per_stage`) gives, per stage, how many participants reach the minimum and the median of their kept epochs,
  in orange with the stages short of it, and says that naps or short recordings may need a lower minimum. **The value
  never changes by itself**: a minimum is a choice of method. The database report opens with the stages absent from its
  figures and why (`missing_stages_html`: no kept epoch, or no participant reaching the minimum, *Re-aggregate only*
  being enough to include them). Optional **night thirds** (draft, OFF): the sleep period (first to last non-W
  epoch **of the whole night**, every epoch counted: it no longer depends on the rejection decision) split into
  three equal spans of the epoch index, the stage × third averages using the kept epochs, written to a
  companion table whose `n_epochs_rejected` / `n_epochs_out_of_scope` are **those of the stage × third
  cell**, plus `pct_rejected` = rejected / (kept + rejected) in the cell, so a third resting on a small share
  of its epochs (an artefact-ridden end of night) is visible: NREM–REM cycle detection is deliberately not
  attempted.
- **Averaging space, epoch → stage** (the old script's open TODO, now an explicit choice): `log space`
  (**ON**, mean of the per-epoch dB, what a per-epoch model sees, robust to one loud epoch) and/or
  `linear space` (OFF, dB of the linear mean, preserves total power, but a few high-power epochs
  dominate). Only the selected suffixes are exported (`_from_log` / `_from_lin`). Ticking both draws the
  second curve dashed on the PSD figure (measured gap on real data: 0.3 dB in delta, 1.4 dB in gamma).

**Section 3: Participants**: the shared **participant selector** (*Cross-cutting → Participant selector*: all
or a subset, `Skip already processed` ON). Skip gate = **both** `{file_id}_spectral_stage.tsv` and
`{file_id}_spectral_report.html` on disk, and the settings below.

**Skip and the settings (2026-11-06, *Cross-cutting → Skip + cumulative-merge*)**: two categories, because the settings do not
cost the same. **Computation** (`computation_differences`, against the `cfg_json` of the `.npz`, row `to recompute: …`): PSD, fit,
smoothing, bands, measures, and the settings of tool 7, all of which take the full computation. **Aggregation and decision**
(`aggregation_differences`, against `{file_id}_spectral_settings.json`, row `to re-aggregate: …`): stages, averaging space,
minimum of epochs, night thirds, exclusion of poor fits, the source and the content of the decision, for which a re-aggregation
is enough. *Reprocess* takes the path each participant needs, and a line under the buttons says how many of each. No false
alert from a widget without effect: the bandwidth with Welch, the window and the overlap with multitaper, the fit and
its smoothing when one side has no fit; bands and measures are compared as sets, `n_jobs` never. `stages` = the stages the
participant has kept epochs in (`participant_tables`' `stages_sel`): a stage of the rest of the database does not concern it.
`decision_fingerprint` covers what the decision says (epochs kept, channels dropped), so a reason reworded by tool 8 / 8bis
changes nothing; the Scan keeps each file's metadata (`p['meta']`, `p['bads']`) so that Run reads the decision again
without opening a `.fif`. **`preproc_fingerprint` is noted at the full computation only** (`p['computed_from']`): a re-aggregation
keeps the spectra, so it keeps the fingerprint. The Scan warns when the decision chosen is itself older than tool 7's
settings. An output without the file: computation compared through the `.npz`, the rest not (`ℹ️` line, *Re-aggregate only*
records it). *Use the recorded settings* (`recorded_settings`, `put_back_recorded_settings`) puts back all of Section 2, and
names the decision (chosen in Section 1), the settings of tool 7 and the aggregation of an output without the file.

**Section 4: Run**: two progress bars (participants + a 5-segment pipeline bar *Load / PSD / 1-f fit /
Bands / Report*). Per participant, each step in its own `try/except`. The `.fif`'s bads are cleared before the
PSD (`compute_psd` would skip them). `process_participant` computes, then saves the per-epoch spectrum
`{file_id}_psd_epoch.npz` (`psd` float32 (epochs × channels × freqs), `freqs`, `ch_names`, `epoch_idx`,
`stage` as plain string arrays so it reloads without `allow_pickle`, `cfg_json` = the PSD / fit / smoothing /
bands / measures used), then `finish_participant` (shared with re-aggregation) adds the decision columns,
aggregates over the kept epochs, writes the tables and the report (kept epochs of kept channels only).
**Re-aggregate only** (`btn_reagg`, `reaggregate_participant`): for every chosen participant (Skip does not
apply), rebuilds the band / aperiodic / peak arrays from the per-epoch TSVs and the spectrum from the
`.npz`, re-joins the **current** decision tables, then `finish_participant` + the database outputs: no PSD,
no fit (measured on the real test set, 4 nights × 3–4 channels: **11 s vs 78 s** for a full run). The
computation settings are the saved ones (a warning names the settings that differ from the current widgets:
re-run the full computation to change them); the aggregation settings (stages, min epochs, averaging space,
poor-fit exclusion, thirds) are the current ones. A participant without per-epoch outputs fails with a
message asking for the full computation (e.g. processed before the `.npz` existed). Use it after re-running
tool 8 / 8bis, editing the registry, or changing an aggregation setting. **Data is written before the
report**, with `_spectral_stage.tsv` written **last** as the skip marker. The database tables are then
rebuilt by **globbing the per-file tables from disk**. The workbook and the database report are
**non-fatal** (a locked file or an over-long path leaves every per-participant output intact and still
prints the run summary).

**Outputs (data → `derivatives/features_spectral/<subtree>/`; this folder and the reports folder carry the suffix of the
run, *Cross-cutting → Runs of tool 7*)**: `{file_id}_bandpower_epoch.tsv` (one row
per epoch × channel × band, **every** epoch and channel), `{file_id}_aperiodic_epoch.tsv` (offset, knee,
exponent, R², MAE, `fit_ok`, `n_peaks`), `{file_id}_periodic_peaks.tsv` (one row per specparam peak: centre
frequency, power, bandwidth), the three with `in_scope`, `rejected`, `channel_dropped`;
**`{file_id}_spectral_stage.tsv`** (the master table for statistics: stage × channel × band over the **kept**
epochs, every channel, with `n_epochs`, `n_fit_ok`, mean/median/sd of every measure, plus
`channel_dropped`, `n_epochs_rejected`, `n_epochs_out_of_scope`), `{file_id}_aperiodic_stage.tsv`,
`{file_id}_psd_stage.tsv` (mean PSD per stage × channel × frequency **with its `_sd` columns**, so the
report's ± SEM band is reproducible as `sd / sqrt(n_epochs)`, every report figure can be redrawn from the
tables), and `{file_id}_spectral_stage_third.tsv` when the thirds option is on (the stage tables carry the
same three decision columns; thirds switched off, a former table is deleted), plus `{file_id}_psd_epoch.npz` (above) and the
additive `{file_id}_spectral_settings.json` (what the aggregates were made with, written before the skip marker, non-fatal).

**Epochs without signal (known behaviour, noted on 2026-11-24)**: at the flat end of a night (every channel at numerical zero),
the per-epoch tables hold the measures of rounding noise (power near -270 dB, a 1/f fit of that noise). These epochs are flagged
by tool 7 and rejected (all of them on the real test nights), so nothing reaches the aggregates. Writing NaN there instead is a
separate choice, left open (tools 3bis / 6 / 7 leave them out of the comparison with the median channel, §6 *Epochs without
signal*).

**Outputs (reports → `reports_features_spectral/<subtree>/{file_id}_spectral_report.html`)**, drawn from the
kept epochs of the kept channels (an excluded participant's report opens with the red banner; the parameters
name the dropped channels and the rejected / out-of-scope counts, and, only when it applies, a
**`Stages requested but not analysed`** line, mirrored as a ⚠ in the run log: a stage ticked in tool 9 with
no kept epoch has **no row** in the stage tables (nothing to average), so the line names it with the reason,
`all N epochs out of scope (stage not selected in the tool 8/8bis decision)` / `all N epochs rejected` /
`no epoch of this stage in the recording` / the mixed counts. Its epochs stay in the per-epoch tables with
`in_scope = False`. Since tools 8/8bis decide every epoch (2026-10-05), the *out of scope* case only arises
on older decision tables (kept on purpose, tested on a simulated legacy table). Message only: every table is unchanged. It can only fire on a multi-participant run, since
the scan offers only the stages **some** participant keeps (its `stages kept` column): a stage out of scope
for everyone is simply not offered): kept epochs against the epoch index
(removed epochs appear as gaps) + count per stage. Mean PSD per stage per
channel (± SEM). The same after removing the aperiodic component. **Log-log PSD with the aperiodic fit
dashed** (the visual check of `fixed` vs `knee`). **Exponent and offset across the night**, one point per
epoch coloured by stage (the sleep-cycle structure is plainly visible). Band power boxplots per stage. Then
the parameters + coverage tables. The report deliberately carries **no preview of the data tables**: the
numbers live in the TSVs.

**Database level** (at the `reports_features_spectral/` root): `global_spectral_stage.tsv`,
`global_aperiodic_stage.tsv`, `global_psd_stage.tsv` (all rebuilt by globbing, with the participant info
joined, `participant_excluded` / `participant_exclude_reason` from the registry, and (for the first two)
**padded to the channel union**), **`spectral_features_database.xlsx`**
(sheets `bandpower_stage`, `aperiodic_stage`, `psd_stage`, `coverage`, `parameters`, `failed`, a sheet over
Excel's row limit is truncated with a pointer to the TSV, which stays the source of truth),
`spectral_database_report.html` (its figures leave out the excluded participants and the dropped channels,
`figure_rows`; a first section names the excluded participants) and `spectral_features_failed.tsv`. The
database report is **the entry point** (the notebook's closing cell and the end-of-run banner both say so): after the group figures it
closes with a **"Where to look"** section mapping every table the run produced, which file answers which
question, which column to read (named for the averaging space actually selected), what to check before
trusting a value, how to redraw each figure from the tables, and how to regroup participants by population
variables.

**Shares of clean epochs (2026-11-13, phase 5 bis of `tools/plan_brainvision.md`, every montage)**: the participant report's
*Clean epochs per stage* writes `123 (85 %)` (clean epochs / epochs of that stage in the recording, `plot_clean_hypnogram`'s
`stage_totals`); the database report's *Clean epochs per participant* writes the share kept above each bar (clean / clean +
rejected + out of scope, in the stages shown, `clean_epoch_counts` from the stage table's `n_epochs`, `n_epochs_rejected`,
`n_epochs_out_of_scope`; no share for a table written before those columns), followed by a table per participant
(`clean_epochs_html`: epochs of the stages analysed, clean, the share, then `clean / every (share)` per stage, the excluded
participants said). Above 12 channels, the two PSD figures of both reports are an overlay with the panels in a section that
opens (*Cross-cutting → High-density montage support*). Reports only: every table is unchanged.

**Filled points (2026-11-18, phase 5 quater, the user found the stage colours blurred)**: the aperiodic parameters across the
night are filled points (size 14, alpha 0.9, no edge; they were small at alpha 0.6), and the two database figures by stage
(`plot_group_aperiodic`, `plot_group_band`) draw a filled point per participant (`_participant_points`: `POINT_SIZE` 18,
`POINT_ALPHA` 0.9, spread sideways by a fixed-seed generator so the report does not change by itself) and their median as a
black line, instead of pale boxes. The hypnogram of the clean epochs is the toolkit's line with gaps for the removed epochs
(*Display conventions*). Reports only.

**Validated** on `tools/test_data/test_spectral` (a tool-8bis-like fixture built from the tool-7 outputs of
8_N1, 73 and 100 by `make_test_spectral.py`, 702 / 625 / 359 clean epochs and 3 / 2 / 4 channels, to
exercise the heterogeneous-channel path, with 73's sidecar deliberately absent): 3 participants in ~33 s,
exponent N3 2.72 > N2 2.29 > R 2.25 > W 0.80 and a sigma fold-change of ~6 over the 1/f floor in N2, i.e.
the expected physiology. That fixture predates the decision tables (it holds `clean_epo_auto`); the current
input layout is covered by the test suite (*How to run → Tests*): every table against the golden, and *Re-aggregate
only* after a decision change equal to a full run. Its central check of the exclusion refactor (on the kept epochs of
the kept channels, every per-file and database table equal to what the former clean-epo route produced, thirds excepted)
retired with the former golden on 2026-11-19, once proven (git history).

### Lab: comparing slow-wave detectors on simulated signals (`lab_slowwave_detectors_voila.ipynb`, `slowwave_sim_lib.py`, `slowwave_lib.py`, `slowwave_compare_lib.py`)

Built on 2026-12-01 to 12-03 (`tools/plan_slowwave_lab.md`, phases 1 to 6). A **lab page, not a step of the chain**:
it compares slow-wave detection methods on simulated recordings whose slow waves are known (a ground truth), then on the
participants of a SomnoLens study (section 6, no ground truth), to decide which methods the future chain tool offers
(*Planned modules → Slow-wave and spindle extraction*). Its first picker is a **Lab folder** (an exception, like tool
1bis), where its datasets and results are kept; its section 6 has a study folder picker. No Skip: each run writes its
own folder.

**Four libraries** (edit them, never the notebook):
- `slowwave_sim_lib.py`: the generator, the scenarios, the ground truth, the dataset files.
- `slowwave_lib.py`: re-referencing, the four detectors, the selection rules, the catalogue of methods, the values a
  user can change, the variants. Meant to be reused by the chain tool.
- `slowwave_compare_lib.py`: the truth in a method's reference, matching, metrics, the figures of the page and of the
  report, the runs already made in a lab folder.
- `slowwave_real_lib.py`: a participant of a study read as the methods need it, the methods run a channel at a time,
  the decisions of tools 8 / 8bis, the summaries, the agreement between methods and the figures of section 6 (the
  trace with the signal a method detects on).

**The generator** (`slowwave_sim_lib`, `LIB_VERSION` 4):
- **Montages**: *PSG* (F3, C3, O1 + M1, M2) or the Brain Products 32-channel cap (TP9 / TP10 as the mastoids), positions
  from MNE's `colin27_1005`. Default 256 Hz.
- **Spatial model**: every source (a slow wave, a rhythm, a spindle, a blink) has an origin and a Gaussian spread, its
  amplitude falls with the distance. The mastoids are electrodes like the others. A *global* wave starts around
  `sw_origin` (a midline electrode, `MIDLINE`; FCz by default and in the datasets written before version 4,
  `origin_jitter_cm`, 1 cm), its spread set so that a mastoid sees `mastoid_fraction` (0.25) of what F3 sees; a *local*
  wave (`local_share`, 0 by default) around a random electrode of the cap but the mastoids (3 cm). Optional propagation
  (`speed_m_s`, 0). Potentials against a point at infinity (the *ideal* reference: each method re-references anyway) or
  against a `recording_reference` electrode, subtracted from every channel and not written.
- **Amplitude convention**: `sw_ptp_uV` is the PTP on F3 in linked-mastoid reference of a global wave from the nominal
  origin (Muehlroth et al. 2019's convention). A wave from elsewhere keeps its strength at its origin.
- **Template**: a negative half-wave (`sw_d_neg_s`, its trough at `sw_trough_pos` of it: 0.5 = the half-sine of version 1,
  elsewhere two quarter-sines) then a positive half-sine (`sw_d_pos_s`, height `sw_ratio` × the depth). Each wave draws
  each measure from a normal law (the mean and the SD between waves), kept within limits (PTP ≥ 1 µV, ratio ≥ 0,
  half-waves ≥ 0.05 s, trough position 0.15-0.85). The SD is not a bound: a third of the waves lie beyond the mean ± SD,
  and the origin jitter moves what F3 shows by about ±10 %. Version 4, both modes: the negative half-wave raised to
  `sw_sharpness` (a narrower trough, the same depth and zero crossings), the positive one to `sw_pos_sharpness`, its peak
  at `sw_pos_peak` of it (a time warp); 1, 1, 0.5 = the former waves, as written (`wave_template`). The truth carries them
  per wave (`sharpness`, `pos_sharpness`, `pos_peak`), so `render_events` rebuilds every wave.
- **Slow waves by stage** (version 4, `slow_waves` = `'by stage'`, `'uniform'` = the one law above): the table
  `stage_waves` (`STAGE_WAVES`, rows `STAGE_WAVE_ROWS`, stages in columns, completed value by value); the waves per
  minute stay in the night structure (the blocks). Each wave draws its PTP and ratio from a **log-normal** law (median,
  SD of the log: many small waves, a few large, no gap between them), its half-waves (kept within `HALF_WAVE_RANGE_S`,
  0.1-2 s) and trough position from a normal law drawn through its inverse (`_truncated_normal`: exactly one uniform draw
  per value, so the next draws do not move when a value changes). **Placement in order**: a wave follows the previous one
  at once (a train, jitter `train_gap_sd_s`) with the chance `train_share` of its stage, after a pause otherwise; the
  pauses are exponential and share the block's free time, one pause's worth left at its end; the waves that do not fit
  in the block are left out, said in the warnings. A global wave starts **on the scalp** (`on_scalp`: the sphere
  `HEAD_CENTRE_M` / `HEAD_RADIUS_M` that fits the electrodes, within 3 mm of the 10-20 ones) around the point under
  `sw_origin`, offset by `origin_sd_lr_cm` left-right and `origin_sd_ap_cm` front-back in the plane tangent to the
  scalp there, then brought back onto the sphere (`scalp_offset`: a large offset lands closer than its length, 13 cm
  about 9 cm away along the scalp), with a spread of its own (log-normal around `sw_spread_cm`, SD of the log
  `sw_spread_log_sd`, kept within `SPREAD_RANGE_CM`, 5-25 cm); `sw_ptp_uV` of the table = what F3 shows in linked
  mastoids for a wave from that point with the median spread. A local wave: around an electrode of the cap
  (`origin_jitter_cm`, the same way). The
  distractors draw from their stage's law, scaled. Every draw of a block comes from the slow-wave stream, in a fixed
  order.
- **Placement**: *isolated* (a minimal gap), *trains* (3 to 6 waves in a row, a jitter between them) or *mixed* (a
  share in trains). **Distractors**: smaller, faster delta waves (0.3 × the amplitude, 0.5 × the durations), in the truth
  as `distractor`. **Artefacts**: blinks in W, sweat drifts, movement bursts, in the truth as `artefact`.
- **The night**: a list of stage blocks (stage, minutes in steps of 0.5, slow waves per minute, amplitude factor). The
  page shows it as **sleep cycles**, each an ordered list of columns: `cycles_to_blocks` writes each block's `cycle`
  number (the generator does not read it, the signal does not depend on it) and `blocks_to_cycles` groups by it, so a
  night comes back as typed; blocks without it (the scenarios, the datasets written before) are cut into cycles by the
  stage order W, N1, N2, N3, REM. `CYCLE_DEFAULTS`: a typical night on a **45 min base** (half a classical cycle, so the
  preview stays fast), less N3 and more REM from cycle to cycle; `next_cycle` (*Add a cycle*), `new_column` (*Add a
  stage*: N2, 5 min).
- **The background**: `background` = `'uniform'` (versions 1 and 2: one 1/f noise `bg_uV` / `bg_exponent` floored at 0.3
  Hz, alpha in W at Oz, spindles in N2 / N3 at Cz, distractors per minute of the whole night) or `'by stage'` (the
  scenarios and the page): the table `stage_background` (`STAGE_BACKGROUND`, rows `STAGE_BACKGROUND_ROWS`, stages in
  columns). The 1/f noise of each block has the RMS and the exponent of its stage, flat below 1 Hz
  (`STAGE_NOISE_FLOOR_HZ`), drawn block by block and blended over `CROSSFADE_S` (1 s) with equal-power weights (neither a
  dip nor a step); alpha (Oz, 8 cm), theta and beta (Cz, 8 and 10 cm), as RMS at their origin, on for the whole stage,
  ramped over 1 s at a change; spindles per minute, half slow and frontal (Fz, 11-13 Hz), half fast and central (Cz,
  13-15 Hz), their value the peak at the origin; distractors per minute of each stage. The values are first guesses
  (alpha in W, theta in N1 and REM, spindles in N2, a steeper aperiodic slope in deep sleep: AASM, Lendner et al. 2020),
  the noise's RMS set so that its power at 2 Hz stays the uniform background's: louder, it made waves of its own (Carrier's
  precision fell to 0.65) and hid the effect of a fixed threshold in older adults. To check against real recordings.
  `bg_spatial_corr`, `white_uV` and the distractors' amplitude and duration factors are one value for every stage.
  Version 4 adds two rows: `bg_exponent_high`, the exponent above `KNEE_HZ` (12 Hz, a smooth bend, `_two_slopes`: the
  real spectra bend there, which one exponent cannot give; a table without it keeps the stage's `bg_exponent`, one slope
  and exactly the former law) and `bg_floor_hz` (the noise flat below it, 1 Hz = `STAGE_NOISE_FLOOR_HZ` absent); and
  `fast_spindle_origin` (Cz absent, Pz on the real nights). The page's exponent above 12 Hz follows the exponent while
  both are the same.
- **Random streams**: one seed split into nine streams (background, alpha, spindles, slow waves, distractors, artefacts,
  trough positions, theta, beta), so changing the slow waves keeps the background (a sweep compares like with like). By
  stage, each noise source and each electrode draws from its own spawned stream: a recording-reference electrode added
  last leaves the montage's noise as it is.
- **Versions: a dataset regenerates identically from its JSON** (the Run regenerates every dataset instead of reading its
  EDF). 1: the first. 2: the trough position (drawn from the 7th stream only when its SD is above 0). 3: the background by
  stage (a JSON without `background` means `'uniform'`). 4: the slow waves by stage, the shape, the origin, the two
  slopes and floor of the noise, the fast spindles, the targets (each absent = the former behaviour). A change of the
  generator is gated by a setting whose absence means the former behaviour, and the tests hold fingerprints of two
  datasets of each former version (1, 2, 3) taken before each change (the truth columns added since left out).
- **Scenarios** (`SCENARIOS`, each with its source, the background by stage), in the menu's order: *Younger adult
  (ANPHY)* (version 4, calibrated on 22 real nights, below; chosen when the page opens), *Older adult (ANPHY)* (the same
  with Muehlroth's age differences: amplitudes × 75 / 123, densities × 3.6 / 3.8, half-waves × 0.79 / 0.78, the night of
  Older adult; `_older_waves`), *Younger adult* (Muehlroth 2019: PTP ~123 µV, ~3.8 /min of NREM: N2 2.1 and N3 5.8 /min
  on one 45 min cycle), *Older adult* (PTP ~75 µV, ~3.6 /min, 1.5 min of N3), *No slow waves* (negative control), *Trains
  in N3*, *Isolated waves in N2*, *Wake local sleep* (Andrillon 2021, 32 electrodes, local waves, targets of 20 µV). The
  ANPHY scenarios and the two adult ones come from measured values; the four others are first guesses.
- **The targets** (`target_ptp_uV`, 0 = every wave, the default and the datasets written before; 75 µV in the ANPHY
  scenarios, the AASM criterion; 20 µV in *Wake local sleep*): used by the scoring only (below), the signal does not
  depend on it. Decided with the user on 2026-12-14 (D1, D2 of the calibration plan): with every size of wave in the
  truth, every wave a target would blame the methods for waves of 20 µV.
- **The calibration on real nights** (2026-12-11 to 12-14, `tests/slowwave_calibration.py`, run by hand): the open
  ANPHY-Sleep database (Wei et al. 2024, CC0, 29 healthy adults aged 23 to 44, 83 EEG at 1000 Hz), the authors'
  cleaning matrices applied per (epoch, channel) (their rows follow the EDF file's channel order, checked on the signal),
  22 participants kept (left out: EPCTL05, its matrix a copy of EPCTL04's; 06 and 08, the user's choice; 14, 16 and 23,
  frontal electrodes popping without marks; 18, massive drifts in N2: signs of bad signal only, never the size of the
  waves). The same measures on real and simulated nights (F3 against linked mastoids): the waves per minute by PTP (the
  lab's inventory), what YASA Carrier, inventory + top 10 %, Arthur's ex-Gaussian, Andrillon 2021 and Muehlroth 2019
  keep, the shape of the waves of 75 µV and more, the time to the next wave, how the large waves follow each other
  (`train_table`), Muehlroth's average waves, the depth of the waves along the scalp, the propagation speed, the spectra
  by stage, the spindles. Arthur's ex-Gaussian and Andrillon 2021 were made for the slow waves of wake: shown, never a
  criterion (the user, 2026-12-14); the criteria are the counts by PTP, YASA Carrier and Muehlroth. Half of the
  participants adjusted the values (`halves`: one in two by id), the other half checked them. What the real nights said:
  the generator of
  version 3 copied what Muehlroth's method detects (2.1 and 5.8 /min), not the signal: real N3 holds 26.5 waves of 75 µV
  and more per minute on F3 (5.3 in version 3), with no gap between small and large waves, in trains (the next one 1 to
  1.25 s later most often), with a narrower trough, durations twice as variable, a louder background with a bend near
  12 Hz, origins spread widely around Fz and a propagation of about 2.5 m/s. In N3 their density alone puts the large
  waves in trains (the next large one within 1.5 s: 49 %, as many as with their troughs placed at random in their
  epoch); in N2 they follow each other more than their count per epoch explains (a large wave followed at once by
  another large one: 27 % against 10 % for the share of large waves in its epoch; 58 % alone, 23 % in pairs, 17 % in
  threes or more): trains, hence `train_share` 0.45 in N2 (2026-12-14, after the first check: 0.15 gave 10 % of next
  large waves within 1.5 s against 26 % on the real nights). A caution: the real epochs with their
  phases shuffled (same spectrum, no wave) hold as many waves of 75 µV, only those of 200 µV and more go clearly beyond
  chance: below about 100 µV a slow wave and a fluctuation of the delta activity cannot be told apart on one channel.
  How the values were set: the waves of each stage by hand, then the noise of each stage fitted on the real spectra once
  the waves were set (`fit-noise`: the noise's RMS is that of its whole spectrum, a slope changed by hand moves its
  power everywhere), the night simulated with the stages in the shares of the real nights (Andrillon's top 10 % is
  taken over the whole night), then the share of trains in N2. **Result on the checking half** (11 nights that set
  nothing; F3, the simulated median against the real median [quartiles], per min): N3 waves of 75 µV and more 25.6
  against 27.4 [18.1-33.7], YASA Carrier 17.5 against 15.7, Arthur 21.1 against 24.0, Andrillon 48.5 against 46.1,
  Muehlroth 9.7 against 8.7, the shapes (negative half-wave, period, ratio, trough position) within the quartiles; N2
  waves of 75 µV and more 4.1 against 5.7 [4.3-6.4], Carrier 2.8 against 2.3 [1.8-3.3] (2.5 without the trains),
  Andrillon 13.9 against 14.0, Muehlroth 1.7 against 1.9, the next large wave within 1.5 s 22 % against 26 % [17-31], a
  large wave followed at once by another large one 23 % against 27 % [18-35]; W, N1 and REM 20 to 30 %
  short of the waves of 40 µV and more and of Arthur's count, Andrillon's within the quartiles; the depth of the waves
  along the scalp within 0.05 of the real one from Pz to O1; the propagation 2.0 to 2.3 m/s against 1.7 to 2.4. **Not
  reproduced**:
  Arthur in N2 (5.2 against 11.5, not a criterion: the real medium waves of 40 to 75 µV are often short, under 0.25 s,
  while the simulated ones last as long as the large ones, so the mode of Arthur's ex-Gaussian fit and its threshold
  are higher); the depth at Fp1 (0.84 against 0.97 of F3) and from C3 to CP1 (0.07 to 0.16 too deep): the real map is
  flatter at the front than a Gaussian around Fz; the spindles (too many slow ones at Fz, too few fast ones at Pz: they are half
  slow and half fast); the large waves of wake (eye and body movements, left to the artefacts); the N2 waves more
  frequent near N3 (10.4 large waves per min within 1 min of an N3 epoch against 3.8 beyond 15 min, 3.7 in the last
  third of the night against 5.6 before): no score of the lab depends on where a wave is in the night (the relative
  thresholds take the amplitudes of the whole night); two N2 blocks of different densities in the night structure give
  it by hand.
- **Files** (`write_dataset`, the JSON written last = the dataset is complete): `<name>.edf` (edfio, a range of at
  least ±500 µV), `<name>_Hypnogram_remapped.txt`, `<name>_truth.tsv` (one row per event: kind `sw` / `distractor` /
  `artefact`, subtype, extent, train, stage, origin, spread, the times at the origin, durations, amplitude, ratio, trough
  position, PTP on F3 in linked mastoids, the shape of version 4), `<name>_truth_channels.tsv` (event × electrode: gain,
  delay, start, trough time), `<name>.json` (the settings, the library version, the counts, the warnings). `signal_gb`
  gives a dataset's size before generating it: the page says it under the cycles and warns from `MEMORY_NOTE_GB` (0.5
  GB; simulating takes about `MEMORY_PEAK_FACTOR` = 3 times the signal, measured).

**The methods** (`slowwave_lib`). A method = a re-reference + a **detector** (finds candidate waves) + a **selection
rule** (keeps some). Detectors: `yasa` (`yasa.sw_detect`, presets `YASA_PRESETS`), `inventory` (Claudia's
`2_allw_detect.py`, continuous or per 30 s epoch), `andrillon` (Andrillon 2021: Chebyshev 1-10 Hz, exclusions),
`muehlroth` (Muehlroth 2019: 0.5-1 Hz cycles in NREM). Rules: `none`, `morphology`, `ptp75`, `top` (morphology + the top
X % of the PTP, X = 10; 20 gives Claudia's p80 exactly), `top_all` (Andrillon's, no morphology), `mean125`, `exgauss`
(Arthur's), `muehlroth`. Every detector returns the same columns (`COLUMNS`), with three slopes in µV/s: `slope_down`,
`slope_up_zc` (YASA's `Slope`) and `slope_up`.
- **Philosophies** (how a method selects): `1` absolute threshold, `2` relative threshold (set by the recording's own
  waves), `none` no selection: the inventory alone, the most an inventory-based method can find (its recall ceiling).
  The former "exhaustive inventory" was only the first step of an algorithm, never a philosophy (2026-12-02). Runs made
  before hold the former codes `3` / `3 + 2` in their `metrics.tsv`.
- **The catalogue** (`METHODS`, 14). The page shows and ticks `DEFAULT_METHODS`: YASA (on Carrier 2011), inventory + top X
  %, Arthur's ex-Gaussian, Andrillon 2021, Muehlroth 2019. The others wait unticked in *Other methods*: inventory + PTP ≥
  75 µV, inventory + 1.25 × mean PTP, and the inventory without selection (all waves, + morphology, per epoch +
  morphology).
- **YASA is one algorithm with presets** (`YASA_METHODS`, named after their paper in `PRESET_NAMES`: Carrier 2011,
  Massimini 2004, YASA defaults, and the team's scripts Thomas, Carl and Thomas, Noemie). A preset sets the values and
  the stages searched (Thomas, Noemie: N1, N2, N3, REM). The presets are catalogue entries: their ids do not change and
  their labels read `YASA (Carrier 2011)`.
- **Two names per method** (asked on 2026-12-04): `label`, the full name (the method choice of the page, the `label`
  column of the tables), and `short`, its name in every figure of both modes and on the trace's checkboxes (18
  characters at most, one line of a legend): YASA Carrier, Inv. top X %, Arthur ex-Gaussian, Andrillon 2021, Muehlroth
  2019; YASA Massimini, YASA defaults, YASA Carl, YASA Noemie, Inventory, Inv. morphology, Inv. epoch morph., Inv. PTP ≥
  75, Inv. 1.25 × mean. `short_label(method)` gives it (the id for a method no longer in the catalogue); a variant's is
  its base's with its number (`variant_short`: YASA Carrier #2).
- **The values a user can change**: the thresholds and bands of `DETECTOR_VALUES` and `RULE_VALUES`, listed with their
  paper's value by `paper_values(method)`. A method's spec holds `settings` (the detector's) and `rule_settings` (the
  rule's, passed as arguments whose defaults are the papers'); `method_spec` merges the overrides. With the papers'
  values every output is what it was before the values could be changed (tested).
- **Variants**: `set_variants({id: (base, label)})` puts the page's variants in the catalogue before a run (the former
  ones removed). Ids: in the order of the page, the first line of a method keeps its id, the next ones get `_v2`, `_v3`
  (`variant_id`), labels `#2`, `#3`.

**Scoring** (`slowwave_compare_lib`):
- The truth a method is compared with is measured in **its own reference** on the noise-free signal of the injected
  waves (`true_waves`: amplitudes, the three true slopes, `inverted` when the reference sees the wave more than the
  channel). A method is judged on the waves of the stages it searches; its densities are per minute of those stages.
- **Matching**, per channel, one to one, the closest first: a detection hits an injected slow wave when its negative peak
  lies within ±tolerance of the wave's (150 ms by default); otherwise it is counted on a distractor, an artefact (inside
  its window ± tolerance) or the background.
- **Targets and neutral waves** (version 4, decision D1 of the calibration): a target = a slow wave whose true PTP on the
  channel, in the method's reference, reaches the dataset's `target_ptp_uV`. A detection is paired with the closest slow
  wave, a target or not: on a smaller one its match is `small_wave`, neither a hit nor a false alarm, out of the
  precision; a missed small wave is not a miss. 0 = every wave a target (a dataset written before version 4 scores as
  it did).
- **Metrics** per method × dataset × channel, and `all` (`METRIC_COLUMNS`): recall, precision, F1, true (targets) and
  detected densities, timing (median |Δt| and bias), measured / true PTP, negative half-wave and slopes (medians over the
  hits), detections on distractors, on artefacts, on the background (and per minute), the target (`target_ptp_uV`), the
  neutral waves (`n_small`) and the detections on them (`on_small`). No specificity: a continuous signal has no
  countable negatives. Reading them: the precision depends on what the truth calls a slow wave (the distractors and the
  small waves are not), the recall on the scenario's amplitudes, and detected / true density = recall / precision when
  no detection falls on a small wave.
- **Figures**: recall by true PTP (one panel per philosophy, the 75 and 140 µV lines), the average detected waves vs the
  injected ones, method × dataset tables, recall per channel (a topography on 32 electrodes, bars on PSG), each metric
  against a swept setting. Colours: a method's place in its philosophy group (`method_colors`).
- **The runs already made** (`previous_comparisons`, `already_compared`): a dataset × method counts as compared when its
  detections file is on disk, with the same tolerance and the same changed values; an unreadable `settings.json` is said.

**The page** (`tools/ui_lib.py` conventions):
1. **Lab folder**.
2. **Generator**: 2.1 montage, recording reference, scenario (its source under it); 2.2 *Night structure* (one grid per
   cycle, a stage menu and a × per column, *Add a stage*, *Remove cycle*, *Add a cycle*; under them the night's length,
   the size of its signal, a wrong value as it is typed); 2.3 *Slow waves* (the menu *by stage* / *the same in every
   stage*; two sub-titles, set by `show_slow_waves` with the menu (`WAVES_TITLES`, the user's names, 2026-12-15): *The
   waves of each stage* (one law: *The waves (one law for every stage)*) over the table, *Shape, space and target (for
   every stage)* (one law: *Shape, placement, space and target*) over the settings that follow it; by stage the table
   of the laws, stages in columns, with the origin's SDs and the spread; else the Mean / SD between waves table with a
   short description per row and the placement; beside the table a drawing redrawn when a value changes,
   `plot_wave_shape`: the mean wave, by stage `plot_stage_wave_shapes`: the median wave of each stage of the night
   holding slow waves and on its right the law each row gives the waves, drawn from the table (the densities of the
   PTP with the target, of the ratio, of the trough position and of the two half-wave durations, log-normal or normal
   kept within the generator's limits; the share in trains as bars), one colour per stage; under the table by stage
   the closed panel *What the rows of the table mean* (`acc_wave_rows`): a fixed figure drawn at opening,
   `plot_wave_parameters` (the median N3 wave of the real nights marked: PTP, trough and peak from zero, their ratio,
   the two half-wave durations, the trough position; on its left the values that give it), and one line per row; the
   sharpness, the origin of the global waves, local waves, the **target**). The rows say what they hold: *peak / trough
   amplitude* (the ratio: median, SD of its log), *negative / positive half-wave duration* (mean, SD), in both tables
   and in the drawing (the user's choice, 2026-12-15: "ratio, SD of its log" under "positive / negative, median" read
   as two things, "negative half" said a duration only through its unit); 2.4
   *Background* (*by stage*: the stage table and where the fast spindles are; *the same in every stage*: the single
   settings, shown for a dataset loaded from versions 1-2); 2.5 *Distractors and artefacts*; *Advanced* (mastoid
   fraction, origin jitter, propagation, sampling rate, seed); 2.6 *Preview*, on demand: **Preview** simulates the whole dataset *Add
   dataset* would write. A first image: the hypnogram, the channel's multitaper hypnospectrogram (computed once per preview
   and channel), the injected events, the trace of a window (fixed ±150 µV scale), a window slider (5-120 s) and a start
   slider redrawing it alone. The window's place on the night is a **cursor** through the hypnogram, the
   hypnospectrogram and the marks (asked on 2026-12-04: a 30 s window is less than a pixel wide on a night, the former
   shaded span was not seen): a black line with a white halo (seen on the hypnogram, on the dark and bright colours of the
   hypnospectrogram, among the coloured marks, under which it is drawn), a triangle above the hypnogram, the start of the
   window in the title (`slowwave_compare_lib.draw_night_cursor`, the real mode's trace too). A second image of summaries: the injected waves aligned on their trough, the trough-locked
   time-frequency map (Morlet 2-30 Hz, dB against the stages holding slow waves, `RdBu_r`), the topography (or bars), the
   PSD with tool 6's frequency bands and Hz ticks, histograms of the true PTP (the 75 and 140 µV lines, the dataset's
   target in black), the negative half-wave and the true slopes.
   A setting changed since the preview is said in orange above the button.
3. **Datasets**: *Add dataset*, *Add sweep datasets* (one dataset per value of one setting, `<name>_<setting>_<value>`;
   the cells of the stage tables are not swept, and the menu leaves out the settings the page's choices leave unused:
   the uniform background's by stage, the one law of slow waves by stage, the spatial settings of the slow waves by
   stage with one law; the setting chosen is kept while it stays offered, else *PTP on F3*, else the target), the list
   of the lab folder (*Load its settings*, *Remove datasets* after a confirmation; each dataset named with its montage,
   length, scenario, sweep and target).
4. **Methods**: the groups by philosophy; under each ticked method a closed **Values** box (its thresholds and bands at
   its paper's values, min and max side by side, a changed value said in its title, **Paper values**); YASA's Preset menu
   in its box, its line named *YASA* with the preset beside it; **Add a variant** under each shown method, **Remove** on a
   variant; *Other methods*; *Tick all* / *Untick all* on the shown methods; the tolerance; the catalogue table;
   *Advanced*: one reference or one scope of the relative rules for every method.
5. **Run**: 5.1 the datasets to compare (all ticked when the lab folder is picked, a dataset added later ticked, each
   row naming the runs that already compared it the same way, and its target: informative only); 5.2 the run regenerates each ticked
   dataset from its JSON (a dataset written by another version is said in the log), runs every ticked method (a failure
   is recorded, the others go on) and writes `results/<run>/`: `settings.json` (datasets, methods, tolerance, `overrides` =
   the changed values only, `variants`, library version), `metrics.tsv` (the data before the report),
   `detections/<dataset>__<method>.tsv`, `figures/`, `report.html` (its introduction gives each dataset's target). A min
   above its max is refused at Run, the method and
   the value named.

6. **Real recordings** (phase 6, 2026-12-03; `slowwave_real_lib`), the methods of section 4 (values, presets, variants):
   - 6.1 the **study folder** (the *Recent studies* row under it) and its *Inputs found*: tool 2's channel configuration,
     the hypnogram suffix (`pick_hypno_suffix`, intent `expert`), the decision folder of the most recent run of tool 7
     (`decision_folders`, a menu with *none*); the participants = the recordings tool 2's configuration holds, chosen
     with the `ParticipantSelector` (its Skip hidden), the registry's exclusions shown.
   - **How a recording is read**, as the methods' papers detect (a reference, sometimes a resampling, the rejection of
     the artefacted segments, the detection's own band-pass; no broad band-pass nor notch before, so not tool 7's
     signal): the raw recording (`recording_lib`), tool 2's names and montage channels (context channels and a flat
     BrainVision online reference left out), read by 10 min chunks and **resampled to `RESAMPLE_HZ` (256 Hz) when it
     is faster** (scipy polyphase, each chunk padded 10 s: the chunks join as the whole signal's resampling, tested),
     **kept in float32** (a 32-electrode night of 11.8 h at 1024 Hz: 1.4 GB instead of 11 GB at its own rate), samples
     that are not numbers refused, then **a high-pass at `HIGHPASS_HZ` (0.1 Hz, zero-phase FIR, a channel at a time)**:
     the AC coupling of the amplifiers the methods were published with (decided 2026-12-03). Below every method's band
     (0.2 Hz and above), it only keeps a slow drift from fooling the checks the methods make on the unfiltered signal:
     on a DC-coupled Curry night (MemoAge y_S005, ~1600 µV of trimmed SD on F3), YASA refused every channel (*Wrong data
     amplitude*) and Andrillon's 150 µV exclusion left 2 980 waves on 30 channels; on an EDF already high-passed at
     acquisition (ICEBERG 117) it changes the counts by less than 0.5 %. 0.3 Hz or none in the Advanced box of 6.2,
     recorded as `highpass_hz`. **The reference**: each method's own when both mastoids are found by name
     (`MASTOID_PAIRS`: M1 / M2, A1 / A2, TP9 / TP10); otherwise tool 2's `ref_channels` are subtracted at load (its
     reference channels then dropped) and every method runs *as recorded*, said in the log.
   - **The methods run a channel at a time** (the channel in float64 with the two mastoids beside it): what a run on
     the whole montage gives, tested on every method (every detector and rule works per channel; Muehlroth's artefact
     segments, an artefact on any channel, are computed first over every channel and passed as `artefact_mask`; the
     average reference is subtracted first).
   - **Rejected data** (*Cross-cutting → Rejected-data policy*): with a decision of tool 8 / 8bis, every detection is
     kept and flagged `rejected` (its tool-7 epoch, of the length the sidecar records) or `channel_dropped`; the
     summaries leave them out and count the kept minutes only; the participants excluded in the registry are run, their
     rows flagged (`participant_excluded`), left out of the pooled figures.
   - 6.2 the run, written to the lab folder: `real_results/<run>/` (`settings.json` with the study, participants,
     methods, changed values, variants, decision folder, resampling and the channel of the maps; `summary.tsv` per
     participant × method × channel × stage searched and `all`: kept minutes, count, density, median measures;
     `agreement.tsv`; `detections/<participant>__<method>.tsv`; `curves/<participant>.npz`; `figures/`; `report.html`).
     Derived data of real participants: the lab folder stays on this computer, like the study. A participant or a method
     that fails is said, the others go on; each participant's recording leaves memory before the next.
   - 6.3 the results of a run (a menu of the lab folder's runs, empty with a line saying why; a run without its
     `summary.tsv`, still working or stopped, marked `(unfinished)`, never chosen first, said when chosen: a run is
     looked at while another works in a second tab of the page, its own kernel), the participants pooled
     or one of them (`Show`), drawn by one button, **Show the results** (the user's choice on 2026-12-04: nothing drawn
     before it, a new run or view takes the results away until the next click). First the **trace** of a participant
     (the one shown, or the first one kept for the participants pooled, said above it; its recording read again, kept
     while the run and participant stay), then the figures in rows (`slowwave_real_lib.FIGURE_ROWS`, the user's order;
     two side by side at half the width, `HALF_FIGSIZE`, or one on the full width): the **average detected wave** of each
     method (display reference: linked mastoids when found, else tool 2's) beside the **density per channel** (a
     topography per method, three a row, on a cap of more than 12 positioned channels); the **trough-locked
     time-frequency map** of each method; the **agreement** (for each ordered pair, the share of A's kept detections in
     the stages both search that B finds too, one to one within the tolerance; per channel and all; a square matrix, the
     column names written vertically) beside the **density** per stage; the **measures** (PTP, negative half-wave,
     slopes, trough position; a full-width row 3.8 in high). The wave and the maps are on the channel of the maps (F3,
     else the first frontal channel: the same for every participant); the methods named by their short name. The report
     keeps that order, one figure a row. The trace: the hypnogram, hypnospectrogram, one row of marks per method (the
     window's place on them: the preview's cursor, `draw_night_cursor`) and the window's trace with each method's detections (rejected ones greyed, no legend: the rows of marks name the colours),
     a window and a start slider. The trace is low-passed for reading only (`Display low-pass`: 30 Hz by default, 15, 8
     or none; the window filtered with 5 s on each side). Under it, the **signal each method ticked detects on**
     (`Detection signal of`: a checkbox per method of the run, the first one ticked; one row each, in the run's order,
     asked on 2026-12-04): the channel in that method's reference, after the high-pass at load and the detector's own
     filter and resampling, the trough of each of its detections marked at the amplitude it measured.
     `slowwave_lib.detection_signal` copies the detectors' filtering lines (YASA's band-pass from `yasa.sw_detect`), kept
     identical by `tests/test_slowwave_real_lib.py`; about 1 s per channel and method on a night, the signals of the
     channel shown kept in memory (another channel lets them go).
   - A run's tables are read back with the participant, channel and stage names as text (a participant named 117 or
     007 keeps its figures).
   - Checked by hand on the user's two examples (counts and timings only): `ICEBERG_snippet/117.edf` (3 channels, tool
     2's mastoid M, 137 epochs rejected by 8bis, five methods in 92 s with the high-pass) and
     `MemoAge_pierre/.../y_S005.cdt` (32 EEG channels, 1024 Hz read down to 256 Hz, 11.8 h, no decision of 8 / 8bis):
     loaded in 60 to 90 s (1.4 GB in memory, a 7.6 GB peak while MNE opens the Curry file, see *Curry: opening a
     recording loads it whole*), the five methods in 26 to 80 min depending on the PC's free memory, the two inventories
     (inventory + top X %, Arthur) the longest. With the high-pass, YASA (Carrier 2011) finds 75 731 waves (none
     without) and Andrillon 328 402 (2 980 without); the three others change by less than 0.1 %.

**Voila**: the figures go in Image widgets (*Cross-cutting → Voila page conventions*); nothing heavy is drawn while the
page opens (the small drawing of the mean wave only). Tests: marker `toolsw` (*How to run → Tests*).

## Recording formats

Adapted from 2026-11-06 to 2026-11-19 by `tools/plan_brainvision.md` (deleted at the end, in the git history: what was
measured on the real recordings, phase by phase; the *phase N* mentions in this file refer to it).

Every tool reads three formats through **`tools/recording_lib.py`** (`file_format`, `read_header`, `channel_table`,
`read_start_datetime`, `read_acquisition`, `read_raw`, `online_reference`, `flat_online_reference`, `eog_reference`), and
`study_files_lib.list_recordings` finds the recordings (recursive, by extension, `RECORDING_SUFFIXES = ('.edf', '.vhdr',
'.cdt')`; a name in two formats keeps the first of that order, the others are named at the scan by
`recording_conflicts_text`). A study holds one format. **A rule is deduced from the data, never from the format**: no
declared range → no `bounds_pct` and the ±500 µV display cap; DC-coupled → tool 6's high-pass ticked; an online
reference stated → recreated, left out when it would stay flat.

| | EDF | BrainVision | Curry 9 |
|---|---|---|---|
| Found by | `.edf` | `.vhdr` (never `.eeg`: Nihon Kohden uses it too) | `.cdt` (its `.cdt.dpo` beside it) |
| Header | `edf_io_lib.read_edf_header_custom` | `brainvision_lib.read_vhdr_header` | `curry_lib.read_cdt_header` (the `.dpo` text, the signal not read) |
| Channel type | transducer field or name | name, then EEG for what MNE types EEG (position, or µV) | name, then EEG for the EEG group of the `.dpo` |
| Start | header bytes 168 / 176 | `New Segment` of the `.vmrk` (None when paused) | `StartYear` … `StartMillisec` of the `.dpo`, to the millisecond |
| Physical range | yes | none | none (float samples) |
| Filters | `prefiltering` field | the `[Comment]` (optional) | not stated: tool 6's high-pass stays unticked |
| Impedances | none | the `[Comment]` | the `.dpo` (Ohm → kΩ, last measure; every EEG channel listed, an auxiliary input only with a measure) |
| Online reference | none stated | the `[Comment]`: recreated (MNE's method) | none stated |
| Signal | `read_raw_edf(include=)` + the `-0`/`-1` suffix helpers | `read_raw_brainvision`, markers removed | `read_raw_curry`, the `.ceo` markers removed, `include` in the order of the file |
| Positions | none | `[Coordinates]` | `SENSORS` of the `.dpo` (EEG group), kept into the `.fif` (tool 8's topomaps) |

**Samples that are not numbers** (2026-11-30, `tools/plan_nonfinite_samples.md`, deleted at the end, in the git history).
An amplifier records no NaN nor infinite value, and BrainVision Recorder writes none. A float format (BrainVision
`IEEE_FLOAT_32`, Curry) holds them when the file is damaged or another program wrote them, an EDF when its header is broken
(digital min = max: the scaling divides by zero). Found on a BrainVision study (2026-11-30): the copy of one nap was clean
for 26 min, then every channel NaN for 22 s, then no EEG (mostly exact zeros, values under 1e-6 µV or above 10 mV, NaN on
every channel), the break at a 4-KiB boundary of the file in the middle of a sample: a damaged copy, to copy again from its
source (size and SHA-256 compared). Left alone, such samples pass silently: a filter spreads a NaN over the channel, `NaN >
threshold` is False so no flag of tool 7 catches the epoch, the models of 3bis score what they get, tool 5 reads a NaN Light
as OFF; only tool 6 stopped, with numpy's *autodetected range of [nan, nan] is not finite*.
- `recording_lib.nonfinite_text(raw)`: None when every sample is a number, else one sentence: *samples that are not numbers
  (NaN or infinite) on 8/9 channel(s) (Fp1, C3, C4, O1, O2, …), 50.0 % of their samples, the first at 0:20:00 from the start:
  the file is probably damaged, copy it again from its source* (the first five channels named, `under 0.1 %` for a few
  samples). `check_finite(raw)` raises `ValueError` with it. The Raw is read by blocks of `FINITE_CHECK_BLOCK_S` (60 s) of
  every channel: in memory when loaded (3.6 s for 64 channels × 2.7 h on this PC), one more pass over the file otherwise.
  Every format (the rule comes from the data): on finite data nothing else changes, every output stays byte-identical.
- Called **right after a tool has loaded its data**, so its existing fatal handling applies:

  | Tool | Where | Samples that are not numbers |
  |---|---|---|
  | 6 | in the loading `try`, after `RL.read_raw(…, preload=True)` | participant failed (`<format> loading: …` in `failed_files.tsv`), the run goes on |
  | 7 | after `raw.load_data()` | participant failed (`EDF data loading: …` in `preprocessing_failed.tsv`), the run goes on |
  | 7, 0 | `edf_io_lib.read_context_raw` | no context companion, ⚠ (optional: tool 7's block `[H]`; tool 0 shows the night without them) |
  | 0 | `edf_io_lib.read_eeg_raw` (tool 2's montage), or after `raw.load_data()` (the channels ticked by hand) | the load stops with the message |
  | 3bis, 0 | `autoscoring_lib`: `_load_channels` (GSSC's EEG), `load_eog`, `read_signals` (YASA, SleepFM) | that model fails for the participant (`failed_autoscoring.tsv`), the others go on |
  | 5, 0 | `macrostructure_lib.detect_lights_from_channel`, `load_spo2_signal` | Light: the next lights source is tried; SpO2: T90 not computed, warning (§5) |
  | 2 | the re-reference test (its first 30 s loaded, since 2026-12-10) | ⚠ line naming the participant (tool 2 configures, it fails nobody; the whole night is checked by the tools that analyse it) |

  The channel checks and page 6bis read epoch by epoch: each epoch read is checked instead (*Cross-cutting → Channel
  checks*), page 6bis failing the recording. Not checked: tools 1, 1bis, 3, 4 (headers, hypnograms, events), tools 8, 8bis
  and 9 (they read tool 7's `.fif`, refused upstream), the read of the channel names alone (SleepFM's respiratory aliases).
- Tests: `test_brainvision_lib.py` (the function, lazy and loaded), `test_brainvision_chain.py` (every library read on a
  damaged nap; tool 7 fails it and preprocesses the next one), `test_autoscoring_formats.py` (the models' reads, the channel
  checks), `test_brainvision_tools.py` (tool 6 fails it and goes on; the catch-all of tool 6's loop), all on recordings
  written by hand and damaged by `brainvision_files.damage_from`.

**Curry 9 in detail** (`tools/curry_lib.py`, formerly `tools_curry/curry_header.py` + `curry_io.py`). A recording is a
set of sibling files sharing one stem: `{stem}.cdt` (float32, one sample of every channel after the other, multi-GB),
`{stem}.cdt.dpo` (plain text of named blocks: `NAME START` … `NAME END` for `key = value` pairs, `NAME START_LIST` …
`NAME END_LIST` for lists: `DATA_PARAMETERS`, `DEVICE_PARAMETERS` then `DEVICE_PARAMETERS_OTHERS` (the EEG group, then the
others: EOG, EMG, ECG, sensors), `LABELS` / `LABELS_OTHERS`, `SENSORS`, `IMPEDANCE_VALUES`), `{stem}.cdt.ceo` (native
markers, ignored for now: *Task triggers*), and the companions of any format (`{stem}_Hypnogram_Export.txt`,
`{stem}_ScoredEvents_Export.txt`: the TXT-first event chain converts its clock times against the start of the `.dpo`).
MNE needs **`curryreader`** (pip, in `environment.yml`), which reads the whole file once to open it (about 15 s for 7 GB),
then MNE reads lazily: hence the hand-written parser for what needs no signal. Impedance sentinels: `-1` not measured,
`-2` disabled. No patient field (tool 1's anonymization check does not apply; the `.dpo` still holds the recording date).
Tool 1 reports Curry in its section 1.3 with BrainVision (`format` column of `recording_notes.tsv`, `impedance_flags.tsv`).

**The Curry twins, removed** (phase 6 of `tools/plan_brainvision.md`, 2026-11-18). Tools 1, 2, 3, 4, 6, 7, 8 and 8bis had
Curry twins in `tools_curry/`, most regenerated from the EDF notebooks by string replacement (`_make_tool*_curry.py`),
frozen from phase 2. Before their removal, their reading was compared with the new reader on the two Curry recordings
of `tools/test_data_curry` (44 channels each, 32 EEG): the same channels, EEG group, sampling rate and length, start to
the millisecond, impedances, channel types, electrode positions, `meas_date`, signal (24 windows of 30 s per night,
difference 0), channel picking, hypnograms and scored events (569 and 131, onset difference 0). The deliberate
differences: the native markers of the `.ceo` (95 and 147) are no longer carried (as for BrainVision); tool 6's high-pass
is no longer ticked by default (the `.dpo` states no filter: the rule of the data); tool 1 writes `reports_inspection/`
under the names of the other formats (no more `reports_inspection_curry/` nor `_curry` suffixes; nothing is renamed in
an existing study); `include` keeps the order of the file. Tools 0, 3bis, 5 and 9, which had no twin, now read Curry
too. The tests write Curry recordings by hand (`tests/curry_files.py`): `test_curry_lib.py` (quick: header, impedances,
start, signal read back, `recording_lib`, the list of recordings) and `test_curry_chain.py` (standard: tools 1, 4, 5, 6,
7, 0).

## Planned modules (in development)

Modules still in development. The quality-overview (6), preprocessing (7) and QC-of-rejected-epochs (8) tools above are stable and were promoted out of this section.

### Order of the TODOs (agreed on 2026-11-05)

What can silently give a wrong result comes first, then what forces a full reprocess, then the features. Each item is
a section below. Update this list when an item is done.

1. *Slow-wave and spindle extraction*: the slow-wave lab is built (simulated and real recordings): the chain tool next,
   from the methods it keeps. The licence waits for it.
2. *Skip: see what changed upstream* first (a skipped participant made from former inputs is silently wrong), then *Code
   review of 2026-10-24: silent cases left* (same reason), then features: *Database organisation inferred by tool 1*, *Tool 6: keep a raw run and a prepared run side by side*,
   *Tool 2: richer context channels*, *Tool 3bis: follow-ups of the Score_EDF port*, *Standalone comparison of
   hypnograms*, *Methods text for a paper*, *Simulated recording generator in tool 0*, *Task triggers*, *Facial electrodes
   as response signals*. *Recordings exported with derived channels*
   before the first study that has some (one case is silently wrong in tool 3bis). *Near-identical channels in tools 6, 0
   and 7* once page 6bis has run on the user's large dataset (the user decides whether to keep it). *Tool 9: an (epoch,
   channel) pair left out of that channel only* (asked on 2026-12-15).
3. Between larger jobs: *English everywhere*, *Tools 1 to 4: one code cell per section*, *Voila pages: a Stop button and
   numbered report folders*.
4. After the extraction: *Clean-up before distribution*, *Distribution and licensing*, the installation tutorial.
5. Long term: *Tool 0: interactive canvas for the epoch explorer*, *Event-epoch visualizer (Phase B)*, tool 8's
   per-(epoch, channel) override. (*EDF reading of tools 2, 4, 6, 7 through `edf_io_lib`* and *A Curry twin of tool 0*
   were closed by phase 6 of `tools/plan_brainvision.md`: *Recording formats*. The *Code review of 2026-10-24* was
   closed on 2026-11-19: #10 in *Cross-cutting → Event sourcing*, #20 in §5, #8 / #16 = tool 4 reads its text export
   with `Path.read_bytes()`, #11 needed no change (read again on 2026-12-01: *Code review of 2026-10-24: silent cases
   left*). *Tool 7: band-pass phase* and *Lighter conda environments* were
   closed on 2026-11-20 by `tools/plan_bandpass_and_envs.md`: §7 *The band-pass phase* and *Conda environment*. The
   item *Comparison outputs in the SomnoLens layout* of *Tool 3bis: follow-ups* was closed on 2026-11-23 by
   `tools/plan_3bis_comparison.md`: §3bis *Section 4's outputs in the SomnoLens layout*. *Flat epochs in the comparison
   with the median channel* was closed on 2026-11-24 by `tools/plan_flat_epochs_median.md`: *Cross-cutting → Channel
   checks* and §6 *Epochs without signal*, tool 9's side noted in §9.)

Still to check by hand, not covered by the tests: a real participant table through tools 5 and 9.

### Near-identical channels in tools 6, 0 and 7 (TODO, phase 3 of `tools/plan_identical_channels.md`)

Page 6bis (§6bis) exists; whether its check also enters the chain is decided after it has run on the user's large dataset
(2026-11-24). If kept: tool 6's alert through `compare_channels` (every montage, EEG only, never a flag: additive columns
`near_identical_to`, `identical_alert`, the recorded setting `identical_cutoff_uV2`, a field of its Advanced box counted by
`settings_differences` and put back by `recorded_settings`, the text saying the choice is made in tool 7 and page 6bis names
the host), tool 0's step 5 through the same function, and an amber line above tool 7's channel editor (nothing unticked on its
own). The host stays on the page: it needs its head map and neighbourhood table to be checked, and a PSG has none. The plan
holds the details.

### Tool 9: an (epoch, channel) pair left out of that channel only (TODO, asked on 2026-12-15)

Today an epoch is rejected for every channel at once: tool 8bis's epoch rule decides per epoch, and tool 9 averages each
channel over the same kept epochs (`kept`, one mask per epoch). With up to 4 good channels and 8bis's 20 %, one flagged
channel rejects the epoch for all of them (§8bis *The epoch threshold said in channels*); with a more tolerant threshold
the artefact of that channel would enter its own averages. With the flagged pairs left out channel by channel (an epoch
kept, but flagged on C3, leaves C3's averages only), a more tolerant 8bis threshold on small montages becomes sound: the
user's idea of 2026-12-15, 40 % up to 12 channels and 20 % above. To settle in its own plan: where the pairs come from (the
methods ticked in 8bis, an additive pair table beside `_epoch_decision.tsv`; tool 8, whose per-(epoch, channel) override
is a long-term item), a minimum of epochs per channel, the per-channel epoch counts of tool 9's tables (they would differ
between channels), and the 8bis defaults by montage size once it exists.

### Interpolation of the dropped channels (TODO, asked on 2026-11-17)

No tool interpolates: tools 8 and 8bis drop a bad channel, tool 9 computes it but leaves it out of the figures and of the
group statistics (`channel_dropped`). On a cap with electrode positions (BrainVision, Curry), a spherical-spline
interpolation of the dropped channels would give full topographies and group means per electrode. A choice of method to
design in its own plan: which tool (9, as an option off by default?), per epoch or per participant, how the tables mark an
interpolated value, and never for a montage without positions (an EDF PSG).

### Recordings exported with derived channels (bipolar montages) (TODO, asked on 2026-11-19)

Anticipation, no study has one yet: a clinical recording with a low-density montage is often exported with its channels
already derived, the name saying it (`C3-M2`, `EEG F3-A2`, `E1-M2`, `Fp1-C3`, `C3-O1`). Plan: `tools/plan_bipolar_montages.md`
(questions answered on 2026-11-19). What the code does today (checked on the name functions, no recording):
- Works: tools 1 and 2 type these names as EEG and find the context channels; tool 2's re-reference is *None* by default
  and tool 7 follows it; tools 6 to 9 work channel by channel (at 12 channels or fewer the high-density path stays inert).
- Tool 3bis, contralateral mastoid: `electrode_side` reads the last digit (`C3-M2` taken as a right electrode). Without a
  mastoid channel it falls back to tool 2's *None* (right signal, misleading note). **With a mastoid also kept in tool 2,
  `C3-M2` becomes C3 − M2 − M1, silently.** Its menus and SleepFM miss `C3-M2` (plain names expected), and `E1-M2` is
  offered as an EEG electrode when tool 2 did not declare it.
- Tool 2 accepts *Average* or *Custom* on derived channels without a warning. Tool 0 pre-ticks `E1-M2` as EEG.

The rule planned: two channels are subtracted only when they share the same reference part (both plain, or both `-B`),
read on the original names; a channel no reference can be subtracted from is used as recorded and said. Tool 3bis still
offers a bipolar or ipsilateral derivation, after the contralateral-mastoid ones, tagged and warned. Every referential
study stays byte-identical. Left for a real clinical file: its channel names, tool 7's µV thresholds on short bipolar
derivations, the models' scoring on bipolar chains.

### Skip: see what changed upstream, not only the page's settings (TODO, asked on 2026-12-01)

Found on 2026-12-01 on a Curry study (MemoAge): tool 2's context channels declared again (hEOG / vEOG instead of EOG left /
right, `tools/plan_context_eog.md`), tool 7 with *Skip* ticked would have kept every `_context-epo.fif` written with the former
declaration, without a word: its comparison counts tool 2's `context_gain`, not which channel fills each role. Wanted first:
**the declared context channels in the comparison** of the tools that use them, asked like any other difference
(`ask_other_settings`): tool 7 (the `[H]` companion; record `context_channels` additively in the params sidecar, compare it in
`settings_differences`, absent = not compared), tool 3bis (`eog_declared` is already in GSSC's `_scoring_params.json` but not
compared; YASA and SleepFM record the channel used), page 6bis and tool 0 for what they leave out of the EEG.

**Audit of 2026-12-01: what each *Skip* sees of a change made upstream**, read from the code (`settings_differences`,
`stored_scoring_settings`, `preproc_fingerprint`, `aggregation_differences`, `tables_out_of_date`). ask = the run stops and
asks (*Cross-cutting → Skip + cumulative-merge*); warn = a ⚠, the participant is still skipped (tool 3bis's `made with other
settings`, tool 8's badge); **no** = skipped without a word; – = the tool does not use it.

| Change upstream | 3bis | 5 | 6 | 6bis | 7 | 8bis | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| Tool 2: the channel filling a context role (same EOG mode) | **no** | – | – | **no** | **no** | – | – | – |
| Tool 2: `context_gain` (*Divide by*) | warn | – | – | – | ask | – | – | – |
| Tool 2: an EEG channel removed from the remap | warn (its electrodes) | – | **no** | **no** | ask (kept or deselected, since 2026-12-01) | ask (fingerprint) | warn | ask (fingerprint) |
| Tool 2: an EEG channel added to the remap | warn if a model takes it | – | **no** | **no** | ask (since 2026-12-01) | **no** | **no** | **no** |
| Tool 2: another original channel behind the same harmonized name | **no** | – | **no** | **no** | **no** | **no** | **no** | **no** |
| Tool 2: the reference (`ref_channels`) | **no** with *As declared in tool 2* (the default, contralateral, does not use it) | – | – | – | ask | ask (fingerprint) | warn | ask (fingerprint) |
| Recording replaced under the same name (re-export, repaired copy) | **no** | **no** | **no** | **no** | **no** | **no** | **no** | **no** |
| Hypnogram changed under the same name (tool 3 again, corrections) | **no** | **no** | **no** | – | **no** | **no** | **no** | **no** |
| Hypnogram suffix changed | warn | **no** | **no** | – | ask | ask (fingerprint) | warn | ask (fingerprint) |
| Events: tool 4's `event_remap.json`, the declared event files, a new export | – | **no** | – | – | **no** (only the types asked for) | **no** | – | – |
| Manual annotations edited (`{id}_manual_events.tsv`) | – | – | – | – | **no** (only on / off) | **no** | – | – |
| Custom stages (`custom_stages.json`) | – | **no** | **no** | – | **no** (in the sidecar, not compared) | **no** (outside the fingerprint) | **no** | **no** |
| Lights source, participant table (tool 5) | – | **no** | – | – | – | – | – | – |
| Participant exclusions registry | – | – | warn at Scan | – | warn at Scan | warn at Scan | – | warn at Scan |
| Tool 7 run again with other settings | – | – | – | – | – | ask | warn | ask |
| A decision of tool 8 / 8bis changed | – | – | – | – | – | – | – | ask (its content) |

*(fingerprint)*: tools 8, 8bis and 9 see a change of tool 2 only once tool 7 has run again (they compare its params
sidecar, `SF.preproc_fingerprint`): until then, nothing. Tool 5 and page 6bis compare nothing: their skip gate is the presence of their per-item data and report. The preparation
tools skip by presence too: tool 1 (a report), tool 2 (a participant in the channel configuration: a recording whose
channels changed is not scanned again), tool 3 (a remapped file, off by default), tool 4 (a label already mapped).
A *warn at Scan* of the registry is carried by Run with *Skip* ticked (the tables are rebuilt), as intended.

To decide, one by one, in its own plan: what is worth an *ask*, a *warn*, or stays the user's responsibility (untick
*Skip*). Leads: the context roles first (above); the remap as `{original: harmonized}` in tool 7's comparison (the channels
removed from or added to the montage are compared since 2026-12-01, §7 *Skip and the settings*); the size and date of the recording and of the hypnogram recorded beside the outputs, compared at Run (a
checksum of a 7 GB Curry night costs a full read); tool 5 recording its sources (hypnogram, event files, event remap,
custom stages, lights source) and comparing them; `custom_stages` in tool 7's comparison and in `PREPROC_SETTINGS` (moves
every fingerprint once: decide with the user). Every new record stays additive (absent = not compared, *No record to
compare is no difference*).

### Code review of 2026-10-24: silent cases left (TODO, asked on 2026-12-01)

The review was closed on 2026-11-19 (*Order of the TODOs*). Read again on 2026-12-01 against the code, three cases are
left, none covered by a test:
- **A recording start erased by an anonymization** (the reviewer's reservation on #11). An EDF anonymized by another
  program may carry the EDF+ placeholder of an unknown start, `01.01.85 00.00.00`. `recording_lib.read_start_datetime`
  returns it as a real start at midnight, so `load_events` (tools 0, 4, 5, 7) places the clock times of the `.txt` export
  on it, silently wrong (an event at 23:30 lands 23.5 h into the recording). Tool 5 reads the start through its own
  `read_edf_header_info` (lights from the participant table, the clock columns), as wrong. Only tool 3bis treats the
  placeholder as unknown (`autoscoring_lib.recording_start`). Lead: the same rule in `recording_lib.read_start_datetime`
  and in tool 5's header read (None: the `.txt` skipped with `load_events`' existing line, the CSV / XML read instead,
  tool 5's clock times left empty), then check what shows a clock from it (tool 5, tool 8's `meas_date`, tool 0). Tool
  1bis keeps the date and time, so the files it writes are not concerned.
- **Tool 5's lights overview** (`macrostructure_lib.plot_lights_overview`): `_clock_to_hours` puts every clock time
  before noon after midnight, and its `rec_start_hour` parameter (marked *FIX #11*) is never passed. A time in bed that
  crosses noon (a nap from 11:00 to 13:30, lights on after 12:00) is drawn as a backwards bar. Display only: the metrics
  convert clock times from the recording start. Lead: lights on placed after lights off (+24 h when earlier), the unused
  parameter removed. Changes that figure only where such a case exists.
- **Failures that leave no trace** (in the spirit of #10):
  - a PSD smoothing that fails on one (epoch, channel) keeps the raw spectrum without a word (`smooth_psd_median` /
    `smooth_psd_lowess` of `preprocessing_lib` and their copies in `spectral_lib`, the fallback of
    `qc_rejected_epochs_lib.compute_psds`): tool 7's 1/f fit, tool 8's recomputation or tool 9's specparam then work on
    another spectrum than the one `psd_smoothing` records. Lead: count them and give the count (run log, additive column).
  - a tool-7 params sidecar present but unreadable is taken as absent (`qc_rejected_epochs_lib.load_params`,
    `spectral_lib.load_sidecar`): tool 8 says there is none and falls back to `DEFAULT_THRESHOLDS`, some of them perhaps
    already replaced by the file's. Lead: *unreadable* said apart from *absent*, the thresholds taken whole or not at all.

  The other `except Exception: pass` of the libraries are deliberate and commented (a BrainVision impedance comment, the
  montage clock, the file dialog, duplicated manual annotations).

### Curry: opening a recording loads it whole (TODO, asked on 2026-12-03)

Opening a Curry recording with MNE 1.13 (`mne.io.read_raw_curry`, even with `preload=False`) allocates the whole data
file for about 20 s: 7.7 GB for a 44-channel night of 11.8 h at 1024 Hz (MemoAge y_S005), freed after; reading a chunk
afterwards costs what the chunk weighs (0.2 GB for 10 min of 32 channels). Every tool that reads a Curry recording
through `recording_lib` pays it, a heavy load on a PC with little free memory. Lead: a reader in `curry_lib` that reads
the `.cdt` (float32, the channels interleaved) by blocks through a memory map, its header from the `.dpo` it already
parses, tested against MNE (same channels, same signal, same start) on the Curry recordings the tests write.

### Voila pages: the turning sign only while a step works (TODO, audit asked on 2026-12-04)

A step text (`UI.working_text`) puts the turning sign before any text written in it, unless the text ends with ✅. A
warning or an error written there turns as if something were still loading: found in the lab's 6.3 (the trace's
button before any run) and fixed there on 2026-12-04 (its text = `UI.working(...)` while a step works, a plain message
otherwise, cleared when a run is chosen).
- First scan (the pages' code searched for messages written in a step text, partial): tool 2's `check_text` receives an
  error; the lab's `lbl_add` receives errors and an ok message (`UI.msg('ok')` starts with ✅, it does not end with it:
  it turns too). Not covered: the texts beside the bars (`progress_bar`, `phase_bar`), a message passed through a
  variable, a step text left turning after a failure that writes nowhere else.
- Lead: in `working_text`, a text made by `UI.msg` (a message, not a step) gets no sign; then every page checked by hand,
  and a test in `test_ui_lib.py` (a message written in a step text does not turn).

### Voila pages: a Stop button and numbered report folders (TODO, asked on 2026-11-17)

Two changes to every page, taken out of the BrainVision plan (phases 6 bis and 6 ter) on 2026-11-19. Both touch `ui_lib` or
the output paths of every tool, so the whole test chain runs again (and the goldens are regenerated for the second).
- **Stop button beside *Run***: Voila handles no click while a callback runs. `jupyter-ui-poll` (conda-forge, works with
  ipykernel 6; to add to the environment files) would read a click on *Stop* at each progress step. The participant in progress
  is abandoned and *Skip* picks it up again (the skip gate already needs both the data and the report). The page's settings
  are greyed during the run, so none changes on the way. Built once in `ui_lib` (the button, a check at each progress call,
  disable then restore the page's widgets), then added to the pages with a long run (1, 3bis, 5, 6, 7, 8bis, 9, tool 0's
  steps). First check: a click is really read inside a button callback under Voila 0.5.
- **Report folders numbered after their tool**: `reports_01_inspection` … `reports_09_features_spectral`, to find at a glance
  the report just written. Each tool renames the former folders of a study once, at Run. To adapt: the tools that find a
  folder by its name (8bis, 9, 0), the runs of tool 7 (`reports_preproc_v2`), `tests/chaincache.py` (`TOOL_OUTPUTS`), the
  goldens and `refactor_check.py`. To decide then: whether `derivatives/` is numbered too.

### Task triggers: reading, checks, trigger-locked analyses (TODO, after the slow-wave and spindle extraction)

Research protocols run a cognitive task during the recording, and the task's triggers are stored with the signal (e.g. the
`Stimulus/S n` markers of a BrainVision `.vmrk`). A future direction of the tools, not needed soon (user request,
2026-11-06). Wanted:
- read the triggers and check their structure: count per type, positions, intervals (what MNE allows);
- epoch the signal around a chosen trigger;
- run analyses on these trigger-locked epochs;
- use the task's sensor channels recorded with the signal (e.g. finger-pressure channels on the auxiliary inputs).

It is a large piece of work, to start once at least the slow waves and spindles are implemented. Until then the triggers are
ignored: the tools adapted to BrainVision read the `.vmrk` only for the recording start and the recording pauses.

### Facial electrodes as response signals (TODO, asked on 2026-12-10)

Some protocols of the user's lab put electrodes on the face so that a lucid dreamer can answer from within the dream:
frowning (corrugator) or smiling (zygomaticus) gives a burst of muscle activity that the experimenter reads as a code (the
eye movements of the classic left-right signal are on the EOG). The open ANPHY database has such sites, `SO1` / `SO2` above
the eyes and `ZY1` / `ZY2` on the cheek bones. They are not EEG: their names are outside the 10-10 / 10-05 system, so tool 2's
scan and the channel types leave them out (§2 *Channel detection robustness*, 2026-12-10). Wanted (user request):
- **find them**: names outside the system (a list to set from the lab's montages), a context role of their own in tool 2,
  like the EOG;
- **detect the responses** in their signal (an EMG envelope over a threshold, or the eye movements on the EOG), with a review
  to confirm them, written as events (the toolkit's event files, a `Source` of their own);
- **use them as triggers**: analyses of the X seconds before a response (spectra, slow waves, spindles), which joins *Task
  triggers* above.

### Simulated recording generator in tool 0 + rework of the `test_data` defect set (TODO)

Add to tool 0 the option to generate a simulated recording and inject chosen noise / artifact types, to try the
plots of every step. Fold in a rework of `tools/generate_test_data.py` (defect files 731–738): some defects are not
what their name says. `734_dead_channel` is a ×0.01 **attenuation** of C3, not a dead electrode: the EEG is intact,
shifted by −40 dB at every frequency, so its hypnospectrogram looks normal on the per-channel colour scale (only the
dB colorbar and `std_uV` reveal it). A real disconnected electrode rather picks up 50 Hz, drifts or saturates.
Candidates: rename it (low gain), add a realistic disconnected-electrode defect, and share one set of injectors
between tool 0, `generate_test_data.py` and `tests/synthetic.py`. Renaming or regenerating these files changes the
test datasets: the goldens must be regenerated (`tests/make_golden.py`).

### Tool 6: keep a raw run and a prepared run side by side (TODO)

Follow-up of the recorded signal preparation (§6, *Recommended first run and recorded preparation*, 2026-10-18).
Today every tool-6 run writes to `reports_quality_overview/`, so a second run with a high-pass replaces the raw one
(with *Skip already processed* ticked, Run first asks: reprocess, keep or use the recorded settings). Idea: an optional
output-folder suffix (e.g. `reports_quality_overview_hp0.5`), pre-filled from the signal preparation, like tool 7's
optional output folder. To decide: whether the suffix is free text or derived from the preparation, and who reads
which folder: tool 7 picks `quality_summary.tsv` through a file chooser (any folder works), but tool 0 looks for
`reports_quality_overview/` by a hard-coded path.

### Database organisation inferred by tool 1 (TODO, audit first)

Tool 1's reading of how the database is organised (participants from the file names, the sub-folder as a group
or dataset level) was written largely by hand and needs an **audit**, then an improvement. Goal: tool 1 gives an
**overview of the folder structure and the file-naming convention** it finds, and tries to **infer the structure of
the data**: groups (sub-folders, name prefixes), several recordings per participant (nights, sessions, visits), the
companion files present per recording, and the files that break the convention. The audit lists what the current
code assumes and where it fails on real databases; the inferred structure could then pre-fill a participant table
for the later tools.
A first failure, fixed on 2026-11-19: with the groups given by `participants.tsv` or by several sub-folders, the
session step stopped the run (`count_precomp` was computed only for the groups taken from the file names). The
counts are now computed for every organisation, and the group + session step is non-fatal (a ⚠, both columns left
empty, the inspection goes on); `test_tool1_reads_the_groups_from_folders_or_table` covers both organisations.
Still to audit: one folder per participant (`sub-01/`, `sub-02/`…) is read as one group per folder.
this part could also checks the companion files (hypno, events etc), and gives warning if some are missing

### Tools 1 to 4: one code cell per section (TODO, maintenance)

Tools 1 (1,834 lines), 2 (2,026), 3 (1,692) and 4 (884) hold their whole page in a **single code cell**: the
section headers are `widgets.HTML` placed in one `VBox` at the end of the cell. Split each into one code cell
per section, like tools 5 to 9 (imports, shared state and helpers in the first cells), so that a section's code
is easy to find and to update. Nothing changes for the user: the page already shows every section header from
the start (user decision, 2026-10-29: kept out of the display harmonization, worth doing for later updates).
Prove the split output-neutral (`tests/refactor_check.py`, `tests/outside_chain.py
1 3`, `test_tools_1_3_4.py`). Best done after the display harmonization.

### Tool 2: richer context channels (several EMG, ECG) (TODO)

Tool 2's context-channel section (*Section 3*, §2) declares six slots per channel configuration: `eog_left`,
`eog_right`, `eog_horizontal`, `eog_vertical` (the bipolar hEOG / vEOG, done on 2026-11-30, `tools/plan_context_eog.md`),
`emg`, `ecg`. Still wanted (user request, 2026-10-29, its own task):
- **EMG by site**: chin, arm, leg, with the possibility to add more EMG channels, and `(none)` for each absent one;
- **ECG**: a similar mechanism if the usual set-ups need it (check the classical montages: one lead or several).

Constraints: the `context_channels` block of tool 2's channel configuration stays **additive and backward
compatible** (an existing `emg` is read as the chin EMG; JSONs without the new keys stay byte-identical);
`detect_context_channels` needs site rules (e.g. `chin|menton` → chin, `leg|jambe|tib|LAT|RAT` → leg,
`arm|bras` → arm), checked on real exports; every consumer is reviewed: tool 7's `[H]` companion (role labels
`EOG-L` / `EOG-R` / `hEOG` / `vEOG` / `EMG` / `ECG`, per-role display filters), tool 8's context traces (`DISPLAY_SCALE_UV`,
`CTX_COLOR`), tool 3bis (its models take the chin EMG), tool 0's explorer.

### English everywhere: harmonize the language of every tool (TODO)

Project rule: every user-facing string is in English. Some tools still show French. Found on 2026-10-19 (quick
search, to be completed by a full audit):
- **Tool 2** (`2_select&remap_channels_edf_voila.ipynb`, ~20 lines): the channel-selection
  messages, e.g. `4 / 12 sélectionnés`, `Sélections enregistrées dans :`, `config. 1 (n=1): 4 canaux choisis =>`.
  They show on the poster's tool-2 screenshot: retake it once fixed.
- `tools/check_hypno_config.py`: its messages (`fichier`, `Erreur`).
- Code comments in French in tools 6 and 7 (e.g. tool 7's `[B]` / `[H]` blocks). Not user-facing, but worth translating at the same time.

Audit scope: every Voila notebook, the `tools/*_lib.py` libraries (messages, HTML reports, figure labels) and the batch
`.py` scripts. Leave alone: the French parsing vocabulary (Compumedics French exports, `FRENCH_EVENT_RULES`) and the
archived `tools/jupyter_notebook/` versions (frozen). Check the tests that match message text, and the goldens if an
HTML report changes.

### Tool 0: interactive canvas for the epoch explorer (TODO)

Tool 0's explorer redraws static matplotlib PNGs (fast, reliable under Voila, easy to embed in the inspection
report), so it has no mouse interaction. A canvas would add **click-to-seek** on the navigator, **zoom / pan** on
the montage without a redraw, and **annotations drawn with the mouse** (written like the current ones, to
`{file_id}_manual_events.tsv` beside the recording). Candidate backends: `ipympl` (least change from the current
matplotlib figures; click events and pan / zoom; occasionally flaky under Voila, harder to snapshot) or Plotly
(fully interactive, shape drawing; heavy, slower first render on dense montages). Constraints: usable under Voila,
navigation as fast as now (keep the static PNG as a fallback toggle), the backend added to the environment files.

### Slow-wave and spindle extraction (TODO)

A new feature tool for the sleep microstructure: detection of slow waves and spindles. It comes before the distribution:
the licence step waits for it (user decision, 2026-11-02).

**The slow-wave lab comes first** (*Tool descriptions → Lab: comparing slow-wave detectors*, built 2026-12-01 → 12-03):
it compares the detection methods on simulated recordings whose waves are known, then on a study's real recordings,
and decides which methods and which values the chain tool offers. Its library `slowwave_lib.py` (detectors, rules,
catalogue) is meant to be the chain tool's.

Before designing the chain tool, discuss feature by feature how it uses tool 7's preprocessing (filters, re-reference,
resampling, epoching, flagging) or does without it: a detection may have its own signal needs, so do not assume it
starts from `_all-epo.fif` as tool 9 does (user request, 2026-11-05).

### Slow-wave lab: follow-ups (TODO)

- **Calibrate the generator on real nights**: done on 2026-12-14 on ANPHY (version 4, *The generator* above,
  `tests/slowwave_calibration.py`). Left: other nights (older adults, a PSG montage) through the same script; whether the
  measures of the real mode (section 6) should give the calibration's figures for a study.
- **Where the slow waves start** (asked 2026-12-02): the origin of the global waves is a setting since version 4
  (`sw_origin`, a midline electrode) and by stage their spread around it (`origin_sd_lr_cm`, `origin_sd_ap_cm`). Left: a
  region for the local ones (frontal, central, parietal, occipital).
- **A slow-wave shape closer to physiology** (asked 2026-12-02, reference: Andrillon et al. 2021, Fig. 2a-b, the average
  wake and sleep slow waves and their topographies): version 4 narrows the trough (`sw_sharpness`) and moves the positive
  peak (`sw_pos_peak`); on the real nights the positive deflection before the trough comes from the waves before it (in
  N3 the waves come in trains: the generator gives it so, its average waves match the real ones); in N2 it is small (+5
  µV before a trough of −160). Left: the wake slow waves (small and sharp, a brief positive peak right before a fast
  descent, a central topography), and whether an isolated wave needs a positive phase of its own before its trough.
- **A sweep of the amplitude of every stage** (version 4): the laws by stage are cells of a table, not swept; a factor on
  every median PTP (as the blocks' amplitude factor, for the whole night) would sweep the age effect.
- **What the calibration did not reproduce** (*The calibration on real nights* above): a duration that follows the
  amplitude (the medium waves shorter than the large ones: a correlation between the log PTP and the half-waves, per
  stage, would bring Arthur's threshold in N2 down), a share of slow spindles per stage, a map flatter at the front, a
  density of the N2 waves that rises near N3 (by hand today: two N2 blocks).
- **An algorithm editor**: every parameter of a detector and of a rule (filter type and order, resampling, ...), beyond
  the thresholds and bands of the Values boxes (asked 2026-12-02).
- **Sweeps over a cell of the stage background table** (the sweep menu takes the single settings only).
- **A help panel for the background table** (2.4, asked on 2026-12-15, after the one of the slow-wave table): a
  stage's spectrum marked (the 1/f slope, its bend at 12 Hz, the floor, the rhythms, the spindles) and one line per
  row.
- **Spindles**: the generator already writes discrete spindles; putting their times in the ground truth would let the
  same lab compare spindle detectors. With it, **spindle / slow-wave coupling** (decided 2026-12-01): a share of the slow
  waves carrying a spindle at a set delay after the trough. In real sleep the spindles gather on the up state that follows
  the trough (Mölle 2002, Staresina 2015) and the coupling changes with age (Helfrich 2018); the trough-locked
  time-frequency map would show it (flat in the spindle band today: the spindles are placed at random).

### Slow waves on bipolar derivations (TODO, decided 2026-12-01)

The absolute thresholds (Carrier, Massimini, AASM's 75 µV) were set on referential derivations (mastoid). A slow wave is
spatially broad: a bipolar derivation between two neighbouring electrodes keeps only their difference, so the wave is
much smaller, and its polarity depends on which electrode sees it more. The team's Thomas4Carl script applies YASA's
40 / 75 µV to `F3-C3`, `C3-O1`, `C3-T7/T3`, ...: most waves are missed, differently on each derivation. To do once the
user has looked at such data (with *Recordings exported with derived channels* above):
1. If the file allows a referential derivation (a mastoid sharing the reference part, the rule of
   `tools/plan_bipolar_montages.md`), use it with the usual thresholds.
2. Otherwise: detect on the longest antero-posterior chain, rebuilt exactly by summing the chain (`F3-C3` + `C3-O1` =
   `F3-O1`); no transverse derivation (polarity uncertain); a relative rule instead of absolute thresholds; a note that
   densities and amplitudes compare only within a study using the same montage.
3. A bipolar option in the lab's generator to choose that relative rule, then a copy of Thomas4Carl's script with it,
   beside the original in `tools/example_slowwave_scripts/`.

### Bernardi 2018 on high-density montages (TODO)

Bernardi et al. 2018 classify the slow waves by their spatial extent (type I / II waves), which needs high-density EEG.
Not in the lab's first version; its 32-electrode montage (local and global waves) will be the test bench.

### Distribution and licensing (TODO)

From the rename to SomnoLens (`tools/plan_rename_somnolens.md`, deleted once done on 2026-10-29: see the git
history). Nothing is decided yet unless stated.
- **The name**: checked on 2026-10-14, no scientific tool is called SomnoLens (GitHub, PyPI, npm, web).
  somnolens.com belongs to a photography site, and "somnolens" is a common word (sleepiness in Danish, Swedish
  and Norwegian): always write "SomnoLens" next to "EEG" or "sleep". Left: a trademark check (TMview for the EU,
  INPI for France) before an official release, and optionally a domain name (.org / .io / .fr to check).
- **GitHub**: https://github.com/YvanNed/SomnoLens was created on 2026-10-16 with a descriptive `README.md`
  (older than this folder's of 2026-10-29: sync it at the distribution step) and a provisional **BSD-3** licence.
- **Licence, to confirm with ICM's legal / technology-transfer office**: an employee's code in principle belongs
  to the employer. Ask who holds the copyright (the `Copyright (c) …` line of `LICENSE`) and whether a licence is
  imposed (French research bodies often recommend **CeCILL-B**, the BSD-like licence written for French law).
  Have the dependency points below reviewed at the same time. **When**: once the tools are more stable and the
  slow-wave / spindle extraction is implemented (user decision, 2026-11-02).
- **Dependencies' licences, before distributing the autoscoring** (checked on GitHub on 2026-10-16): MNE-Python,
  YASA, Voila are BSD-3, specparam and edfio Apache-2.0 (all compatible with BSD-3).
  - **GSSC (tool 3bis) is AGPL-3.0**: strict copyleft, use over a network included. SomnoLens can stay BSD-3 while
    GSSC is a dependency installed separately, but whoever distributes SomnoLens *with* GSSC must apply the AGPL
    to the whole. `autoscoring_lib.gssc_combination_logits` reproduces GSSC's scoring loop (§3bis): if that counts
    as a copy of their code, the file itself falls under the AGPL. Isolate it (optional module) or license it apart.
  - **SleepFM (tool 3bis)**: code and weights under **CC BY-NC 4.0** (non-commercial use). SomnoLens does not
    redistribute them (downloaded from the official repository at first use, `sleepfm_lib`): say so in tool
    3bis's documentation.
  - Still to check: the other packages of the full install (torch, `einops`, `loguru`, `pyyaml`), and
    Score_EDF's if its standalone version is distributed.
- **How to distribute** (today the tools live inside the team's `Dream-Toolkit` repository, which is neither a
  usual nor an intuitive way to get them). Options to compare:
  - a dedicated `SomnoLens` repository, split out of `Dream-Toolkit` **with its history** (`git subtree split`),
    referenced from the team repository (submodule or a plain link);
  - an installable package (`pip install somnolens`) with a command that opens a menu of the Voila tools, the
    test data and archives left out. **PyPI**: the name `somnolens` is free, but a name cannot be reserved with an
    empty package (PEP 541: an unused name can be handed to someone else). Take it by publishing a first real
    version, even a small one (e.g. the EDF header inspector), the day the distribution is decided;
  - a one-click Windows install for non-programmers: a `.bat` that creates the environment and launches tool 1,
    alongside the tutorials.

### Clean-up before distribution (TODO)

From an audit of 2026-10-29 (tracked files, saved notebook outputs, the folder's git history). To do before the
first release, whatever the distribution route; re-run the tests of every tool touched.
- **The unicorn goes**: in tool 5bis, `SHOW_UNICORN`, `UNICORN_GIF_NAME`, `_find_unicorn_gif()` (setup cell) and
  `out_unicorn` / `show_unicorn()` (Validate), then `tools/images/unicorn_wink.gif` (162 KB), its §5bis sentence,
  its tree mention and the CLAUDE.md reminder (*the unicorn GIF on Validate is deliberate*). The local script that
  drew it (`tools/images/_make_unicorn_gif.py`) is not versioned: just delete it.
- **Saved outputs in the notebooks**: tool 1 (one of them a `FileChooser` showing this machine's path) and
  tool 2. Clear every output, and add a quick test that fails when a tracked tool notebook has outputs.
- **Internal names in user-facing text**: done with the display harmonization (2026-10-30): the intros of tools 1
  and 2 and tool 1's comments no longer name the internal databases (the last one, in a Curry generator, went with
  `tools_curry/` in phase 6).
- **Parameters kept for the Curry twins, now unused**: `ui_lib.progress_bar(width=)` and `qc_rejected_epochs_lib`'s
  `table_rows` / `DEFAULT_TABLE_ROWS` (no caller passes them since phase 6). Remove them with the next change to these
  libraries: alone, they would rerun the whole test chain for nothing.
- **"…or ask Yvan."** in the error messages of tool 1 (Voila ×4, `1_inspect_edf_perdataset.py` ×3): point to the
  project's issue tracker or contact address once decided. The `@author: yvan.nedelec` headers of the three
  scripts can stay (authorship), or move to an `AUTHORS` / `CITATION.cff` file.
- **`tools/check_hypno_config.py`**: the legacy script that preceded tool 3 (§3, "kept for reference") holds a
  personal path to a study folder and French messages: delete it.
- **Left out of the distribution**: the archives `tools/old/` (30 successive versions of tool 2, personal paths
  inside) and `tools/jupyter_notebook/` (frozen), which stay in Dream-Toolkit's history; the plans kept as
  references (`tools/plan_3bis_autoscoring.md`, `plan_9_spectral_features.md`, `plan_score_edf_standalone.md`,
  in French), once their open points are in this section; `tests/score_edf_equivalence.py`, a one-off validation
  of the port that needs `../Score_EDF` (outside the folder), or keep it with a skip when Score_EDF is absent.
- **Developer documents**: decide whether `SPEC.md` and `CLAUDE.md` ship as developer documentation. If they do,
  strip what is about this machine or the lab (CLAUDE.md's *Operational notes (this machine)*, colleagues' first
  names, study names and night numbers in SPEC's validation notes).
- **Links outside the folder**, broken by a split: `README.md` → `../../README.md` (Dream-Toolkit), SPEC's
  `python/Score_EDF/…` references.
- **`tutorials/1_install_python.docx`**: it cites an internal IT document (DSI `migration-to-miniforge.pdf`) and an
  author / date line. (Done on 2026-11-23: the SSL workaround uses `ssl_verify truststore` in a note for institutional
  networks, the light / full install and the fallback to the light one are in, the stale Jupyter / Spyder passages
  are gone.)
- **A `LICENSE` file** in the folder (today only on GitHub), once the licence is settled (*Distribution and
  licensing*).
- **Only what git tracks is distributed**: the folder also holds untracked files that must never leave the lab
  (real PSG in `tools/test_data/`, `tools/ICEBERG_snippet/`, `tools/generate_739_not_anonymized.py`, colleagues'
  scripts, `.claude/`). Never share a copy of the folder (zip, OneDrive link): a clean clone or the subtree split.
- **The git history**, if the split keeps it: no data file was ever committed (deleted files are notebooks,
  synthetic goldens, scripts, plans, `README.docx`), but 12 commits add or remove a personal path (mostly the
  archives) and the 55 notebooks deleted since may hold old saved outputs. Scan it (`git log -G` for paths and
  participant identifiers) before publishing; rewrite it (`git filter-repo`) or publish without history if needed.
- Covered elsewhere: French messages (*English everywhere*); done: developer-only packages out of `environment.yml`
  (*Conda environment*, 2026-11-20), the look of the tools (*Cross-cutting → Voila page conventions*).

### Tool 3bis: follow-ups of the Score_EDF port (TODO)

Left out of the port of 2026-10-27 (`tools/plan_score_edf_fixes.md`, deleted once done: see the git history).
- **Speed** (plan 3.1, 3.5, 3.6; measured on night 100: 89 s for the three models, reading is not the bottleneck):
  one EDF read per night shared by the models (today one read of its own channels per model); torch's thread count
  and SleepFM encoder batches > 1 (memory to watch); YASA scored in parallel across nights.
- **SleepFM's respiration**: score with the RESP modality masked (its staging head takes a mask per modality) on our
  nights; if the stages hold, RESP is not needed. Only if SleepFM proves clearly better on our data **and** another
  database has respiratory names it does not recognise: optional RESP menus in tool 2's `context_channels`
  (additive block, omitted when empty). EOG / EMG / ECG must keep coming from tool 2, never from SleepFM's own name
  list (it files `Pleth` among the EMG).
- **SleepFM on a night longer than 11.4 h** (found on 2026-11-30): its staging head takes at most 8196 steps of 5 s, so a
  whole night above 8196 × 5 s fails (`RuntimeError: The size of tensor a (8460) must match the size of tensor b (8196)` on
  the 11.8-h Curry night y_S005), and tool 3bis does not score it. To decide: score the night in overlapping windows of at
  most 11 h, or limit it to the expert's scored window, said in the report.
- **Tool 0's step 3**: offers GSSC only; YASA and SleepFM could be added (same `autoscoring_lib` functions).
- **Standalone Score_EDF** (autoscoring without the SomnoLens pipeline): draft plan `tools/plan_score_edf_standalone.md`
  (rebuild it on 3bis's libraries, raw hypnograms, channel aliases, one-click install).

### Standalone comparison of hypnograms + rescoring of the disagreements (TODO)

User request, 2026-11-05. A standalone notebook that takes two or more hypnograms of the same recording (several
scorers, a scorer and a model, two models), finds the epochs where they disagree and reports the metrics of Anderer et
al. 2023 (*Overview of the hypnodensity approach to scoring sleep for polysomnography and home sleep testing*,
Frontiers in Sleep 2, doi:10.3389/frsle.2023.1163477). Ideally it then shows those epochs, so that they can be rescored
on the spot.

- **Disagreements**: per epoch, each hypnogram's stage and whether they all agree. The list of the disagreeing epochs,
  which stages they oppose, and where they fall in the night.
- **Metrics on the stages** (list taken from the article on 2026-11-05, to check against it when planning): pairwise
  agreement (% of epochs), Cohen's kappa overall and per stage, F1, Matthews correlation, complete agreement (% of
  epochs on which all hypnograms agree), majority-vote consensus (ties broken by weighting each scorer by their kappa
  against the others), any-match agreement (a model counts as right when it matches at least one scorer).
- **Metrics on a hypnodensity**: built per epoch from the share of hypnograms giving each stage, or the model's
  probabilities when tool 3bis wrote them. Ambiguity `100 × (1 − p_MAX)`, ambiguous epoch `p_MAX ≤ 0.95`, continuity
  `100 × (1 − |p_MAX(i) − p_MAX(i+1)|)` for adjacent epochs of the same class, stable NREM / REM (two adjacent epochs
  above 0.95), ICC between the probability curves, average cosine similarity. **Trap**: with hypnograms alone
  `p_MAX` is a share of votes, so with two of them it is 0.5 or 1, and below 21 hypnograms `p_MAX ≤ 0.95` only means
  "not unanimous".
- **Sleep parameters**: TST and time in each stage per hypnogram, then paired t-tests and ICC between hypnograms
  (several nights needed).
- **Rescoring (optional, needs the EDF)**: the metrics need only the hypnogram files. Navigate from one disagreeing
  epoch to the next, each hypnogram's stage shown, and save a new hypnogram. Inputs are never overwritten.

Already in the toolkit: `autoscoring_compare_lib` (`read_expert`, `align_manual_hypnogram`, `compute_agreement`,
`plot_confusion_matrices`), but always against one reference hypnogram, while here no hypnogram need be the reference.
`edf_io_lib.hypno_length_status` (hypnogram lengths). `qc_rejected_epochs_lib.plot_epoch_montage` (fixed clinical
scales). Tool 0's explorer: **Next disagreement**, **Use GSSC's stage**, the stage buttons and keys, `guard_unsaved`,
`_rescored.txt` + `_rescore_log.tsv` (§0), against GSSC only and inside the tool-0 page.

To decide: how standalone (a page of `tools/` with `ui_lib` and the toolkit's libraries, or independent of SomnoLens
with its own minimal environment, like *Standalone Score_EDF* above; without a study, no `hypnogram_rescored` entry
in the names registry); which label formats (tool-3 labels only, or raw exports through a mapping) and how MT,
custom and unscored epochs count; hypnograms of different lengths or start times; which hypnogram the rescoring
starts from; whether the rescorer sees who gave which stage (blind adjudication or not); several nights (database
tables and figures, the group statistics); whether it shares tool 3bis's metrics (since 2026-11-23 Section 4 has
accuracy, κ, MCC, F1 per stage, macro-F1 and balanced accuracy per night and pooled, from `autoscoring_lib.agreement_metrics`,
always against one reference hypnogram).

### Methods text for a paper (TODO, asked on 2026-11-23)

User request, during `tools/plan_3bis_comparison.md`. A notebook (or another form, to think about) that gathers, for a
study, the essential points to write in a paper's methods section, from what the tools already record: the params
sidecars and `_scoring_params.json` (filters and their phase, notch, epoch length, rejection methods and thresholds,
reference, models, their versions and channels), the decision rules (tool 8bis's channel and epoch percentages, tool 8's
manual review), the participant exclusions and their reasons (`participant_exclusions.tsv`), the counts (participants,
nights, epochs kept and rejected per stage), tool 5's conventions (lights source, MT and custom stages), tool 9's spectral
settings (PSD method, bands, specparam model), tool 3bis's agreement conventions (macro-F1 over the stages the expert
scored, single-stage nights, pooled and per-night metrics) and the package versions of the environment, with the
references to cite.

To decide: which tools and which values; a list of values or drafted sentences to adapt; one page for the whole study or
a section in each tool's database report; a run whose settings differ between participants (say it, never average it);
the output format (Markdown or HTML, in English).

### Event-based epoch rejection (Phase A): **implemented in tool 7**

Promoted out of this section: the **"Event overlap"** rejection method is now part of `7_preprocessing_voila.ipynb` (Section 2 → *Epoch rejection*). See the tool-7 description above for the UI, the `event_remap.json` chooser + auto-detected `Event CSV suffix`, the "Count affected epochs" button, and the additive `flag_event` outputs. (Tool 0's step 6 will run it through `preprocessing_lib`, plan phase 5.)

### Event-epoch visualizer (Phase B)

Helps decide whether a given event *type* is worth feeding into Phase A. Would extend tool 0's epoch explorer (which already draws the scored-event onsets read by `edf_io_lib.load_events()`):
- an **event-type filter** on the navigator: "jump to next/previous epoch overlapping event type X", with a per-type count.
- a per-type **accept/reject decision** widget that writes a small `event_type_decisions.tsv` feeding Phase A's default selection.

### Interactive QC of rejected epochs (Phase 2b): **implemented as tool 8**

Promoted out of this section: implemented as `8_reject_manually_voila.ipynb` (+ `8_reject_manually_batch.py`, `qc_rejected_epochs_lib.py`), see the **tool-8 section above**. It loads `{file_id}_all-epo.fif` (+ optional `{file_id}_preprocessing_params.json`), lets the user navigate flagged epochs and override the whole-epoch keep/reject decision, and saves it as epoch / channel decision tables (formerly a `{file_id}_clean-epo.fif`). **Done**: optional EOG/EMG context in the per-epoch view, declared once in tool 2 (`context_channels`), persisted by tool 7 as `{file_id}_context-epo.fif`, and shown behind the "Show EOG/EMG context" toggle (see the tool-7/tool-8 sections above). **Possible follow-up**: a per-(epoch, channel) override if a future tool-7 run persists the channel-level mask.

### Test data infrastructure

`tools/generate_test_data.py` produces controlled-defect EDF files from a clean baseline (`tools/test_data/73.edf`). It uses the channel list from `tools/test_data/config_param/remap_reref_persubject.json` to keep only the relevant EEG channels (currently `A2, C3, Fp1, O1`), making each output ~110 MB. Each generated file injects **one** defect on a specified channel. A `combined` file mixes three defects on different channels for integration testing.

Each defect file is given a unique participant-like ID (731–738) so that `2_select&remap_channels_edf` does not group them all under participant `73`. The ID mapping is defined in `DEFECT_IDS` in `generate_test_data.py`. The script also writes entries for each generated file into `config_param/remap_reref_persubject.json` (copied from the `73` entry).

| Output file (`tools/test_data/`) | Channel | Injected defect | Expected detection |
|---|---|---|---|
| `731_clipping.edf` | Fp1 | Hard clip at ±75 µV | `hist_extreme_pct > 1.0%` |
| `732_combined.edf` | Fp1+C3+O1 | flat (Fp1) + drift (C3) + line noise (O1) | multiple metrics |
| `733_dc_drift.edf` | C3 | Sigmoidal +50 µV baseline shift, width 30 min | `bimodal_distribution` |
| `734_dead_channel.edf` | C3 | Whole channel scaled by 0.01 | `flat_pct > 3.5%` + `std_uV < 5 µV` |
| `735_flat_segment.edf` | Fp1 | 30 min of near-zero signal mid-recording | `flat_pct > 3.5%` |
| `736_line_noise.edf` | O1 | 50 Hz sinusoid, 50 µV peak-to-peak | `spectral_line_50hz` |
| `737_movement_bursts.edf` | Fp1 | 10 bursts (±300 µV, 2–5 s each) | `peak_to_peak_rejection_step2` |
| `738_quantization.edf` | C3 | Coarse quantization to 16 levels over ±200 µV | `multimodal_distribution` |

Each output also has copied companion files (`*_Hypnogram_Export.txt`, `*.edf.XML`, `*_event_xml.csv`). Ground truth is recorded in `tools/test_data/test_data_manifest.tsv`. File `100.edf` is kept as-is as a real-world fixture (naturally multi-peak histogram on Fp2). File `8_N1.edf` serves as a second clean-baseline sanity check.

Run with `python tools/generate_test_data.py` (idempotent: pass `--force` to regenerate). EDF files are written using `edfio.EdfSignal()` and `edfio.Edf()` directly.

The pytest suite (*How to run → Tests*) uses `731_clipping`, `734_dead_channel`, `736_line_noise` and
`737_movement_bursts` as its **real** dataset (copied to a temp folder, with its own M2-referenced config,
`event_remap.json` and a `participants.tsv` giving them different ages, since the four nights derive from
the same recording and share every sleep metric), and reuses this script's injectors (`inject_clipping`,
`inject_dead_channel`, …) to build its **synthetic** twins of these four files (`tests/synthetic.py`, clipping
at ±50 µV there because the synthetic EEG is a little smaller). The headers of 731–738 are anonymised (`X X X
X`, 01.01.85) but the signal is a real person's: these files are never versioned. `73.edf` itself keeps its real
recording date.
