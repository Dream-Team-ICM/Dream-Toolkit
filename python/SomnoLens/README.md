# SomnoLens

**SomnoLens** is a sleep EEG toolkit that takes a database of overnight polysomnography (PSG) recordings from
the export to analysis-ready measures: it checks the files, harmonizes channels, hypnograms and scored events,
scores sleep automatically, computes the sleep macrostructure, reviews signal quality, preprocesses the EEG and
rejects artefacted epochs, then extracts spectral features.

It is written for **sleep researchers**: every tool is a point-and-click app in the web browser
([Voila](https://voila.readthedocs.io/)), no programming is needed. Recordings are read in **EDF** (the most common
format in clinical settings), **BrainVision** and **Curry 9** (see *Recording formats* below).

SomnoLens is part of the [Dream-Toolkit](../../README.md) repository. It was called `Inspect_EDF` until October
2026, after its first tool.

## The tools

Each tool is one app in `tools/`. Run them in this order (tool 0 and the "bis" tools are optional):

| # | App | What it does |
|---|---|---|
| 0 | `0_live_explore_1file_voila.ipynb` | One participant through the whole pipeline, one tab per step: to diagnose a recording or to learn the tools |
| 1 | `1_inspect_edf_voila.ipynb` | Checks the EDF headers of the whole database, without loading the signal: montage consistency across participants, sampling rates, filters, units, inverted polarity, clipping risk, resolution, header anonymization. Batch versions: `1_inspect_edf_perdataset.py`, `1_inspect_edf_perparticipant.py` |
| 1bis | `1bis_anonymize_edf_voila.ipynb` | Writes anonymized copies of EDF files (header identity fields only, the signal stays byte-identical, originals untouched) |
| 2 | `2_select&remap_channels_edf_voila.ipynb` | Selects the channels to analyse, harmonizes their names and reference across participants, declares the EOG / EMG / ECG channels |
| 3 | `3_remap_hypno_voila.ipynb` | Harmonizes the sleep stage labels of the hypnograms to the AASM ones (W, N1, N2, N3, R), custom stages allowed |
| 3bis | `3bis_autoscoring_voila.ipynb` | Automatic sleep scoring with three published models (GSSC, YASA, SleepFM), and their agreement with the expert hypnogram |
| 4 | `4_remap_events_edf_voila.ipynb` | Harmonizes the labels of the scored events (apneas, arousals, leg movements...) to one vocabulary |
| 5 | `5_compute_sleep_macrostructure_voila.ipynb` | The classical PSG report per recording: TIB, SOL, TST, WASO, sleep efficiency, stage latencies and durations, AHI, PLM and arousal indices, optionally ODI and T90 |
| 5bis | `5bis_exclude_sleep_macrostructure_voila.ipynb` | Shows each metric's distribution across the database and excludes participants on criteria (e.g. AHI > 15) |
| 6 | `6_quality_overview_voila.ipynb` | Signal-quality overview per channel: amplitude distribution, flat or clipped signal, line noise, hypnospectrogram |
| 6bis | `6bis_identical_channels_voila.ipynb` | Finds the EEG channels that record the same signal (an electrode bridge, a short, an electrode picking up another site), which electrode of each group records its own site, the bridges between neighbouring electrodes and the pairs between distant ones, and the channels that recur across the recordings |
| 7 | `7_preprocessing_voila.ipynb` | Filtering, re-referencing, epoching, and flagging of artefacted epochs per channel (amplitude, gradient, flat signal, 1/f fit quality, scored events) |
| 8 | `8_reject_manually_voila.ipynb` | Reviews the flagged epochs one by one and decides which to reject (batch report: `8_reject_manually_batch.py`) |
| 8bis | `8bis_reject_automatically_voila.ipynb` | The automatic alternative to tool 8: drops the globally bad channels first, then rejects the epochs |
| 9 | `9_spectral_features_voila.ipynb` | Spectral features on the kept epochs: band powers, aperiodic (1/f) and periodic components |
| Lab | `lab_slowwave_detectors_voila.ipynb` | Outside the chain: compares slow-wave detection methods on simulated recordings whose waves are known, then on the participants of a study (how the methods agree, what they find), to choose the ones the coming slow-wave tool will offer |

Rejected data (excluded participants, rejected epochs, dropped channels) is never deleted: it is computed, flagged
in the tables, and left out of the group statistics and figures only.

Every tool writes **tables** (TSV, for analysis) and **HTML reports** (to read). A "Skip already processed" option
lets a tool run again on a growing database without redoing the participants already done.

### Recording formats

Every tool reads three formats: **EDF** (`.edf`), **BrainVision** (`.vhdr` + `.vmrk` + `.eeg`) and **Curry 9** (`.cdt` +
`.cdt.dpo`). A study holds one format; the tools find the recordings by their extension in every subfolder of the
study folder.

## Installation

The tools run in a [conda](https://conda-forge.org/) environment named `somnolens`. The step-by-step guide for
Windows, with screenshots, is `tutorials/1_install_python.docx`. In short:

1. Install [Miniforge](https://conda-forge.org/download/).
2. From this folder, create the environment, light or full:
   ```bash
   conda env create -n somnolens -f environment.yml         # light (about 1.3 GB)
   conda env create -n somnolens -f environment-full.yml    # full (about 2 GB)
   ```

- **Light**: every tool. Automatic scoring (tool 3bis) runs with YASA alone.
- **Full**: light + the two other scoring models of tool 3bis, GSSC and SleepFM (they need PyTorch). A light
  environment becomes full with `conda env update -n somnolens -f environment-full.yml`.
- `environment-dev.yml` (full + the test suite) is for developers.

The package versions are pinned and refreshed deliberately, between two studies: a study is processed from start to
end with the same versions.

SleepFM's model files (about 29 MB) are not part of the environment: tool 3bis downloads them from the official
repository the first time, and checks them.

## Quick start

```bash
conda activate somnolens
cd path/to/SomnoLens/tools
voila
```
It opens a web browser where you can open each tool by simply clicking on it.

To launch a single tool from the `SomnoLens` folder, use:
`voila tools/<app>.ipynb` (quote the names that contain a `&`:
`voila "tools/2_select&remap_channels_edf_voila.ipynb"`). Launch Voila from `tools/` or from
`SomnoLens/`, not from another folder: each holds a `voila.py`, which keeps a page from staying on its loading screen on
Windows.

### The study folder

Every tool first asks for the **study folder**: the folder that holds your recordings (in any sub-folder tree)
and receives the outputs. Always pick this same folder, never `data/`. It is the only thing to pick: each tool finds
the files it needs in it, lists them with where each comes from and says which tool to run when one is missing
(*Choose another…* on a line picks another file by hand).

```
my_study/                      <- pick this folder in every tool
├── data/                      <- recordings + their companion files (hypnogram, scored events)
├── config_param/              <- choices saved by tools 2, 3, 4 + the participant exclusions
├── derivatives/               <- data written by the tools (epochs, decisions, features), one folder per step
├── reports_inspection/        <- tool 1's report
└── reports_<step>/            <- one HTML report folder per tool
```

Each tool remembers the study folders you picked: under the folder picker, **Recent studies** gives them back in one
click (the list belongs to your Windows account and stays on this PC). For a study far from the toolkit, copy its path
from the Windows Explorer address bar and paste it in **Or paste a path**: it also reaches a network share
(`\\server\share\...`) that is not mapped to a drive letter.

Keep the study path short: Windows limits paths to 260 characters.

To run the analyses with other parameters and keep what exists, tick **New version** in tool 7: it writes
`preproc_epo_v2`, and tools 8, 8bis and 9 follow with their own `_v2` outputs. Nothing to rename by hand.

### Before the export: tutorials

The other guides in `tutorials/` cover the export from Compumedics Profusion: creating an EEG montage
(`2_create_EEG_montage_Profusion.docx`), exporting EDF files with it (`3_export_edf_withmontage_Profusion.docx`)
or by hand (`3bis_export_edf_manually_Profusion.docx`, not recommended).

## Planned

- **More feature tools** after tool 9, on the same skeleton: sleep microstructure such as spindles and slow waves.
- **Easier distribution**: a dedicated repository, an installable package with a menu of the tools, a one-click
  Windows installation.
- **Tool 1** inferring the organisation of the database (groups, nights, missing companion files).
- **Tool 0**: an interactive epoch explorer (click, zoom, annotations drawn with the mouse) and simulated recordings
  to try every step.
- **Harmonized pages** across the tools (English everywhere, a *Stop* button during a run, report folders numbered
  after their tool).

## Documentation

- `SPEC.md`: the full technical specification (every tool, its inputs, outputs and design choices).
- `TESTS.md`: what the test suite checks, in plain words.
- `CLAUDE.md`: the development rules.

For developers, the tests (`tests/`, pytest, in an environment made from `environment-dev.yml`) drive the apps
headlessly: `python -m pytest -m quick` (about 2 minutes), see `SPEC.md`, *How to run → Tests*.

## Licence

To be confirmed. The automatic scoring models have their own terms: **GSSC** is under AGPL-3.0 (a separate
package, installed from PyPI by the full environment), **SleepFM**'s code and weights under CC BY-NC 4.0
(non-commercial use; downloaded from its official repository, not redistributed here).
