# Plan: a faster epoch explorer in tool 0

Status: **implemented (2026-11-30)**, phases 0 to 5, 3.6 included (Q2 answered yes after phase 3's measure); standard tests
of tools 0 and 8 pass (122). Waiting for the user's side-by-side check of `imshow` on a real night (Q4) before the plan is
deleted.

## 1. The need

The user feels a lag in tool 0's epoch explorer on 64-EEG recordings, between a change (an epoch, a display option)
and the figures. The datasets hold naps or nights depending on the study: every rule below holds for any recording
(any length, any sampling rate, 3 to 64+ channels).

Decided on 2026-11-25: **stay on Voila with static matplotlib images**, and remove the work done for nothing. Plotly or a
dedicated application is another job, if the need remains (SPEC *Planned modules → Tool 0: interactive canvas for the
epoch explorer*, unchanged).

## 2. What was measured

On this PC, 2026-11-25, synthetic data only (scratch scripts, not versioned). The Python side of one refresh:

| Piece | 6 EEG, 256 Hz | 64 EEG, 500 Hz |
|---|---|---|
| Montage (`plot_epoch_montage` + PNG) | 0.2 s | 1.0 s |
| Detail panel: the 1/f fit of every channel (`epoch_channel_values`) | 0.05 s | 1.5 s |
| Detail panel: figure (+ 4 topomaps on a cap) + PNG | 0.2 s | 0.4 to 0.9 s |
| Navigator, a night of 960 epochs (`pcolormesh` + PNG, 763 kB) | 0.75 s | 0.75 s |
| The same navigator drawn with `imshow` | 0.14 s | 0.14 s |

Times vary by up to 50 % from one run to the next on this PC (memory at 90 %, 11.7 GB in the page file, Chrome about
22 GB): the memory pressure adds its own lag, outside the code.

Where the lag comes from (`render_explorer`, cell 11):
1. **Every change redraws the three figures.** A scale, the channel subset, `± context` or the EOG/EMG/ECG traces only
   concern the montage, but the navigator and the detail panel are redrawn too: 3.5 to 4.5 s at 64 EEG.
2. **The navigator, a whole-recording figure, is redrawn to move its cursor**, and its 763-kB image is sent again.
3. **The 1/f fits of every channel are recomputed at each drawing of the detail panel**, the same epoch included. They
   depend only on the epoch's PSD.
4. **Each refresh creates new image widgets** (`clear_output` then `display(widgets.Image(...))`), never closed: they pile
   up in the kernel and in the browser over a session, and the page flickers.
5. **The `± context` slider updates continuously** (the epoch slider does not): dragging it queues one full redraw per
   value.

Ruled out:
- **joblib for the fits**: 6.4 s to start 14 workers, each re-importing the libraries (hundreds of MB each), restarted
  after 5 minutes idle. Wrong on a PC already short of memory.
- **Keeping the montage figure and swapping its data**: 0.13 s against 0.20 s, the PNG encoding dominates.
- **The detail panel without a tight bounding box**: about 0.1 s.

## 3. The changes (tool 0's explorer)

### 3.1 Redraw only what changed

`render_explorer` is split into `render_navigator`, `render_montage`, `render_detail` and the status line, and each
trigger calls only what it changes. `render_explorer()` (all of them) stays for a load, a signal change, steps 6 and 7.

| Change | Navigator | Montage | Detail panel | Status line |
|---|---|---|---|---|
| Epoch (prev / next, slider, keys, next stage change, next disagreement) | cursor only (3.2) | yes | yes | yes |
| Scales, *Channels*, `± context`, *Show EOG/EMG/ECG*, a step-6 box with *Channels: ticked in step 6* | no | yes | no | no |
| *Epoch n° offset* | no | yes (title) | no | yes |
| *Hypnogram* shown, *GSSC on the navigator*, a new GSSC scoring (step 3) | yes | no | no | yes |
| *Spectrogram* channel | yes (its spectrogram computed again, as now) | no | no | no |
| Rescoring the epoch (the stage changes its thresholds and its reference) | yes | yes | yes | yes |
| Annotation added or deleted | yes (events strip) | yes (dashed line) | no | list |
| Signal, load (step 1), step 6, step 7 | yes | yes | yes | yes |

### 3.2 The navigator: drawn once, its cursor moved

- The navigator is drawn **without its cursor** and kept (the figure and a copy of its pixels). An epoch change redraws
  only the red cursor lines over that copy (matplotlib's blitting: `copy_from_bbox`, `restore_region`, `draw_artist`),
  then the pixels are encoded (`plt.imsave`, no new package). Same artists drawn in the same order: the same image as a
  full redraw. It is drawn again in full only when its content changes (table above).
- The spectrogram drawn with **`imshow`** instead of `pcolormesh`: its grid is regular (30-s windows, 1/30 Hz), so the
  cells are the same, 0.14 s instead of 0.75 s for each full redraw. Checked side by side on a real night by the user.
- REM drawn as **one line** with gaps (one `plot` call) instead of one line per REM epoch: the same look, a few hundred
  fewer artists on a night.

### 3.3 The 1/f fits of an epoch computed once

- `epoch_channel_values(..., fits=None)` gains an optional `fits` (the list of `fit_1f` results of its channels): None =
  computed as now, so tool 8 is unchanged.
- Tool 0 keeps the fits per epoch (`STATE['fits']`), emptied where the PSDs are (`build_display`: a new signal). A
  rescoring changes the stage, hence the thresholds and the reference, never the fits: they stay.
- **Prefetch of the next epoch**: once the figures of an epoch are shown, the PSD and the fits of the next epoch (index
  + 1) are computed while the user looks at the screen. A click that comes earlier waits for the rest of that
  computation, never more than today.

### 3.4 One image widget per figure, updated in place

`img_nav`, `img_montage`, `img_detail` + `html_detail_table`, created once; a refresh sets their `value`. No more
`clear_output`, no widget piling up, no flicker. A failing figure writes its error on a red line under it
(`html_fig_msg`, replacing the `print` in the `Output`), and so does the PSD's *computed once* message. The keyboard still
listens on `figures_box`.

### 3.5 `± context` updates on release

`sl_ctx = widgets.IntSlider(..., continuous_update=False)`, like the epoch slider.

### 3.6 Optional (Q2): the montage traces above 12 channels

Above `HD_CHANNEL_THRESHOLD`, each trace drawn as its minimum and maximum per pixel column of the figure, the same line
to the eye. Measured on a 64-trace figure: 0.46 s → 0.18 s. It is in `qc_rejected_epochs_lib.plot_epoch_montage`, so tool
8's montage changes too, and it is inert at or below 12 channels (PSG figures pixel-identical, the *High-density montage
support* rule). The colouring of the current epoch and the boxed steepest jump are computed on the full signal, as now.

### Expected (64 EEG, to check against phase 0's measure)

| Action | Now | After 3.1 to 3.5 | With 3.6 |
|---|---|---|---|
| A montage option | 3.5 to 4.5 s | about 1 s | about 0.5 s |
| Next epoch (reading in order) | about 4 s | about 1.5 s | about 1 s |
| Hypnogram shown, GSSC toggle | 3.5 to 4.5 s | about 0.2 s | |
| 6-EEG PSG, next epoch | about 1.2 s | about 0.5 s | |

## 4. What does not change

- **No number**: the fits come from the same function on the same PSD, the PSDs and the reference are computed as now.
  Steps 1 to 8 are untouched, and so are their outputs (rescored hypnogram, annotations, inspection report: it never held
  the explorer's figures).
- **The figures look the same** (navigator: `imshow` and blitting, checked against a full redraw; montage and detail
  panel: the same functions).
- **Tool 8 is unchanged** (the `fits=` parameter defaults to the current computation), except the montage with 3.6.
- **No new package.**

## 5. Phases

0. **Measure before any change**: a scratch script (not versioned) times the explorer's actions through the notebook
   driver (`tests/nbdriver.py`) on synthetic recordings, a 6-EEG PSG and a 64-EEG cap, night length. The same script
   after each phase.
1. 3.1, 3.4, 3.5 (the notebook only).
2. 3.2, the navigator (the notebook only).
3. 3.3, the fits (the library's `fits=` parameter, the cache and the prefetch in the notebook).
4. 3.6 if Q2 = yes, after the measure of phases 1 to 3.
5. Documentation: SPEC §0 *Epoch explorer* (what each change redraws, the navigator's cursor, the fits computed once,
   the prefetch), *Cross-cutting → High-density montage support* if 3.6. CLAUDE.md unchanged (no cross-cutting rule).
   The plan is deleted at the end (its own commit).

## 6. Tests

- Existing (marker `tool0`): `test_tool0.py`, the explorer test of `test_brainvision_chain.py` (its check of
  `out_detail.outputs` moves to the red error line), `test_high_density.py` (the float32 signal). Marker `tool8` for the
  `fits=` parameter (and 3.6).
- New (`tool0`):
  - a montage option changes `img_montage` and leaves `img_nav` and `img_detail` as they were (the same bytes);
  - an epoch change moves the cursor without a full navigator redraw (a counter on `plot_navigator`), and the blitted
    image equals a full redraw at that epoch (decoded pixels);
  - the cached fits give the values of `epoch_channel_values` without a cache, after a rescoring too.
- 3.6: the PSG montage stays pixel-identical (≤ 12 channels), and `tests/refactor_check.py` on the chain.
- The level is proposed at implementation, with a recommendation.

## 7. Not in this plan

- **Tool 8's navigator** has the same pattern (new image widgets, `± context` continuous, the fits redone): Q1.
- **Memory**: tool 0 already keeps its displayed signal in float32 and computes the PSD on demand (§0 *Phase 5 ter*).
  Tool 8 keeps two float64 copies (the MNE epochs and the µV array): a separate change, its metrics must stay byte-identical.
- **An interactive canvas** (zoom, click to seek, annotations drawn with the mouse): the SPEC TODO, unchanged.
- **The PC**: closing Chrome tabs frees memory now. Nothing in the code can make up for a full memory.

## 8. Questions (answered 2026-11-30)

- **Q1. Tool 8's navigator**: the same changes (3.1, 3.3 to 3.5) in this plan, or later? **Later**, its own short plan,
  once tool 0's gain is measured.
- **Q2. 3.6, the min/max traces above 12 channels** (tool 8's montage changes too)? **Decided after phase 3's measure**,
  only if the montage is still the slowest piece.
- **Q3. The prefetch of the next epoch** (3.3)? **Yes**: reading the night in order is the main use.
- **Q4. `imshow` for the navigator's spectrogram** (3.2)? **Yes**, checked side by side by the user on a real night.
