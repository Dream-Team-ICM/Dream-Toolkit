"""Scoring of slow-wave detections against the ground truth of a simulated dataset (slowwave_sim_lib), and the figures
of the slow-wave lab page (lab_slowwave_detectors_voila).

- The truth a method is compared with is measured in that method's reference, on the noise-free slow-wave signal
  written exactly like the dataset (true_waves): what each channel really shows of each injected wave.
- Matching, per channel, one-to-one, closest first: a detection matches an injected slow wave when its negative peak
  lies within +-tolerance of the wave's negative peak on that channel; a detection that matches none is counted on a
  distractor (same rule), on an artefact (inside its window +- tolerance) or on the background.
- The truth of a method = the slow waves of the stages it searches (its `include`): a method is not blamed for a wave
  in a stage it does not look at. Densities are per minute of those stages.
- A target = a slow wave whose true PTP on the channel, in the method's reference, reaches the dataset's
  `target_ptp_uV` (0 = every wave, the datasets written before version 4 of the generator). A smaller one is neutral:
  a detection on it is neither a hit nor a false alarm (counted apart, `on_small`), missing it is not a miss.
"""
import base64
import html
import io
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mne
from matplotlib import patheffects
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import signal, stats

import quality_lib as QL                   # the toolkit's hypnospectrogram (multitaper, colour scale)
import slowwave_lib as L
import slowwave_sim_lib as S
from edf_io_lib import draw_hypnogram      # the toolkit's hypnogram, one look everywhere

DEFAULT_TOLERANCE_S = 0.15
# the EEG row of the fixed clinical display scales (qc_rejected_epochs_lib.DISPLAY_SCALE_UV['EEG']), copied: that library
# takes 2 s to load. A trace is never autoscaled, so a wave keeps its height from one view to the next.
EEG_ROW_UV = 150.0
PREVIEW_REFERENCE = 'linked mastoids'
PHILOSOPHY_ORDER = ['1', '2', 'none']
PHILOSOPHY_LABELS = {'1': 'Absolute threshold', '2': 'Relative threshold', 'none': 'No selection (recall ceiling)'}
# categorical hues in a fixed order (a palette validated for colour-vision deficiencies, light mode); a method takes the
# slot of its place in its philosophy group, so it keeps its colour in every figure
SERIES_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
TRUTH_COLOR = '#52514e'
REFERENCE_LINE_COLOR = '#8a8984'
TEXT_COLOR = '#0b0b0b'
GRID_COLOR = '#e4e3df'
METRIC_COLUMNS = ['dataset', 'method', 'label', 'philosophy', 'reference', 'channel', 'minutes', 'n_true',
                  'n_detected', 'tp', 'recall', 'precision', 'f1', 'density_true_per_min',
                  'density_detected_per_min', 'dt_median_ms', 'dt_bias_ms', 'ptp_ratio', 'neg_dur_ratio',
                  'slope_down_ratio', 'slope_up_zc_ratio', 'slope_up_ratio', 'on_distractor', 'on_artefact',
                  'background', 'background_per_min', 'target_ptp_uV', 'n_small', 'on_small']
# what a matched detection carries from the wave it matched (and the measured / true ratios of the metrics)
TRUE_MEASURES = ['true_ptp_uV', 'true_neg_amp_uV', 'true_d_neg_s', 'true_slope_down', 'true_slope_up_zc',
                 'true_slope_up']
SLOPES = ['slope_down', 'slope_up_zc', 'slope_up']


def method_colors():
    """{method: colour}: the slot of the method's place in its philosophy group."""
    colors = {}
    for philosophy in PHILOSOPHY_ORDER:
        members = [m for m, spec in L.METHODS.items() if spec['philosophy'] == philosophy]
        for k, m in enumerate(members):
            colors[m] = SERIES_COLORS[k % len(SERIES_COLORS)]
    return colors


# --- the truth in a reference ----------------------------------------------------------------------------------------

def clean_signal(dataset, kinds=('sw',)):
    """The noise-free signal of the events of `kinds`, written exactly like the dataset (recording reference applied,
    the written channels): what the detections see of those events, without the background."""
    names = dataset['rendered_names']
    n = dataset['data'].shape[1]
    x = S.render_events(dataset['truth'], dataset['truth_channels'], names, dataset['sfreq'], n, kinds)
    ref = dataset['params']['recording_reference']
    if ref != 'ideal':
        x = x - x[names.index(ref)]
    return x[[names.index(c) for c in dataset['ch_names']]]


def mastoids_of(dataset):
    return S.MASTOIDS[dataset['params']['montage']]


def true_waves(dataset, reference):
    """One row per injected slow wave or distractor x EEG channel, measured in `reference` on the noise-free signal:
    the negative peak time and the amplitudes each channel really shows (exact without propagation delay; with one, the
    window of the channel itself is used). `inverted` = the positive extreme comes first (the reference electrode sees
    the wave more than the channel). The slopes (uV/s) are measured as the detectors measure theirs (slowwave_lib
    COLUMNS): from the last sample >= 0 before the trough, to the first sample > 0 after it, to the positive peak; NaN
    for an inverted wave."""
    sfreq = dataset['sfreq']
    truth, channels = dataset['truth'], dataset['truth_channels']
    columns = ['event_id', 'kind', 'channel', 'stage', 'extent', 'train_id', 'neg_peak_s', 'true_neg_amp_uV',
               'true_pos_amp_uV', 'true_ptp_uV', 'true_d_neg_s', 'true_slope_down', 'true_slope_up_zc',
               'true_slope_up', 'ptp_ref_uV', 'inverted']
    rows = []
    for kind in ('sw', 'distractor'):
        events = truth[truth['kind'] == kind]
        if events.empty:
            continue
        clean, eeg = L.rereference(clean_signal(dataset, (kind,)), dataset['ch_names'], reference, mastoids_of(dataset),
                                   dataset['params']['recording_reference'])
        per_channel = channels[channels['event_id'].isin(events['event_id']) & channels['channel'].isin(eeg)]
        merged = per_channel.merge(events[['event_id', 'stage', 'extent', 'train_id', 'd_neg_s', 'd_pos_s',
                                           'ptp_ref_uV']], on='event_id')
        index = {c: i for i, c in enumerate(eeg)}
        for r in merged.itertuples():
            s = int(round(r.start_s * sfreq))
            e = s + int(round((r.d_neg_s + r.d_pos_s) * sfreq))
            segment = clean[index[r.channel], s:e]
            low, high = int(np.argmin(segment)), int(np.argmax(segment))
            depth, ptp = -float(segment[low]), float(segment[high] - segment[low])
            slopes = [np.nan, np.nan, np.nan]
            if high > low:
                before = np.nonzero(segment[:low] >= 0)[0]
                after = np.nonzero(segment[low:] > 0)[0]
                start = int(before[-1]) if len(before) else 0
                mid = low + int(after[0]) if len(after) else len(segment)
                slopes = [depth / max(low - start, 1) * sfreq, depth / max(mid - low, 1) * sfreq,
                          ptp / max(high - low, 1) * sfreq]
            rows.append({'event_id': r.event_id, 'kind': kind, 'channel': r.channel, 'stage': r.stage,
                         'extent': r.extent, 'train_id': r.train_id, 'neg_peak_s': (s + low) / sfreq,
                         'true_neg_amp_uV': depth, 'true_pos_amp_uV': float(segment[high]),
                         'true_ptp_uV': ptp, 'true_d_neg_s': r.d_neg_s, 'true_slope_down': slopes[0],
                         'true_slope_up_zc': slopes[1], 'true_slope_up': slopes[2], 'ptp_ref_uV': r.ptp_ref_uV,
                         'inverted': high < low})
    return pd.DataFrame(rows, columns=columns)


# --- matching ------------------------------------------------------------------------------------------------------

def _pairs(det_times, true_times, tolerance):
    """One-to-one pairs (detection position, truth position), the closest first, |dt| <= tolerance."""
    if len(det_times) == 0 or len(true_times) == 0:
        return []
    order = np.argsort(true_times)
    sorted_times = np.asarray(true_times)[order]
    candidates = []
    for i, t in enumerate(det_times):
        lo = np.searchsorted(sorted_times, t - tolerance, side='left')
        hi = np.searchsorted(sorted_times, t + tolerance, side='right')
        candidates += [(abs(sorted_times[j] - t), i, int(order[j])) for j in range(lo, hi)]
    used_det, used_true, out = set(), set(), []
    for _, i, j in sorted(candidates):
        if i not in used_det and j not in used_true:
            used_det.add(i)
            used_true.add(j)
            out.append((i, j))
    return out


def match(detections, truth_waves, truth, tolerance_s=DEFAULT_TOLERANCE_S, target_ptp_uV=0.0):
    """The detections with what each one hit ('match': sw / small_wave / distractor / artefact / background, the event,
    dt_s = detection - truth negative peak, the true amplitudes), and the true waves with 'detected' and 'target' (a
    slow wave of at least target_ptp_uV of true PTP on its channel). A detection is paired with the closest slow wave,
    a target or not: on a smaller one it is a 'small_wave'."""
    det = detections.reset_index(drop=True).copy()
    det['match'] = 'background'
    det['event_id'] = -1
    for column in ['dt_s'] + TRUE_MEASURES:
        det[column] = np.nan
    tw = truth_waves.reset_index(drop=True).copy()
    tw['detected'] = False
    tw['target'] = (tw['kind'] == 'sw') & (tw['true_ptp_uV'] >= target_ptp_uV)
    for channel in sorted(set(det['channel']) | set(tw['channel'])):
        for kind in ('sw', 'distractor'):
            free = det.index[(det['channel'] == channel) & (det['match'] == 'background')]
            targets = tw.index[(tw['channel'] == channel) & (tw['kind'] == kind)]
            pairs = _pairs(det.loc[free, 'neg_peak_s'].to_numpy(), tw.loc[targets, 'neg_peak_s'].to_numpy(),
                           tolerance_s)
            if not pairs:
                continue
            d = free[[i for i, _ in pairs]]
            t = targets[[j for _, j in pairs]]
            det.loc[d, 'match'] = kind
            if kind == 'sw':
                det.loc[d[~tw.loc[t, 'target'].to_numpy()], 'match'] = 'small_wave'
            det.loc[d, 'event_id'] = tw.loc[t, 'event_id'].to_numpy()
            det.loc[d, 'dt_s'] = det.loc[d, 'neg_peak_s'].to_numpy() - tw.loc[t, 'neg_peak_s'].to_numpy()
            for column in TRUE_MEASURES:
                det.loc[d, column] = tw.loc[t, column].to_numpy()
            tw.loc[t, 'detected'] = True
    artefacts = truth[truth['kind'] == 'artefact']
    rest = det.index[det['match'] == 'background']
    if len(rest) and not artefacts.empty:
        t = det.loc[rest, 'neg_peak_s'].to_numpy()[:, None]
        inside = ((t >= artefacts['start_s'].to_numpy() - tolerance_s)
                  & (t <= artefacts['end_s'].to_numpy() + tolerance_s)).any(axis=1)
        det.loc[rest[inside], 'match'] = 'artefact'
    return det, tw


# --- metrics -------------------------------------------------------------------------------------------------------

def included_minutes(stages, include):
    return sum(1 for s in stages if include is None or s in include) * L.EPOCH_S / 60


def _median_ratio(measured, true):
    """Median of measured / true over the matched waves whose true value is defined (a wave the reference inverts has
    no true slope), NaN when there is none."""
    ratio = (measured / true).replace([np.inf, -np.inf], np.nan).dropna()
    return float(ratio.median()) if len(ratio) else np.nan


def metrics(det, tw, dataset, method, spec, dataset_name=''):
    """One row per EEG channel and one row 'all' (the channels pooled) for one method on one dataset. The targets: the
    slow waves of `tw` marked 'target' by match (all of them when the column is absent); the smaller ones are counted
    apart (n_small, and on_small the detections on them, out of the precision)."""
    include = spec['include']
    minutes = included_minutes(dataset['stages'], include)
    target_ptp = float(dataset.get('params', {}).get('target_ptp_uV', 0.0))
    all_sw = tw[(tw['kind'] == 'sw') & (tw['stage'].isin(include) if include else True)]
    targets = all_sw['target'] if 'target' in all_sw else pd.Series(True, index=all_sw.index)
    true_sw, small = all_sw[targets], all_sw[~targets]
    rows = []
    for channel in sorted(set(all_sw['channel']) | set(det['channel'])) + ['all']:
        t = true_sw if channel == 'all' else true_sw[true_sw['channel'] == channel]
        d = det if channel == 'all' else det[det['channel'] == channel]
        hits = d[d['match'] == 'sw']
        on_small = int((d['match'] == 'small_wave').sum())
        n_true, n_det, tp = len(t), len(d), len(hits)
        recall = t['detected'].mean() if n_true else np.nan
        precision = tp / (n_det - on_small) if n_det > on_small else np.nan
        f1 = 2 * recall * precision / (recall + precision) if n_true and n_det and recall + precision > 0 else np.nan
        rows.append({'dataset': dataset_name, 'method': method, 'label': spec['label'],
                     'philosophy': spec['philosophy'], 'reference': spec['reference'], 'channel': channel,
                     'minutes': minutes, 'n_true': n_true, 'n_detected': n_det, 'tp': tp, 'recall': recall,
                     'precision': precision, 'f1': f1,
                     'density_true_per_min': n_true / minutes if minutes else np.nan,
                     'density_detected_per_min': n_det / minutes if minutes else np.nan,
                     'dt_median_ms': np.median(np.abs(hits['dt_s'])) * 1000 if tp else np.nan,
                     'dt_bias_ms': np.median(hits['dt_s']) * 1000 if tp else np.nan,
                     'ptp_ratio': np.median(hits['ptp_uV'] / hits['true_ptp_uV']) if tp else np.nan,
                     'neg_dur_ratio': np.median(hits['neg_dur_s'] / hits['true_d_neg_s']) if tp else np.nan,
                     **{f'{slope}_ratio': _median_ratio(hits[slope], hits[f'true_{slope}']) for slope in SLOPES},
                     'on_distractor': int((d['match'] == 'distractor').sum()),
                     'on_artefact': int((d['match'] == 'artefact').sum()),
                     'background': int((d['match'] == 'background').sum()),
                     'background_per_min': (d['match'] == 'background').sum() / minutes if minutes else np.nan,
                     'target_ptp_uV': target_ptp,
                     'n_small': len(small) if channel == 'all' else int((small['channel'] == channel).sum()),
                     'on_small': on_small})
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def recall_by_ptp(tw, bin_width_uV=25.0):
    """Recall of the slow waves per bin of true PTP: columns ptp_center_uV, n, recall."""
    sw = tw[tw['kind'] == 'sw']
    if sw.empty:
        return pd.DataFrame(columns=['ptp_center_uV', 'n', 'recall'])
    edges = np.arange(0, sw['true_ptp_uV'].max() + bin_width_uV, bin_width_uV)
    binned = pd.cut(sw['true_ptp_uV'], edges, include_lowest=True)
    out = sw.groupby(binned, observed=True)['detected'].agg(['size', 'mean']).reset_index()
    return pd.DataFrame({'ptp_center_uV': [iv.mid for iv in out['true_ptp_uV']], 'n': out['size'],
                         'recall': out['mean']})


def evaluate(dataset, methods, tolerance_s=DEFAULT_TOLERANCE_S, overrides=None, dataset_name='', progress=None):
    """Every method of `methods` on one simulated dataset, scored against its ground truth. A method that fails is
    recorded in 'failed' and the others go on. Returns a dict: metrics (one table), detections / truth ({method:
    matched table}), recall_by_ptp ({method: table, channel F3}), failed ({method: message})."""
    overrides = overrides or {}
    out = {'metrics': [], 'detections': {}, 'truth': {}, 'recall_by_ptp': {}, 'failed': {}}
    truth_per_reference = {}
    for k, method in enumerate(methods):
        try:
            spec = L.method_spec(method, overrides.get(method))
            detections = L.run_method(method, dataset['data'], dataset['ch_names'], dataset['sfreq'],
                                      dataset['stages'], mastoids_of(dataset),
                                      dataset['params']['recording_reference'], overrides.get(method))
            if spec['reference'] not in truth_per_reference:
                truth_per_reference[spec['reference']] = true_waves(dataset, spec['reference'])
            det, tw = match(detections, truth_per_reference[spec['reference']], dataset['truth'], tolerance_s,
                            dataset['params'].get('target_ptp_uV', 0.0))
            include = spec['include']
            tw = tw[tw['stage'].isin(include)] if include else tw
            out['metrics'].append(metrics(det, tw, dataset, method, spec, dataset_name))
            out['detections'][method] = det
            out['truth'][method] = tw
            out['recall_by_ptp'][method] = recall_by_ptp(tw[tw['channel'] == S.FRONTAL])
        except Exception as e:
            out['failed'][method] = f'{type(e).__name__}: {e}'
        if progress:
            progress(k + 1, len(methods))
    out['metrics'] = (pd.concat(out['metrics'], ignore_index=True) if out['metrics']
                      else pd.DataFrame(columns=METRIC_COLUMNS))
    return out


def average_waveform(x, sfreq, times_s, window_s=(-1.0, 1.5)):
    """Mean and sd of `x` around each time of `times_s` (aligned on it), the times too close to an edge left out:
    (times, mean, sd, n)."""
    a, b = int(round(window_s[0] * sfreq)), int(round(window_s[1] * sfreq))
    times = np.arange(a, b) / sfreq
    idx = np.round(np.asarray(times_s, dtype=float) * sfreq).astype(int)
    idx = idx[(idx + a >= 0) & (idx + b <= len(x))]
    if len(idx) == 0:
        return times, np.full(len(times), np.nan), np.full(len(times), np.nan), 0
    segments = np.stack([x[i + a:i + b] for i in idx])
    return times, segments.mean(axis=0), segments.std(axis=0), len(idx)


# --- figures -------------------------------------------------------------------------------------------------------

def _style(ax):
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)


def _groups(methods):
    """The philosophy groups present among `methods`, in PHILOSOPHY_ORDER, each with its methods in catalogue order."""
    out = []
    for philosophy in PHILOSOPHY_ORDER:
        members = [m for m in L.METHODS if m in methods and L.METHODS[m]['philosophy'] == philosophy]
        if members:
            out.append((philosophy, members))
    return out


def plot_recall_by_ptp(curves, title=''):
    """Recall against the true PTP on F3, one panel per philosophy, one line per method; the 75 and 140 uV lines are
    the absolute thresholds of Carrier and Massimini. `curves` = {method: recall_by_ptp table}."""
    colors = method_colors()
    groups = _groups(list(curves))
    fig, axes = plt.subplots(1, max(len(groups), 1), figsize=(4.0 * max(len(groups), 1), 4.6), sharey=True,
                             squeeze=False, layout='constrained')
    for ax, (philosophy, members) in zip(axes[0], groups):
        for m in members:
            c = curves[m]
            ax.plot(c['ptp_center_uV'], c['recall'], '-o', color=colors[m], linewidth=2, markersize=5,
                    label=L.short_label(m))
        for x in (75, 140):
            ax.axvline(x, color=REFERENCE_LINE_COLOR, linewidth=1, linestyle='--')
            ax.text(x, 1.04, f'{x} µV', color=REFERENCE_LINE_COLOR, fontsize=7, ha='center', va='bottom')
        ax.set_ylim(0, 1.1)
        ax.set_title(PHILOSOPHY_LABELS[philosophy], fontsize=9, color=TEXT_COLOR, pad=14)
        ax.set_xlabel('True PTP on F3 (µV)', fontsize=8, color=TEXT_COLOR)
        ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.2))
        _style(ax)
    axes[0][0].set_ylabel('Recall', fontsize=8, color=TEXT_COLOR)
    if title:
        fig.suptitle(title, fontsize=10, color=TEXT_COLOR)
    return fig


def plot_average_waves(dataset, evaluation, channel=S.FRONTAL, window_s=(-1.0, 1.5), title=''):
    """Small multiples, one per method: the mean signal around its detections on `channel` (the method's colour, its
    sd shaded) and around the injected slow waves (grey), aligned on the negative peak, in the method's reference."""
    colors = method_colors()
    methods = [m for m in L.METHODS if m in evaluation['detections']]
    n_cols = 4
    n_rows = max(1, int(np.ceil(len(methods) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.4 * n_rows), sharex=True, sharey=True,
                             squeeze=False)
    signals = {}
    for ax, m in zip(axes.flat, methods):
        reference = L.METHODS[m]['reference']
        if reference not in signals:
            ref_data, eeg = L.rereference(dataset['data'], dataset['ch_names'], reference, mastoids_of(dataset),
                                          dataset['params']['recording_reference'])
            signals[reference] = ref_data[eeg.index(channel)] if channel in eeg else None
        x = signals[reference]
        if x is None:
            continue
        tw = evaluation['truth'][m]
        det = evaluation['detections'][m]
        t, mean_true, _, n_true = average_waveform(
            x, dataset['sfreq'], tw[(tw['channel'] == channel) & (tw['kind'] == 'sw')]['neg_peak_s'], window_s)
        t, mean_det, sd_det, n_det = average_waveform(
            x, dataset['sfreq'], det[det['channel'] == channel]['neg_peak_s'], window_s)
        ax.plot(t, mean_true, color=TRUTH_COLOR, linewidth=2, label=f'injected (n={n_true})')
        ax.fill_between(t, mean_det - sd_det, mean_det + sd_det, color=colors[m], alpha=0.15, linewidth=0)
        ax.plot(t, mean_det, color=colors[m], linewidth=2, label=f'detected (n={n_det})')
        ax.axvline(0, color=REFERENCE_LINE_COLOR, linewidth=0.8)
        ax.set_title(L.short_label(m), fontsize=8, color=TEXT_COLOR)
        ax.legend(fontsize=6, frameon=False, loc='lower right')
        _style(ax)
    for ax in axes.flat[len(methods):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('Time from the negative peak (s)', fontsize=8, color=TEXT_COLOR)
    for ax in axes[:, 0]:
        ax.set_ylabel(f'{channel} (µV)', fontsize=8, color=TEXT_COLOR)
    if title:
        fig.suptitle(title, fontsize=10, color=TEXT_COLOR)
    fig.tight_layout()
    return fig


def plot_metric_table(all_metrics, metric='f1', channel=S.FRONTAL):
    """Method (rows, catalogue order) x dataset (columns) of a 0-1 metric on `channel`, one sequential hue, the values
    written in the cells."""
    m = all_metrics[all_metrics['channel'] == channel]
    datasets = list(dict.fromkeys(m['dataset']))
    methods = [x for x in L.METHODS if x in set(m['method'])]
    table = m.pivot_table(index='method', columns='dataset', values=metric, aggfunc='first').reindex(
        index=methods, columns=datasets)
    fig, ax = plt.subplots(figsize=(4.6 + 1.1 * len(datasets), 1.4 + 0.3 * len(methods)), layout='constrained')
    image = ax.imshow(table.to_numpy(dtype=float), cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i in range(len(methods)):
        for j in range(len(datasets)):
            v = table.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if v > 0.6 else TEXT_COLOR)
            else:                       # nothing detected, or no slow wave in the stages the method searches
                ax.text(j, i, '–', ha='center', va='center', fontsize=7, color=TEXT_COLOR)
    ax.set_xticks(range(len(datasets)), datasets, rotation=30, ha='right', fontsize=8)
    ax.set_yticks(range(len(methods)), [L.short_label(x) for x in methods], fontsize=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=min(1.0, 4 / max(len(methods), 1) + 0.3), pad=0.03)
    bar.set_label(f'{metric} on {channel}', fontsize=8)
    bar.ax.tick_params(labelsize=7)
    return fig


def plot_channel_metric(all_metrics, dataset_name, montage, metric='recall'):
    """The metric per channel for each method of one dataset: a topography per method (32 electrodes, one sequential
    hue, 0-1) or grouped bars (PSG: one bar per channel)."""
    m = all_metrics[(all_metrics['dataset'] == dataset_name) & (all_metrics['channel'] != 'all')]
    methods = [x for x in L.METHODS if x in set(m['method'])]
    if montage == 'PSG':
        channels = [c for c in S.MONTAGES['PSG'] if c not in S.MASTOIDS['PSG']]
        fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(methods), 3.4))
        width = 0.8 / len(channels)
        for k, channel in enumerate(channels):
            values = [m[(m['method'] == x) & (m['channel'] == channel)][metric].mean() for x in methods]
            ax.bar(np.arange(len(methods)) + (k - (len(channels) - 1) / 2) * width, values, width * 0.9,
                   color=SERIES_COLORS[k], label=channel)
        ax.set_xticks(range(len(methods)), [L.short_label(x) for x in methods], rotation=40, ha='right',
                      fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric, fontsize=8, color=TEXT_COLOR)
        ax.legend(fontsize=7, frameon=False, ncol=len(channels), loc='lower right', bbox_to_anchor=(1, 1.0))
        _style(ax)
        fig.tight_layout()
        return fig
    channels = [c for c in S.MONTAGES[montage] if c not in S.MASTOIDS[montage]]
    info = mne.create_info(channels, 100.0, 'eeg')
    info.set_montage(mne.channels.make_standard_montage('colin27_1005'), on_missing='ignore')
    n_cols = max(1, min(5, len(methods)))
    n_rows = max(1, int(np.ceil(len(methods) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols + 0.8, 2.4 * n_rows), squeeze=False)
    image = None
    for ax, x in zip(axes.flat, methods):
        values = np.array([m[(m['method'] == x) & (m['channel'] == c)][metric].mean() for c in channels])
        image, _ = mne.viz.plot_topomap(np.nan_to_num(values), info, axes=ax, show=False, cmap='Blues', vlim=(0, 1),
                                        contours=0, sensors=True)
        ax.set_title(L.short_label(x), fontsize=7, color=TEXT_COLOR)
    for ax in axes.flat[len(methods):]:
        ax.set_visible(False)
    if image is not None:
        bar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
        bar.set_label(metric, fontsize=8)
    return fig


def plot_sweep(all_metrics, values_by_dataset, parameter, metric='f1', channel=S.FRONTAL):
    """A metric on `channel` against a swept parameter, one panel per philosophy, one line per method.
    `values_by_dataset` = {dataset name: the parameter's value}."""
    colors = method_colors()
    m = all_metrics[(all_metrics['channel'] == channel) & all_metrics['dataset'].isin(values_by_dataset)]
    groups = _groups(list(dict.fromkeys(m['method'])))
    fig, axes = plt.subplots(1, max(len(groups), 1), figsize=(4.0 * max(len(groups), 1), 3.4), sharey=True,
                             squeeze=False)
    for ax, (philosophy, members) in zip(axes[0], groups):
        for x in members:
            rows = m[m['method'] == x].assign(value=lambda d: d['dataset'].map(values_by_dataset)).sort_values('value')
            ax.plot(rows['value'], rows[metric], '-o', color=colors[x], linewidth=2, markersize=5,
                    label=L.short_label(x))
        ax.set_title(PHILOSOPHY_LABELS[philosophy], fontsize=9, color=TEXT_COLOR)
        ax.set_xlabel(parameter, fontsize=8, color=TEXT_COLOR)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
        ax.set_ylim(0, 1.05)
    axes[0][0].set_ylabel(f'{metric} on {channel}', fontsize=8, color=TEXT_COLOR)
    fig.tight_layout()
    return fig


# --- the generator's preview ---------------------------------------------------------------------------------------

# the trace's window on the night: a black line with a white halo, seen on the hypnogram, on the dark and the bright
# colours of the hypnospectrogram and among the coloured marks (none of them black)
CURSOR_COLOR = TEXT_COLOR
TRUTH_SHADES = {'sw': ('slow wave', SERIES_COLORS[0]), 'distractor': ('distractor', SERIES_COLORS[1]),
                'artefact': ('artefact', SERIES_COLORS[7])}
# the power around the troughs: Morlet wavelets on log-spaced frequencies, the window of the waveform panel
# the frequency bands of the preview's PSD: tool 6's (quality_lib.plot_psd_figure), copied; the ticks at their edges, plus
# 1 Hz (the upper edge of the slow oscillations) and 2 Hz
PSD_BANDS = [(0.5, 4, 'δ', '#cce0f5'), (4, 8, 'θ', '#ccf0d8'), (8, 12, 'α', '#fff2cc'), (12, 16, 'σ', '#f5d0f0'),
             (16, 30, 'β', '#ffbaba')]
PSD_TICKS_HZ = [0.5, 1, 2, 4, 8, 12, 16, 30, 40]
TF_FREQS = np.geomspace(2.0, 30.0, 24)
TF_WINDOW_S = (-1.0, 1.5)


def preview_channel(dataset, channel, data=None):
    """`channel` of `data` (default: the dataset's signal) in the preview reference (linked mastoids), re-referenced from
    that channel and the mastoids only: fast enough to follow the window slider on a long 32-electrode dataset."""
    data = dataset['data'] if data is None else data
    mastoids = mastoids_of(dataset)
    keep = [c for c in dataset['ch_names'] if c == channel or c in mastoids]
    rows = [dataset['ch_names'].index(c) for c in keep]
    out, eeg = L.rereference(data[rows], keep, PREVIEW_REFERENCE, mastoids, dataset['params']['recording_reference'])
    return out[eeg.index(channel)]


def stage_mask(stages, n_samples, sfreq, wanted):
    """True on the samples of the 30 s epochs whose stage is in `wanted`."""
    per_epoch = int(round(L.EPOCH_S * sfreq))
    mask = np.repeat([s in wanted for s in stages], per_epoch)[:n_samples]
    return np.pad(mask, (0, n_samples - len(mask)))


def trough_locked_power(x, sfreq, troughs_s, baseline_mask, freqs=TF_FREQS, window_s=TF_WINDOW_S):
    """Morlet power around the troughs, in dB against the mean power of the samples of `baseline_mask`, frequency by
    frequency: (times, freqs, dB (freqs x times), number of troughs used). The power is computed on the whole signal then
    cut around each trough, so there is no edge effect inside a window; a window too close to an edge of the signal is
    left out. One frequency at a time, only the windows kept (memory, on a long dataset)."""
    a, b = int(round(window_s[0] * sfreq)), int(round(window_s[1] * sfreq))
    times = np.arange(a, b) / sfreq
    idx = np.round(np.asarray(troughs_s, dtype=float) * sfreq).astype(int)
    idx = idx[(idx + a >= 0) & (idx + b <= len(x))]
    db = np.full((len(freqs), len(times)), np.nan)
    if len(idx) == 0 or not baseline_mask.any():
        return times, freqs, db, 0
    # 3 cycles at least (2 Hz: a wavelet of ~0.24 s sd), f / 2 above 6 Hz (~0.08 s sd)
    wavelets = mne.time_frequency.morlet(sfreq, freqs, n_cycles=np.maximum(3.0, freqs / 2.0))
    windows = idx[:, None] + np.arange(a, b)
    for k, wavelet in enumerate(wavelets):
        power = np.abs(signal.fftconvolve(x, wavelet, mode='same')) ** 2
        baseline = power[baseline_mask].mean()
        if baseline > 0:
            ratio = power[windows].mean(axis=0) / baseline
            db[k] = 10 * np.log10(np.where(ratio > 0, ratio, np.nan))
    return times, freqs, db, len(idx)


def preview_spectrogram(dataset, channel, x=None):
    """The spectrogram of `channel` (linked mastoids) over the whole dataset, the toolkit's hypnospectrogram one
    (multitaper on 30 s columns, quality_lib): (frequencies, column edges in minutes, dB (µV²/Hz), frequencies x columns),
    or None when the dataset is shorter than one column. Computed once per preview and channel by the page."""
    x = preview_channel(dataset, channel) if x is None else x
    if len(x) < int(L.EPOCH_S * dataset['sfreq']):
        return None
    f, t_hours, sxx = QL.compute_hypnospectrogram_sxx(x, dataset['sfreq'], fmin=0.5, fmax=30)
    edges = np.arange(len(t_hours) + 1) * L.EPOCH_S / 60     # one column per 30 s, from the start
    return f, edges, sxx


def draw_night_cursor(ax_hyp, ax_spec, ax_marks, centre_min):
    """The trace's window on the night's three panels (one time axis in minutes): a 30 s window is less than a pixel
    wide on a night, so a line through the hypnogram, the hypnospectrogram and the row of marks (under the marks, which
    stay readable) at `centre_min`, and a triangle above the hypnogram."""
    halo = [patheffects.withStroke(linewidth=4.5, foreground='white')]
    for ax, zorder in ((ax_hyp, 5), (ax_spec, 5), (ax_marks, 1)):
        ax.axvline(centre_min, color=CURSOR_COLOR, linewidth=1.8, zorder=zorder, path_effects=halo)
    ax_hyp.plot([centre_min], [1.0], marker='v', markersize=9, color=CURSOR_COLOR,
                transform=ax_hyp.get_xaxis_transform(), clip_on=False, zorder=6, path_effects=halo)


def plot_preview_trace(dataset, channel, start_s=0.0, window_s=30.0, spectrogram=None):
    """The first image of the generator's preview, redrawn when the window moves. Over the whole night, on one time axis
    (minutes): the hypnogram, the spectrogram of `channel` (`spectrogram` = preview_spectrogram's result, computed here
    when not given) and where the slow waves, distractors and artefacts were injected, a cursor through them at the
    trace's window; then the trace of `channel` in linked-mastoid reference from `start_s` over `window_s` (fixed
    clinical scale, the ground truth shaded). Kept low, so it stays on the screen with the controls above it."""
    sfreq = dataset['sfreq']
    x = preview_channel(dataset, channel)
    if spectrogram is None:
        spectrogram = preview_spectrogram(dataset, channel, x)
    truth = dataset['truth']
    fig = plt.figure(figsize=(13, 4.2), layout='constrained')
    # a thin right column holds the spectrogram's colour scale: every panel keeps the same width (aligned in time)
    grid = fig.add_gridspec(4, 2, height_ratios=[0.75, 0.8, 0.5, 1.4], width_ratios=[1, 0.012])
    a = min(max(0, int(round(start_s * sfreq))), len(x) - 1)
    b = min(len(x), a + int(round(window_s * sfreq)))
    t = np.arange(a, b) / sfreq
    duration_min = len(x) / sfreq / 60

    # the hypnogram (edf_io_lib.draw_hypnogram: REM in red)
    ax_hyp = fig.add_subplot(grid[0, 0])
    stages = dataset['stages']
    draw_hypnogram(ax_hyp, np.arange(len(stages) + 1) * L.EPOCH_S / 60, stages, x_axis=False, fontsize=7)
    ax_hyp.set_xlim(0, duration_min)
    ax_hyp.set_title(f'{channel}: the night (the cursor = the trace below, from {t[0] / 60:.1f} min)', fontsize=9,
                     pad=10)

    # the spectrogram (the toolkit's colour scale: viridis, flat columns grey)
    ax_spec = fig.add_subplot(grid[1, 0], sharex=ax_hyp)
    if spectrogram is not None:
        f, edges, sxx = spectrogram
        sxx, norm, cmap = QL.spectrogram_colour_scale(sxx)
        df = f[1] - f[0] if len(f) > 1 else 1.0
        mesh = ax_spec.pcolormesh(edges, np.r_[f - df / 2, f[-1] + df / 2], sxx, norm=norm, cmap=cmap, shading='flat')
        bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[1, 1]))
        bar.set_label('dB (µV²/Hz)', fontsize=7)
        bar.ax.tick_params(labelsize=7)
    ax_spec.set_ylabel('Hz', fontsize=8)
    ax_spec.tick_params(labelsize=7, labelbottom=False)

    # where the events were injected: one thin row per kind (a tick at each one)
    ax_marks = fig.add_subplot(grid[2, 0], sharex=ax_hyp)
    for row, (kind, (name, color)) in enumerate(reversed(list(TRUTH_SHADES.items()))):
        events = truth[truth['kind'] == kind]
        times = events['neg_peak_s'].fillna((events['start_s'] + events['end_s']) / 2) / 60
        ax_marks.vlines(times, row - 0.4, row + 0.4, color=color, linewidth=1)
    ax_marks.set_yticks(range(len(TRUTH_SHADES)), [n for n, _ in reversed(list(TRUTH_SHADES.values()))], fontsize=7)
    ax_marks.set_xlim(0, duration_min)
    ax_marks.set_ylim(-0.6, len(TRUTH_SHADES) - 0.4)
    ax_marks.set_xlabel('Time (min)', fontsize=8)
    _style(ax_marks)
    ax_marks.tick_params(labelsize=7)
    ax_marks.grid(False)
    draw_night_cursor(ax_hyp, ax_spec, ax_marks, (t[0] + t[-1]) / 2 / 60)

    # the trace, with what the truth holds shaded (times at the origin of each event)
    ax = fig.add_subplot(grid[3, 0])
    for kind, (name, color) in TRUTH_SHADES.items():
        rows = truth[(truth['kind'] == kind) & (truth['end_s'] > t[0]) & (truth['start_s'] < t[-1])]
        for r in rows.itertuples():
            ax.axvspan(max(r.start_s, t[0]), min(r.end_s, t[-1]), color=color, alpha=0.18, linewidth=0)
    ax.plot(t, x[a:b], color=TEXT_COLOR, linewidth=0.8, clip_on=False)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-EEG_ROW_UV, EEG_ROW_UV)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel(f'{channel}, linked mastoids (µV)', fontsize=8)
    ax.legend(handles=[Patch(color=c, alpha=0.4, label=n) for n, c in TRUTH_SHADES.values()], fontsize=7,
              frameon=False, ncol=3, loc='lower right', bbox_to_anchor=(1, 1.0))
    _style(ax)
    return fig


def plot_preview_summary(dataset, channel):
    """The second image of the generator's preview, in linked-mastoid reference: the injected slow waves on `channel`
    aligned on their trough (noise-free) beside the power around those troughs on the signal as written (dB against the
    stages holding slow waves), their topography (32 electrodes) or their PTP per channel (PSG), the PSD, and the
    distributions of the true PTP, negative half-wave and slopes. The spectrogram of the whole dataset is in the first
    image (plot_preview_trace)."""
    sfreq = dataset['sfreq']
    x = preview_channel(dataset, channel)
    clean = preview_channel(dataset, channel, clean_signal(dataset))
    truth = dataset['truth']
    tw = true_waves(dataset, PREVIEW_REFERENCE)
    sw = tw[(tw['channel'] == channel) & (tw['kind'] == 'sw')]
    eeg = [c for c in dataset['ch_names'] if c not in mastoids_of(dataset)]
    fig = plt.figure(figsize=(13, 9.6), layout='constrained')
    grid = fig.add_gridspec(3, 4)

    # the injected slow waves on the channel, noise-free, aligned on their negative peak
    ax = fig.add_subplot(grid[0, 0:2])
    times, mean, _, count = average_waveform(clean, sfreq, sw['neg_peak_s'], TF_WINDOW_S)
    for peak in sw['neg_peak_s'].to_numpy()[:200]:
        _, one, _, ok = average_waveform(clean, sfreq, [peak], TF_WINDOW_S)
        if ok:
            ax.plot(times, one, color=TRUTH_COLOR, alpha=0.2, linewidth=0.6)
    if count:
        ax.plot(times, mean, color=SERIES_COLORS[0], linewidth=2, label=f'mean of {count}')
        ax.legend(fontsize=7, frameon=False, loc='lower right')
    ax.axvline(0, color=REFERENCE_LINE_COLOR, linewidth=0.8)
    ax.set_xlim(*TF_WINDOW_S)
    ax.set_title(f'Injected slow waves on {channel} (noise-free)', fontsize=9)
    ax.set_xlabel('Time from the negative peak (s)', fontsize=8)
    ax.set_ylabel('µV', fontsize=8)
    _style(ax)

    # the power around the same troughs, on the signal as written: a change against the stages holding slow waves
    # (diverging colours, 0 dB white: viridis stays for absolute power)
    ax = fig.add_subplot(grid[0, 2:4])
    sw_stages = [s for s in S.STAGES if s in set(truth.loc[truth['kind'] == 'sw', 'stage'])]
    mask = stage_mask(dataset['stages'], len(x), sfreq, sw_stages)
    times, freqs, db, used = trough_locked_power(x, sfreq, sw['neg_peak_s'], mask)
    if used:
        limit = max(float(np.nanpercentile(np.abs(db), 99)), 0.5)
        mesh = ax.pcolormesh(times, freqs, db, cmap='RdBu_r', vmin=-limit, vmax=limit, shading='auto')
        fig.colorbar(mesh, ax=ax, label=f"dB vs {' + '.join(sw_stages)}")
        ax.set_yscale('log')
        ax.minorticks_off()
        ax.set_yticks([2, 4, 8, 16, 30], ['2', '4', '8', '16', '30'])
        ax.axvline(0, color=TEXT_COLOR, linewidth=0.8, linestyle='--')
    else:
        ax.text(0.5, 0.5, f'No slow wave on {channel}', ha='center', va='center', transform=ax.transAxes, fontsize=9,
                color=TEXT_COLOR)
    ax.set_xlim(*TF_WINDOW_S)
    ax.set_title(f'Power around the troughs on {channel} ({used} waves, signal as written)', fontsize=9)
    ax.set_xlabel('Time from the negative peak (s)', fontsize=8)
    ax.set_ylabel('Frequency (Hz)', fontsize=8)

    # where the waves are: the topography of their mean negative peak, or their PTP per channel
    ax = fig.add_subplot(grid[1, 0:2])
    waves = tw[tw['kind'] == 'sw']
    if dataset['params']['montage'] == '32 electrodes' and not waves.empty:
        values = np.array([-waves[waves['channel'] == c]['true_neg_amp_uV'].mean() for c in eeg])
        info = mne.create_info(eeg, 100.0, 'eeg')
        info.set_montage(mne.channels.make_standard_montage('colin27_1005'), on_missing='ignore')
        limit = float(np.nanmax(np.abs(values))) or 1.0
        image, _ = mne.viz.plot_topomap(np.nan_to_num(values), info, axes=ax, show=False, cmap='RdBu_r',
                                        vlim=(-limit, limit), contours=0)
        fig.colorbar(image, ax=ax, shrink=0.7, label='µV')
        ax.set_title('Mean negative peak', fontsize=9)
    else:
        means = [waves[waves['channel'] == c]['true_ptp_uV'].mean() for c in eeg]
        ax.bar(eeg, np.nan_to_num(means), color=SERIES_COLORS[0])
        ax.set_title('Mean true PTP per channel', fontsize=9)
        ax.set_ylabel('µV', fontsize=8)
        _style(ax)

    # the PSD (uV^2/Hz, log guarded), its frequency bands shaded and named as in tool 6's report, ticks in Hz
    ax = fig.add_subplot(grid[1, 2:4])
    f, p = signal.welch(x, sfreq, nperseg=min(len(x), int(4 * sfreq)))
    keep = (f >= 0.3) & (f <= 40)
    for low, high, name, color in PSD_BANDS:
        ax.axvspan(low, high, color=color, alpha=0.35, zorder=0, linewidth=0)
        ax.text(np.sqrt(low * high), 0.97, name, ha='center', va='top', fontsize=8, color='#555',
                transform=ax.get_xaxis_transform())
    ax.loglog(f[keep], np.where(p[keep] > 0, p[keep], np.nan), color=TEXT_COLOR, linewidth=1.2, zorder=2)
    ax.set_xlim(0.3, 40)
    ax.set_xticks(PSD_TICKS_HZ, [f'{t:g}' for t in PSD_TICKS_HZ])
    ax.minorticks_off()
    ax.set_title(f'PSD of {channel}', fontsize=9)
    ax.set_xlabel('Frequency (Hz)', fontsize=8)
    ax.set_ylabel('µV²/Hz', fontsize=8)
    _style(ax)

    # the distributions: what an absolute threshold cuts, and the slopes the detectors are compared with
    histograms = [(sw['true_ptp_uV'], f'True PTP on {channel} (µV)'),
                  (truth[truth['kind'] == 'sw']['d_neg_s'], 'Negative half-wave (s)'),
                  (sw['true_slope_down'].dropna(), f'True descending slope on {channel} (µV/s)'),
                  (sw['true_slope_up_zc'].dropna(), f'True rise to zero on {channel} (µV/s)')]
    for column, (values, label) in enumerate(histograms):
        ax = fig.add_subplot(grid[2, column])
        if len(values):
            ax.hist(values, bins=20, color=SERIES_COLORS[0])
        if column == 0:
            for threshold in (75, 140):
                ax.axvline(threshold, color=REFERENCE_LINE_COLOR, linewidth=1, linestyle='--')
            # the dataset's targets: the waves right of this line on the channel scored
            target = float(dataset['params'].get('target_ptp_uV', 0.0))
            if target > 0:
                ax.axvline(target, color=TEXT_COLOR, linewidth=1.2)
                ax.text(target, 1.0, ' target', color=TEXT_COLOR, fontsize=7, ha='left', va='top',
                        transform=ax.get_xaxis_transform())
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel('Slow waves', fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        _style(ax)
    return fig


SHAPE_Y_UV = 200.0      # the fixed axes of the shape schematic, widened only for a larger wave
SHAPE_X_S = 2.0


def _shape_of(p):
    return float(p['sw_sharpness']), float(p['sw_pos_sharpness']), float(p['sw_pos_peak'])


def _lognormal_pdf(x, median, log_sd):
    """The density at x (> 0) of a log-normal law given by its median and the SD of its log."""
    return np.exp(-np.log(x / median) ** 2 / (2 * log_sd ** 2)) / (x * log_sd * np.sqrt(2 * np.pi))


def _truncated_normal_pdf(x, mean, sd, low, high):
    """The density at x of a normal law kept within [low, high], as the generator draws it (_truncated_normal)."""
    mass = stats.norm.cdf(high, mean, sd) - stats.norm.cdf(low, mean, sd)
    return np.where((x >= low) & (x <= high), stats.norm.pdf(x, mean, sd) / mass, 0.0)


def _law_panel(ax, title, x, curves):
    """One row of the slow-wave table as a law: per stage (colour, its density at x, or None for a law with no spread,
    then a line at its value); only the values are on an axis, a density's height says nothing of its own."""
    for color, density, value in curves:
        if density is None:
            ax.axvline(value, color=color, linewidth=1.5)
        else:
            ax.plot(x, density, color=color, linewidth=1.5)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(bottom=0)
    ax.set_yticks([])
    ax.set_title(title, fontsize=8, color=TEXT_COLOR)
    _style(ax)
    ax.tick_params(labelsize=7)


def plot_stage_wave_shapes(params):
    """The slow waves by stage (version 4): the median wave of each stage holding slow waves in the night (N2 and N3
    when none does), one colour each, on the fixed axes of plot_wave_shape; on its right the laws the table gives each
    wave, drawn from its values with the same colours (the densities of the PTP with the target, of the ratio and of
    the trough position, of the two half-wave durations; the share in trains)."""
    p = S.complete_params(params)
    sfreq = 500.0
    stages = [s for s in S.STAGES if any(b['stage'] == s and b['sw_density'] > 0 for b in p['blocks'])] or ['N2', 'N3']
    laws = {s: {k: float(v) for k, v in p['stage_waves'][s].items()} for s in stages}
    colors = {s: SERIES_COLORS[k] for k, s in enumerate(stages)}
    fig, axes = plt.subplot_mosaic([['wave', 'ptp', 'ratio', 'trough'], ['wave', 'd_neg', 'd_pos', 'train']],
                                   figsize=(9.4, 3.3), width_ratios=[1.8, 1, 1, 1], constrained_layout=True)
    ax = axes['wave']
    ax.axhline(0, color=REFERENCE_LINE_COLOR, linewidth=0.8, linestyle='--')
    y_lim, x_end = SHAPE_Y_UV, SHAPE_X_S
    for stage in stages:
        law = laws[stage]
        depth = law['ptp_uV'] / (1 + law['ratio'])
        wave = depth * S.wave_template(sfreq, law['d_neg_s'], law['d_pos_s'], law['ratio'], law['trough_pos'],
                                       *_shape_of(p))
        y_lim = max(y_lim, 1.2 * max(depth, law['ratio'] * depth))
        x_end = max(x_end, law['d_neg_s'] + law['d_pos_s'] + 0.6)
        t = np.concatenate([[-0.25], np.arange(len(wave)) / sfreq, [law['d_neg_s'] + law['d_pos_s']]])
        ax.plot(t, np.concatenate([[0.0], wave, [0.0]]), color=colors[stage], linewidth=2,
                label=S.STAGE_NAMES[stage])
    ax.set_xlim(-0.25, x_end)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('µV (F3, linked mastoids)', fontsize=8)
    ax.set_title('The median slow wave of each stage', fontsize=9, color=TEXT_COLOR)
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    _style(ax)

    def lognormal(median, log_sd, x):
        return [(colors[s], _lognormal_pdf(x, laws[s][median], laws[s][log_sd]) if laws[s][log_sd] > 0 else None,
                 laws[s][median]) for s in stages]

    def truncated(mean, sd, x, low, high):
        return [(colors[s], _truncated_normal_pdf(x, laws[s][mean], laws[s][sd], low, high) if laws[s][sd] > 0
                 else None, laws[s][mean]) for s in stages]

    # the PTP and the ratio: log-normal; the x axis reaches three times the largest median
    x = np.linspace(0.5, max(250.0, 3 * max(laws[s]['ptp_uV'] for s in stages)), 400)
    _law_panel(axes['ptp'], 'PTP on F3 (µV)', x, lognormal('ptp_uV', 'ptp_log_sd', x))
    if p['target_ptp_uV'] > 0:
        axes['ptp'].axvline(p['target_ptp_uV'], color=REFERENCE_LINE_COLOR, linewidth=0.8, linestyle='--')
        axes['ptp'].text(p['target_ptp_uV'], 0.97, ' target', transform=axes['ptp'].get_xaxis_transform(),
                         ha='left', va='top', fontsize=7, color=TEXT_COLOR)
    x = np.linspace(0.005, max(2.0, 3 * max(laws[s]['ratio'] for s in stages)), 400)
    _law_panel(axes['ratio'], 'peak / trough amplitude', x, lognormal('ratio', 'ratio_log_sd', x))
    # the trough position and the half-waves: normal, kept within the generator's limits
    x = np.linspace(0, 1, 400)
    _law_panel(axes['trough'], 'trough position', x, truncated('trough_pos', 'trough_pos_sd', x, *S.TROUGH_POS_RANGE))
    longest = max(laws[s][m] + 4 * laws[s][sd] for s in stages for m, sd in (('d_neg_s', 'd_neg_sd_s'),
                                                                          ('d_pos_s', 'd_pos_sd_s')))
    x = np.linspace(0, min(max(1.5, longest), S.HALF_WAVE_RANGE_S[1] + 0.1), 400)
    _law_panel(axes['d_neg'], 'negative half-wave (s)', x, truncated('d_neg_s', 'd_neg_sd_s', x,
                                                                      *S.HALF_WAVE_RANGE_S))
    _law_panel(axes['d_pos'], 'positive half-wave (s)', x, truncated('d_pos_s', 'd_pos_sd_s', x,
                                                                      *S.HALF_WAVE_RANGE_S))
    # the share in trains: one bar per stage
    ax = axes['train']
    ax.barh(range(len(stages)), [laws[s]['train_share'] for s in stages], color=[colors[s] for s in stages],
            height=0.6)
    ax.set_yticks(range(len(stages)), [S.STAGE_NAMES[s] for s in stages])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title('share following the previous wave', fontsize=8, color=TEXT_COLOR)
    _style(ax)
    ax.tick_params(labelsize=7)
    return fig


def plot_wave_shape(params):
    """The mean slow wave of `params` (the Mean column of the page's shape table), short marks on it (the two
    half-waves, the trough, the PTP) and their values in a panel on the right. The axes are fixed (+-200 uV, 2 s,
    widened for a larger wave), so changing a mean changes the drawing. Slow waves by stage: plot_stage_wave_shapes."""
    p = S.complete_params(params)
    if p['slow_waves'] == 'by stage':
        return plot_stage_wave_shapes(p)
    sfreq = 500.0
    ptp, ratio = float(p['sw_ptp_uV']), float(p['sw_ratio'])
    d_neg, d_pos, trough_pos = float(p['sw_d_neg_s']), float(p['sw_d_pos_s']), float(p['sw_trough_pos'])
    depth = ptp / (1 + ratio)
    height = ratio * depth
    wave = depth * S.wave_template(sfreq, d_neg, d_pos, ratio, trough_pos, *_shape_of(p))
    lead = 0.25                                       # flat signal before the wave, so its start shows
    end = d_neg + d_pos
    y_lim = max(SHAPE_Y_UV, 1.2 * max(depth, height))
    x_end = max(SHAPE_X_S, end + 0.6)
    t = np.concatenate([[-lead], np.arange(len(wave)) / sfreq, [end, x_end]])
    y = np.concatenate([[0.0], wave, [0.0, 0.0]])
    fig, (ax, panel) = plt.subplots(1, 2, figsize=(5.9, 2.3), width_ratios=[3, 1.8], constrained_layout=True)
    ax.axhline(0, color=REFERENCE_LINE_COLOR, linewidth=0.8, linestyle='--')
    ax.plot(t, y, color=SERIES_COLORS[0], linewidth=2)
    arrow = dict(arrowstyle='<->', color=TEXT_COLOR, linewidth=0.8, shrinkA=0, shrinkB=0)
    small = dict(fontsize=7, color=TEXT_COLOR)
    # the two half-waves: arrows on the free side of the zero line
    ax.annotate('', xy=(0, 0.45 * y_lim), xytext=(d_neg, 0.45 * y_lim), arrowprops=arrow)
    ax.text(d_neg / 2, 0.5 * y_lim, 'negative half-wave', ha='center', va='bottom', **small)
    ax.annotate('', xy=(d_neg, -0.45 * y_lim), xytext=(end, -0.45 * y_lim), arrowprops=arrow)
    ax.text(d_neg + d_pos / 2, -0.5 * y_lim, 'positive half-wave', ha='center', va='top', **small)
    # the trough, the PTP right of the wave
    t_trough = trough_pos * d_neg
    ax.plot([t_trough], [-depth], 'o', color=TEXT_COLOR, markersize=4)
    ax.text(t_trough, -depth - 0.05 * y_lim, 'trough', ha='center', va='top', **small)
    x_ptp = end + 0.12
    ax.plot([t_trough, x_ptp], [-depth, -depth], color=REFERENCE_LINE_COLOR, linewidth=0.6, linestyle=':')
    ax.plot([d_neg + float(p['sw_pos_peak']) * d_pos, x_ptp], [height, height], color=REFERENCE_LINE_COLOR,
            linewidth=0.6, linestyle=':')
    ax.annotate('', xy=(x_ptp, -depth), xytext=(x_ptp, height), arrowprops=arrow)
    ax.text(x_ptp + 0.04, (height - depth) / 2, 'PTP', ha='left', va='center', **small)
    ax.set_xlim(-lead, x_end)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('µV (F3, linked mastoids)', fontsize=8)
    ax.set_title('The mean slow wave', fontsize=9, color=TEXT_COLOR)
    _style(ax)
    panel.axis('off')
    values = [('PTP', f'{ptp:g} µV'), ('peak / trough', f'{ratio:g}'), ('negative half-wave', f'{d_neg:g} s'),
              ('positive half-wave', f'{d_pos:g} s'), ('trough position', f'{trough_pos:g}')]
    for k, (name, value) in enumerate(values):
        panel.text(0, 0.9 - 0.17 * k, name, fontsize=8, color=TEXT_COLOR, va='center', transform=panel.transAxes)
        panel.text(1, 0.9 - 0.17 * k, value, fontsize=8, color=TEXT_COLOR, va='center', ha='right',
                   fontweight='bold', transform=panel.transAxes)
    return fig


def _annotated_wave(ax, stage, law, shape, y_lim):
    """The median wave of one stage's law on `ax`, marked: the PTP, the trough and the peak from zero, the two
    half-waves (from one zero crossing to the next) and where the trough lies in the negative half-wave."""
    sfreq = 500.0
    ptp, ratio = float(law['ptp_uV']), float(law['ratio'])
    d_neg, d_pos, trough_pos = float(law['d_neg_s']), float(law['d_pos_s']), float(law['trough_pos'])
    depth = ptp / (1 + ratio)
    height = ratio * depth
    end = d_neg + d_pos
    wave = depth * S.wave_template(sfreq, d_neg, d_pos, ratio, trough_pos, *shape)
    t = np.concatenate([[-0.25], np.arange(len(wave)) / sfreq, [end, end + 0.8]])
    ax.axhline(0, color=REFERENCE_LINE_COLOR, linewidth=0.8, linestyle='--')
    ax.plot(t, np.concatenate([[0.0], wave, [0.0, 0.0]]), color=SERIES_COLORS[0], linewidth=2)
    arrow = dict(arrowstyle='<->', color=TEXT_COLOR, linewidth=0.8, shrinkA=0, shrinkB=0)
    small = dict(fontsize=7, color=TEXT_COLOR)
    # the half-waves, on the free side of the zero line
    ax.annotate('', xy=(0, 0.62 * y_lim), xytext=(d_neg, 0.62 * y_lim), arrowprops=arrow)
    ax.text(d_neg / 2, 0.66 * y_lim, f'negative half-wave\n{d_neg:g} s', ha='center', va='bottom', **small)
    ax.annotate('', xy=(d_neg, -0.62 * y_lim), xytext=(end, -0.62 * y_lim), arrowprops=arrow)
    ax.text(d_neg + d_pos / 2, -0.66 * y_lim, f'positive half-wave\n{d_pos:g} s', ha='center', va='top', **small)
    # where the trough lies in the negative half-wave
    t_trough = trough_pos * d_neg
    ax.annotate('', xy=(0, 0.2 * y_lim), xytext=(t_trough, 0.2 * y_lim), arrowprops=arrow)
    ax.plot([t_trough, t_trough], [0.2 * y_lim, -depth], color=REFERENCE_LINE_COLOR, linewidth=0.6, linestyle=':')
    ax.text(t_trough / 2, 0.24 * y_lim, f'trough position\n{trough_pos:g}', ha='center', va='bottom', **small)
    # the trough and the peak from zero, the PTP right of the wave
    t_peak = d_neg + shape[2] * d_pos
    ax.plot([t_trough, t_peak], [-depth, height], 'o', color=TEXT_COLOR, markersize=4)
    ax.text(t_trough, -depth - 0.05 * y_lim, f'trough −{depth:.0f} µV', ha='center', va='top', **small)
    ax.text(t_peak, height + 0.05 * y_lim, f'peak +{height:.0f} µV', ha='center', va='bottom', **small)
    x_ptp = end + 0.15
    ax.plot([t_trough, x_ptp], [-depth, -depth], color=REFERENCE_LINE_COLOR, linewidth=0.6, linestyle=':')
    ax.plot([t_peak, x_ptp], [height, height], color=REFERENCE_LINE_COLOR, linewidth=0.6, linestyle=':')
    ax.annotate('', xy=(x_ptp, -depth), xytext=(x_ptp, height), arrowprops=arrow)
    ax.text(x_ptp + 0.04, (height - depth) / 2, f'PTP\n{ptp:g} µV', ha='left', va='center', **small)
    ax.set_xlim(-0.25, end + 0.8)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('µV (F3, linked mastoids)', fontsize=8)
    ax.set_title(f'{S.STAGE_NAMES[stage]}: peak / trough = {height:.0f} / {depth:.0f} = {ratio:g}', fontsize=9,
                 color=TEXT_COLOR)
    _style(ax)


def plot_wave_parameters(stage='N3', stage_waves=None, shape=None):
    """The figure of the help of the slow-wave table (lab, section 2.3), fixed: on the left the values that give the
    median wave of one stage (its column of the table, its names, then the shape settings common to every stage), on
    the right that wave marked (`_annotated_wave`). Default: N3, the table and the shape of the real nights
    (STAGE_WAVES, ANPHY_PARAMS)."""
    stage_waves = stage_waves or S.STAGE_WAVES
    shape = shape or (S.ANPHY_PARAMS['sw_sharpness'], S.ANPHY_PARAMS['sw_pos_sharpness'], S.ANPHY_PARAMS['sw_pos_peak'])
    law = {k: float(v) for k, v in stage_waves[stage].items()}
    names = dict(S.STAGE_WAVE_ROWS)
    rows = [(f'The median {S.STAGE_NAMES[stage]} wave', None)]
    rows += [(names[key], f'{law[key]:g}') for key in ('ptp_uV', 'ratio', 'd_neg_s', 'd_pos_s', 'trough_pos')]
    rows += [('', None), ('Every stage', None), ('Trough sharpness', f'{shape[0]:g}'),
             ('Positive sharpness', f'{shape[1]:g}'), ('Positive peak at', f'{shape[2]:g}')]
    fig, (panel, ax) = plt.subplots(1, 2, figsize=(9.0, 3.4), width_ratios=[1.2, 1.9], constrained_layout=True)
    panel.axis('off')
    for k, (name, value) in enumerate(rows):
        y = 0.95 - 0.09 * k
        if value is None:
            panel.text(0, y, name, fontsize=8, color=TEXT_COLOR, fontweight='bold', va='center',
                       transform=panel.transAxes)
        else:
            panel.text(0.04, y, name, fontsize=8, color=TEXT_COLOR, va='center', transform=panel.transAxes)
            panel.text(1, y, value, fontsize=8, color=TEXT_COLOR, va='center', ha='right', fontweight='bold',
                       transform=panel.transAxes)
    _annotated_wave(ax, stage, law, shape, 1.6 * law['ptp_uV'] / (1 + law['ratio']))
    return fig


# --- outputs -------------------------------------------------------------------------------------------------------

def fig_png(fig, dpi=100):
    """A figure as PNG bytes (to show in the page and embed in the report); the figure is closed."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


SUMMARY_COLUMNS = ['dataset', 'label', 'philosophy', 'reference', 'n_true', 'n_detected', 'recall', 'precision', 'f1',
                   'density_true_per_min', 'density_detected_per_min', 'ptp_ratio', 'slope_down_ratio',
                   'slope_up_zc_ratio', 'dt_median_ms', 'on_small', 'on_distractor', 'background_per_min']


def summary_table(all_metrics, channel=S.FRONTAL):
    """The metrics of `channel`, datasets in their order, methods in catalogue order."""
    m = all_metrics[all_metrics['channel'] == channel].copy()
    order = {k: i for i, k in enumerate(L.METHODS)}
    m['_dataset'] = m['dataset'].map({d: i for i, d in enumerate(dict.fromkeys(m['dataset']))})
    m['_method'] = m['method'].map(order)
    return m.sort_values(['_dataset', '_method'])[SUMMARY_COLUMNS].reset_index(drop=True)


def report_html(title, intro_html, tables, figures):
    """A standalone HTML report: the title, an introduction (HTML), tables ((title, DataFrame)) and figures ((title,
    PNG bytes)), the figures embedded."""
    style = ('body{font-family:Arial,sans-serif;margin:24px;color:#0b0b0b;} table{border-collapse:collapse;'
             'font-size:12px;} th,td{border-bottom:1px solid #ddd;padding:3px 8px;text-align:right;} '
             'th{background:#f2f2f2;} td:first-child,th:first-child{text-align:left;} h2{margin-top:28px;}')
    parts = [f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
             f'<style>{style}</style></head><body><h1>{html.escape(title)}</h1>{intro_html}']
    for name, df in tables:
        parts.append(f'<h2>{html.escape(name)}</h2>')
        parts.append(df.to_html(index=False, border=0, na_rep='–',
                                float_format=lambda v: f'{v:.2f}'))
    for name, png in figures:
        data = base64.b64encode(png).decode('ascii')
        parts.append(f'<h2>{html.escape(name)}</h2><img src="data:image/png;base64,{data}" style="max-width:100%;">')
    parts.append('</body></html>')
    return '\n'.join(parts)


# --- the runs already made in a lab folder -------------------------------------------------------------------------

COMPARISON_COLUMNS = ['run', 'dataset', 'method', 'tolerance_s', 'values']


def _values_text(values):
    """A method's values (its overrides) as one comparable text."""
    return json.dumps(values or {}, sort_keys=True)


def previous_comparisons(lab_folder):
    """What the runs of a lab folder compared: one row per run x dataset x method whose detections are on disk
    (results/<run>/detections/<dataset>__<method>.tsv: a method that failed wrote none), with the run's tolerance and
    that method's values (settings.json). Returns (DataFrame of COMPARISON_COLUMNS, problems): a run whose settings.json
    cannot be read is a problem said to the user, not a crash."""
    rows, problems = [], []
    results = Path(lab_folder) / 'results'
    runs = sorted(p for p in results.iterdir() if p.is_dir()) if results.is_dir() else []
    for run_dir in runs:
        try:
            settings = json.loads((run_dir / 'settings.json').read_text(encoding='utf-8'))
            tolerance = float(settings['tolerance_s'])
            overrides = settings.get('overrides') or {}
        except Exception as e:
            problems.append(f'results/{run_dir.name}: its settings.json cannot be read ({type(e).__name__}: {e})')
            continue
        for path in sorted((run_dir / 'detections').glob('*__*.tsv')):
            dataset, method = path.stem.rsplit('__', 1)
            rows.append({'run': run_dir.name, 'dataset': dataset, 'method': method, 'tolerance_s': tolerance,
                         'values': _values_text(overrides.get(method))})
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS), problems


def already_compared(previous, dataset, methods, tolerance_s, overrides=None):
    """{run: [methods]}: the runs of `previous` (previous_comparisons) that scored `dataset` with one of `methods`, the
    same tolerance and the same values for that method. The methods in the order of `methods`."""
    overrides = overrides or {}
    found = {}
    rows = previous[previous['dataset'].map(os.path.normcase) == os.path.normcase(dataset)]
    for row in rows.itertuples():
        if (row.method in methods and abs(row.tolerance_s - tolerance_s) < 1e-9
                and row.values == _values_text(overrides.get(row.method))):
            found.setdefault(row.run, set()).add(row.method)
    return {run: [m for m in methods if m in done] for run, done in found.items()}
