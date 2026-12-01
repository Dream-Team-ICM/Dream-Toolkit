"""Scoring of slow-wave detections against the ground truth of a simulated dataset (slowwave_sim_lib), and the figures
of the slow-wave lab page (lab_slowwave_detectors_voila).

- The truth a method is compared with is measured in that method's reference, on the noise-free slow-wave signal
  written exactly like the dataset (true_waves): what each channel really shows of each injected wave.
- Matching, per channel, one-to-one, closest first: a detection matches an injected slow wave when its negative peak
  lies within +-tolerance of the wave's negative peak on that channel; a detection that matches none is counted on a
  distractor (same rule), on an artefact (inside its window +- tolerance) or on the background.
- The truth of a method = the slow waves of the stages it searches (its `include`): a method is not blamed for a wave
  in a stage it does not look at. Densities are per minute of those stages.
"""
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import slowwave_lib as L
import slowwave_sim_lib as S

DEFAULT_TOLERANCE_S = 0.15
PHILOSOPHY_ORDER = ['1', '2', '3', '3 + 2']
PHILOSOPHY_LABELS = {'1': 'Absolute threshold', '2': 'Relative threshold', '3': 'Exhaustive inventory',
                     '3 + 2': 'Inventory + relative selection'}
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
                  'on_distractor', 'on_artefact', 'background', 'background_per_min']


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
    the wave more than the channel)."""
    sfreq = dataset['sfreq']
    truth, channels = dataset['truth'], dataset['truth_channels']
    columns = ['event_id', 'kind', 'channel', 'stage', 'extent', 'train_id', 'neg_peak_s', 'true_neg_amp_uV',
               'true_pos_amp_uV', 'true_ptp_uV', 'true_d_neg_s', 'ptp_ref_uV', 'inverted']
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
            rows.append({'event_id': r.event_id, 'kind': kind, 'channel': r.channel, 'stage': r.stage,
                         'extent': r.extent, 'train_id': r.train_id, 'neg_peak_s': (s + low) / sfreq,
                         'true_neg_amp_uV': -float(segment[low]), 'true_pos_amp_uV': float(segment[high]),
                         'true_ptp_uV': float(segment[high] - segment[low]), 'true_d_neg_s': r.d_neg_s,
                         'ptp_ref_uV': r.ptp_ref_uV, 'inverted': high < low})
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


def match(detections, truth_waves, truth, tolerance_s=DEFAULT_TOLERANCE_S):
    """The detections with what each one hit ('match': sw / distractor / artefact / background, the event, dt_s =
    detection - truth negative peak, the true amplitudes), and the true waves with 'detected'."""
    det = detections.reset_index(drop=True).copy()
    det['match'] = 'background'
    det['event_id'] = -1
    for column in ('dt_s', 'true_ptp_uV', 'true_neg_amp_uV', 'true_d_neg_s'):
        det[column] = np.nan
    tw = truth_waves.reset_index(drop=True).copy()
    tw['detected'] = False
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
            det.loc[d, 'event_id'] = tw.loc[t, 'event_id'].to_numpy()
            det.loc[d, 'dt_s'] = det.loc[d, 'neg_peak_s'].to_numpy() - tw.loc[t, 'neg_peak_s'].to_numpy()
            for column in ('true_ptp_uV', 'true_neg_amp_uV', 'true_d_neg_s'):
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


def metrics(det, tw, dataset, method, spec, dataset_name=''):
    """One row per EEG channel and one row 'all' (the channels pooled) for one method on one dataset."""
    include = spec['include']
    minutes = included_minutes(dataset['stages'], include)
    true_sw = tw[(tw['kind'] == 'sw') & (tw['stage'].isin(include) if include else True)]
    rows = []
    for channel in sorted(set(true_sw['channel']) | set(det['channel'])) + ['all']:
        t = true_sw if channel == 'all' else true_sw[true_sw['channel'] == channel]
        d = det if channel == 'all' else det[det['channel'] == channel]
        hits = d[d['match'] == 'sw']
        n_true, n_det, tp = len(t), len(d), len(hits)
        recall = t['detected'].mean() if n_true else np.nan
        precision = tp / n_det if n_det else np.nan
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
                     'on_distractor': int((d['match'] == 'distractor').sum()),
                     'on_artefact': int((d['match'] == 'artefact').sum()),
                     'background': int((d['match'] == 'background').sum()),
                     'background_per_min': (d['match'] == 'background').sum() / minutes if minutes else np.nan})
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
            det, tw = match(detections, truth_per_reference[spec['reference']], dataset['truth'], tolerance_s)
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
                    label=L.METHODS[m]['label'])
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
        ax.set_title(L.METHODS[m]['label'], fontsize=8, color=TEXT_COLOR)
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
    ax.set_yticks(range(len(methods)), [L.METHODS[x]['label'] for x in methods], fontsize=8)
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
        ax.set_xticks(range(len(methods)), [L.METHODS[x]['label'] for x in methods], rotation=40, ha='right',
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
        ax.set_title(L.METHODS[x]['label'], fontsize=7, color=TEXT_COLOR)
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
                    label=L.METHODS[x]['label'])
        ax.set_title(PHILOSOPHY_LABELS[philosophy], fontsize=9, color=TEXT_COLOR)
        ax.set_xlabel(parameter, fontsize=8, color=TEXT_COLOR)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    axes[0][0].set_ylabel(f'{metric} on {channel}', fontsize=8, color=TEXT_COLOR)
    fig.tight_layout()
    return fig
