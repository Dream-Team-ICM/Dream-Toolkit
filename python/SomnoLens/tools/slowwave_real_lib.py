"""The slow-wave lab on real recordings (section 6 of lab_slowwave_detectors_voila): a participant of a SomnoLens study
read as the methods need it, the detections of the methods, their flags (rejected epochs, dropped channels), the
agreement between methods, the summaries and the figures. There is no ground truth here.

How a participant is read:
- tool 2's channel configuration: its names, its montage channels only (the context channels EOG / EMG / ECG and a flat
  BrainVision online reference left out), and the expert hypnogram (one label per 30 s epoch);
- the recording read by time chunks and resampled to RESAMPLE_HZ when its rate is higher (scipy's polyphase resampling,
  anti-aliased; each chunk padded on both sides, so the chunks join as a resampling of the whole signal would), in µV.
  A 32-electrode night at 1024 Hz would otherwise take 11 GB;
- a high-pass at HIGHPASS_HZ (0.1 Hz, zero phase), as the AC coupling of the amplifiers the methods were published
  with: below every method's band (0.2 Hz and above), it only keeps a slow drift (a DC-coupled recording) from fooling
  the checks the methods make on the unfiltered signal (YASA's amplitude check, Andrillon's 150 µV exclusion, Muehlroth's
  500 µV artefacts). Seen on a Curry night: without it, YASA refused every channel;
- the reference: each method's own (contralateral mastoid, linked mastoids) when both mastoids are found by name
  (MASTOID_PAIRS); otherwise tool 2's reference is applied at load and every method runs on it ('as recorded').

The methods then run channel by channel, the two mastoids beside the channel (memory: one channel at a time). It gives
what a run on the whole montage gives: every detector and every rule works channel by channel, Muehlroth's artefact
segments (an artefact on any channel) are computed first over every channel, and the average reference is subtracted
first.

Rejected data (the toolkit's policy): every detection is computed and kept, flagged `rejected` when its epoch was
rejected by tool 8 or 8bis and `channel_dropped` when its channel was dropped, and left out of the summaries and figures.
"""
import copy
import json
import math
import os
import textwrap
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import signal

import quality_lib as QL                   # the toolkit's hypnospectrogram (multitaper, colour scale)
import recording_lib as RL                 # EDF, BrainVision, Curry
import slowwave_compare_lib as CMP
import slowwave_lib as L
import slowwave_sim_lib as SIM
from edf_io_lib import adapt_remap_dict_to_suffixes, draw_hypnogram, drop_suffix_duplicates, load_hypno_labels

RESAMPLE_HZ = 256           # above every method's band and resampling (100 to 128 Hz): memory, on dense long nights
CHUNK_S = 600               # the recording read and resampled 10 min at a time
PAD_S = 10                  # each chunk padded by 10 s on both sides, the padding cut after resampling
HIGHPASS_HZ = 0.1           # the AC coupling of the papers' amplifiers (None: the raw signal as recorded)
HIGHPASS_CHOICES = (0.1, 0.3, None)
MASTOID_PAIRS = [('M1', 'M2'), ('A1', 'A2'), ('TP9', 'TP10')]
MASTOID_REFERENCES = ('contralateral mastoid', 'linked mastoids')
WAVE_WINDOW_S = (-1.0, 1.5)
DISPLAY_LOWPASS_HZ = 30.0       # the trace's low-pass, for reading only (removes EMG and the mains, keeps spindles)
LOWPASS_CHOICES = (30.0, 15.0, 8.0, None)
DISPLAY_PAD_S = 5.0             # the window filtered with 5 s on each side, cut after (no edge effect in the window)
# the figures of a view, row by row as the page shows them: two side by side (half the width each) or one alone
FIGURE_ROWS = [('wave', 'topographies'), ('tf',), ('agreement', 'density'), ('measures',)]
HALF_FIGSIZE = (6.0, 4.0)       # a figure of a two-figure row (inches)
SUMMARY_COLUMNS = ['participant', 'method', 'label', 'reference', 'channel', 'stage', 'minutes', 'n', 'density_per_min',
                   'ptp_uV', 'neg_dur_s', 'slope_down', 'slope_up_zc', 'slope_up', 'trough_pos', 'channel_dropped']
AGREEMENT_COLUMNS = ['participant', 'channel', 'method_a', 'method_b', 'n_a', 'n_found_by_b', 'share']
MEASURES = [('ptp_uV', 'PTP (µV)'), ('neg_dur_s', 'Negative half-wave (s)'), ('slope_down', 'Descending slope (µV/s)'),
            ('slope_up_zc', 'Rise to zero (µV/s)'), ('trough_pos', 'Trough position in the negative half')]


def _norm(text):
    return os.path.normcase(str(text))


# --- reading a participant -----------------------------------------------------------------------------------------

def find_mastoids(names):
    """The two mastoids of `names` (left, right) by their name (M1 / M2, A1 / A2, TP9 / TP10, any case), else None."""
    lower = {n.lower(): n for n in names}
    for left, right in MASTOID_PAIRS:
        if left.lower() in lower and right.lower() in lower:
            return lower[left.lower()], lower[right.lower()]
    return None


def resampled(read, n_samples, sfreq, target=RESAMPLE_HZ, chunk_s=CHUNK_S, pad_s=PAD_S, progress=None):
    """The signal that read(start, stop) gives (channels x samples, native rate) at `target` Hz when the native rate is
    higher, else as it is: (data, sfreq), kept in float32 (half the memory; a channel goes back to float64 when a method
    runs on it). Read and resampled a chunk at a time, each chunk padded by pad_s on both sides and the padding cut
    after (the polyphase filter is a few dozen samples long: the chunks join as the whole signal's resampling would).
    progress(done, total) after each chunk."""
    if sfreq <= target:
        up = down = 1
    else:
        ratio = Fraction(target) / Fraction(sfreq).limit_denominator(1000)
        up, down = ratio.numerator, ratio.denominator
    step = down * max(1, int(chunk_s * sfreq) // down)      # chunk boundaries fall on whole output samples
    pad = 0 if up == down else down * max(1, int(pad_s * sfreq) // down)
    n_out = math.ceil(n_samples * up / down)
    out = None
    starts = range(0, n_samples, step)
    for k, start in enumerate(starts):
        stop = min(start + step, n_samples)
        a, b = max(0, start - pad), min(n_samples, stop + pad)
        chunk = read(a, b) if up == down else signal.resample_poly(read(a, b), up, down, axis=1)
        first = (start - a) * up // down
        o = start * up // down
        length = (min(n_out, math.ceil(stop * up / down))) - o
        if out is None:
            out = np.empty((chunk.shape[0], n_out), dtype=np.float32)
        out[:, o:o + length] = chunk[:, first:first + length]
        if progress:
            progress(k + 1, len(starts))
    return out, float(sfreq) * up / down


def load_participant(path, sub_config, hypno_path, target=RESAMPLE_HZ, highpass=HIGHPASS_HZ, progress=None):
    """One participant as the methods need it: {file_id, data (channels x samples, µV), ch_names, sfreq,
    native_sfreq, highpass_hz, stages, mastoids (left, right) or None, recording_reference, reference_note}. Raises
    ValueError for a recording that cannot be used (no channel of the montage, samples that are not numbers)."""
    path = Path(path)
    remap = dict(sub_config.get('remap') or {})
    if not remap:
        raise ValueError('no channel in tool 2\'s configuration for this participant')
    raw = RL.read_raw(path, include=list(remap), preload=False)
    raw, _ = drop_suffix_duplicates(raw)
    raw.rename_channels(adapt_remap_dict_to_suffixes(raw, remap))
    context = {_norm(c) for c in (sub_config.get('context_channels') or {}).values() if c}
    names = [c for c in raw.ch_names if _norm(c) not in context]
    mastoids = find_mastoids(names)
    flat = RL.flat_online_reference(path, sub_config)
    recording_reference = flat or 'ideal'
    if flat and not (mastoids and flat in mastoids):
        names = [c for c in names if c != flat]       # a flat online reference: no signal to detect on
    if not names:
        raise ValueError('none of the montage\'s channels is in the recording')

    def read(a, b):
        return raw.get_data(picks=names, start=a, stop=b) * 1e6

    data, sfreq = resampled(read, raw.n_times, raw.info['sfreq'], target, progress=progress)
    bad = [c for c, ok in zip(names, np.isfinite(data).all(axis=1)) if not ok]
    if bad:
        raise ValueError(f'samples that are not numbers (NaN, infinite) on {", ".join(bad)}: a damaged file')
    if highpass:
        for i in range(len(names)):        # a channel at a time (memory), back in float32
            data[i] = mne.filter.filter_data(data[i].astype(np.float64), sfreq, highpass, None, phase='zero',
                                             verbose=False)
    if mastoids:
        note = f"each method's own reference (mastoids {mastoids[0]}, {mastoids[1]})"
    else:
        ref = sub_config.get('ref_channels') or []
        if ref == 'average':
            data = data - data.mean(axis=0)
            note = "no two mastoids found: every method runs on tool 2's average reference"
        elif isinstance(ref, list) and [c for c in ref if c in names]:
            present = [c for c in ref if c in names]
            data = data - data[[names.index(c) for c in present]].mean(axis=0)
            keep = [i for i, c in enumerate(names) if c not in present]   # the reference channels are now flat
            data, names = data[keep], [names[i] for i in keep]
            note = f"no two mastoids found: every method runs on tool 2's reference ({', '.join(present)})"
        else:
            note = 'no two mastoids found and no reference in tool 2: every method runs on the recording as recorded'
    return {'file_id': path.stem, 'data': data, 'ch_names': names, 'sfreq': sfreq,
            'native_sfreq': float(raw.info['sfreq']), 'highpass_hz': highpass,
            'stages': [str(s) for s in load_hypno_labels(hypno_path)],
            'mastoids': mastoids, 'recording_reference': recording_reference, 'reference_note': note}


def find_hypnogram(study, recording, suffix):
    """A participant's hypnogram, <recording name><suffix>: beside the recording, else anywhere in the study (by its
    name, as tools 5, 6 and 7 find it), else None."""
    name = Path(recording).stem + suffix
    beside = Path(recording).with_name(name)
    if beside.is_file():
        return beside
    return _find(study, name)


def display_signal(p, channel):
    """`channel` of a participant in the display reference: linked mastoids when both are found, else as loaded (tool
    2's reference)."""
    x = p['data'][p['ch_names'].index(channel)].astype(np.float64)
    if p['mastoids']:
        left, right = (p['data'][p['ch_names'].index(m)].astype(np.float64) for m in p['mastoids'])
        x = x - (left + right) / 2
    return x


def eeg_channels(p):
    """The channels detected on: the montage without the two mastoids."""
    return [c for c in p['ch_names'] if not p['mastoids'] or c not in p['mastoids']]


def default_channel(names):
    """The channel of the maps: F3 when present, else the first frontal one, else the first."""
    lower = {n.lower(): n for n in names}
    if 'f3' in lower:
        return lower['f3']
    return next((n for n in names if n.upper().startswith('F') and not n.upper().startswith('FP')), names[0])


# --- the methods, a channel at a time ------------------------------------------------------------------------------

def run_method(p, method, overrides=None, progress=None):
    """One method on a participant, channel by channel: (detections, the reference used). Its own reference when it
    can be built; without two mastoids, 'as recorded' (tool 2's reference, applied at load)."""
    ov = copy.deepcopy(overrides or {})
    spec = L.method_spec(method, ov)
    reference = spec['reference']
    if reference in MASTOID_REFERENCES and p['mastoids'] is None:
        reference = 'as recorded'
    data, names, sfreq = p['data'], p['ch_names'], p['sfreq']
    index = {c: i for i, c in enumerate(names)}
    mastoids = p['mastoids'] or ('', '')
    average = data.mean(axis=0, dtype=np.float64) if reference == 'average' else None
    run_reference = 'as recorded' if reference == 'average' else reference
    ov['reference'] = run_reference

    def channel_input(c):
        """The channel (and the mastoids) in float64, as a method takes it."""
        if reference == 'average':
            return (data[index[c]].astype(np.float64) - average)[None], [c], ('', '')
        if reference in MASTOID_REFERENCES:
            rows = [c, *mastoids]
            return data[[index[r] for r in rows]].astype(np.float64), rows, mastoids
        return data[index[c]].astype(np.float64)[None], [c], ('', '')

    eeg = eeg_channels(p)
    if spec['detector'] == 'muehlroth' and spec['settings'].get('artefacts', True):
        s = dict(L.MUEHLROTH, **{k: v for k, v in spec['settings'].items() if k in L.MUEHLROTH})
        mask = np.zeros(data.shape[1], dtype=bool)
        for c in eeg:
            x, rows, m = channel_input(c)
            ref_x, _ = L.rereference(x, rows, run_reference, m, p['recording_reference'])
            mask |= L.muehlroth_artefacts(ref_x, sfreq, s['artefact_range_uV'], s['artefact_z'],
                                          s['artefact_segment_s'])
        ov.setdefault('settings', {})['artefact_mask'] = mask
    out = []
    for k, c in enumerate(eeg):
        x, rows, m = channel_input(c)
        out.append(L.run_method(method, x, rows, sfreq, p['stages'], m, p['recording_reference'], overrides=ov))
        if progress:
            progress(k + 1, len(eeg))
    frames = [o for o in out if len(o)]       # a channel without detection adds nothing
    det = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=L.COLUMNS)
    det['reference'] = reference
    return det, reference


def detection_trace(p, method, channel, overrides=None):
    """`channel` as `method` detects on it (the last row of the trace): in the method's reference as run_method builds
    it, then the detector's own filter (slowwave_lib.detection_signal), over the whole night: (y, its sampling rate, the
    filter and the reference in words)."""
    spec = L.method_spec(method, overrides)
    reference = spec['reference']
    if reference in MASTOID_REFERENCES and p['mastoids'] is None:
        reference = 'as recorded'
    i = p['ch_names'].index(channel)
    if reference == 'average':
        x = p['data'][i].astype(np.float64) - p['data'].mean(axis=0, dtype=np.float64)
    elif reference in MASTOID_REFERENCES:
        rows = [channel, *p['mastoids']]
        data = p['data'][[p['ch_names'].index(r) for r in rows]].astype(np.float64)
        x = L.rereference(data, rows, reference, p['mastoids'], p['recording_reference'])[0][0]
    else:
        x = p['data'][i].astype(np.float64)
    y, fs, text = L.detection_signal(method, x, p['sfreq'], overrides)
    return y, fs, f'{text}, {reference}'


# --- the decisions of tools 8 / 8bis -------------------------------------------------------------------------------

def _find(folder, name):
    """The file `name` under `folder` (recursive, the name compared with normcase), else None."""
    if not folder or not Path(folder).is_dir():
        return None
    return next((f for f in Path(folder).rglob('*') if _norm(f.name) == _norm(name)), None)


def read_decision(decision_folder, epochs_folder, file_id):
    """What tool 8 or 8bis decided for a participant: (rejected epoch indices, dropped channels, epoch length in s,
    note). The epochs are tool 7's (from the recording start, of the length its sidecar records, 30 s by default).
    Without a decision folder: nothing rejected."""
    if not decision_folder:
        return set(), set(), SIM.EPOCH_S, 'no decision of tool 8 / 8bis: every epoch kept'
    epochs_table = _find(decision_folder, f'{file_id}_epoch_decision.tsv')
    if epochs_table is None:
        return set(), set(), SIM.EPOCH_S, 'not in the decision folder: every epoch kept'
    table = pd.read_csv(epochs_table, sep='\t')
    rejected = set(table.loc[table['rejected'].astype(bool), 'epoch_idx'].astype(int))
    dropped = set()
    channels_table = _find(decision_folder, f'{file_id}_channel_decision.tsv')
    if channels_table is not None:
        ct = pd.read_csv(channels_table, sep='\t')
        dropped = set(ct.loc[ct['dropped'].astype(bool), 'channel'].astype(str))
    epoch_s = SIM.EPOCH_S
    sidecar = _find(epochs_folder, f'{file_id}_preprocessing_params.json')
    if sidecar is not None:
        try:
            epoch_s = float(json.loads(sidecar.read_text(encoding='utf-8')).get('epoch_length_s', SIM.EPOCH_S))
        except Exception:
            pass
    return rejected, dropped, epoch_s, f'{len(rejected)} epochs rejected, {len(dropped)} channels dropped'


def flag(det, rejected, dropped, epoch_s):
    """The detections with their tool-7 epoch, `rejected` (that epoch rejected) and `channel_dropped`."""
    out = det.copy()
    out['epoch_idx'] = (out['neg_peak_s'] // epoch_s).astype(int) if len(out) else pd.Series(dtype=int)
    out['rejected'] = out['epoch_idx'].isin(rejected)
    out['channel_dropped'] = out['channel'].isin(dropped)
    return out


def kept(det):
    """The detections the summaries use: neither in a rejected epoch nor on a dropped channel."""
    return det[~det['rejected'] & ~det['channel_dropped']]


def kept_minutes(stages, n_seconds, rejected, epoch_s):
    """{stage: minutes outside the rejected epochs}, counted second by second."""
    seconds = np.arange(int(n_seconds))
    stage_of = np.array([stages[s // SIM.EPOCH_S] if s // SIM.EPOCH_S < len(stages) else '' for s in seconds])
    out_mask = np.isin(seconds // epoch_s, list(rejected)) if rejected else np.zeros(len(seconds), dtype=bool)
    return {stage: float(((stage_of == stage) & ~out_mask).sum()) / 60 for stage in set(stage_of) if stage}


# --- summaries and agreement ---------------------------------------------------------------------------------------

def _with_trough_pos(det):
    out = det.copy()
    half = (out['mid_crossing_s'] - out['start_s']).replace(0, np.nan)
    out['trough_pos'] = (out['neg_peak_s'] - out['start_s']) / half
    return out


def summary(file_id, det, method, reference, channels, minutes, dropped):
    """One row per channel × stage the method searches, plus stage 'all' (those stages together): the number of kept
    detections, the kept minutes, the density per minute and the median measures."""
    spec = L.METHODS[method]
    include = spec['include'] or L.ALL_STAGES
    d = _with_trough_pos(kept(det))
    rows = []
    for channel in channels:
        dc = d[d['channel'] == channel]
        for stage in [*include, 'all']:
            ds = dc if stage == 'all' else dc[dc['stage'] == stage]
            mins = sum(minutes.get(s, 0.0) for s in include) if stage == 'all' else minutes.get(stage, 0.0)
            row = {'participant': file_id, 'method': method, 'label': spec['label'], 'reference': reference,
                   'channel': channel, 'stage': stage, 'minutes': mins, 'n': len(ds),
                   'density_per_min': len(ds) / mins if mins else np.nan, 'channel_dropped': channel in dropped}
            for column in ('ptp_uV', 'neg_dur_s', 'slope_down', 'slope_up_zc', 'slope_up', 'trough_pos'):
                row[column] = float(ds[column].median()) if len(ds) else np.nan
            rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def agreement(file_id, dets, tolerance_s=CMP.DEFAULT_TOLERANCE_S):
    """For each ordered pair of methods (A, B) and each channel, plus 'all': A's kept detections in the stages both
    search, and how many B finds too (its own kept detections, one to one, negative peaks within the tolerance)."""
    rows = []
    methods = list(dets)
    for a in methods:
        for b in methods:
            if a == b:
                continue
            common = set(L.METHODS[a]['include'] or L.ALL_STAGES) & set(L.METHODS[b]['include'] or L.ALL_STAGES)
            da, db = kept(dets[a]), kept(dets[b])
            da, db = da[da['stage'].isin(common)], db[db['stage'].isin(common)]
            total_a = total_found = 0
            for channel in sorted(set(da['channel'])):
                ta = da.loc[da['channel'] == channel, 'neg_peak_s'].to_numpy()
                tb = db.loc[db['channel'] == channel, 'neg_peak_s'].to_numpy()
                found = len(CMP._pairs(ta, tb, tolerance_s))
                rows.append({'participant': file_id, 'channel': channel, 'method_a': a, 'method_b': b, 'n_a': len(ta),
                             'n_found_by_b': found, 'share': found / len(ta) if len(ta) else np.nan})
                total_a, total_found = total_a + len(ta), total_found + found
            rows.append({'participant': file_id, 'channel': 'all', 'method_a': a, 'method_b': b, 'n_a': total_a,
                         'n_found_by_b': total_found, 'share': total_found / total_a if total_a else np.nan})
    return pd.DataFrame(rows, columns=AGREEMENT_COLUMNS)


def pooled_agreement(table):
    """The agreement over participants (or channels): the sums of n_a and n_found_by_b, rows 'all' only."""
    t = table[table['channel'] == 'all']
    g = t.groupby(['method_a', 'method_b'], sort=False)[['n_a', 'n_found_by_b']].sum().reset_index()
    g['share'] = g['n_found_by_b'] / g['n_a'].replace(0, np.nan)
    return g


def curves(p, dets, rejected, epoch_s, channel):
    """The average detected wave of each method on every channel (display reference), and its trough-locked
    time-frequency map on `channel` (dB against the kept time of the stages it searches): a dict of arrays, saved as
    the participant's .npz."""
    out = {}
    sfreq, n = p['sfreq'], p['data'].shape[1]
    for method, det in dets.items():
        d = kept(det)
        for c in sorted(set(d['channel'])):
            times, mean, _sd, count = CMP.average_waveform(display_signal(p, c), sfreq,
                                                           d.loc[d['channel'] == c, 'neg_peak_s'], WAVE_WINDOW_S)
            out['wave_times'] = times
            out[f'wave|{method}|{c}'] = mean
            out[f'n|{method}|{c}'] = np.array(count)
        if channel in p['ch_names']:
            include = L.METHODS[method]['include'] or L.ALL_STAGES
            baseline = CMP.stage_mask(p['stages'], n, sfreq, include)
            if rejected:
                epoch_of = np.arange(n) // int(round(epoch_s * sfreq))
                baseline &= ~np.isin(epoch_of, list(rejected))
            times, freqs, db, count = CMP.trough_locked_power(display_signal(p, channel), sfreq,
                                                              d.loc[d['channel'] == channel, 'neg_peak_s'], baseline)
            out['tf_times'], out['tf_freqs'] = times, freqs
            out[f'tf|{method}'] = db
            out[f'tfn|{method}'] = np.array(count)
    return out


# --- figures -------------------------------------------------------------------------------------------------------

def _labels(methods, width=None):
    """The methods' labels, wrapped at `width` characters when given (a long label on a half-width figure)."""
    labels = [L.METHODS[m]['label'] if m in L.METHODS else m for m in methods]
    return [textwrap.fill(label, width) for label in labels] if width else labels


def _colors(methods):
    colors = CMP.method_colors()
    return [colors.get(m, CMP.SERIES_COLORS[k % len(CMP.SERIES_COLORS)]) for k, m in enumerate(methods)]


def plot_agreement(table, title=''):
    """The share of each method's detections (rows) that each other method (columns) finds too."""
    methods = list(dict.fromkeys([*table['method_a'], *table['method_b']]))
    m = np.full((len(methods), len(methods)), np.nan)
    for r in table.itertuples():
        m[methods.index(r.method_a), methods.index(r.method_b)] = r.share
    fig, ax = plt.subplots(figsize=HALF_FIGSIZE, layout='constrained')
    image = ax.imshow(m, vmin=0, vmax=1, cmap='Blues')             # square cells: a square matrix
    for i in range(len(methods)):
        for j in range(len(methods)):
            if np.isfinite(m[i, j]):
                ax.text(j, i, f'{m[i, j]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if m[i, j] > 0.6 else CMP.TEXT_COLOR)
    ax.set_xticks(range(len(methods)), _labels(methods, 20), rotation=90, ha='center', fontsize=6.5)
    ax.set_yticks(range(len(methods)), _labels(methods, 22), fontsize=6.5)
    ax.set_xlabel('found by this method too', fontsize=7)
    ax.set_ylabel('the detections of this method', fontsize=7)
    ax.set_title(title or 'Agreement between methods', fontsize=9)
    bar = fig.colorbar(image, ax=ax, shrink=0.8, label='share')
    bar.ax.tick_params(labelsize=7)
    return fig


def plot_densities(table, title=''):
    """The density per stage of each method (the channels' and participants' mean, kept time and detections)."""
    t = table[(table['stage'] != 'all') & ~table['channel_dropped']]
    methods = list(dict.fromkeys(t['method']))
    stages = [s for s in L.ALL_STAGES if s in set(t['stage'])]
    fig, ax = plt.subplots(figsize=HALF_FIGSIZE, layout='constrained')
    width = 0.8 / max(1, len(methods))
    for k, (method, color, label) in enumerate(zip(methods, _colors(methods), _labels(methods, 22))):
        values = [t[(t['method'] == method) & (t['stage'] == s)]['density_per_min'].mean() for s in stages]
        ax.bar(np.arange(len(stages)) + (k - (len(methods) - 1) / 2) * width, np.nan_to_num(values), width,
               color=color, label=label)
    ax.set_xticks(range(len(stages)), [SIM.STAGE_NAMES.get(s, s) for s in stages], fontsize=7)
    ax.set_ylabel('Slow waves per min', fontsize=8)
    ax.set_title(title or 'Density per stage', fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    CMP._style(ax)
    return fig


def plot_density_topographies(table, title=''):
    """On a cap: the density of each method per channel over the stages it searches (a topography each), the channels
    without a known position left out. None with 12 channels or fewer (bars instead)."""
    t = table[(table['stage'] == 'all') & ~table['channel_dropped']]
    positions = {name.lower(): xyz for name, xyz in SIM.POSITIONS.items()}
    channels = [c for c in dict.fromkeys(t['channel']) if c.lower() in positions]
    if len(channels) <= 12:
        return None
    methods = list(dict.fromkeys(t['method']))
    info = mne.create_info(channels, 100.0, 'eeg')
    info.set_montage(mne.channels.make_dig_montage({c: positions[c.lower()] for c in channels}, coord_frame='head'))
    ncols = min(3, len(methods))                        # three caps a row: the figure stays half the page wide
    nrows = math.ceil(len(methods) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(HALF_FIGSIZE[0], 2.0 * nrows + 0.4), layout='constrained',
                             squeeze=False)
    for ax, method, label in zip(axes.flat, methods, _labels(methods, 22)):
        values = [t[(t['method'] == method) & (t['channel'] == c)]['density_per_min'].mean() for c in channels]
        image, _ = mne.viz.plot_topomap(np.nan_to_num(values), info, axes=ax, show=False, cmap='viridis', contours=0)
        bar = fig.colorbar(image, ax=ax, shrink=0.6, label='/min')
        bar.ax.tick_params(labelsize=6)
        ax.set_title(label, fontsize=7)
    for ax in list(axes.flat)[len(methods):]:
        ax.set_visible(False)
    fig.suptitle(title or 'Density per channel', fontsize=9)
    return fig


def plot_distributions(det_by_method, title=''):
    """The distributions of the kept detections' measures, one outline per method."""
    methods = list(det_by_method)
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(14, 3.8), layout='constrained')
    for ax, (column, label) in zip(axes, MEASURES):
        values = {m: _with_trough_pos(kept(det_by_method[m]))[column].dropna() for m in methods}
        allv = pd.concat(values.values()) if values else pd.Series(dtype=float)
        if len(allv):
            low, high = np.percentile(allv, [1, 99])
            bins = np.linspace(low, high if high > low else low + 1, 30)
            for m, color in zip(methods, _colors(methods)):
                if len(values[m]):
                    ax.hist(values[m].clip(bins[0], bins[-1]), bins=bins, histtype='step', color=color, linewidth=1.4,
                            density=True)
        ax.set_xlabel(label, fontsize=9)
        CMP._style(ax)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel('Density of waves', fontsize=9)
    axes[-1].legend(handles=[Line2D([], [], color=c, label=lab)
                             for c, lab in zip(_colors(methods), _labels(methods, 22))],
                    fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    fig.suptitle(title or 'Measures of the detected waves', fontsize=10)
    return fig


def plot_mean_waves(arrays_list, methods, channel, title=''):
    """The average detected wave of each method on `channel` (the mean of the participants' averages), aligned on the
    trough."""
    fig, ax = plt.subplots(figsize=HALF_FIGSIZE, layout='constrained')
    for method, color, label in zip(methods, _colors(methods), _labels(methods, 22)):
        means = [a[f'wave|{method}|{channel}'] for a in arrays_list if f'wave|{method}|{channel}' in a]
        counts = sum(int(a[f'n|{method}|{channel}']) for a in arrays_list if f'n|{method}|{channel}' in a)
        means = [m for m in means if np.isfinite(m).all()]
        if means:
            ax.plot(arrays_list[0]['wave_times'], np.mean(means, axis=0), color=color, linewidth=1.6,
                    label=f'{label}\n(n = {counts})')
    ax.axvline(0, color=CMP.REFERENCE_LINE_COLOR, linewidth=0.8)
    ax.axhline(0, color=CMP.REFERENCE_LINE_COLOR, linewidth=0.6, linestyle='--')
    ax.set_xlabel('Time from the trough (s)', fontsize=8)
    ax.set_ylabel(f'{channel} (µV)', fontsize=8)
    ax.set_title(title or f'Average detected wave on {channel}', fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    CMP._style(ax)
    return fig


def plot_tf_maps(arrays_list, methods, channel, title=''):
    """The trough-locked time-frequency map of each method on `channel` (the mean of the participants' maps), dB
    against the stages it searches (diverging colours, 0 dB white)."""
    with_map = [m for m in methods if any(f'tf|{m}' in a for a in arrays_list)]
    if not with_map:
        return None
    fig, axes = plt.subplots(1, len(with_map), figsize=(3.1 * len(with_map) + 0.8, 2.8), layout='constrained',
                             squeeze=False)
    maps = {m: np.nanmean([a[f'tf|{m}'] for a in arrays_list if f'tf|{m}' in a], axis=0) for m in with_map}
    limit = max([np.nanmax(np.abs(v)) for v in maps.values() if np.isfinite(v).any()] or [1.0])
    a0 = next(a for a in arrays_list if 'tf_times' in a)
    times, freqs = a0['tf_times'], a0['tf_freqs']
    for ax, m in zip(axes[0], with_map):
        mesh = ax.pcolormesh(times, freqs, maps[m], cmap='RdBu_r', vmin=-limit, vmax=limit, shading='nearest')
        ax.set_yscale('log')
        ax.set_yticks([2, 4, 8, 16, 30], ['2', '4', '8', '16', '30'])
        ax.minorticks_off()
        ax.axvline(0, color=CMP.TEXT_COLOR, linewidth=0.8, linestyle='--')
        ax.set_title(L.METHODS[m]['label'] if m in L.METHODS else m, fontsize=8)
        ax.set_xlabel('Time from the trough (s)', fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel('Frequency (Hz)', fontsize=8)
    fig.colorbar(mesh, ax=axes[0].tolist(), shrink=0.8, label='dB vs the stages searched')
    fig.suptitle(title or f'Power around the troughs on {channel}', fontsize=9)
    return fig


def trace_spectrogram(p, channel):
    """The hypnospectrogram of `channel` (display reference) over the night: (frequencies, edges in minutes, dB)."""
    x = display_signal(p, channel)
    if len(x) < int(SIM.EPOCH_S * p['sfreq']):
        return None
    f, t_hours, sxx = QL.compute_hypnospectrogram_sxx(x, p['sfreq'], fmin=0.5, fmax=30)
    return f, np.arange(len(t_hours) + 1) * SIM.EPOCH_S / 60, sxx


def lowpassed_window(x, sfreq, a, b, lowpass_hz):
    """x[a:b] low-passed at `lowpass_hz` (zero phase, MNE's FIR), the window filtered with DISPLAY_PAD_S on each side;
    as it is with None."""
    if not lowpass_hz or lowpass_hz >= sfreq / 2:
        return x[a:b]
    pad = int(round(DISPLAY_PAD_S * sfreq))
    lo, hi = max(0, a - pad), min(len(x), b + pad)
    y = mne.filter.filter_data(x[lo:hi], sfreq, None, lowpass_hz, phase='zero', verbose='error')
    return y[a - lo:b - lo]


def plot_trace(p, dets, channel, start_s=0.0, window_s=30.0, spectrogram=None, lowpass_hz=DISPLAY_LOWPASS_HZ,
               detections=()):
    """The night and a window of `channel`, as the simulated preview: the hypnogram, the hypnospectrogram, one row of
    marks per method (its kept detections on this channel), then the trace of the window (display reference,
    low-passed at `lowpass_hz` for reading) with each method's detections (a mark above the trace at the trough, the
    wave shaded). `detections` = [(method, y, fs, text)] from detection_trace: one row each under the trace, in that
    order, the signal the method detects on with its detections, the trough marked. Rejected epochs are greyed."""
    sfreq = p['sfreq']
    x = display_signal(p, channel)
    if spectrogram is None:
        spectrogram = trace_spectrogram(p, channel)
    methods = list(dets)
    colors = dict(zip(methods, _colors(methods)))
    detections = list(detections or [])
    heights = [0.75, 0.8, 0.25 + 0.12 * len(methods), 1.4] + [1.2] * len(detections)
    fig = plt.figure(figsize=(13, 4.4 + 1.4 * len(detections)), layout='constrained')
    grid = fig.add_gridspec(len(heights), 2, height_ratios=heights, width_ratios=[1, 0.012])
    a = min(max(0, int(round(start_s * sfreq))), len(x) - 1)
    b = min(len(x), a + int(round(window_s * sfreq)))
    t = np.arange(a, b) / sfreq
    duration_min = len(x) / sfreq / 60
    window_min = (t[0] / 60, t[-1] / 60)
    ax_hyp = fig.add_subplot(grid[0, 0])
    draw_hypnogram(ax_hyp, np.arange(len(p['stages']) + 1) * SIM.EPOCH_S / 60, p['stages'], x_axis=False, fontsize=7)
    ax_hyp.axvspan(*window_min, color=CMP.TRUTH_COLOR, alpha=0.25, linewidth=0)
    ax_hyp.set_xlim(0, duration_min)
    ax_hyp.set_title(f'{p["file_id"]}, {channel}: the night (the shaded window = the trace below)', fontsize=9)
    ax = fig.add_subplot(grid[1, 0], sharex=ax_hyp)
    if spectrogram is not None:
        f, edges, sxx = spectrogram
        sxx, norm, cmap = QL.spectrogram_colour_scale(sxx)
        df = f[1] - f[0] if len(f) > 1 else 1.0
        mesh = ax.pcolormesh(edges, np.r_[f - df / 2, f[-1] + df / 2], sxx, norm=norm, cmap=cmap, shading='flat')
        bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[1, 1]))
        bar.set_label('dB (µV²/Hz)', fontsize=7)
        bar.ax.tick_params(labelsize=7)
    for edge in window_min:
        ax.axvline(edge, color='white', linewidth=1)
    ax.set_ylabel('Hz', fontsize=8)
    ax.tick_params(labelsize=7, labelbottom=False)
    ax = fig.add_subplot(grid[2, 0], sharex=ax_hyp)
    for row, method in enumerate(reversed(methods)):
        d = kept(dets[method])
        ax.vlines(d.loc[d['channel'] == channel, 'neg_peak_s'] / 60, row - 0.4, row + 0.4, color=colors[method],
                  linewidth=0.8)
    ax.set_yticks(range(len(methods)), list(reversed(_labels(methods))), fontsize=7)
    ax.axvspan(*window_min, color=CMP.TRUTH_COLOR, alpha=0.25, linewidth=0)
    ax.set_xlim(0, duration_min)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_xlabel('Time (min)', fontsize=8)
    CMP._style(ax)
    ax.tick_params(labelsize=7)
    ax.grid(False)
    ax = fig.add_subplot(grid[3, 0])
    for k, method in enumerate(methods):
        d = dets[method]
        d = d[(d['channel'] == channel) & (d['end_s'] > t[0]) & (d['start_s'] < t[-1])]
        for r in d.itertuples():
            grey = r.rejected or r.channel_dropped
            ax.axvspan(max(r.start_s, t[0]), min(r.end_s, t[-1]), color=colors[method], alpha=0.06 if grey else 0.12,
                       linewidth=0)
            ax.plot([r.neg_peak_s], [CMP.EEG_ROW_UV * (0.95 - 0.09 * k)], marker='v', markersize=5,
                    color='#b0b0b0' if grey else colors[method], clip_on=False)
    ax.plot(t, lowpassed_window(x, sfreq, a, b, lowpass_hz), color=CMP.TEXT_COLOR, linewidth=0.8, clip_on=False)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-CMP.EEG_ROW_UV, CMP.EEG_ROW_UV)
    ax.set_xlabel('Time (s)', fontsize=8)
    shown = f'low-passed at {lowpass_hz:g} Hz' if lowpass_hz and lowpass_hz < sfreq / 2 else 'as loaded'
    ax.set_title(f'{channel}, {shown} (display only)', fontsize=8, loc='left')
    ax.set_ylabel(f'{channel} (µV)', fontsize=8)
    CMP._style(ax)                  # no legend: the rows of marks above name each method's colour, in the same order
    trace_ax = ax
    for row, (method, y, fs, text) in enumerate(detections):
        ax.set_xlabel('')                                   # the time axis named once, under the last row
        ax = fig.add_subplot(grid[4 + row, 0], sharex=trace_ax)
        ya, yb = max(0, int(np.floor(t[0] * fs))), min(len(y), int(np.ceil(t[-1] * fs)) + 1)
        ax.plot(np.arange(ya, yb) / fs, y[ya:yb], color=CMP.TEXT_COLOR, linewidth=0.8, clip_on=False)
        ax.axhline(0, color=CMP.REFERENCE_LINE_COLOR, linewidth=0.6, linestyle='--')
        d = dets.get(method, pd.DataFrame(columns=['channel', 'start_s', 'end_s']))
        d = d[(d['channel'] == channel) & (d['end_s'] > t[0]) & (d['start_s'] < t[-1])]
        for r in d.itertuples():
            grey = r.rejected or r.channel_dropped
            ax.axvspan(max(r.start_s, t[0]), min(r.end_s, t[-1]), color=colors.get(method, CMP.TRUTH_COLOR),
                       alpha=0.06 if grey else 0.15, linewidth=0)
            ax.plot([r.neg_peak_s], [-r.neg_amp_uV], marker='o', markersize=4,
                    color='#b0b0b0' if grey else colors.get(method, CMP.TRUTH_COLOR), clip_on=False)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-CMP.EEG_ROW_UV, CMP.EEG_ROW_UV)
        ax.set_xlabel('Time (s)', fontsize=8)
        ax.set_ylabel(f'{channel} (µV)', fontsize=8)
        ax.set_title(f'{_labels([method])[0]}: the signal it detects on ({text}; the trough of each detection '
                     f'marked)', fontsize=8, loc='left')
        CMP._style(ax)
    return fig


# --- a run on a study ----------------------------------------------------------------------------------------------

def process_participant(path, sub_config, hypno_path, methods, overrides=None, decision_folder=None, epochs_folder=None,
                        tolerance_s=CMP.DEFAULT_TOLERANCE_S, channel=None, highpass=HIGHPASS_HZ, status=None,
                        progress=None):
    """Everything one participant gives: {file_id, participant (the loaded recording), dets ({method: flagged
    detections}), failed ({method: message}), references ({method: reference used}), summary, agreement, curves,
    channel (of the maps), notes}. A method that fails is recorded and the others go on; a recording that cannot be read
    raises. status(text) before each step, progress(done, total) over the methods."""
    overrides = overrides or {}
    if status:
        status('reading and resampling the recording…')
    p = load_participant(path, sub_config, hypno_path, highpass=highpass)
    rejected, dropped, epoch_s, decision_note = read_decision(decision_folder, epochs_folder, p['file_id'])
    channels = eeg_channels(p)
    channel = channel if channel in channels else default_channel(channels)
    minutes = kept_minutes(p['stages'], p['data'].shape[1] / p['sfreq'], rejected, epoch_s)
    dets, failed, references, summaries = {}, {}, {}, []
    for k, method in enumerate(methods):
        if status:
            status(f'{L.METHODS[method]["label"]} ({k + 1} / {len(methods)})…')
        try:
            det, reference = run_method(p, method, overrides.get(method))
            dets[method] = flag(det, rejected, dropped, epoch_s)
            references[method] = reference
            summaries.append(summary(p['file_id'], dets[method], method, reference, channels, minutes, dropped))
        except Exception as e:
            failed[method] = f'{type(e).__name__}: {e}'
        if progress:
            progress(k + 1, len(methods))
    if status:
        status('agreement, average waves, time-frequency maps…')
    table = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame(columns=SUMMARY_COLUMNS)
    notes = [p['reference_note'], decision_note]
    if p['sfreq'] != p['native_sfreq']:
        notes.append(f'resampled from {p["native_sfreq"]:g} to {p["sfreq"]:g} Hz')
    notes.append(f'high-pass {highpass:g} Hz' if highpass else 'no high-pass: the raw signal')
    return {'file_id': p['file_id'], 'participant': p, 'dets': dets, 'failed': failed, 'references': references,
            'summary': table, 'agreement': agreement(p['file_id'], dets, tolerance_s),
            'curves': curves(p, dets, rejected, epoch_s, channel), 'channel': channel, 'notes': notes}


def write_participant(run_dir, result):
    """A participant's detections (detections/<id>__<method>.tsv) and curves (curves/<id>.npz), the data before the
    report."""
    run_dir = Path(run_dir)
    (run_dir / 'detections').mkdir(parents=True, exist_ok=True)
    (run_dir / 'curves').mkdir(exist_ok=True)
    for method, det in result['dets'].items():
        det.to_csv(run_dir / 'detections' / f'{result["file_id"]}__{method}.tsv', sep='\t', index=False)
    np.savez(run_dir / 'curves' / f'{result["file_id"]}.npz', **result['curves'])


def read_run(run_dir):
    """A run as written: (settings, summary, agreement, {participant: {method: detections}}, {participant: curves})."""
    run_dir = Path(run_dir)
    settings = json.loads((run_dir / 'settings.json').read_text(encoding='utf-8'))
    # the names stay text: a participant named 117 (or 007) must still match its files and the menu
    names = {'participant': str, 'channel': str, 'stage': str}
    table = pd.read_csv(run_dir / 'summary.tsv', sep='\t', keep_default_na=False, na_values=[''], dtype=names)
    agree = pd.read_csv(run_dir / 'agreement.tsv', sep='\t', keep_default_na=False, na_values=[''], dtype=names)
    dets, arrays = {}, {}
    for path in sorted((run_dir / 'detections').glob('*__*.tsv')):
        participant, method = path.stem.rsplit('__', 1)
        dets.setdefault(participant, {})[method] = pd.read_csv(path, sep='\t', dtype=names)
    for path in sorted((run_dir / 'curves').glob('*.npz')):
        with np.load(path) as z:
            arrays[path.stem] = {k: z[k] for k in z.files}
    return settings, table, agree, dets, arrays


def run_figures(table, agree, dets, arrays, methods, channel, participant=None):
    """The figures of a run, for the participants pooled (`participant` None: what `table` / `agree` / `dets` /
    `arrays` hold, the excluded participants already left out) or one participant: [(key, title, figure)] in the order
    of FIGURE_ROWS (the key tells the page where a figure goes), a figure that cannot be drawn left out."""
    who = participant or 'the participants pooled'
    if participant:
        table = table[table['participant'] == participant]
        agree = agree[agree['participant'] == participant]
        dets = {participant: dets.get(participant, {})}
        arrays = {participant: arrays[participant]} if participant in arrays else {}
    methods = [m for m in methods if any(m in d for d in dets.values())]
    if not methods or table.empty:
        return []                                      # nothing was detected: no figure
    pooled = {m: pd.concat([d[m] for d in dets.values() if m in d], ignore_index=True) for m in methods}
    found = {}
    arrays_list = list(arrays.values())
    if arrays_list:
        found['wave'] = (f'Average detected wave on {channel} ({who})', plot_mean_waves(arrays_list, methods, channel))
    topo = plot_density_topographies(table, f'Density per channel over the stages searched ({who})')
    if topo is not None:
        found['topographies'] = (f'Density per channel ({who})', topo)
    tf = plot_tf_maps(arrays_list, methods, channel) if arrays_list else None
    if tf is not None:
        found['tf'] = (f'Power around the troughs on {channel} ({who})', tf)
    if len(methods) > 1 and not agree.empty:
        found['agreement'] = (f'Agreement between methods ({who})',
                              plot_agreement(pooled_agreement(agree), f'Agreement ({who})'))
    found['density'] = (f'Density per stage ({who})', plot_densities(table, f'Density per stage ({who})'))
    found['measures'] = (f'Measures of the detected waves ({who})', plot_distributions(pooled, f'Measures ({who})'))
    return [(key, *found[key]) for row in FIGURE_ROWS for key in row if key in found]
