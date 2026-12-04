"""Slow-wave detectors and selection rules, for the slow-wave lab page (lab_slowwave_detectors_voila) and the future
chain tool.

A method = a re-reference + a detector (finds candidate waves) + a selection rule (keeps some). The catalogue METHODS
names each method with its source and its philosophy (the recap table of tools/example_slowwave_scripts):
1 = absolute threshold, 2 = relative threshold, 3 = exhaustive inventory, 3 + 2 = inventory then relative selection.

Detectors (each returns one table with the columns COLUMNS, measured on the signal it detected on, after its filter):
- yasa: yasa.sw_detect with a preset (YASA defaults, Carrier 2011, Massimini 2004, the two scripts of Thomas);
- inventory: Claudia's 2_allw_detect.py (from Arthur's 05_01, Riedner-type), per 30 s epoch as the script or on the
  continuous signal;
- andrillon: Andrillon et al. 2021 (algorithm of G. Bernardi): Chebyshev 1-10 Hz, every wave, their exclusions;
- muehlroth: Muehlroth et al. 2019: Butterworth 0.2-4 Hz, cycles of 0.5-1 Hz in NREM, their artefact rejection.

The amplitudes of a wave are the true extremes of its two half-waves. The inventory also keeps the values its script
used (peaks found on a smoothed derivative: the *_deriv columns), which the selection rules do not use.
"""
import copy
import re

import mne
import numpy as np
import pandas as pd
import yasa
from scipy import signal, stats

EPOCH_S = 30
STAGE_CODES = {'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'R': 4}
CODE_STAGES = {v: k for k, v in STAGE_CODES.items()}
REFERENCES = ('contralateral mastoid', 'linked mastoids', 'average', 'as recorded')
SCOPES = ('channel_stage', 'channel')
ALL_STAGES = tuple(STAGE_CODES)

# the three slopes, in uV/s: slope_down = the descent from the down-going zero crossing to the trough (Riedner 2007,
# first segment); slope_up_zc = the rise from the trough to the mid zero crossing (Riedner 2007, second segment; YASA's
# Slope); slope_up = from the trough to the positive peak (PTP / time)
COLUMNS = ['method', 'reference', 'channel', 'stage', 'n_epoch', 'start_s', 'neg_peak_s', 'mid_crossing_s',
           'pos_peak_s', 'end_s', 'neg_amp_uV', 'pos_amp_uV', 'ptp_uV', 'neg_dur_s', 'period_s', 'slope_down',
           'slope_up_zc', 'slope_up']

# --- re-referencing ------------------------------------------------------------------------------------------------


def electrode_side(name):
    """'left' (odd number), 'right' (even number), 'midline' (ends with z) or None, from the 10-20 name."""
    m = re.search(r'(\d+)$', name)
    if m:
        return 'left' if int(m.group(1)) % 2 else 'right'
    if name.lower().endswith('z'):
        return 'midline'
    return None


def rereference(data, ch_names, reference, mastoids, recording_reference='ideal'):
    """The EEG channels (every channel but the two mastoids) in `reference` (one of REFERENCES): (data, names).
    - contralateral mastoid: a left electrode minus the right mastoid, a right one minus the left, a midline one minus
      the mean of both;
    - linked mastoids: minus the mean of the two mastoids;
    - average: minus the mean of every recorded channel (mastoids included).
    A mastoid absent from the recording because it IS the recording reference counts as 0 (its potential against
    itself); any other absent mastoid is an error."""
    left, right = mastoids
    index = {c: i for i, c in enumerate(ch_names)}
    n = data.shape[1]

    def mastoid(name):
        if name in index:
            return data[index[name]]
        if name == recording_reference:
            return np.zeros(n)
        raise ValueError(f'mastoid {name} is not in the recording: the {reference} reference cannot be built')

    if reference not in REFERENCES:
        raise ValueError(f'unknown reference {reference!r}')
    eeg = [c for c in ch_names if c not in mastoids]
    out = np.empty((len(eeg), n))
    average = data.mean(axis=0) if reference == 'average' else None
    for i, c in enumerate(eeg):
        x = data[index[c]]
        if reference == 'as recorded':
            out[i] = x
        elif reference == 'average':
            out[i] = x - average
        elif reference == 'linked mastoids' or electrode_side(c) not in ('left', 'right'):
            out[i] = x - (mastoid(left) + mastoid(right)) / 2
        elif electrode_side(c) == 'left':
            out[i] = x - mastoid(right)
        else:
            out[i] = x - mastoid(left)
    return out, eeg


def stage_codes(stages, n, sfreq):
    """The stage code of each sample (STAGE_CODES, -1 when unknown) from the 30 s hypnogram, or None without one."""
    if stages is None:
        return None
    per_epoch = np.array([STAGE_CODES.get(s, -1) for s in stages] or [-1])
    epoch_of_sample = np.minimum((np.arange(n) / sfreq // EPOCH_S).astype(int), len(per_epoch) - 1)
    return per_epoch[epoch_of_sample]


def _included(codes, include):
    """Boolean mask of the samples whose stage is in `include` (every sample without a hypnogram or an include)."""
    if codes is None or include is None:
        return None
    return np.isin(codes, [STAGE_CODES[s] for s in include])


# --- shared pieces -------------------------------------------------------------------------------------------------

def _zero_crossings(x):
    """Down-going (first sample <= 0 after a positive one) and up-going zero crossings."""
    above = x > 0
    down = np.flatnonzero(above[:-1] & ~above[1:]) + 1
    up = np.flatnonzero(~above[:-1] & above[1:]) + 1
    return down, up


def _cycles(x):
    """(start, mid, end) of every wave: a down-going zero crossing, the next up-going one, the next down-going one."""
    down, up = _zero_crossings(x)
    out = []
    for a, b in zip(down[:-1], down[1:]):
        j = np.searchsorted(up, a, side='right')
        if j < len(up) and up[j] < b:
            out.append((int(a), int(up[j]), int(b)))
    return out


def _wave_row(x, fs, start, mid, end, offset_s=0.0):
    """The measures of one wave on the signal it was detected on: the true extremes of its two half-waves, times in s
    (offset_s = where x starts in the recording), slopes in uV/s (start -> negative peak, negative peak -> mid
    crossing, negative -> positive peak)."""
    neg = start + int(np.argmin(x[start:mid]))
    pos = mid + int(np.argmax(x[mid:end]))
    neg_amp, pos_amp = -float(x[neg]), float(x[pos])
    return {'start_s': offset_s + start / fs, 'neg_peak_s': offset_s + neg / fs, 'mid_crossing_s': offset_s + mid / fs,
            'pos_peak_s': offset_s + pos / fs, 'end_s': offset_s + end / fs, 'neg_amp_uV': neg_amp,
            'pos_amp_uV': pos_amp, 'ptp_uV': neg_amp + pos_amp, 'neg_dur_s': (mid - start) / fs,
            'period_s': (end - start) / fs, 'slope_down': neg_amp / max(neg - start, 1) * fs,
            'slope_up_zc': neg_amp / max(mid - neg, 1) * fs, 'slope_up': (neg_amp + pos_amp) / max(pos - neg, 1) * fs}


def _table(rows, extra_columns=()):
    """The detections as a table: COLUMNS first (method / reference filled by run_method), then the extra ones."""
    columns = COLUMNS + [c for c in extra_columns if c not in COLUMNS]
    df = pd.DataFrame(rows, columns=columns)
    return df


def _stage_of(codes, t_s, sfreq):
    if codes is None:
        return ''
    i = min(int(round(t_s * sfreq)), len(codes) - 1)
    return CODE_STAGES.get(int(codes[i]), '')


# --- detector: YASA ------------------------------------------------------------------------------------------------

YASA_PRESETS = {
    'yasa_default': dict(freq_sw=(0.3, 1.5), dur_neg=(0.3, 1.5), dur_pos=(0.1, 1), amp_neg=(40, 200),
                         amp_pos=(10, 150), amp_ptp=(75, 350)),
    'carrier2011': dict(freq_sw=(0.3, 4), dur_neg=(0.125, 1.5), dur_pos=(0.1, 1), amp_neg=(40, 200),
                        amp_pos=(10, 150), amp_ptp=(75, 350)),
    'massimini2004': dict(freq_sw=(0.3, 4), dur_neg=(0.3, 1), dur_pos=(0.1, 1), amp_neg=(80, 200),
                          amp_pos=(10, 150), amp_ptp=(140, 350)),
    'thomas_carl': dict(freq_sw=(0.5, 4), dur_neg=(0.3, 1.5), dur_pos=(0.1, 1.0), amp_neg=(40, 200),
                        amp_pos=(10, 150), amp_ptp=(75, 350)),
    'thomas_noemie': dict(freq_sw=(0.5, 4), dur_neg=(0.125, 1), dur_pos=(0.125, 1), amp_neg=(40, 200),
                          amp_pos=(10, 150), amp_ptp=(75, 350)),
}


def detect_yasa(data, ch_names, sfreq, stages=None, include=('N2', 'N3'), preset='yasa_default', progress=None,
                **overrides):
    """yasa.sw_detect channel by channel (a channel YASA finds no wave on, or skips for its amplitude, gives no row)."""
    settings = dict(YASA_PRESETS[preset], **overrides)
    n = data.shape[1]
    codes = stage_codes(stages, n, sfreq)
    include_codes = tuple(STAGE_CODES[s] for s in include) if include else tuple(STAGE_CODES.values())
    rows = []
    for i, ch in enumerate(ch_names):
        if codes is not None and not np.isin(codes, include_codes).any():
            break
        sw = yasa.sw_detect(data[i], sfreq, hypno=codes, include=include_codes, coupling=False,
                            remove_outliers=False, verbose='ERROR', **settings)
        if sw is not None:
            for r in sw.summary().itertuples():
                neg_amp, pos_amp = -float(r.ValNegPeak), float(r.ValPosPeak)
                rows.append({'channel': ch, 'stage': CODE_STAGES.get(int(r.Stage), '') if codes is not None else '',
                             'n_epoch': int(r.NegPeak // EPOCH_S), 'start_s': r.Start, 'neg_peak_s': r.NegPeak,
                             'mid_crossing_s': r.MidCrossing, 'pos_peak_s': r.PosPeak, 'end_s': r.End,
                             'neg_amp_uV': neg_amp, 'pos_amp_uV': pos_amp, 'ptp_uV': float(r.PTP),
                             'neg_dur_s': r.MidCrossing - r.Start, 'period_s': r.End - r.Start,
                             'slope_down': neg_amp / max(r.NegPeak - r.Start, 1 / sfreq),
                             'slope_up_zc': neg_amp / max(r.MidCrossing - r.NegPeak, 1 / sfreq),
                             'slope_up': float(r.PTP) / max(r.PosPeak - r.NegPeak, 1 / sfreq)})
        if progress:
            progress(i + 1, len(ch_names))
    return _table(rows)


# --- detector: inventory (Claudia's 2_allw_detect.py) ------------------------------------------------------------

INVENTORY_SFREQ = 100          # the script down-samples to 100 Hz
INVENTORY_DERIV_UV = 0.1       # smoothed-derivative threshold (uV per sample) that marks peaks and troughs
INVENTORY_SMOOTH = 5           # running mean of the derivative, in samples
INVENTORY_EXTRA = ['crosses_epoch_boundary', 'neg_peak_deriv_s', 'neg_amp_deriv_uV', 'pos_amp_deriv_uV',
                   'ptp_deriv_uV', 'n_negpeaks', 'max_down_slope', 'max_up_slope']


def inventory_segment(x, fs=INVENTORY_SFREQ, offset_s=0.0):
    """Claudia's 2_allw_detect.py loop on one filtered segment at 100 Hz: every wave from a down-going zero crossing to
    the next one, troughs / peaks where the 5-sample smoothed derivative crosses 0.1 uV/sample. A wave without a trough
    is skipped, as in the script. The script's values are kept in the *_deriv / max_*_slope columns."""
    zero = (x > 0).astype(int)
    pos_cross = list(np.where(np.diff(zero) > 0)[0] + 1)
    neg_cross = list(np.where(np.diff(zero) < 0)[0] + 1)
    der = np.convolve(np.diff(x), np.ones(INVENTORY_SMOOTH) / INVENTORY_SMOOTH, mode='valid')
    difference = np.diff((der > INVENTORY_DERIV_UV).astype(int))
    peaks = np.where(difference == -1)[0] + 1
    troughs = np.where(difference == 1)[0] + 1
    peaks = peaks[x[peaks] > 0]
    troughs = troughs[x[troughs] < 0]
    rows = []
    if len(neg_cross) < 2 or len(pos_cross) < 1:
        return rows
    if pos_cross[0] < neg_cross[0]:
        pos_cross = pos_cross[1:]
    for w in range(len(neg_cross) - 1):
        wavest, wavend = neg_cross[w], neg_cross[w + 1]
        if wavest >= der.shape[0] or w >= len(pos_cross):
            continue
        poszx = pos_cross[w]
        if not wavest < poszx < wavend:         # not in the script: the crossings always alternate, kept as a guard
            continue
        negpeaks = troughs[(troughs > wavest) & (troughs < wavend)]
        if len(negpeaks) == 0:
            continue
        pospeaks = peaks[(peaks > wavest) & (peaks <= wavend)]
        if len(pospeaks) == 0:
            pospeaks = np.array([wavend])
        b = float(np.min(x[negpeaks]))
        bx = int(negpeaks[np.argmin(x[negpeaks])])
        c = float(np.max(x[pospeaks]))
        row = _wave_row(x, fs, wavest, poszx, wavend, offset_s)
        row.update({'neg_peak_deriv_s': offset_s + bx / fs, 'neg_amp_deriv_uV': abs(b), 'pos_amp_deriv_uV': c,
                    'ptp_deriv_uV': c - b, 'n_negpeaks': len(negpeaks),
                    'max_down_slope': abs(float(np.min(der[wavest:poszx]))) * fs,
                    'max_up_slope': float(np.max(der[wavest:poszx])) * fs})
        rows.append(row)
    return rows


INVENTORY_BAND = (0.5, 4.0)


def detect_inventory(data, ch_names, sfreq, stages=None, include=None, band=INVENTORY_BAND, mode='continuous',
                     progress=None):
    """Claudia's inventory. mode 'epoch' = the script: each 30 s epoch filtered (MNE FIR, edge padding, as
    Epochs.filter) and resampled to 100 Hz on its own, a wave crossing an epoch boundary is lost. mode 'continuous' =
    the whole signal filtered and resampled once, the stage of a wave = the stage under its negative peak, a wave
    crossing a boundary kept and flagged."""
    n = data.shape[1]
    codes = stage_codes(stages, n, sfreq)
    rows = []
    for i, ch in enumerate(ch_names):
        if mode == 'epoch':
            if stages is None:
                raise ValueError('the per-epoch inventory needs a hypnogram')
            ep_len = int(round(EPOCH_S * sfreq))
            n_ep = min(len(stages), n // ep_len)
            keep = [k for k in range(n_ep) if include is None or stages[k] in include]
            if keep:
                segments = data[i, :n_ep * ep_len].reshape(n_ep, ep_len)[keep]
                filtered = mne.filter.filter_data(segments, sfreq, band[0], band[1], l_trans_bandwidth='auto',
                                                  h_trans_bandwidth='auto', filter_length='auto', phase='zero',
                                                  pad='edge', verbose='error')
                resampled = mne.filter.resample(filtered, up=INVENTORY_SFREQ, down=sfreq, npad='auto',
                                                window='auto', pad='edge', method='fft', verbose='error')
                for k, segment in zip(keep, resampled):
                    for row in inventory_segment(segment, INVENTORY_SFREQ, k * EPOCH_S):
                        row.update(channel=ch, stage=stages[k], n_epoch=k, crosses_epoch_boundary=False)
                        rows.append(row)
        else:
            filtered = mne.filter.filter_data(data[i], sfreq, band[0], band[1], l_trans_bandwidth='auto',
                                              h_trans_bandwidth='auto', filter_length='auto', phase='zero',
                                              verbose='error')
            resampled = mne.filter.resample(filtered, up=INVENTORY_SFREQ, down=sfreq, npad='auto', verbose='error')
            for row in inventory_segment(resampled, INVENTORY_SFREQ, 0.0):
                stage = _stage_of(codes, row['neg_peak_s'], sfreq)
                if include is not None and codes is not None and stage not in include:
                    continue
                row.update(channel=ch, stage=stage, n_epoch=int(row['neg_peak_s'] // EPOCH_S),
                           crosses_epoch_boundary=int(row['start_s'] // EPOCH_S) != int((row['end_s'] - 1e-9)
                                                                                         // EPOCH_S))
                rows.append(row)
        if progress:
            progress(i + 1, len(ch_names))
    return _table(rows, INVENTORY_EXTRA)


# --- detector: Andrillon et al. 2021 -----------------------------------------------------------------------------

ANDRILLON = dict(sfreq=128, pass_hz=(1.0, 10.0), stop_hz=(0.1, 15.0), pass_ripple_db=3.0, stop_atten_db=25.0,
                 max_pos_uV=75.0, big_uV=150.0, big_margin_s=1.0, min_period_s=0.143)


def detect_andrillon(data, ch_names, sfreq, stages=None, include=None, progress=None, **overrides):
    """Andrillon et al. 2021, Methods -> Detection of slow waves: down-sampled to 128 Hz, type-2 Chebyshev band-pass
    (< 3 dB in 1-10 Hz, >= 25 dB below 0.1 and above 15 Hz) applied forward and backward (the paper gives the filter,
    not the direction), every wave from a zero crossing before its negative peak to the one after its positive peak.
    Excluded: a positive peak > 75 uV (blinks), a wave within 1 s of a sample > 150 uV (on the signal before the
    band-pass: the paper does not say which), a wave shorter than 143 ms (> 7 Hz)."""
    s = dict(ANDRILLON, **overrides)
    fs = s['sfreq']
    x_all = data if fs == sfreq else mne.filter.resample(data, up=fs, down=sfreq, npad='auto', verbose='error')
    order, wn = signal.cheb2ord(s['pass_hz'], s['stop_hz'], s['pass_ripple_db'], s['stop_atten_db'], fs=fs)
    sos = signal.cheby2(order, s['stop_atten_db'], wn, btype='bandpass', output='sos', fs=fs)
    codes = stage_codes(stages, x_all.shape[1], fs)
    margin = int(round(s['big_margin_s'] * fs))
    rows = []
    for i, ch in enumerate(ch_names):
        x = x_all[i]
        y = signal.sosfiltfilt(sos, x)
        big = np.concatenate([[0], np.cumsum(np.abs(x) > s['big_uV'])])     # count of big samples up to each index
        for start, mid, end in _cycles(y):
            row = _wave_row(y, fs, start, mid, end)
            if row['pos_amp_uV'] > s['max_pos_uV'] or row['period_s'] < s['min_period_s']:
                continue
            a, b = max(start - margin, 0), min(end + margin, len(x))
            if big[b] - big[a] > 0:
                continue
            stage = _stage_of(codes, row['neg_peak_s'], fs)
            if include is not None and codes is not None and stage not in include:
                continue
            row.update(channel=ch, stage=stage, n_epoch=int(row['neg_peak_s'] // EPOCH_S))
            rows.append(row)
        if progress:
            progress(i + 1, len(ch_names))
    return _table(rows)


# --- detector: Muehlroth et al. 2019 ------------------------------------------------------------------------------

MUEHLROTH = dict(band=(0.2, 4.0), order=6, freq=(0.5, 1.0), artefact_range_uV=500.0, artefact_z=5.0,
                 artefact_segment_s=1.0)


def muehlroth_artefacts(data, sfreq, range_uV=500.0, z=5.0, segment_s=1.0):
    """Muehlroth 2019's artefact segments, as a boolean mask of the samples: 1 s segments whose amplitude range exceeds
    500 uV, or whose mean absolute sample-to-sample difference is more than 5 SD above its channel's mean, on any
    channel."""
    n = data.shape[1]
    seg = int(round(segment_s * sfreq))
    n_seg = n // seg
    bad = np.zeros(n, dtype=bool)
    if n_seg == 0:
        return bad
    blocks = data[:, :n_seg * seg].reshape(data.shape[0], n_seg, seg)
    too_wide = np.ptp(blocks, axis=2) > range_uV
    mean_diff = np.mean(np.abs(np.diff(blocks, axis=2)), axis=2)
    sd = mean_diff.std(axis=1, keepdims=True)
    zscore = np.divide(mean_diff - mean_diff.mean(axis=1, keepdims=True), sd, out=np.zeros_like(mean_diff),
                       where=sd > 0)
    bad_segments = (too_wide | (zscore > z)).any(axis=0)
    bad[:n_seg * seg] = np.repeat(bad_segments, seg)
    return bad


def detect_muehlroth(data, ch_names, sfreq, stages=None, include=('N2', 'N3'), artefacts=True, progress=None,
                     artefact_mask=None, **overrides):
    """Muehlroth et al. 2019, Methods -> Slow oscillation detection: Butterworth band-pass 0.2-4 Hz forward and
    backward (order 6 as FieldTrip passes it to butter, a band-pass of 12 poles), the signal cut into half-waves at the
    zero crossings, a negative half-wave + the next positive one = a putative SO when its frequency is 0.5-1 Hz
    (1-2 s), the whole wave inside the included stages (NREM) and outside the artefact segments. The 1.25 x mean
    selection is the rule 'muehlroth'. `artefact_mask`: the artefact segments computed beforehand on every channel (the
    real mode runs a channel at a time; a segment is an artefact when any channel has one, see muehlroth_artefacts)."""
    s = dict(MUEHLROTH, **overrides)
    n = data.shape[1]
    sos = signal.butter(s['order'], s['band'], btype='bandpass', output='sos', fs=sfreq)
    codes = stage_codes(stages, n, sfreq)
    ok = np.ones(n, dtype=bool)
    stage_mask = _included(codes, include)
    if stage_mask is not None:
        ok &= stage_mask
    if artefacts and artefact_mask is not None:
        ok &= ~np.asarray(artefact_mask, dtype=bool)
    elif artefacts:
        ok &= ~muehlroth_artefacts(data, sfreq, s['artefact_range_uV'], s['artefact_z'], s['artefact_segment_s'])
    bad_count = np.concatenate([[0], np.cumsum(~ok)])
    shortest, longest = 1 / s['freq'][1], 1 / s['freq'][0]
    rows = []
    for i, ch in enumerate(ch_names):
        y = signal.sosfiltfilt(sos, data[i])
        for start, mid, end in _cycles(y):
            period = (end - start) / sfreq
            if not shortest <= period <= longest or bad_count[end] - bad_count[start] > 0:
                continue
            row = _wave_row(y, sfreq, start, mid, end)
            row.update(channel=ch, stage=_stage_of(codes, row['neg_peak_s'], sfreq),
                       n_epoch=int(row['neg_peak_s'] // EPOCH_S))
            rows.append(row)
        if progress:
            progress(i + 1, len(ch_names))
    return _table(rows)


DETECTORS = {'yasa': detect_yasa, 'inventory': detect_inventory, 'andrillon': detect_andrillon,
             'muehlroth': detect_muehlroth}


# --- selection rules -----------------------------------------------------------------------------------------------

MORPHOLOGY = dict(neg_dur_s=(0.25, 1.0), period_s=(0.5, 2.0), neg_amp_uV=(10.0, 200.0), pos_amp_uV=(10.0, 150.0))


def _group_keys(scope):
    if scope not in SCOPES:
        raise ValueError(f'unknown scope {scope!r}')
    return ['channel', 'stage'] if scope == 'channel_stage' else ['channel']


def rule_morphology(df, neg_dur_s=MORPHOLOGY['neg_dur_s'], period_s=MORPHOLOGY['period_s'],
                    neg_amp_uV=MORPHOLOGY['neg_amp_uV'], pos_amp_uV=MORPHOLOGY['pos_amp_uV'], **_):
    """Claudia's 3_sw_select.py: negative half-wave 0.25-1 s, period 0.5-2 s, |negative peak| 10-200 uV, positive peak
    10-150 uV (bounds included; each bound can be changed)."""
    keep = np.ones(len(df), dtype=bool)
    bounds = {'neg_dur_s': neg_dur_s, 'period_s': period_s, 'neg_amp_uV': neg_amp_uV, 'pos_amp_uV': pos_amp_uV}
    for column, (low, high) in bounds.items():
        keep &= (df[column] >= low).to_numpy() & (df[column] <= high).to_numpy()
    return df[keep].copy()


def _morphology_bounds(settings):
    """The morphology bounds among a rule's settings."""
    return {key: settings[key] for key in MORPHOLOGY if key in settings}


def rule_ptp75(df, ptp_min_uV=75.0, **settings):
    """morphology + PTP >= 75 uV (Claudia's ptp_ge_75, Carrier's PTP criterion alone)."""
    out = rule_morphology(df, **_morphology_bounds(settings))
    return out[out['ptp_uV'] >= ptp_min_uV]


def _above_group_threshold(df, threshold_of, scope):
    """The waves whose PTP is above a threshold computed per group (channel x stage or channel)."""
    if df.empty:
        return df.assign(threshold_uV=pd.Series(dtype=float))
    thresholds = df.groupby(_group_keys(scope))['ptp_uV'].transform(threshold_of)
    out = df.assign(threshold_uV=thresholds)
    return out[out['ptp_uV'] > out['threshold_uV']]


def rule_top(df, top_pct=10.0, scope='channel_stage', **settings):
    """morphology + PTP in the top `top_pct` % of its group (Claudia's p_90 at 10 %, p_80 at 20 %)."""
    base = rule_morphology(df, **_morphology_bounds(settings))
    return _above_group_threshold(base, lambda v: np.percentile(v, 100 - top_pct), scope)


def rule_top_all(df, top_pct=10.0, scope='channel', **_):
    """PTP in the top `top_pct` % of its group, no morphology (Andrillon's rule, after its detector's exclusions)."""
    return _above_group_threshold(df.copy(), lambda v: np.percentile(v, 100 - top_pct), scope)


def rule_mean125(df, factor=1.25, scope='channel_stage', **settings):
    """morphology + PTP above 1.25 x the mean PTP of its group (Claudia's 'adjusted', Muehlroth's factor on the PTP
    alone)."""
    return _above_group_threshold(rule_morphology(df, **_morphology_bounds(settings)),
                                  lambda v: factor * np.mean(v), scope)


EXGAUSS = dict(ptp_cap_uV=150.0, ptp_cap_n3_uV=250.0, neg_dur_s=(0.25, 1.0), factor=2.0, n3_cap_uV=75.0)


def exgauss_threshold(ptp, stage, factor=EXGAUSS['factor'], n3_cap_uV=EXGAUSS['n3_cap_uV']):
    """Arthur's 05_02 threshold for one group: 2 x the mode of an ex-Gaussian fitted on the PTP (mode read on a
    0.1 uV grid), capped at 75 uV in N3. NaN when the group is too small to fit (< 3 waves)."""
    ptp = np.asarray(ptp, dtype=float)
    if len(ptp) < 3:
        return np.nan
    k, loc, scale = stats.exponnorm.fit(ptp)
    grid = np.arange(0, ptp.max(), 0.1)
    threshold = factor * grid[np.argmax(stats.exponnorm.pdf(grid, k, loc, scale))]
    return min(threshold, n3_cap_uV) if stage == 'N3' else threshold


def rule_exgauss(df, scope='channel_stage', ptp_cap_uV=EXGAUSS['ptp_cap_uV'], ptp_cap_n3_uV=EXGAUSS['ptp_cap_n3_uV'],
                 neg_dur_s=EXGAUSS['neg_dur_s'], factor=EXGAUSS['factor'], n3_cap_uV=EXGAUSS['n3_cap_uV'], **_):
    """Arthur's 05_02_SW_density.py: PTP < 150 uV (N3: 250), negative half-wave strictly between 0.25 and 1 s, then
    PTP above 2 x the mode of an ex-Gaussian fitted per group (N3: capped at 75 uV)."""
    caps = np.where(df['stage'] == 'N3', ptp_cap_n3_uV, ptp_cap_uV)
    base = df[(df['ptp_uV'] < caps) & (df['neg_dur_s'] > neg_dur_s[0]) & (df['neg_dur_s'] < neg_dur_s[1])].copy()
    if base.empty:
        return base.assign(threshold_uV=pd.Series(dtype=float))
    keys = _group_keys(scope)
    thresholds = {}
    for key, group in base.groupby(keys):
        stage = group['stage'].iloc[0] if scope == 'channel_stage' else ''
        thresholds[key if isinstance(key, tuple) else (key,)] = exgauss_threshold(group['ptp_uV'], stage, factor,
                                                                                  n3_cap_uV)
    base['threshold_uV'] = [thresholds[tuple(row)] for row in base[keys].itertuples(index=False)]
    return base[base['ptp_uV'] > base['threshold_uV']]


def rule_muehlroth(df, scope='channel', factor=1.25, **_):
    """Muehlroth 2019: trough deeper than 1.25 x the mean trough AND PTP above 1.25 x the mean PTP of all putative SOs
    of the group (per participant and channel in the paper)."""
    if df.empty:
        return df.assign(threshold_uV=pd.Series(dtype=float))
    keys = _group_keys(scope)
    neg_thr = df.groupby(keys)['neg_amp_uV'].transform(lambda v: factor * np.mean(v))
    ptp_thr = df.groupby(keys)['ptp_uV'].transform(lambda v: factor * np.mean(v))
    out = df.assign(threshold_uV=ptp_thr, trough_threshold_uV=neg_thr)
    return out[(out['neg_amp_uV'] > out['trough_threshold_uV']) & (out['ptp_uV'] > out['threshold_uV'])]


RULES = {
    'none': lambda df, **_: df.copy(),
    'morphology': rule_morphology,
    'ptp75': rule_ptp75,
    'top': rule_top,
    'top_all': rule_top_all,
    'mean125': rule_mean125,
    'exgauss': rule_exgauss,
    'muehlroth': rule_muehlroth,
}

# --- the values a user can change (thresholds and bands): (key, label, unit). A value is a number or a (min, max) pair;
# its default is the paper's (a detector's preset or constants, a rule's arguments)
_MORPHOLOGY_VALUES = [('neg_dur_s', 'negative half-wave', 's'), ('period_s', 'period', 's'),
                      ('neg_amp_uV', 'negative peak (absolute)', 'µV'), ('pos_amp_uV', 'positive peak', 'µV')]
DETECTOR_VALUES = {
    'yasa': [('freq_sw', 'band', 'Hz'), ('dur_neg', 'negative half-wave', 's'), ('dur_pos', 'positive half-wave', 's'),
             ('amp_neg', 'negative peak (absolute)', 'µV'), ('amp_pos', 'positive peak', 'µV'), ('amp_ptp', 'PTP', 'µV')],
    'inventory': [('band', 'band', 'Hz')],
    'andrillon': [('pass_hz', 'pass band', 'Hz'), ('max_pos_uV', 'excluded: positive peak above', 'µV'),
                  ('big_uV', 'excluded: a sample above', 'µV'), ('big_margin_s', '... within', 's'),
                  ('min_period_s', 'excluded: shorter than', 's')],
    'muehlroth': [('band', 'band', 'Hz'), ('freq', 'frequency of a cycle', 'Hz'),
                  ('artefact_range_uV', 'artefact: range above', 'µV'), ('artefact_z', 'artefact: z-score above', '')],
}
RULE_VALUES = {
    'none': [], 'morphology': _MORPHOLOGY_VALUES,
    'ptp75': _MORPHOLOGY_VALUES + [('ptp_min_uV', 'PTP at least', 'µV')],
    'top': _MORPHOLOGY_VALUES + [('top_pct', 'PTP in the top', '%')],
    'top_all': [('top_pct', 'PTP in the top', '%')],
    'mean125': _MORPHOLOGY_VALUES + [('factor', 'PTP above this x the mean', '')],
    'exgauss': [('ptp_cap_uV', 'PTP below', 'µV'), ('ptp_cap_n3_uV', 'PTP below, in N3', 'µV'),
                ('neg_dur_s', 'negative half-wave', 's'), ('factor', 'threshold = this x the mode', ''),
                ('n3_cap_uV', 'threshold at most, in N3', 'µV')],
    'muehlroth': [('factor', 'trough and PTP above this x the mean', '')],
}
_RULE_DEFAULTS = {'morphology': MORPHOLOGY, 'ptp75': dict(MORPHOLOGY, ptp_min_uV=75.0),
                  'top': dict(MORPHOLOGY, top_pct=10.0), 'top_all': {'top_pct': 10.0},
                  'mean125': dict(MORPHOLOGY, factor=1.25), 'exgauss': EXGAUSS, 'muehlroth': {'factor': 1.25}}


# --- the catalogue ---------------------------------------------------------------------------------------------------

def _method(label, short, philosophy, detector, rule, reference, include, source, settings=None,
            scope='channel_stage'):
    return {'label': label, 'short': short, 'philosophy': philosophy, 'detector': detector,
            'settings': settings or {}, 'rule': rule, 'rule_settings': {}, 'scope': scope, 'reference': reference,
            'include': include, 'source': source}


METHODS = {
    'yasa_default': _method('YASA (defaults)', 'YASA defaults',
                            '1', 'yasa', 'none', 'contralateral mastoid', ('N2', 'N3'),
                            'yasa.sw_detect 0.8 defaults (after Massimini 2004, Carrier 2011)',
                            {'preset': 'yasa_default'}),
    'carrier2011': _method('YASA (Carrier 2011)', 'YASA Carrier',
                           '1', 'yasa', 'none', 'contralateral mastoid', ('N2', 'N3'),
                           'Carrier et al. 2011 thresholds through yasa.sw_detect', {'preset': 'carrier2011'}),
    'massimini2004': _method('YASA (Massimini 2004)', 'YASA Massimini',
                             '1', 'yasa', 'none', 'contralateral mastoid', ('N2', 'N3'),
                             'Massimini et al. 2004 thresholds through yasa.sw_detect (band from 0.3 Hz)',
                             {'preset': 'massimini2004'}),
    'thomas_carl': _method('YASA (Thomas, Carl)', 'YASA Carl',
                           '1', 'yasa', 'none', 'contralateral mastoid', ('N2', 'N3'),
                           'Thomas4Carl_extract_features (detect_slow_waves)', {'preset': 'thomas_carl'}),
    'thomas_noemie': _method('YASA (Thomas, Noemie)', 'YASA Noemie',
                             '1', 'yasa', 'none', 'contralateral mastoid', ('N1', 'N2', 'N3', 'R'),
                             'Thomas4Noemie_EDF_extract_features (yasa.sw_detect call)', {'preset': 'thomas_noemie'}),
    'inventory_all': _method('Inventory, all waves', 'Inventory',
                             'none', 'inventory', 'none', 'contralateral mastoid', ALL_STAGES,
                             "Claudia's 2_allw_detect.py (Riedner type), continuous"),
    'inventory_morphology': _method('Inventory + morphology', 'Inv. morphology',
                                    'none', 'inventory', 'morphology', 'contralateral mastoid', ALL_STAGES,
                                    "Claudia's 3_sw_select.py, continuous"),
    'inventory_morphology_epoch': _method('Inventory per 30 s epoch + morphology', 'Inv. epoch morph.',
                                          'none', 'inventory', 'morphology', 'contralateral mastoid', ALL_STAGES,
                                          "Claudia's 2_allw_detect.py + 3_sw_select.py as written (per epoch)",
                                          {'mode': 'epoch'}),
    'inventory_ptp75': _method('Inventory + PTP >= 75 uV', 'Inv. PTP ≥ 75',
                               '1', 'inventory', 'ptp75', 'contralateral mastoid', ALL_STAGES,
                               "Claudia's 3_ / 3b_ (ptp_ge_75)"),
    'inventory_top': _method('Inventory + top X %', 'Inv. top X %',
                             '2', 'inventory', 'top', 'contralateral mastoid', ALL_STAGES,
                             "Claudia's 3b_ (p_90 at 10 %, p_80 at 20 %), per channel x stage"),
    'inventory_mean125': _method('Inventory + 1.25 x mean PTP', 'Inv. 1.25 × mean',
                                 '2', 'inventory', 'mean125', 'contralateral mastoid', ALL_STAGES,
                                 "Claudia's 3b_ (adjusted), per channel x stage"),
    'arthur_exgauss': _method('Arthur: inventory 0.5-8 Hz per epoch + ex-Gaussian', 'Arthur ex-Gaussian',
                              '2', 'inventory', 'exgauss', 'contralateral mastoid', ALL_STAGES,
                              "Arthur's 05_01 (0.5-8 Hz, per epoch) + 05_02 (ex-Gaussian threshold)",
                              {'mode': 'epoch', 'band': (0.5, 8.0)}),
    'andrillon2021': _method('Andrillon 2021', 'Andrillon 2021',
                             '2', 'andrillon', 'top_all', 'linked mastoids', ALL_STAGES,
                             'Andrillon et al. 2021 (Bernardi algorithm): exclusions + top 10 % PTP per channel',
                             scope='channel'),
    'muehlroth2019': _method('Muehlroth 2019', 'Muehlroth 2019',
                             '2', 'muehlroth', 'muehlroth', 'linked mastoids', ('N2', 'N3'),
                             'Muehlroth et al. 2019: 0.5-1 Hz cycles in NREM, 1.25 x mean trough and PTP',
                             scope='channel'),
}
# label: its full name (the method choice of the page, the tables); short: its name in the figures (a legend, a matrix
# of methods)
# how a method selects (philosophy): 1 = an absolute threshold, 2 = a threshold relative to the recording's own waves,
# 'none' = no selection (the inventory alone: the most an inventory-based method can find, its recall ceiling)
# the methods the lab page shows and ticks by default (decided with the user on 2026-12-02): YASA once (its presets
# below), each relative selection; the others wait in its "Other methods" box
DEFAULT_METHODS = ['carrier2011', 'inventory_top', 'arthur_exgauss', 'andrillon2021', 'muehlroth2019']
# the presets of the one YASA algorithm of the page (its Preset menu, Carrier 2011 first): one detector, other values,
# other stages for Thomas Noemie
YASA_METHODS = ['carrier2011', 'massimini2004', 'yasa_default', 'thomas_carl', 'thomas_noemie']
# their names in the Preset menu: the paper (or the team's script) the values come from
PRESET_NAMES = {'carrier2011': 'Carrier 2011', 'massimini2004': 'Massimini 2004', 'yasa_default': 'YASA defaults',
                'thomas_carl': 'Thomas, Carl', 'thomas_noemie': 'Thomas, Noemie'}


def variant_id(base, k):
    """The id of the k-th line of a base method (k = 1: the base itself)."""
    return base if k == 1 else f'{base}_v{k}'


def set_variants(variants):
    """Put the page's variants in the catalogue, the former ones removed: {id: (base, label)}. A variant is its base
    method under another id and label (its values come as overrides, like any method's), so scoring, figures and colours
    treat it as a method."""
    for method in [m for m, spec in METHODS.items() if 'base' in spec]:
        del METHODS[method]
    for method, (base, label) in variants.items():
        if base not in METHODS or 'base' in METHODS[base]:
            raise ValueError(f'variant {method}: {base!r} is not a method of the catalogue')
        if method in METHODS or '__' in method:
            raise ValueError(f'variant {method}: this id is taken or not allowed')
        METHODS[method] = dict(copy.deepcopy(METHODS[base]), label=label, short=variant_short(base, label), base=base)


def variant_short(base, label):
    """A variant's short name in the figures: its base method's, with the variant's number (label 'YASA (Carrier 2011)
    #2' -> 'YASA Carrier #2'); its label when it is not its base's label and a number."""
    base_label = METHODS[base]['label']
    if label.startswith(base_label):
        return METHODS[base]['short'] + label[len(base_label):]
    return label


def short_label(method):
    """The name of `method` in the figures: its short name, its id when it is not in the catalogue (a variant of
    another run)."""
    return METHODS[method]['short'] if method in METHODS else method


def method_spec(method, overrides=None):
    """A catalogue entry with `overrides` applied (settings and rule_settings merged, every other key replaced)."""
    spec = copy.deepcopy(METHODS[method])
    for key, value in (overrides or {}).items():
        if key in ('settings', 'rule_settings'):
            spec[key].update(value)
        else:
            spec[key] = value
    return spec


def paper_values(method):
    """The values a user can change for `method`, at their paper's value, in order: [(part, key, label, unit, value)]
    with part = 'settings' (the detector) or 'rule_settings' (the rule); a value is a number or a (min, max) pair."""
    spec = METHODS[method]
    detector_defaults = {'yasa': YASA_PRESETS[spec['settings'].get('preset', 'yasa_default')],
                         'inventory': {'band': INVENTORY_BAND}, 'andrillon': ANDRILLON,
                         'muehlroth': MUEHLROTH}[spec['detector']]
    out = []
    for key, label, unit in DETECTOR_VALUES[spec['detector']]:
        value = spec['settings'].get(key, detector_defaults[key])
        out.append(('settings', key, label, unit, tuple(value) if isinstance(value, (tuple, list)) else float(value)))
    for key, label, unit in RULE_VALUES[spec['rule']]:
        value = _RULE_DEFAULTS[spec['rule']][key]
        out.append(('rule_settings', key, label, unit, tuple(value) if isinstance(value, (tuple, list)) else float(value)))
    return out


def run_method(method, data, ch_names, sfreq, stages, mastoids, recording_reference='ideal', overrides=None,
               progress=None, with_candidates=False):
    """One method on a recording (channels x samples in uV): re-reference, detect, select. Returns the selected waves
    (COLUMNS first, with the method and the reference), and the candidates too when `with_candidates`."""
    spec = method_spec(method, overrides)
    eeg_data, eeg_names = rereference(data, ch_names, spec['reference'], mastoids, recording_reference)
    detector = DETECTORS[spec['detector']]
    candidates = detector(eeg_data, eeg_names, sfreq, stages, include=spec['include'], progress=progress,
                          **spec['settings'])
    candidates['method'] = method
    candidates['reference'] = spec['reference']
    selected = RULES[spec['rule']](candidates, scope=spec['scope'], **spec['rule_settings']).reset_index(drop=True)
    return (selected, candidates) if with_candidates else selected


def detection_signal(method, x, sfreq, overrides=None):
    """The signal `method`'s detector finds its waves on, from one channel `x` (uV, at sfreq) already in the method's
    reference: (y, its sampling rate, the filter in words). The same filter and resampling as the detector, on the
    whole signal (the per-epoch inventory: each 30 s epoch on its own, as its script). For display; a copy of the
    detectors' filtering lines, kept identical to them by tests/test_slowwave_real_lib.py."""
    spec = method_spec(method, overrides)
    s, detector = spec['settings'], spec['detector']
    x = np.asarray(x, dtype=float)
    if detector == 'yasa':
        band = dict(YASA_PRESETS[s.get('preset', 'yasa_default')],
                    **{k: v for k, v in s.items() if k != 'preset'})['freq_sw']
        # yasa.sw_detect's own band-pass (yasa 0.8, detection.py), on the signal it is given
        y = mne.filter.filter_data(x[None], sfreq, band[0], band[1], method='fir', verbose=False, l_trans_bandwidth=0.2,
                                   h_trans_bandwidth=0.2)[0]
        return y, sfreq, f'FIR {band[0]:g}-{band[1]:g} Hz'
    if detector == 'inventory':
        band, mode = s.get('band', INVENTORY_BAND), s.get('mode', 'continuous')
        if mode == 'epoch':
            ep_len = int(round(EPOCH_S * sfreq))
            n_ep = len(x) // ep_len
            if n_ep == 0:
                return np.array([]), INVENTORY_SFREQ, ''
            segments = x[:n_ep * ep_len].reshape(n_ep, ep_len)
            filtered = mne.filter.filter_data(segments, sfreq, band[0], band[1], l_trans_bandwidth='auto',
                                              h_trans_bandwidth='auto', filter_length='auto', phase='zero',
                                              pad='edge', verbose='error')
            y = mne.filter.resample(filtered, up=INVENTORY_SFREQ, down=sfreq, npad='auto', window='auto', pad='edge',
                                    method='fft', verbose='error').ravel()
            return y, INVENTORY_SFREQ, f'FIR {band[0]:g}-{band[1]:g} Hz per 30 s epoch, at {INVENTORY_SFREQ} Hz'
        filtered = mne.filter.filter_data(x, sfreq, band[0], band[1], l_trans_bandwidth='auto',
                                          h_trans_bandwidth='auto', filter_length='auto', phase='zero', verbose='error')
        y = mne.filter.resample(filtered, up=INVENTORY_SFREQ, down=sfreq, npad='auto', verbose='error')
        return y, INVENTORY_SFREQ, f'FIR {band[0]:g}-{band[1]:g} Hz, at {INVENTORY_SFREQ} Hz'
    if detector == 'andrillon':
        a = dict(ANDRILLON, **s)
        fs = a['sfreq']
        x_fs = x[None] if fs == sfreq else mne.filter.resample(x[None], up=fs, down=sfreq, npad='auto', verbose='error')
        order, wn = signal.cheb2ord(a['pass_hz'], a['stop_hz'], a['pass_ripple_db'], a['stop_atten_db'], fs=fs)
        sos = signal.cheby2(order, a['stop_atten_db'], wn, btype='bandpass', output='sos', fs=fs)
        return (signal.sosfiltfilt(sos, x_fs[0]), fs,
                f'Chebyshev {a["pass_hz"][0]:g}-{a["pass_hz"][1]:g} Hz, at {fs:g} Hz')
    if detector == 'muehlroth':
        m = dict(MUEHLROTH, **{k: v for k, v in s.items() if k in MUEHLROTH})
        sos = signal.butter(m['order'], m['band'], btype='bandpass', output='sos', fs=sfreq)
        return signal.sosfiltfilt(sos, x), sfreq, f'Butterworth {m["band"][0]:g}-{m["band"][1]:g} Hz'
    raise ValueError(f'unknown detector {detector!r}')
