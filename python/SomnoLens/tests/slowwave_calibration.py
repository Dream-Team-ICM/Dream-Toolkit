r"""The slow-wave generator calibrated on real nights (slowwave_sim_lib, version 4).

Not a pytest test: run by hand, like score_edf_equivalence.py. It measures real nights and simulated nights the same way
(the slow waves on F3 against linked mastoids, what five methods of the lab keep, the shape of the waves, where they are
on the scalp, the spectrum, the spindles), so the values of a scenario can be adjusted until both agree. Done from
2026-12-11 to 12-14 on 22 nights of the open ANPHY database (Wei et al. 2024, CC0, healthy adults aged 23 to 44): the
values of the scenario 'Younger adult (ANPHY)' come from it. Half of the participants served to adjust them, the other
half to check them (`halves`).

    $py = "$env:LOCALAPPDATA\miniforge3\envs\somnolens\python.exe"
    $anphy = "C:\Users\...\ANPHY-sleep_opendata_highdensity"
    $work = "$env:TEMP\anphy_sw"         # about 16 GB for 29 nights, out of OneDrive: delete it at the end
    & $py tests/slowwave_calibration.py extract  $anphy $work     # each night at 125 Hz, high-passed at 0.1 Hz
    & $py tests/slowwave_calibration.py measure  $anphy $work     # the measures of each real night (about 2 min each)
    & $py tests/slowwave_calibration.py simulate $work anphy "Younger adult (ANPHY)" 4      # 4 simulated nights
    & $py tests/slowwave_calibration.py simulate $work try1 my_settings.json 4               # or settings of one's own
    & $py tests/slowwave_calibration.py fit-noise $work my_settings.json fitted.json   # the noise fitted on the spectra
    & $py tests/slowwave_calibration.py compare  $work anphy,try1 adjust     # adjust, check or all: tables + figure

How the values were set (2026-12-14): the waves of each stage by hand (their counts by amplitude, what the methods keep,
their shape, the map), then the noise of each stage by `fit-noise` once the waves were set (the noise's RMS is that of
its whole spectrum: changing a slope by hand moves its power everywhere), then a last look at the counts; the checking
half compared at the end only. Then the trains of N2 (`train_table`: the real large waves follow each other more than
their count per epoch explains): `train_share` 0.45 (0.15 gave 10 % of next large waves within 1.5 s, 0.45 gives 22 %,
the real nights 26 %). Arthur's ex-Gaussian and Andrillon 2021 were made for the slow waves of wake: shown, never a
criterion. What the generator does not give (SPEC, Lab: Calibration): the medium waves of the real
nights (40-75 µV) are often short where the simulated ones last as long as the large ones, which leaves Arthur's
ex-Gaussian threshold too high in N2; the map is a little rounder than the real one (Fp1 shallower, C3 and Cz deeper);
the slow spindles of Fz too frequent and the fast ones of Pz too rare; the N2 waves more frequent near N3 (10.4 large
waves per min within 1 min of it against 3.8 beyond 15 min), which no score of the lab depends on.

The real nights: a SomnoLens study (`<id>/<id>.edf`, tool 3's `<id>_hypno_remapped.txt`, tool 2's
`config_param/channel_config.json`) with the authors' cleaning matrices (`Artifact matrix/<id>*.mat`, key `artndxn`:
the EEG channels x the 30 s epochs, 1 = clean; its rows follow the order of the channels in the EDF file, checked on the
signal). A wave counts only when its channel and both mastoids are clean in its epoch. Left out: LEFT_OUT, on signs of
a bad signal only, never because their waves are large or small.

A simulated night: the scenario's settings on the 32-electrode cap at 125 Hz, its densities by stage over the stages of
CALIBRATION_NIGHT (104.5 min, the stages in the shares of the real nights), high-passed at 0.1 Hz as the real copies.

A caution, measured on 2026-12-11: the real epochs with their phases shuffled (the same spectrum, no wave) hold as many
waves of 75 µV as the real ones, and only the waves of 200 µV and more go clearly beyond chance. Below about 100 µV a
slow wave and a fluctuation of the delta activity cannot be told apart on one channel: the counts by amplitude are
compared, the simulated nights must give them, whatever produces them in the real ones.
"""
import ctypes
import json
import os
import pickle
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent.parent / 'tools'
sys.path.insert(0, str(TOOLS))

SFREQ = 125                                # the copies and the simulated nights (above every band the methods use)
EPOCH_S = 30
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
LEFT_OUT = {'EPCTL05': "its cleaning matrix is a copy of EPCTL04's (4 marks differ)",
            'EPCTL06': 'odd signal (the user, 2026-12-11)',
            'EPCTL08': 'odd signal (the user, 2026-12-11)',
            'EPCTL14': 'frontal electrodes popping, not marked (45 % of its N2 waves on 1 or 2 channels)',
            'EPCTL16': 'frontal electrodes popping, not marked (40 % of its N2 waves on 1 or 2 channels)',
            'EPCTL18': 'massive drifts in N2',
            'EPCTL23': 'frontal electrodes popping, not marked (37 % of its N2 waves on 1 or 2 channels)'}
# the channels of an ANPHY file that are not in its cleaning matrix (names upper-cased, suffix removed)
NOT_EEG = {'CHEMG1', 'CHEMG2', 'RLEG', 'RLEG+', 'LLEG', 'LLEG+', 'EOG1', 'EOG2', 'ECG1', 'ECG2', 'EDF ANNOTATIONS'}
OLD_NAMES = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}       # the 10-20 names of ANPHY -> the cap's
MASTOIDS = ('TP9', 'TP10')
CHANNELS = ['F3', 'Fz', 'C3', 'Cz', 'O1', 'Pz']      # where the waves are detected
PROFILE = ['Fp1', 'F3', 'Fz', 'FC1', 'C3', 'Cz', 'CP1', 'Pz', 'P3', 'O1']     # the depth of the waves along the scalp
PTP_CLASSES = [(20, 40), (40, 75), (75, 110), (110, 150), (150, 400)]
METHODS = ['carrier2011', 'inventory_top', 'arthur_exgauss', 'andrillon2021', 'muehlroth2019']
# a quarter of the clean minutes of the median real night (ANPHY: W 78, N1 43, N2 169, N3 77, REM 51): Andrillon's rule
# keeps the top 10 % of the whole night, so what it keeps in a stage depends on the share of each stage in the night
CALIBRATION_NIGHT = {'W': 19.5, 'N1': 11.0, 'N2': 42.5, 'N3': 19.0, 'R': 12.5}
MIN_MINUTES = 5.0                          # a stage measured on a night when it has that many clean minutes
SCALP_PICKS = 300                          # events per stage whose propagation is measured


def keep_awake():
    """A screen switched off pauses a long run on this PC (connected standby): ask Windows to stay awake."""
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def name_key(name):
    return re.sub(r'-(REF)?$', '', name.strip().upper())


def position(name):
    import slowwave_sim_lib as SIM
    return SIM.POSITIONS[OLD_NAMES.get(name, name)]


def participants(work):
    """The nights extracted in `work`, those of LEFT_OUT left out, in order."""
    work = Path(work)
    return sorted(p.stem for p in work.glob('*.json') if p.stem not in LEFT_OUT and (work / f'{p.stem}.npy').is_file())


def halves(ids):
    """The participants that adjust the values and those that check them: one in two, in the order of their ids."""
    ids = sorted(ids)
    return {'adjust': ids[0::2], 'check': ids[1::2], 'all': ids}


# --- 1. the real nights, read once --------------------------------------------------------------------------------

def extract_night(task):
    """One night of the study: its EEG channels (tool 2's names) at SFREQ, high-passed at 0.1 Hz, int16 at 0.1 µV,
    beside a JSON of its channel names (renamed, as in the file, the file's order)."""
    anphy, work, sid = task
    import mne
    import recording_lib as RL
    import slowwave_real_lib as SR
    from edf_io_lib import adapt_remap_dict_to_suffixes, drop_suffix_duplicates
    mne.set_log_level('ERROR')
    done = Path(work) / f'{sid}.json'
    if done.is_file():
        return sid, 'already extracted'
    t0 = time.time()
    config = json.loads((Path(anphy) / 'config_param' / 'channel_config.json').read_text(encoding='utf-8'))[sid]
    edf = str(Path(anphy) / sid / f'{sid}.edf')
    file_order = RL.read_header(edf)['channel']
    raw = RL.read_raw(edf, include=list(config['remap']), preload=False)
    raw, _ = drop_suffix_duplicates(raw)
    native = list(raw.ch_names)
    raw.rename_channels(adapt_remap_dict_to_suffixes(raw, config['remap']))
    data, sfreq = SR.resampled(lambda a, b: raw.get_data(start=a, stop=b) * 1e6, raw.n_times, raw.info['sfreq'], SFREQ,
                               chunk_s=300)
    if sfreq != SFREQ or not np.isfinite(data).all():
        raise ValueError(f'{sid}: not resampled to {SFREQ} Hz, or samples that are not numbers')
    out = np.empty(data.shape, dtype=np.int16)
    clipped = 0
    for i in range(len(data)):
        x = mne.filter.filter_data(data[i].astype(np.float64), sfreq, 0.1, None, phase='zero', verbose=False) * 10
        clipped += int((np.abs(x) > 32767).sum())
        out[i] = np.clip(np.round(x), -32767, 32767)
    np.save(Path(work) / f'{sid}.npy', out)
    done.write_text(json.dumps({'sid': sid, 'names': list(raw.ch_names), 'native': native,
                                'file_order': list(file_order), 'sfreq': sfreq, 'clipped': clipped,
                                'n': out.shape[1]}), encoding='utf-8')
    return sid, f'{time.time() - t0:.0f} s, {out.shape[0]} channels, {clipped} samples beyond ±3.3 mV'


def cleaning_matrix(anphy, sid):
    """The authors' cleaning matrix of `sid`: EEG channels (the order of the EDF file) x epochs, True = clean."""
    from scipy.io import loadmat
    path = next(p for p in (Path(anphy) / 'Artifact matrix').glob('*.mat') if p.name[:7].upper() == sid)
    try:
        content = loadmat(path)
    except NotImplementedError:                       # a MATLAB 7.3 file is an HDF5 file
        import h5py
        with h5py.File(path) as f:
            content = {k: np.array(f[k]).T for k in f if not k.startswith('#')}
    return np.asarray(content['artndxn']).astype(bool)


def hypnogram(anphy, sid):
    lines = (Path(anphy) / sid / f'{sid}_hypno_remapped.txt').read_text(encoding='utf-8').splitlines()
    stages = np.array([line.strip() for line in lines if line.strip()])
    return np.where(stages == 'REM', 'R', stages)


def real_night(anphy, work, sid):
    """A real night as the measures take it: (X = the EEG channels with a position against the linked mastoids, µV,
    float32; their names; the stage of each epoch; valid = channel x epoch, the channel and both mastoids clean)."""
    meta = json.loads((Path(work) / f'{sid}.json').read_text(encoding='utf-8'))
    x = np.load(Path(work) / f'{sid}.npy', mmap_mode='r')
    names = list(meta['names'])
    matrix_rows = [c for c in (name_key(c) for c in meta['file_order']) if c not in NOT_EEG]
    matrix, stages = cleaning_matrix(anphy, sid), hypnogram(anphy, sid)
    n = min(matrix.shape[1], len(stages), x.shape[1] // (SFREQ * EPOCH_S))
    matrix, stages = matrix[:, :n], stages[:n]
    clean = {c: matrix[matrix_rows.index(name_key(native))] for c, native in zip(names, meta['native'])}
    samples = n * SFREQ * EPOCH_S
    reference = (np.asarray(x[names.index(MASTOIDS[0]), :samples], np.float32)
                 + np.asarray(x[names.index(MASTOIDS[1]), :samples], np.float32)) / 20
    import slowwave_sim_lib as SIM
    # the face's electrodes have no standard position: left out of the measures
    eeg = [c for c in names if c not in MASTOIDS and OLD_NAMES.get(c, c) in SIM.POSITIONS]
    X = np.stack([np.asarray(x[names.index(c), :samples], np.float32) / 10 - reference for c in eeg])
    both = clean[MASTOIDS[0]] & clean[MASTOIDS[1]]
    return X, eeg, stages, np.stack([clean[c] & both for c in eeg])


# --- 2. the simulated nights --------------------------------------------------------------------------------------

def night_params(source):
    """The settings of a simulated night: a scenario of slowwave_sim_lib or a JSON of settings, on CALIBRATION_NIGHT with
    the densities of its blocks (the first block of each stage)."""
    import slowwave_sim_lib as SIM
    if source in SIM.SCENARIOS:
        params = SIM.scenario_params(source)
    else:
        params = SIM.complete_params(json.loads(Path(source).read_text(encoding='utf-8')))
    density = {}
    for b in params['blocks']:
        density.setdefault(b['stage'], b['sw_density'])
    params['blocks'] = [{'stage': s, 'minutes': m, 'sw_density': density.get(s, 0.0), 'amp_scale': 1.0}
                        for s, m in CALIBRATION_NIGHT.items()]
    return params


def simulated_night(params, seed):
    """A simulated night as the measures take it (the same as real_night, every epoch clean), and its truth."""
    import mne
    import slowwave_sim_lib as SIM
    d = SIM.generate({**params, 'montage': '32 electrodes', 'sfreq': SFREQ, 'seed': seed})
    x = np.stack([mne.filter.filter_data(v, SFREQ, 0.1, None, phase='zero', verbose=False) for v in d['data']])
    names = d['ch_names']
    reference = (x[names.index(MASTOIDS[0])] + x[names.index(MASTOIDS[1])]) / 2
    eeg = [c for c in names if c not in MASTOIDS]
    X = np.stack([x[names.index(c)] - reference for c in eeg]).astype(np.float32)
    stages = np.array(d['stages'])
    return X, eeg, stages, np.ones((len(eeg), len(stages)), dtype=bool), d['truth']


# --- 3. the measures, the same for both ---------------------------------------------------------------------------

def stage_psd(X, names, stages, valid):
    """{(stage, channel): (median Welch PSD over the clean epochs, µV²/Hz; their number)} on CHANNELS, and the
    frequencies (4 s Hann windows, half overlapping)."""
    from scipy import signal
    length, out, f = SFREQ * EPOCH_S, {}, None
    for s in STAGES:
        for c in CHANNELS:
            i = names.index(c)
            epochs = np.flatnonzero((stages == s) & valid[i])
            if len(epochs) < 5:
                continue
            f, p = signal.welch(np.stack([X[i, e * length:(e + 1) * length] for e in epochs]), SFREQ,
                                nperseg=4 * SFREQ, noverlap=2 * SFREQ)
            out[(s, c)] = (np.median(p, axis=0), len(epochs))
    return f, out


def clean_minutes(names, stages, valid, channels):
    return pd.DataFrame([(c, s, ((stages == s) & valid[names.index(c)]).sum() * EPOCH_S / 60)
                         for c in channels for s in STAGES], columns=['channel', 'stage', 'minutes'])


def kept(table, valid_row):
    """The detections of `table` in the clean epochs of their channel."""
    epochs = np.minimum(table['n_epoch'].to_numpy(int), len(valid_row) - 1)
    return table[valid_row[epochs]]


def wave_inventory(X, names, stages, valid):
    """Every negative half-wave of CHANNELS (the inventory of the lab, all stages), YASA on Carrier 2011's values and
    Muehlroth 2019 (detector, then its rule), in the clean epochs: one table, the method in a column."""
    import slowwave_lib as SL
    stage_list, rows = list(stages), []
    for c in CHANNELS:
        i = names.index(c)
        x = X[i:i + 1].astype(np.float64)
        found = {'inventory': SL.detect_inventory(x, [c], SFREQ, stage_list, include=STAGES, mode='continuous'),
                 'carrier': SL.detect_yasa(x, [c], SFREQ, stage_list, include=('N1', 'N2', 'N3', 'R'),
                                           preset='carrier2011'),
                 'muehlroth_candidates': SL.detect_muehlroth(x, [c], SFREQ, stage_list, include=('N2', 'N3'),
                                                             artefacts=False)}
        found['muehlroth'] = SL.rule_muehlroth(found['muehlroth_candidates'])
        for method, table in found.items():
            rows.append(kept(table, valid[i])[SL.COLUMNS].assign(method=method))
    waves = pd.concat(rows, ignore_index=True)
    waves['trough_pos'] = (waves['neg_peak_s'] - waves['start_s']) / waves['neg_dur_s']
    waves['ratio'] = waves['pos_amp_uV'] / waves['neg_amp_uV']
    return waves


def lab_methods(X, names, stages, valid):
    """What the five default methods of the lab keep on F3 (each its detector on the channel against linked mastoids,
    then its rule): one table, the method in a column."""
    import slowwave_lib as SL
    i = names.index('F3')
    x = X[i:i + 1].astype(np.float64)
    out = []
    for method in METHODS:
        spec = SL.method_spec(method)
        candidates = SL.DETECTORS[spec['detector']](x, ['F3'], SFREQ, list(stages), include=spec['include'],
                                                     **spec['settings'])
        candidates = kept(candidates, valid[i])
        selected = SL.RULES[spec['rule']](candidates, scope=spec['scope'], **spec['rule_settings'])
        out.append(selected[SL.COLUMNS].assign(method=method))
    return pd.concat(out, ignore_index=True)


def locked_waves(x, waves, window_s=(-1.5, 2.5)):
    """The mean signal around the troughs of `waves` (one channel), per stage and PTP class: {(stage, class): (n, mean)}
    and the times."""
    a, b = int(window_s[0] * SFREQ), int(window_s[1] * SFREQ)
    out = {}
    for s in STAGES:
        for low, high in PTP_CLASSES:
            t = waves[(waves['stage'] == s) & (waves['ptp_uV'] >= low) & (waves['ptp_uV'] < high)]['neg_peak_s']
            i = np.round(t.to_numpy() * SFREQ).astype(int)
            i = i[(i + a >= 0) & (i + b < len(x))]
            if len(i) >= 10:
                out[(s, (low, high))] = (len(i), np.mean([x[j + a:j + b] for j in i], axis=0))
    return np.arange(a, b) / SFREQ, out


def scalp_events(xf, stages, valid, min_ptp_uV=75.0, window_s=0.25):
    """The slow waves of the whole cap (the signal band-passed at 0.5-4 Hz): on each channel, the negative half-waves
    of 0.25 to 1 s whose trough to next peak is at least min_ptp_uV; then, the deepest first, a trough takes those of the
    other channels within window_s: one event. Columns: sample, leader (channel index), depth, ptp, n_ch, stage."""
    import slowwave_lib as SL
    found = []
    for i in range(len(xf)):
        for a, m, b in SL._cycles(xf[i]):
            if not 0.25 <= (m - a) / SFREQ <= 1.0:
                continue
            e = a // (SFREQ * EPOCH_S)
            if e >= len(stages) or not valid[i][e] or stages[e] not in STAGES:
                continue
            j = a + int(np.argmin(xf[i, a:m]))
            ptp = xf[i, m:b].max() - xf[i, j]
            if ptp >= min_ptp_uV:
                found.append((j, i, -xf[i, j], ptp))
    if not found:
        return pd.DataFrame(columns=['sample', 'leader', 'depth', 'ptp', 'n_ch', 'stage'])
    found = np.array(found)
    by_time = np.argsort(found[:, 0])
    times = found[by_time, 0]
    used, w, events = np.zeros(len(found), bool), int(window_s * SFREQ), []
    for k in np.argsort(-found[:, 2]):
        if used[k]:
            continue
        lo, hi = np.searchsorted(times, [found[k, 0] - w, found[k, 0] + w + 1])
        group = by_time[lo:hi]
        group = group[~used[group]]
        used[group] = True
        events.append((int(found[k, 0]), int(found[k, 1]), found[k, 2], found[k, 3], len(np.unique(found[group, 1]))))
    events = pd.DataFrame(events, columns=['sample', 'leader', 'depth', 'ptp', 'n_ch'])
    events = events.sort_values('sample').reset_index(drop=True)
    events['stage'] = stages[(events['sample'] // (SFREQ * EPOCH_S)).astype(int)]
    return events


def propagation_speed(xf, names, samples, ok, window_s=0.25):
    """Per event: the speed of a plane fitted to the times of the deepest point of each channel deep enough (half the
    event's deepest), m/s, when the fit explains half of the times or more (else NaN)."""
    pos = np.array([position(c) for c in names])
    w = int(window_s * SFREQ)
    speeds = []
    for j, k in zip(samples, ok):
        segment = xf[:, max(0, j - w):j + w + 1]
        lag = (np.argmin(segment, axis=1) - min(w, j)) / SFREQ
        depth = segment.min(axis=1)
        good = k & (depth < 0.5 * depth.min()) & (np.abs(lag) < 0.2)
        if depth.min() > -60 or good.sum() < 0.25 * len(names):
            speeds.append(np.nan)
            continue
        lag0 = lag[good] - np.median(lag[good])
        design = np.c_[pos[good], np.ones(good.sum())]
        coef, *_ = np.linalg.lstsq(design, lag0, rcond=None)
        explained = 1 - ((lag0 - design @ coef) ** 2).sum() / max((lag0 ** 2).sum(), 1e-12)
        speeds.append(1 / max(np.linalg.norm(coef[:3]), 1e-3) if explained >= 0.5 else np.nan)
    return np.array(speeds)


def spindles(X, names, stages, valid, channels=('Fz', 'Cz', 'Pz')):
    """YASA's spindles (its defaults) in N2 and N3, clean epochs: one row per spindle."""
    import yasa
    codes = np.repeat([{'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'R': 4}.get(s, -2) for s in stages], SFREQ * EPOCH_S)
    rows = []
    for c in channels:
        i = names.index(c)
        found = yasa.spindles_detect(X[i, :len(codes)].astype(float), SFREQ, hypno=codes, include=(2, 3),
                                     verbose='ERROR')
        if found is None:
            continue
        d = found.summary()
        d = d[valid[i][(d['Peak'] // EPOCH_S).astype(int).to_numpy()]]
        rows.append(pd.DataFrame({'channel': c, 'stage': d['Stage'].map({2: 'N2', 3: 'N3'}), 'ptp_uV': d['Amplitude'],
                                  'freq_hz': d['Frequency'], 'dur_s': d['Duration']}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def measure(X, names, stages, valid):
    """Everything compare() reads, for one night (real or simulated)."""
    import mne
    out = {'names': names, 'minutes': clean_minutes(names, stages, valid, CHANNELS)}
    out['f'], out['psd'] = stage_psd(X, names, stages, valid)
    out['waves'] = wave_inventory(X, names, stages, valid)
    out['methods'] = lab_methods(X, names, stages, valid)
    f3 = X[names.index('F3')].astype(np.float64)
    out['locked'] = locked_waves(f3, out['waves'][(out['waves']['method'] == 'muehlroth')
                                                  & (out['waves']['channel'] == 'F3')])
    out['spindles'] = spindles(X, names, stages, valid)
    xf = np.stack([mne.filter.filter_data(v.astype(np.float64), SFREQ, 0.5, 4.0, verbose=False).astype(np.float32)
                   for v in X])
    events = scalp_events(xf, stages, valid)
    out['events'] = events.assign(leader=[names[i] for i in events['leader']])
    out['scalp'] = {}
    length = SFREQ * EPOCH_S
    for s in ('N2', 'N3'):
        e = events[events['stage'] == s]
        if e.empty:
            continue
        samples = e['sample'].to_numpy(int)
        ok = valid[:, samples // length].T
        depth = np.where(ok, xf[:, samples].T, np.nan)
        pick = np.random.default_rng(0).permutation(len(e))[:SCALP_PICKS]
        out['scalp'][s] = {'n': len(e), 'mean_map': np.nanmean(depth, axis=0),
                           'speed': propagation_speed(xf, names, samples[pick], ok[pick])}
    return out


def measure_real(task):
    anphy, work, sid = task
    warnings.filterwarnings('ignore')
    t0 = time.time()
    out = measure(*real_night(anphy, work, sid))
    out['sid'] = sid
    (Path(work) / 'real').mkdir(exist_ok=True)
    with open(Path(work) / 'real' / f'{sid}.pkl', 'wb') as f:
        pickle.dump(out, f)
    return sid, f'{time.time() - t0:.0f} s'


def measure_simulated(task):
    work, name, source, seed = task
    warnings.filterwarnings('ignore')
    t0 = time.time()
    X, names, stages, valid, truth = simulated_night(night_params(source), seed)
    out = measure(X, names, stages, valid)
    out['sid'], out['truth'] = f'{name}_{seed}', truth
    (Path(work) / 'sim').mkdir(exist_ok=True)
    with open(Path(work) / 'sim' / f'{name}_{seed}.pkl', 'wb') as f:
        pickle.dump(out, f)
    return f'{name}_{seed}', f'{time.time() - t0:.0f} s'


# --- 4. the background fitted on the real spectra -------------------------------------------------------------------

def median_stage_psd(params, seeds):
    """{stage: median over `seeds` of the median PSD of F3} of simulated nights of `params` (a complete set of settings,
    its blocks those of CALIBRATION_NIGHT)."""
    out = {s: [] for s in STAGES}
    for seed in seeds:
        X, names, stages, valid, _ = simulated_night(params, seed)
        _, psd = stage_psd(X, names, stages, valid)
        for s in STAGES:
            out[s].append(psd[(s, 'F3')][0])
    return {s: np.median(v, axis=0) for s, v in out.items()}


def fit_noise(work, source, out_path, half='adjust', seeds=(1, 2, 3)):
    """The 1/f noise of each stage (bg_uV, bg_exponent, bg_exponent_high, bg_floor_hz) that, added to the spectrum of
    the waves and rhythms of `source` (simulated without noise), gives the median spectrum of the real nights of `half`
    on F3, by least squares on log-spaced frequencies (0.3-45 Hz). The noise's RMS is that of its whole spectrum, so a
    change of its slopes moves its power at every frequency: fitting all four at once keeps the spectrum. Writes the
    settings with the fitted noise as a JSON (out_path)."""
    import slowwave_sim_lib as SIM
    from scipy.optimize import least_squares
    real = load(work, 'real', halves(participants(work))[half])
    f = real[0]['f']
    target = {s: np.median([o['psd'][(s, 'F3')][0] for o in real if (s, 'F3') in o['psd']], axis=0) for s in STAGES}
    params = night_params(source)
    quiet = json.loads(json.dumps(params))
    quiet['white_uV'] = 0.0
    for s in STAGES:
        quiet['stage_background'][s]['bg_uV'] = 0.0
    waves = median_stage_psd(quiet, seeds)
    # what a noise of unit variance gives on F3 against linked mastoids, against its spectral shape (the same in every
    # stage: it depends on the montage and the spatial correlation only)
    probe = json.loads(json.dumps(params))
    probe['white_uV'] = 0.0
    for s in STAGES:
        probe['stage_background'][s].update(bg_uV=1.0, bg_exponent=1.5, bg_exponent_high=1.5, bg_floor_hz=1.0,
                                            alpha_uV=0.0, theta_uV=0.0, beta_uV=0.0, spindle_density=0.0,
                                            distractor_density=0.0)
    for b in probe['blocks']:
        b['sw_density'] = 0.0
    unit = median_stage_psd(probe, seeds[:1])['N2']
    fine = np.fft.rfftfreq(2 ** 18, 1 / SFREQ)[1:]

    def shape_psd(exponent, high, floor):
        shape = SIM._two_slopes(exponent, high, floor)
        return shape(f) ** 2 / np.trapezoid(shape(fine) ** 2, fine)

    middle = (f >= 2) & (f <= 20)
    gain = np.median(unit[middle] / shape_psd(1.5, 1.5, 1.0)[middle])
    grid = np.unique(np.round(np.geomspace(0.3, 45, 60) / (f[1] - f[0])).astype(int))

    def residual(theta, s):
        model = waves[s][grid] + np.exp(theta[0]) ** 2 * gain * shape_psd(theta[1], theta[2], np.exp(theta[3]))[grid]
        return np.log10(model) - np.log10(target[s][grid])

    fitted = json.loads(Path(source).read_text(encoding='utf-8')) if Path(source).is_file() else \
        SIM.SCENARIOS[source]['params']
    fitted = SIM.complete_params(fitted)
    for s in STAGES:
        b = fitted['stage_background'][s]
        start = [np.log(max(b['bg_uV'], 1.0)), b['bg_exponent'], b['bg_exponent_high'], np.log(b['bg_floor_hz'])]
        fit = least_squares(residual, start, args=(s,), bounds=([np.log(1), 0.3, 0.5, np.log(0.1)],
                                                                 [np.log(60), 3.5, 6.0, np.log(3.0)]))
        bg, e1, e2, floor = np.exp(fit.x[0]), fit.x[1], fit.x[2], np.exp(fit.x[3])
        b.update(bg_uV=round(float(bg), 1), bg_exponent=round(float(e1), 2), bg_exponent_high=round(float(e2), 2),
                 bg_floor_hz=round(float(floor), 2))
        print(f'{s}: bg_uV {bg:.1f}, exponent {e1:.2f}, above {SIM.KNEE_HZ:g} Hz {e2:.2f}, flat below {floor:.2f} Hz '
              f'(error {np.sqrt(np.mean(fit.fun ** 2)):.3f} in log10)')
    Path(out_path).write_text(json.dumps(fitted, indent=1), encoding='utf-8')


# --- 5. real against simulated --------------------------------------------------------------------------------------

def load(work, kind, names):
    out = []
    for name in names:
        out.append(pickle.load(open(Path(work) / kind / f'{name}.pkl', 'rb')))
    return out


def minutes_of(o, channel, stage):
    m = o['minutes']
    found = m[(m['channel'] == channel) & (m['stage'] == stage)]['minutes']
    return float(found.iloc[0]) if len(found) else 0.0


def waves_of(o, channel, stage, method='inventory', low=0.0):
    w = o['waves']
    return w[(w['channel'] == channel) & (w['stage'] == stage) & (w['method'] == method) & (w['ptp_uV'] >= low)]


def per_night(nights, value):
    """`value(night)` for each night where it is defined (not None)."""
    found = [value(o) for o in nights]
    return np.array([v for v in found if v is not None], dtype=float)


def stage_table(groups, channel='F3'):
    """Per stage and group of nights: the waves per minute by PTP, what each method keeps per minute, and the shape of
    the waves of 75 µV and more (medians over the nights; the real ones with their quartiles)."""
    rows = []
    for s in STAGES:
        for group, nights in groups.items():
            def rate(o, low=0.0, method='inventory'):
                m = minutes_of(o, channel, s)
                return len(waves_of(o, channel, s, method, low)) / m if m >= MIN_MINUTES else None

            def method_rate(o, method):
                m = minutes_of(o, channel, s)
                kept_ = o['methods'][(o['methods']['method'] == method) & (o['methods']['stage'] == s)]
                return len(kept_) / m if m >= MIN_MINUTES else None

            row = {'stage': s, 'nights': group}
            for low in (40, 75, 110, 140):
                row[f'>= {low} µV'] = _summary(per_night(nights, lambda o: rate(o, low)))
            for method in METHODS:
                row[method] = _summary(per_night(nights, lambda o: method_rate(o, method)))
            for column in ('neg_dur_s', 'period_s', 'ratio', 'trough_pos'):
                row[column] = _summary(per_night(
                    nights, lambda o: waves_of(o, channel, s, low=75)[column].median()
                    if len(waves_of(o, channel, s, low=75)) >= 10 and minutes_of(o, channel, s) >= MIN_MINUTES
                    else None), 2)
            rows.append(row)
    return pd.DataFrame(rows)


def train_measures(o, stage, channel='F3', low=75.0, close_s=1.5, min_gap_s=0.5, repeats=50):
    """How the waves of `low` µV and more follow each other in a stage (the inventory, clean epochs), or None: the share
    whose next large wave comes within close_s; the same with their troughs placed at random in their own epoch (each
    epoch keeps its count, at least min_gap_s apart: what a rate changing from epoch to epoch gives with no train); the
    share whose next cycle (within 2 s) is large too; and the share of large cycles among the others of their epoch."""
    w = waves_of(o, channel, stage).sort_values('neg_peak_s')
    t, epoch = w['neg_peak_s'].to_numpy(), w['n_epoch'].to_numpy(int)
    big = w['ptp_uV'].to_numpy() >= low
    if big.sum() < 20 or minutes_of(o, channel, stage) < MIN_MINUTES:
        return None
    epochs = np.unique(epoch)                       # every clean epoch of the stage holds small half-waves
    counts = [int(np.sum(big & (epoch == e))) for e in epochs]
    rng = np.random.default_rng(0)
    random_close = []
    for _ in range(repeats):
        placed = []
        for e, n in zip(epochs, counts):
            if n:
                u = np.sort(rng.random(n)) * (EPOCH_S - (n - 1) * min_gap_s)
                placed.append(e * EPOCH_S + u + np.arange(n) * min_gap_s)
        random_close.append(np.mean(np.diff(np.sort(np.concatenate(placed))) < close_s))
    follows = np.flatnonzero(big[:-1] & (np.diff(t) < 2.0))
    others = []
    for i in follows:
        same = epoch == epoch[i]
        others.append((big[same].sum() - 1) / max(same.sum() - 1, 1))
    return {'next large < 1.5 s': np.mean(np.diff(t[big]) < close_s), 'random in its epoch': np.mean(random_close),
            'next cycle large': np.mean(big[follows + 1]), 'large in its epoch': np.mean(others)}


def train_table(groups, channel='F3'):
    """Per stage and group: train_measures in % (medians over the nights; the real ones with their quartiles). In N2 the
    real large waves follow each other more than their count per epoch explains: trains (`train_share` of the stage)."""
    rows = []
    for s in ('N2', 'N3'):
        for group, nights in groups.items():
            found = [m for m in (train_measures(o, s, channel) for o in nights) if m is not None]
            row = {'stage': s, 'nights': group}
            for key in ('next large < 1.5 s', 'random in its epoch', 'next cycle large', 'large in its epoch'):
                row[key + ' %'] = _summary(np.array([100 * m[key] for m in found]), 0)
            rows.append(row)
    return pd.DataFrame(rows)


def _summary(values, digits=1):
    """'median [q25-q75]' (the quartiles for 6 values or more)."""
    if len(values) == 0:
        return ''
    if len(values) < 6:
        return f'{np.median(values):.{digits}f}'
    q = np.percentile(values, [25, 50, 75])
    return f'{q[1]:.{digits}f} [{q[0]:.{digits}f}-{q[2]:.{digits}f}]'


def scalp_table(groups):
    """Per stage and group: the depth of the waves along the scalp (PROFILE, F3 = 1), the number of events per minute
    and the propagation speed (median of the nights' medians)."""
    rows = []
    for s in ('N2', 'N3'):
        for group, nights in groups.items():
            def depth(o, c):
                if s not in o['scalp'] or c not in o['names']:
                    return None
                m = o['scalp'][s]['mean_map']
                return m[o['names'].index(c)] / m[o['names'].index('F3')]
            row = {'stage': s, 'nights': group}
            for c in PROFILE:
                row[c] = round(float(np.median(per_night(nights, lambda o: depth(o, c)))), 2)
            row['speed m/s'] = round(float(np.median(per_night(
                nights, lambda o: np.nanmedian(o['scalp'][s]['speed']) if s in o['scalp'] else None))), 1)
            rows.append(row)
    return pd.DataFrame(rows)


def spindle_table(groups):
    rows = []
    for s in ('N2', 'N3'):
        for c in ('Fz', 'Cz', 'Pz'):
            for group, nights in groups.items():
                def of(o):
                    d = o['spindles']
                    return d[(d['channel'] == c) & (d['stage'] == s)] if len(d) else d
                minutes = lambda o: minutes_of(o, c, s)
                rows.append({'stage': s, 'channel': c, 'nights': group,
                             'per min': _summary(per_night(nights, lambda o: len(of(o)) / minutes(o)
                                                           if minutes(o) >= MIN_MINUTES else None)),
                             'PTP µV': _summary(per_night(nights, lambda o: of(o)['ptp_uV'].median()
                                                          if len(of(o)) else None)),
                             'Hz': _summary(per_night(nights, lambda o: of(o)['freq_hz'].median()
                                                      if len(of(o)) else None))})
    return pd.DataFrame(rows)


def comparison_figure(groups, path, channel='F3'):
    """The spectra, the waves per minute by PTP, Muehlroth's average waves, the shapes and the depth along the scalp:
    the real nights (black, median and quartiles), each group of simulated nights in its colour."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colours = dict(zip(groups, ['#0b0b0b', '#2a78d6', '#eb6834', '#1baf7a', '#e87ba4']))
    fig, ax = plt.subplots(5, 5, figsize=(22, 21), layout='constrained')

    def band(a, x, values, group):
        if len(values) == 0:
            return
        a.fill_between(x, np.nanpercentile(values, 25, 0), np.nanpercentile(values, 75, 0), color=colours[group],
                       alpha=0.18, lw=0)
        a.plot(x, np.nanmedian(values, 0), color=colours[group], lw=1.6, label=group)

    edges = np.arange(10, 300, 10)
    for j, s in enumerate(STAGES):
        for group, nights in groups.items():
            f = nights[0]['f']
            keep = (f > 0) & (f <= 50)
            band(ax[0, j], f[keep], per_night(nights, lambda o: o['psd'][(s, channel)][0][keep]
                                              if (s, channel) in o['psd'] else None), group)
            band(ax[1, j], edges[:-1] + 5, np.maximum(per_night(
                nights, lambda o: np.histogram(waves_of(o, channel, s)['ptp_uV'], edges)[0] / minutes_of(o, channel, s)
                if minutes_of(o, channel, s) >= MIN_MINUTES else None), 1e-2), group)
        ax[0, j].set(xscale='log', yscale='log', ylim=(1e-2, 3e3), title=f'{s}: PSD on {channel} (µV²/Hz)')
        ax[1, j].set(yscale='log', ylim=(1e-2, 40), title=f'{s}: waves per min and 10 µV of PTP')
        ax[1, j].axvline(75, lw=0.7, ls=':', c='0.5')
    for j, (s, k) in enumerate((('N2', (75, 110)), ('N2', (150, 400)), ('N3', (75, 110)), ('N3', (110, 150)),
                                ('N3', (150, 400)))):
        for group, nights in groups.items():
            t = nights[0]['locked'][0]
            band(ax[2, j], t, per_night(nights, lambda o: o['locked'][1][(s, k)][1] if (s, k) in o['locked'][1]
                                        else None), group)
        ax[2, j].set(xlim=(-1, 1.5), title=f'Muehlroth waves, {s}, PTP {k[0]}-{k[1]} µV')
        ax[2, j].axhline(0, lw=0.5, c='0.6')
    shapes = (('neg_dur_s', np.arange(0, 1.5, 0.05)), ('period_s', np.arange(0, 2.6, 0.1)),
              ('ratio', np.arange(0, 3, 0.1)), ('trough_pos', np.arange(0, 1.01, 0.05)),
              ('iti', np.arange(0, 10, 0.25)))
    for j, (column, e) in enumerate(shapes):
        for s, style in (('N2', ':'), ('N3', '-')):
            for group, nights in groups.items():
                def histogram(o):
                    w = waves_of(o, channel, s, low=75)
                    x = np.diff(np.sort(w['neg_peak_s'])) if column == 'iti' else w[column]
                    return np.histogram(x, e)[0] / max(len(x), 1) if len(x) >= 20 else None
                values = per_night(nights, histogram)
                if len(values):
                    ax[3, j].plot(e[:-1] + np.diff(e) / 2, np.median(values, 0), color=colours[group], ls=style,
                                  label=f'{group} {s}')
        ax[3, j].set_title(('interval to the next wave (s)' if column == 'iti' else column) + ', PTP ≥ 75 µV')
    for j, s in enumerate(('N2', 'N3')):
        for group, nights in groups.items():
            values = per_night(nights, lambda o: [o['scalp'][s]['mean_map'][o['names'].index(c)]
                                                  / o['scalp'][s]['mean_map'][o['names'].index('F3')]
                                                  for c in PROFILE] if s in o['scalp'] else None)
            band(ax[4, j], np.arange(len(PROFILE)), values, group)
        ax[4, j].set_xticks(range(len(PROFILE)), PROFILE)
        ax[4, j].set(ylim=(0, 1.6), title=f'{s}: depth of the waves along the scalp (F3 = 1)')
    for j, s in enumerate(('N1', 'N2', 'N3')):
        a = ax[4, 2 + j]
        width = 0.8 / len(groups)
        for k, (group, nights) in enumerate(groups.items()):
            values = [np.median(per_night(nights, lambda o: len(o['methods'][(o['methods']['method'] == m)
                                                                             & (o['methods']['stage'] == s)])
                                          / minutes_of(o, channel, s) if minutes_of(o, channel, s) >= MIN_MINUTES
                                          else None)) for m in METHODS]
            a.bar(np.arange(len(METHODS)) + k * width, values, width, color=colours[group], label=group)
        a.set_xticks(np.arange(len(METHODS)) + 0.4 - width / 2, ['Carrier', 'Inv. top', 'Arthur', 'Andrillon',
                                                                  'Muehlroth'], fontsize=8)
        a.set_title(f'{s}: waves per min kept by each method ({channel})')
    ax[0, 0].legend()
    ax[3, 0].legend(fontsize=7)
    fig.savefig(path, dpi=60)
    plt.close(fig)


def compare(work, names, half='adjust'):
    ids = halves(participants(work))[half]
    groups = {f'real ({half}, {len(ids)})': load(work, 'real', ids)}
    for name in names:
        found = sorted(p.stem for p in (Path(work) / 'sim').glob(f'{name}_*.pkl'))
        groups[name] = load(work, 'sim', found)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    print(f'Participants ({half}): {", ".join(ids)}')
    print(stage_table(groups).to_string(index=False))
    print(train_table(groups).to_string(index=False))
    print(scalp_table(groups).to_string(index=False))
    print(spindle_table(groups).to_string(index=False))
    path = Path(work) / f'compare_{"_".join(names)}_{half}.png'
    comparison_figure(groups, path)
    print(f'Figure: {path}')


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    keep_awake()
    if command == 'extract':
        anphy, work = sys.argv[2], sys.argv[3]
        Path(work).mkdir(parents=True, exist_ok=True)
        ids = sorted(p.name for p in Path(anphy).iterdir() if (p / f'{p.name}.edf').is_file())
        with ProcessPoolExecutor(3) as pool:
            for result in pool.map(extract_night, [(anphy, work, sid) for sid in ids]):
                print(*result, flush=True)
    elif command == 'measure':
        anphy, work = sys.argv[2], sys.argv[3]
        with ProcessPoolExecutor(3) as pool:
            for result in pool.map(measure_real, [(anphy, work, sid) for sid in participants(work)]):
                print(*result, flush=True)
    elif command == 'simulate':
        work, name, source = sys.argv[2], sys.argv[3], sys.argv[4]
        nights = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        with ProcessPoolExecutor(4) as pool:
            for result in pool.map(measure_simulated, [(work, name, source, seed) for seed in range(1, nights + 1)]):
                print(*result, flush=True)
    elif command == 'fit-noise':
        fit_noise(sys.argv[2], sys.argv[3], sys.argv[4])
    elif command == 'compare':
        compare(sys.argv[2], sys.argv[3].split(','), sys.argv[4] if len(sys.argv) > 4 else 'adjust')
    else:
        print(__doc__)
