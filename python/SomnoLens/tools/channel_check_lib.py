"""Checks of the channels a recording gives to the tools: they warn, they never decide or correct anything. Every format
(read through recording_lib), no torch, so tools 0, 3bis, 6 and 7 can import it.

- channel_quality_warnings: an EEG electrode, a mastoid or an EOG that is noisy or dead during the recording. A bad
  mastoid is the worst case: C3-M2 = C3 - M2, so all the noise of M2 enters every derivation that uses it, with no visible
  sign of where it comes from. The impedance measured before the recording is not enough: a channel can be bad with a
  good impedance. The comparison with the median channel leaves out the epochs that hold no signal (compared_with_median,
  also tool 6's quality_lib.compare_channels).
- context_amplitude_warnings: an ECG or a chin EMG whose amplitude is far from the physiological range. It usually means
  an input with its own gain (an auxiliary input behind an adapter) that the file does not declare. YASA's EMG features
  are absolute amplitudes, so such a gain changes its scoring. The factor given is an order of magnitude only.
- context_gain_advice: tool 2's line on that amplitude, from the first recordings of a channel configuration, which
  proposes the factor its 'Divide by' field corrects (edf_io_lib.context_gain).
- Near-identical channels (page 6bis): two EEG electrodes that record the same signal, by their electrical distance
  (epoch_distances_uV2, near_identical_shares, identical_groups), and which member of a group records its own site
  (host_roles). Their amplitude and their impedance can be normal: no other check sees them.

A context channel is judged after the correction set in tool 2 (divided by its factor), and the warning says so.
The thresholds come from physiology and were checked on EDF, Curry and BrainVision recordings (SPEC, Channel checks).
"""
import math
import time

import mne
import numpy as np
from scipy import signal

import recording_lib as RL
from edf_io_lib import (HD_CHANNEL_THRESHOLD, context_divisors, context_gain, detect_channel_types,
                        drop_suffix_duplicates)

EPOCH_S = 30
N_EPOCHS = 60             # epochs sampled over the recording for the EEG and EOG check
N_EPOCHS_CONTEXT = 30     # for the ECG and EMG check
BAND_HZ = (0.3, 35.0)     # what the models see of the EEG and EOG
NOISY_RATIO = 3.0         # EEG: standard deviation over 3 times the median EEG channel of the same epoch...
DEAD_RATIO = 0.1          # ...or under 0.1 times it (the electrodes next to the online reference go down to about 0.26)
SHARE = 0.2               # ...on more than 20 % of the sampled epochs
MIN_POOL = 3              # a median EEG channel needs at least 3 channels
EOG_MAX_UV = 100.0        # EOG: median standard deviation over the epochs
FLAT_UV = 1.0             # any channel: standard deviation under 1 uV is flat (no EEG, EOG or EMG is that small)
ECG_RANGE_MV = (0.1, 5.0)       # R wave, peak to peak, at the skin
ECG_TYPICAL_MV = 1.0
HEART_RATE_RANGE = (30, 120)    # beats per minute (median over the sampled epochs)
EMG_MAX_UV = 100.0              # chin EMG, RMS 10-100 Hz without the mains (median over the sampled epochs)
EMG_TYPICAL_UV = 5.0
MAINS_SHARE = 0.5               # the mains (50 or 60 Hz) holding more than half of the power
# Near-identical channels: the electrical distance of two electrodes is the variance of their difference, in uV^2
# (Tenke & Kayser 2001). A gel bridge, a short or an electrode that picks up another site brings it near zero, and the
# reference cancels in the difference. Calibrated on 62- and 32-channel caps and PSG EDF (SPEC §6bis).
SEGMENT_S = 2                   # the distance on 2-s epochs (as MNE's compute_bridged_electrodes)...
IDENTICAL_BAND_HZ = (0.5, 30.0)  # ...filtered 0.5-30 Hz; a 30-s epoch's value = the median of its 15
IDENTICAL_UV2 = 3.0             # near-identical: under 3 uV^2 (two healthy electrodes 3 cm apart stay above)...
IDENTICAL_SHARE = 0.5           # ...on more than half of the epochs holding a signal
HOST_NEIGHBOURS = 4             # the host of a group: the member whose own 4 nearest electrodes the group matches...
HOST_MARGIN = 1.3               # ...the members within 1.3 times the best match are hosts too (two bridged neighbours)...
HOST_BASELINE = 1.5             # ...and the best match is within 1.5 times what a healthy electrode gets from its own


# ---------------------------------------------------------------------------------------------------------
# Signal measures
# ---------------------------------------------------------------------------------------------------------
def sampled_epochs(n_times, sfreq, n=N_EPOCHS):
    """Indexes of n 30-s epochs spread evenly over the recording (all of them in a shorter one)."""
    n_epochs = int(n_times // (EPOCH_S * sfreq))
    if n_epochs < 1:
        return np.array([], dtype=int)
    return np.unique(np.linspace(0, n_epochs - 1, min(n, n_epochs)).astype(int))


def _raise_if_not_numbers(data, epoch):
    """Raise ValueError when `data`, read from the 30-s epoch `epoch` of the recording, holds samples that are not numbers
    (NaN, infinite): a damaged file. recording_lib.check_finite says it of a whole recording; the checks here read only
    their epochs, so they name the first epoch they meet."""
    if not np.isfinite(data).all():
        seconds = int(epoch) * EPOCH_S
        raise ValueError(f'samples that are not numbers (NaN or infinite) in the epoch starting at '
                         f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}: the file is probably damaged, '
                         'copy it again from its source')


def epoch_std_uV(raw, picks, epochs):
    """(n epochs, n channels) standard deviation in uV of the channels `picks` of `raw` (lazy or loaded), each 30-s epoch
    filtered 0.3-35 Hz on its own."""
    sfreq = raw.info['sfreq']
    sos = signal.butter(4, [BAND_HZ[0], min(BAND_HZ[1], sfreq / 2 - 1)], btype='band', fs=sfreq, output='sos')
    n = int(round(EPOCH_S * sfreq))
    stds = np.zeros((len(epochs), len(picks)))
    for k, epoch in enumerate(epochs):
        data = raw.get_data(picks=picks, start=int(epoch) * n, stop=int(epoch) * n + n) * 1e6
        _raise_if_not_numbers(data, epoch)
        stds[k] = signal.sosfiltfilt(sos, data, axis=1).std(axis=1)
    return stds


def compared_with_median(stds, pool):
    """(noisy share, dead share, number of epochs compared): per column of `stds`, the share of the epochs where the
    channel is over NOISY_RATIO, or under DEAD_RATIO, times the median of the `pool` columns of the same epoch. An epoch
    whose median channel is under FLAT_UV holds no signal and is left out: the shares count the other epochs (NaN when
    none is left). None when the pool is too small."""
    if len(pool) < MIN_POOL:
        return None
    median = np.median(stds[:, pool], axis=1)
    # The end of a night after the electrodes are removed: every channel at numerical zero (or one bit of the converter),
    # so the ratio of two rounding noises would count noisy or dead epochs at random.
    has_signal = median >= FLAT_UV
    n_compared = int(has_signal.sum())
    if n_compared == 0:
        return np.full(stds.shape[1], np.nan), np.full(stds.shape[1], np.nan), 0
    ratio = stds[has_signal] / median[has_signal, None]
    return (ratio > NOISY_RATIO).mean(axis=0), (ratio < DEAD_RATIO).mean(axis=0), n_compared


def ecg_amplitude_uV(x_uV, sfreq):
    """(median R wave peak to peak in uV, heart rate per minute) of one ECG epoch, or (nan, nan) when fewer than 5 beats
    are found. Beats are found on the 5-30 Hz band (the QRS), measured on the 1-40 Hz band."""
    detect = signal.sosfiltfilt(signal.butter(4, [5, min(30, sfreq / 2 - 1)], btype='band', fs=sfreq, output='sos'), x_uV)
    shape = signal.sosfiltfilt(signal.butter(4, [1, min(40, sfreq / 2 - 1)], btype='band', fs=sfreq, output='sos'), x_uV)
    peaks, _ = signal.find_peaks(np.abs(detect), height=0.5 * np.percentile(np.abs(detect), 99.5),
                                 distance=int(0.35 * sfreq))
    if len(peaks) < 5:
        return np.nan, np.nan
    half = int(0.06 * sfreq)
    p2p = [np.ptp(shape[max(p - half, 0):p + half]) for p in peaks]
    return float(np.median(p2p)), float(60 * sfreq / np.median(np.diff(peaks)))


def emg_rms_uV(x_uV, sfreq, mains=50.0):
    """RMS in uV of a chin EMG epoch on 10-100 Hz, the mains and its first harmonic notched out."""
    y = signal.sosfiltfilt(signal.butter(4, [10, min(100, sfreq / 2 - 1)], btype='band', fs=sfreq, output='sos'), x_uV)
    for f0 in (mains, 2 * mains):
        if f0 < sfreq / 2 - 2:
            b, a = signal.iirnotch(f0, 15, fs=sfreq)
            y = signal.filtfilt(b, a, y)
    return float(np.sqrt(np.mean(y ** 2)))


def mains_share(x_uV, sfreq):
    """(share of the 1-100 Hz power within 1 Hz of the mains, mains frequency): 50 or 60 Hz, whichever holds more."""
    freqs, power = signal.welch(x_uV, fs=sfreq, nperseg=int(min(len(x_uV), 4 * sfreq)))
    band = (freqs >= 1) & (freqs <= min(100, sfreq / 2))
    total = power[band].sum()
    if total <= 0:
        return 0.0, 50
    shares = {f0: power[band & (np.abs(freqs - f0) <= 1)].sum() / total for f0 in (50, 60) if f0 < sfreq / 2}
    if not shares:
        return 0.0, 50
    f0 = max(shares, key=shares.get)
    return float(shares[f0]), f0


def decade(value):
    """The power of ten nearest to `value` on a log scale: 72 -> 100, 0.03 -> 0.01 (an order of magnitude)."""
    return 10.0 ** round(math.log10(value))


def factor_text(value):
    """A factor as the user types it: 100, 1000000 (an undeclared unit read as volts), 0.5; never 1e+06."""
    return f'{value:.10g}'


def divided_text(divide_by):
    """' after the correction set in tool 2 (divided by 100)', or '' without a correction."""
    return f' after the correction set in tool 2 (divided by {factor_text(divide_by)})' if divide_by != 1 else ''


# ---------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------
def _read(path, originals):
    """The channels `originals` (names in the file) opened lazily, without the online reference (a flat channel in the
    data as recorded), and {original name: name in the Raw} for those found (MNE renames duplicated names with -0)."""
    raw = RL.read_raw(path, include=list(dict.fromkeys(originals)), add_online_reference=False)
    raw, _ = drop_suffix_duplicates(raw)
    names = set(raw.ch_names)
    found = {}
    for orig in originals:
        if orig in names:
            found[orig] = orig
        elif f'{orig}-0' in names:
            found[orig] = f'{orig}-0'
    return raw, found


# ---------------------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------------------
def eeg_pool(path, cfg_entry):
    """The EEG channels of tool 2's configuration (harmonized names) that the median channel is taken from: the remap
    without its EOG names, the channels declared as context channels, and the online reference (a flat channel in the
    data as recorded)."""
    online, _ = RL.online_reference(path)
    context = set((cfg_entry.get('context_channels') or {}).values())
    return [ch for orig, ch in cfg_entry.get('remap', {}).items()
            if orig not in context and orig != online and not RL.EOG_NAME_RE.search(ch)]


def channel_quality_warnings(path, cfg_entry, pool, checked, eog=None):
    """Warnings ([] when there is nothing to say) on the channels a model receives, read as recorded.

    pool = the EEG channels of tool 2's configuration (harmonized names): the median of the comparison. checked =
    {harmonized EEG name: its role, e.g. 'electrode' or 'reference of C3, F3'}. eog = {label: original name}.
    60 epochs of 30 s spread over the recording, filtered 0.3-35 Hz. An EEG channel is compared with the median EEG
    channel of the same epoch, so a movement that disturbs every channel does not count: noisy when its standard
    deviation exceeds 3 times that median on more than 20 % of the epochs, dead under 0.1 times. An epoch whose median
    channel is under 1 uV holds no signal and is left out of that comparison (compared_with_median). With fewer than 3
    EEG channels, or no epoch holding a signal, there is no median: only a flat channel is said. The EOG, which eye
    movements make unlike the EEG: noisy when its median standard deviation exceeds 100 uV, flat under 1 uV on more than
    20 % of the epochs, after the correction set in tool 2 (edf_io_lib.context_gain)."""
    eog = eog or {}
    inverse = {target: orig for orig, target in cfg_entry.get('remap', {}).items()}
    eeg = [ch for ch in dict.fromkeys(list(pool) + list(checked)) if ch in inverse]
    raw, found = _read(path, [inverse[ch] for ch in eeg] + list(eog.values()))
    epochs = sampled_epochs(raw.n_times, raw.info['sfreq'])
    columns = [(ch, found[inverse[ch]]) for ch in eeg if inverse[ch] in found]
    columns += [(label, found[orig]) for label, orig in eog.items() if orig in found]
    if not len(epochs) or not columns:
        return []
    stds = epoch_std_uV(raw, [name for _, name in columns], epochs)
    index = {key: i for i, (key, _) in enumerate(columns)}
    divisors = context_divisors(cfg_entry)
    for label, orig in eog.items():
        if label in index and orig in divisors:
            stds[:, index[label]] /= divisors[orig]
    n = len(epochs)
    shares = compared_with_median(stds, [index[ch] for ch in pool if ch in index])
    compared = f'{n} epochs spread over the recording'
    if shares is not None and shares[2] < n:
        compared = f'the {shares[2]} epochs holding a signal, of {n} spread over the recording'

    warnings = []
    for ch, role in checked.items():
        if ch not in index:
            continue
        i = index[ch]
        flat = (stds[:, i] < FLAT_UV).mean()
        if shares is not None and shares[0][i] > SHARE:
            warnings.append(f'{ch} ({role}): noisy on {shares[0][i]:.0%} of {compared} '
                            f'(standard deviation over {NOISY_RATIO:g} times the median EEG channel)')
        elif shares is not None and shares[1][i] > SHARE:
            warnings.append(f'{ch} ({role}): nearly flat on {shares[1][i]:.0%} of {compared} '
                            f'(standard deviation under {DEAD_RATIO:g} times the median EEG channel): disconnected?')
        elif flat > SHARE:
            warnings.append(f'{ch} ({role}): flat on {flat:.0%} of {n} epochs spread over the recording '
                            f'(standard deviation under {FLAT_UV:g} uV): disconnected?')
    for label, orig in eog.items():
        if label not in index:
            continue
        sd = stds[:, index[label]]
        after = divided_text(divisors.get(orig, 1.0))
        if np.median(sd) > EOG_MAX_UV:
            warnings.append(f'{label} ({orig}): median standard deviation of {np.median(sd):.0f} uV over {n} epochs{after} '
                            f'(an EOG stays under {EOG_MAX_UV:g} uV): noisy')
        elif (sd < FLAT_UV).mean() > SHARE:
            warnings.append(f'{label} ({orig}): flat on {(sd < FLAT_UV).mean():.0%} of {n} epochs{after} (standard '
                            f'deviation under {FLAT_UV:g} uV): disconnected?')
    return warnings


def context_amplitude(path, orig, role, divide_by=1.0):
    """The amplitude of one context channel `orig` (`role` 'ecg' or 'emg') on 30 epochs spread over the recording, the
    signal divided by `divide_by` first (tool 2's correction): {'ecg_mV': median R wave peak to peak, 'rate': heart rate
    per minute} or {'emg_uV': median RMS 10-100 Hz without the mains}, with 'mains_share' and 'mains'. None when the
    channel is not in the recording or the recording is shorter than one epoch."""
    return context_amplitudes(path, {role: orig}, {role: divide_by})[role]


def context_amplitudes(path, wanted, divisors=None):
    """context_amplitude of several context channels of one recording: {role: measures, or None}. `wanted` = {role ('ecg'
    or 'emg'): name in the recording}, `divisors` = {role: divide by} (1 when absent). A BrainVision or Curry recording is
    opened once for all of them (opening a Curry recording loads its whole file). An EDF is opened once per channel: its
    channels may have different rates, and one read would bring them all to the fastest one."""
    divisors = divisors or {}
    if RL.file_format(path) == 'edf':
        groups = [{role: orig} for role, orig in wanted.items()]
    else:
        groups = [dict(wanted)]
    measures = {}
    for group in groups:
        try:
            raw, found = _read(path, list(group.values()))
        except ValueError:      # none of the channels asked for in the file (the BrainVision reader says so)
            raw, found = None, {}
        for role, orig in group.items():
            measures[role] = (_context_measures(raw, found[orig], role, divisors.get(role, 1.0))
                              if orig in found else None)
    return measures


def _context_measures(raw, name, role, divide_by):
    """context_amplitude's measures of the channel `name` of `raw` (None: the recording is shorter than one epoch)."""
    sfreq = raw.info['sfreq']
    n = int(round(EPOCH_S * sfreq))
    epochs = sampled_epochs(raw.n_times, sfreq, N_EPOCHS_CONTEXT)
    if not len(epochs):
        return None
    sigs = [raw.get_data(picks=[name], start=int(e) * n, stop=int(e) * n + n)[0] * 1e6 / divide_by
            for e in epochs]
    for e, s in zip(epochs, sigs):
        _raise_if_not_numbers(s, e)
    if role == 'ecg':
        values = np.array([ecg_amplitude_uV(s, sfreq) for s in sigs], dtype=float)
        if np.isnan(values[:, 1]).all():
            measures = {'ecg_mV': np.nan, 'rate': np.nan}
        else:
            measures = {'ecg_mV': np.nanmedian(values[:, 0]) / 1000, 'rate': np.nanmedian(values[:, 1])}
    else:
        measures = {'emg_uV': float(np.median([emg_rms_uV(s, sfreq) for s in sigs]))}
    measures['mains_share'], measures['mains'] = mains_share(np.concatenate(sigs), sfreq)
    return measures


def context_amplitude_warnings(path, cfg_entry, roles=('ecg', 'emg')):
    """Warnings ([] when there is nothing to say) on tool 2's context channels `roles` ('ecg', 'emg'), from 30 epochs
    spread over the recording, after the correction set in tool 2 (edf_io_lib.context_gain). ECG: R waves outside 0.1-5
    mV peak to peak, or no heart rate in 30-120 per minute (then it does not look like an ECG). Chin EMG: RMS 10-100 Hz
    without the mains over 100 uV. Both: the mains holding more than half of the power. An amplitude out of range comes
    with its factor to the typical value (1 mV, 5 uV), rounded to a power of ten: an order of magnitude, to be confirmed
    on the hardware."""
    ctx = cfg_entry.get('context_channels') or {}
    wanted = {role: ctx.get(role) for role in roles if ctx.get(role)}
    if not wanted:
        return []
    gains = context_gain(cfg_entry)
    measured = context_amplitudes(path, wanted, gains)
    warnings = []
    for role, orig in wanted.items():
        measures = measured[role]
        if measures is None:
            continue
        name = 'ECG' if role == 'ecg' else 'chin EMG'
        after = divided_text(gains.get(role, 1.0))
        if role == 'ecg':
            amplitude_mV, rate = measures['ecg_mV'], measures['rate']
            if np.isnan(rate) or not HEART_RATE_RANGE[0] <= rate <= HEART_RATE_RANGE[1]:
                found_rate = 'no regular beat found' if np.isnan(rate) else f'heart rate {rate:.0f} per minute'
                warnings.append(f'{name} ({orig}): does not look like an ECG ({found_rate})')
            elif not ECG_RANGE_MV[0] <= amplitude_mV <= ECG_RANGE_MV[1]:
                times = factor_text(decade(amplitude_mV / ECG_TYPICAL_MV))
                warnings.append(f'{name} ({orig}): R waves of {amplitude_mV:.3g} mV peak to peak{after}, about '
                                f'{times} times the usual {ECG_TYPICAL_MV:g} mV '
                                f'(expected {ECG_RANGE_MV[0]:g}-{ECG_RANGE_MV[1]:g} mV): the gain of its input may '
                                'differ from the one the file declares (order of magnitude, to confirm on the hardware)')
        else:
            rms = measures['emg_uV']
            if rms > EMG_MAX_UV:
                times = factor_text(decade(rms / EMG_TYPICAL_UV))
                warnings.append(f'{name} ({orig}): RMS of {rms:.0f} uV on 10-100 Hz{after}, about '
                                f'{times} times the usual {EMG_TYPICAL_UV:g} uV (expected up to '
                                f'{EMG_MAX_UV:g} uV): the gain of its input may differ from the one the file declares '
                                '(order of magnitude, to confirm on the hardware)')
        if measures['mains_share'] > MAINS_SHARE:
            warnings.append(f'{name} ({orig}): the mains ({measures["mains"]} Hz) holds {measures["mains_share"]:.0%} '
                            'of its power on 1-100 Hz')
    return warnings


def context_gain_advice(role, label, orig, measures, divide_by=1.0):
    """Tool 2's line on the amplitude of one context channel of a channel configuration: (kind, text), kind 'ok', 'warn'
    or 'info' (ui_lib.msg). `measures` = context_amplitude of the first recordings of the configuration, read as recorded
    (None for a recording without the channel), `divide_by` = the value of its 'Divide by' field. Out of the expected
    range, it proposes the factor that brings the median recording to the usual amplitude (a power of ten, so the gain
    of an adapter such as BIP2AUX, 100, comes out as it is); it never sets the field itself."""
    if role == 'ecg':
        values = [m['ecg_mV'] / divide_by for m in measures if m is not None and np.isfinite(m['ecg_mV'])]
        unit, expected, typical, what = 'mV', ECG_RANGE_MV, ECG_TYPICAL_MV, 'R waves of'
        usual = f'{ECG_RANGE_MV[0]:g}-{ECG_RANGE_MV[1]:g} mV'
    else:
        values = [m['emg_uV'] / divide_by for m in measures if m is not None and np.isfinite(m['emg_uV'])]
        unit, expected, typical, what = 'uV', (0.0, EMG_MAX_UV), EMG_TYPICAL_UV, 'RMS of'
        usual = f'up to {EMG_MAX_UV:g} uV'
    n = sum(1 for m in measures if m is not None)
    if not values:
        reason = 'no regular beat found' if role == 'ecg' and n else 'not in these recordings'
        return 'info', f'{label} ({orig}): amplitude not checked ({reason}).'
    lo, hi = min(values), max(values)
    span = f'{lo:.3g}' if np.isclose(lo, hi, rtol=0.05) else f'{lo:.3g}-{hi:.3g}'
    divided = f' divided by {factor_text(divide_by)}' if divide_by != 1 else ''
    out = [v for v in values if not expected[0] <= v <= expected[1]]
    if not out:
        return 'ok', f'{label} ({orig}){divided}: {what} {span} {unit} in {len(values)} recording(s) (usual: {usual}).'
    factor = decade(float(np.median(values)) / typical)
    if factor == 1:            # out of range, yet not a power of ten away from the usual value: no factor to propose
        return 'warn', (f'{label} ({orig}){divided}: {what} {span} {unit} in {len(out)}/{len(values)} recording(s) '
                        f'(usual: {usual}).')
    if factor == 1e6:          # a unit the file does not declare (EDF dimension '?'): MNE reads the values as volts
        cause = 'its unit may be missing from the file (the values read as volts)'
    else:
        cause = 'its input may have a gain the file does not declare (an adapter such as BIP2AUX amplifies by 100)'
    return 'warn', (f'{label} ({orig}){divided}: {what} {span} {unit} in {len(out)}/{len(values)} recording(s), about '
                    f'{factor_text(factor)} times the usual {typical:g} {unit}: {cause}. '
                    f'Set Divide by to {factor_text(divide_by * factor)}?')


# ---------------------------------------------------------------------------------------------------------
# Near-identical channels (page 6bis)
# ---------------------------------------------------------------------------------------------------------
def eeg_channel_names(names, transducers):
    """The EEG channels of `names`, by the toolkit's rule (transducer type OR name, edf_io_lib.detect_channel_types): the
    only ones the near-identical check compares. Never an EOG, EMG or ECG: a leg or chin EMG holds almost nothing on
    0.5-30 Hz, so two of them are close without being identical."""
    types = detect_channel_types(names, transducers)
    return [ch for ch in names if types.get(ch) == 'EEG']


def epoch_distances_uV2(raw, picks, epochs, progress=None):
    """(distances, stds) of the channels `picks` of `raw` (lazy or loaded), one row per 30-s epoch of `epochs`, the
    recording read once for both.
    distances (n epochs, n pairs, float32): the electrical distance in uV^2 of every pair, in the order of
    np.triu_indices(len(picks), 1). Each 30-s epoch is filtered 0.5-30 Hz on its own and cut into 2-s epochs; its value
    is the median of their distances. stds (n epochs, n channels): the standard deviation on 0.3-35 Hz, as epoch_std_uV,
    which tells the epochs holding a signal. progress(done, total) is called at most every half second, and at the end."""
    sfreq = raw.info['sfreq']
    sos_std = signal.butter(4, [BAND_HZ[0], min(BAND_HZ[1], sfreq / 2 - 1)], btype='band', fs=sfreq, output='sos')
    sos = signal.butter(4, [IDENTICAL_BAND_HZ[0], min(IDENTICAL_BAND_HZ[1], sfreq / 2 - 1)], btype='band', fs=sfreq,
                        output='sos')
    n = int(round(EPOCH_S * sfreq))
    seg = int(round(SEGMENT_S * sfreq))
    upper = np.triu_indices(len(picks), 1)
    distances = np.zeros((len(epochs), len(upper[0])), dtype=np.float32)
    stds = np.zeros((len(epochs), len(picks)))
    last = time.monotonic()
    for k, epoch in enumerate(epochs):
        data = raw.get_data(picks=picks, start=int(epoch) * n, stop=int(epoch) * n + n) * 1e6
        _raise_if_not_numbers(data, epoch)
        stds[k] = signal.sosfiltfilt(sos_std, data, axis=1).std(axis=1)
        if len(picks) > 1:
            filtered = signal.sosfiltfilt(sos, data, axis=1)
            per_segment = []
            for start in range(0, n - seg + 1, seg):
                cov = np.cov(filtered[:, start:start + seg], bias=True)
                var = np.diag(cov)
                per_segment.append((var[:, None] + var[None, :] - 2 * cov)[upper])    # var(a - b)
            distances[k] = np.median(per_segment, axis=0)
        if progress is not None and (time.monotonic() - last >= 0.5 or k == len(epochs) - 1):
            progress(k + 1, len(epochs))
            last = time.monotonic()
    return distances, stds


def near_identical_shares(distances, stds, cutoff=IDENTICAL_UV2):
    """(shares, number of epochs compared): per pair (column of `distances`), the share of the epochs holding a signal
    whose distance is under `cutoff` uV^2. An epoch whose median channel is under FLAT_UV holds no signal and is left out,
    as in compared_with_median: at the flat end of a night every distance is near zero. NaN shares when none is left."""
    has_signal = np.median(stds, axis=1) >= FLAT_UV
    n_compared = int(has_signal.sum())
    if n_compared == 0:
        return np.full(distances.shape[1], np.nan), 0
    return (distances[has_signal] < cutoff).mean(axis=0), n_compared


def shares_by_third(distances, stds, cutoff=IDENTICAL_UV2):
    """(3, n pairs): near_identical_shares in each third of the epochs holding a signal. It shows a bridge that appears
    during the night (sweat, a pillow); it never decides (a third alone alerted healthy neighbours)."""
    has_signal = np.where(np.median(stds, axis=1) >= FLAT_UV)[0]
    out = np.full((3, distances.shape[1]), np.nan)
    for i, part in enumerate(np.array_split(has_signal, 3)):
        if len(part):
            out[i] = (distances[part] < cutoff).mean(axis=0)
    return out


def median_distances(distances, stds):
    """Per pair, the median distance over the epochs holding a signal (NaN when none does)."""
    has_signal = np.median(stds, axis=1) >= FLAT_UV
    if not has_signal.any():
        return np.full(distances.shape[1], np.nan)
    return np.median(distances[has_signal], axis=0)


def square(values, n):
    """The (n, n) symmetric matrix of a per-pair vector in np.triu_indices(n, 1) order, NaN on the diagonal."""
    out = np.full((n, n), np.nan)
    upper = np.triu_indices(n, 1)
    out[upper] = values
    out[upper[1], upper[0]] = values
    return out


def identical_groups(names, alerted):
    """The groups of near-identical channels, `alerted` = per pair (np.triu_indices(len(names), 1) order) True when
    near-identical. A chain is one group (A-B and B-C make A, B, C). Each group in the order of `names`, the groups in the
    order of their first channel."""
    upper = np.triu_indices(len(names), 1)
    linked = {i: set() for i in range(len(names))}
    for i, j, near in zip(upper[0], upper[1], alerted):
        if near:
            linked[i].add(j)
            linked[j].add(i)
    groups, seen = [], set()
    for first in range(len(names)):
        if first in seen or not linked[first]:
            continue
        group, todo = set(), [first]
        while todo:
            i = todo.pop()
            if i not in group:
                group.add(i)
                todo.extend(linked[i] - group)
        seen |= group
        groups.append([names[i] for i in sorted(group)])
    return groups


def healthy_channels(names, shares, bad=()):
    """The channels a group is compared with to find its host: in no near-identical pair, not even partly (under the
    cutoff on more than SHARE of the epochs: a neighbour that partly carries a group's signal makes any member near it
    look like the host), and not in `bad` (noisy or nearly flat against the median channel). `shares` =
    near_identical_shares, in np.triu_indices(len(names), 1) order."""
    upper = np.triu_indices(len(names), 1)
    partly = set()
    for i, j, share in zip(upper[0], upper[1], shares):
        if share > SHARE:
            partly.update((names[i], names[j]))
    return [ch for ch in names if ch not in partly and ch not in set(bad)]


def channel_positions(raw, names):
    """{name: position in metres, or None}: the position the file gives (BrainVision [Coordinates], Curry .dpo), else the
    standard 10-05 position of the name (an EDF cap), else None (a derivation such as C4-F3, an unknown name)."""
    montage = raw.get_montage()
    own = montage.get_positions()['ch_pos'] if montage is not None else {}
    # 'colin27_1005' = the former 'standard_1005' (same 343 positions), renamed in MNE 1.13
    standard = {ch.upper(): xyz for ch, xyz in
                mne.channels.make_standard_montage('colin27_1005').get_positions()['ch_pos'].items()}
    out = {}
    for ch in names:
        xyz = own.get(ch)
        if xyz is None or not np.all(np.isfinite(xyz)) or not np.any(xyz):     # (0, 0, 0): a channel without a position
            xyz = standard.get(ch.upper())
        out[ch] = None if xyz is None else np.asarray(xyz, dtype=float)
    return out


def host_roles(groups, names, positions, distance_matrix, healthy, n_neighbours=HOST_NEIGHBOURS, margin=HOST_MARGIN,
               baseline_factor=HOST_BASELINE):
    """({channel: (role, own_uV2)}, baseline_uV2): which member of each group records its own site.

    distance_matrix = (n, n) median distances in the order of `names` (square(median_distances(...))), positions =
    channel_positions, healthy = healthy_channels. own_uV2 of a member = the median distance of
    the group to the n_neighbours nearest healthy electrodes of that member; baseline = the same for a healthy electrode
    and its own nearest. Roles: 'host' (the group matches its neighbours: within `margin` times the best member or under
    the baseline, the best within `baseline_factor` times the baseline), 'carried' (the group matches another member's
    site, and its own neighbours worse than the baseline: it does not record its own), 'undecided' (every member
    matches, their neighbourhoods overlapping or the signal a mixture, or none does),
    'unknown' (no position, or not more than HD_CHANNEL_THRESHOLD healthy electrodes with one: a PSG, or a cap mostly in
    groups)."""
    index = {ch: i for i, ch in enumerate(names)}
    placed = [ch for ch in names if ch in healthy and positions.get(ch) is not None]
    roles = {}
    if len(placed) <= HD_CHANNEL_THRESHOLD:
        for group in groups:
            roles.update({ch: ('unknown', np.nan) for ch in group})
        return roles, np.nan

    def nearest(ch):
        others = [o for o in placed if o != ch]
        far = [np.linalg.norm(positions[ch] - positions[o]) for o in others]
        return [others[k] for k in np.argsort(far)[:n_neighbours]]

    baseline = float(np.median([distance_matrix[index[ch], index[o]] for ch in placed for o in nearest(ch)]))
    for group in groups:
        own = {}
        for m in group:
            if positions.get(m) is None:
                roles[m] = ('unknown', np.nan)
                continue
            hood = nearest(m)
            own[m] = float(np.median([np.median([distance_matrix[index[g], index[o]] for o in hood]) for g in group]))
        if not own:
            continue
        best = min(own.values())
        # a host: the group matches its neighbours within `margin` of the best member, or at least as well as a healthy
        # electrode's neighbours match it (two bridged neighbours both record their own site)
        hosts = [m for m in own if own[m] <= margin * best or own[m] <= baseline]
        if best > baseline_factor * baseline or len(hosts) == len(own):
            roles.update({m: ('undecided', own[m]) for m in own})
        else:
            roles.update({m: ('host' if m in hosts else 'carried', own[m]) for m in own})
    return roles, baseline
