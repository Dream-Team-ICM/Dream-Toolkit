"""What separates a participant's params sidecar from the run's settings in tools/preprocessing_lib.py (tool 7's question
when Skip is ticked), and the channels the editor starts with for a participant already processed."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import preprocessing_lib as PL     # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.tool7]

SIDECAR = {
    'file_id': 'p', 'sfreq_hz': 256.0, 'epoch_length_s': 30, 'channels': ['C3', 'O1'], 'bad_channels': ['Fp1'],
    'custom_stages': [], 'methods_run': ['amplitude', 'gradient', 'flat', '1f_r2', '1f_error', 'event'],
    'resample': {'applied': False, 'target_freq_hz': None},
    'filter': {'applied': True, 'l_freq_hz': 0.1, 'h_freq_hz': 50.0, 'phase': 'zero'},
    'notch': {'applied': True, 'freq_hz': 50.0},
    'rejection_thresholds': {'amplitude_ptp_uV': {'W': 250.0, 'N2': 300.0}, 'flat_ptp_uV': 1.0,
                             'gradient_uV_per_sample': 100.0, '1f_mae_max': 0.15, '1f_r2_min': 0.95,
                             '1f_fit_range_hz': [2.0, 45.0]},
    'event_rejection': {'applied': True, 'event_types': ['hypopnea', 'plm']},
    'psd_smoothing': {'enabled': True, 'method': 'median+lowess', 'median_span_hz': 1.0, 'lowess_span_hz': 2.0},
    'manual_events': False, 'reference': ['M2'], 'hypnogram_file': 'p_hypno.txt',
}
CURRENT = {key: SIDECAR[key] for key in ('epoch_length_s', 'channels', 'resample', 'filter', 'notch', 'rejection_thresholds',
                                         'event_rejection', 'psd_smoothing', 'manual_events', 'reference', 'hypnogram_file')}
CURRENT['methods_run'] = ['amplitude', 'gradient', 'flat', '1f_r2', '1f_error']     # no event: see settings_differences


def differences(**changes):
    current = copy.deepcopy(CURRENT)
    current.update(changes)
    return PL.settings_differences(SIDECAR, current)


def with_threshold(**changes):
    return dict(copy.deepcopy(CURRENT['rejection_thresholds']), **changes)


def test_same_settings_make_no_difference():
    assert differences() == []


def test_the_correction_of_tool_2_on_the_context_channels_counts():
    # absent on both sides (a sidecar written before the correction existed): nothing compared
    assert differences(context_gain={}) == []
    assert differences(context_gain={'emg': 100.0, 'ecg': 100}) == [
        ('context channels divided by', 'none', 'ecg 100, emg 100')]
    sidecar = dict(SIDECAR, context_gain={'emg': 100.0})
    assert PL.settings_differences(sidecar, dict(copy.deepcopy(CURRENT), context_gain={'emg': 100})) == []


def test_the_event_method_counts_only_through_the_types_asked_for():
    # A file without any of the types has no 'event' in methods_run, under the same settings.
    sidecar = dict(SIDECAR, methods_run=[m for m in SIDECAR['methods_run'] if m != 'event'])
    assert PL.settings_differences(sidecar, copy.deepcopy(CURRENT)) == []
    assert differences(event_rejection={'applied': False, 'event_types': []}) == [('event flagging', 'hypopnea, plm', 'off')]
    assert differences(event_rejection={'applied': True, 'event_types': ['plm']}) == [
        ('event flagging', 'hypopnea, plm', 'plm')]


@pytest.mark.parametrize('changes, row', [
    ({'epoch_length_s': 10}, ('epoch length', '30 s', '10 s')),
    ({'resample': {'applied': True, 'target_freq_hz': 128.0}}, ('resampling', 'off', '128 Hz')),
    ({'filter': {'applied': False, 'l_freq_hz': None, 'h_freq_hz': None, 'phase': None}},
     ('band-pass filter', '0.1-50 Hz, zero', 'off')),
    ({'filter': {'applied': True, 'l_freq_hz': 0.3, 'h_freq_hz': 50.0, 'phase': 'zero'}},
     ('band-pass filter', '0.1-50 Hz, zero', '0.3-50 Hz, zero')),
    ({'notch': {'applied': False, 'freq_hz': None}}, ('notch', '50 Hz', 'off')),
    ({'manual_events': True}, ('manual annotations', 'off', 'on')),
    ({'channels': ['C3']}, ('channels kept', 'C3, O1', 'C3')),
    ({'reference': 'average'}, ('reference', 'M2', 'average')),
    ({'reference': []}, ('reference', 'M2', 'none')),
    ({'hypnogram_file': 'p_other.txt'}, ('hypnogram', 'p_hypno.txt', 'p_other.txt')),
])
def test_each_setting_is_reported_with_both_values(changes, row):
    assert differences(**changes) == [row]


def test_a_channel_the_sidecar_does_not_name_is_not_compared():
    assert differences(channels=['C3', 'M2', 'O1']) == []          # the reference has left the epochs before the sidecar
    assert differences(channels=['C3', 'M2', 'O1', 'Fp1']) == [('channels kept', 'C3, O1', 'C3, Fp1, O1')]


MONTAGE = ['Fp1', 'C3', 'M2', 'O1']      # SIDECAR: C3, O1 kept, Fp1 deselected, M2 the reference


def test_the_montage_of_tool_2_counts_when_given():
    assert differences(montage=MONTAGE) == []
    # Without it (an older caller), nothing of the montage is compared.
    assert differences(montage=None) == []


@pytest.mark.parametrize('montage, rows', [
    # a deselected channel declared as a context channel since: no longer in the montage
    (['C3', 'M2', 'O1'], [('channels no longer in the montage', 'Fp1', 'left out')]),
    # a kept channel gone: its own row, and the channels kept change too
    (['Fp1', 'C3', 'M2'], [('channels kept', 'C3, O1', 'C3'), ('channels no longer in the montage', 'O1', 'left out')]),
    # a channel added to the montage since: never processed
    (['Fp1', 'C3', 'M2', 'O1', 'Pz'], [('channels added to the montage', 'not processed', 'Pz')]),
])
def test_a_channel_that_left_or_joined_the_montage_is_reported(montage, rows):
    channels = [ch for ch in montage if ch in ('C3', 'O1', 'Pz')]
    assert differences(montage=montage, channels=channels) == rows


def test_the_reference_is_never_an_added_channel():
    # M2 has left the epochs before the sidecar is written: in the montage, not named, not added.
    assert differences(montage=MONTAGE, reference=['M2']) == []
    # With another reference, M2 joins the epochs: it is reported with the reference.
    assert differences(montage=MONTAGE, reference='average') == [
        ('channels added to the montage', 'not processed', 'M2'), ('reference', 'M2', 'average')]


def test_a_sidecar_written_before_the_bad_channels_reports_no_added_channel():
    # Before the bads policy a deselected channel was dropped without being named: it would look added.
    sidecar = {key: value for key, value in SIDECAR.items() if key != 'bad_channels'}
    current = dict(copy.deepcopy(CURRENT), montage=MONTAGE)
    assert PL.settings_differences(sidecar, current) == []
    assert PL.settings_differences(sidecar, dict(current, montage=['C3', 'M2'], channels=['C3'])) == [
        ('channels kept', 'C3, O1', 'C3'), ('channels no longer in the montage', 'O1', 'left out')]


def test_the_hypnogram_name_is_compared_without_its_case():
    if Path('A') == Path('a'):        # Windows: the scan finds the file whatever the case of its name
        assert differences(hypnogram_file='P_HYPNO.TXT') == []


@pytest.mark.parametrize('changes, row', [
    ({'flat_ptp_uV': 2.0}, ('flat threshold (µV)', '1', '2')),
    ({'gradient_uV_per_sample': 80.0}, ('gradient threshold (µV/sample)', '100', '80')),
    ({'1f_mae_max': 0.2}, ('1/f error max', '0.15', '0.2')),
    ({'1f_r2_min': 0.9}, ('1/f R² min', '0.95', '0.9')),
    ({'1f_fit_range_hz': [1.0, 40.0]}, ('1/f fit range', '2-45 Hz', '1-40 Hz')),
    ({'amplitude_ptp_uV': {'W': 250.0, 'N2': 350.0}}, ('amplitude threshold N2 (µV)', '300', '350')),
])
def test_a_threshold_is_reported_with_both_values(changes, row):
    assert differences(rejection_thresholds=with_threshold(**changes)) == [row]


def test_a_threshold_counts_only_if_its_method_ran_on_both_sides():
    without_flat = [m for m in CURRENT['methods_run'] if m != 'flat']
    assert differences(methods_run=without_flat, rejection_thresholds=with_threshold(flat_ptp_uV=2.0)) == [
        ('flagging methods', 'amplitude, gradient, flat, 1f_r2, 1f_error', 'amplitude, gradient, 1f_r2, 1f_error')]
    sidecar = dict(SIDECAR, methods_run=['amplitude', 'gradient', 'flat'])
    assert PL.settings_differences(sidecar, dict(CURRENT, methods_run=['amplitude', 'gradient', 'flat'],
                                                 rejection_thresholds=with_threshold(**{'1f_mae_max': 0.5}),
                                                 psd_smoothing={'enabled': False})) == []


def test_a_custom_stage_declared_later_does_not_concern_a_participant():
    ptp = {'W': 250.0, 'N2': 300.0, 'IS': 400.0}
    assert differences(rejection_thresholds=with_threshold(amplitude_ptp_uV=ptp)) == []


def test_the_psd_smoothing_in_words():
    assert differences(psd_smoothing={'enabled': False, 'method': 'lowess', 'median_span_hz': None,
                                      'lowess_span_hz': 2.0}) == [('PSD smoothing', 'median 1 Hz + LOWESS 2 Hz', 'off')]
    assert differences(psd_smoothing={'enabled': True, 'method': 'lowess', 'median_span_hz': None,
                                      'lowess_span_hz': 3.0}) == [
        ('PSD smoothing', 'median 1 Hz + LOWESS 2 Hz', 'LOWESS 3 Hz')]


def test_an_older_sidecar_compares_what_it_holds():
    old = {key: SIDECAR[key] for key in ('file_id', 'channels', 'methods_run', 'resample', 'rejection_thresholds')}
    old['filter'] = {'applied': True, 'l_freq_hz': 0.1, 'h_freq_hz': 50.0}
    # Not held and did not exist: absent = off, the epochs were 30 s long and the band-pass was applied twice.
    assert PL.settings_differences(old, copy.deepcopy(CURRENT)) == [
        ('band-pass filter', '0.1-50 Hz, zero-double', '0.1-50 Hz, zero'),
        ('notch', 'off', '50 Hz'), ('PSD smoothing', 'off', 'median 1 Hz + LOWESS 2 Hz')]
    old_same = dict(old, filter=SIDECAR['filter'], notch=SIDECAR['notch'], psd_smoothing=SIDECAR['psd_smoothing'])
    # Not held, unknown: the events, the manual annotations, the reference and the hypnogram are not compared.
    assert PL.settings_differences(old_same, dict(copy.deepcopy(CURRENT), manual_events=True, reference=[],
                                                  hypnogram_file='other.txt',
                                                  event_rejection={'applied': False, 'event_types': []})) == []


def test_the_band_pass_phase_is_compared():
    # A sidecar without a phase was made before 2026-11-19: forward then backward.
    old = dict(SIDECAR, filter={'applied': True, 'l_freq_hz': 0.1, 'h_freq_hz': 50.0})
    assert PL.settings_differences(old, copy.deepcopy(CURRENT)) == [
        ('band-pass filter', '0.1-50 Hz, zero-double', '0.1-50 Hz, zero')]
    explicit = dict(SIDECAR, filter=dict(SIDECAR['filter'], phase='zero-double'))
    assert PL.settings_differences(explicit, copy.deepcopy(CURRENT)) == [
        ('band-pass filter', '0.1-50 Hz, zero-double', '0.1-50 Hz, zero')]
    # No band-pass on either side: nothing to compare, whatever the phase.
    off = {'applied': False, 'l_freq_hz': None, 'h_freq_hz': None}
    assert PL.settings_differences(dict(SIDECAR, filter=off), dict(copy.deepcopy(CURRENT), filter=dict(off, phase=None))) == []


def test_the_band_pass_is_applied_once_zero_phase():
    """The intended change of 2026-11-19: tool 7's band-pass is MNE's zero-phase FIR, applied once (it was applied forward
    then backward, 'zero-double'). Same signal as MNE's raw.filter with phase='zero', not the former one."""
    import mne
    import numpy as np
    sf = 100.0
    info = mne.create_info(['C3', 'O1'], sf, 'eeg')
    signal = np.random.default_rng(1).normal(0, 2e-5, (2, int(120 * sf)))
    raw = mne.io.RawArray(signal.copy(), info, verbose=False)
    PL.preprocess_raw(raw, 'p', {'ref_channels': []}, False, None, False, None, True, 0.1, 40.0, warn=print)
    assert PL.BANDPASS_PHASE == 'zero'

    def mne_band_pass(phase):
        expected = mne.io.RawArray(signal.copy(), info, verbose=False)
        expected.filter(l_freq=0.1, h_freq=40.0, l_trans_bandwidth='auto', h_trans_bandwidth='auto', filter_length='auto',
                        method='fir', phase=phase, fir_window='hamming', fir_design='firwin', verbose=False)
        return expected.get_data()

    assert np.array_equal(raw.get_data(), mne_band_pass('zero'))
    assert not np.allclose(raw.get_data(), mne_band_pass('zero-double'), rtol=0, atol=1e-9)


def test_the_channels_the_editor_starts_with():
    start = {'Fp1': False, 'C3': True, 'M2': True, 'O1': True}
    # Fp1, flagged by tool 6, was kept in this run; O1 was unticked by hand: the sidecar decides, in the order of `start`.
    # M2, the reference, has left the epochs before the sidecar is written: it stays ticked to be the reference again.
    assert PL.recorded_channels({'channels': ['Fp1', 'C3'], 'bad_channels': ['O1']}, start) == {
        'Fp1': True, 'C3': True, 'M2': True, 'O1': False}
    assert list(PL.recorded_channels({'channels': ['O1', 'C3'], 'bad_channels': []}, start)) == ['Fp1', 'C3', 'M2', 'O1']
    # A channel only the sidecar names has left tool 2's montage (`start`): it is left out, kept or deselected
    # (an EOG declared as a context channel since, MemoAge 2026-12-01).
    assert PL.recorded_channels({'channels': ['C3', 'F4'], 'bad_channels': ['F3']}, {'C3': True, 'O1': True}) == {
        'C3': True, 'O1': True}
    # Nothing recorded: `start` stays.
    assert PL.recorded_channels({}, start) == start


def test_the_recorded_settings_leave_out_what_belongs_to_the_participant():
    settings = PL.recorded_settings(SIDECAR, 'p')
    assert settings['methods'] == ['amplitude', 'gradient', 'flat', '1f_r2', '1f_error']       # no event method
    assert settings['hypnogram_suffix'] == '_hypno.txt'
    assert not {'file_id', 'sfreq_hz', 'channels', 'bad_channels', 'reference', 'custom_stages'} & set(settings)
    # Two participants made with the same settings give the same set.
    other = dict(SIDECAR, file_id='q', channels=['C3'], bad_channels=['O1'], reference=['M1'], hypnogram_file='q_hypno.txt',
                 methods_run=[m for m in SIDECAR['methods_run'] if m != 'event'])
    assert PL.recorded_settings(other, 'q') == settings


def test_the_recorded_settings_of_an_older_sidecar_hold_what_it_has():
    old = {'file_id': 'p', 'methods_run': ['amplitude'], 'filter': SIDECAR['filter']}
    assert PL.recorded_settings(old, 'p') == {'filter': SIDECAR['filter'], 'methods': ['amplitude']}


def test_a_deselected_channel_in_a_recording_without_one_stage():
    # A nap without N3 and a channel unticked: the epochs of the deselected channel used to be refused by MNE
    # ('No matching events found for N3'), in tool 7 and in tool 0's step 6.
    import mne
    import numpy as np
    sf, n_epochs = 100.0, 6
    info = mne.create_info(['C3', 'C4', 'O1'], sf, 'eeg')
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (3, int(n_epochs * 30 * sf))), info, verbose=False)
    raw.info['bads'] = ['O1']
    hypno = np.array(['W', 'W', 'N1', 'N2', 'N2', 'R'])
    hypno_sub, stage_mapping, hypno_vec = PL.hypnogram_epochs(hypno, raw, sf, 1, [], 'nap')
    assert 'N3' in stage_mapping and 'N3' not in set(hypno_sub)
    epochs, n = PL.make_epochs(raw, 30, hypno_sub, hypno_vec, stage_mapping, 'nap')
    bad_names, bad_epochs, order = PL.set_bads_aside(epochs)
    assert bad_names == ['O1'] and epochs.ch_names == ['C3', 'C4'] and n == n_epochs
    PL.put_bads_back(epochs, bad_epochs, bad_names, order)
    assert epochs.ch_names == ['C3', 'C4', 'O1'] and epochs.info['bads'] == ['O1'] and len(epochs) == n_epochs


def test_a_stage_label_tool3_does_not_write_is_said():
    # A hypnogram that skipped tool 3: 'Wake' and 'REM' become stages of their own, with a warning; MT, '?' and a
    # declared custom stage get none.
    from types import SimpleNamespace
    import numpy as np
    sf = 100.0
    raw = SimpleNamespace(n_times=int(8 * 30 * sf))       # hypnogram_epochs reads only the length of the signal
    said = []
    hypno = np.array(['Wake', 'Wake', 'N1', 'N2', 'REM', 'MT', '?', 'N2a'])
    hypno_sub, stage_mapping, _ = PL.hypnogram_epochs(hypno, raw, sf, 1, ['N2a'], 'p', warn=said.append)
    assert len(said) == 1 and said[0].startswith("[p] ⚠ 3 of the 8 epochs carry a stage label tool 3 does not write "
                                                 "('Wake' x2, 'REM' x1)")
    assert {'Wake', 'REM'} <= set(stage_mapping)                 # kept as stages of their own, as before
    said.clear()
    PL.hypnogram_epochs(np.array(['W', 'N1', 'N2', 'N3', 'R', 'MT', '?', 'N2a']), raw, sf, 1, ['N2a'], 'p',
                        warn=said.append)
    assert said == []


# ---- The reference declared in tool 2 (2026-12-15, tools/plan_reference_electrode.md) ----
def test_a_reference_that_cannot_be_applied():
    # A channel of the list unticked (in bads) or absent: the EEG would stay in another reference
    m2 = {'ref_channels': ['M2']}
    assert PL.reference_problem(m2, ['C3', 'O1', 'M2'], []) is None
    assert PL.reference_problem(m2, ['C3', 'O1', 'M2'], ['M2']) == 'M2 unticked'
    assert PL.reference_problem(m2, ['C3', 'O1'], []) == 'M2 not in the recording'
    # two mastoids declared, one unticked: one mastoid instead of both (decision A)
    both = {'ref_channels': ['M1', 'M2']}
    assert PL.reference_problem(both, ['C3', 'M1', 'M2'], ['M1']) == 'M1 unticked'
    assert PL.reference_problem(both, ['C3', 'M1'], ['M1']) == 'M1 unticked, M2 not in the recording'
    # an average reference, no reference, no configuration: nothing to apply as an electrode
    for cfg in ({'ref_channels': 'average'}, {'ref_channels': []}, {}, None):
        assert PL.reference_problem(cfg, ['C3'], ['C3']) is None


def raw_with_reference():
    import mne
    import numpy as np
    sf = 100.0
    info = mne.create_info(['C3', 'O1', 'M2'], sf, 'eeg')
    return mne.io.RawArray(np.random.default_rng(2).normal(0, 2e-5, (3, int(60 * sf))), info, verbose=False)


def test_a_reference_unticked_fails_before_the_resampling():
    raw = raw_with_reference()
    raw.info['bads'] = ['M2']
    with pytest.raises(PL.StepFailed) as failed:
        PL.preprocess_raw(raw, 'p', {'ref_channels': ['M2']}, True, 50.0, False, None, False, None, None)
    assert failed.value.reason == 'reference: M2 unticked'
    assert failed.value.message.startswith('[p] ❌ The reference declared in tool 2 (M2) cannot be applied: M2 unticked.')
    assert raw.info['sfreq'] == 100.0 and 'M2' in raw.ch_names          # nothing done: not resampled, not referenced


def test_an_error_of_the_re_reference_is_fatal():
    # Decision B: it was a warning, and the participant went on without its reference
    raw = raw_with_reference()

    def broken(*args, **kwargs):
        raise RuntimeError('broken reference')

    raw.set_eeg_reference = broken
    with pytest.raises(PL.StepFailed) as failed:
        PL.preprocess_raw(raw, 'p', {'ref_channels': ['M2']}, False, None, False, None, False, None, None)
    assert failed.value.reason == 're-reference: broken reference'


def test_a_reference_applied_as_before():
    raw = raw_with_reference()
    expected = raw.get_data(picks=['C3', 'O1']) - raw.get_data(picks=['M2'])
    PL.preprocess_raw(raw, 'p', {'ref_channels': ['M2']}, False, None, False, None, False, None, None)
    assert raw.ch_names == ['C3', 'O1']                                  # the reference leaves the montage
    assert (abs(raw.get_data() - expected) < 1e-15).all()
