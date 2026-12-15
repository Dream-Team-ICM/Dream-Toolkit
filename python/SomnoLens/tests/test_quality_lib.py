"""The signal-preparation label of tools/quality_lib.py (tool 6, tool 0's step 5): what it says, and what makes a
participant's stored table different from the run's settings (preparation, flags at the run's thresholds)."""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import quality_lib as QL     # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.tool6]


def test_signal_preparation_label():
    assert QL.signal_preparation_label() == 'none'
    assert QL.signal_preparation_label(resampled_to=128.0) == 'resampled to 128 Hz'
    assert QL.signal_preparation_label(highpassed_at=0.5) == 'high-pass 0.5 Hz'
    assert QL.signal_preparation_label(128.0, 0.5) == 'resampled to 128 Hz, high-pass 0.5 Hz'


def test_signal_preparation_mismatch():
    # same settings, or a table written before the column existed: nothing to report
    assert QL.signal_preparation_mismatch('none', False, None, False, None) == ''
    assert QL.signal_preparation_mismatch('high-pass 0.5 Hz', False, None, True, 0.5) == ''
    assert QL.signal_preparation_mismatch(float('nan'), False, None, True, 0.5) == ''
    assert QL.signal_preparation_mismatch('', False, None, True, 0.5) == ''
    # a different high-pass is always reported
    assert (QL.signal_preparation_mismatch('high-pass 0.5 Hz', False, None, False, None)
            == 'made with high-pass 0.5 Hz, this run: none')
    assert QL.signal_preparation_mismatch('none', False, None, True, 0.3) == 'made with none, this run: high-pass 0.3 Hz'
    # a stored resampling is compared with the run's
    assert QL.signal_preparation_mismatch('resampled to 128 Hz', True, 128, False, None) == ''
    assert QL.signal_preparation_mismatch('resampled to 128 Hz', False, None, False, None) != ''
    assert QL.signal_preparation_mismatch('resampled to 128 Hz', True, 256, False, None) != ''
    # not resampled while this run resamples: the file may already have been at the target rate (not told)
    assert QL.signal_preparation_mismatch('none', True, 128, False, None) == ''
    # the header tells: different only when this run would really resample the file
    assert QL.signal_preparation_mismatch('none', True, 128, False, None, native_sf=256.0) != ''
    assert QL.signal_preparation_mismatch('none', True, 128, False, None, native_sf=128.0) == ''
    assert QL.signal_preparation_mismatch('none', False, None, False, None, native_sf=256.0) == ''


THRESHOLDS = {'flat_pct': 3.5, 'bounds_pct': 1.0, 'n_peaks': 2, 'std_low': 5.0, 'hist_extreme_pct': 1.0}


def _one_channel_raw(amplitude_uV=50.0, n=5000, sf=100.0):
    data = np.random.default_rng(0).normal(0, amplitude_uV, (1, n)) * 1e-6
    return mne.io.RawArray(data, mne.create_info(['C3'], sf, 'eeg'), verbose='ERROR')


def test_no_declared_range_means_no_bounds_metric():
    """With no bounds at all the metric does not exist (blank in the tables, not 0 %), and it flags nothing. Given bounds,
    it stays as it was."""
    raw = _one_channel_raw()
    metrics, flags, rows, _ = QL.compute_channel_metrics(raw, 100.0, 'p', THRESHOLDS, None, [], {}, {})
    assert 'bounds_pct' not in metrics['C3'] and np.isnan(rows[0]['bounds_pct'])
    assert not any('bounds_pct' in reason for reason in flags['C3'])
    assert 'At EDF bounds' not in QL.build_avg_metrics_html(metrics, ['C3'])

    metrics, flags, rows, _ = QL.compute_channel_metrics(raw, 100.0, 'p', THRESHOLDS, None, [], {'C3': (-10.0, 10.0)}, {})
    assert metrics['C3']['bounds_pct'] > 50 and rows[0]['bounds_pct'] == metrics['C3']['bounds_pct']
    assert any('bounds_pct' in reason for reason in flags['C3'])


def test_flat_counts_only_what_holds_still_for_50_ms():
    """A quiet channel at a high sampling rate: many neighbouring samples closer than the tolerance, but never for 50 ms,
    so 0 % (the former rule counted each still pair). A 6-s flat stretch in 60 s: 10 %, at any sampling rate."""
    for sf in (256.0, 500.0, 1000.0):
        quiet = np.random.default_rng(2).normal(0, 0.2, int(60 * sf))     # 1 pair in 6 within 0.06 uV
        assert QL.compute_signal_metrics(quiet, np.nan, np.nan, sf)['flat_pct'] == 0
        stretch = np.random.default_rng(3).normal(0, 20, int(60 * sf))
        stretch[int(10 * sf):int(16 * sf)] = 1.0
        assert abs(QL.compute_signal_metrics(stretch, np.nan, np.nan, sf)['flat_pct'] - 10) < 0.1
    short = np.random.default_rng(4).normal(0, 20, 6000)          # stretches of 40 ms at 100 Hz: not flat
    for start in range(100, 5900, 200):
        short[start:start + 4] = 1.0
    assert QL.compute_signal_metrics(short, np.nan, np.nan, 100.0)['flat_pct'] == 0


def test_a_channel_is_compared_with_the_median_channel_apart_from_the_flags():
    """A disconnected electrode of a dense cap: 10 times its neighbours, said in its own columns, never a flag (tool 7
    unticks nothing more). Under 3 channels, no median: no alert."""
    names = ['Fp1', 'C3', 'C4', 'O1', 'O2']
    data = np.random.default_rng(1).normal(0, 20, (len(names), 100 * 300)) * 1e-6
    data[1] *= 10
    raw = mne.io.RawArray(data, mne.create_info(names, 100.0, 'eeg'), verbose='ERROR')
    metrics, flags, rows, _ = QL.compute_channel_metrics(raw, 100.0, 'p', THRESHOLDS, None, [], {}, {})
    by_channel = {row['channel']: row for row in rows}
    assert by_channel['C3']['noisy_vs_median_pct'] == 100 and by_channel['C3']['comparison_alert'].startswith('noisy on 100%')
    assert by_channel['O1']['noisy_vs_median_pct'] == 0 and by_channel['O1']['comparison_alert'] == ''
    assert by_channel['C3']['vs_median_epochs'] == 10 and QL.comparison_epochs_note(rows, raw, 100.0) == ''
    assert not any('median' in reason for reason in flags['C3'])
    assert 'median' not in str(by_channel['C3']['suspect_reason'])
    raw.pick(['C3', 'O1'])
    rows = QL.compute_channel_metrics(raw, 100.0, 'p', THRESHOLDS, None, [], {}, {})[2]
    assert np.isnan(rows[0]['noisy_vs_median_pct']) and rows[0]['comparison_alert'] == ''
    assert np.isnan(rows[0]['vs_median_epochs']) and QL.comparison_epochs_note(rows, raw, 100.0) == ''


def test_the_epochs_without_signal_are_left_out_of_the_comparison():
    """The last minute of the night at numerical zero on every channel (electrodes removed before the recording stops):
    the shares are counted over the 8 epochs holding a signal, and the report says it. A night without any signal: no
    comparison, no alert."""
    names = ['Fp1', 'C3', 'C4', 'O1', 'O2']
    data = np.random.default_rng(1).normal(0, 20, (len(names), 100 * 300)) * 1e-6
    data[1] *= 10
    data[:, 100 * 240:] = np.random.default_rng(2).normal(0, 1e-26, (len(names), 100 * 60))     # 1e-20 uV
    raw = mne.io.RawArray(data, mne.create_info(names, 100.0, 'eeg'), verbose='ERROR')
    rows = QL.compute_channel_metrics(raw, 100.0, 'p', THRESHOLDS, None, [], {}, {})[2]
    by_channel = {row['channel']: row for row in rows}
    assert all(row['vs_median_epochs'] == 8 for row in rows)
    assert by_channel['C3']['noisy_vs_median_pct'] == 100 and by_channel['O1']['noisy_vs_median_pct'] == 0
    assert by_channel['C3']['comparison_alert'] == ('noisy on 100% of the 8 epochs holding a signal (over 3 times the '
                                                    'median channel)')
    assert QL.comparison_epochs_note(rows, raw, 100.0) == ('Compared with the other channels on 8 of 10 epochs: 2 hold no '
                                                           'signal (median channel under 1 µV), left out.')
    raw = mne.io.RawArray(np.zeros_like(data), mne.create_info(names, 100.0, 'eeg'), verbose='ERROR')
    rows = QL.compute_channel_metrics(raw, 100.0, 'p', THRESHOLDS, None, [], {}, {})[2]
    assert all(np.isnan(row['noisy_vs_median_pct']) and row['comparison_alert'] == '' and row['vs_median_epochs'] == 0
               for row in rows)
    assert QL.comparison_epochs_note(rows, raw, 100.0).startswith('Compared with the other channels on 0 of 10 epochs')


def test_display_limits_cap_only_when_asked():
    """Nothing clips a recording with no declared range, so its amplitude scale is capped. Without a cap, as before."""
    metrics = {'C3': {'p999_abs_uV': 2000.0, 'histo': np.array([1, 2])}, 'O1': {'p999_abs_uV': 40.0, 'histo': np.array([1])}}
    assert QL.display_limits(metrics, {'C3': [], 'O1': []})[0] == 2000.0
    y_lim, x_lim, _ = QL.display_limits(metrics, {'C3': [], 'O1': []}, cap_uV=QL.DISPLAY_YLIM_UV)
    assert (y_lim, x_lim) == (500.0, 500.0)
    clean = {'O1': metrics['O1']}
    assert QL.display_limits(clean, {'O1': []}, cap_uV=QL.DISPLAY_YLIM_UV)[0] == 40.0


def stored_table(**changes):
    """A participant's {file_id}_quality_metrics.tsv: C3 flagged by flat_pct, O1 not flagged."""
    table = pd.DataFrame([
        {'file_id': 'p', 'channel': 'C3', 'std_uV': 20.0, 'flat_pct': 5.0, 'bounds_pct': 0.0, 'hist_extreme_pct': 0.0,
         'n_peaks': 1, 'signal_preparation': 'none', 'flag_thresholds': QL.flag_thresholds_text(THRESHOLDS),
         'suspect_reason': 'flat_pct=5.0% > 3.5%', 'exclude': True},
        {'file_id': 'p', 'channel': 'O1', 'std_uV': 20.0, 'flat_pct': 1.0, 'bounds_pct': 0.0, 'hist_extreme_pct': 0.0,
         'n_peaks': 1, 'signal_preparation': 'none', 'flag_thresholds': QL.flag_thresholds_text(THRESHOLDS),
         'suspect_reason': float('nan'), 'exclude': False}])
    return table.assign(**changes)


def differences(table, thresholds=THRESHOLDS, do_resample=False, target=None, do_highpass=False, hp=None, native=None):
    return QL.settings_differences(table, do_resample, target, do_highpass, hp, thresholds, native_sf=native)


def test_flag_thresholds_text_reads_back():
    text = QL.flag_thresholds_text(THRESHOLDS)
    assert text == 'bounds_pct:1+flat_pct:3.5+hist_extreme_pct:1+n_peaks:2+std_low:5'
    assert QL.parse_flag_thresholds(text) == THRESHOLDS
    assert QL.parse_flag_thresholds(float('nan')) == {}


def test_same_settings_make_no_difference():
    assert differences(stored_table()) == []


def test_flag_criteria_ignore_the_threshold_in_the_text():
    assert QL.flag_criteria(['n_peaks=3 (multimodal)', 'flat_pct=5.0% > 3.5%']) == ['flat_pct', 'n_peaks']
    # the same channel stays flagged for the same cause, under another threshold: no flag moved
    assert differences(stored_table(), dict(THRESHOLDS, flat_pct=4.0)) == []


def test_a_threshold_counts_when_it_moves_a_flag():
    assert differences(stored_table(), dict(THRESHOLDS, flat_pct=6.0)) == [
        ('flag threshold flat_pct', '3.5', '6'), ('flags of C3', 'flat_pct', 'none')]
    assert differences(stored_table(), dict(THRESHOLDS, flat_pct=0.5)) == [
        ('flag threshold flat_pct', '3.5', '0.5'), ('flags of O1', 'none', 'flat_pct')]


def test_the_preparation_is_reported_with_both_values():
    assert differences(stored_table(), do_highpass=True, hp=0.5) == [('signal preparation', 'none', 'high-pass 0.5 Hz')]
    assert differences(stored_table(signal_preparation='high-pass 0.5 Hz')) == [
        ('signal preparation', 'high-pass 0.5 Hz', 'none')]
    assert differences(stored_table(), do_resample=True, target=128, native=256.0) == [
        ('signal preparation', 'none', 'resampled to 128 Hz')]


def test_a_table_written_before_the_records_compares_only_its_flags():
    old = stored_table().drop(columns=['signal_preparation', 'flag_thresholds'])
    assert QL.recorded_preparation(old) == ''
    assert differences(old, do_highpass=True, hp=0.5) == []
    assert differences(old, dict(THRESHOLDS, flat_pct=6.0)) == [('flags of C3', 'flat_pct', 'none')]


def test_the_recorded_settings_read_back():
    table = stored_table(signal_preparation='resampled to 128 Hz, high-pass 0.5 Hz')
    assert QL.recorded_settings(table) == {'preparation_known': True, 'highpass': 0.5, 'resampled_to': 128.0,
                                           'thresholds': THRESHOLDS}
    assert QL.recorded_settings(stored_table()) == {'preparation_known': True, 'highpass': None, 'resampled_to': None,
                                                    'thresholds': THRESHOLDS}
    old = stored_table().drop(columns=['signal_preparation', 'flag_thresholds'])
    assert QL.recorded_settings(old) == {'preparation_known': False, 'highpass': None, 'resampled_to': None, 'thresholds': {}}


# ---- The reference electrode of tool 2 (2026-12-15, tools/plan_reference_electrode.md) ----
def test_the_reference_channels_of_tool_2():
    assert QL.reference_channels({'ref_channels': ['M1', 'M2']}) == ['M1', 'M2']
    for entry in ({'ref_channels': 'average'}, {'ref_channels': []}, {}, None, 'not a participant'):
        assert QL.reference_channels(entry) == []


def test_the_reference_note_of_the_overview():
    assert QL.reference_note(['M2'], {'Fp1': ['clipping']}, {}) == ''
    flagged = QL.reference_note(['M2'], {'M2': ['flat']}, {})
    assert flagged.startswith('M2 is the reference declared in tool 2 and is flagged')
    assert 'the participant then fails' in flagged
    compared = QL.reference_note(['M2'], {}, {'M2': 'noisy on 40% of the epochs'})
    assert compared.startswith('M2 is the reference declared in tool 2 and differs from the other channels')
    assert QL.reference_note([], {'M2': ['flat']}, {}) == ''             # an average reference: no electrode


def test_the_flagged_references_of_the_dataset():
    df = pd.DataFrame({'file_id': ['P1', 'P1', 'p2', 'p3'], 'channel': ['M2', 'C3', 'M2', 'M2'],
                       'exclude': [True, True, False, False], 'suspect_reason': ['flat_pct=40% > 5%', 'clip', '', ''],
                       'comparison_alert': [np.nan, np.nan, 'noisy on 30% of the epochs', np.nan]})
    references = {'p1': ['M2'], 'p2': ['M2'], 'p3': ['M2']}                # ids compared whatever their case
    assert QL.flagged_references(df, references) == [
        ('P1', 'M2', 'flat_pct=40% > 5%'), ('p2', 'M2', 'compared with the other channels: noisy on 30% of the epochs')]
    assert QL.flagged_references(df, {}) == []
