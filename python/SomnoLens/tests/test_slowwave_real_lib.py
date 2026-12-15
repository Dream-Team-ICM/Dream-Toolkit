"""The slow-wave lab's real mode (slowwave_real_lib), on small SomnoLens studies the tests write from simulated datasets
(an EDF, tool 2's channel configuration, the hypnogram, tool 8bis-like decisions): a participant read as the methods
need it, the methods run a channel at a time giving what a run on the whole montage gives, the reference falling back
to tool 2's without two mastoids, the rejected epochs flagged and left out, the agreement, the figures. Synthetic
signals only."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
import pytest                       # noqa: E402
from scipy import signal            # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import slowwave_lib as L            # noqa: E402
import slowwave_real_lib as R       # noqa: E402
import slowwave_sim_lib as S        # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.toolsw]
METHODS = ['carrier2011', 'inventory_top', 'andrillon2021', 'muehlroth2019']


def make_study(root, name='p01', montage='PSG', minutes=6, remap=None, ref=None, drift_uV=0.0):
    """A study folder holding one simulated night: data/<name>/<name>.edf + its hypnogram, and tool 2's
    config_param/channel_config.json (each channel kept under its own name, unless `remap`). `drift_uV`: a DC-coupled
    recording's offset and slow drift, different on each electrode (as electrode polarisation makes it)."""
    d = S.generate(dict(S.scenario_params('Younger adult'), montage=montage), max_minutes=minutes)
    if drift_uV:
        t = np.arange(d['data'].shape[1]) / d['sfreq']
        for i in range(d['data'].shape[0]):
            d['data'][i] += drift_uV * ((i + 1) * np.sin(2 * np.pi * t / 400 + i) + 1.5 * i)
    folder = root / 'data' / name
    files = S.write_dataset(d, folder, name)
    (root / 'config_param').mkdir(parents=True, exist_ok=True)
    entry = {'remap': remap or {c: c for c in d['ch_names']}, 'ref_channels': ref or [], 'context_channels': {}}
    (root / 'config_param' / 'channel_config.json').write_text(json.dumps({name: entry}), encoding='utf-8')
    return files['edf'], entry, files['hypnogram'], d


def test_chunked_resampling_is_the_whole_signal_resampled():
    rng = np.random.default_rng(1)
    for sfreq, up, down in [(1024, 1, 4), (500, 64, 125)]:
        x = rng.standard_normal((3, int(sfreq * 25 * 60 + 77)))
        out, new = R.resampled(lambda a, b: x[:, a:b], x.shape[1], sfreq, chunk_s=60, pad_s=10)
        whole = signal.resample_poly(x, up, down, axis=1)
        assert new == pytest.approx(256.0) and out.shape == whole.shape and out.dtype == np.float32
        assert np.allclose(out, whole, rtol=1e-6, atol=1e-6)                  # float32: half the memory
    same, rate = R.resampled(lambda a, b: x[:, a:b], x.shape[1], 200, chunk_s=60)
    assert rate == 200 and np.array_equal(same, x.astype(np.float32))


def test_find_mastoids_and_the_map_channel():
    assert R.find_mastoids(['F3', 'm1', 'M2']) == ('m1', 'M2')
    assert R.find_mastoids(['Fz', 'TP9', 'TP10']) == ('TP9', 'TP10')
    assert R.find_mastoids(['F', 'C', 'M']) is None
    assert R.default_channel(['C3', 'F4', 'F3']) == 'F3'
    assert R.default_channel(['Fp1', 'Fz', 'C3']) == 'Fz'


def test_channel_by_channel_gives_what_the_whole_montage_gives(tmp_path):
    """The real mode reads the EDF and runs each method a channel at a time: the same detections as a run on every
    channel at once (the simulated mode's way), with each method's own reference, the average reference, and
    Muehlroth's artefact segments taken over every channel."""
    edf, entry, hypno, _ = make_study(tmp_path)
    p = R.load_participant(edf, entry, hypno)
    assert p['mastoids'] == ('M1', 'M2') and p['sfreq'] == 256 and len(p['stages']) * 30 * 256 == p['data'].shape[1]
    assert 'own reference' in p['reference_note']
    args = (p['data'].astype(np.float64), p['ch_names'], p['sfreq'], p['stages'], ('M1', 'M2'), 'ideal')
    cases = [(m, None) for m in METHODS] + [('inventory_top', {'reference': 'average'})]
    for method, overrides in cases:
        mine, reference = R.run_method(p, method, overrides)
        whole = L.run_method(method, *args, overrides=overrides)
        assert len(whole) > 0, method
        key = ['channel', 'neg_peak_s']
        pd.testing.assert_frame_equal(mine.sort_values(key).reset_index(drop=True)[L.COLUMNS],
                                      whole.sort_values(key).reset_index(drop=True)[L.COLUMNS], check_dtype=False)
        assert reference == (overrides or {}).get('reference', L.METHODS[method]['reference'])


def test_without_two_mastoids_every_method_runs_on_tool2s_reference(tmp_path):
    """ICEBERG's case: the channels renamed F, C, O, M by tool 2, referenced to the one mastoid M."""
    remap = {'F3': 'F', 'C3': 'C', 'O1': 'O', 'M1': 'M'}
    edf, entry, hypno, d = make_study(tmp_path, remap=remap, ref=['M'])
    p = R.load_participant(edf, entry, hypno, highpass=None)          # the raw signal, to compare with the simulation
    assert p['mastoids'] is None and p['ch_names'] == ['F', 'C', 'O']
    assert "tool 2's reference (M)" in p['reference_note']
    raw = {c: d['data'][d['ch_names'].index(c)] for c in d['ch_names']}
    assert np.allclose(p['data'][0], raw['F3'] - raw['M1'], atol=0.1)      # EDF steps of ~0.015 µV
    det, reference = R.run_method(p, 'carrier2011')
    assert reference == 'as recorded' and set(det['reference']) == {'as recorded'}
    assert set(det['channel']) <= {'F', 'C', 'O'}


def write_decision(root, file_id, n_epochs, rejected, dropped):
    """Tool 7's sidecar beside its epochs and an 8bis-like decision: (decision folder, epochs folder)."""
    epochs = root / 'derivatives' / 'preproc_epo' / 'data'
    decision = root / 'derivatives' / 'rejection_auto' / 'data'
    epochs.mkdir(parents=True)
    decision.mkdir(parents=True)
    (epochs / f'{file_id}_preprocessing_params.json').write_text(json.dumps({'epoch_length_s': 30}), encoding='utf-8')
    pd.DataFrame({'epoch_idx': range(n_epochs), 'in_scope': True,
                  'rejected': [k in rejected for k in range(n_epochs)]}).to_csv(
        decision / f'{file_id}_epoch_decision.tsv', sep='\t', index=False)
    pd.DataFrame({'channel': ['F3', 'C3', 'O1'], 'dropped': [c in dropped for c in ('F3', 'C3', 'O1')]}).to_csv(
        decision / f'{file_id}_channel_decision.tsv', sep='\t', index=False)
    return decision.parent, epochs.parent


def test_rejected_epochs_are_flagged_and_left_out(tmp_path):
    edf, entry, hypno, d = make_study(tmp_path, minutes=8)
    n_epochs = len(d['stages'])
    rejected = set(range(4, 9))
    decision, epochs = write_decision(tmp_path, 'p01', n_epochs, rejected, {'O1'})
    out = R.process_participant(edf, entry, hypno, METHODS, decision_folder=decision, epochs_folder=epochs)
    assert out['failed'] == {} and out['channel'] == 'F3'
    for method, det in out['dets'].items():
        assert (det['rejected'] == det['epoch_idx'].isin(rejected)).all()
        assert (det['channel_dropped'] == (det['channel'] == 'O1')).all()
    t = out['summary']
    carrier = t[(t['method'] == 'carrier2011') & (t['channel'] == 'F3') & (t['stage'] == 'all')].iloc[0]
    det = out['dets']['carrier2011']
    assert carrier['n'] == len(det[(det['channel'] == 'F3') & ~det['rejected']])
    stages = np.array(d['stages'])
    kept = sum(1 for k, s in enumerate(stages) if s in ('N2', 'N3') and k not in rejected)
    assert carrier['minutes'] == pytest.approx(kept * 0.5)
    assert t[t['channel'] == 'O1']['channel_dropped'].all()
    # every method on its own channels, the maps on F3
    assert set(out['curves']) >= {'wave_times', 'tf_times', 'tf_freqs', 'tf|carrier2011', 'wave|carrier2011|F3'}
    assert any('rejected' in n for n in out['notes'])


def test_agreement_of_a_method_with_itself_is_one(tmp_path):
    edf, entry, hypno, _ = make_study(tmp_path)
    p = R.load_participant(edf, entry, hypno)
    try:
        L.set_variants({'carrier2011_v2': ('carrier2011', 'YASA (Carrier 2011) #2')})
        det = R.flag(R.run_method(p, 'carrier2011')[0], set(), set(), 30)
        table = R.agreement('p01', {'carrier2011': det, 'carrier2011_v2': det.copy(),
                                    'muehlroth2019': R.flag(R.run_method(p, 'muehlroth2019')[0], set(), set(), 30)})
    finally:
        L.set_variants({})
    same = table[(table['method_a'] == 'carrier2011') & (table['method_b'] == 'carrier2011_v2')]
    assert (same['share'] == 1.0).all() and 'all' in set(same['channel'])   # each channel with detections, and 'all'
    assert set(same['channel']) - {'all'} == set(det['channel'])
    pooled = R.pooled_agreement(table)
    assert set(pooled['method_a']) == {'carrier2011', 'carrier2011_v2', 'muehlroth2019'}
    other = pooled[(pooled['method_a'] == 'carrier2011') & (pooled['method_b'] == 'muehlroth2019')].iloc[0]
    assert 0 <= other['share'] <= 1 and other['n_a'] == len(det[det['stage'].isin(['N2', 'N3'])])


def test_a_run_written_read_back_and_drawn(tmp_path):
    """A participant named with digits only (ICEBERG's 117): read back as text, so its figures are found."""
    edf, entry, hypno, _ = make_study(tmp_path, name='117')
    out = R.process_participant(edf, entry, hypno, METHODS)
    run = tmp_path / 'run'
    R.write_participant(run, out)
    out['summary'].to_csv(run / 'summary.tsv', sep='\t', index=False)
    out['agreement'].to_csv(run / 'agreement.tsv', sep='\t', index=False)
    (run / 'settings.json').write_text(json.dumps({'methods': METHODS}), encoding='utf-8')
    settings, table, agree, dets, arrays = R.read_run(run)
    assert settings['methods'] == METHODS and set(dets['117']) == set(METHODS) and '117' in arrays
    assert set(table['participant']) == set(agree['participant']) == {'117'}
    pooled = R.run_figures(table, agree, dets, arrays, METHODS, 'F3')
    one = R.run_figures(table, agree, dets, arrays, METHODS, 'F3', participant='117')
    # in the page's rows: the average wave (no cap here, no topographies), the maps, agreement and density, the measures
    assert [k for k, _t, _f in one] == [k for k, _t, _f in pooled] == ['wave', 'tf', 'agreement', 'density', 'measures']
    assert [t.replace('117', 'the participants pooled') for _k, t, _f in one] == [t for _k, t, _f in pooled]
    assert one[0][1].startswith('Average detected wave on F3') and one[1][1].startswith('Power around the troughs on F3')
    assert one[2][2].axes[0].get_aspect() == 1.0                    # the agreement matrix: square cells
    p = out['participant']
    figures = [f for _k, _t, f in pooled + one]
    figures += [R.plot_trace(p, out['dets'], 'F3', 60.0, 30.0),
                R.plot_trace(p, out['dets'], 'F3', 60.0, 30.0, lowpass_hz=None,
                             detections=[(m, *R.detection_trace(p, m, 'F3')) for m in ('carrier2011', 'muehlroth2019')])]
    assert len(figures) == 12 and all(isinstance(f, matplotlib.figure.Figure) for f in figures)
    assert len(figures[-1].axes) == len(figures[-2].axes) + 2          # a detection row per method
    for f in figures:
        plt.close(f)


def test_the_detection_signal_is_what_each_detector_detects_on(tmp_path):
    """The trace's last row: for each detector (the per-epoch inventory too), in the method's own reference, a forced
    average reference and tool 2's, the signal detection_trace gives holds every detection's trough at its time, at the
    amplitude the detector measured (slowwave_lib.detection_signal = a copy of the detectors' filtering lines)."""
    edf, entry, hypno, _ = make_study(tmp_path / 'own')
    p = R.load_participant(edf, entry, hypno)
    remap = {'F3': 'F', 'C3': 'C', 'O1': 'O', 'M1': 'M'}
    edf, entry, hypno, _ = make_study(tmp_path / 'tool2', remap=remap, ref=['M'])
    p_tool2 = R.load_participant(edf, entry, hypno)
    cases = [(p, m, None, 'F3') for m in METHODS + ['arthur_exgauss']]
    cases += [(p, 'inventory_top', {'reference': 'average'}, 'C3'), (p_tool2, 'carrier2011', None, 'F')]
    for participant, method, overrides, channel in cases:
        det, reference = R.run_method(participant, method, overrides)
        d = det[det['channel'] == channel]
        y, fs, text = R.detection_trace(participant, method, channel, overrides)
        assert len(d) > 0 and text.endswith(reference), (method, text)
        troughs = np.round(d['neg_peak_s'].to_numpy() * fs).astype(int)
        assert np.allclose(y[troughs], -d['neg_amp_uV'].to_numpy(), atol=1e-6), (method, overrides)


def test_the_trace_is_low_passed_for_reading_only():
    """The window low-passed with its padding = the whole signal low-passed, cut to the window."""
    import mne
    x = np.random.default_rng(3).standard_normal(256 * 120) * 20
    whole = mne.filter.filter_data(x, 256.0, None, 30.0, phase='zero', verbose='error')
    a, b = 256 * 40, 256 * 70
    assert np.allclose(R.lowpassed_window(x, 256.0, a, b, 30.0), whole[a:b], atol=1e-6)
    assert np.array_equal(R.lowpassed_window(x, 256.0, a, b, None), x[a:b])


def test_a_cap_draws_its_densities_as_topographies(tmp_path):
    edf, entry, hypno, _ = make_study(tmp_path, montage='32 electrodes', minutes=2)
    out = R.process_participant(edf, entry, hypno, ['carrier2011'], channel='Fz')
    assert out['channel'] == 'Fz'
    figure = R.plot_density_topographies(out['summary'])
    assert figure is not None
    plt.close(figure)


def test_a_drifting_recording_needs_the_high_pass(tmp_path):
    """A DC-coupled night (an offset and a slow drift on each electrode, MemoAge's case): without the high-pass, YASA
    refuses every channel; with it (0.1 Hz, the default), Carrier finds about what it finds on the night without drift."""
    edf, entry, hypno, _ = make_study(tmp_path / 'drift', drift_uV=1500.0)
    raw_signal = R.load_participant(edf, entry, hypno, highpass=None)
    assert raw_signal['highpass_hz'] is None and len(R.run_method(raw_signal, 'carrier2011')[0]) == 0
    p = R.load_participant(edf, entry, hypno)
    assert p['highpass_hz'] == R.HIGHPASS_HZ == 0.1
    found = len(R.run_method(p, 'carrier2011')[0])
    clean_edf, clean_entry, clean_hypno, _ = make_study(tmp_path / 'clean')
    clean = len(R.run_method(R.load_participant(clean_edf, clean_entry, clean_hypno), 'carrier2011')[0])
    assert clean > 10 and abs(found - clean) <= 0.2 * clean
