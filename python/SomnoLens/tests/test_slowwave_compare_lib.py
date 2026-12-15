"""The slow-wave lab's scoring (slowwave_compare_lib): the truth measured in each reference, the matching of detections
to injected waves, the metrics, the known answer of the younger / older adult scenarios (Muehlroth & Werkle-Bergner
2020: a fixed 75 uV threshold loses the small waves of older adults, the 1.25 x mean rule does not), and the figures.
Synthetic signals only."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
import pytest                       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import slowwave_compare_lib as C    # noqa: E402
import slowwave_lib as L            # noqa: E402
import slowwave_sim_lib as S        # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.toolsw]


def quiet(**changes):
    p = S.scenario_params('Younger adult')
    # the uniform background (versions 1-2), switched off
    p.update(background='uniform', bg_uV=0.0, white_uV=0.0, alpha_uV=0.0, spindle_density=0.0, distractor_density=0.0,
             sw_ptp_sd_uV=0.0,
             sw_ratio_sd=0.0, sw_d_neg_sd_s=0.0, sw_d_pos_sd_s=0.0, origin_jitter_cm=0.0)
    p.update(changes)
    return p


# --- the truth -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('montage, reference', [('PSG', 'ideal'), ('32 electrodes', 'Cz')])
def test_clean_signal_is_the_data_without_background(montage, reference):
    d = S.generate(quiet(montage=montage, recording_reference=reference,
                         blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 6.0}]))
    assert np.allclose(C.clean_signal(d), d['data'], atol=1e-9)


def test_clean_signal_of_waves_by_stage():
    """Version 4: sharp waves, an origin of their own, propagation, a recording reference: rebuilt from the truth."""
    p = S.scenario_params('Younger adult (ANPHY)')
    p.update(montage='32 electrodes', recording_reference='Cz', background='uniform', bg_uV=0.0, white_uV=0.0,
             alpha_uV=0.0, spindle_density=0.0, blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 30.0}])
    d = S.generate(p)
    assert d['truth']['train_id'].max() > 0 and d['truth_channels']['delay_s'].max() > 0
    assert np.allclose(C.clean_signal(d), d['data'], atol=1e-9)


def test_true_waves_in_each_reference():
    d = S.generate(quiet(blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 1.0}]))
    wave = d['truth'].iloc[0]
    gain = d['truth_channels'].set_index('channel')['gain']
    linked = C.true_waves(d, 'linked mastoids').set_index('channel')
    assert linked.loc['F3', 'true_ptp_uV'] == pytest.approx(123.0, rel=1e-3)
    contra = C.true_waves(d, 'contralateral mastoid').set_index('channel')
    expected = wave.amp_uV * (1 + wave.ratio) * (gain['C3'] - gain['M2'])
    assert contra.loc['C3', 'true_ptp_uV'] == pytest.approx(expected, rel=1e-3)
    assert not contra['inverted'].any()


def test_true_slopes_follow_the_trough_position():
    d = S.generate(quiet(sw_trough_pos=0.3, blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 1.0}]))
    wave = d['truth'].iloc[0]
    f3 = C.true_waves(d, 'linked mastoids').set_index('channel').loc['F3']
    depth, rise = f3['true_neg_amp_uV'], 0.7 * wave.d_neg_s
    assert f3['true_slope_down'] == pytest.approx(depth / (0.3 * wave.d_neg_s), rel=0.02)
    assert f3['true_slope_up_zc'] == pytest.approx(depth / rise, rel=0.02)
    assert f3['true_slope_up'] == pytest.approx(f3['true_ptp_uV'] / (rise + wave.d_pos_s / 2), rel=0.02)


# --- matching and metrics ------------------------------------------------------------------------------------------

def hand_made():
    """F3: slow waves at 10 and 20 s, a distractor at 30 s; an artefact from 40 to 45 s; 2 epochs of N2 (1 min)."""
    truth = pd.DataFrame({'event_id': [1, 2, 3, 4], 'kind': ['sw', 'sw', 'distractor', 'artefact'],
                          'start_s': [9.7, 19.7, 29.8, 40.0], 'end_s': [11.0, 21.0, 30.5, 45.0]})
    tw = pd.DataFrame({'event_id': [1, 2, 3], 'kind': ['sw', 'sw', 'distractor'], 'channel': 'F3', 'stage': 'N2',
                       'neg_peak_s': [10.0, 20.0, 30.0], 'true_ptp_uV': [100.0, 50.0, 30.0],
                       'true_neg_amp_uV': [60.0, 30.0, 18.0], 'true_d_neg_s': [0.5, 0.5, 0.25],
                       'true_slope_down': [400.0, 200.0, 150.0], 'true_slope_up_zc': [200.0, 100.0, 75.0],
                       'true_slope_up': [150.0, 80.0, 60.0]})
    det = pd.DataFrame({'channel': ['F3'] * 7 + ['C3'], 'neg_peak_s': [9.9, 10.05, 20.2, 30.1, 42.0, 60.0, 10.1, 10.0],
                        'ptp_uV': [90.0, 95.0, 40.0, 25.0, 80.0, 30.0, 70.0, 99.0], 'neg_dur_s': 0.5,
                        'slope_down': 360.0, 'slope_up_zc': 100.0, 'slope_up': 150.0})
    return truth, tw, det


def test_match_one_to_one_closest_first():
    truth, tw, det = hand_made()
    matched, true_matched = C.match(det, tw, truth, tolerance_s=0.15)
    assert matched['match'].tolist() == ['background', 'sw', 'background', 'distractor', 'artefact', 'background',
                                         'background', 'background']
    assert matched.loc[1, 'event_id'] == 1 and matched.loc[1, 'dt_s'] == pytest.approx(0.05)
    assert true_matched['detected'].tolist() == [True, False, True]
    # a wider tolerance reaches the wave at 20 s
    matched, _ = C.match(det, tw, truth, tolerance_s=0.25)
    assert matched.loc[2, 'match'] == 'sw'


def test_metrics():
    truth, tw, det = hand_made()
    matched, true_matched = C.match(det, tw, truth)
    dataset = {'stages': ['N2', 'N2']}
    spec = {'include': ('N2',), 'label': 'x', 'philosophy': '1', 'reference': 'linked mastoids'}
    rows = C.metrics(matched, true_matched, dataset, 'x', spec).set_index('channel')
    f3 = rows.loc['F3']
    assert f3['n_true'] == 2 and f3['n_detected'] == 7 and f3['tp'] == 1
    assert f3['recall'] == 0.5 and f3['precision'] == pytest.approx(1 / 7)
    assert f3['f1'] == pytest.approx(2 * 0.5 / 7 / (0.5 + 1 / 7))
    assert f3['density_true_per_min'] == 2 and f3['ptp_ratio'] == pytest.approx(0.95)
    # the matched detection (10.05 s) against the wave at 10 s
    assert (f3['slope_down_ratio'], f3['slope_up_zc_ratio'], f3['slope_up_ratio']) == pytest.approx((0.9, 0.5, 1.0))
    assert (f3['on_distractor'], f3['on_artefact'], f3['background']) == (1, 1, 4)
    assert rows.loc['all', 'n_detected'] == 8


def test_small_waves_are_neither_hits_nor_false_alarms():
    """D1 of the calibration plan: with a target of 75 uV, the wave of 50 uV is neutral. The detection on it is
    counted apart and left out of the precision; missing it is not a miss."""
    truth, tw, det = hand_made()
    matched, true_matched = C.match(det, tw, truth, tolerance_s=0.25, target_ptp_uV=75.0)
    assert matched.loc[2, 'match'] == 'small_wave' and matched.loc[1, 'match'] == 'sw'
    assert true_matched['target'].tolist() == [True, False, False]
    dataset = {'stages': ['N2', 'N2'], 'params': {'target_ptp_uV': 75.0}}
    spec = {'include': ('N2',), 'label': 'x', 'philosophy': '1', 'reference': 'linked mastoids'}
    f3 = C.metrics(matched, true_matched, dataset, 'x', spec).set_index('channel').loc['F3']
    assert (f3['n_true'], f3['n_small'], f3['on_small'], f3['tp']) == (1, 1, 1, 1)
    assert f3['recall'] == 1.0 and f3['precision'] == pytest.approx(1 / 6) and f3['target_ptp_uV'] == 75.0
    # without a target threshold: every wave a target, as before
    matched, true_matched = C.match(det, tw, truth, tolerance_s=0.25)
    f3 = C.metrics(matched, true_matched, {'stages': ['N2', 'N2']}, 'x', spec).set_index('channel').loc['F3']
    assert (f3['n_true'], f3['n_small'], f3['on_small'], f3['tp']) == (2, 0, 0, 2)


def test_targets_of_a_dataset_by_stage():
    """The Younger adult (ANPHY) scenario: its waves under 75 uV on a channel are neutral there; the same dataset scored
    with every wave a target counts them all."""
    p = S.scenario_params('Younger adult (ANPHY)')
    d = S.generate(p, max_minutes=6)
    ev = C.evaluate(d, ['carrier2011'], dataset_name='anphy')
    assert ev['failed'] == {}
    f3 = ev['metrics'].set_index('channel').loc['F3']
    tw = ev['truth']['carrier2011']
    on_f3 = tw[(tw['channel'] == 'F3') & (tw['kind'] == 'sw')]
    assert f3['n_true'] == (on_f3['true_ptp_uV'] >= 75).sum() and f3['n_small'] == (on_f3['true_ptp_uV'] < 75).sum()
    assert f3['n_true'] > 0 and f3['n_small'] > f3['n_true'] and f3['on_small'] > 0
    det = ev['detections']['carrier2011']
    assert f3['precision'] == pytest.approx(f3['tp'] / (f3['n_detected'] - f3['on_small']))
    every = C.evaluate(dict(d, params=dict(d['params'], target_ptp_uV=0.0)), ['carrier2011'])
    f3_every = every['metrics'].set_index('channel').loc['F3']
    assert f3_every['n_true'] == len(on_f3) and f3_every['n_small'] == 0 and f3_every['on_small'] == 0
    assert (det['match'] == 'small_wave').sum() == f3['on_small'] + ev['metrics'].set_index('channel').drop(
        ['F3', 'all'])['on_small'].sum()


def test_recall_by_ptp():
    tw = pd.DataFrame({'kind': 'sw', 'true_ptp_uV': [10.0, 20.0, 60.0, 70.0], 'detected': [False, True, True, True]})
    curve = C.recall_by_ptp(tw, bin_width_uV=50)
    assert curve['recall'].tolist() == [0.5, 1.0] and curve['n'].tolist() == [2, 2]


def test_average_waveform():
    sfreq = 100
    x = np.zeros(60 * sfreq)
    shape = -np.sin(np.pi * np.arange(50) / 50)
    for t in (10, 20, 30):
        x[t * sfreq:t * sfreq + 50] += shape
    times, mean, sd, n = C.average_waveform(x, sfreq, [10.25, 20.25, 30.25, 0.1], window_s=(-0.5, 0.5))
    assert n == 3                                     # the time 0.1 s is too close to the start
    assert mean[np.argmin(np.abs(times))] == pytest.approx(-1.0) and np.allclose(sd, 0)


# --- the known answer and the pipeline -----------------------------------------------------------------------------

def test_fixed_threshold_loses_the_waves_of_older_adults():
    """Muehlroth & Werkle-Bergner 2020 (Table 2): with a fixed 75 uV threshold the density of older adults collapses,
    with the individually adjusted one it hardly moves. Reproduced on the two scenarios (same true density), whole
    nights: ~30 waves in 12 min left the gap to the draw."""
    recall = {}
    for name in ('Younger adult', 'Older adult'):
        d = S.generate(S.scenario_params(name))
        ev = C.evaluate(d, ['carrier2011', 'muehlroth2019'], dataset_name=name)
        assert ev['failed'] == {}
        f3 = ev['metrics'][ev['metrics']['channel'] == 'F3'].set_index('method')
        recall[name] = f3['recall']
    assert recall['Younger adult']['carrier2011'] - recall['Older adult']['carrier2011'] > 0.2
    assert abs(recall['Younger adult']['muehlroth2019'] - recall['Older adult']['muehlroth2019']) < 0.1


def test_a_failing_method_does_not_stop_the_others():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=2)
    ev = C.evaluate(d, ['carrier2011', 'no_such_method'])
    assert list(ev['failed']) == ['no_such_method']
    assert set(ev['metrics']['method']) == {'carrier2011'}


def test_methods_are_not_blamed_for_stages_they_do_not_search():
    d = S.generate(dict(S.scenario_params('Younger adult'),
                        blocks=[{'stage': 'W', 'minutes': 1.0, 'sw_density': 6.0}]))
    ev = C.evaluate(d, ['carrier2011'])                 # N2 + N3 only
    assert ev['metrics']['n_true'].sum() == 0


def test_trough_locked_power_shows_a_burst_after_the_troughs():
    """White noise, a 10 Hz burst 0.3-0.8 s after each trough: the map shows it at 10 Hz after the trough, not before
    it nor at 3 Hz. A trough too close to the start of the signal is left out."""
    sfreq = 256
    rng = np.random.default_rng(0)
    n = 120 * sfreq
    x = rng.normal(0, 5, n)
    troughs = np.arange(5.0, 115.0, 4.0)
    t = np.arange(int(0.5 * sfreq)) / sfreq
    burst = 10 * np.sin(2 * np.pi * 10 * t) * np.hanning(len(t))
    for trough in troughs:
        s = int(round((trough + 0.3) * sfreq))
        x[s:s + len(t)] += burst
    times, freqs, db, used = C.trough_locked_power(x, sfreq, np.r_[0.5, troughs], np.ones(n, dtype=bool))
    assert used == len(troughs)
    f10, f3 = np.argmin(np.abs(freqs - 10)), np.argmin(np.abs(freqs - 3))
    after, before = np.argmin(np.abs(times - 0.55)), np.argmin(np.abs(times + 0.5))
    assert db[f10, after] - db[f10, before] > 6
    assert abs(db[f3, after] - db[f3, before]) < 2


def test_preview_spectrogram_one_column_per_epoch():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=2)          # 3 min: 6 epochs of 30 s
    f, edges, sxx = C.preview_spectrogram(d, 'F3')
    assert len(d['stages']) == 6 and np.allclose(edges, np.arange(7) * 0.5)      # minutes
    assert sxx.shape == (len(f), 6) and f.min() >= 0.5 and f.max() <= 30
    assert np.isfinite(sxx).all()


def test_stage_mask():
    mask = C.stage_mask(['W', 'N2', 'N3'], 3 * 30 * 10, 10, ('N2', 'N3'))
    assert not mask[:300].any() and mask[300:].all()


def test_figures_render():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=2)
    methods = ['carrier2011', 'inventory_mean125', 'muehlroth2019', 'andrillon2021']
    ev = C.evaluate(d, methods, dataset_name='young')
    figures = [C.plot_recall_by_ptp(ev['recall_by_ptp'], 'young'), C.plot_average_waves(d, ev),
               C.plot_metric_table(ev['metrics']), C.plot_channel_metric(ev['metrics'], 'young', 'PSG'),
               C.plot_sweep(ev['metrics'], {'young': 1.0}, 'x')]
    w = S.generate(S.scenario_params('Wake local sleep'), max_minutes=1)
    ew = C.evaluate(w, ['andrillon2021', 'inventory_all'], dataset_name='wake')
    figures.append(C.plot_channel_metric(ew['metrics'], 'wake', '32 electrodes'))
    # the generator's preview: PSG, 32 electrodes, no slow wave at all, every window of the page's menu
    none = S.generate(S.scenario_params('No slow waves'), max_minutes=1)
    spectrogram = C.preview_spectrogram(d, 'F3')
    figures += [C.plot_preview_trace(d, 'F3', 10.0, window, spectrogram) for window in (5, 10, 20, 30, 60, 120)]
    figures += [C.plot_preview_summary(d, 'C3'), C.plot_preview_trace(w, 'Fz', 0.0), C.plot_preview_summary(w, 'Fz'),
                C.plot_preview_trace(none, 'F3', 100.0, 120), C.plot_preview_summary(none, 'F3')]
    # the mean wave beside the shape table: the defaults, small fast waves, a wave larger than the fixed axes
    figures += [C.plot_wave_shape(S.scenario_params('Younger adult (ANPHY)')),          # by stage: one wave a stage
                C.plot_preview_summary(S.generate(S.scenario_params('Younger adult (ANPHY)'), max_minutes=2), 'F3')]
    assert len(figures[-2].axes[0].get_lines()) == 5 + 1          # every stage holds waves, and the zero line
    figures += [C.plot_wave_shape(S.DEFAULT_PARAMS), C.plot_wave_shape(S.scenario_params('Wake local sleep')),
                C.plot_wave_shape({'sw_ptp_uV': 600.0, 'sw_ratio': 1.5, 'sw_d_neg_s': 2.0, 'sw_d_pos_s': 2.5,
                                   'sw_trough_pos': 0.2})]
    assert all(isinstance(f, matplotlib.figure.Figure) for f in figures)
    big = figures[-1].axes[0]
    assert big.get_ylim()[1] >= 1.2 * 600 / 2.5 * 1.5 and big.get_xlim()[1] >= 4.5    # widened for a larger wave
    for f in figures:
        plt.close(f)
    assert set(C.method_colors()) == set(L.METHODS)


def test_help_of_the_slow_wave_table():
    """The help of the table by stage (lab, 2.3): the laws drawn beside the median waves are those the generator draws
    (a density sums to 1 and has the mean of 200 000 drawn waves), one curve per stage and the target; the figure of
    the help panel: the values of the median N3 wave, then that wave marked."""
    law = S.STAGE_WAVES['N2']
    ptp, _ratio, d_neg, _d_pos, _trough = S._draw_stage_waves(np.random.default_rng(0), law, 200_000)
    x = np.linspace(0.01, 2000, 200_000)
    density = C._lognormal_pdf(x, law['ptp_uV'], law['ptp_log_sd'])
    assert np.trapezoid(density, x) == pytest.approx(1, abs=0.01)
    assert np.trapezoid(x * density, x) == pytest.approx(ptp.mean(), rel=0.01)
    x = np.linspace(0, 2.5, 50_000)
    density = C._truncated_normal_pdf(x, law['d_neg_s'], law['d_neg_sd_s'], *S.HALF_WAVE_RANGE_S)
    assert np.trapezoid(density, x) == pytest.approx(1, abs=0.01)
    assert np.trapezoid(x * density, x) == pytest.approx(d_neg.mean(), rel=0.01)
    fig = C.plot_wave_shape(S.scenario_params('Younger adult (ANPHY)'))
    assert len(fig.axes) == 7 and len(fig.axes[1].get_lines()) == 5 + 1     # PTP: a curve per stage, the target
    plt.close(fig)
    fig = C.plot_wave_parameters()
    assert len(fig.axes) == 2
    n3 = S.STAGE_WAVES['N3']
    trough = n3['ptp_uV'] / (1 + n3['ratio'])
    assert fig.axes[1].get_title() == f"N3: peak / trough = {n3['ratio'] * trough:.0f} / {trough:.0f} = {n3['ratio']:g}"
    plt.close(fig)


def write_run(lab, run, tolerance_s, overrides, detections):
    """A run folder as the page writes it: settings.json, one detections file per dataset x method scored."""
    folder = lab / 'results' / run
    (folder / 'detections').mkdir(parents=True)
    (folder / 'settings.json').write_text(json.dumps({'tolerance_s': tolerance_s, 'overrides': overrides}),
                                          encoding='utf-8')
    for dataset, method in detections:
        (folder / 'detections' / f'{dataset}__{method}.tsv').write_text('neg_peak_s\n', encoding='utf-8')


def test_previous_comparisons(tmp_path):
    assert C.previous_comparisons(tmp_path)[0].empty                     # no results folder yet
    write_run(tmp_path, 'first', 0.15, {}, [('young', 'carrier2011'), ('young', 'muehlroth2019'),
                                            ('older_x', 'carrier2011')])
    # another tolerance, other values for muehlroth2019; a dataset name holding '__'
    write_run(tmp_path, 'second', 0.2, {}, [('young', 'carrier2011')])
    write_run(tmp_path, 'third', 0.15, {'muehlroth2019': {'reference': 'average'}},
              [('young', 'muehlroth2019'), ('a__b', 'carrier2011')])
    (tmp_path / 'results' / 'broken' / 'detections').mkdir(parents=True)
    (tmp_path / 'results' / 'broken' / 'settings.json').write_text('{not json', encoding='utf-8')
    previous, problems = C.previous_comparisons(tmp_path)
    assert len(previous) == 6 and len(problems) == 1 and 'broken' in problems[0]
    assert set(previous.loc[previous['dataset'] == 'a__b', 'method']) == {'carrier2011'}
    methods = ['carrier2011', 'muehlroth2019']
    # same tolerance and values: run first only (a method that failed wrote no detections: not counted)
    assert C.already_compared(previous, 'young', methods, 0.15) == {'first': ['carrier2011', 'muehlroth2019']}
    assert C.already_compared(previous, 'young', ['muehlroth2019'], 0.15) == {'first': ['muehlroth2019']}
    assert C.already_compared(previous, 'young', methods, 0.2) == {'second': ['carrier2011']}
    assert C.already_compared(previous, 'young', methods, 0.15, {'muehlroth2019': {'reference': 'average'}}) == {
        'first': ['carrier2011'], 'third': ['muehlroth2019']}
    assert C.already_compared(previous, 'older_x', ['muehlroth2019'], 0.15) == {}
    assert C.already_compared(previous, 'new', methods, 0.15) == {}
