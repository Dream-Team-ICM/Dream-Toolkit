"""The slow-wave lab's scoring (slowwave_compare_lib): the truth measured in each reference, the matching of detections
to injected waves, the metrics, the known answer of the younger / older adult scenarios (Muehlroth & Werkle-Bergner
2020: a fixed 75 uV threshold loses the small waves of older adults, the 1.25 x mean rule does not), and the figures.
Synthetic signals only."""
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
    p.update(bg_uV=0.0, white_uV=0.0, alpha_uV=0.0, spindle_density=0.0, distractor_density=0.0, sw_ptp_sd_uV=0.0,
             sw_ratio_sd=0.0, sw_d_neg_sd_s=0.0, sw_d_pos_sd_s=0.0, origin_jitter_cm=0.0)
    p.update(changes)
    return p


# --- the truth -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('montage, reference', [('PSG', 'ideal'), ('32 electrodes', 'Cz')])
def test_clean_signal_is_the_data_without_background(montage, reference):
    d = S.generate(quiet(montage=montage, recording_reference=reference,
                         blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 6.0}]))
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


# --- matching and metrics ------------------------------------------------------------------------------------------

def hand_made():
    """F3: slow waves at 10 and 20 s, a distractor at 30 s; an artefact from 40 to 45 s; 2 epochs of N2 (1 min)."""
    truth = pd.DataFrame({'event_id': [1, 2, 3, 4], 'kind': ['sw', 'sw', 'distractor', 'artefact'],
                          'start_s': [9.7, 19.7, 29.8, 40.0], 'end_s': [11.0, 21.0, 30.5, 45.0]})
    tw = pd.DataFrame({'event_id': [1, 2, 3], 'kind': ['sw', 'sw', 'distractor'], 'channel': 'F3', 'stage': 'N2',
                       'neg_peak_s': [10.0, 20.0, 30.0], 'true_ptp_uV': [100.0, 50.0, 30.0],
                       'true_neg_amp_uV': [60.0, 30.0, 18.0], 'true_d_neg_s': [0.5, 0.5, 0.25]})
    det = pd.DataFrame({'channel': ['F3'] * 7 + ['C3'], 'neg_peak_s': [9.9, 10.05, 20.2, 30.1, 42.0, 60.0, 10.1, 10.0],
                        'ptp_uV': [90.0, 95.0, 40.0, 25.0, 80.0, 30.0, 70.0, 99.0], 'neg_dur_s': 0.5})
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
    assert (f3['on_distractor'], f3['on_artefact'], f3['background']) == (1, 1, 4)
    assert rows.loc['all', 'n_detected'] == 8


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
    with the individually adjusted one it hardly moves. Reproduced on the two scenarios (same true density)."""
    recall = {}
    for name in ('Younger adult', 'Older adult'):
        d = S.generate(S.scenario_params(name), max_minutes=12)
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
    assert all(isinstance(f, matplotlib.figure.Figure) for f in figures)
    for f in figures:
        plt.close(f)
    assert set(C.method_colors()) == set(L.METHODS)
