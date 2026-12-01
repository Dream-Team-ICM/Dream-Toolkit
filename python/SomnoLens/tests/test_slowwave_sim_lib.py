"""The slow-wave lab's generator (slowwave_sim_lib): simulated datasets whose slow waves are known. The ground truth must
say exactly what the signal holds, the user-facing amplitude must be what F3 shows in linked-mastoid reference, and a
change of one setting must leave the rest of the signal as it was. Synthetic signals only."""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import slowwave_sim_lib as S      # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.toolsw]


def quiet(**changes):
    """The Younger adult scenario with no background, no rhythm and no variability: the slow waves alone."""
    p = S.scenario_params('Younger adult')
    p.update(bg_uV=0.0, white_uV=0.0, alpha_uV=0.0, spindle_density=0.0, distractor_density=0.0, sw_ptp_sd_uV=0.0,
             sw_ratio_sd=0.0, sw_d_neg_sd_s=0.0, sw_d_pos_sd_s=0.0, origin_jitter_cm=0.0)
    p.update(changes)
    return p


def channel(d, name):
    return d['data'][d['ch_names'].index(name)]


def linked(d, name):
    """`name` in linked-mastoid reference."""
    m1, m2 = S.MASTOIDS[d['params']['montage']]
    return channel(d, name) - (channel(d, m1) + channel(d, m2)) / 2


def test_same_seed_same_dataset():
    p = S.scenario_params('Younger adult')
    a, b = S.generate(p, max_minutes=2), S.generate(p, max_minutes=2)
    assert np.array_equal(a['data'], b['data'])
    pd.testing.assert_frame_equal(a['truth'], b['truth'])
    c = S.generate(dict(p, seed=2), max_minutes=2)
    assert not np.array_equal(a['data'], c['data'])


def test_changing_the_slow_waves_keeps_the_rest():
    """Only the slow waves (and the distractors, scaled on them) change: the difference of the two signals is the
    difference of the events rebuilt from the truth tables, so the tables hold exactly what was injected."""
    p = S.scenario_params('Younger adult')
    a = S.generate(p, max_minutes=3)
    b = S.generate(dict(p, sw_ptp_uV=60.0), max_minutes=3)
    assert np.array_equal(a['truth']['start_s'], b['truth']['start_s'])
    n = a['data'].shape[1]
    kinds = ('sw', 'distractor')
    ev_a = S.render_events(a['truth'], a['truth_channels'], a['ch_names'], a['sfreq'], n, kinds)
    ev_b = S.render_events(b['truth'], b['truth_channels'], b['ch_names'], b['sfreq'], n, kinds)
    assert np.allclose(a['data'] - b['data'], ev_a - ev_b, atol=1e-9)


def test_one_wave_on_f3_has_the_asked_amplitude_and_time():
    d = S.generate(quiet(blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 1.0}]))
    row = d['truth'].iloc[0]
    f3 = linked(d, 'F3')
    assert f3.max() - f3.min() == pytest.approx(123.0, rel=1e-3)
    assert row.ptp_ref_uV == pytest.approx(123.0)
    assert abs(f3.argmin() / d['sfreq'] - row.neg_peak_s) <= 1 / d['sfreq']
    # the down-going zero crossing at the start, the up-going one at mid_crossing_s
    s, m = int(round(row.start_s * d['sfreq'])), int(round(row.mid_crossing_s * d['sfreq']))
    assert f3[s - 1] == 0 and f3[s + 1] < 0 and f3[m + 1] > 0


@pytest.mark.parametrize('montage', list(S.MONTAGES))
def test_a_mastoid_sees_a_quarter_of_a_frontal_global_wave(montage):
    spread = S.global_spread_m(montage, 0.25)
    g = S.gains(S.POSITIONS[S.GLOBAL_ORIGIN], spread, [S.FRONTAL, *S.MASTOIDS[montage]])
    assert np.mean(g[1:]) / g[0] == pytest.approx(0.25, abs=0.005)


def test_trains_are_contiguous_and_of_the_asked_size():
    d = S.generate(quiet(placement='trains', train_min=4, train_max=4, train_gap_sd_s=0.0,
                         blocks=[{'stage': 'N3', 'minutes': 2.0, 'sw_density': 4.0}]))
    sw = d['truth'][d['truth']['kind'] == 'sw']
    assert len(sw) == 8
    for _, train in sw.groupby('train_id'):
        assert list(train['train_pos']) == [1, 2, 3, 4]
        assert np.allclose(train['start_s'].to_numpy()[1:], train['end_s'].to_numpy()[:-1])


def test_mixed_placement_keeps_trains_within_their_sizes():
    d = S.generate(quiet(placement='mixed', train_share=0.5, train_min=3, train_max=6,
                         blocks=[{'stage': 'N3', 'minutes': 4.0, 'sw_density': 5.0}]))
    sw = d['truth'][d['truth']['kind'] == 'sw']
    sizes = sw[sw['train_id'] > 0].groupby('train_id').size()
    assert len(sw) == 20
    assert all(3 <= k <= 6 for k in sizes)
    assert 7 <= sizes.sum() <= 10        # half of the waves in trains, a rest under train_min left isolated


def test_counts_and_no_overlap():
    p = S.scenario_params('Younger adult')
    p.update(blink_density=6.0, movement_bursts=3, sweat_episodes=1,
             blocks=[{'stage': 'W', 'minutes': 2.0, 'sw_density': 0.0},
                     {'stage': 'N3', 'minutes': 3.0, 'sw_density': 8.0}])
    d = S.generate(p)
    t = d['truth']
    assert (t['kind'] == 'sw').sum() == 24
    assert ((t['subtype'] == 'blink') & (t['stage'] == 'W')).sum() == 12
    assert (t['subtype'] == 'movement').sum() == 3
    discrete = t[t['subtype'] != 'sweat'].sort_values('start_s')
    assert (discrete['start_s'].to_numpy()[1:] >= discrete['end_s'].to_numpy()[:-1]).all()
    assert (t['start_s'] >= S.EDGE_S).all() and (t['end_s'] <= d['data'].shape[1] / d['sfreq'] - S.EDGE_S).all()


def test_local_waves_stay_local():
    p = quiet(montage='32 electrodes', blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 6.0}])
    local = S.generate(dict(p, local_share=1.0))
    glob = S.generate(dict(p, local_share=0.0))
    assert set(local['truth']['extent']) == {'local'} and set(glob['truth']['extent']) == {'global'}
    assert local['truth_channels'].groupby('event_id')['gain'].median().max() < 0.05
    assert glob['truth_channels'].groupby('event_id')['gain'].median().min() > 0.2


def test_propagation_delay():
    d = S.generate(quiet(speed_m_s=2.0, blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 1.0}]))
    row = d['truth'].iloc[0]
    ch = d['truth_channels'].set_index('channel')
    assert ch.loc['O1', 'delay_s'] > ch.loc['F3', 'delay_s'] > 0
    assert np.allclose(ch['neg_peak_s'], row.neg_peak_s + ch['delay_s'])
    for name in ('F3', 'O1'):      # ideal reference, nothing else in the signal: each channel = its gain x the wave
        assert abs(channel(d, name).argmin() / d['sfreq'] - ch.loc[name, 'neg_peak_s']) <= 1 / d['sfreq']


def test_recording_reference():
    p = S.scenario_params('Younger adult')
    p.update(montage='32 electrodes', blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 6.0}])
    ideal = S.generate(p)
    cz = S.generate(dict(p, recording_reference='Cz'))
    assert 'Cz' not in cz['ch_names'] and len(cz['ch_names']) == 31
    for name in ('F3', 'O1', 'TP9'):
        assert np.allclose(channel(cz, name), channel(ideal, name) - channel(ideal, 'Cz'), atol=1e-9)
    # an electrode outside the montage: not written, and a mastoid reference gives the same signal as from the ideal one
    fcz = S.generate(dict(p, recording_reference='FCz'))
    assert fcz['ch_names'] == ideal['ch_names'] and 'FCz' in fcz['rendered_names']
    assert np.allclose(channel(fcz, 'C3') - channel(fcz, 'TP9'), channel(ideal, 'C3') - channel(ideal, 'TP9'),
                       atol=1e-9)


def test_write_read_and_regenerate(tmp_path):
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=1)
    files = S.write_dataset(d, tmp_path, 'young_1min')
    assert all(f.exists() for f in files.values())
    raw = mne.io.read_raw_edf(files['edf'], preload=True, verbose=False)
    assert raw.ch_names == d['ch_names'] and raw.info['sfreq'] == d['sfreq']
    assert np.allclose(raw.get_data() * 1e6, d['data'], atol=0.05)          # 16-bit steps of ~0.015 uV
    assert files['hypnogram'].read_text(encoding='utf-8').split() == d['stages']
    truth, channels = S.read_truth(tmp_path, 'young_1min')
    pd.testing.assert_frame_equal(truth, d['truth'], check_dtype=False)
    pd.testing.assert_frame_equal(channels, d['truth_channels'], check_dtype=False)
    again = S.generate(S.read_meta(tmp_path, 'young_1min')['params'])
    assert np.array_equal(again['data'], d['data'])
    assert S.list_datasets(tmp_path) == (['young_1min'], [])
    with pytest.raises(ValueError):
        S.write_dataset(d, tmp_path, 'young 1min')


def test_preview_regenerates_as_preview():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=2)
    assert [b['minutes'] for b in d['params']['blocks']] == [1.5, 0.5]
    assert np.array_equal(S.generate(d['params'])['data'], d['data'])


@pytest.mark.parametrize('name', list(S.SCENARIOS))
def test_every_scenario_generates(name):
    d = S.generate(S.scenario_params(name), max_minutes=1)
    assert np.isfinite(d['data']).all() and d['data'].shape[0] == len(d['ch_names'])
    assert S.SCENARIOS[name]['source']


def test_check_params_names_the_problems():
    with pytest.raises(ValueError, match='multiple of 0.5'):
        S.check_params({'blocks': [{'stage': 'N3', 'minutes': 0.7}]})
    with pytest.raises(ValueError, match='unknown montage'):
        S.check_params({'montage': 'HD-256'})
    with pytest.raises(ValueError, match='not an electrode'):
        S.check_params({'recording_reference': 'XX'})
