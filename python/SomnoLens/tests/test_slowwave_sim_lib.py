"""The slow-wave lab's generator (slowwave_sim_lib): simulated datasets whose slow waves are known. The ground truth must
say exactly what the signal holds, the user-facing amplitude must be what F3 shows in linked-mastoid reference, and a
change of one setting must leave the rest of the signal as it was. Synthetic signals only."""
import copy
import hashlib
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
    # the uniform background (versions 1-2), switched off
    p.update(background='uniform', bg_uV=0.0, white_uV=0.0, alpha_uV=0.0, spindle_density=0.0, distractor_density=0.0,
             sw_ptp_sd_uV=0.0,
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


def test_shortened_dataset_regenerates_as_itself():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=2)
    assert [b['minutes'] for b in d['params']['blocks']] == [0.5, 0.5, 1.0, 0.5, 0.5]     # each block kept >= 0.5 min
    assert np.array_equal(S.generate(d['params'])['data'], d['data'])


# --- the night as sleep cycles (phase 4c), each an ordered list of columns (phase 4d) --------------------------------

def minutes_of(cycle, stage):
    return [c['minutes'] for c in cycle if c['stage'] == stage]


def test_cycles_and_blocks_there_and_back():
    for name in S.SCENARIOS:
        blocks = S.scenario_params(name)['blocks']
        assert len(S.blocks_to_cycles(blocks)) == 1
        assert S.cycles_to_blocks(S.blocks_to_cycles(blocks)) == [dict(b, cycle=1) for b in blocks]
    # a dataset written before the columns (N2 then N3) is one cycle; a stage coming back starts the next one
    former = [{'stage': 'N2', 'minutes': 25.0, 'sw_density': 2.5, 'amp_scale': 1.0},
              {'stage': 'N3', 'minutes': 10.0, 'sw_density': 7.0, 'amp_scale': 1.0},
              {'stage': 'N2', 'minutes': 5.0, 'sw_density': 1.0, 'amp_scale': 0.8},
              {'stage': 'R', 'minutes': 3.0, 'sw_density': 0.0, 'amp_scale': 1.0}]
    cycles = S.blocks_to_cycles(former)
    assert [[c['stage'] for c in cycle] for cycle in cycles] == [['N2', 'N3'], ['N2', 'R']]
    assert cycles[1][0]['amp_scale'] == 0.8
    assert S.cycles_to_blocks(cycles) == [dict(b, cycle=k) for b, k in zip(former, [1, 1, 2, 2])]
    # numbered blocks come back as typed: N3 -> N2 -> REM stays one cycle, two cycles N2 then N3 stay two
    typed = [[S.column('W', 5), S.column('N2', 10, 2.0), S.column('N3', 15, 6.0), S.column('N2', 5, 2.0),
              S.column('R', 5)], [S.column('N2', 20, 2.0)], [S.column('N3', 10, 6.0)]]
    blocks = S.cycles_to_blocks(typed)
    assert [b['cycle'] for b in blocks] == [1, 1, 1, 1, 1, 2, 3]
    assert S.blocks_to_cycles(blocks) == typed
    assert S.stages_per_epoch(blocks) == S.stages_per_epoch([{k: v for k, v in b.items() if k != 'cycle'}
                                                             for b in blocks])
    # a column at 0 min is left out of the blocks
    assert len(S.cycles_to_blocks([[S.column('N2', 10), S.column('N3', 0)]])) == 1


def test_cycle_checks_name_the_cycle_and_the_column():
    good = S.blocks_to_cycles(S.DEFAULT_PARAMS['blocks'])[0]
    wrong = [*good, S.column('N2', 0.7, 2.0)]
    with pytest.raises(ValueError, match=r'cycle 2, column 6 \(N2\): 0\.7 min is not a multiple of 0\.5'):
        S.cycles_to_blocks([good, wrong])
    with pytest.raises(ValueError, match='cycle 2 is empty'):
        S.cycles_to_blocks([good, [S.column('N2', 0.0)]])
    with pytest.raises(ValueError, match='cycle 2 is empty'):
        S.cycles_to_blocks([good, []])
    with pytest.raises(ValueError, match=r'cycle 1, column 5 \(REM\): negative density'):
        S.cycles_to_blocks([[*good[:4], S.column('R', 5.0, -1.0)]])
    with pytest.raises(ValueError, match='not a stage'):
        S.cycles_to_blocks([[S.column('N4', 5.0)]])
    with pytest.raises(ValueError, match='no sleep cycle'):
        S.cycles_to_blocks([])


def test_add_a_cycle_follows_a_typical_night():
    cycles = [S.next_cycle([])]
    assert [c['stage'] for c in cycles[0]] == list(S.STAGES)
    assert {c['stage']: c['minutes'] for c in cycles[0]} == S.CYCLE_DEFAULTS[0]
    cycles[0][3].update(sw_density=6.0, amp_scale=0.9)                    # N3
    cycles[0].append(S.column('N3', 2.0, 8.0, 0.7))                       # a second N3: the last one is copied
    for _ in range(5):
        cycles.append(S.next_cycle(cycles))
    assert [minutes_of(c, 'N3') for c in cycles[1:]] == [[10.0], [5.0], [0.0], [0.0], [0.0]]   # last row from cycle 4 on
    assert [minutes_of(c, 'R') for c in cycles[1:]] == [[10.0], [12.5], [15.0], [15.0], [15.0]]
    assert all(sum(c['minutes'] for c in cycle) == 45.0 for cycle in cycles[1:])
    assert cycles[1][3]['sw_density'] == 8.0 and cycles[1][3]['amp_scale'] == 0.7       # copied from the last cycle


def test_add_a_stage():
    cycle = S.next_cycle([])
    assert S.new_column(cycle) == S.column('N2', 5.0, 0.0, 1.0)
    cycle[2].update(sw_density=2.1, amp_scale=0.9)
    assert S.new_column(cycle) == S.column('N2', 5.0, 2.1, 0.9)            # the cycle's last N2
    assert S.new_column([S.column('N3', 10, 6.0)]) == S.column('N2', 5.0)  # no N2 in the cycle


@pytest.mark.parametrize('name, measured', [('Younger adult', 3.8), ('Older adult', 3.6)])
def test_night_scenarios_keep_the_measured_density(name, measured):
    """Muehlroth et al. 2019 / Muehlroth & Werkle-Bergner 2020: ~3.8 and ~3.6 slow waves per minute of N2 + N3."""
    nrem = [b for b in S.scenario_params(name)['blocks'] if b['stage'] in ('N2', 'N3')]
    density = sum(b['minutes'] * b['sw_density'] for b in nrem) / sum(b['minutes'] for b in nrem)
    assert density == pytest.approx(measured, abs=0.05)
    assert sum(b['minutes'] for b in S.scenario_params(name)['blocks']) == 45.0


def test_signal_size():
    cap = S.cycles_to_blocks([S.next_cycle([])] * 10)                     # 7.5 h
    assert S.signal_gb({'montage': '32 electrodes', 'blocks': cap}) == pytest.approx(32 * 450 * 60 * 256 * 8 / 1e9)
    assert S.signal_gb({'montage': '32 electrodes', 'recording_reference': 'Cz', 'blocks': cap}) == pytest.approx(
        31 * 450 * 60 * 256 * 8 / 1e9)
    assert S.signal_gb(S.scenario_params('Younger adult')) < S.MEMORY_NOTE_GB
    # the note from 0.5 GB: 4 cycles of 45 min on 32 electrodes (0.71 GB), not on the PSG montage (0.11 GB)
    four = S.cycles_to_blocks([S.next_cycle([])] * 4)
    assert S.signal_gb({'montage': '32 electrodes', 'blocks': four}) > S.MEMORY_NOTE_GB
    assert S.signal_gb({'montage': 'PSG', 'blocks': four}) < S.MEMORY_NOTE_GB


@pytest.mark.parametrize('name', list(S.SCENARIOS))
def test_every_scenario_generates(name):
    d = S.generate(S.scenario_params(name), max_minutes=1)
    assert np.isfinite(d['data']).all() and d['data'].shape[0] == len(d['ch_names'])
    assert S.SCENARIOS[name]['source']
    assert d['params']['background'] == 'by stage'


def test_check_params_names_the_problems():
    with pytest.raises(ValueError, match='multiple of 0.5'):
        S.check_params({'blocks': [{'stage': 'N3', 'minutes': 0.7}]})
    with pytest.raises(ValueError, match='unknown montage'):
        S.check_params({'montage': 'HD-256'})
    with pytest.raises(ValueError, match='not an electrode'):
        S.check_params({'recording_reference': 'XX'})
    with pytest.raises(ValueError, match='sw_trough_pos must be between'):
        S.check_params({'sw_trough_pos': 0.95})
    with pytest.raises(ValueError, match="background 'loud' not in"):
        S.check_params({'background': 'loud'})
    with pytest.raises(ValueError, match=r'stage background, REM: theta, RMS at Cz \(µV\) must not be negative'):
        S.check_params({'stage_background': {'R': {'theta_uV': -1.0}}})
    with pytest.raises(ValueError, match="slow_waves 'all' not in"):
        S.check_params({'slow_waves': 'all'})
    with pytest.raises(ValueError, match='slow waves, N3: the half-waves must last 0.1 to 2 s'):
        S.check_params({'stage_waves': {'N3': {'d_neg_s': 2.5}}})
    with pytest.raises(ValueError, match='slow waves, N2: the share in trains must be between 0 and 1'):
        S.check_params({'stage_waves': {'N2': {'train_share': 1.5}}})
    with pytest.raises(ValueError, match="sw_origin 'XX' is not an electrode"):
        S.check_params({'sw_origin': 'XX'})
    with pytest.raises(ValueError, match='stage background, W: the noise must be flat below a frequency above 0'):
        S.check_params({'stage_background': {'W': {'bg_floor_hz': 0.0}}})


# --- the background by stage (version 3) ---------------------------------------------------------------------------

def test_the_stage_table_is_completed_value_by_value():
    p = S.scenario_params('Wake local sleep')
    assert p['stage_background']['W']['alpha_uV'] == 10.0
    assert p['stage_background']['W']['bg_uV'] == S.STAGE_BACKGROUND['W']['bg_uV']
    # a table without the exponent above 12 Hz (version 4) keeps one slope: its own exponent
    assert p['stage_background']['N3'] == dict(S.STAGE_BACKGROUND['N3'], bg_exponent_high=2.8)
    own = S.complete_params({'stage_background': {'N2': {'bg_exponent': 3.1}}})['stage_background']['N2']
    assert own['bg_exponent_high'] == 3.1 and own['bg_floor_hz'] == S.STAGE_NOISE_FLOOR_HZ
    assert S.complete_params({})['background'] == 'uniform'          # a JSON written before version 3
    assert S.complete_params({})['slow_waves'] == 'uniform'          # before version 4
    waves = S.complete_params({'stage_waves': {'N3': {'ptp_uV': 50.0}}})['stage_waves']
    assert waves['N3'] == dict(S.STAGE_WAVES['N3'], ptp_uV=50.0) and waves['N2'] == S.STAGE_WAVES['N2']


def by_stage_night(**table):
    """Two minutes of W, N2, N3 and REM, background by stage, no event: the background alone."""
    p = S.complete_params({'background': 'by stage', 'stage_background': table,
                           'blocks': [{'stage': s, 'minutes': 2.0} for s in ('W', 'N2', 'N3', 'R')]})
    for stage in S.STAGES:
        p['stage_background'][stage]['distractor_density'] = 0.0
    return S.generate(p)


def block_psd(d, name, k, fmax=40.0):
    """The Welch PSD (uV^2/Hz) of block k (2 min each) on `name`, linked mastoids."""
    from scipy.signal import welch
    sf = int(d['sfreq'])
    x = linked(d, name)[k * 120 * sf + 2 * sf:(k + 1) * 120 * sf - 2 * sf]
    f, pxx = welch(x, sf, nperseg=4 * sf)
    keep = (f >= 0.5) & (f <= fmax)
    return f[keep], pxx[keep]


def band(f, pxx, low, high):
    return pxx[(f >= low) & (f <= high)].mean()


def test_each_stage_has_its_spectrum():
    d = by_stage_night()
    w, n2, n3, rem = [block_psd(d, 'F3', k) for k in range(4)]
    slopes = {}
    for stage, (f, pxx) in zip(('W', 'N2', 'N3', 'R'), (w, n2, n3, rem)):
        fit = (f >= 2) & (f <= 30)
        slopes[stage] = -np.polyfit(np.log10(f[fit]), np.log10(pxx[fit]), 1)[0]
    assert slopes['N3'] > slopes['N2'] > slopes['W'] + 0.4            # the aperiodic slope steeper in deeper sleep
    assert band(*w, 20, 30) > 4 * band(*n3, 20, 30)                    # more beta / high frequencies awake
    assert band(*n2, 11, 15) > 2 * band(*rem, 11, 15)                  # spindles in N2, seen on F3
    assert band(*rem, 4, 7) > 2 * band(*n3, 4, 7)                      # theta in REM
    o1_w, o1_n2 = block_psd(d, 'O1', 0), block_psd(d, 'O1', 1)
    assert band(*o1_w, 9, 11) > 10 * band(*o1_n2, 9, 11)              # occipital alpha awake


def test_a_stage_change_has_neither_step_nor_dip():
    # equal-power weights: the squared weights of two neighbouring blocks sum to 1
    n, half = 4000, 128
    _, hi_a, w_a = S._crossfade_weights(0, 2000, n, half)
    lo_b, _, w_b = S._crossfade_weights(2000, n, n, half)
    overlap = w_a[lo_b:hi_a] ** 2 + w_b[:hi_a - lo_b] ** 2
    assert np.allclose(overlap, 1.0)
    # the noise of two stages with the same spectrum keeps its sd across 20 changes (the rhythms switched off)
    same = {'bg_uV': 6.0, 'bg_exponent': 2.4, 'alpha_uV': 0.0, 'theta_uV': 0.0, 'beta_uV': 0.0,
            'spindle_density': 0.0, 'distractor_density': 0.0}
    p = S.complete_params({'background': 'by stage', 'stage_background': {'N2': same, 'N3': same}, 'white_uV': 0.0,
                           'blocks': [{'stage': s, 'minutes': 0.5} for s in ('N2', 'N3') * 10]})
    d = S.generate(p)
    sf = int(d['sfreq'])
    x = channel(d, 'C3')
    sd = np.array([x[k:k + sf // 2].std() for k in range(0, len(x) - sf // 2, sf // 2)])     # 0.5 s windows
    at_change = np.array([sd[60 * k - 1:60 * k + 1].mean() for k in range(1, 20)])    # the second around each change
    assert 0.8 < np.median(at_change) / np.median(sd) < 1.2
    # a rhythm's amplitude ramps over CROSSFADE_S
    env = S._stage_envelope([{'stage': 'W', 'minutes': 0.5}, {'stage': 'N2', 'minutes': 0.5}], 60 * sf, sf,
                            {'W': 10.0, 'N2': 0.0, 'N1': 0, 'N3': 0, 'R': 0})
    ramp = env[30 * sf - sf // 2:30 * sf + sf // 2]
    assert env[0] == 10.0 and env[-1] == 0.0 and np.all(np.diff(ramp) < 0) and ramp[0] == 10.0


def test_by_stage_keeps_the_noise_when_a_reference_electrode_is_added():
    """Each electrode draws from its own stream: FCz rendered for the recording reference leaves the montage's noise."""
    p = S.complete_params({'background': 'by stage', 'blocks': [{'stage': 'N2', 'minutes': 0.5},
                                                                {'stage': 'R', 'minutes': 0.5}]})
    ideal, fcz = S.generate(p), S.generate(dict(p, recording_reference='FCz'))
    assert np.allclose(linked(fcz, 'F3'), linked(ideal, 'F3'), atol=1e-9)


# --- the trough position (version 2) -------------------------------------------------------------------------------

# two datasets of version 1 (before the trough position), their settings written in full as their JSON holds them, and
# the fingerprint of what version 1 generated (taken on 2026-12-01 before the change): the Run of the lab page
# regenerates every dataset from its JSON, so a dataset written then must come back identical
V1_BASE = {'montage': 'PSG', 'sfreq': 256, 'recording_reference': 'ideal', 'seed': 1, 'sw_ptp_uV': 123.0,
           'sw_ptp_sd_uV': 30.0, 'sw_ratio': 0.6, 'sw_ratio_sd': 0.1, 'sw_d_neg_s': 0.55, 'sw_d_neg_sd_s': 0.1,
           'sw_d_pos_s': 0.72, 'sw_d_pos_sd_s': 0.15, 'mastoid_fraction': 0.25, 'origin_jitter_cm': 1.0,
           'local_share': 0.0, 'local_spread_cm': 3.0, 'local_amp_scale': 0.5, 'speed_m_s': 0.0, 'placement': 'isolated',
           'train_share': 0.5, 'train_min': 3, 'train_max': 6, 'train_gap_sd_s': 0.05, 'min_gap_s': 1.0,
           'distractor_density': 0.0, 'distractor_amp_scale': 0.3, 'distractor_dur_scale': 0.5, 'bg_exponent': 2.0,
           'bg_uV': 10.0, 'bg_spatial_corr': 0.5, 'white_uV': 0.7, 'alpha_uV': 8.0, 'spindle_density': 3.0,
           'spindle_uV': 15.0, 'blink_density': 0.0, 'blink_uV': 150.0, 'sweat_episodes': 0, 'sweat_uV': 100.0,
           'movement_bursts': 0, 'movement_uV': 300.0}
VERSION_1 = {
    'psg_young': (dict(V1_BASE, placement='mixed', distractor_density=6.0, blink_density=4.0, movement_bursts=1,
                       blocks=[{'sw_density': 0.0, 'amp_scale': 1.0, 'stage': 'W', 'minutes': 0.5},
                               {'sw_density': 4.0, 'amp_scale': 1.0, 'stage': 'N2', 'minutes': 1.0},
                               {'sw_density': 8.0, 'amp_scale': 1.0, 'stage': 'N3', 'minutes': 1.0}]),
                  'b0246434ac8a16f53ef17af5706926ce8444a20ee41620091e7608ffd9d3c71a'),
    'cap_trains': (dict(V1_BASE, montage='32 electrodes', recording_reference='FCz', sw_ptp_uV=100.0, local_share=0.3,
                        speed_m_s=2.0, placement='trains', train_max=8, distractor_density=4.0, sweat_episodes=1,
                        blocks=[{'sw_density': 10.0, 'amp_scale': 1.0, 'stage': 'N3', 'minutes': 1.5}]),
                   '90b49555831046792664b6fd68af18a6ef3997b8fc0dc04ae32cefaff4e949f2'),
}


def fingerprint(d, drop=('trough_pos', *S.SHAPE_COLUMNS)):
    """The signal (rounded to 1e-6 uV) and the truth tables, without the truth columns of `drop` (by default the
    trough_pos column version 1 did not have, and the shape columns of version 4)."""
    h = hashlib.sha256()
    h.update(np.round(d['data'], 6).tobytes())
    h.update(d['truth'][[c for c in d['truth'].columns if c not in drop]].round(9).to_csv(index=False).encode())
    h.update(d['truth_channels'].round(9).to_csv(index=False).encode())
    return h.hexdigest()


@pytest.mark.parametrize('name', list(VERSION_1))
def test_version_1_datasets_regenerate_identically(name):
    params, expected = VERSION_1[name]
    assert fingerprint(S.generate(params)) == expected


# two datasets of version 2 (before the background by stage), their fingerprints taken on 2026-12-02 before the change:
# trough positions drawn, and blocks carrying their cycle number as the page writes them since phase 4d
V2_BASE = dict(V1_BASE, sw_trough_pos=0.4, sw_trough_pos_sd=0.1)
VERSION_2 = {
    'psg_trough': (dict(V2_BASE, placement='mixed', distractor_density=6.0, blink_density=4.0, movement_bursts=1,
                        sweat_episodes=1,
                        blocks=[{'stage': 'W', 'minutes': 0.5, 'sw_density': 0.0, 'amp_scale': 1.0},
                                {'stage': 'N2', 'minutes': 1.0, 'sw_density': 4.0, 'amp_scale': 1.0},
                                {'stage': 'N3', 'minutes': 1.0, 'sw_density': 8.0, 'amp_scale': 1.0},
                                {'stage': 'R', 'minutes': 0.5, 'sw_density': 0.0, 'amp_scale': 1.0}]),
                   'ebea92b7a917e362b67a02efb05c9fb88bb9f23df8f9124b37965cfda73e724c'),
    'cap_cycles': (dict(V2_BASE, montage='32 electrodes', recording_reference='Cz', local_share=0.3,
                        distractor_density=6.0,
                        blocks=[{'stage': 'N2', 'minutes': 1.0, 'sw_density': 2.1, 'amp_scale': 1.0, 'cycle': 1},
                                {'stage': 'N3', 'minutes': 0.5, 'sw_density': 5.8, 'amp_scale': 1.0, 'cycle': 1},
                                {'stage': 'R', 'minutes': 0.5, 'sw_density': 0.0, 'amp_scale': 1.0, 'cycle': 1},
                                {'stage': 'N2', 'minutes': 0.5, 'sw_density': 2.1, 'amp_scale': 0.8, 'cycle': 2}]),
                   'a8991bdc71068e751b7d24193f481ae5ab0d1938829f2d172af2cf65522c9fdb'),
}


@pytest.mark.parametrize('name', list(VERSION_2))
def test_version_2_datasets_regenerate_identically(name):
    params, expected = VERSION_2[name]
    assert fingerprint(S.generate(params), drop=S.SHAPE_COLUMNS) == expected
    # 'uniform' written out is what a JSON without the setting means
    assert fingerprint(S.generate(dict(params, background='uniform')), drop=S.SHAPE_COLUMNS) == expected


# two datasets of version 3 (before the slow waves by stage), their fingerprints taken on 2026-12-14 before the change:
# the background by stage, a table given in part (as a scenario gives it), local waves and a recording reference
V3_BASE = dict(V2_BASE, background='by stage')
VERSION_3 = {
    'psg_by_stage': (dict(V3_BASE, placement='mixed', blink_density=4.0, movement_bursts=1, sweat_episodes=1,
                          stage_background={'N2': {'theta_uV': 5.0}, 'R': {'spindle_density': 1.0}},
                          blocks=[{'stage': 'W', 'minutes': 0.5, 'sw_density': 0.0, 'amp_scale': 1.0, 'cycle': 1},
                                  {'stage': 'N1', 'minutes': 0.5, 'sw_density': 1.0, 'amp_scale': 1.0, 'cycle': 1},
                                  {'stage': 'N2', 'minutes': 1.0, 'sw_density': 4.0, 'amp_scale': 1.0, 'cycle': 1},
                                  {'stage': 'N3', 'minutes': 1.0, 'sw_density': 8.0, 'amp_scale': 1.0, 'cycle': 1},
                                  {'stage': 'R', 'minutes': 0.5, 'sw_density': 0.0, 'amp_scale': 1.0, 'cycle': 1}]),
                     '8140d8d1c260fedaa0f7f03b1dee902e08f327fd2cc0c82392e02d5a356e4d14'),
    'cap_local': (dict(V3_BASE, montage='32 electrodes', recording_reference='FCz', local_share=0.5,
                       local_amp_scale=1.0, speed_m_s=2.0, sw_ptp_uV=40.0, sw_ptp_sd_uV=10.0,
                       stage_background={'W': {'alpha_uV': 10.0}},
                       blocks=[{'stage': 'W', 'minutes': 1.0, 'sw_density': 5.0, 'amp_scale': 1.0},
                               {'stage': 'N3', 'minutes': 0.5, 'sw_density': 6.0, 'amp_scale': 0.8}]),
                  '62ccf53edacd1d5745d47999b80057d091ac73e0227eb676283df044311a8f8a'),
}


@pytest.mark.parametrize('name', list(VERSION_3))
def test_version_3_datasets_regenerate_identically(name):
    params, expected = VERSION_3[name]
    assert fingerprint(S.generate(params), drop=S.SHAPE_COLUMNS) == expected
    # the settings of version 4 written out with the values that mean "absent"
    former = dict(params, slow_waves='uniform', sw_sharpness=1.0, sw_pos_sharpness=1.0, sw_pos_peak=0.5,
                  sw_origin='FCz', fast_spindle_origin='Cz')
    assert fingerprint(S.generate(former), drop=S.SHAPE_COLUMNS) == expected


def test_wave_template_trough_position():
    fs, d_neg, d_pos = 1000, 0.6, 0.7
    t = np.arange(int(round((d_neg + d_pos) * fs))) / fs
    mid = int(round(d_neg * fs))
    # at 0.5, the half-sine of version 1, as written then
    half = S.wave_template(fs, d_neg, d_pos, 0.5)
    assert np.array_equal(half[:mid], -np.sin(np.pi * t[:mid] / d_neg))
    # elsewhere, the trough moves and the zero crossings stay
    early = S.wave_template(fs, d_neg, d_pos, 0.5, trough_pos=0.3)
    assert abs(np.argmin(early) - 0.3 * d_neg * fs) <= 1 and early.min() == pytest.approx(-1.0)
    assert (early[1:mid] < 0).all() and (early[mid + 1:-1] > 0).all()
    assert np.array_equal(early[mid:], half[mid:])


def test_trough_position_in_the_signal_and_the_truth():
    d = S.generate(quiet(sw_trough_pos=0.3, blocks=[{'stage': 'N3', 'minutes': 1.0, 'sw_density': 1.0}]))
    row = d['truth'].iloc[0]
    assert row.trough_pos == 0.3 and row.neg_peak_s == pytest.approx(row.start_s + 0.3 * row.d_neg_s)
    f3 = linked(d, 'F3')
    assert abs(f3.argmin() / d['sfreq'] - row.neg_peak_s) <= 1 / d['sfreq']
    f3_row = d['truth_channels'].set_index('channel').loc['F3']
    assert f3_row['neg_peak_s'] == pytest.approx(row.neg_peak_s)


def test_trough_draws_leave_the_other_streams_alone():
    """Drawing the trough positions (sd > 0) changes nothing else: the same waves at the same places."""
    p = quiet(sw_ptp_sd_uV=20.0, sw_d_neg_sd_s=0.1, blocks=[{'stage': 'N3', 'minutes': 2.0, 'sw_density': 6.0}])
    a = S.generate(p)
    b = S.generate(dict(p, sw_trough_pos_sd=0.1))
    columns = ['start_s', 'd_neg_s', 'd_pos_s', 'amp_uV', 'ratio']
    pd.testing.assert_frame_equal(a['truth'][columns], b['truth'][columns])
    assert (a['truth']['trough_pos'] == 0.5).all()
    drawn = b['truth'].loc[b['truth']['kind'] == 'sw', 'trough_pos']
    assert drawn.std() > 0.03 and drawn.between(*S.TROUGH_POS_RANGE).all()


# --- the slow waves by stage (version 4) ---------------------------------------------------------------------------

def quiet_by_stage(**changes):
    """Slow waves by stage alone: no background, no rhythm, every wave the median of its stage, from sw_origin with the
    median spread, no propagation."""
    p = S.scenario_params('Younger adult (ANPHY)')
    p.update(background='uniform', bg_uV=0.0, white_uV=0.0, alpha_uV=0.0, spindle_density=0.0, distractor_density=0.0,
             origin_sd_lr_cm=0.0, origin_sd_ap_cm=0.0, sw_spread_log_sd=0.0, speed_m_s=0.0)
    for stage in S.STAGES:
        p['stage_waves'][stage].update(ptp_log_sd=0.0, ratio_log_sd=0.0, d_neg_sd_s=0.0, d_pos_sd_s=0.0,
                                       trough_pos_sd=0.0)
    p.update(changes)
    return p


def test_head_sphere_fits_the_electrodes():
    from scipy.optimize import least_squares
    p = np.array([v for k, v in S.POSITIONS.items() if k not in ('LPA', 'RPA', 'NASION')])
    fit = least_squares(lambda q: np.linalg.norm(p - q[:3], axis=1) - q[3], [0, 0, 0.04, 0.1]).x
    assert np.allclose(fit[:3], S.HEAD_CENTRE_M, atol=1e-4) and fit[3] == pytest.approx(S.HEAD_RADIUS_M, abs=1e-4)
    for name in ('Fz', 'Cz', 'F3', 'TP9', 'Oz'):
        assert abs(np.linalg.norm(S.POSITIONS[name] - S.HEAD_CENTRE_M) - S.HEAD_RADIUS_M) < 0.004
    # an offset on the scalp: on the sphere, to the right and to the front of its centre
    right, front = S.scalp_offset(S.POSITIONS['Fz'], 0.03, 0.0), S.scalp_offset(S.POSITIONS['Fz'], 0.0, 0.03)
    for point in (right, front):
        assert np.linalg.norm(point - S.HEAD_CENTRE_M) == pytest.approx(S.HEAD_RADIUS_M)
    centre = S.on_scalp(S.POSITIONS['Fz'])
    assert right[0] - centre[0] > 0.025 and abs(right[1] - centre[1]) < 0.005      # the sphere bends it a little
    # to the front of Fz: forward and down, along the forehead
    assert front[1] - centre[1] > 0.012 and front[2] < centre[2] and abs(front[0] - centre[0]) < 0.001


def test_wave_template_sharpness_and_positive_peak():
    fs, d_neg, d_pos = 1000, 0.5, 0.6
    mid = int(round(d_neg * fs))
    former = S.wave_template(fs, d_neg, d_pos, 0.4, 0.4)
    assert np.array_equal(S.wave_template(fs, d_neg, d_pos, 0.4, 0.4, 1.0, 1.0, 0.5), former)
    sharp = S.wave_template(fs, d_neg, d_pos, 0.4, 0.4, sharpness=1.5, pos_sharpness=1.2, pos_peak=0.42)
    # the same trough (depth, place) and zero crossings, a narrower trough, the positive peak at 42 % of its phase
    assert sharp.min() == pytest.approx(-1.0) and np.argmin(sharp) == np.argmin(former)
    assert (sharp[1:mid] < 0).all() and (sharp[mid + 1:-1] > 0).all()
    assert (sharp < -0.5).sum() < (former < -0.5).sum()
    assert abs(np.argmax(sharp) - (mid + 0.42 * d_pos * fs)) <= 1 and sharp.max() == pytest.approx(0.4, rel=1e-4)


def test_two_slopes_bend_at_the_knee():
    f = np.linspace(0.1, 60, 600)
    one = S._two_slopes(2.0, 2.0, 0.5)(f)
    assert np.array_equal(one, S._power_law(2.0, 0.5)(f))          # one exponent: the law of version 3 itself
    two = S._two_slopes(1.5, 4.0, 0.5)(f)
    power = two ** 2
    low, high = (f > 2) & (f < 6), (f > 35) & (f < 60)
    for band, exponent in ((low, 1.5), (high, 4.0)):
        slope = -np.polyfit(np.log10(f[band]), np.log10(power[band]), 1)[0]
        assert slope == pytest.approx(exponent, abs=0.25)
    assert np.allclose(two[f < 0.5], two[0])                       # flat below the floor


def test_the_anphy_scenarios():
    young, older = S.scenario_params('Younger adult (ANPHY)'), S.scenario_params('Older adult (ANPHY)')
    for p in (young, older):
        assert p['slow_waves'] == 'by stage' and p['background'] == 'by stage' and p['target_ptp_uV'] == 75.0
        assert sum(b['minutes'] for b in p['blocks']) == 45.0
    assert {b['stage']: b['sw_density'] for b in young['blocks']} == S.ANPHY_DENSITY
    for stage in ('N2', 'N3'):
        assert older['stage_waves'][stage]['ptp_uV'] == pytest.approx(young['stage_waves'][stage]['ptp_uV'] * 75 / 123,
                                                                      abs=0.05)
        assert older['stage_waves'][stage]['ptp_log_sd'] == young['stage_waves'][stage]['ptp_log_sd']
    assert {b['stage']: b['minutes'] for b in older['blocks']} == S.OLDER_MINUTES
    assert [b['sw_density'] for b in older['blocks'] if b['stage'] == 'N3'] == [round(S.ANPHY_DENSITY['N3'] * 3.6 / 3.8,
                                                                                       2)]
    assert S.scenario_params('Wake local sleep')['target_ptp_uV'] == 20.0
    assert S.scenario_params('Younger adult')['target_ptp_uV'] == 0.0     # the former scenarios as they were


def test_a_median_wave_has_the_asked_amplitude_shape_and_place():
    d = S.generate(quiet_by_stage(blocks=[{'stage': 'N3', 'minutes': 0.5, 'sw_density': 2.0}]))
    sw = d['truth']
    assert len(sw) == 1 and (sw['kind'] == 'sw').all()
    row = sw.iloc[0]
    f3 = linked(d, 'F3')
    median = S.STAGE_WAVES['N3']['ptp_uV']
    assert f3.max() - f3.min() == pytest.approx(median, rel=1e-3) and row.ptp_ref_uV == pytest.approx(median)
    assert abs(f3.argmin() / d['sfreq'] - row.neg_peak_s) <= 1 / d['sfreq']
    assert abs(f3.argmax() / d['sfreq'] - row.pos_peak_s) <= 1 / d['sfreq']
    assert (row.sharpness, row.pos_sharpness, row.pos_peak) == (1.5, 1.2, 0.42)
    # from Fz, on the scalp
    origin = np.array([row.origin_x_m, row.origin_y_m, row.origin_z_m])
    assert np.allclose(origin, S.on_scalp(S.POSITIONS['Fz']))
    assert row.spread_cm == pytest.approx(S.SCENARIOS['Younger adult (ANPHY)']['params']['sw_spread_cm'])
    # the truth rebuilds the signal sample for sample
    rebuilt = S.render_events(d['truth'], d['truth_channels'], d['ch_names'], d['sfreq'], d['data'].shape[1])
    assert np.allclose(rebuilt, d['data'], atol=1e-9)


def test_waves_by_stage_in_trains_and_pauses():
    """Every wave of a block in it, in order, none overlapping; all in one train (share 1), none in a train (share 0),
    or the share asked."""
    def waves(share, density=20.0, minutes=5.0):
        p = quiet_by_stage(blocks=[{'stage': 'N2', 'minutes': 1.0, 'sw_density': 0.0},
                                   {'stage': 'N3', 'minutes': minutes, 'sw_density': density}])
        p['stage_waves']['N3']['train_share'] = share
        p['stage_waves']['N3'].update(d_neg_sd_s=0.15, d_pos_sd_s=0.2)
        d = S.generate(p)
        return d['truth'].sort_values('start_s').reset_index(drop=True), d
    for share in (0.0, 0.5, 1.0):
        sw, d = waves(share)
        assert len(sw) == 100 and (sw['stage'] == 'N3').all() and d['warnings'] == []
        assert (sw['start_s'] >= 60.0).all() and (sw['end_s'] <= d['data'].shape[1] / d['sfreq'] - S.EDGE_S).all()
        assert (sw['start_s'].to_numpy()[1:] >= sw['end_s'].to_numpy()[:-1] - 1e-9).all()
        in_trains = (sw['train_id'] > 0).mean()
        if share == 0.0:
            assert in_trains == 0
        elif share == 1.0:
            assert sw['train_id'].nunique() == 1 and list(sw['train_pos']) == list(range(1, 101))
        else:
            assert 0.4 < in_trains < 0.85
            for _, train in sw[sw['train_id'] > 0].groupby('train_id'):
                assert list(train['train_pos']) == list(range(1, len(train) + 1))
                gaps = train['start_s'].to_numpy()[1:] - train['end_s'].to_numpy()[:-1]
                assert (gaps < 0.3).all()                          # |N(0, 0.05 s)|: no pause inside a train
    # too many waves for the block: the ones that fit, said
    sw, d = waves(0.0, density=80.0, minutes=1.0)
    assert 0 < len(sw) < 80 and 'could not be placed' in d['warnings'][0]
    assert sw['end_s'].max() <= d['data'].shape[1] / d['sfreq'] - S.EDGE_S


def test_waves_by_stage_draw_their_laws():
    p = S.scenario_params('Younger adult (ANPHY)')
    p.update(montage='32 electrodes', blocks=[{'stage': 'N3', 'minutes': 30.0, 'sw_density': 40.0}])
    d = S.generate(p)
    sw = d['truth']
    law = p['stage_waves']['N3']
    logs = np.log(sw['ptp_ref_uV'])
    assert np.exp(np.median(logs)) == pytest.approx(law['ptp_uV'], rel=0.05)
    assert logs.std() == pytest.approx(law['ptp_log_sd'], rel=0.08)
    assert sw['d_neg_s'].mean() == pytest.approx(law['d_neg_s'], abs=0.02)
    assert (sw['train_pos'] > 1).mean() == pytest.approx(law['train_share'], abs=0.05)     # follows the previous one
    assert sw['spread_cm'].between(*S.SPREAD_RANGE_CM).all()
    # the origins on the scalp around Fz, 4 cm left-right drawn in the tangent plane (a little less once brought back
    # onto the sphere, more so as the 13 cm front-back pull the points away)
    origins = sw[['origin_x_m', 'origin_y_m', 'origin_z_m']].to_numpy()
    assert np.allclose(np.linalg.norm(origins - S.HEAD_CENTRE_M, axis=1), S.HEAD_RADIUS_M)
    assert 0.02 < origins[:, 0].std() < 0.04
    assert np.linalg.norm(S.on_scalp(origins.mean(axis=0)) - S.on_scalp(S.POSITIONS['Fz'])) < 0.01
    # propagation: a channel far from the origin sees the trough later
    ch = d['truth_channels']
    first = ch[ch['event_id'] == sw['event_id'].iloc[0]].set_index('channel')
    assert first.loc['O1', 'delay_s'] > first.loc['Fz', 'delay_s']


def test_changing_the_waves_by_stage_keeps_the_rest():
    """A median amplitude or a ratio changed: the same waves at the same places with the same durations, and the
    signal changes by the waves only (the draws do not depend on the values)."""
    p = S.scenario_params('Younger adult (ANPHY)')
    a = S.generate(p, max_minutes=4)
    changed = copy.deepcopy(p)
    changed['stage_waves']['N3']['ptp_uV'] = 120.0
    changed['stage_waves']['N2']['d_neg_sd_s'] = 0.05
    b = S.generate(changed, max_minutes=4)
    n3 = a['truth']['stage'] == 'N3'
    assert np.array_equal(a['truth'].loc[n3, 'start_s'], b['truth'].loc[n3, 'start_s'])
    assert np.allclose(b['truth'].loc[n3, 'ptp_ref_uV'] / a['truth'].loc[n3, 'ptp_ref_uV'],
                       120 / S.STAGE_WAVES['N3']['ptp_uV'])
    n = a['data'].shape[1]
    ev_a = S.render_events(a['truth'], a['truth_channels'], a['ch_names'], a['sfreq'], n)
    ev_b = S.render_events(b['truth'], b['truth_channels'], b['ch_names'], b['sfreq'], n)
    assert np.allclose(a['data'] - b['data'], ev_a - ev_b, atol=1e-9)


def test_fast_spindles_where_they_are_set():
    """N2 with spindles only: the fast ones (13-15 Hz) largest at Pz when set there, at Cz as before."""
    from scipy.signal import welch

    def fast_power(origin):
        p = S.complete_params({'montage': '32 electrodes', 'background': 'by stage', 'white_uV': 0.0,
                               'fast_spindle_origin': origin, 'blocks': [{'stage': 'N2', 'minutes': 2.0}]})
        p['stage_background']['N2'].update(bg_uV=0.0, theta_uV=0.0, beta_uV=0.0, spindle_density=20.0,
                                           distractor_density=0.0)
        d = S.generate(p)
        out = {}
        for name in ('Cz', 'Pz'):
            f, pxx = welch(channel(d, name), d['sfreq'], nperseg=512)
            out[name] = pxx[(f >= 13.5) & (f <= 14.5)].mean()
        return out
    parietal, central = fast_power('Pz'), fast_power('Cz')
    assert parietal['Pz'] > 2 * parietal['Cz'] and central['Cz'] > 2 * central['Pz']
