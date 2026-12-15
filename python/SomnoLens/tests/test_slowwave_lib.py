"""The slow-wave lab's detectors and selection rules (slowwave_lib): re-referencing, each detector on clean simulated
waves, the inventory against Claudia's own loop, the per-epoch loss at an epoch boundary, the exclusions of Andrillon
2021 and Muehlroth 2019, the selection rules on hand-made tables. Synthetic signals only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import slowwave_lib as L          # noqa: E402
import slowwave_sim_lib as S      # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.toolsw]


def place(x, sfreq, start_s, d_neg, d_pos, neg_uV, pos_uV):
    """Add one wave (negative half-sine then positive one) to x, starting at start_s."""
    s = int(round(start_s * sfreq))
    t = np.arange(int(round((d_neg + d_pos) * sfreq))) / sfreq
    x[s:s + len(t)] += np.where(t < d_neg, -neg_uV * np.sin(np.pi * t / d_neg),
                                pos_uV * np.sin(np.pi * (t - d_neg) / d_pos))
    return s / sfreq + d_neg / 2           # the negative peak


# --- re-referencing ------------------------------------------------------------------------------------------------

def test_electrode_side():
    assert [L.electrode_side(c) for c in ('F3', 'C4', 'PO10', 'Fz', 'FCz', 'M1', 'M2', 'TP9')] == \
        ['left', 'right', 'right', 'midline', 'midline', 'left', 'right', 'left']


def test_rereference():
    names = ['F3', 'C4', 'Fz', 'M1', 'M2']
    data = np.array([[1.0], [2.0], [3.0], [10.0], [20.0]])
    out, eeg = L.rereference(data, names, 'contralateral mastoid', ('M1', 'M2'))
    assert eeg == ['F3', 'C4', 'Fz'] and out[:, 0].tolist() == [1 - 20, 2 - 10, 3 - 15]
    out, _ = L.rereference(data, names, 'linked mastoids', ('M1', 'M2'))
    assert out[:, 0].tolist() == [-14, -13, -12]
    out, _ = L.rereference(data, names, 'average', ('M1', 'M2'))
    assert out[:, 0].tolist() == pytest.approx([1 - 7.2, 2 - 7.2, 3 - 7.2])
    # M2 is the recording reference: absent, and 0 against itself
    out, _ = L.rereference(data[[0, 1, 2, 3]], names[:4], 'contralateral mastoid', ('M1', 'M2'), 'M2')
    assert out[:, 0].tolist() == [1, 2 - 10, 3 - 5]
    with pytest.raises(ValueError, match='M2 is not in the recording'):
        L.rereference(data[[0, 1, 2, 3]], names[:4], 'linked mastoids', ('M1', 'M2'))


def test_stage_codes():
    codes = L.stage_codes(['W', 'N2', 'N3'], 100 * 90, 100)
    assert codes[0] == 0 and codes[100 * 30] == 2 and codes[-1] == 3
    assert L.stage_codes(None, 10, 100) is None


# --- the inventory is Claudia's loop -------------------------------------------------------------------------------

def claudia_loop(this_eeg_chan, newsfreq=100, thr_value=0.1, smooth_window=5):
    """ClaudiaSompark_2_allw_detect.py, lines 152-276, copied (only the values the comparison needs are returned)."""
    zero_crossing = (this_eeg_chan > 0).astype(int)
    pos_crossing_idx = list(np.where(np.diff(zero_crossing) > 0)[0] + 1)
    neg_crossing_idx = list(np.where(np.diff(zero_crossing) < 0)[0] + 1)
    der_eeg_chan = np.convolve(np.diff(this_eeg_chan), np.ones((smooth_window,)) / smooth_window, mode='valid')
    thr_crossing = (der_eeg_chan > thr_value).astype(int)
    difference = np.diff(thr_crossing)
    peaks = np.where(difference == -1)[0] + 1
    troughs = np.where(difference == 1)[0] + 1
    peaks = peaks[this_eeg_chan[peaks] > 0]
    troughs = troughs[this_eeg_chan[troughs] < 0]
    out = []
    if len(neg_crossing_idx) < 2 or len(pos_crossing_idx) < 1:
        return out
    start = 0
    if pos_crossing_idx[0] < neg_crossing_idx[0]:
        pos_crossing_idx = pos_crossing_idx[1:]
    for wndx in range(start, len(neg_crossing_idx) - 1):
        wavest = neg_crossing_idx[wndx]
        wavend = neg_crossing_idx[wndx + 1]
        if wavest >= der_eeg_chan.shape[0]:
            continue
        mxdn = np.abs(np.min(der_eeg_chan[wavest:pos_crossing_idx[wndx]])) * newsfreq
        mxup = np.max(der_eeg_chan[wavest:pos_crossing_idx[wndx]]) * newsfreq
        tp1 = np.where(troughs > wavest)
        tp2 = np.where(troughs < wavend)
        negpeaks = troughs[np.intersect1d(tp1, tp2)]
        if np.size(negpeaks) == 0:
            continue
        tp1 = np.where(peaks > wavest)
        tp2 = np.where(peaks <= wavend)
        pospeaks = peaks[np.intersect1d(tp1, tp2)]
        if np.size(pospeaks) == 0:
            pospeaks = np.append(pospeaks, wavend)
        poszx = pos_crossing_idx[wndx]
        b = [np.min(this_eeg_chan[negpeaks])][0]
        c = [np.max(this_eeg_chan[pospeaks])][0]
        out.append((wavest, wavend, poszx, np.abs(b), c, c - b, len(negpeaks), mxdn, mxup))
    return out


def test_inventory_is_claudias_loop():
    rng = np.random.default_rng(3)
    x = 30 * S._shaped_noise(rng, 100 * 120, 100, lambda f: np.exp(-0.5 * ((f - 1.5) / 1.0) ** 2))
    expected = claudia_loop(x)
    rows = L.inventory_segment(x, 100)
    got = [(round(r['start_s'] * 100), round(r['end_s'] * 100), round(r['mid_crossing_s'] * 100),
            r['neg_amp_deriv_uV'], r['pos_amp_deriv_uV'], r['ptp_deriv_uV'], r['n_negpeaks'], r['max_down_slope'],
            r['max_up_slope']) for r in rows]
    assert len(expected) > 50
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        assert g[:3] == e[:3] and g[6] == e[6]
        assert np.allclose(g[3:6] + g[7:], e[3:6] + e[7:])


# --- every detector on clean waves ---------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def clean():
    """Six isolated slow waves of 180 uV PTP (F3, linked mastoids) in 3 min of N3, a white floor only (YASA skips a
    channel with no signal at all)."""
    p = S.scenario_params('Younger adult')
    p.update(background='uniform', bg_uV=0.0, alpha_uV=0.0, spindle_density=0.0, distractor_density=0.0, sw_ptp_uV=180.0,
             sw_ptp_sd_uV=0.0,
             sw_ratio_sd=0.0, sw_d_neg_sd_s=0.0, sw_d_pos_sd_s=0.0, origin_jitter_cm=0.0,
             blocks=[{'stage': 'N3', 'minutes': 3.0, 'sw_density': 2.0}])
    return S.generate(p)


@pytest.mark.parametrize('method', list(L.METHODS))
def test_every_detector_finds_clean_waves(clean, method):
    overrides = {'rule': 'none'}
    if L.METHODS[method]['detector'] == 'muehlroth':
        # its z-score rule takes the waves for artefacts when nothing else moves (tested on its own below)
        overrides['settings'] = {'artefacts': False}
    found = L.run_method(method, clean['data'], clean['ch_names'], clean['sfreq'], clean['stages'], ('M1', 'M2'),
                         overrides=overrides)
    f3 = found[found['channel'] == 'F3']['neg_peak_s'].to_numpy()
    tc = clean['truth_channels'].merge(clean['truth'][['event_id', 'kind', 'start_s', 'end_s']], on='event_id',
                                       suffixes=('', '_origin'))
    waves = tc[(tc['kind'] == 'sw') & (tc['channel'] == 'F3')]
    if L.METHODS[method]['settings'].get('mode') == 'epoch':
        # per epoch, only the waves well inside an epoch can be found
        inside = (waves['start_s'] % 30 > 1) & (waves['start_s'] % 30 + 1.3 < 29)
        waves = waves[inside]
    assert len(waves) >= 4
    for t in waves['neg_peak_s']:
        assert np.min(np.abs(f3 - t)) <= 0.15


def test_the_three_slopes_of_a_wave():
    """A wave of 80 uV depth, its trough at a quarter of its 0.6 s negative half-wave, a 40 uV positive half."""
    fs, d_neg, d_pos = 1000, 0.6, 0.8
    x = 80 * S.wave_template(fs, d_neg, d_pos, 0.5, trough_pos=0.25)
    row = L._wave_row(x, fs, 0, int(round(d_neg * fs)), len(x))
    assert row['slope_down'] == pytest.approx(80 / (0.25 * d_neg), rel=0.01)
    assert row['slope_up_zc'] == pytest.approx(80 / (0.75 * d_neg), rel=0.01)
    assert row['slope_up'] == pytest.approx(120 / (0.75 * d_neg + d_pos / 2), rel=0.01)


def test_slope_up_zc_is_yasas_slope(clean):
    """slope_up_zc = the trough's amplitude over the time from the trough to the mid crossing: YASA's own Slope."""
    import yasa
    data, eeg = L.rereference(clean['data'], clean['ch_names'], 'contralateral mastoid', ('M1', 'M2'))
    x = data[eeg.index('F3')]
    ours = L.detect_yasa(x[None, :], ['F3'], clean['sfreq'], preset='yasa_default')
    theirs = yasa.sw_detect(x, clean['sfreq'], coupling=False, remove_outliers=False, verbose='ERROR',
                            **L.YASA_PRESETS['yasa_default']).summary()
    assert len(ours) == len(theirs) > 0
    assert np.allclose(ours['slope_up_zc'], theirs['Slope'])


def test_epoch_mode_loses_a_wave_on_an_epoch_boundary():
    sfreq = 256
    x = np.zeros(int(90 * sfreq))
    on_boundary = place(x, sfreq, 29.5, 0.55, 0.72, 100, 60)      # negative half in epoch 0, positive in epoch 1
    inside = place(x, sfreq, 45.0, 0.55, 0.72, 100, 60)
    stages = ['N3', 'N3', 'N3']
    for mode in ('epoch', 'continuous'):
        found = L.detect_inventory(x[None], ['F3'], sfreq, stages, mode=mode)
        big = found[found['ptp_uV'] > 100]
        near = lambda t: big[np.abs(big['neg_peak_s'] - t) <= 0.15]
        assert len(near(inside)) == 1
        if mode == 'epoch':
            assert near(on_boundary).empty
        else:
            assert len(near(on_boundary)) == 1 and bool(near(on_boundary)['crosses_epoch_boundary'].iloc[0])


# --- exclusions of Andrillon 2021 and Muehlroth 2019 ---------------------------------------------------------------

def test_andrillon_exclusions():
    sfreq = 128
    x = np.zeros(60 * sfreq)
    kept = place(x, sfreq, 10.0, 0.2, 0.2, 60, 30)
    blink_like = place(x, sfreq, 20.0, 0.2, 0.2, 60, 120)          # positive peak > 75 uV
    near_spike = place(x, sfreq, 30.0, 0.2, 0.2, 60, 30)
    x[int(30.9 * sfreq)] += 300                                    # a sample > 150 uV within 1 s of the wave
    found = L.detect_andrillon(x[None], ['F3'], sfreq)
    big = found[found['ptp_uV'] > 40]
    near = lambda t: (np.abs(big['neg_peak_s'] - t) <= 0.15).any()
    assert near(kept) and not near(blink_like) and not near(near_spike)


def test_muehlroth_stages_and_artefacts():
    sfreq = 128
    rng = np.random.default_rng(0)
    x = 3.0 * rng.standard_normal(150 * sfreq)                     # a floor that keeps normal waves under z = 5
    stages = ['N2', 'N2', 'W', 'N2', 'N2']
    kept = place(x, sfreq, 10.0, 0.5, 0.75, 80, 50)
    in_wake = place(x, sfreq, 70.0, 0.5, 0.75, 80, 50)
    in_artefact = place(x, sfreq, 100.0, 0.5, 0.75, 80, 50)
    x[int(100.2 * sfreq):int(100.6 * sfreq)] += 600                # a 1 s segment with a range > 500 uV
    bad = L.muehlroth_artefacts(x[None], sfreq)
    assert bad[int(100.5 * sfreq)] and not bad[int(10.5 * sfreq)]
    found = L.detect_muehlroth(x[None], ['F3'], sfreq, stages)
    near = lambda t: (np.abs(found['neg_peak_s'] - t) <= 0.15).any()
    assert near(kept) and not near(in_wake) and not near(in_artefact)
    assert set(found['stage']) == {'N2'}


# --- selection rules -----------------------------------------------------------------------------------------------

def table(ptp, channel='F3', stage='N2', neg_dur=0.5, period=1.2, neg_amp=None, pos_amp=None):
    ptp = np.asarray(ptp, dtype=float)
    neg_amp = ptp * 0.6 if neg_amp is None else np.asarray(neg_amp, dtype=float)
    pos_amp = ptp - neg_amp if pos_amp is None else np.asarray(pos_amp, dtype=float)
    return pd.DataFrame({'channel': channel, 'stage': stage, 'neg_peak_s': np.arange(len(ptp), dtype=float),
                         'ptp_uV': ptp, 'neg_amp_uV': neg_amp, 'pos_amp_uV': pos_amp, 'neg_dur_s': neg_dur,
                         'period_s': period})


def test_morphology_and_ptp75():
    df = pd.concat([table([50.0]), table([50.0], neg_dur=0.2), table([50.0], period=2.5),
                    table([400.0], neg_amp=[300.0]), table([20.0], neg_amp=[15.0], pos_amp=[5.0]),
                    table([80.0])], ignore_index=True)
    assert L.rule_morphology(df)['ptp_uV'].tolist() == [50.0, 80.0]
    assert L.rule_ptp75(df)['ptp_uV'].tolist() == [80.0]
    # a changed bound: a negative half-wave of 0.2 s kept, a PTP of 50 uV enough
    assert L.rule_morphology(df, neg_dur_s=(0.1, 1.0))['ptp_uV'].tolist() == [50.0, 50.0, 80.0]
    assert L.rule_ptp75(df, ptp_min_uV=50.0)['ptp_uV'].tolist() == [50.0, 80.0]


def test_percentile_rules_per_scope():
    values = np.arange(1, 101, dtype=float) + 20            # 21..120 uV, all inside the morphology
    df = pd.concat([table(values, channel='F3', stage='N2'), table(values * 0.5 + 20, channel='C3', stage='N2'),
                    table(values, channel='F3', stage='N3')], ignore_index=True)
    top = L.RULES['top'](df)                                # top 10 % by default (Claudia's p_90)
    assert top.groupby(['channel', 'stage']).size().tolist() == [10, 10, 10]
    # X = 20 is Claudia's p_80, computed as before (above the 80th percentile of the group)
    p80 = L._above_group_threshold(L.rule_morphology(df), lambda v: np.percentile(v, 80), 'channel_stage')
    pd.testing.assert_frame_equal(L.RULES['top'](df, top_pct=20.0), p80)
    assert all(19 <= k <= 20 for k in p80.groupby(['channel', 'stage']).size())
    # per channel only: F3's N2 and N3 waves share one threshold
    top_channel = L.RULES['top'](df, scope='channel')
    assert len(top_channel[top_channel['channel'] == 'F3']) == 20
    # Andrillon's top 10 % keeps waves the morphology would remove
    odd = pd.concat([df, table([500.0], neg_dur=2.0)], ignore_index=True)
    assert 500.0 in L.RULES['top_all'](odd)['ptp_uV'].tolist()
    assert 500.0 not in L.RULES['top'](odd)['ptp_uV'].tolist()


def test_mean125():
    df = table([40.0, 40.0, 40.0, 40.0, 100.0])             # mean 52, threshold 65
    out = L.rule_mean125(df)
    assert out['ptp_uV'].tolist() == [100.0] and out['threshold_uV'].iloc[0] == pytest.approx(65.0)
    assert L.rule_mean125(df, factor=2.0).empty             # threshold 104


def test_muehlroth_needs_both_trough_and_ptp():
    ptp = [50.0, 50.0, 50.0, 150.0, 150.0]
    neg = [30.0, 30.0, 30.0, 120.0, 40.0]                  # the last one: large PTP, shallow trough
    out = L.rule_muehlroth(table(ptp, neg_amp=neg))
    assert out['neg_amp_uV'].tolist() == [120.0]
    assert len(L.rule_muehlroth(table(ptp, neg_amp=neg), factor=0.5)) == 5     # thresholds 25 and 45 uV: all kept


def test_exgauss_threshold():
    rng = np.random.default_rng(1)
    k, loc, scale = 2.0, 40.0, 8.0
    ptp = L.stats.exponnorm.rvs(k, loc, scale, size=3000, random_state=rng)
    ptp = ptp[ptp < 150]
    grid = np.arange(0, ptp.max(), 0.1)
    true_threshold = 2 * grid[np.argmax(L.stats.exponnorm.pdf(grid, k, loc, scale))]
    assert L.exgauss_threshold(ptp, 'N2') == pytest.approx(true_threshold, rel=0.1)
    assert L.exgauss_threshold(ptp, 'N3') == 75.0           # 2 x the mode is above 75 uV: capped in N3
    assert np.isnan(L.exgauss_threshold(ptp[:2], 'N2'))
    out = L.rule_exgauss(table(ptp))
    assert (out['ptp_uV'] > out['threshold_uV']).all() and len(out) > 0
    # a changed factor and N3 cap
    assert L.exgauss_threshold(ptp, 'N2', factor=1.0) == pytest.approx(true_threshold / 2, rel=0.1)
    assert L.exgauss_threshold(ptp, 'N3', n3_cap_uV=60.0) == 60.0
    assert len(L.rule_exgauss(table(ptp), factor=1.5)) > len(out)


# --- the values a user can change (phase 4f) -----------------------------------------------------------------------

def test_paper_values_are_the_defaults():
    """Every value the page offers starts at what the detector and the rule use when nothing is changed."""
    import inspect
    for method, spec in L.METHODS.items():
        values = L.paper_values(method)
        rule_args = inspect.signature(L.RULES[spec['rule']]).parameters
        for part, key, label, unit, value in values:
            if part == 'rule_settings' and key in rule_args:
                assert tuple(np.atleast_1d(rule_args[key].default)) == tuple(np.atleast_1d(value)), (method, key)
        assert [k for p, k, *_ in values if p == 'settings'] == [k for k, *_ in L.DETECTOR_VALUES[spec['detector']]]
    assert dict((k, v) for _, k, _l, _u, v in L.paper_values('massimini2004'))['amp_ptp'] == (140, 350)
    assert dict((k, v) for _, k, _l, _u, v in L.paper_values('arthur_exgauss'))['band'] == (0.5, 8.0)
    assert set(L.DEFAULT_METHODS) < set(L.METHODS) and len(L.DEFAULT_METHODS) == 5


def test_presets_and_philosophies():
    """One YASA algorithm with five presets (one detector, other values; Thomas Noemie other stages too); two
    philosophies of selection, the inventory alone as the recall ceiling."""
    assert L.YASA_METHODS[0] == 'carrier2011' and all(L.METHODS[m]['detector'] == 'yasa' for m in L.YASA_METHODS)
    assert set(L.PRESET_NAMES) == set(L.YASA_METHODS) and L.PRESET_NAMES['carrier2011'] == 'Carrier 2011'
    assert {m for m, spec in L.METHODS.items() if spec['detector'] == 'yasa'} == set(L.YASA_METHODS)
    assert L.METHODS['thomas_noemie']['include'] == ('N1', 'N2', 'N3', 'R')
    assert L.METHODS['carrier2011']['include'] == ('N2', 'N3')
    assert {spec['philosophy'] for spec in L.METHODS.values()} == {'1', '2', 'none'}
    assert {m for m, spec in L.METHODS.items() if spec['philosophy'] == 'none'} == {
        'inventory_all', 'inventory_morphology', 'inventory_morphology_epoch'}
    # a short name for the figures, one per method, on one line of a legend (the full label for the tables)
    shorts = [spec['short'] for spec in L.METHODS.values()]
    assert len(set(shorts)) == len(shorts) and max(len(s) for s in shorts) <= 18
    assert L.short_label('arthur_exgauss') == 'Arthur ex-Gaussian' and L.short_label('gone_v2') == 'gone_v2'


def test_variants_are_methods_with_their_own_values():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=3)
    args = (d['data'], d['ch_names'], d['sfreq'], d['stages'], ('M1', 'M2'))
    try:
        L.set_variants({'carrier2011_v2': ('carrier2011', 'YASA (Carrier 2011) #2')})
        assert L.METHODS['carrier2011_v2']['label'] == 'YASA (Carrier 2011) #2'
        assert L.short_label('carrier2011_v2') == 'YASA Carrier #2'
        assert L.paper_values('carrier2011_v2') == L.paper_values('carrier2011')
        changed = {'settings': {'amp_ptp': (40, 350), 'amp_neg': (20, 200)}}
        variant = L.run_method('carrier2011_v2', *args, overrides=changed)
        base = L.run_method('carrier2011', *args, overrides=changed)
        assert set(variant['method']) == {'carrier2011_v2'}
        pd.testing.assert_frame_equal(variant.drop(columns='method'), base.drop(columns='method'))
        # the next set replaces the former variants
        L.set_variants({'thomas_carl_v2': ('thomas_carl', 'YASA (Thomas, Carl) #2')})
        assert 'carrier2011_v2' not in L.METHODS and 'thomas_carl_v2' in L.METHODS
        with pytest.raises(ValueError, match='not a method of the catalogue'):
            L.set_variants({'x_v2': ('thomas_carl_v2', 'nested')})
    finally:
        L.set_variants({})
    assert not any('base' in spec for spec in L.METHODS.values())
    assert L.variant_id('carrier2011', 1) == 'carrier2011' and L.variant_id('carrier2011', 3) == 'carrier2011_v3'


def test_changed_values_reach_the_detector_and_the_rule():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=3)
    args = (d['data'], d['ch_names'], d['sfreq'], d['stages'], ('M1', 'M2'))
    paper = L.run_method('carrier2011', *args)
    lower = L.run_method('carrier2011', *args, overrides={'settings': {'amp_ptp': (40, 350), 'amp_neg': (20, 200)}})
    assert len(lower) > len(paper) and lower['ptp_uV'].min() < 75
    top10 = L.run_method('inventory_top', *args)
    top20 = L.run_method('inventory_top', *args, overrides={'rule_settings': {'top_pct': 20.0}})
    assert len(top20) > len(top10)
    assert L.method_spec('inventory_top', {'rule_settings': {'top_pct': 20.0}})['rule_settings'] == {'top_pct': 20.0}


# --- the catalogue -------------------------------------------------------------------------------------------------

def test_every_method_gives_the_same_table():
    d = S.generate(S.scenario_params('Younger adult'), max_minutes=2)
    for method in L.METHODS:
        selected, candidates = L.run_method(method, d['data'], d['ch_names'], d['sfreq'], d['stages'], ('M1', 'M2'),
                                            with_candidates=True)
        assert list(selected.columns[:len(L.COLUMNS)]) == L.COLUMNS
        assert set(selected['method']) <= {method}
        assert set(selected['reference']) <= {L.METHODS[method]['reference']}
        assert set(selected['channel']) <= {'F3', 'C3', 'O1'}
        keys = set(zip(candidates['channel'], candidates['neg_peak_s']))
        assert all(k in keys for k in zip(selected['channel'], selected['neg_peak_s']))
