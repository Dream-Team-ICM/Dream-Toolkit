"""The near-identical channels check (channel_check_lib, page 6bis): the electrical distance of every pair of EEG channels
on 2-s epochs, the near-identical pairs and their groups, and which member of a group records its own site. Then page
6bis (identical_channels_lib and the page itself) on BrainVision recordings written by hand. Synthetic signals and
standard electrode positions only."""
import os
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import channel_check_lib as CC       # noqa: E402
import identical_channels_lib as ICL     # noqa: E402
from brainvision_files import write_brainvision     # noqa: E402
from nbdriver import NotebookSession                # noqa: E402

T6BIS = 'tools/6bis_identical_channels_voila.ipynb'

SFREQ = 100
# A 33-electrode cap (standard 10-05 positions): more than HD_CHANNEL_THRESHOLD healthy electrodes around any group
CAP = ['Fp1', 'Fp2', 'AF3', 'AF4', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'Cz', 'C4', 'T8',
       'CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4', 'P8', 'PO3', 'PO4', 'PO8', 'O1', 'Oz', 'O2']
STANDARD = mne.channels.make_standard_montage('colin27_1005').get_positions()['ch_pos']


def raw_of(uv, names):
    """A Raw of `uv` (n channels, n times, in uV)."""
    return mne.io.RawArray(uv * 1e-6, mne.create_info(names, SFREQ, 'eeg'), verbose=False)


def cap_distances(carried=None):
    """Median distances of a healthy CAP: 15 uV^2 per cm between two electrodes (about what healthy neighbours give).
    Each carried channel {channel: host} records its host's site: the host's distances, and 0.5 uV^2 to it."""
    out = np.array([[1500 * np.linalg.norm(STANDARD[a] - STANDARD[b]) for b in CAP] for a in CAP])
    for ch, host in (carried or {}).items():
        i, h = CAP.index(ch), CAP.index(host)
        out[i, :], out[:, i] = out[h, :], out[:, h]
        out[i, h] = out[h, i] = 0.5
    np.fill_diagonal(out, np.nan)
    return out


@pytest.mark.quick
@pytest.mark.tool6bis
def test_the_electrical_distance_of_every_pair():
    rng = np.random.default_rng(0)
    n = 10 * 30 * SFREQ                       # ten 30-s epochs
    a = rng.normal(0, 20, n)
    uv = np.vstack([a, a + rng.normal(0, 0.3, n), rng.normal(0, 20, n), rng.normal(0, 20, n)])
    distances, stds = CC.epoch_distances_uV2(raw_of(uv, ['A', 'B', 'C', 'D']), ['A', 'B', 'C', 'D'], np.arange(10))
    assert distances.shape == (10, 6) and distances.dtype == np.float32 and stds.shape == (10, 4)
    # pairs in np.triu_indices order: A-B, A-C, A-D, B-C, B-D, C-D. B = A + 0.3 uV of noise: about 0.05 uV^2 on 0.5-30 Hz;
    # two independent noises of 20 uV: about 2 x 400 x 29.5 / 50 = 470 uV^2
    assert (distances[:, 0] < 1).all()
    assert (distances[:, 1:] > 300).all() and (distances[:, 1:] < 650).all()
    assert (stds > 10).all()
    one, stds_one = CC.epoch_distances_uV2(raw_of(uv[:1], ['A']), ['A'], np.arange(10))    # one channel: no pair
    assert one.shape == (10, 0) and stds_one.shape == (10, 1)


@pytest.mark.quick
@pytest.mark.tool6bis
def test_the_shares_leave_the_epochs_without_signal_out():
    distances = np.full((9, 3), 50.0, dtype=np.float32)
    distances[:, 0] = 1.0                     # near-identical on every epoch
    distances[:4, 1] = 2.0                    # on 4 of 9 epochs
    stds = np.full((9, 4), 20.0)
    shares, n = CC.near_identical_shares(distances, stds)
    assert shares.tolist() == pytest.approx([1, 4 / 9, 0]) and n == 9
    assert CC.near_identical_shares(distances, stds, cutoff=60)[0].tolist() == [1, 1, 1]
    # the flat end of a night: every distance near zero, left out
    shares, n = CC.near_identical_shares(np.vstack([distances, np.zeros((5, 3), np.float32)]),
                                         np.vstack([stds, np.full((5, 4), 1e-6)]))
    assert shares.tolist() == pytest.approx([1, 4 / 9, 0]) and n == 9
    shares, n = CC.near_identical_shares(distances, np.zeros((9, 4)))          # no epoch holds a signal
    assert np.isnan(shares).all() and n == 0
    thirds = CC.shares_by_third(distances, stds)                               # epochs 0-2, 3-5, 6-8
    assert thirds[:, 1].tolist() == pytest.approx([1, 1 / 3, 0])
    assert CC.median_distances(distances, stds).tolist() == [1, 50, 50]
    assert np.isnan(CC.median_distances(distances, np.zeros((9, 4)))).all()


@pytest.mark.quick
@pytest.mark.tool6bis
def test_only_the_eeg_channels_are_compared():
    names = ['C3', 'TP9', 'EMG 1', 'EMG JG', 'EOG G', 'ECG', 'Thor', 'C4-F3']
    transducers = ['AgAgCl electrode', 'EEG', 'AgAgCl electrode', '', '', '', 'Piezo', '']
    assert CC.eeg_channel_names(names, transducers) == ['C3', 'TP9', 'C4-F3']


@pytest.mark.quick
@pytest.mark.tool6bis
def test_a_chain_of_near_identical_pairs_is_one_group():
    names = ['A', 'B', 'C', 'D', 'E', 'F']
    near = {('A', 'B'), ('B', 'C'), ('D', 'F')}
    alerted = np.array([(names[i], names[j]) in near for i, j in zip(*np.triu_indices(6, 1))])
    assert CC.identical_groups(names, alerted) == [['A', 'B', 'C'], ['D', 'F']]
    assert CC.identical_groups(names, np.zeros(15, bool)) == []
    # the neighbours a host is looked for among: no pair near-identical on more than 20 % of the epochs (E partly carries
    # D's signal, 30 %), not noisy or nearly flat (A)
    shares = np.array([{('A', 'B'): 1.0, ('B', 'C'): 0.9, ('D', 'F'): 0.8, ('D', 'E'): 0.3, ('C', 'E'): 0.2}.get(
        (names[i], names[j]), 0.0) for i, j in zip(*np.triu_indices(6, 1))])
    assert CC.healthy_channels(names, shares) == []
    assert CC.healthy_channels(names, np.where(shares > 0.25, 0.0, shares), bad=['A']) == ['B', 'C', 'D', 'E', 'F']
    assert np.array_equal(CC.square(np.array([1.0, 2.0, 3.0]), 3),
                          np.array([[np.nan, 1, 2], [1, np.nan, 3], [2, 3, np.nan]]), equal_nan=True)


@pytest.mark.quick
@pytest.mark.tool6bis
def test_positions_come_from_the_file_else_from_the_standard_name():
    raw = raw_of(np.zeros((3, 3000)), ['C3', 'T7/T3', 'C4-F3'])
    pos = CC.channel_positions(raw, ['C3', 'T7/T3', 'C4-F3'])
    assert np.allclose(pos['C3'], STANDARD['C3']) and pos['T7/T3'] is None and pos['C4-F3'] is None
    raw.set_montage(mne.channels.make_dig_montage(ch_pos={'C3': [0.01, 0.02, 0.03]}, coord_frame='head'),
                    on_missing='ignore')
    assert np.allclose(CC.channel_positions(raw, ['C3'])['C3'], [0.01, 0.02, 0.03])


@pytest.mark.quick
@pytest.mark.tool6bis
def test_the_host_is_the_member_whose_own_neighbours_match_the_group():
    positions = {ch: STANDARD[ch] for ch in CAP}
    # PO8 records F8's site (a short, a pillow, a wrong holder): F8 is the host, PO8 is carried
    roles, baseline = CC.host_roles([['F8', 'PO8']], CAP, positions, cap_distances({'PO8': 'F8'}), set(CAP) - {'F8', 'PO8'})
    assert roles['F8'][0] == 'host' and roles['PO8'][0] == 'carried'
    assert roles['F8'][1] < CC.HOST_BASELINE * baseline < roles['PO8'][1]
    # F8 and FC6 bridged neighbours (FC6 gets F8's distances), PO8 carried: both neighbours record their own site
    roles, baseline = CC.host_roles([['F8', 'FC6', 'PO8']], CAP, positions, cap_distances({'PO8': 'F8', 'FC6': 'F8'}),
                                    set(CAP) - {'F8', 'FC6', 'PO8'})
    assert [roles[ch][0] for ch in ('F8', 'FC6', 'PO8')] == ['host', 'host', 'carried']
    # the page's reading: the two hosts repeat one signal, keep the one that matches it best
    assert ICL.group_reading(['F8', 'FC6', 'PO8'], roles, baseline) == (
        'F8, FC6 record their region (neighbours joined, a gel bridge?) but repeat one signal: keep one (F8 matches it '
        'best); PO8 carries the signal of F8, FC6: not its own site')
    # F3 and F4 both carry the mean of the two sites: each member matches its own neighbours as well, undecided
    mixed = cap_distances()
    i, j = CAP.index('F3'), CAP.index('F4')
    mean = (mixed[i] + mixed[j]) / 2
    mixed[i, :] = mixed[j, :] = mean
    mixed[:, i] = mixed[:, j] = mean
    mixed[i, j] = mixed[j, i] = 0.5
    roles, _ = CC.host_roles([['F3', 'F4']], CAP, positions, mixed, set(CAP) - {'F3', 'F4'})
    assert roles['F3'][0] == roles['F4'][0] == 'undecided'
    # the reading of an undecided group uses the same baseline factor as the roles: two bridged neighbours a little above
    # the baseline still record their region (keep one), a group far above it records none of its sites (untick all)
    bridged = {'F3': ('undecided', 12.0), 'F4': ('undecided', 13.0)}
    assert ICL.group_reading(['F3', 'F4'], bridged, 10.0).endswith('keep one (F3 matches it best)')
    assert ICL.group_reading(['F3', 'F4'], bridged, 10.0, baseline_factor=1.1).startswith('undecided: none matches')
    assert ICL.group_reading(['F3', 'F4'], {'F3': ('undecided', 16.0), 'F4': ('undecided', 16.0)}, 10.0).startswith(
        'undecided: none matches')
    # without positions, or with a PSG (not more than 12 healthy electrodes placed), no host is named
    roles, baseline = CC.host_roles([['F8', 'PO8']], CAP, {ch: None for ch in CAP}, cap_distances({'PO8': 'F8'}),
                                    set(CAP) - {'F8', 'PO8'})
    assert {ch: role for ch, (role, _) in roles.items()} == {'F8': 'unknown', 'PO8': 'unknown'} and np.isnan(baseline)
    few = CAP[:12] + ['PO8']
    roles, _ = CC.host_roles([['F8', 'PO8']], few, positions, cap_distances({'PO8': 'F8'})[np.ix_(
        [CAP.index(ch) for ch in few], [CAP.index(ch) for ch in few])], set(few) - {'F8', 'PO8'})
    assert roles['F8'][0] == roles['PO8'][0] == 'unknown'


@pytest.mark.quick
@pytest.mark.tool6bis
def test_a_bridge_joins_neighbours_a_distant_pair_does_not():
    xyz = np.array([STANDARD[ch] for ch in CAP])
    spacing = ICL.cap_spacing(xyz)              # the median distance to the nearest electrode: 4.35 cm on this cap
    assert 0.04 < spacing < 0.047
    # F8-FC6 4.4 cm apart (neighbours), F8-PO8 14 cm (distant); Cz-FC1 and Cz-FC2 5.3 cm, FC1-FC2 6.9 cm (over 1.5 times
    # the spacing): a gel bridge spreading over FC1-Cz-FC2 makes FC1-FC2 a bridge too
    near = [('F8', 'FC6'), ('F8', 'PO8'), ('FC6', 'PO8'), ('FC1', 'FC2'), ('FC1', 'Cz'), ('FC2', 'Cz')]
    links = ICL.pair_links(CAP, xyz, near, spacing)
    assert links == {('F8', 'FC6'): 'bridge', ('F8', 'PO8'): 'distant', ('FC6', 'PO8'): 'distant',
                     ('FC1', 'FC2'): 'bridge', ('FC1', 'Cz'): 'bridge', ('FC2', 'Cz'): 'bridge'}
    # FC1-FC2 alone: not neighbours, distant
    assert ICL.pair_links(CAP, xyz, [('FC1', 'FC2')], spacing) == {('FC1', 'FC2'): 'distant'}
    # a position missing, or no spacing (12 placed electrodes or fewer: a PSG)
    missing = xyz.copy()
    missing[CAP.index('PO8')] = np.nan
    assert ICL.pair_links(CAP, missing, near[:2], ICL.cap_spacing(missing)) == {('F8', 'FC6'): 'bridge',
                                                                                ('F8', 'PO8'): 'unknown'}
    assert np.isnan(ICL.cap_spacing(xyz[:12]))
    assert set(ICL.pair_links(CAP, xyz, near, np.nan).values()) == {'unknown'}
    # the counts of a pairs table: F8 is in a bridge and near-identical to the distant PO8, counted once, bridged
    pairs = pd.DataFrame([{'channel_a': a, 'channel_b': b, 'status': 'near-identical', 'link': links[(a, b)]}
                          for a, b in near[:3]] + [{'channel_a': 'O1', 'channel_b': 'O2', 'status': 'partly', 'link': ''}])
    assert ICL.link_counts(pairs) == {'n_bridge_pairs': 1, 'n_bridged_electrodes': 2, 'n_distant_pairs': 2,
                                      'n_distant_electrodes': 1, 'n_unknown_pairs': 0}
    # a table written before the count: None with near-identical pairs, nothing to count without
    assert ICL.link_counts(pairs.drop(columns='link')) is None
    assert ICL.link_counts(pairs.drop(columns='link').iloc[3:]) == dict.fromkeys(ICL.LINK_COLUMNS, 0)


# ---------------------------------------------------------------------------------------------------------
# Page 6bis
# ---------------------------------------------------------------------------------------------------------
OTHERS = ['EOG-L', 'EMG1', 'EMG2']          # never compared: an EOG, two EMG nearly empty on 0.5-30 Hz


def cap_recording(folder, name, carried=None, seed=0, duration_s=600):
    """A BrainVision nap of the CAP where neighbours look alike (40 sources spread over the head, each seen through a
    4-cm Gaussian, + 2 uV of noise per electrode), then an EOG and two EMG. carried = {channel: host}: the channel
    records its host's site (+ 0.3 uV). No [Coordinates]: the positions are the standard ones of the names."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * SFREQ)
    pos = np.array([STANDARD[ch] for ch in CAP])
    centres = pos[rng.integers(0, len(CAP), 40)] + rng.normal(0, 0.01, (40, 3))
    sos = signal.butter(4, [0.5, 30], btype='band', fs=SFREQ, output='sos')
    sources = signal.sosfiltfilt(sos, rng.normal(0, 25, (40, n)), axis=1)
    gain = np.exp(-np.sum((pos[:, None, :] - centres[None]) ** 2, axis=2) / (2 * 0.04 ** 2))
    uv = gain @ sources + rng.normal(0, 2, (len(CAP), n))
    for ch, host in (carried or {}).items():
        uv[CAP.index(ch)] = uv[CAP.index(host)] + rng.normal(0, 0.3, n)
    others = np.vstack([rng.normal(0, 50, n), rng.normal(0, 0.5, n), rng.normal(0, 0.5, n)])
    return write_brainvision(folder, name, np.vstack([uv, others]) / 0.1, CAP + OTHERS, sfreq=SFREQ)


@pytest.mark.quick
@pytest.mark.tool6bis
def test_a_recording_is_read_once_and_its_thresholds_applied_to_what_is_kept(tmp_path):
    path = cap_recording(tmp_path, 'nap01', carried={'PO8': 'F8'})
    result = ICL.analyse_recording(path)
    assert result['names'] == CAP and result['left_out'] == OTHERS and result['n_epochs'] == 20
    ICL.save_result(tmp_path / 'nap01.npz', result)
    kept = ICL.load_result(tmp_path / 'nap01.npz')
    assert kept['names'] == CAP and np.array_equal(kept['distances'], result['distances'])
    applied = ICL.apply_thresholds(kept, ICL.DEFAULTS)
    assert applied['groups'] == [['F8', 'PO8']]
    assert applied['roles']['F8'][0] == 'host' and applied['roles']['PO8'][0] == 'carried'
    pair = applied['pairs'].iloc[0]
    assert (pair['channel_a'], pair['channel_b'], pair['status'], pair['share_pct']) == ('F8', 'PO8', 'near-identical',
                                                                                        100.0)
    assert pair['link'] == 'distant' and 0.04 < applied['spacing'] < 0.047
    channels = applied['channels'].set_index('channel')
    assert channels.loc['PO8', 'reading'] == 'PO8 carries the signal of F8: not its own site'
    assert channels.loc['Fz', 'group'] == '' and channels.loc['Fz', 'cutoff_uV2'] == 3.0
    # a stricter cutoff, from the distances kept: the pair (about 0.05 uV^2) is no longer near-identical
    assert ICL.apply_thresholds(kept, dict(ICL.DEFAULTS, cutoff_uV2=0.01))['groups'] == []
    # tool 2's configuration: its names, its context channel left out
    entry = {'remap': {ch: ('Occ2' if ch == 'O2' else ch) for ch in CAP + ['EOG-L']},
             'context_channels': {'eog_left': 'EOG-L'}}
    originals, names, left_out = ICL.recording_channels(path, entry)
    assert originals == CAP and names[CAP.index('O2')] == 'Occ2' and left_out == OTHERS
    items = ICL.report_items('nap01', kept, applied, ICL.DEFAULTS, stages=['W'] * 5 + ['N2'] * 15)
    ICL.save_report_html(tmp_path / 'nap01_report.html', 'nap01', items)
    ICL.close_figs(items)
    assert (tmp_path / 'nap01_report.html').stat().st_size > 10000


@pytest.mark.quick
@pytest.mark.tool6bis
def test_the_study_summary_counts_what_recurs(tmp_path):
    frames = {}
    # nap04: FC1 and FC2 both carry Cz (a gel bridge spreading over FC1-Cz-FC2: three bridges, FC1-FC2 through Cz)
    for fid, carried in (('nap01', {'PO8': 'F8'}), ('nap02', {'PO8': 'F8', 'O1': 'Fp1'}), ('nap03', {}),
                         ('nap04', {'FC1': 'Cz', 'FC2': 'Cz'})):
        applied = ICL.apply_thresholds(ICL.analyse_recording(cap_recording(tmp_path, fid, carried, seed=3)),
                                       ICL.DEFAULTS)
        for end, table in ((ICL.CHANNELS_END, applied['channels']), (ICL.PAIRS_END, applied['pairs'])):
            applied_path = tmp_path / f'{fid}{end}'
            table.to_csv(applied_path, sep='\t', index=False)
            frames.setdefault(end, []).append(ICL.read_table(applied_path, end))
    per_recording, recurrence, pairs = ICL.study_tables(frames[ICL.CHANNELS_END], frames[ICL.PAIRS_END])
    assert per_recording['n_groups'].tolist() == [1, 2, 0, 1]
    assert per_recording.loc[1, 'carried'] == 'PO8, O1'
    counts = per_recording.set_index('file_id')[ICL.LINK_COLUMNS]
    assert counts.loc['nap01'].tolist() == [0, 0, 1, 2, 0]           # F8-PO8: two electrodes 14 cm apart
    assert counts.loc['nap02'].tolist() == [0, 0, 2, 4, 0]
    assert counts.loc['nap03'].tolist() == [0, 0, 0, 0, 0]
    assert counts.loc['nap04'].tolist() == [3, 3, 0, 0, 0]
    first = recurrence.iloc[0]
    assert (first['channel'], first['n_in_a_group'], first['n_carried']) in {('F8', 2, 0), ('PO8', 2, 2)}
    assert pairs.set_index('pair').loc['F8-PO8', 'n_near_identical'] == 2
    items = ICL.summary_items(per_recording, recurrence, pairs, {'nap01': 'nap01_report.html'})
    summary = items[0][2]
    assert '<b>3</b> bridge(s) between neighbouring electrodes in <b>1</b> recording(s), 3 electrode(s)' in summary
    assert '<b>3</b> near-identical pair(s) between electrodes that are not neighbours in <b>2</b> recording(s), 6 ' \
           'electrode(s)' in summary
    assert 'not counted' not in summary
    ICL.save_report_html(tmp_path / 'summary.html', 'summary', items)
    ICL.close_figs(items)
    # nap01's pairs table written before the count (no link column): its counts empty, the totals without it, a warning
    frames[ICL.PAIRS_END][0] = frames[ICL.PAIRS_END][0].drop(columns='link')
    per_recording, recurrence, pairs = ICL.study_tables(frames[ICL.CHANNELS_END], frames[ICL.PAIRS_END])
    assert per_recording.set_index('file_id').loc['nap01', ICL.LINK_COLUMNS].tolist() == [''] * 5
    summary = ICL.summary_items(per_recording, recurrence, pairs, {})[0][2]
    assert 'between electrodes that are not neighbours in <b>1</b> recording(s), 4 electrode(s)' in summary
    assert 'Bridges not counted for 1 recording(s) whose tables were written before the count (nap01)' in summary


@pytest.mark.tool6bis
def test_page_6bis_on_a_small_study(tmp_path):
    """Two naps, one with PO8 carrying F8: the tables, the reports and the summary; then a stricter cutoff, Run with Skip
    ticked: the distances kept (not read again) and the tables follow the new cutoff."""
    study = tmp_path / 'study'
    cap_recording(study / 'data', 'nap01', carried={'PO8': 'F8'})
    cap_recording(study / 'data', 'nap02', seed=1)
    (study / 'data' / 'nap01_hypno_remapped.txt').write_text('W\n' * 5 + 'N2\n' * 15, encoding='utf-8')
    data = study / 'derivatives' / 'identical_channels' / 'data'
    reports = study / 'reports_identical_channels'
    with NotebookSession(T6BIS) as nb:
        nb.pick('fc_data', study)
        nb.click('btn_scan')
        assert 'Scan done, 2 recordings, 0 already processed.' in nb.value('lbl_scan.value')
        nb.click('btn_run')
        text = nb.widget_text()
        assert 'Done, 2 processed, 0 failed.' in nb.value('lbl_run.value'), text[-3000:]
        assert 'F8 (host) / PO8 (carried)' in text and 'no near-identical channels' in text, text[-3000:]
        for fid in ('nap01', 'nap02'):
            for end in (ICL.NPZ_END, ICL.PAIRS_END, ICL.CHANNELS_END):
                assert (data / f'{fid}{end}').is_file(), f'{fid}{end}'
            assert (reports / 'data' / f'{fid}{ICL.REPORT_END}').is_file()
        for name in (ICL.SUMMARY_TSV, ICL.RECURRENCE_TSV, ICL.PAIR_RECURRENCE_TSV, ICL.SUMMARY_HTML, ICL.FAILED_TSV):
            assert (reports / name).is_file(), name
        channels = pd.read_csv(data / f'nap01{ICL.CHANNELS_END}', sep='\t', dtype=str, keep_default_na=False)
        assert channels.set_index('channel').loc['PO8', 'role'] == 'carried'
        summary = pd.read_csv(reports / ICL.SUMMARY_TSV, sep='\t', dtype=str, keep_default_na=False).set_index('file_id')
        assert summary.loc['nap01', 'carried'] == 'PO8'
        assert summary.loc['nap01', ICL.LINK_COLUMNS].tolist() == ['0', '0', '1', '2', '0']
        pairs = pd.read_csv(data / f'nap01{ICL.PAIRS_END}', sep='\t', dtype=str, keep_default_na=False)
        assert pairs.loc[pairs['status'] == 'near-identical', 'link'].tolist() == ['distant']
        kept = os.path.getmtime(data / f'nap01{ICL.NPZ_END}')
        nb.set('txt_cutoff', 0.01)
        nb.click('btn_run')
        text = nb.widget_text()
        assert text.count('(distances kept)') == 2, text[-3000:]
        assert os.path.getmtime(data / f'nap01{ICL.NPZ_END}') == kept
        channels = pd.read_csv(data / f'nap01{ICL.CHANNELS_END}', sep='\t', dtype=str, keep_default_na=False)
        assert channels.set_index('channel').loc['PO8', 'group'] == ''
        assert channels['cutoff_uV2'].unique().tolist() == ['0.01']
