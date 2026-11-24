"""The near-identical channels check (channel_check_lib, page 6bis): the electrical distance of every pair of EEG channels
on 2-s epochs, the near-identical pairs and their groups, and which member of a group records its own site. Synthetic
signals and standard electrode positions only."""
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import channel_check_lib as CC       # noqa: E402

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
    roles, _ = CC.host_roles([['F8', 'FC6', 'PO8']], CAP, positions, cap_distances({'PO8': 'F8', 'FC6': 'F8'}),
                             set(CAP) - {'F8', 'FC6', 'PO8'})
    assert [roles[ch][0] for ch in ('F8', 'FC6', 'PO8')] == ['host', 'host', 'carried']
    # F3 and F4 both carry the mean of the two sites: each member matches its own neighbours as well, undecided
    mixed = cap_distances()
    i, j = CAP.index('F3'), CAP.index('F4')
    mean = (mixed[i] + mixed[j]) / 2
    mixed[i, :] = mixed[j, :] = mean
    mixed[:, i] = mixed[:, j] = mean
    mixed[i, j] = mixed[j, i] = 0.5
    roles, _ = CC.host_roles([['F3', 'F4']], CAP, positions, mixed, set(CAP) - {'F3', 'F4'})
    assert roles['F3'][0] == roles['F4'][0] == 'undecided'
    # without positions, or with a PSG (not more than 12 healthy electrodes placed), no host is named
    roles, baseline = CC.host_roles([['F8', 'PO8']], CAP, {ch: None for ch in CAP}, cap_distances({'PO8': 'F8'}),
                                    set(CAP) - {'F8', 'PO8'})
    assert {ch: role for ch, (role, _) in roles.items()} == {'F8': 'unknown', 'PO8': 'unknown'} and np.isnan(baseline)
    few = CAP[:12] + ['PO8']
    roles, _ = CC.host_roles([['F8', 'PO8']], few, positions, cap_distances({'PO8': 'F8'})[np.ix_(
        [CAP.index(ch) for ch in few], [CAP.index(ch) for ch in few])], set(few) - {'F8', 'PO8'})
    assert roles['F8'][0] == roles['PO8'][0] == 'unknown'
