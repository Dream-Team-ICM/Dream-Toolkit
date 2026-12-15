"""Page 6bis (near-identical channels): what the page reads, keeps, tables, draws and reports.

The measure and its rules are channel_check_lib's (one copy, which tool 6's alert can share): the electrical distance of
every pair of EEG channels, the near-identical pairs, their groups and the host of a group. This module reads a recording
once, keeps its distance matrix (.npz), and applies the thresholds of the page to it, so that a change of threshold never
reads the recordings again. No widget here: the page keeps the interface, the run loop and the writes.
"""
import html
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import channel_check_lib as CC
import recording_lib as RL
from edf_io_lib import HD_CHANNEL_THRESHOLD, adapt_remap_dict_to_suffixes, draw_hypnogram, drop_suffix_duplicates

DATA_DIRNAME = 'identical_channels'          # derivatives/identical_channels/<subtree>/
REPORTS_DIRNAME = 'reports_identical_channels'
NPZ_END = '_identical_channels.npz'
PAIRS_END = '_identical_pairs.tsv'
CHANNELS_END = '_identical_channels.tsv'
REPORT_END = '_identical_channels_report.html'
SUMMARY_TSV = 'identical_channels_summary.tsv'
RECURRENCE_TSV = 'identical_channels_recurrence.tsv'
PAIR_RECURRENCE_TSV = 'identical_pairs_recurrence.tsv'
SUMMARY_HTML = 'identical_channels_summary.html'
FAILED_TSV = 'identical_channels_failed.tsv'
FORMAT_VERSION = 1

# The thresholds of the page (channel_check_lib's defaults): the share in %, as the page shows it
DEFAULTS = {'cutoff_uV2': CC.IDENTICAL_UV2, 'share_pct': 100 * CC.IDENTICAL_SHARE, 'margin': CC.HOST_MARGIN,
            'baseline_factor': CC.HOST_BASELINE, 'neighbours': CC.HOST_NEIGHBOURS}
SETTING_COLUMNS = {'cutoff_uV2': 'cutoff_uV2', 'share_pct': 'share_pct', 'margin': 'host_margin',
                   'baseline_factor': 'host_baseline_factor', 'neighbours': 'host_neighbours'}
ROLE_COLORS = {'host': '#1b9e77', 'carried': '#d95f02', 'undecided': '#7570b3', 'unknown': '#888888'}
ROLE_ORDER = ['carried', 'undecided', 'unknown', 'host']
TIMELINE_GROUPS_SHOWN = 12        # the groups drawn over the recording, the others named
PAIRS_PER_PANEL = 6               # the pairs of a group drawn in its panel
# Two electrodes are neighbours within 1.5 times the spacing of the cap (the median distance from an electrode to its
# nearest): about four neighbours each at any density (4.6 cm on a 64-channel cap, 6.5 cm on a 32, 8.9 cm on a 10-20)
NEIGHBOUR_FACTOR = 1.5
# The counts of a recording (link_counts), in the study summary
LINK_COLUMNS = ['n_bridge_pairs', 'n_bridged_electrodes', 'n_distant_pairs', 'n_distant_electrodes', 'n_unknown_pairs']


# ---------------------------------------------------------------------------------------------------------
# Reading a recording
# ---------------------------------------------------------------------------------------------------------
def recording_channels(path, cfg_entry=None):
    """(originals, names, left_out): the EEG channels the page compares, under their name in the file and the name shown
    (tool 2's harmonized name when the participant has an entry in its channel configuration), and the other channels of
    the file. EEG by the toolkit's rule (transducer type OR name); never the online reference (a flat channel the reader
    recreates), a context channel of tool 2 (EOG, EMG, ECG) or an EOG name."""
    header = RL.read_header(path)
    channels = list(header['channel'])
    in_file = header.get('in_file') or [True] * len(channels)
    present = [ch for ch, kept in zip(channels, in_file) if kept]
    transducers = [td for td, kept in zip(header.get('transducer_type') or [''] * len(channels), in_file) if kept]
    eeg = set(CC.eeg_channel_names(present, transducers))
    if cfg_entry and cfg_entry.get('remap'):
        context = set((cfg_entry.get('context_channels') or {}).values())
        pairs = [(orig, target) for orig, target in cfg_entry['remap'].items()
                 if orig in eeg and orig not in context and not RL.EOG_NAME_RE.search(target)]
    else:
        pairs = [(ch, ch) for ch in present if ch in eeg]
    originals = [orig for orig, _ in pairs]
    return originals, [target for _, target in pairs], [ch for ch in present if ch not in originals]


def analyse_recording(path, cfg_entry=None, progress=None):
    """The distance matrix of one recording: {'names', 'originals', 'distances' (n epochs, n pairs), 'stds' (n epochs,
    n channels), 'positions' (n channels, 3, NaN without one), 'sfreq', 'n_epochs', 'left_out'}. Every 30-s epoch of the
    recording (channel_check_lib.epoch_distances_uV2, progress(done, total)). Raises when there is nothing to compare
    (fewer than two EEG channels, shorter than one epoch) or when an epoch holds samples that are not numbers (a damaged
    file): fatal for this recording."""
    originals, names, left_out = recording_channels(path, cfg_entry)
    if len(originals) < 2:
        raise ValueError(f'{len(originals)} EEG channel(s) found: nothing to compare')
    raw = RL.read_raw(path, include=originals, add_online_reference=False)
    raw, _ = drop_suffix_duplicates(raw)
    rename = {found: target for found, target in adapt_remap_dict_to_suffixes(raw, dict(zip(originals, names))).items()
              if found != target}
    if rename:
        raw.rename_channels(rename)
    kept = [(orig, name) for orig, name in zip(originals, names) if name in raw.ch_names]
    names = [name for _, name in kept]
    sfreq = float(raw.info['sfreq'])
    epochs = np.arange(int(raw.n_times // (CC.EPOCH_S * sfreq)))
    if not len(epochs):
        raise ValueError(f'shorter than one {CC.EPOCH_S}-s epoch')
    distances, stds = CC.epoch_distances_uV2(raw, names, epochs, progress=progress)
    positions = CC.channel_positions(raw, names)
    xyz = np.array([positions[name] if positions[name] is not None else [np.nan] * 3 for name in names], dtype=float)
    return {'names': names, 'originals': [orig for orig, _ in kept], 'distances': distances, 'stds': stds,
            'positions': xyz, 'sfreq': sfreq, 'n_epochs': len(epochs), 'left_out': left_out}


def save_result(path, result):
    """The distance matrix of a recording, with what it was computed with (the band, the epoch lengths)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, names=np.array(result['names'], dtype=str),
                        originals=np.array(result['originals'], dtype=str), distances=result['distances'],
                        stds=result['stds'], positions=result['positions'], sfreq=result['sfreq'],
                        n_epochs=result['n_epochs'], left_out=np.array(result['left_out'], dtype=str),
                        format_version=FORMAT_VERSION, band_hz=np.array(CC.IDENTICAL_BAND_HZ), segment_s=CC.SEGMENT_S,
                        epoch_s=CC.EPOCH_S)
    return path


def load_result(path):
    """save_result's dictionary, read back."""
    with np.load(path, allow_pickle=False) as z:
        return {'names': [str(n) for n in z['names']], 'originals': [str(n) for n in z['originals']],
                'distances': z['distances'], 'stds': z['stds'], 'positions': z['positions'],
                'sfreq': float(z['sfreq']), 'n_epochs': int(z['n_epochs']), 'left_out': [str(n) for n in z['left_out']]}


# ---------------------------------------------------------------------------------------------------------
# The thresholds applied
# ---------------------------------------------------------------------------------------------------------
def group_reading(group, roles, baseline, baseline_factor=CC.HOST_BASELINE):
    """What a group means and what to keep, in one sentence (its roles, from channel_check_lib.host_roles with the same
    baseline_factor)."""
    kinds = [roles.get(ch, ('unknown', np.nan))[0] for ch in group]
    if all(kind == 'unknown' for kind in kinds):
        return ('no host can be named (no electrode positions, or too few healthy electrodes to compare with: a PSG, or '
                'most of the cap in groups)')

    def best(members):
        """The member whose own neighbours match the group best."""
        return min(members, key=lambda ch: roles[ch][1])

    if 'undecided' in kinds:
        undecided = [ch for ch in group if roles[ch][0] == 'undecided']
        # host_roles leaves a group undecided when even its best member matches its neighbours worse than baseline_factor
        # times the baseline, or when every member matches within the margin (two bridged neighbours carry the mean of
        # their sites: a little above the baseline, still their region)
        if roles[best(undecided)][1] > baseline_factor * baseline:
            return ('undecided: none matches its own neighbours as well as a healthy electrode does, perhaps a mix of '
                    'their sites (electrodes in contact, joined): none records its own site alone')
        return ('undecided: each matches its own neighbours (close electrodes joined, a gel bridge?): they repeat one '
                f'signal, keep one ({best(undecided)} matches it best)')
    hosts = [ch for ch in group if roles[ch][0] == 'host']
    carried = [ch for ch in group if roles[ch][0] == 'carried']
    parts = []
    if len(hosts) > 1:
        # neighbours joined (a gel bridge): each still records its region, but they no longer give two signals
        parts.append(f'{", ".join(hosts)} record their region (neighbours joined, a gel bridge?) but repeat one signal: '
                     f'keep one ({best(hosts)} matches it best)')
    if carried:
        verb, own = ('carries', 'its') if len(carried) == 1 else ('carry', 'their')
        parts.append(f'{", ".join(carried)} {verb} the signal of {", ".join(hosts)}: not {own} own site')
    return '; '.join(parts)


def cap_spacing(xyz):
    """The spacing of the cap, in the unit of the positions: the median distance from each placed electrode to its nearest
    one. NaN with HD_CHANNEL_THRESHOLD placed electrodes or fewer (a PSG: no cap to compare with, as for the host)."""
    placed = xyz[np.all(np.isfinite(xyz), axis=1)]
    if len(placed) <= HD_CHANNEL_THRESHOLD:
        return np.nan
    apart = np.linalg.norm(placed[:, None, :] - placed[None, :, :], axis=2)
    np.fill_diagonal(apart, np.inf)
    return float(np.median(apart.min(axis=1)))


def pair_links(names, xyz, near_pairs, spacing):
    """{(a, b): 'bridge' | 'distant' | 'unknown'} for each near-identical pair (a, b) of `near_pairs`. A bridge: the two
    electrodes are joined by near-identical neighbours (within NEIGHBOUR_FACTOR times the spacing of the cap,
    cap_spacing), directly or through a chain: a gel bridge spreading over A-B-C makes A-C a bridge too. Distant: both
    placed and not joined that way, not a gel bridge (a short, a wet pillow, an electrode picking up another site).
    Unknown: a position missing, or no spacing (a PSG)."""
    placed = {name: xyz[k] for k, name in enumerate(names) if np.all(np.isfinite(xyz[k]))}
    order = {name: k for k, name in enumerate(names)}
    neighbours = set()
    if np.isfinite(spacing):
        for a, b in near_pairs:
            if a in placed and b in placed and np.linalg.norm(placed[a] - placed[b]) <= NEIGHBOUR_FACTOR * spacing:
                neighbours.add(tuple(sorted((a, b), key=order.get)))
    # the electrodes joined by near-identical neighbours, a chain being one (identical_groups' rule)
    joined = [(names[i], names[j]) in neighbours for i, j in zip(*np.triu_indices(len(names), 1))]
    bridge_of = {ch: k for k, group in enumerate(CC.identical_groups(names, joined)) for ch in group}
    links = {}
    for a, b in near_pairs:
        if not (np.isfinite(spacing) and a in placed and b in placed):
            links[(a, b)] = 'unknown'
        elif a in bridge_of and bridge_of[a] == bridge_of.get(b):
            links[(a, b)] = 'bridge'
        else:
            links[(a, b)] = 'distant'
    return links


def link_counts(pairs):
    """{LINK_COLUMNS: count} of a recording, from its pairs table (apply_thresholds, or the TSV read back). The
    electrodes: bridged = in at least one bridge; distant = near-identical to distant electrodes only (an electrode in a
    bridge too is counted once, bridged). None when the table holds near-identical pairs but no `link` column (written
    before the count, 2026-12-04: the page run again with Skip ticked rewrites it without reading the recording)."""
    near = pairs[pairs['status'] == 'near-identical'] if len(pairs) else pairs
    if not len(near):
        return dict.fromkeys(LINK_COLUMNS, 0)
    if 'link' not in near.columns:
        return None
    link = near['link'].astype(str)

    def electrodes(rows):
        return set(rows['channel_a'].astype(str)) | set(rows['channel_b'].astype(str))

    bridged = electrodes(near[link == 'bridge'])
    distant = electrodes(near[link == 'distant']) - bridged
    return {'n_bridge_pairs': int((link == 'bridge').sum()), 'n_bridged_electrodes': len(bridged),
            'n_distant_pairs': int((link == 'distant').sum()), 'n_distant_electrodes': len(distant),
            'n_unknown_pairs': int((link == 'unknown').sum())}


def links_html(counts, spacing):
    """The bridges and the distant pairs of a recording, in one sentence (link_counts, cap_spacing)."""
    text = (f'<b>{counts["n_bridge_pairs"]}</b> bridge(s) between neighbouring electrodes '
            f'({counts["n_bridged_electrodes"]} electrode(s)), <b>{counts["n_distant_pairs"]}</b> near-identical pair(s) '
            f'between electrodes that are not neighbours ({counts["n_distant_electrodes"]} electrode(s) near-identical to '
            'distant ones only: probably not a gel bridge)')
    if counts['n_unknown_pairs']:
        text += f', {counts["n_unknown_pairs"]} pair(s) unknown'
    if np.isfinite(spacing):
        return text + (f'. Neighbours: within {NEIGHBOUR_FACTOR:g} times the spacing of the cap ({100 * spacing:.1f} cm, '
                       'the median distance from an electrode to its nearest), or joined through such neighbours.')
    return text + (f'. Neighbours unknown: no electrode positions, or {HD_CHANNEL_THRESHOLD} placed electrodes or fewer '
                   '(a PSG).')


def apply_thresholds(result, settings):
    """The thresholds of the page applied to a distance matrix (load_result / analyse_recording). Returns {'pairs':
    DataFrame of the pairs near-identical or partly (over channel_check_lib.SHARE of the epochs), 'channels': DataFrame of
    every compared channel, 'groups', 'roles', 'baseline', 'n_compared', 'shares', 'median', 'bad', 'healthy',
    'readings', 'spacing' (cap_spacing)}."""
    names, xyz = result['names'], result['positions']
    distances, stds = result['distances'], result['stds']
    n = len(names)
    cutoff, share = float(settings['cutoff_uV2']), float(settings['share_pct']) / 100
    partly_share = min(CC.SHARE, share)
    shares, n_compared = CC.near_identical_shares(distances, stds, cutoff)
    thirds = CC.shares_by_third(distances, stds, cutoff)
    median = CC.median_distances(distances, stds)
    groups = CC.identical_groups(names, shares > share)
    compared = CC.compared_with_median(stds, list(range(n)))
    bad = [] if compared is None else [names[i] for i in range(n)
                                       if compared[0][i] > CC.SHARE or compared[1][i] > CC.SHARE]
    healthy = CC.healthy_channels(names, shares, bad)
    positions = {name: (xyz[k] if np.all(np.isfinite(xyz[k])) else None) for k, name in enumerate(names)}
    roles, baseline = CC.host_roles(groups, names, positions, CC.square(median, n), set(healthy),
                                    int(settings['neighbours']), float(settings['margin']),
                                    float(settings['baseline_factor']))
    group_of = {ch: k + 1 for k, group in enumerate(groups) for ch in group}
    readings = {k + 1: group_reading(group, roles, baseline, float(settings['baseline_factor']))
                for k, group in enumerate(groups)}

    upper = np.triu_indices(n, 1)
    spacing = cap_spacing(xyz)
    links = pair_links(names, xyz, [(names[i], names[j]) for p, (i, j) in enumerate(zip(*upper)) if shares[p] > share],
                       spacing)
    pair_rows = []
    near = {name: [] for name in names}
    partly = {name: [] for name in names}
    for p, (i, j) in enumerate(zip(*upper)):
        if not shares[p] > partly_share:           # NaN (no epoch holding a signal) is never over
            continue
        a, b = names[i], names[j]
        is_near = bool(shares[p] > share)
        (near if is_near else partly)[a].append(f'{b} {100 * shares[p]:.0f}%')
        (near if is_near else partly)[b].append(f'{a} {100 * shares[p]:.0f}%')
        pair_rows.append({'channel_a': a, 'channel_b': b, 'status': 'near-identical' if is_near else 'partly',
                          'group': group_of[a] if is_near else '',
                          'distance_cm': round(float(np.linalg.norm(xyz[i] - xyz[j]) * 100), 1),
                          'link': links[(a, b)] if is_near else '',
                          'median_ed_uV2': round(float(median[p]), 2), 'share_pct': round(100 * float(shares[p]), 1),
                          'share_third1_pct': round(100 * float(thirds[0, p]), 1),
                          'share_third2_pct': round(100 * float(thirds[1, p]), 1),
                          'share_third3_pct': round(100 * float(thirds[2, p]), 1)})
    pair_columns = ['channel_a', 'channel_b', 'status', 'group', 'distance_cm', 'link', 'median_ed_uV2', 'share_pct',
                    'share_third1_pct', 'share_third2_pct', 'share_third3_pct']
    pairs = pd.DataFrame(pair_rows, columns=pair_columns)
    if len(pairs):
        pairs['_near'] = pairs['status'] == 'near-identical'
        pairs['_group'] = pd.to_numeric(pairs['group'], errors='coerce').fillna(1e9)
        pairs = pairs.sort_values(['_near', '_group', 'share_pct'], ascending=[False, True, False]).drop(
            columns=['_near', '_group']).reset_index(drop=True)

    channel_rows = []
    for name in names:
        role, own = roles.get(name, ('', np.nan))
        row = {'channel': name, 'group': group_of.get(name, ''), 'role': role,
               'near_identical_to': ', '.join(near[name]), 'partly_to': ', '.join(partly[name]),
               'own_neighbours_uV2': round(own, 1) if np.isfinite(own) else np.nan,
               'baseline_uV2': round(baseline, 1) if np.isfinite(baseline) else np.nan,
               'noisy_or_flat_vs_median': name in bad, 'reading': readings.get(group_of.get(name), ''),
               'epochs_compared': n_compared}
        row.update({column: settings[key] for key, column in SETTING_COLUMNS.items()})
        channel_rows.append(row)
    return {'pairs': pairs, 'channels': pd.DataFrame(channel_rows), 'groups': groups, 'roles': roles,
            'baseline': baseline, 'n_compared': n_compared, 'shares': shares, 'median': median, 'bad': bad,
            'healthy': healthy, 'readings': readings, 'spacing': spacing}


def summary_line(applied):
    """One line of the run log: the groups and their roles."""
    if not applied['groups']:
        n_partly = int((applied['pairs']['status'] == 'partly').sum()) if len(applied['pairs']) else 0
        return 'no near-identical channels' + (f' ({n_partly} pair(s) partly)' if n_partly else '')
    parts = []
    for group in applied['groups']:
        parts.append(' / '.join(f'{ch} ({applied["roles"].get(ch, ("?",))[0]})' for ch in group))
    return f'{len(applied["groups"])} group(s): ' + '; '.join(parts)


# ---------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------
def plot_distance_matrix(names, median, alerted):
    """The median distance of every pair (log colour scale), the near-identical pairs framed in red."""
    n = len(names)
    matrix = CC.square(median, n)
    side = min(max(4.0, 0.10 * n + 1.5), 12.0)     # about 10 px per channel: a 62-channel cap fits on a screen
    fig, ax = plt.subplots(figsize=(side + 1.4, side))
    with np.errstate(divide='ignore', invalid='ignore'):
        shown = np.log10(np.where(matrix > 0, matrix, np.nan))
    image = ax.imshow(shown, cmap='viridis', interpolation='nearest', vmin=np.log10(0.3), vmax=np.log10(1000))
    ticks = [0.3, 1, 3, 10, 30, 100, 300, 1000]
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, ticks=np.log10(ticks))
    bar.ax.set_yticklabels([f'{t:g}' for t in ticks])
    bar.set_label('median electrical distance (µV²)')
    upper = np.triu_indices(n, 1)
    for p in np.where(alerted)[0]:
        i, j = upper[0][p], upper[1][p]
        for r, c in ((i, j), (j, i)):
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor='red', lw=1.2))
    size = 7 if n <= 32 else 6 if n <= 64 else 5
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, rotation=90, fontsize=size)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=size)
    ax.set_title('Distance between every pair of EEG channels (framed: near-identical)', fontsize=10)
    fig.tight_layout()
    return fig


def plot_head_map(names, xyz, pairs, roles):
    """The electrodes seen from above (MNE's EEG layout of their positions), a line between near-identical electrodes
    (dashed grey: partly), coloured by role. None with fewer than three electrode positions."""
    placed = [k for k in range(len(names)) if np.all(np.isfinite(xyz[k]))]
    if len(placed) < 3:
        return None
    info = mne.create_info([names[k] for k in placed], 100.0, 'eeg')
    info.set_montage(mne.channels.make_dig_montage(ch_pos={names[k]: xyz[k] for k in placed}, coord_frame='head'))
    layout = mne.channels.make_eeg_layout(info)
    centre = {name: (x + w / 2, y + h / 2) for name, (x, y, w, h) in zip(layout.names, layout.pos)}
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    points = np.array(list(centre.values()))
    middle = points.mean(axis=0)
    radius = np.max(np.linalg.norm(points - middle, axis=1)) + 0.04
    ax.add_patch(plt.Circle(middle, radius, fill=False, color='#999', lw=1))
    ax.plot([middle[0] - 0.04, middle[0], middle[0] + 0.04], [middle[1] + radius - 0.005, middle[1] + radius + 0.04,
                                                              middle[1] + radius - 0.005], color='#999', lw=1)   # the nose
    for _, row in pairs.iterrows():
        a, b = row['channel_a'], row['channel_b']
        if a in centre and b in centre:
            near = row['status'] == 'near-identical'
            ax.plot([centre[a][0], centre[b][0]], [centre[a][1], centre[b][1]], color='#222' if near else '#aaa',
                    ls='-' if near else '--', lw=1.8 if near else 1.0, zorder=1)
    for name, (x, y) in centre.items():
        role = roles.get(name, ('',))[0]
        ax.scatter([x], [y], s=70 if role else 30, color=ROLE_COLORS.get(role, '#dddddd'), edgecolor='#555', lw=0.5,
                   zorder=2)
        ax.text(x, y - 0.025, name, ha='center', va='top', fontsize=6.5, zorder=3)
    handles = [plt.Line2D([], [], marker='o', ls='', color=ROLE_COLORS[r], label=r) for r in ROLE_ORDER
               if any(role == r for role, _ in roles.values())]
    handles += [plt.Line2D([], [], color='#222', lw=1.8, label='near-identical'),
                plt.Line2D([], [], color='#aaa', ls='--', lw=1.0, label='partly')]
    ax.legend(handles=handles, loc='lower left', fontsize=7, frameon=False, bbox_to_anchor=(-0.02, -0.02))
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Near-identical electrodes, seen from above (nose up)', fontsize=10)
    fig.tight_layout()
    return fig


def reference_pairs(names, xyz, healthy):
    """The pairs of healthy electrodes drawn for comparison: each healthy electrode with its nearest healthy one (the
    closest a healthy pair gets), every healthy pair without positions (a PSG)."""
    position = {ch: xyz[names.index(ch)] for ch in healthy if np.all(np.isfinite(xyz[names.index(ch)]))}
    if len(position) < 2:
        return [(a, b) for i, a in enumerate(healthy) for b in healthy[i + 1:]]
    pairs = set()
    for ch, here in position.items():
        nearest = min((o for o in position if o != ch), key=lambda o: np.linalg.norm(here - position[o]))
        pairs.add(tuple(sorted((ch, nearest), key=names.index)))
    return sorted(pairs, key=lambda pair: (names.index(pair[0]), names.index(pair[1])))


def plot_pair_timelines(result, applied, cutoff, stages=None, custom_stages=()):
    """The distance of each near-identical pair over the recording (one 30-s epoch per point, log scale, the cutoff
    dashed), one panel per group, the hypnogram above when given. In grey behind each panel, for comparison, the closest
    healthy neighbours (reference_pairs: their median and 10-90 % band in each epoch). None without a group."""
    groups = applied['groups'][:TIMELINE_GROUPS_SHOWN]
    if not groups:
        return None
    names, distances, stds = result['names'], result['distances'], result['stds']
    n_epochs = distances.shape[0]
    index = {(names[i], names[j]): p for p, (i, j) in enumerate(zip(*np.triu_indices(len(names), 1)))}
    holds_signal = np.median(stds, axis=1) >= CC.FLAT_UV
    hours = (np.arange(n_epochs) + 0.5) * CC.EPOCH_S / 3600
    healthy = [index[pair] for pair in reference_pairs(names, result['positions'], applied.get('healthy', []))]
    band = None
    if healthy:
        low, middle, high = np.percentile(np.maximum(distances[:, healthy], 0.01), [10, 50, 90], axis=1)
        band = [np.where(holds_signal, values, np.nan) for values in (low, middle, high)]
    with_hypno = stages is not None and len(stages) > 0
    heights = ([0.8] if with_hypno else []) + [1.4] * len(groups)
    fig, axes = plt.subplots(len(heights), 1, sharex=True, figsize=(11.5, 0.6 + sum(heights)),
                             gridspec_kw={'height_ratios': heights}, squeeze=False)
    axes = list(axes[:, 0])
    if with_hypno:
        shown = list(stages[:n_epochs]) + [''] * max(0, n_epochs - len(stages))
        draw_hypnogram(axes[0], np.arange(n_epochs + 1) * CC.EPOCH_S / 3600, shown, custom_stages, x_axis=False)
        axes = axes[1:]
    near = applied['pairs'][applied['pairs']['status'] == 'near-identical'] if len(applied['pairs']) else applied['pairs']
    for k, (ax, group) in enumerate(zip(axes, groups), start=1):
        if band is not None:
            ax.fill_between(hours, band[0], band[2], color='#e3e3e3', lw=0, label='healthy neighbours 10-90 %')
            ax.plot(hours, band[1], color='#999999', lw=0.8, label='healthy neighbours, median')
        rows = near[near['group'] == k].head(PAIRS_PER_PANEL)
        for _, row in rows.iterrows():
            p = index[(row['channel_a'], row['channel_b'])]
            values = np.where(holds_signal, np.maximum(distances[:, p], 0.01), np.nan)
            ax.plot(hours, values, lw=0.8, label=f'{row["channel_a"]}–{row["channel_b"]}')
        ax.axhline(cutoff, color='k', ls='--', lw=0.8, label=f'cutoff {cutoff:g} µV²')
        ax.set_yscale('log')
        ax.set_ylabel(f'group {k}\n(µV²)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    axes[-1].set_xlabel('time from the start of the recording (h)', fontsize=8)
    fig.suptitle('Electrical distance of the near-identical pairs over the recording (dashed: the cutoff; grey: the '
                 'closest healthy neighbours, for comparison)', fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------------
# Report pieces
# ---------------------------------------------------------------------------------------------------------
# The tables of the reports: spaced columns, centred, a line under the titles (the TSV files keep their column names)
TABLE_STYLE = ('<style>table.dtk {border-collapse: collapse; font-size: 90%; margin: 6px 0;} '
               'table.dtk th, table.dtk td {padding: 4px 14px; text-align: center; vertical-align: middle;} '
               'table.dtk th {border-bottom: 1px solid #888; background: #f4f4f4;} '
               'table.dtk tr:nth-child(even) td {background: #fafafa;}</style>')
PAIR_TITLES = {'channel_a': 'channel', 'channel_b': 'channel', 'distance_cm': 'apart on the head (cm)',
               'link': 'bridge or distant', 'median_ed_uV2': 'median distance (µV²)', 'share_pct': 'near-identical (% of the epochs)',
               'share_third1_pct': '1st third (%)', 'share_third2_pct': '2nd third (%)',
               'share_third3_pct': 'last third (%)'}
HOST_TITLES = {'own_neighbours_uV2': 'distance to its own neighbours (µV²)',
               'near_identical_to': 'near-identical to (% of the epochs)'}


def table_html(df, titles=None, escape=True):
    """A table of the report, its columns spaced and centred; `titles` = {column: title shown}."""
    if not len(df):
        return '<p>None.</p>'
    return TABLE_STYLE + df.rename(columns=titles or {}).to_html(index=False, border=0, escape=escape, na_rep='',
                                                                 classes='dtk')


def pairs_legend_html():
    """How to read the pair columns: a time and a resemblance, the thirds, the distance on the head."""
    return ('<p style="font-size:90%; line-height:1.4">How to read them: <b>near-identical (% of the epochs)</b> is a '
            '<i>time</i>: for how much of the recording (its 30-s epochs holding a signal) the two signals are nearly '
            'the same, their distance under the cutoff. <b>Median distance</b> is a <i>resemblance</i>: the variance of '
            'the difference of the two signals over the recording, in µV² (0 = the same signal; two healthy neighbours '
            '3 cm apart are at about the baseline of the host table, tens of µV²). The two count: 0.3 µV² on 99 % of the '
            'epochs is the same signal almost all the time, 2 µV² on 70 % is close, less exactly, and not always. '
            '<b>1st, 2nd and last third</b>: the same share in each third of the recording, in time order: a share '
            'rising from the first third is a link that appears during the recording (sweat, a pillow). <b>Apart on '
            'the head</b>: the distance between the two electrodes, from their positions: a few cm are neighbours, more '
            'than 10 cm cannot be a gel bridge on the scalp. <b>Bridge or distant</b>: a <i>bridge</i> joins neighbouring '
            f'electrodes (within {NEIGHBOUR_FACTOR:g} times the spacing of the cap, the median distance from an electrode '
            'to its nearest: about four neighbours each), directly or through a chain of near-identical neighbours (a gel '
            'bridge spreading over three electrodes); <i>distant</i>: electrodes that are not neighbours, probably not a '
            'gel bridge (a short, a wet pillow, an electrode picking up another site); <i>unknown</i>: no positions, or a '
            'PSG. <b>Partly</b>: near-identical on more than 20 % of the epochs only, never a group.</p>')


def settings_html(settings):
    """The thresholds of the run, as a two-column table."""
    rows = [('Near-identical', f'distance under {settings["cutoff_uV2"]:g} µV² on more than '
                               f'{settings["share_pct"]:g} % of the epochs holding a signal'),
            ('Partly', f'the same on more than {100 * min(CC.SHARE, settings["share_pct"] / 100):g} % (shown, not a group)'),
            ('Host', f'the {settings["neighbours"]:g} nearest healthy electrodes; within {settings["margin"]:g} times the '
                     f'best member or under the baseline, the best within {settings["baseline_factor"]:g} times the '
                     'baseline'),
            ('Fixed', f'{CC.SEGMENT_S}-s epochs filtered {CC.IDENTICAL_BAND_HZ[0]:g}-{CC.IDENTICAL_BAND_HZ[1]:g} Hz, '
                      f'the median of each {CC.EPOCH_S}-s epoch; an epoch whose median channel is under '
                      f'{CC.FLAT_UV:g} µV holds no signal and is left out')]
    body = ''.join(f'<tr><td style="padding:2px 12px 2px 0"><b>{k}</b></td><td>{v}</td></tr>' for k, v in rows)
    return f'<table style="font-size:90%">{body}</table>'


def advice_html():
    """What to do with the channels in tool 7 (the page decides nothing)."""
    return ('<p><b>What to do</b> (the choice is made in tool 7, whose channel editor keeps a channel unticked as '
            '<i>bad</i>: out of the average reference and of the flagging):</p><ul>'
            '<li><b>carried</b>: it does not record its own site. Untick it.</li>'
            '<li><b>host</b>: it records its own site. Keep it. When a group has several hosts (neighbours joined, a gel '
            'bridge), they repeat one signal: keep the one the reading names, untick the others (they would count '
            'twice in the average reference).</li>'
            '<li><b>undecided, none matches its own neighbours</b> (even the best member above the baseline factor times '
            'the baseline): probably a mix of the sites. Untick every member.</li>'
            '<li><b>undecided, each matches its own neighbours</b>: close electrodes joined (a gel bridge) that repeat '
            'one signal, the mean of their sites. Keep the one the reading names, untick the others.</li>'
            '<li><b>unknown</b> (no positions, a PSG, or most of the cap in groups, too few healthy electrodes left): '
            'look at the traces; a channel exported twice, two electrodes joined (the mastoids by a wet pillow, for '
            'instance), or a cap joined almost everywhere (too much gel, a wet cap): leave it out of the '
            'topographies.</li>'
            '<li>A group that appears during the night (see its thirds): a channel decision holds for the whole '
            'recording; untick it, or keep it knowing which part is wrong.</li></ul>'
            '<p>Then look for the cause (the setup of the next recordings): a gel bridge, a wet cap or cable, a '
            'short in a connector, an electrode in a wrong holder, sweat or a wet pillow.</p>')


def method_html():
    """The method, for the reports."""
    return ('<p>The <b>electrical distance</b> of two channels is the variance of their difference, in µV² (Tenke & '
            'Kayser 2001). Two electrodes that record the same potential (a gel bridge, a short, an electrode that '
            'picks up another site) bring it near zero, and the reference cancels in a difference, so it does not '
            'depend on it. The correlation does not separate them: two healthy neighbours of a dense cap are highly '
            'correlated anyway.</p>'
            f'<p>Each {CC.EPOCH_S}-s epoch is filtered {CC.IDENTICAL_BAND_HZ[0]:g}-{CC.IDENTICAL_BAND_HZ[1]:g} Hz and cut '
            f'into {CC.SEGMENT_S}-s epochs (as MNE\'s <code>compute_bridged_electrodes</code>); its value is the median '
            'of their distances. A pair is <b>near-identical</b> when that value is under the cutoff on more than the '
            'share of the epochs; a chain of pairs is one <b>group</b>. Only the EEG channels are compared: an EMG '
            'holds almost nothing on this band, two of them would look close without being identical.</p>'
            '<p>A near-identical pair is a <b>bridge</b> when its two electrodes are neighbours (within '
            f'{NEIGHBOUR_FACTOR:g} times the spacing of the cap, the median distance from an electrode to its nearest: '
            'about four neighbours each, at any density) or joined through a chain of near-identical neighbours (a gel '
            'bridge spreading over three electrodes). It is <b>distant</b> otherwise: not a gel bridge on the scalp (a '
            'short in the cap or its cables, a wet pillow, an electrode picking up another site). Without positions, or '
            f'with {HD_CHANNEL_THRESHOLD} placed electrodes or fewer (a PSG), the link is unknown.</p>'
            '<p>The <b>host</b> of a group (with electrode positions, more than 12 healthy electrodes): for each member, '
            'the distance of the group to that member\'s nearest healthy electrodes. The member whose own neighbours '
            'match the group records its own site; the others, whose neighbours match it worse than a healthy '
            'electrode matches its own (the <b>baseline</b>), carry its signal. A healthy electrode is in no pair over '
            f'{100 * CC.SHARE:g} % of the epochs and is not noisy or nearly flat against the median channel.</p>'
            '<p>Calibrated on 62- and 32-channel caps and PSG EDF: healthy neighbours 3 cm apart stay under the cutoff on '
            'at most 18 % of the epochs (naps), 1 % (nights), 0 % (PSG EEG).</p>')


def references_html():
    """The references of the method (the page and the reports)."""
    return ('<ul>'
            '<li>Tenke CE, Kayser J (2001). A convenient method for detecting electrolyte bridges in multichannel '
            'electroencephalogram and event-related potential recordings. <i>Clinical Neurophysiology</i> 112(3), '
            '545-550.</li>'
            '<li>Greischar LL et al. (2004). Effects of electrode density and electrolyte spreading in dense array '
            'electroencephalographic recording. <i>Clinical Neurophysiology</i> 115(3), 710-720.</li>'
            '<li>Alschuler DM, Tenke CE, Bruder GE, Kayser J (2014). Identifying electrode bridging from electrical '
            'distance distributions: a survey of publicly-available EEG data using a new method. <i>Clinical '
            'Neurophysiology</i> 125(3), 484-490.</li>'
            '<li>MNE-Python, <code>mne.preprocessing.compute_bridged_electrodes</code> (the 2-s epochs, the 0.5-30 Hz '
            'band).</li></ul>')


def groups_html(applied):
    """The groups, their members and roles, what they mean."""
    if not applied['groups']:
        return '<p>No near-identical channels with these thresholds.</p>'
    rows = []
    for k, group in enumerate(applied['groups'], start=1):
        members = ', '.join(
            f'<span style="color:{ROLE_COLORS.get(applied["roles"].get(ch, ("unknown",))[0], "#000")}"><b>'
            f'{html.escape(ch)}</b> ({applied["roles"].get(ch, ("unknown",))[0]})</span>' for ch in group)
        pairs = applied['pairs']
        mine = pairs[(pairs['status'] == 'near-identical') & (pairs['group'] == k)]
        share = f'{mine["share_pct"].min():.0f}-{mine["share_pct"].max():.0f} %' if len(mine) else ''
        distance = f'{mine["distance_cm"].min():.0f}-{mine["distance_cm"].max():.0f} cm' if len(mine) else ''
        found = mine['link'].value_counts()
        links = ', '.join(f'{found[kind]} {kind}{"s" if kind == "bridge" and found[kind] > 1 else ""}'
                          for kind in ('bridge', 'distant', 'unknown') if kind in found)
        rows.append(f'<tr><td>{k}</td><td>{members}</td><td>{share}</td><td>{distance}</td><td>{links}</td>'
                    f'<td style="text-align:left">{html.escape(applied["readings"][k])}</td></tr>')
    return (TABLE_STYLE + '<table class="dtk"><tr><th>group</th><th>channels (role)</th><th>near-identical (% of the '
            'epochs)</th><th>apart on the head</th><th>pairs: bridge or distant</th><th>reading</th></tr>'
            + ''.join(rows) + '</table>')


def neighbourhood_html(applied, n_neighbours):
    """The value behind each role: the distance of its group to each member's own neighbours, against the baseline."""
    df = applied['channels']
    df = df[df['group'] != ''][['channel', 'group', 'role', 'own_neighbours_uV2', 'near_identical_to']]
    baseline = applied['baseline']
    if not np.isfinite(baseline):
        return ('<p>No host can be named: no electrode positions, or too few healthy electrodes to compare with (a PSG, '
                'or most of the cap in groups).</p>'
                + table_html(df, HOST_TITLES))
    note = ('<p style="font-size:90%; line-height:1.4">For each member, <b>the distance to its own neighbours</b>: the '
            f'median electrical distance between the group\'s signal and that member\'s {n_neighbours} nearest healthy '
            'electrodes. The <b>baseline</b> is the same for a healthy electrode and its own nearest: '
            f'<b>{baseline:.0f} µV²</b> in this recording. The member with the lowest value, close to the baseline or '
            'under it, records its own site; a value far above it means the signal comes from another site. The '
            'percentages after the partners are a time: the share of the epochs where the two are near-identical.</p>')
    return note + table_html(df, HOST_TITLES)


def summary_html(file_id, result, applied, settings):
    """The first block of a recording's report."""
    n_carried = sum(1 for role, _ in applied['roles'].values() if role == 'carried')
    n_partly = int((applied['pairs']['status'] == 'partly').sum()) if len(applied['pairs']) else 0
    lines = [f'<b>{len(result["names"])}</b> EEG channels compared over <b>{applied["n_compared"]}</b> of '
             f'{result["n_epochs"]} epochs ({result["n_epochs"] - applied["n_compared"]} without signal left out).',
             f'<b>{len(applied["groups"])}</b> group(s) of near-identical channels, <b>{n_carried}</b> channel(s) carried, '
             f'{n_partly} pair(s) partly near-identical.']
    if applied['groups']:
        lines.append(links_html(link_counts(applied['pairs']), applied['spacing']))
    if result['left_out']:
        lines.append('Not compared (not EEG, or not in the channel configuration): '
                     + html.escape(', '.join(result['left_out'])) + '.')
    if applied['bad']:
        lines.append('Noisy or nearly flat against the median channel (tool 6\'s comparison), not used as neighbours: '
                     + html.escape(', '.join(applied['bad'])) + '.')
    return '<p>' + '<br>'.join(lines) + '</p>' + settings_html(settings)


def report_items(file_id, result, applied, settings, stages=None, custom_stages=()):
    """The ordered ('fig' | 'html', title, payload) items of a recording's report."""
    upper = np.triu_indices(len(result['names']), 1)
    alerted = np.zeros(len(upper[0]), bool)
    index = {(result['names'][i], result['names'][j]): p for p, (i, j) in enumerate(zip(*upper))}
    for _, row in applied['pairs'].iterrows():
        if row['status'] == 'near-identical':
            alerted[index[(row['channel_a'], row['channel_b'])]] = True
    items = [('html', 'Summary', summary_html(file_id, result, applied, settings)),
             ('html', 'Near-identical groups', groups_html(applied) + advice_html())]
    if len(applied['pairs']):
        try:
            items.append(('fig', 'Where the electrodes are', plot_head_map(result['names'], result['positions'],
                                                                           applied['pairs'], applied['roles'])))
        except Exception as exc:             # a layout MNE cannot build: the rest of the report stays
            items.append(('html', 'Where the electrodes are', f'<p>Not drawn: {html.escape(str(exc))}</p>'))
    if applied['groups']:
        items.append(('fig', 'Over the recording', plot_pair_timelines(result, applied, settings['cutoff_uV2'], stages,
                                                                       custom_stages)))
        if len(applied['groups']) > TIMELINE_GROUPS_SHOWN:
            items.append(('html', 'Over the recording (the other groups)',
                          f'<p>{len(applied["groups"]) - TIMELINE_GROUPS_SHOWN} more group(s), in the tables.</p>'))
        items.append(('html', 'The host of each group', neighbourhood_html(applied, int(settings['neighbours']))))
    items.append(('fig', 'Distance between every pair', plot_distance_matrix(result['names'], applied['median'],
                                                                              alerted)))
    if len(applied['pairs']):
        items.append(('html', 'Pairs (near-identical and partly)',
                      pairs_legend_html() + table_html(applied['pairs'], PAIR_TITLES)))
    items += [('html', 'Method', method_html()), ('html', 'References', references_html())]
    return items


def save_report_html(path, title, items):
    """An mne.Report of the ordered ('fig' | 'html', title, payload) items (None payloads skipped)."""
    report = mne.Report(title=title, verbose=False)
    for kind, item_title, payload in items:
        if payload is None:
            continue
        if kind == 'fig':
            report.add_figure(fig=payload, title=item_title, image_format='PNG')
        else:
            report.add_html(html=payload, title=item_title)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    report.save(str(path), overwrite=True, open_browser=False, verbose=False)
    return path


def close_figs(items):
    for kind, _, payload in items:
        if kind == 'fig' and payload is not None:
            plt.close(payload)


# ---------------------------------------------------------------------------------------------------------
# The study summary (rebuilt from the per-recording tables on disk)
# ---------------------------------------------------------------------------------------------------------
def read_table(path, end):
    """A per-recording table of the page, read back as text (an empty cell stays '', an id such as 073 stays '073'),
    with its 'file_id' (the file name without `end`)."""
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    df.insert(0, 'file_id', Path(path).name[:-len(end)])
    return df


def study_tables(channel_tables, pair_tables):
    """(per_recording, recurrence, pair_recurrence) from the per-recording tables read from disk (read_table).
    per_recording: its groups, its bridges and distant pairs (link_counts: empty for a table written before the count),
    the channels of each role; recurrence: per channel, in how many recordings it is in a group and with which role,
    partly near-identical, or noisy / flat; pair_recurrence: per pair, in how many recordings it is near-identical or
    partly. A channel or a pair that recurs from one recording to the next points to the cap or the hardware."""
    counts_of = {str(df['file_id'].iloc[0]): link_counts(df) for df in pair_tables if len(df)}
    per_recording, roles_rows = [], []
    for df in channel_tables:
        if not len(df):
            continue
        fid = str(df['file_id'].iloc[0])
        grouped = df[df['group'].astype(str) != '']
        by_role = {role: ', '.join(grouped.loc[grouped['role'] == role, 'channel'].astype(str))
                   for role in ('carried', 'host', 'undecided', 'unknown')}
        row = {'file_id': fid, 'n_eeg': len(df), 'epochs_compared': df['epochs_compared'].iloc[0],
               'n_groups': grouped['group'].nunique(), 'n_channels_in_groups': len(grouped)}
        # no pair table read for a recording without groups: nothing to count
        counts = counts_of.get(fid, None if len(grouped) else dict.fromkeys(LINK_COLUMNS, 0))
        row.update(counts if counts is not None else dict.fromkeys(LINK_COLUMNS, ''))
        row.update(by_role)
        row['partly'] = ', '.join(df.loc[(df['group'].astype(str) == '') & (df['partly_to'].astype(str) != ''),
                                         'channel'].astype(str))
        row.update({column: df[column].iloc[0] for column in SETTING_COLUMNS.values() if column in df.columns})
        per_recording.append(row)
        for _, r in df.iterrows():
            roles_rows.append({'file_id': fid, 'channel': r['channel'],
                               'role': r['role'] if str(r['group']) != '' else ('partly' if str(r['partly_to']) else ''),
                               'bad': str(r['noisy_or_flat_vs_median']).lower() == 'true'})
    per_recording = pd.DataFrame(per_recording)
    roles_df = pd.DataFrame(roles_rows, columns=['file_id', 'channel', 'role', 'bad'])
    recurrence_rows = []
    for channel, rows in roles_df.groupby('channel', sort=False):
        involved = rows[rows['role'].isin(['carried', 'host', 'undecided', 'unknown'])]
        row = {'channel': channel, 'n_recordings': rows['file_id'].nunique(),
               'n_in_a_group': involved['file_id'].nunique()}
        row.update({f'n_{role}': int((rows['role'] == role).sum()) for role in ('carried', 'host', 'undecided',
                                                                                 'unknown', 'partly')})
        row['n_noisy_or_flat'] = int(rows['bad'].sum())
        row['recordings_in_a_group'] = ', '.join(involved['file_id'].astype(str).tolist())
        recurrence_rows.append(row)
    recurrence = pd.DataFrame(recurrence_rows)
    if len(recurrence):
        recurrence = recurrence.sort_values(['n_in_a_group', 'n_partly'], ascending=False).reset_index(drop=True)
    pair_rows = []
    for df in pair_tables:
        for _, r in df.iterrows():
            a, b = sorted([str(r['channel_a']), str(r['channel_b'])])
            pair_rows.append({'pair': f'{a}-{b}', 'file_id': str(r['file_id']), 'status': r['status']})
    pairs_df = pd.DataFrame(pair_rows, columns=['pair', 'file_id', 'status'])
    pair_recurrence = pd.DataFrame([
        {'pair': pair, 'n_near_identical': int((rows['status'] == 'near-identical').sum()),
         'n_partly': int((rows['status'] == 'partly').sum()), 'recordings': ', '.join(rows['file_id'].tolist())}
        for pair, rows in pairs_df.groupby('pair', sort=False)], columns=['pair', 'n_near_identical', 'n_partly',
                                                                           'recordings'])
    if len(pair_recurrence):
        pair_recurrence = pair_recurrence.sort_values(['n_near_identical', 'n_partly'], ascending=False).reset_index(
            drop=True)
    return per_recording, recurrence, pair_recurrence


def plot_recurrence(recurrence, n_shown=30):
    """The channels most often in a group, a bar per role (carried, undecided, unknown, host), then partly."""
    shown = recurrence[(recurrence['n_in_a_group'] > 0) | (recurrence['n_partly'] > 0)].head(n_shown)
    if not len(shown):
        return None
    fig, ax = plt.subplots(figsize=(max(6.0, 0.3 * len(shown) + 2), 3.6))
    x = np.arange(len(shown))
    bottom = np.zeros(len(shown))
    for role in ROLE_ORDER + ['partly']:
        values = shown[f'n_{role}'].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, color=ROLE_COLORS.get(role, '#cccccc'), label=role, width=0.8)
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels(shown['channel'], rotation=90, fontsize=7)
    ax.set_ylabel('recordings')
    ax.legend(fontsize=7, frameon=False, ncol=5)
    ax.set_title('The channels most often near-identical to another, from one recording to the next', fontsize=10)
    fig.tight_layout()
    return fig


def summary_items(per_recording, recurrence, pair_recurrence, report_links):
    """The ordered items of the study summary report. report_links = {file_id: path of its report, relative to the
    summary}."""
    n = len(per_recording)
    n_with = int((per_recording['n_groups'] > 0).sum()) if n else 0
    lines = [f'<b>{n}</b> recording(s) analysed, <b>{n_with}</b> with near-identical channels.']
    if n and all(c in per_recording.columns for c in LINK_COLUMNS):
        counts = {c: pd.to_numeric(per_recording[c], errors='coerce') for c in LINK_COLUMNS}
        bridges, distant = counts['n_bridge_pairs'], counts['n_distant_pairs']
        lines.append(f'<b>{int(bridges.sum())}</b> bridge(s) between neighbouring electrodes in '
                     f'<b>{int((bridges > 0).sum())}</b> recording(s), {int(counts["n_bridged_electrodes"].sum())} '
                     'electrode(s) in all.')
        lines.append(f'<b>{int(distant.sum())}</b> near-identical pair(s) between electrodes that are not neighbours in '
                     f'<b>{int((distant > 0).sum())}</b> recording(s), {int(counts["n_distant_electrodes"].sum())} '
                     'electrode(s) near-identical to distant ones only: probably not a gel bridge (a short, a wet pillow, '
                     'an electrode in a wrong holder).')
        if counts['n_unknown_pairs'].sum():
            lines.append(f'{int(counts["n_unknown_pairs"].sum())} near-identical pair(s) whose link is unknown (no '
                         'electrode positions, or a PSG).')
        before = per_recording.loc[bridges.isna(), 'file_id'].astype(str).tolist()
        if before:
            lines.append(f'<span style="color:#e65100">⚠️ Bridges not counted for {len(before)} recording(s) whose tables '
                         f'were written before the count ({html.escape(", ".join(before))}): run the page again on them '
                         'with <i>Skip</i> ticked (nothing is read again, a few seconds per recording).</span>')
    settings = [c for c in SETTING_COLUMNS.values() if c in per_recording.columns]
    if n and any(per_recording[c].nunique() > 1 for c in settings):
        lines.append('<span style="color:#e65100">⚠️ The recordings were not all read with the same thresholds: run the '
                     'page again on every participant with <i>Skip</i> ticked (nothing is read again) to align '
                     'them.</span>')
    items = [('html', 'Summary', '<p>' + '<br>'.join(lines) + '</p>')]
    items.append(('fig', 'Channels that recur', plot_recurrence(recurrence) if len(recurrence) else None))
    repeated = pair_recurrence[pair_recurrence['n_near_identical'] + pair_recurrence['n_partly'] > 1] \
        if len(pair_recurrence) else pair_recurrence
    items.append(('html', 'Pairs found in more than one recording', table_html(
        repeated, {'n_near_identical': 'recordings near-identical', 'n_partly': 'recordings partly'})))
    table = per_recording.copy()
    if n:
        table = table.astype(str).map(html.escape)       # the link column below is the only HTML of the table
        table.insert(0, 'report', [f'<a href="{report_links[f]}">report</a>' if f in report_links else ''
                                   for f in per_recording['file_id']])
    items.append(('html', 'Recordings', table_html(table, escape=False)))
    items += [('html', 'What to do', advice_html()), ('html', 'Method', method_html()),
              ('html', 'References', references_html())]
    return items
