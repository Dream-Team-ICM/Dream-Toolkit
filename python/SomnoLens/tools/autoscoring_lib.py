"""
Automatic sleep scoring with GSSC, YASA and SleepFM: the computation and the figures of tool 3bis step 1
(3bis_autoscoring_voila.ipynb), shared with tool 0 (tool-0 redesign, tools/plan_tool0_redesign.md).

The GSSC functions were MOVED VERBATIM from tool 3bis (its cell 2), plus its guarded GSSC import (cell 1) and
`score_night_gssc`, the scoring part of its `score_one`, so both tools chain the same steps. YASA and SleepFM were
ported from python/Score_EDF (SPEC §3bis): same inputs and computations, read from
tool 2's configuration instead of Score_EDF's channel aliases. SleepFM itself lives in sleepfm_lib.py.
Tool 3bis keeps its user interface and everything it writes; tool 0 calls the same functions on one night.

EEG reference: each model is fed the derivations it was trained on, the contralateral mastoid (C3-M2, C4-M1...,
REFERENCE_CONTRALATERAL, the default), whatever reference tool 2 declared for the other tools; tool 2's
reference stays available (REFERENCE_DECLARED). An EOG recorded against the online reference (an EOG electrode on
an EEG input of a BrainVision amplifier) gets the reference of the EEG (eog_reference).

Recordings are read through recording_lib (EDF, BrainVision); the EDF reading is the one this module always did.
The channels each model receives are checked (channel_check_lib): warnings only, nothing is changed.

GSSC is pinned to 0.0.9: `gssc_combination_logits` reproduces gssc's own scoring loop (see SPEC §3bis). Without
torch / gssc the module still imports (GSSC_OK = False, GSSC_MSG says how to install them), so the plots and
the comparison remain usable on a scoring read from disk. Same for YASA (YASA_OK).
"""
import os
import re
import json
import logging
import warnings
import datetime
from importlib.metadata import version as _pkg_version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, confusion_matrix, matthews_corrcoef
from edf_io_lib import (   # one copy, in edf_io_lib (same folder)
    CUSTOM_STAGE_PALETTE, load_custom_stages, drop_suffix_duplicates, adapt_remap_dict_to_suffixes, load_json_lenient,
    context_divisors, context_gain, draw_hypnogram, unexpected_stage_labels, labels_listing,
)
import recording_lib as RL
import channel_check_lib as CC

# GSSC and torch are imported apart: without them nothing can be scored, but the rest still works.
# torch >= 2.6 loads model files with weights_only=True by default, which refuses the weights shipped
# inside the gssc package. They come with the installed package (not from an untrusted download), so
# the former behaviour is restored for this process before GSSC loads them.
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
GSSC_OK = False
GSSC_MSG = ''
try:
    import torch
    from gssc.infer import EEGInfer
    from gssc.utils import (prepare_inst as gssc_prepare_inst, permute_sigs as gssc_permute_sigs,
                            epo_arr_zscore as gssc_zscore, check_flip_chan as gssc_check_flip_chan,
                            loudest_vote as gssc_loudest_vote)
    GSSC_VERSION = _pkg_version('gssc')
    TORCH_VERSION = torch.__version__
    GSSC_OK = True
except Exception as e:
    GSSC_VERSION, TORCH_VERSION = None, None
    GSSC_MSG = (
        '<div style="border:2px solid #c0392b;background:#fdecea;padding:8px 12px;border-radius:4px;">'
        f'<b>GSSC is not available</b> ({e}): it comes with the <b>full</b> installation of SomnoLens. From the '
        'SomnoLens folder, update the environment, then restart this page:<br>'
        '<code>conda env update -n somnolens -f environment-full.yml</code></div>')

YASA_OK = False
YASA_MSG = ''
try:
    import yasa
    YASA_VERSION = yasa.__version__
    # YASA's stages depend on antropy's version (its classifiers were trained with antropy < 0.2): recorded with them
    ANTROPY_VERSION = _pkg_version('antropy')
    YASA_OK = True
except Exception as e:
    YASA_VERSION, ANTROPY_VERSION = None, None
    YASA_MSG = (f'YASA is not available ({e}): it belongs to the SomnoLens environment. From the SomnoLens folder: '
                '<code>conda env update -n somnolens -f environment.yml</code>')


EPOCH_SEC = 30
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
GSSC_STAGE = {0: 'W', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'R'}       # GSSC's integer coding
# Stage colours of the rest of the toolkit (BASE_STAGE_COLORS of tools 0/6/7/9 and qc_rejected_epochs_lib).
STAGE_COLORS = {'W': '#969696', 'N1': '#9e9ac8', 'N2': '#807dba', 'N3': '#6a51a3', 'R': '#c994c7'}
# REM of the expert line drawn over a hypnodensity (the hypnograms themselves: edf_io_lib.draw_hypnogram)
HYPNO_REM_COLOR = '#c0392b'


def non_aasm_group(label, custom_stages):
    """How an expert label outside W/N1/N2/N3/R is reported: a declared custom stage or MT under its own
    name, anything else (an unexpected label tool 3 did not correct) grouped as 'other'."""
    return label if (label in custom_stages or label == 'MT') else 'other'


def non_aasm_order(groups, custom_stages):
    """Display order of the non-AASM groups: the declared custom stages (in custom_stages.json order),
    then MT, then other."""
    def rank(g):
        if g in custom_stages:
            return (0, custom_stages.index(g))
        return (1, 0) if g == 'MT' else (2, 0)
    return sorted(dict.fromkeys(groups), key=rank)


def unexpected_labels_note(found, n_epochs):
    """The warning for the expert labels tool 3 does not write (found = edf_io_lib.unexpected_stage_labels; '' when
    there is none). Their epochs are left out of the comparison, so a hypnogram that skipped tool 3 would otherwise
    be compared on part of the night only."""
    if not found:
        return ''
    return (f'{sum(found.values())} of the {n_epochs} expert epochs carry a label tool 3 does not write '
            f'({labels_listing(found)}): they are left out of the comparison. Pass this hypnogram through tool 3 '
            '(3_remap_hypno) to map them.')


def non_aasm_color(group, custom_stages):
    """A custom stage keeps the colour tools 6/7 give it (its rank in custom_stages.json); MT and other grey."""
    if group in custom_stages:
        return CUSTOM_STAGE_PALETTE[custom_stages.index(group) % len(CUSTOM_STAGE_PALETTE)]
    return '#bdbdbd'


# Expert hypnogram drawn over a hypnodensity (probability axis 0-1): W on top, N3 at the bottom.
OVERLAY_Y = {'W': 0.9, 'R': 0.7, 'N1': 0.5, 'N2': 0.3, 'N3': 0.1}
CONSENSUS_RULE = 'loudest_vote'   # GSSC's native rule: the most confident combination wins, per epoch
# EOG names (never offered as an EEG electrode) and mastoid names: one copy, in recording_lib (eog_reference uses them)
EOG_NAME_RE, LEFT_MASTOIDS, RIGHT_MASTOIDS = RL.EOG_NAME_RE, RL.LEFT_MASTOIDS, RL.RIGHT_MASTOIDS

ALGORITHMS = ['GSSC', 'YASA', 'SleepFM']
EOG_MODES = ['L − R bipolar', 'L and R separately', 'Left only', 'Right only', 'Horizontal (hEOG)', 'Vertical (vEOG)',
             'None']
# The modes that give GSSC one EOG: {mode: (tool 2's context role, label)}. hEOG / vEOG are bipolar channels (tool 2)
SINGLE_EOG_MODES = {'Left only': ('eog_left', 'EOG-L'), 'Right only': ('eog_right', 'EOG-R'),
                    'Horizontal (hEOG)': ('eog_horizontal', 'hEOG'), 'Vertical (vEOG)': ('eog_vertical', 'vEOG')}
BIPOLAR_EOG_MODES = ('Horizontal (hEOG)', 'Vertical (vEOG)')
# EEG reference given to the models. The three were trained on AASM derivations: each electrode referenced to
# the mastoid of the OTHER hemisphere (C3-M2, C4-M1...). Tool 2's reference (often linked mastoids or M2 alone)
# serves the other tools and is not imposed on the models.
REFERENCE_CONTRALATERAL = 'Contralateral mastoid (as the models were trained)'
REFERENCE_DECLARED = 'As declared in tool 2'
REFERENCE_OPTIONS = [REFERENCE_CONTRALATERAL, REFERENCE_DECLARED]


def eeg_options(cfg_entry):
    """Harmonized EEG names usable for scoring: the remap targets minus the reference, the mastoids, the EOG and the
    channels tool 2 declared as context channels (EOG, chin EMG, ECG)."""
    ref = cfg_entry.get('ref_channels', [])
    ref = ref if isinstance(ref, list) else []
    context = set((cfg_entry.get('context_channels') or {}).values())
    mastoids = set(LEFT_MASTOIDS + RIGHT_MASTOIDS)
    return [ch for orig, ch in cfg_entry.get('remap', {}).items()
            if ch not in ref and not EOG_NAME_RE.search(ch) and ch.upper() not in mastoids and orig not in context]


def electrode_side(ch):
    """'left' / 'right' / 'midline' from the 10-20 name: odd number = left hemisphere (C3, F3, O1), even =
    right (C4, F4, O2), 'z' = midline (Cz, Fz). None for a name that is not a 10-20 electrode."""
    m = re.search(r'(\d+)$', ch)
    if m:
        return 'left' if int(m.group(1)) % 2 else 'right'
    if ch.lower().endswith('z'):
        return 'midline'
    return None


def contralateral_refs(ch, names):
    """Reference channel(s) of an electrode under the AASM rule: a left electrode on the right mastoid (M2/A2),
    a right electrode on the left mastoid (M1/A1), a midline electrode on both averaged. `names` = the channels
    available. None when the mastoid needed is absent."""
    upper = {n.upper(): n for n in names}
    left = next((upper[m] for m in LEFT_MASTOIDS if m in upper), None)
    right = next((upper[m] for m in RIGHT_MASTOIDS if m in upper), None)
    side = electrode_side(ch)
    if side == 'left':
        return [right] if right else None
    if side == 'right':
        return [left] if left else None
    if side == 'midline':
        return [left, right] if left and right else None
    return None


def derivation_label(ch, refs):
    """'C3-M2' (the mastoids always written M1 / M2, the AASM naming Score_EDF used)."""
    names = ['M1' if r.upper() in LEFT_MASTOIDS else 'M2' for r in refs]
    return f'{ch}-{names[0]}' if len(names) == 1 else f'{ch}-(M1+M2)/2'


def reference_text(reference, refs_by_ch, cfg_entry):
    """How the EEG was referenced, for the parameters file and the report."""
    if reference == REFERENCE_CONTRALATERAL and refs_by_ch:
        text = 'contralateral mastoid: ' + ', '.join(derivation_label(ch, r) for ch, r in refs_by_ch.items())
        # the labels say M1 / M2: name the electrodes that stand for them when they are not M1 / M2 / A1 / A2
        stand_ins = {('M1' if m.upper() in LEFT_MASTOIDS else 'M2'): m for r in refs_by_ch.values() for m in r
                     if m.upper() not in ('M1', 'M2', 'A1', 'A2')}
        if stand_ins:
            text += ' (' + ', '.join(f'{k} = {v}' for k, v in sorted(stand_ins.items())) + ')'
        return text
    return f'as declared in tool 2: {cfg_entry.get("ref_channels", [])}'


def _read_configured(path, cfg_entry):
    """Every channel of tool 2's configuration, opened lazily under its harmonized name (for an EDF, the read this
    module always did). A BrainVision online reference absent from the file is left out of this read, since
    recreating it loads every channel into memory: its harmonized name is returned apart (None when there is none,
    always for an EDF), for _load_channels. Returns (raw, online reference)."""
    remap = cfg_entry.get('remap', {})
    raw = RL.read_raw(path, include=list(remap.keys()), add_online_reference=False)
    raw, _ = drop_suffix_duplicates(raw)
    raw.rename_channels(adapt_remap_dict_to_suffixes(raw, remap))
    reference, _ = RL.online_reference(path)
    online = remap.get(reference) if reference in remap else None
    return raw, (online if online not in raw.ch_names else None)


def _load_channels(raw, keep, online):
    """`raw` reduced to the channels `keep` and loaded, the online reference `online` recreated when `keep` names it."""
    raw.pick([ch for ch in keep if ch != online])
    raw.load_data()
    RL.check_finite(raw)   # samples that are not numbers (NaN, infinite): a damaged file, raises
    if online is not None and online in keep:
        RL.recreate_online_reference(raw, online)
    return raw


def load_eeg_contralateral(edf_path, cfg_entry, wanted):
    """EEG channels `wanted` (harmonized names), each referenced to its contralateral mastoid.
    Returns (raw, present, refs_by_ch, problem): problem is a message (raw None) when a mastoid is missing."""
    raw, online = _read_configured(edf_path, cfg_entry)
    names = raw.ch_names + ([online] if online else [])
    present = [ch for ch in wanted if ch in names]
    if not present:
        return None, [], {}, ''
    refs = {ch: contralateral_refs(ch, names) for ch in present}
    lacking = [ch for ch, r in refs.items() if not r]
    if lacking:
        return None, present, {}, f'no contralateral mastoid (M1/A1/TP9, M2/A2/TP10) for {", ".join(lacking)}'
    needed = present + sorted({m for r in refs.values() for m in r} - set(present))
    raw = _load_channels(raw, needed, online)
    raw.set_channel_types({ch: 'eeg' for ch in raw.ch_names}, verbose=False)
    groups = {tuple(r) for r in refs.values()}
    if len(groups) == 1:
        # Every electrode on the same side: one common reference, MNE's re-referencing (as load_eeg does).
        raw.set_eeg_reference(ref_channels=list(groups.pop()), verbose=False)
        raw.pick(present)
        return raw, present, refs, ''
    data = raw.get_data()
    idx = {ch: i for i, ch in enumerate(raw.ch_names)}
    derived = np.array([data[idx[ch]] - data[[idx[m] for m in refs[ch]]].mean(axis=0) for ch in present])
    out = mne.io.RawArray(derived, mne.create_info(present, raw.info['sfreq'], 'eeg'), verbose=False)
    return out, present, refs, ''


def load_eeg(edf_path, cfg_entry, wanted):
    """EEG channels `wanted` (harmonized names), re-referenced as declared in tool 2.
    Returns (raw, present) where `present` lists the wanted channels found."""
    raw, online = _read_configured(edf_path, cfg_entry)
    names = raw.ch_names + ([online] if online else [])
    ref = cfg_entry.get('ref_channels', [])
    present = [ch for ch in wanted if ch in names]
    if not present:
        return None, []
    ref_present = [ch for ch in ref if ch in names] if isinstance(ref, list) else []
    if ref == 'average':
        keep = [ch for ch in names if not EOG_NAME_RE.search(ch)]   # average of every EEG
    else:
        keep = present + [ch for ch in ref_present if ch not in present]
    raw = _load_channels(raw, keep, online)
    raw.set_channel_types({ch: 'eeg' for ch in raw.ch_names}, verbose=False)
    # GSSC was trained on referenced derivations (e.g. C3-M2): apply tool 2's reference.
    if ref == 'average':
        raw.set_eeg_reference(ref_channels='average', verbose=False)
    elif ref_present:
        raw.set_eeg_reference(ref_channels=ref_present, verbose=False)
    raw.pick(present)
    return raw, present


def eog_reference(path, cfg_entry, eog, reference, bipolar_pair=False):
    """How each EOG is referenced for the models (recording_lib.eog_reference): with the contralateral reference, the
    mastoid of the other side (the models learnt on E1-M2 / E2-M1), else tool 2's reference."""
    return RL.eog_reference(path, cfg_entry, eog, reference == REFERENCE_CONTRALATERAL, bipolar_pair)


def load_eog(edf_path, cfg_entry, sfreq, n_times, mode, reference=REFERENCE_CONTRALATERAL):
    """EOG from tool 2's context channels, at the EEG rate and length, referenced by eog_reference (a bipolar hEOG /
    vEOG: as recorded). Returns (data (n_ch, n_times) in V, names, notes, EOG reference description)."""
    ctx = cfg_entry.get('context_channels') or {}
    sides = {'EOG-L': ctx.get('eog_left'), 'EOG-R': ctx.get('eog_right')}
    if mode in SINGLE_EOG_MODES:
        role, label = SINGLE_EOG_MODES[mode]
        sides = {label: ctx.get(role)}
    sides = {k: v for k, v in sides.items() if v}
    if mode == 'None':
        return None, [], ['EOG not used (EOG mode = None)'], ''
    if not sides and mode in SINGLE_EOG_MODES:
        return None, [], [f'{mode.split()[0].lower()} EOG not declared in tool 2 (context channels): scored on EEG only'], ''
    if not sides:
        return None, [], ['no EOG declared in tool 2 (context channels): scored on EEG only'], ''
    if mode in BIPOLAR_EOG_MODES:       # a bipolar channel holds no reference term
        refs, eog_ref, notes = {}, '', []
    else:
        refs, eog_ref, notes = eog_reference(edf_path, cfg_entry, sides, reference,
                                             bipolar_pair=mode == 'L − R bipolar' and len(sides) == 2)
    inverse = {target: orig for orig, target in cfg_entry.get('remap', {}).items()}
    ref_orig = [inverse[h] for h in dict.fromkeys(h for r in refs.values() for h in r) if h in inverse]
    # Read the EOG apart from the EEG: one read with both would upsample everything to the fastest rate.
    try:
        eog = RL.read_raw(edf_path, include=list(sides.values()) + ref_orig)
    except ValueError:          # none of these channels in the file (the BrainVision reader says so)
        eog = None
    if eog is not None:
        eog, _ = drop_suffix_duplicates(eog)
    found = {k: v if v in eog.ch_names else f'{v}-0' for k, v in sides.items()} if eog is not None else {}
    found = {k: v for k, v in found.items() if v in eog.ch_names}
    if not found:
        return None, [], notes + [f'declared EOG {list(sides.values())} not found in the recording: scored on EEG only'], ''
    eog.pick(list(found.values()) + [o for o in ref_orig if o in eog.ch_names and o not in found.values()])
    eog.load_data()
    RL.check_finite(eog)
    if not np.isclose(eog.info['sfreq'], sfreq):
        eog.resample(sfreq, npad='auto', verbose=False)
    data = eog.get_data()
    # Same length as the EEG (a resample can be off by a sample or two): pad the end with zeros.
    if data.shape[1] >= n_times:
        data = data[:, :n_times]
    else:
        data = np.pad(data, ((0, 0), (0, n_times - data.shape[1])))
    by_name = dict(zip(eog.ch_names, data))
    divisors = context_divisors(cfg_entry)     # tool 2's correction of an input gain, before the reference
    for k, ch in found.items():
        if sides[k] in divisors:
            by_name[ch] = by_name[ch] / divisors[sides[k]]
            notes.append(f'{k} ({sides[k]}) divided by {divisors[sides[k]]:g} (tool 2)')
    rows = {}
    for k, ch in found.items():
        ref = [inverse[h] for h in refs.get(k, []) if h in inverse and inverse[h] in by_name]
        rows[k] = by_name[ch] - np.mean([by_name[o] for o in ref], axis=0) if ref else by_name[ch]
    if mode in SINGLE_EOG_MODES:
        return np.vstack(list(rows.values())), list(rows), notes, eog_ref
    if mode == 'L − R bipolar' and len(rows) == 2:
        # The L−R derivation doubles the conjugate eye movements and cancels the EEG common to both.
        return (rows['EOG-L'] - rows['EOG-R'])[None, :], ['EOG L-R'], notes, eog_ref
    if len(rows) != 2:
        notes.append(f'only {list(rows)[0]} found: used alone')
    return np.vstack(list(rows.values())), list(rows), notes, eog_ref


def gssc_combination_logits(infer, inst, eeg_names, eog_names, progress=None):
    """The scoring loop of gssc 0.0.9's EEGInfer.mne_infer, step for step, keeping what mne_infer
    throws away: the network output of EVERY signal combination (mne_infer only returns the final
    stages, not the probabilities). Pinned to gssc 0.0.9: re-check this loop before upgrading gssc.
    `progress(done, total)` (optional) is called after each combination.
    Returns (logits (n_combinations, n_epochs, 5), combination names, epoch start times in s)."""
    # GSSC was trained on 0.3-30 Hz data: filter where the data are wider (as mne_infer does)
    band = [0.3 if round(inst.info['highpass'], 2) < 0.3 else None,
            30. if round(inst.info['lowpass'], 2) > 30. else None]
    inst.filter(*band, verbose=False)
    signals = {'eeg': {'chans': eeg_names, 'drop': True, 'flip': False},
               'eog': {'chans': eog_names, 'drop': True, 'flip': False}}
    epo, start_time = gssc_prepare_inst(inst, infer.sig_len, infer.cut)   # 2560-sample (30 s) epochs
    sig_combs, perm_matrix, all_chans, _ = gssc_permute_sigs(epo, signals)
    data = gssc_zscore(epo.get_data(picks=all_chans) * 1e6)
    device = 'cuda' if infer.use_cuda else 'cpu'
    logits, combos = [], []
    for k, perm in enumerate(perm_matrix):
        sigs, used = {}, {'eeg': None, 'eog': None}
        for sig_idx, (sig_name, chans) in enumerate(sig_combs.items()):
            if not len(chans[perm[sig_idx]]):
                continue                                  # this signal left out of the combination
            ch, coef = gssc_check_flip_chan(chans[perm[sig_idx]][0])
            sig = coef * data[:, all_chans.index(ch), :infer.sig_len]
            sigs[sig_name] = torch.tensor(sig, dtype=torch.float32).reshape(-1, 1, sig.shape[-1]).to(device)
            used[sig_name] = ch
        with torch.no_grad():
            reps = infer.net(sigs, rep_output='rep_only').swapaxes(-1, 1)
            y, _ = infer.con_net(reps, torch.zeros(10, 1, 256).to(device))   # context network over the night
        logits.append(y[:, 0, ].float().cpu().numpy())
        combos.append(' + '.join(v for v in used.values() if v))
        if progress is not None:
            progress(k + 1, len(perm_matrix))
    n_ep = logits[0].shape[0]
    return np.array(logits), combos, np.arange(start_time, n_ep * 30, 30)


def run_gssc(infer, raw_eeg, eog_data, eog_names, progress=None):
    """One GSSC scoring. Returns (stages (str array), onsets_s, probs (n_epochs, 5),
    winning combination per epoch, number of combinations). `progress(done, total)`: after each combination."""
    eeg_names = list(raw_eeg.ch_names)
    data = raw_eeg.get_data()
    names, types = list(eeg_names), ['eeg'] * len(eeg_names)
    if eog_data is not None:
        data = np.vstack([data, eog_data])
        names += eog_names
        types += ['eog'] * len(eog_names)
    raw_in = mne.io.RawArray(data, mne.create_info(names, raw_eeg.info['sfreq'], types), verbose=False)
    logits, combos, onsets = gssc_combination_logits(infer, raw_in, eeg_names, eog_names, progress=progress)
    # Consensus = gssc's own loudest_vote (the same call as in mne_infer): per epoch, the combination
    # whose output is the most confident (lowest entropy) wins.
    stage_int = np.asarray(gssc_loudest_vote(logits))
    # Which combination won: the network outputs log-probabilities, so the lowest entropy of
    # loudest_vote is the highest log-probability of the predicted stage.
    win = np.argmax(logits.max(axis=2), axis=0)
    win_logits = logits[win, np.arange(logits.shape[1])]
    e = np.exp(win_logits - win_logits.max(axis=1, keepdims=True))     # softmax -> probabilities
    probs = e / e.sum(axis=1, keepdims=True)
    if not np.array_equal(probs.argmax(axis=1), stage_int):
        raise RuntimeError('hypnodensity inconsistent with the GSSC stages (gssc version changed?)')
    stages = np.array([GSSC_STAGE[int(s)] for s in stage_int])
    return stages, onsets.astype(float), probs, np.array(combos)[win], len(combos)


def load_expert(path):
    """Expert hypnogram, one label per line (tool 3 format)."""
    with open(path, encoding='utf-8', errors='replace') as f:
        return np.array([ln.strip() for ln in f if ln.strip()])


def agreement_metrics(cm):
    """Agreement with the expert from a 5 x 5 confusion matrix (rows expert, columns model, STAGES order): the
    same function for one night and for nights pooled (their summed matrix).
    Macro-F1 and balanced accuracy average over the stages the expert scored: a stage the expert never scored
    would otherwise weigh as a 0 or a 1 whatever the model does (a nap without N3, or without sleep).
    A night where the expert scored one stage only (a nap where the participant stays awake) has a kappa of 0
    (undefined when the model gives that stage everywhere) and an MCC of 0 by construction, whatever the model:
    it is flagged (single_stage_expert). Accuracy, balanced accuracy and macro-F1 then all measure the share of
    epochs given the expert's stage."""
    cm = np.asarray(cm, dtype=int)
    expert_counts = cm.sum(axis=1)
    present = expert_counts > 0                          # the stages the expert scored
    res = {'n_compared': int(cm.sum()), 'n_stages_expert': int(present.sum()),
           'single_stage_expert': bool(present.sum() == 1),
           'expert_stages': [s for s, p in zip(STAGES, present) if p]}
    if cm.sum() == 0:
        res.update({'accuracy': np.nan, 'kappa': np.nan, **{f'f1_{s}': np.nan for s in STAGES},
                    'macro_f1': np.nan, 'balanced_accuracy': np.nan, 'mcc': np.nan})
        return res
    # The (expert, model) pairs rebuilt from the counts: sklearn computes from the same confusion matrix as on
    # the epochs themselves, so the values are those of the epochs (their order does not matter).
    rows, cols = np.nonzero(cm)
    labels = np.array(STAGES)
    e = np.repeat(labels[rows], cm[rows, cols])
    g = np.repeat(labels[cols], cm[rows, cols])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')      # an undefined kappa (single-stage night): the value is kept, flagged
        res['accuracy'] = accuracy_score(e, g)
        res['kappa'] = cohen_kappa_score(e, g, labels=STAGES)
        f1 = f1_score(e, g, labels=STAGES, average=None, zero_division=np.nan)
        res['mcc'] = matthews_corrcoef(e, g)
    res.update({f'f1_{s}': (f1[i] if s in e or s in g else np.nan) for i, s in enumerate(STAGES)})
    res['macro_f1'] = float(np.mean(f1[present]))
    recall = np.diag(cm)[present] / expert_counts[present]
    res['balanced_accuracy'] = float(np.mean(recall))
    return res


def compare_scoring(expert, gssc, col='gssc'):
    """Agreement on the epochs both scored, restricted to expert labels W/N1/N2/N3/R
    (MT, custom stages and '?' are left out and counted). `gssc` = the automatic stages of any algorithm,
    `col` = its name in the long confusion table ('gssc', 'yasa', 'sleepfm')."""
    n = min(len(expert), len(gssc))
    e, g = expert[:n], gssc[:n]
    valid = np.isin(e, STAGES)
    e, g = e[valid], g[valid]
    cm = confusion_matrix(e, g, labels=STAGES) if len(e) else np.zeros((5, 5), dtype=int)
    res = agreement_metrics(cm)
    res['n_excluded_expert'] = int((~valid).sum())
    cm_long = pd.DataFrame([{'expert': STAGES[i], col: STAGES[j], 'n': int(cm[i, j])}
                            for i in range(5) for j in range(5)])
    return res, cm, cm_long


def _hours(n):
    return np.arange(n + 1) * EPOCH_SEC / 3600


def recording_start(edf_path):
    """Recording start usable as a clock time, or None. 01.01.85 00.00.00 is the EDF+ placeholder of an
    unknown (anonymised) start date and time, not a night starting at midnight: treated as unknown."""
    dt = RL.read_start_datetime(edf_path)
    if dt is None or dt == datetime.datetime(1985, 1, 1, 0, 0, 0):
        return None
    return dt


def clock_hours(dt):
    """Clock time as hours on a noon-to-noon scale (12 -> 36): a night that crosses midnight stays
    continuous (23:30 -> 23.5, 01:00 -> 25.0)."""
    h = dt.hour + dt.minute / 60 + dt.second / 3600
    return h + 24 if h < 12 else h


def clock_label(h):
    """Hours on the noon-to-noon scale -> 'HH:MM'."""
    total_min = int(round(h * 60))
    return f'{(total_min // 60) % 24:02d}:{total_min % 60:02d}'


def clock_ticks(x_min, x_max):
    """Full-hour ticks between x_min and x_max (every hour up to 12 h shown, else every 2 h)."""
    step = 1 if x_max - x_min <= 12 else 2
    first = int(np.ceil(x_min / step) * step)
    return list(range(first, int(np.floor(x_max)) + 1, step))


def add_clock_axis(ax, start_dt, x_max_h):
    """Second x axis under a relative-time axis (hours from recording start) giving the clock time."""
    if start_dt is None:
        return
    s = clock_hours(start_dt)
    ticks = clock_ticks(s, s + x_max_h)
    # placed ~0.65 inch under the axis whatever its height (the location is a fraction of the axis height)
    ax_height_in = ax.get_position().height * ax.figure.get_figheight()
    sec = ax.secondary_xaxis(-0.65 / ax_height_in)
    sec.set_xticks([t - s for t in ticks])
    sec.set_xticklabels([clock_label(t) for t in ticks], fontsize=8)
    sec.set_xlabel(f'Clock time (recording start {start_dt:%H:%M}, EDF header)', fontsize=8)


def _step_hypno(ax, labels, title, extra=(), custom_stages=()):
    """The toolkit's hypnogram (edf_io_lib.draw_hypnogram); `extra` = the non-AASM labels drawn as their own rows below
    N3, each in its custom-stage colour (MT and other grey)."""
    draw_hypnogram(ax, _hours(len(labels)), labels, custom_stages=list(extra),
                   colors={s: non_aasm_color(s, list(custom_stages)) for s in extra}, fontsize=9)
    ax.set_title(title, loc='left', fontsize=10)


def plot_hypnograms(gssc, expert, file_id, custom_stages=(), start_dt=None, algo='GSSC'):
    """Expert (if any) above the automatic one (`algo`). The expert's non-AASM labels (custom stages, MT, other)
    get their own rows below N3 on BOTH panels, so the two hypnograms keep the same vertical layout."""
    custom_stages = list(custom_stages)
    extra = []
    if expert is not None:
        expert = np.array([s if s in STAGES else non_aasm_group(s, custom_stages) for s in expert])
        extra = non_aasm_order([s for s in expert if s not in STAGES], custom_stages)
    n_rows = 2 if expert is not None else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, (2.0 + 0.3 * len(extra)) * n_rows + 0.4
                                                 + (0.6 if start_dt is not None else 0)),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    if expert is not None:
        _step_hypno(axes[0], expert, 'Expert hypnogram', extra, custom_stages)
    _step_hypno(axes[-1], gssc, f'{algo} hypnogram (automatic)', extra, custom_stages)
    axes[-1].set_xlabel('Time from recording start (h)')
    add_clock_axis(axes[-1], start_dt, len(gssc) * EPOCH_SEC / 3600)
    fig.suptitle(file_id, fontsize=11)
    fig.tight_layout()
    return fig


def _overlay_expert(ax, expert, n_epochs, lw=0.9, x0=0.0):
    """Expert hypnogram as a black step line over a hypnodensity (W on top, N3 at the bottom), REM in red at
    the line's width. Epochs whose expert label is not W/N1/N2/N3/R (MT, custom, '?') leave a gap. Returns
    True if drawn."""
    if expert is None:
        return False
    labels = np.asarray(expert)[:n_epochs]
    if not np.isin(labels, STAGES).any():
        return False
    y = np.array([OVERLAY_Y.get(s, np.nan) for s in labels], dtype=float)
    x = x0 + _hours(len(y))
    ax.step(x, np.append(y, y[-1]), where='post', color='black', lw=lw)
    for i in np.where(labels == 'R')[0]:
        ax.plot(x[i:i + 2], [y[i], y[i]], color=HYPNO_REM_COLOR, lw=lw, solid_capstyle='butt')
    return True


def plot_hypnodensity(probs, file_id, expert=None, start_dt=None):
    fig, ax = plt.subplots(figsize=(12, 2.8 + (0.6 if start_dt is not None else 0)))
    x = _hours(len(probs))[:-1]
    ax.stackplot(x, probs.T, labels=STAGES, colors=[STAGE_COLORS[s] for s in STAGES],
                 step='post', linewidth=0)
    if _overlay_expert(ax, expert, len(probs)):
        ax_st = ax.twinx()                       # stage names of the expert line, on the right
        ax_st.set_ylim(0, 1)
        ax_st.set_yticks(list(OVERLAY_Y.values()))
        ax_st.set_yticklabels(list(OVERLAY_Y.keys()), fontsize=8)
        ax_st.set_ylabel('Expert (black line)', fontsize=8)
    ax.set_xlim(0, _hours(len(probs))[-1])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Probability')
    ax.set_xlabel('Time from recording start (h)')
    ax.legend(loc='upper left', bbox_to_anchor=(1.06, 1.0), fontsize=9, frameon=False)
    ax.set_title(f'{file_id}: hypnodensity (probability of each stage per epoch)', loc='left', fontsize=10)
    add_clock_axis(ax, start_dt, len(probs) * EPOCH_SEC / 3600)
    fig.tight_layout()
    return fig


HYPNODENSITY_ROWS_PER_FIG = 20   # participants per stacked figure in the database report


def plot_hypnodensity_stack(nights, x_range, title, clock=False):
    """One hypnodensity per row, all on the same time axis, for a quick visual comparison across
    participants. nights = list of (row label, probs (n_epochs, 5), expert labels or None, start in
    noon-to-noon clock hours or None). clock=True: rows placed at their real clock time (x_range in
    clock hours, midnight marked), so early and late sleepers stand out; clock=False: hours from each
    recording start. The expert hypnogram, when available, is drawn over the row as a black step line
    (W on top, N3 at the bottom)."""
    n = len(nights)
    height = 0.6 * n + 1.0                       # inches: fixed margins below, whatever n
    fig, axes = plt.subplots(n, 1, figsize=(12, height), sharex=True, squeeze=False)
    axes = axes[:, 0]
    has_expert = False
    for ax, (label, probs, expert, start_h) in zip(axes, nights):
        x0 = start_h if clock else 0.0
        x = x0 + _hours(len(probs))[:-1]
        ax.stackplot(x, probs.T, colors=[STAGE_COLORS[s] for s in STAGES], step='post', linewidth=0)
        has_expert = _overlay_expert(ax, expert, len(probs), lw=0.7, x0=x0) or has_expert
        if clock and x_range[0] <= 24 <= x_range[1]:
            ax.axvline(24, color='#444444', lw=0.6, ls='--')          # midnight
        ax.set_xlim(*x_range)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=8)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
    if clock:
        ticks = clock_ticks(*x_range)
        axes[-1].set_xticks(ticks)
        axes[-1].set_xticklabels([clock_label(t) for t in ticks])
        axes[-1].set_xlabel('Clock time (recording start from the EDF header; dashed line = midnight)')
    else:
        axes[-1].set_xlabel('Time from recording start (h)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=STAGE_COLORS[s]) for s in STAGES]
    fig.legend(handles, STAGES, loc='upper right', bbox_to_anchor=(0.99, 1.0), ncol=5, fontsize=8,
               frameon=False)
    if has_expert:
        title += ' (black line = expert hypnogram, W top to N3 bottom)'
    fig.suptitle(title, x=0.01, ha='left', fontsize=10)
    fig.subplots_adjust(left=0.1, right=0.99, top=1 - 0.45 / height, bottom=0.5 / height, hspace=0.25)
    return fig


def plot_confusion(cm, title, algo='GSSC'):
    """Rows = expert, columns = the algorithm. Colour and bold text = % of the expert row, (n) = epoch count."""
    row_sum = cm.sum(axis=1, keepdims=True)
    pct = np.where(row_sum > 0, cm / np.where(row_sum > 0, row_sum, 1) * 100, np.nan)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    # Full ColorBrewer Greens (white to #00441b); the text turns white on the dark cells
    greens = plt.cm.Greens
    im = ax.imshow(pct, cmap=greens, vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            if row_sum[i, 0] > 0:
                # the % of the expert row is the main reading (comparable across stages and nights);
                # the epoch count below says how many epochs that % rests on.
                # White text where the cell colour is dark (luma of its RGB below 0.5).
                r, g, b, _ = greens(pct[i, j] / 100)
                color = 'white' if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else '#222222'
                ax.text(j, i - 0.1, f'{pct[i, j]:.0f} %', ha='center', va='center', fontsize=10,
                        fontweight='bold', color=color)
                ax.text(j, i + 0.25, f'({cm[i, j]})', ha='center', va='center', fontsize=7, color=color)
    ax.set_xticks(range(5))
    ax.set_xticklabels(STAGES)
    ax.set_yticks(range(5))
    ax.set_yticklabels(STAGES)
    ax.set_xlabel(algo)
    ax.set_ylabel('Expert')
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label='% of the expert stage (row)')
    fig.tight_layout()
    return fig


def profile_cols(col='gssc'):
    return [f'p_{s}' for s in STAGES] + [f'pct_{col}_{s}' for s in STAGES]


PROFILE_COLS = profile_cols('gssc')


def non_aasm_profile(expert, gssc, probs, custom_stages, col='gssc'):
    """What the algorithm (`col`: 'gssc', 'yasa', 'sleepfm') makes of the expert epochs outside W/N1/N2/N3/R
    (custom stages, MT, other): per group, the number of epochs, the mean hypnodensity (p_W..p_R) and the % of
    epochs per automatic stage. The 5 AASM expert stages are added as reference rows (kind 'aasm_reference'),
    to see which stage a custom one resembles. Returns an empty DataFrame when the night has no such epoch."""
    n = min(len(expert), len(gssc))
    e, g, pr = np.asarray(expert[:n]), np.asarray(gssc[:n]), probs[:n]
    if np.isin(e, STAGES).all():
        return pd.DataFrame()
    groups = np.array([s if s in STAGES else non_aasm_group(s, custom_stages) for s in e])
    order = list(STAGES) + non_aasm_order([x for x in groups if x not in STAGES], list(custom_stages))
    rows = []
    for st in order:
        m = groups == st
        if not m.any():
            continue
        kind = ('aasm_reference' if st in STAGES else 'custom' if st in custom_stages
                else 'MT' if st == 'MT' else 'other')
        row = {'stage_expert': st, 'kind': kind, 'n_epochs': int(m.sum())}
        for i, s in enumerate(STAGES):
            row[f'p_{s}'] = float(pr[m, i].mean())
        for s in STAGES:
            row[f'pct_{col}_{s}'] = float((g[m] == s).mean() * 100)
        if kind == 'other':
            row['labels'] = ', '.join(sorted(set(e[m])))
        rows.append(row)
    return pd.DataFrame(rows)


def pool_profiles(df, custom_stages=(), col='gssc'):
    """Database profile: per expert stage, the per-night means weighted by the number of epochs."""
    rows = []
    for st, d in df.groupby('stage_expert', sort=False):
        w = d['n_epochs'].astype(float)
        row = {'stage_expert': st, 'kind': d['kind'].iloc[0], 'n_epochs': int(w.sum()),
               'n_nights': int(d['file_id'].nunique())}
        for c in profile_cols(col):
            row[c] = float((d[c].astype(float) * w).sum() / w.sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    order = list(STAGES) + non_aasm_order([s for s in out['stage_expert'] if s not in STAGES],
                                          list(custom_stages))
    out['_o'] = [order.index(s) for s in out['stage_expert']]
    return out.sort_values('_o').drop(columns='_o').reset_index(drop=True)


def plot_non_aasm_profile(df, title, algo='GSSC', col='gssc'):
    """Two panels of horizontal stacked bars, one bar per expert stage: the mean hypnodensity (left) and
    the % of epochs per automatic stage (right). AASM reference bars on top, the non-AASM stages below a line."""
    labels = [f'{r.stage_expert}  (n={r.n_epochs})' for r in df.itertuples()]
    y = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(df) + 1.6), sharey=True)
    for ax, prefix, scale, sub in [(axes[0], 'p_', 1.0, 'Mean hypnodensity (probability)'),
                                   (axes[1], f'pct_{col}_', 100.0, f'Stage given by {algo} (% of epochs)')]:
        left = np.zeros(len(df))
        for s in STAGES:
            v = df[f'{prefix}{s}'].astype(float).values / scale
            ax.barh(y, v, left=left, color=STAGE_COLORS[s], label=s, height=0.7)
            for yi, (l0, vi) in enumerate(zip(left, v)):
                if vi >= 0.12:
                    ax.text(l0 + vi / 2, yi, f'{vi * 100:.0f}%', ha='center', va='center', fontsize=7,
                            color='#222222')
            left += v
        n_ref = int((df['kind'] == 'aasm_reference').sum())
        if 0 < n_ref < len(df):
            ax.axhline(n_ref - 0.5, color='#222222', lw=1)
        ax.set_xlim(0, 1)
        ax.set_title(sub, fontsize=9)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0', '50 %', '100 %'])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_ylabel('Expert stage')
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    return fig


def non_aasm_help(algo='GSSC'):
    return (f'<p style="font-size:85%;color:#555">{algo} only produces W, N1, N2, N3 and R, so the expert '
            'epochs scored with another label (custom stages declared in tool 3, MT, other) cannot enter '
            f'the kappa, accuracy, F1 or confusion matrix. This section shows what {algo} makes of them: '
            f'their mean hypnodensity and the stage {algo} gives them, next to the same bars for the five '
            'AASM expert stages (above the line) as a reference. Example: a custom N4 whose bar looks '
            f'like the N3 bar is read as deep N3 sleep by {algo}.</p>')


NON_AASM_HELP = non_aasm_help('GSSC')


def metrics_html(res):
    def f(v, pct=False):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return '–'
        return f'{v * 100:.1f} %' if pct else f'{v:.3f}'
    rows = [('Epochs compared', res['n_compared']),
            ('Epochs left out (expert label not W/N1/N2/N3/R)', res['n_excluded_expert']),
            ('Accuracy', f(res['accuracy'], pct=True)), ("Cohen's kappa", f(res['kappa'])),
            ('MCC', f(res.get('mcc'))), ('Macro-F1', f(res.get('macro_f1'))),
            ('Balanced accuracy', f(res.get('balanced_accuracy'), pct=True))]
    rows += [(f'F1 {s}', f(res[f'f1_{s}'])) for s in STAGES]
    body = ''.join(f'<tr><td style="padding:2px 14px 2px 0">{k}</td><td><b>{v}</b></td></tr>'
                   for k, v in rows)
    single = ''
    if res.get('single_stage_expert'):
        stage = ', '.join(res.get('expert_stages', []))
        single = ('<p style="font-size:85%;color:#e65100">⚠ The expert scored a single stage here '
                  f'({stage}): the kappa and the MCC are 0 (or undefined) whatever the model, by construction. The '
                  'accuracy, the balanced accuracy and the macro-F1 all measure here the share of epochs given the '
                  "expert's stage.</p>")
    return (f'<table style="font-size:90%">{body}</table>{single}'
            '<p style="font-size:85%;color:#555">Kappa: agreement corrected for chance (above 0.6 = '
            'substantial, above 0.8 = almost perfect; two human scorers typically reach 0.7-0.8). '
            'MCC: correlation between the expert and the model over every stage (0 = chance, 1 = perfect). '
            'F1 per stage: balance of the epochs of that stage found and correctly labelled. Macro-F1: mean of '
            'the F1 over the stages the expert scored. Balanced accuracy: mean, over the same stages, of the '
            "share of the expert's epochs the model gives the same stage.</p>")


def params_html(params):
    rows = ''.join(f'<tr><td style="padding:2px 12px 2px 0"><b>{k}</b></td><td>{v}</td></tr>'
                   for k, v in params.items())
    return f'<table style="font-size:90%">{rows}</table>'


def save_report_html(path, title, items):
    """mne.Report from an ORDERED list of ('fig'|'html', title, payload); None payloads skipped."""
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
    for kind, _, payload in items:
        if kind == 'fig' and payload is not None:
            plt.close(payload)


def load_eeg_for_models(edf_path, cfg_entry, wanted, reference):
    """EEG `wanted` with the reference chosen for the models. Contralateral mastoid by default; a participant
    without the mastoid needed falls back to tool 2's reference, said in the notes.
    Returns (raw, present, reference description, notes, {electrode: its reference channels})."""
    declared = cfg_entry.get('ref_channels', [])
    declared = declared if isinstance(declared, list) else []
    if reference == REFERENCE_CONTRALATERAL:
        raw, present, refs, problem = load_eeg_contralateral(edf_path, cfg_entry, wanted)
        if not problem:
            return raw, present, reference_text(reference, refs, cfg_entry), [], refs
        raw, present = load_eeg(edf_path, cfg_entry, wanted)
        return (raw, present, reference_text(REFERENCE_DECLARED, {}, cfg_entry) + ' (fallback)',
                [f'{problem}: reference declared in tool 2 used instead'], {ch: declared for ch in present})
    raw, present = load_eeg(edf_path, cfg_entry, wanted)
    return raw, present, reference_text(REFERENCE_DECLARED, {}, cfg_entry), [], {ch: declared for ch in present}


def eog_used(cfg_entry, eog_mode):
    """{label: original name} of the EOG an EOG mode (EOG_MODES, or YASA's 'Left' / 'Right' / 'Horizontal' / 'Vertical' /
    'None') uses."""
    ctx = cfg_entry.get('context_channels') or {}
    sides = {'EOG-L': ctx.get('eog_left'), 'EOG-R': ctx.get('eog_right')}
    if eog_mode in ('Left only', 'Left'):
        sides = {'EOG-L': sides['EOG-L']}
    elif eog_mode in ('Right only', 'Right'):
        sides = {'EOG-R': sides['EOG-R']}
    elif eog_mode in ('Horizontal (hEOG)', 'Horizontal'):
        sides = {'hEOG': ctx.get('eog_horizontal')}
    elif eog_mode in ('Vertical (vEOG)', 'Vertical'):
        sides = {'vEOG': ctx.get('eog_vertical')}
    elif eog_mode == 'None':
        sides = {}
    return {label: orig for label, orig in sides.items() if orig}


def channel_checks(path, cfg_entry, refs_by_ch, eog, context_roles=()):
    """The checks (channel_check_lib) of what one model receives: its EEG electrodes and their reference channels
    (refs_by_ch, a reference of more than 2 channels, e.g. an average, is not checked channel by channel), its EOG
    ({label: original name}) and its context channels ('ecg', 'emg'). Each EEG channel is compared with the EEG channels
    of tool 2's configuration. Warnings only; never raises (a check that fails is said in the list)."""
    checked = {ch: 'electrode' for ch in refs_by_ch}
    for ch, refs in refs_by_ch.items():
        for r in (refs if refs and len(refs) <= 2 else []):
            if r not in refs_by_ch:
                users = [c for c, rs in refs_by_ch.items() if rs and r in rs]
                checked[r] = 'reference of ' + ', '.join(users)
    try:
        warnings = CC.channel_quality_warnings(path, cfg_entry, CC.eeg_pool(path, cfg_entry), checked, eog)
        if context_roles:
            warnings += CC.context_amplitude_warnings(path, cfg_entry, context_roles)
        return warnings
    except Exception as e:
        return [f'channel check not done ({e})']


def score_night_gssc(infer, edf_path, cfg_entry, wanted, one_mode, eog_mode, reference=REFERENCE_CONTRALATERAL,
                     progress=None):
    """The scoring part of tool 3bis's score_one: EEG `wanted` with the chosen reference, EOG as declared in
    tool 2 (EOG mode), then GSSC. One-electrode mode never substitutes a missing electrode. `progress(done,
    total)` (optional): after each signal combination GSSC scores.
    Raises on a fatal problem. Returns a dict (stages, onsets, probs, winner, n_comb, present, eog_names,
    reference, eog_reference, notes, checks)."""
    raw, present, ref_text, notes, refs = load_eeg_for_models(edf_path, cfg_entry, wanted, reference)
    missing = [ch for ch in wanted if ch not in present]
    if one_mode and missing:
        raise RuntimeError(f'electrode {wanted[0]} absent (not substituted)')
    if not present:
        raise RuntimeError(f'none of the chosen electrodes present ({", ".join(wanted)})')
    if missing:
        notes.append(f'electrode(s) absent, scored without them: {", ".join(missing)}')
    eog_data, eog_names, eog_notes, eog_ref = load_eog(edf_path, cfg_entry, raw.info['sfreq'], raw.n_times,
                                                       eog_mode, reference)
    notes += eog_notes
    stages, onsets, probs, winner, n_comb = run_gssc(infer, raw, eog_data, eog_names, progress=progress)
    # gssc 0.0.9 (its prepare_inst, also behind its own mne_infer) takes the time of the last sample as the duration:
    # a recording lasting a whole number of 30-s epochs loses its last, complete, epoch (gssc issue #9, open since
    # 2025-08-25). Said, not corrected, so that the stages stay gssc's own.
    whole = int(raw.n_times // (EPOCH_SEC * raw.info['sfreq']))
    if len(stages) < whole:
        notes.append(f'GSSC scored {len(stages)} of the {whole} epochs: the recording lasts a whole number of 30-s '
                     'epochs, and gssc 0.0.9 then leaves out the last one (it takes the time of the last sample as '
                     'the duration). That epoch has no GSSC stage and stays out of the comparison.')
    checks = channel_checks(edf_path, cfg_entry, refs, eog_used(cfg_entry, eog_mode) if eog_names else {})
    return {'stages': stages, 'onsets': onsets, 'probs': probs, 'winner': winner, 'n_comb': n_comb,
            'present': present, 'eog_names': eog_names, 'reference': ref_text, 'eog_reference': eog_ref,
            'notes': notes, 'checks': checks}


# ---------------------------------------------------------------------------------------------------------
# YASA and SleepFM (ported from python/Score_EDF): one read of the channels a model needs
# ---------------------------------------------------------------------------------------------------------
# The six AASM derivations, in Score_EDF's order (SleepFM is given those present)
AASM_EEG = ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']
SLEEPFM_FALLBACK_BAS = ['EEG', 'EEG2', 'EEG3']   # generic EEG names SleepFM knows, for an unusual electrode name


def read_signals(edf_path, cfg_entry, electrodes, reference, extra, eog_keys=None):
    """ONE read of the EEG `electrodes` (tool 2's harmonized names, with what their reference needs) and of the
    `extra` channels ({key: original name or None}, e.g. tool 2's context channels), on the common time grid
    MNE gives them (the fastest rate among them). The EEG is referenced as asked (each electrode minus the mean
    of its reference channels). `eog_keys` = {key of `extra`: 'EOG-L' / 'EOG-R'}: these EOG are referenced by
    eog_reference. Returns (sfreq, eeg {label: data in V}, extra {key: data or None}, reference description, notes,
    {electrode: its reference channels}, EOG reference description). Electrodes absent from the recording are left
    out (listed in the notes)."""
    remap = cfg_entry.get('remap', {})
    inverse = {target: orig for orig, target in remap.items()}
    available = [ch for ch in remap.values()]
    notes = []
    present = [e for e in electrodes if e in inverse]
    absent = [e for e in electrodes if e not in inverse]
    if absent:
        notes.append(f'electrode(s) not in the tool-2 configuration, left out: {", ".join(absent)}')
    refs_by_ch = {}
    if present and reference == REFERENCE_CONTRALATERAL:
        refs_by_ch = {e: contralateral_refs(e, available) for e in present}
        lacking = [e for e, r in refs_by_ch.items() if not r]
        if lacking:
            notes.append(f'no contralateral mastoid (M1/A1/TP9, M2/A2/TP10) for {", ".join(lacking)}: reference '
                         'declared in tool 2 used instead')
            refs_by_ch = {}
    if present and not refs_by_ch:
        declared = cfg_entry.get('ref_channels', [])
        if declared == 'average':
            ref_set = [ch for ch in available if not EOG_NAME_RE.search(ch)]
        else:
            ref_set = [ch for ch in (declared if isinstance(declared, list) else []) if ch in inverse]
        refs_by_ch = {e: ref_set for e in present}
        ref_desc = reference_text(REFERENCE_DECLARED, {}, cfg_entry)
    else:
        ref_desc = reference_text(reference, refs_by_ch, cfg_entry)
    eog_keys = eog_keys or {}
    eog = {label: extra[key] for key, label in eog_keys.items() if extra.get(key)}
    eog_refs, eog_ref, eog_notes = eog_reference(edf_path, cfg_entry, eog, reference) if eog else ({}, '', [])
    notes += eog_notes
    eeg_needed = list(dict.fromkeys(present + [r for rs in refs_by_ch.values() for r in rs]
                                    + [r for rs in eog_refs.values() for r in rs if r in inverse]))
    extra_orig = {k: v for k, v in extra.items() if v}
    include = list(dict.fromkeys([inverse[h] for h in eeg_needed] + list(extra_orig.values())))
    if not include:
        raise RuntimeError('no channel to read')
    raw = RL.read_raw(edf_path, include=include)
    raw, _ = drop_suffix_duplicates(raw)
    names = set(raw.ch_names)

    def find(orig):
        return orig if orig in names else (f'{orig}-0' if f'{orig}-0' in names else None)

    raw.load_data()
    RL.check_finite(raw)
    sfreq = raw.info['sfreq']
    data = {}
    for h in eeg_needed:
        ch = find(inverse[h])
        if ch is not None:
            data[h] = raw.get_data(picks=[ch])[0]
    eeg = {}
    for e in present:
        if e not in data or any(r not in data for r in refs_by_ch[e]):
            notes.append(f'{e} (or its reference) not found in the recording: left out')
            continue
        ref = refs_by_ch[e]
        label = derivation_label(e, ref) if reference == REFERENCE_CONTRALATERAL and ref and \
            ref_desc.startswith('contralateral') else e
        eeg[label] = data[e] - np.mean([data[r] for r in ref], axis=0) if ref else data[e]
    out_extra = {}
    divisors = context_divisors(cfg_entry)     # tool 2's correction of an input gain, before the EOG reference
    for k, orig in extra.items():
        ch = find(orig) if orig else None
        out_extra[k] = raw.get_data(picks=[ch])[0] if ch is not None else None
        if orig and ch is None:
            notes.append(f'{k} channel {orig} not found in the recording')
        if ch is not None and orig in divisors:
            out_extra[k] = out_extra[k] / divisors[orig]
            notes.append(f'{k} ({orig}) divided by {divisors[orig]:g} (tool 2)')
    for key, label in eog_keys.items():
        ref = eog_refs.get(label, [])
        if ref and out_extra.get(key) is not None and all(r in data for r in ref):
            out_extra[key] = out_extra[key] - np.mean([data[r] for r in ref], axis=0)
    return sfreq, eeg, out_extra, ref_desc, notes, refs_by_ch, eog_ref


YASA_EMG_DECLARED = 'Chin EMG declared in tool 2'


def score_night_yasa(edf_path, cfg_entry, eeg, eog_side, reference=REFERENCE_CONTRALATERAL, emg=YASA_EMG_DECLARED):
    """YASA (Vallat & Walker 2021) on one night, as Score_EDF ran it: one EEG (C4-M1 preferred by YASA), one EOG
    (`eog_side` 'Left' / 'Right' / 'Horizontal' / 'Vertical' / 'None', from tool 2's context channels) and one chin
    EMG, unfiltered (YASA filters itself and says not to filter before). `emg`: YASA_EMG_DECLARED (tool 2's context
    channel), 'None' (no EMG) or the name of an EDF channel chosen by hand (absent from a recording: scored without
    EMG, noted). The recording is scored whole, from t = 0: epoch i = expert line i. Returns a dict (stages, onsets,
    probs, used, reference, eog_reference, notes, checks)."""
    if not YASA_OK:
        raise RuntimeError('YASA is not installed')
    ctx = cfg_entry.get('context_channels') or {}
    eog_orig = {'Left': ctx.get('eog_left'), 'Right': ctx.get('eog_right'), 'Horizontal': ctx.get('eog_horizontal'),
                'Vertical': ctx.get('eog_vertical')}.get(eog_side)
    emg_orig = ctx.get('emg') if emg == YASA_EMG_DECLARED else (None if emg in (None, 'None') else emg)
    eog_label = {'Left': 'EOG-L', 'Right': 'EOG-R', 'Horizontal': 'hEOG', 'Vertical': 'vEOG'}.get(eog_side)
    # an EOG of one eye gets the EEG's reference (eog_reference); a bipolar hEOG / vEOG is used as recorded
    sfreq, eeg_sig, extra, ref_desc, notes, refs, eog_ref = read_signals(
        edf_path, cfg_entry, [eeg], reference, {'eog': eog_orig, 'emg': emg_orig},
        eog_keys={'eog': eog_label} if eog_label in ('EOG-L', 'EOG-R') else None)
    if not eeg_sig:
        raise RuntimeError(f'electrode {eeg} absent (not substituted)')
    if eog_side != 'None' and not eog_orig:
        notes.append(f'{eog_side.lower()} EOG not declared in tool 2 (context channels): scored without EOG')
    if eog_side in ('Horizontal', 'Vertical') and extra['eog'] is not None:
        notes.append(f'{eog_side.lower()} bipolar EOG ({eog_orig}) as recorded: YASA learnt a left EOG against the '
                     'mastoid (LOC-M2)')
    if emg == YASA_EMG_DECLARED and not ctx.get('emg'):
        notes.append('no chin EMG declared in tool 2 (context channels): scored without EMG')
    eeg_label = next(iter(eeg_sig))
    chans = {eeg_label: ('eeg', eeg_sig[eeg_label])}
    if extra['eog'] is not None:
        chans['EOG'] = ('eog', extra['eog'])
    if extra['emg'] is not None:
        chans['EMG'] = ('emg', extra['emg'])
    raw = mne.io.RawArray(np.stack([v for _, v in chans.values()]),
                          mne.create_info(list(chans), sfreq, ch_types=[t for t, _ in chans.values()]),
                          verbose='error')
    yasa_logger = logging.getLogger('yasa')      # YASA 0.8 no longer exposes yasa.logger
    level = yasa_logger.level
    yasa_logger.setLevel('ERROR')
    try:
        staging = yasa.SleepStaging(raw, eeg_name=eeg_label, eog_name='EOG' if 'EOG' in chans else None,
                                    emg_name='EMG' if 'EMG' in chans else None)
        # predict() returns a yasa.Hypnogram holding the probabilities (predict_proba() was removed in YASA 0.8)
        proba = staging.predict().proba
    finally:
        yasa_logger.setLevel(level)
    proba = proba.rename(columns={'W': 'W', 'WAKE': 'W', 'REM': 'R'})
    probs = proba[STAGES].to_numpy(float)
    stages = np.array([STAGES[i] for i in probs.argmax(axis=1)])
    used = {'eeg': eeg_label, 'eog': eog_orig if extra['eog'] is not None else None,
            'emg': emg_orig if extra['emg'] is not None else None}
    # the chin EMG is checked when it is the one declared in tool 2 (channel_check_lib reads the context channels)
    checks = channel_checks(edf_path, cfg_entry, {eeg: refs.get(eeg)},
                            {eog_label: eog_orig} if used['eog'] else {},
                            ('emg',) if used['emg'] and emg_orig == ctx.get('emg') else ())
    return {'stages': stages, 'onsets': 30.0 * np.arange(len(stages)), 'probs': probs, 'used': used,
            'reference': ref_desc, 'eog_reference': eog_ref, 'notes': notes, 'checks': checks}


def find_resp_channels(edf_path):
    """Respiratory channels for SleepFM, found by name with Score_EDF's alias lists (one per role):
    {SleepFM name: original EDF name}."""
    import sleepfm_lib as SFM
    names = RL.read_raw(edf_path).ch_names
    lower = {n.strip().lower(): n for n in names}
    found, used = {}, set()
    for role, aliases in SFM.RESP_ALIASES.items():
        for a in aliases:
            ch = lower.get(a.strip().lower())
            if ch is not None and ch not in used:
                found[role] = ch
                used.add(ch)
                break
    return found


def sleepfm_eog_roles(ctx):
    """The EOG SleepFM receives, from tool 2's context channels `ctx`: {its channel name: (tool 2's role, label)}. Both
    eyes when one of them is declared, else the horizontal bipolar EOG as EOG1; never the vertical one."""
    if ctx.get('eog_left') or ctx.get('eog_right'):
        return {'EOG1': ('eog_left', 'EOG-L'), 'EOG2': ('eog_right', 'EOG-R')}
    return {'EOG1': ('eog_horizontal', 'hEOG')}


def score_night_sleepfm(edf_path, cfg_entry, sleepfm_root, reference=REFERENCE_CONTRALATERAL, device='cpu',
                        full_tail=False, workdir=None, progress=None):
    """SleepFM-Clinical on one night, as Score_EDF prepared it: the AASM EEG derivations present (F3, F4, C3,
    C4, O1, O2), both EOG (else the horizontal bipolar one, sleepfm_eog_roles), chin EMG and ECG from tool 2's context
    channels, the respiratory channels found by
    name; filtered, 128 Hz, z-scored (sleepfm_lib). full_tail=True: the last minutes predicted with the whole
    night as context, as Score_EDF did (slower; the default uses sleepfm_lib.TAIL_CONTEXT_CHUNKS).
    Returns a dict: stages / onsets / probs per 30-s epoch from t = 0, the native 5-s table (starts_s, stops_s,
    probs_5s, source), the features + final-layer parameters for recalibration B, used (channels per modality),
    reference, eog_reference, notes, checks. `progress(done, total)` (optional): after each 5-min chunk of the
    night."""
    import sleepfm_lib as SFM
    tail_context_chunks = None if full_tail else SFM.TAIL_CONTEXT_CHUNKS
    ctx = cfg_entry.get('context_channels') or {}
    options = eeg_options(cfg_entry)
    electrodes = [e for e in AASM_EEG if e in options] or options[:len(SLEEPFM_FALLBACK_BAS)]
    resp = find_resp_channels(edf_path)
    eog_roles = sleepfm_eog_roles(ctx)
    extra = {**{key: ctx.get(role) for key, (role, _) in eog_roles.items()}, 'EMG': ctx.get('emg'),
             'ECG': ctx.get('ecg'), **{f'resp:{k}': v for k, v in resp.items()}}
    # an EOG of one eye gets the EEG's reference (eog_reference); a bipolar hEOG is used as recorded
    sfreq, eeg_sig, sig, ref_desc, notes, refs, eog_ref = read_signals(
        edf_path, cfg_entry, electrodes, reference, extra,
        eog_keys={key: label for key, (_, label) in eog_roles.items() if label in ('EOG-L', 'EOG-R')})
    if 'EOG2' not in eog_roles and sig['EOG1'] is not None:
        notes.append(f'no left / right EOG declared in tool 2: the horizontal bipolar EOG ({ctx.get("eog_horizontal")}) '
                     'given as EOG1')
    groups = SFM.channel_groups(sleepfm_root)
    bas, generic = {}, list(SLEEPFM_FALLBACK_BAS)
    for label, values in eeg_sig.items():
        name = label.replace('-', ':')                  # SleepFM's names: 'C3:M2' (Score_EDF's convention)
        if name not in groups['BAS']:
            name = label if label in groups['BAS'] else (generic.pop(0) if generic else None)
        if name is None:
            notes.append(f'{label}: no name SleepFM recognises left, not used')
            continue
        bas[name] = values
    for key in eog_roles:
        if sig[key] is not None:
            bas[key] = sig[key]
    others = {}
    if sig['ECG'] is not None:
        others['ECG'] = sig['ECG']
    for role in resp:
        if sig[f'resp:{role}'] is not None:
            others[role] = sig[f'resp:{role}']
    if not resp:
        notes.append('no respiratory channel found by name (Thoracic, Abdominal, Flux/Airflow, SpO2, Pulse)')
    r = SFM.score_signals(bas, sig['EMG'], others, sfreq, sleepfm_root, device=device,
                          tail_context_chunks=tail_context_chunks, workdir=workdir, progress=progress)
    n_epochs = int(np.floor(r['stops_s'].max() / EPOCH_SEC))
    probs30 = SFM.to_epochs(r['starts_s'], r['stops_s'], r['probs'], n_epochs, EPOCH_SEC)
    stages = np.array([STAGES[i] for i in np.nanargmax(probs30, axis=1)])
    used = {'BAS': [n for n in r['channels'] if r['channels'][n] == 'BAS'],
            'EMG': [ctx.get('emg')] if sig['EMG'] is not None else [],
            'EKG': [ctx.get('ecg')] if sig['ECG'] is not None else [],
            'RESP': [f'{role} = {ch}' for role, ch in resp.items() if sig[f'resp:{role}'] is not None],
            'EOG': [ctx.get(role) for key, (role, _) in eog_roles.items() if sig[key] is not None]}
    eog_checked = {label: ctx.get(role) for key, (role, label) in eog_roles.items() if sig[key] is not None}
    checks = channel_checks(edf_path, cfg_entry, {e: refs.get(e) for e in electrodes if e in refs}, eog_checked,
                            tuple(role for role, key in (('ecg', 'ECG'), ('emg', 'EMG')) if sig[key] is not None))
    return {'stages': stages, 'onsets': EPOCH_SEC * np.arange(n_epochs, dtype=float), 'probs': probs30,
            'starts_s': r['starts_s'], 'stops_s': r['stops_s'], 'probs_5s': r['probs'], 'source': r['source'],
            'features': r['features'], 'fc_weight': r['fc_weight'], 'fc_bias': r['fc_bias'], 'used': used,
            'reference': ref_desc, 'eog_reference': eog_ref, 'notes': notes, 'checks': checks,
            'tail_context_chunks': tail_context_chunks}


# ---------------------------------------------------------------------------------------------------------
# Tool 3bis's menus (Section 2): only what tool 2 declares, and what a recording lacking a chosen channel gets
# ---------------------------------------------------------------------------------------------------------
# The context channels each EOG choice needs (tool 2's context_channels roles)
GSSC_EOG_ROLES = {'L − R bipolar': ('eog_left', 'eog_right'), 'L and R separately': ('eog_left', 'eog_right'),
                  'Left only': ('eog_left',), 'Right only': ('eog_right',), 'Horizontal (hEOG)': ('eog_horizontal',),
                  'Vertical (vEOG)': ('eog_vertical',), 'None': ()}
YASA_EOG_ROLES = {'Left': ('eog_left',), 'Right': ('eog_right',), 'Horizontal': ('eog_horizontal',),
                  'Vertical': ('eog_vertical',), 'None': ()}
# The hEOG is the signal of 'L − R bipolar' recorded on one channel. The vEOG is offered, never chosen by default.
GSSC_EOG_PREFERRED = ['L − R bipolar', 'Horizontal (hEOG)', 'Left only', 'Right only', 'L and R separately']
# YASA recommends the left EOG. Without one, the hEOG did better than no EOG (kappa +0.05 and +0.02 on an EDF and a Curry
# night, 2026-11-30, SPEC §3bis): the default when tool 2 declares no EOG of one eye. The vEOG is never the default.
YASA_EOG_PREFERRED = ['Left', 'Right', 'Horizontal']
MENU_NAMES_SHOWN = 10                       # recordings named in a line, then '… (+N)'


def _declared(cfg_entry, role):
    return bool((cfg_entry.get('context_channels') or {}).get(role))


def eog_counts(configs, roles_by_choice):
    """For an EOG menu: {choice: number of recordings whose tool-2 entry declares every EOG the choice needs}.
    configs = {recording: its tool-2 entry}."""
    return {choice: sum(all(_declared(c, r) for r in roles) for c in configs.values())
            for choice, roles in roles_by_choice.items()}


def eeg_counts(configs):
    """{electrode: number of recordings having it} (the scoring electrodes of tool 2's remap, eeg_options), in the
    order the recordings list them."""
    counts = {}
    for c in configs.values():
        for ch in eeg_options(c):
            counts[ch] = counts.get(ch, 0) + 1
    return counts


def menu_options(counts, n_total, always=('None',)):
    """(label, value) of a menu: the choices at least one recording allows, in order, '(n/N)' after one that not every
    recording allows; the choices of `always` in any case."""
    return [(value if n >= n_total else f'{value}  ({n}/{n_total})', value)
            for value, n in counts.items() if n > 0 or value in always]


def menu_default(counts, n_total, previous, preferred, always=('None',)):
    """The value of a menu after a scan: the previous one when every recording allows it, else the first of `preferred`
    that every recording allows, else the choice most recordings allow, else the first of `always`."""
    if previous is not None and counts.get(previous, 0) >= n_total > 0:
        return previous
    for value in preferred:
        if counts.get(value, 0) >= n_total > 0:
            return value
    candidates = {v: n for v, n in counts.items() if v not in always and n > 0}
    return max(candidates, key=candidates.get) if candidates else always[0]


def _named(ids):
    ids = sorted(ids)
    shown = ', '.join(ids[:MENU_NAMES_SHOWN])
    return shown + (f', … (+{len(ids) - MENU_NAMES_SHOWN})' if len(ids) > MENU_NAMES_SHOWN else '')


def missing_channel_lines(configs, models, gssc_eeg=(), gssc_one=False, gssc_eog='None', yasa_eeg=None,
                          yasa_eog='None', yasa_emg=YASA_EMG_DECLARED, file_channels=None):
    """What the recordings lacking a channel chosen in the menus get, with the rules the models already follow
    (score_night_gssc / score_night_yasa): [(model, text)], [] when every recording has them. configs = {recording:
    its tool-2 entry}; file_channels = {recording: channel names of its file} (YASA's chin EMG picked by hand)."""
    lines = []
    electrodes = {f: set(eeg_options(c)) for f, c in configs.items()}
    if 'GSSC' in models:
        for e in gssc_eeg:
            lacking = [f for f in configs if e not in electrodes[f]]
            if lacking:
                what = 'not scored (one-electrode mode: never substituted)' if gssc_one else 'scored without it'
                lines.append(('GSSC', f'electrode {e} absent from {len(lacking)} recording(s) ({_named(lacking)}): {what}.'))
        roles = GSSC_EOG_ROLES.get(gssc_eog, ())
        if roles:
            none = [f for f, c in configs.items() if not any(_declared(c, r) for r in roles)]
            part = [f for f, c in configs.items() if f not in none and not all(_declared(c, r) for r in roles)]
            if part:
                lines.append(('GSSC', f'EOG {gssc_eog}: one side not declared in tool 2 for {len(part)} recording(s) '
                                      f'({_named(part)}): scored with the EOG declared.'))
            if none:
                lines.append(('GSSC', f'EOG {gssc_eog}: not declared in tool 2 for {len(none)} recording(s) '
                                      f'({_named(none)}): scored on EEG only.'))
    if 'YASA' in models:
        if yasa_eeg:
            lacking = [f for f in configs if yasa_eeg not in electrodes[f]]
            if lacking:
                lines.append(('YASA', f'electrode {yasa_eeg} absent from {len(lacking)} recording(s) ({_named(lacking)}): '
                                      'not scored (never substituted).'))
        roles = YASA_EOG_ROLES.get(yasa_eog, ())
        lacking = [f for f, c in configs.items() if roles and not all(_declared(c, r) for r in roles)]
        if lacking:
            lines.append(('YASA', f'{yasa_eog.lower()} EOG not declared in tool 2 for {len(lacking)} recording(s) '
                                  f'({_named(lacking)}): scored without EOG.'))
        if yasa_emg == YASA_EMG_DECLARED:
            lacking = [f for f, c in configs.items() if not _declared(c, 'emg')]
            if lacking:
                lines.append(('YASA', f'no chin EMG declared in tool 2 for {len(lacking)} recording(s) ({_named(lacking)}): '
                                      'scored without EMG.'))
        elif yasa_emg not in (None, 'None') and file_channels is not None:
            lacking = [f for f in configs if yasa_emg not in set(file_channels.get(f, ()))]
            if lacking:
                lines.append(('YASA', f'channel {yasa_emg} absent from {len(lacking)} recording(s) ({_named(lacking)}): '
                                      'scored without EMG.'))
    return lines


def sleepfm_channels_text(cfg_entry, file_channels=()):
    """The channels SleepFM will read for a recording (score_night_sleepfm's choice, without reading the signal): its
    AASM electrodes present, both EOG, chin EMG and ECG from tool 2, the respiratory channels found by name among
    `file_channels` (the names of the file)."""
    import sleepfm_lib as SFM
    ctx = cfg_entry.get('context_channels') or {}
    options = eeg_options(cfg_entry)
    electrodes = [e for e in AASM_EEG if e in options] or options[:len(SLEEPFM_FALLBACK_BAS)]
    lower = {n.strip().lower(): n for n in file_channels}
    resp, used = [], set()
    for role, aliases in SFM.RESP_ALIASES.items():
        ch = next((lower[a.strip().lower()] for a in aliases
                   if a.strip().lower() in lower and lower[a.strip().lower()] not in used), None)
        if ch is not None:
            resp.append(f'{role} = {ch}')
            used.add(ch)
    eog = [ctx.get(role) for role, _ in sleepfm_eog_roles(ctx).values() if ctx.get(role)]
    return (f'EEG {", ".join(electrodes) or "none"}; EOG {", ".join(eog) or "none"}; chin EMG {ctx.get("emg") or "none"}; '
            f'ECG {ctx.get("ecg") or "none"}; respiration {", ".join(resp) or "none found by name"}')


# ---------------------------------------------------------------------------------------------------------
# Skip check (tool 3bis Section 3): a night already scored, but with other settings than this run's
# ---------------------------------------------------------------------------------------------------------
def stored_reference_choice(params):
    """The EEG-reference choice (REFERENCE_OPTIONS) a stored scoring was made with, from its
    _scoring_params.json. A contralateral run that fell back to tool 2's reference (mastoid missing) says so in
    its notes; a file without `eeg_reference` predates the choice (tool 2's reference was the only one)."""
    text = params.get('eeg_reference')
    if text is None:
        return REFERENCE_DECLARED
    fell_back = any('no contralateral mastoid' in str(n) for n in params.get('notes') or [])
    return REFERENCE_CONTRALATERAL if text.startswith('contralateral') or fell_back else REFERENCE_DECLARED


# The context channels each model receives (tool 2's roles): the part of tool 2's context_gain that changes its input
MODEL_CONTEXT_ROLES = {'GSSC': ('eog_left', 'eog_right', 'eog_horizontal', 'eog_vertical'),
                       'YASA': ('eog_left', 'eog_right', 'eog_horizontal', 'eog_vertical', 'emg'),
                       'SleepFM': ('eog_left', 'eog_right', 'eog_horizontal', 'emg', 'ecg')}


def model_context_gain(algo, cfg_entry):
    """Tool 2's context_gain ({role: divide by}) on the context channels the model `algo` receives."""
    return {role: value for role, value in context_gain(cfg_entry).items() if role in MODEL_CONTEXT_ROLES[algo]}


def context_gain_text(block):
    """A context_gain block in words: 'ecg 100, emg 100', or 'none'."""
    return ', '.join(f'{role} {float(value):g}' for role, value in sorted((block or {}).items())) or 'none'


def stored_scoring_settings(algo, params):
    """The settings a stored scoring was made with ({setting: text}), read from its _scoring_params.json, in
    the words of tool 3bis's run_settings (the same keys and values). A file without `context_gain` was made
    without a correction (it did not exist)."""
    settings = {'reference': stored_reference_choice(params),
                'expert hypnogram': params.get('expert_hypnogram_suffix') or 'none',
                'context channels divided by': context_gain_text(params.get('context_gain'))}
    if algo == 'GSSC':
        settings['mode'] = params.get('scoring_mode')
        settings['EEG'] = ', '.join(sorted(params.get('eeg_used') or [])) or 'none'
        settings['EOG'] = params.get('eog_mode')
    elif algo == 'YASA':
        # eeg_used = the derivation ('C4-M1', 'Cz-(M1+M2)/2'), or the electrode alone with tool 2's reference
        settings['EEG'] = re.sub(r'-(M1|M2|\(M1\+M2\)/2)$', '', params.get('eeg_used') or '')
        settings['EOG'] = params.get('eog_choice')
        settings['chin EMG'] = params.get('emg_choice')
    else:
        tail = params.get('tail_context_min')
        settings['tail context'] = 'whole night' if tail is None else f'{tail} min'
    return settings


def scoring_settings_mismatch(stored, now):
    """The settings of a stored scoring (stored_scoring_settings) that differ from this run's (`now`, same
    keys), as 'EEG C3, C4 → C3; EOG L − R bipolar → None'. '' when none differs."""
    changed = []
    for key, value in now.items():
        before = stored.get(key)
        if key == 'expert hypnogram':           # a file-name suffix: compared like a path
            same = os.path.normcase(str(before)) == os.path.normcase(str(value))
        else:
            same = before == value
        if not same:
            changed.append(f'{key} {before} → {value}')
    return '; '.join(changed)
