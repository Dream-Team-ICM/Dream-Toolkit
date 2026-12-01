"""Horizontal and vertical bipolar EOG (tools/plan_context_eog.md): two context roles of tool 2, `eog_horizontal` and
`eog_vertical` (one bipolar channel per pair of electrodes, shown as hEOG / vEOG), read as recorded by every tool that
reads the context channels. On the three formats: a bipolar EOG is not a Curry matter."""
import json
import re
import sys
from pathlib import Path

import edfio
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import autoscoring_lib as A          # noqa: E402
import brainvision_lib as BV         # noqa: E402
import edf_io_lib as EIO             # noqa: E402
import recording_lib as RL           # noqa: E402
from brainvision_files import write_brainvision   # noqa: E402
from curry_files import write_curry               # noqa: E402
from nbdriver import NotebookSession              # noqa: E402

T2 = 'tools/2_select&remap_channels_edf_voila.ipynb'
SFREQ = 250
EEG = ['C3', 'C4', 'M1', 'M2']
OTHERS = ['hEOG', 'vEOG', 'EMG', 'ECG']
NAMES = EEG + OTHERS
CONTEXT = {'eog_horizontal': 'hEOG', 'eog_vertical': 'vEOG', 'emg': 'EMG', 'ecg': 'ECG'}


def signals_uv(duration_s=120, seed=0):
    """Noise of 20 uV on every channel, slow eye movements on the hEOG, a larger noise on the vEOG."""
    rng = np.random.default_rng(seed)
    n = duration_s * SFREQ
    uv = rng.normal(0, 20, (len(NAMES), n))
    uv[NAMES.index('hEOG')] += 80 * np.sin(2 * np.pi * 0.3 * np.arange(n) / SFREQ)
    uv[NAMES.index('vEOG')] *= 3
    return uv


def write(fmt, folder, uv, name='p01'):
    """The recording in `fmt` (edf, brainvision, curry): the EEG group, then the bipolar EOG, the chin EMG, the ECG."""
    if fmt == 'edf':
        signals = [edfio.EdfSignal(x, sampling_frequency=SFREQ, label=ch, physical_dimension='uV',
                                   physical_range=(-500, 500)) for ch, x in zip(NAMES, uv)]
        path = Path(folder) / f'{name}.edf'
        edfio.Edf(signals, data_record_duration=1).write(str(path))
        return path
    if fmt == 'brainvision':
        return write_brainvision(folder, name, uv / 0.1, NAMES, sfreq=SFREQ, resolutions=[0.1] * len(NAMES))
    return write_curry(folder, name, uv, EEG, OTHERS, sfreq=SFREQ)


def entry(gain=None):
    """Tool 2's entry: the EEG under their own names, the bipolar EOG, chin EMG and ECG as context channels."""
    cfg = {'remap': {ch: ch for ch in EEG}, 'ref_channels': ['M1', 'M2'], 'context_channels': dict(CONTEXT)}
    if gain:
        cfg['context_gain'] = dict(gain)
    return cfg


@pytest.mark.quick
@pytest.mark.tool2
@pytest.mark.tool0
def test_bipolar_eog_are_found_by_name_and_never_taken_for_one_eye():
    # they used to fill EOG left / right in file order (vEOG - hEOG for GSSC's L - R)
    df = pd.DataFrame({'channel': ['C4', 'ECG', 'vEOG', 'hEOG', 'EMG'],
                       'transducer_type': ['EEG', 'ECG', 'EOG', 'EOG', 'EMG']})
    assert EIO.detect_context_channels(df) == {'eog_left': None, 'eog_right': None, 'eog_horizontal': 'hEOG',
                                               'eog_vertical': 'vEOG', 'emg': 'EMG', 'ecg': 'ECG'}
    # both kinds, and the names of a Neuroscan amplifier's bipolar inputs (no transducer type: names only)
    df = pd.DataFrame({'channel': ['LOC', 'ROC', 'HEO', 'VEO']})
    assert EIO.detect_context_channels(df) == {'eog_left': 'LOC', 'eog_right': 'ROC', 'eog_horizontal': 'HEO',
                                               'eog_vertical': 'VEO', 'emg': None, 'ecg': None}
    # HEO / VEO are EOG for every tool (tool 1's inspection, the readers' types, never an EEG electrode in tool 3bis)
    assert EIO.detect_channel_types(['HEO', 'VEO', 'H-EOG', 'C3'], [''] * 4) == {
        'HEO': 'EOG', 'VEO': 'EOG', 'H-EOG': 'EOG', 'C3': 'EEG'}
    assert RL.EOG_NAME_RE.search('VEO') and re.search(BV.EOG_NAME_RE, 'HEO', re.IGNORECASE)
    # one electrode of a pair is not a bipolar channel: declared by hand
    assert not re.search(EIO.HEOG_NAME_RE, 'HEOL', re.IGNORECASE)


@pytest.mark.quick
@pytest.mark.tool3bis
@pytest.mark.tool7
@pytest.mark.tool0
@pytest.mark.tool8
@pytest.mark.parametrize('fmt', ['edf', 'brainvision', 'curry'])
def test_bipolar_eog_are_read_as_recorded_in_every_format(tmp_path, fmt):
    uv = signals_uv()
    path = write(fmt, tmp_path, uv)
    n = uv.shape[1]
    cfg = entry(gain={'eog_horizontal': 10})
    heog, veog = uv[NAMES.index('hEOG')], uv[NAMES.index('vEOG')]
    # tool 3bis, GSSC: the one channel, divided by tool 2's factor, never referenced
    data, labels, notes, eog_ref = A.load_eog(path, cfg, SFREQ, n, 'Horizontal (hEOG)')
    assert labels == ['hEOG'] and eog_ref == '' and 'hEOG (hEOG) divided by 10 (tool 2)' in notes
    np.testing.assert_allclose(data[0] * 1e6, heog / 10, atol=0.01)
    data, labels, _, _ = A.load_eog(path, cfg, SFREQ, n, 'Vertical (vEOG)')
    assert labels == ['vEOG']
    np.testing.assert_allclose(data[0] * 1e6, veog, atol=0.05)
    assert A.load_eog(path, cfg, SFREQ, n, 'L − R bipolar')[2] == [
        'no EOG declared in tool 2 (context channels): scored on EEG only']
    # YASA and SleepFM read the hEOG as recorded (no eog_keys), divided
    _, _, extra, _, _, _, _ = A.read_signals(path, cfg, ['C4'], A.REFERENCE_CONTRALATERAL, {'eog': 'hEOG'})
    np.testing.assert_allclose(extra['eog'] * 1e6, heog / 10, atol=0.01)
    # tool 7's companion, tool 0's explorer, tool 8's traces: labelled hEOG / vEOG, typed EOG
    ctx = EIO.read_context_raw(path, cfg['context_channels'], SFREQ, cfg)
    assert ctx.ch_names == ['hEOG', 'vEOG', 'EMG', 'ECG']
    assert ctx.get_channel_types() == ['eog', 'eog', 'emg', 'ecg']
    # the channel checks take them like any EOG
    assert A.eog_used(cfg, 'Horizontal (hEOG)') == {'hEOG': 'hEOG'} and A.eog_used(cfg, 'Vertical') == {'vEOG': 'vEOG'}
    A.channel_checks(path, cfg, {}, A.eog_used(cfg, 'Horizontal (hEOG)'))


@pytest.mark.quick
@pytest.mark.tool3bis
def test_tool_3bis_gives_the_heog_when_no_left_right_pair_is_declared():
    only_bipolar = {'p': entry()}
    gssc = A.eog_counts(only_bipolar, A.GSSC_EOG_ROLES)
    assert [v for _, v in A.menu_options(gssc, 1)] == ['Horizontal (hEOG)', 'Vertical (vEOG)', 'None']
    assert A.menu_default(gssc, 1, 'L − R bipolar', A.GSSC_EOG_PREFERRED) == 'Horizontal (hEOG)'
    yasa = A.eog_counts(only_bipolar, A.YASA_EOG_ROLES)
    assert [v for _, v in A.menu_options(yasa, 1)] == ['Horizontal', 'Vertical', 'None']
    assert A.menu_default(yasa, 1, 'Left', A.YASA_EOG_PREFERRED) == 'Horizontal'
    # a left + right pair keeps the former defaults, even beside a vEOG
    both = {'p': {'context_channels': {'eog_left': 'E1', 'eog_right': 'E2', 'eog_vertical': 'VEO'}}}
    assert A.menu_default(A.eog_counts(both, A.GSSC_EOG_ROLES), 1, 'L − R bipolar', A.GSSC_EOG_PREFERRED) == 'L − R bipolar'
    assert A.menu_default(A.eog_counts(both, A.YASA_EOG_ROLES), 1, 'Left', A.YASA_EOG_PREFERRED) == 'Left'
    # SleepFM: both eyes when declared, else the hEOG as EOG1, never the vEOG
    assert A.sleepfm_eog_roles({'eog_left': 'E1'}) == {'EOG1': ('eog_left', 'EOG-L'), 'EOG2': ('eog_right', 'EOG-R')}
    assert A.sleepfm_eog_roles(CONTEXT) == {'EOG1': ('eog_horizontal', 'hEOG')}
    assert 'EOG hEOG;' in A.sleepfm_channels_text(entry())
    gains = entry(gain={'eog_horizontal': 3, 'eog_vertical': 2})
    assert A.model_context_gain('SleepFM', gains) == {'eog_horizontal': 3.0}
    assert A.model_context_gain('GSSC', gains) == {'eog_horizontal': 3.0, 'eog_vertical': 2.0}


@pytest.mark.tool2
@pytest.mark.parametrize('fmt', ['curry'])
def test_tool2_declares_the_bipolar_eog(tmp_path, fmt):
    write(fmt, tmp_path, signals_uv())
    with NotebookSession(T2) as nb:
        nb.pick('chooser', tmp_path)
        nb.click('run_button')
        for button in ('Save context selection', 'Save selection', 'Save remapping', 'Save re-reference', 'Preview & Save'):
            nb.click_labelled(button)
        saved = json.loads(Path(nb.value('STATE.json_path')).read_text(encoding='utf-8'))
    assert saved['p01']['context_channels'] == CONTEXT
