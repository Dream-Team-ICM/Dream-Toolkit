"""The names the toolkit takes for EEG electrodes when a recording declares no transducer type (an EDF written by MNE, the
open ANPHY database, asked on 2026-12-10): tool 2's scan rule (edf_io_lib.EEG_LABEL_RE, anchored on the whole name) and
the word list of the channel types (edf_io_lib.KNOWN_EEG_CHANNEL_RE, tools 0 and 1). Both take the extended rows of
high-density caps (TP10, F11, Nz...), tool 2 also a reference suffix ('-Ref', a bare '-'), which its renaming strips."""
import json
import re
import sys
from pathlib import Path

import edfio
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import edf_io_lib as EIO             # noqa: E402
from nbdriver import NotebookSession  # noqa: E402

T2 = 'tools/2_select&remap_channels_edf_voila.ipynb'
TOOL1 = ['tools/1_inspect_edf_voila.ipynb', 'tools/1_inspect_edf_perdataset.py', 'tools/1_inspect_edf_perparticipant.py']
EXTENDED = ['AF9', 'AF10', 'F9', 'F10', 'F11', 'F12', 'FT9', 'FT10', 'FT11', 'FT12', 'T9', 'T10', 'TP9', 'TP10', 'TP11',
            'TP12', 'P9', 'P10', 'P11', 'P12', 'PO9', 'PO10', 'O9', 'O10', 'I1', 'I2', 'Iz', 'Nz']
# the names of the test recordings that declare no transducer type: none of them is an EEG electrode
NOT_EEG = ['Thermistance', 'Flow', 'Resp Imp', 'Thoracic', 'Abdominal', 'Pression', 'Flux', 'Light', 'Position', 'Mic',
           'SpO2', 'Pulse', 'Pleth', 'R Press Mask', 'R Debit', 'P Fuite', 'W Vol Courant', 'RCC1', 'RCC2', 'TcPCO2', 'PTT',
           'Derived HR', 'DHR', 'Sum', 'EDF Annotations', 'Chin', 'ECG1', 'ChEMG1', 'RLEG-', 'SO1', 'SO2-Ref', 'ZY1']
# what the notebook's former rule accepted (one digit or z, nothing around the name)
FORMER = (r'(?i)^\s*(?:Fp[12z]|AF[0-9]|AFz|F[0-9]|Fz|FT[0-9]|FC[0-9]|FCz|T[0-9]|C[0-9]|Cz|CP[0-9]|CPz|TP[0-9]|P[0-9]|Pz|'
          r'PO[0-9]|POz|O[12z]|Oz|M[12]|A[12]|LOC|ROC|E[12]|EOG[_\s]?[LRlr]?)\s*$')


def is_eeg_label(name):
    return re.search(EIO.EEG_LABEL_RE, name) is not None


@pytest.mark.quick
@pytest.mark.tool2
def test_tool_2_takes_the_10_05_names_with_a_reference_suffix():
    for name in ['Fp1-Ref', 'FZ-Ref', 'F4-', 'C1-', 'F6-Ref', 'TP10', 'TP10-Ref', 'F11', 'Nz', 'Iz', 'EEG Fpz', 'C3-M2',
                 'C3-A2', 'eeg_c4', ' O2 ', 'POZ-REF', 'E1-M2', 'LOC', 'M1'] + EXTENDED:
        assert is_eeg_label(name), name
    for name in NOT_EEG + ['EEG Pz-Oz', 'EOG1', 'Fp1-Cz']:        # a derivation between two electrodes is not a label
        assert not is_eeg_label(name), name
    # every name the former rule took still passes
    for family in ['Fp', 'AF', 'F', 'FT', 'FC', 'T', 'C', 'CP', 'TP', 'P', 'PO', 'O', 'M', 'A', 'E']:
        for end in list('0123456789z'):
            name = family + end
            if re.search(FORMER, name):
                assert is_eeg_label(name) and is_eeg_label(name.upper()), name


@pytest.mark.quick
@pytest.mark.tool0
@pytest.mark.tool1
def test_the_channel_types_know_the_extended_rows():
    names = EXTENDED + ['Fp1-Ref', 'F4-', 'SO1', 'ZY1', 'ECG1', 'EOG1', 'ChEMG1']
    types = EIO.detect_channel_types(names, [''] * len(names))
    assert all(types[n] == 'EEG' for n in EXTENDED + ['Fp1-Ref', 'F4-']), types
    assert [types[n] for n in ('SO1', 'ZY1', 'ECG1', 'EOG1', 'ChEMG1')] == ['other', 'other', 'ECG', 'EOG', 'EMG']
    # tool 1 keeps its own list, in three copies: the same, with the same extended rows
    copies = set()
    for tool in TOOL1:
        text = (ROOT / tool).read_text(encoding='utf-8')
        if tool.endswith('.ipynb'):
            text = '\n'.join(''.join(c['source']) for c in json.loads(text)['cells'] if c['cell_type'] == 'code')
        found = re.findall(r"COMMON_EEG_label = r'([^']*)'", text)
        assert len(found) == 1, tool
        copies.add(found[0])
    assert len(copies) == 1, 'the three copies of tool 1 differ'
    tool1 = copies.pop()
    assert all(re.search(tool1, n, re.IGNORECASE) for n in EXTENDED + ['Fp1-Ref'])
    assert not any(re.search(tool1, n, re.IGNORECASE) for n in ['SO1', 'ZY1', 'SpO2', 'PTT'])


@pytest.mark.tool2
def test_tool2_keeps_the_anphy_like_names_and_renames_them(tmp_path):
    """An EDF with no transducer type, named like ANPHY: the scan keeps the EEG electrodes (a '-Ref' suffix, a bare '-',
    TP10, F11), leaves the face's SO1 and the ECG / chin EMG out of the EEG selection, and the renaming strips the
    suffixes."""
    names = ['Fp1-Ref', 'FZ-Ref', 'F4-', 'C3', 'TP9', 'TP10', 'F11', 'SO1', 'EOG1', 'ECG1', 'ChEMG1']
    rng = np.random.default_rng(0)
    signals = [edfio.EdfSignal(rng.normal(0, 20, 250 * 120), sampling_frequency=250, label=ch, physical_dimension='uV',
                               physical_range=(-500, 500)) for ch in names]
    edfio.Edf(signals, data_record_duration=1).write(str(tmp_path / 'ep01.edf'))
    with NotebookSession(T2) as nb:
        nb.pick('chooser', tmp_path)
        nb.click('run_button')
        configs = nb.value('[list(k) for k in STATE.ch_config_dict]')
        for button in ('Save context selection', 'Save selection', 'Save remapping', 'Save re-reference', 'Preview & Save'):
            nb.click_labelled(button)
        saved = json.loads(Path(nb.value('STATE.json_path')).read_text(encoding='utf-8'))
    assert len(configs) == 1
    assert {'Fp1-Ref', 'FZ-Ref', 'F4-', 'C3', 'TP9', 'TP10', 'F11', 'EOG1'} <= set(configs[0]), configs
    assert not {'SO1', 'ECG1', 'ChEMG1'} & set(configs[0]), configs
    remap = saved['ep01']['remap']
    assert {remap[k] for k in ('Fp1-Ref', 'FZ-Ref', 'F4-', 'TP10', 'F11')} == {'Fp1', 'Fz', 'F4', 'TP10', 'F11'}, remap
