"""The names the toolkit takes for EEG electrodes when a recording declares no transducer type (an EDF written by MNE, the
open ANPHY database, asked on 2026-12-10): tool 2's scan rule (edf_io_lib.EEG_LABEL_RE, anchored on the whole name) and
the word list of the channel types (edf_io_lib.KNOWN_EEG_CHANNEL_RE, tools 0 and 1). Both take the extended rows of
high-density caps (TP10, F11, Nz...), tool 2 also a reference suffix ('-Ref', a bare '-'), which its renaming strips.
On such a recording, tool 2's context-channel guess and its section 7 (an excerpt of 30 s, a JSON saved earlier)."""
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


def anphy_like_edf(folder):
    """Two minutes of an EDF with no transducer type, named like ANPHY: EOG2 before EOG1 and ECG2 before ECG1, as in 28 of
    its 29 recordings."""
    names = ['Fp1-Ref', 'FZ-Ref', 'F4-', 'C3', 'TP9', 'TP10', 'F11', 'SO1', 'ChEMG1', 'ChEMG2', 'EOG2', 'EOG1', 'ECG2',
             'ECG1']
    rng = np.random.default_rng(0)
    signals = [edfio.EdfSignal(rng.normal(0, 20, 250 * 120), sampling_frequency=250, label=ch, physical_dimension='uV',
                               physical_range=(-500, 500)) for ch in names]
    edfio.Edf(signals, data_record_duration=1).write(str(Path(folder) / 'ep01.edf'))


SAVE_BUTTONS = ('Save context selection', 'Save selection', 'Save remapping', 'Save re-reference', 'Preview & Save')


@pytest.mark.tool2
def test_tool2_keeps_the_anphy_like_names_and_renames_them(tmp_path):
    """An EDF with no transducer type, named like ANPHY: the scan keeps the EEG electrodes (a '-Ref' suffix, a bare '-',
    TP10, F11), leaves the face's SO1 and the ECG / chin EMG out of the EEG selection, and the renaming strips the
    suffixes."""
    anphy_like_edf(tmp_path)
    with NotebookSession(T2) as nb:
        nb.pick('chooser', tmp_path)
        nb.click('run_button')
        configs = nb.value('[list(k) for k in STATE.ch_config_dict]')
        for button in SAVE_BUTTONS:
            nb.click_labelled(button)
        saved = json.loads(Path(nb.value('STATE.json_path')).read_text(encoding='utf-8'))
    assert len(configs) == 1
    assert {'Fp1-Ref', 'FZ-Ref', 'F4-', 'C3', 'TP9', 'TP10', 'F11', 'EOG1', 'EOG2'} <= set(configs[0]), configs
    assert not {'SO1', 'ECG1', 'ECG2', 'ChEMG1', 'ChEMG2'} & set(configs[0]), configs
    remap = saved['ep01']['remap']
    assert {remap[k] for k in ('Fp1-Ref', 'FZ-Ref', 'F4-', 'TP10', 'F11')} == {'Fp1', 'Fz', 'F4', 'TP10', 'F11'}, remap


@pytest.mark.tool2
def test_tool2_context_guess_and_json_test_on_an_excerpt(tmp_path):
    """ANPHY (2026-12-10): EOG2 before EOG1 in the file gave EOG Left = EOG2 (and ECG = ECG2): the side is now read in the
    name, the rest in alphabetical order. Section 7 read each night whole (about 18 GB for an ANPHY recording): it opens
    the recording without its signal and loads its first 30 s, enough for the re-reference."""
    anphy_like_edf(tmp_path)
    with NotebookSession(T2) as nb:
        nb.pick('chooser', tmp_path)
        nb.click('run_button')
        menus = nb.value("{w.description: w.value for w in list(widgets.Widget.widgets.values()) "
                         "if isinstance(w, widgets.Dropdown) and w.description in ('EOG Left', 'EOG Right', 'EMG', 'ECG')}")
        for button in SAVE_BUTTONS:
            nb.click_labelled(button)
        # every read of section 7, with what it asked for
        nb.run('_reads = []\n'
               '_read_raw = RL.read_raw\n'
               'def _spy(*args, **kwargs):\n'
               '    raw = _read_raw(*args, **kwargs)\n'
               '    _reads.append((kwargs.get("preload"), raw))\n'
               '    return raw\n'
               'RL.read_raw = _spy')
        nb.click('STATE.ui["run_testjson"]')
        text = nb.widget_text()
        reads = nb.value('[(preload, raw.preload, float(raw.times[-1])) for preload, raw in _reads]')
    assert menus == {'EOG Left': 'EOG1', 'EOG Right': 'EOG2', 'EMG': 'ChEMG1', 'ECG': 'ECG1'}, menus
    assert 'The remapping worked' in text, text[-1500:]
    assert len(reads) == 1, reads
    asked, loaded, last_time = reads[0]
    assert asked is False and loaded is True and 29.9 < last_time <= 30.0, reads     # opened lazily, then 30 s loaded


@pytest.mark.tool2
def test_tool2_tests_a_json_saved_in_an_earlier_session(tmp_path):
    """Asked on 2026-12-10: with every participant already in the channel configuration (Skip ticked), the scan stopped
    before section 7 was built, and its test read the path remembered by section 6. Section 7 is built after every scan
    now and tests the JSON on disk, without sections 2 to 6; a file name with no JSON says to save it first."""
    anphy_like_edf(tmp_path)
    (tmp_path / 'config_param').mkdir()
    remap = {'Fp1-Ref': 'Fp1', 'FZ-Ref': 'Fz', 'F4-': 'F4', 'C3': 'C3', 'TP9': 'TP9', 'TP10': 'TP10'}
    entry = {'remap': remap, 'ref_channels': ['TP9', 'TP10']}
    (tmp_path / 'config_param' / 'channel_config.json').write_text(json.dumps({'ep01': entry}), encoding='utf-8')
    with NotebookSession(T2) as nb:
        nb.pick('chooser', tmp_path)
        nb.click('run_button')
        scan = nb.widget_text()
        nb.click('STATE.ui["run_testjson"]')
        tested = nb.widget_text()
        nb.set('fname_text', 'missing.json')
        nb.click('STATE.ui["run_testjson"]')
        missing = nb.widget_text()
    assert 'No new participant to configure' in scan, scan[-1500:]
    assert 'The remapping worked' in tested, tested[-1500:]
    assert "('C3', 'F4', 'Fp1', 'Fz')" in tested, tested[-1500:]         # renamed, the mastoids gone with the reference
    assert 'No channel configuration saved yet (missing.json' in missing, missing[-800:]
