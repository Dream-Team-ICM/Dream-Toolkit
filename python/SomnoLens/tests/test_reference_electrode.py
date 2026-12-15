"""The reference electrode of tool 2 (2026-12-15, tools/plan_reference_electrode.md), on the pages.

Tool 7  - a reference declared in tool 2 that is unticked cannot be applied: the Scan, the editor and the summary say so,
          the participant fails at Run (it used to be processed without any re-reference, silently). The button
          Re-tick tool 6's flagged channels ticks the channels unticked from tool 6's flags again, the reference warned about.
Tool 6  - the reference is named as such in the participant report, the log and the dataset overview.
Tool 8bis - the epoch threshold said in channels.

The chain's clipping participant declares here its clipped Fp1 (flagged by tool 6) as its reference: no signal is changed,
only tool 2's configuration of a copy of the chain. The library rules are in test_preprocessing_lib.py, test_quality_lib.py
and test_autoreject_settings.py.
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import minidb
import pipeline
from nbdriver import NotebookSession


@pytest.fixture
def data_copy(chain, tmp_path):
    dst = tmp_path / 'data'
    shutil.copytree(chain['data'], dst)
    return dst


def ids(chain):
    return minidb.PARTICIPANTS[chain['dataset']]


def declare_reference(data, fid, channels):
    """Tool 2's reference of `fid` set to `channels` in the copy's channel configuration."""
    cfg_path = Path(data) / 'config_param' / 'remap_reref_persubject.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    cfg[fid]['ref_channels'] = channels
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')


@pytest.mark.tool7
def test_tool7_a_reference_unticked_fails_and_the_button_ticks_tool6_flags_again(chain, data_copy):
    p = ids(chain)
    fid = p[0]                                                       # clipping: tool 6 flags Fp1
    declare_reference(data_copy, fid, ['Fp1'])

    def check_page(nb):
        scan = nb.value('load_info.value')
        assert 'Reference declared in tool 2 cannot be applied' in scan and f'{fid} (Fp1 unticked)' in scan
        nb.set('dd_edit', fid)
        note = nb.value('lbl_flag_reason.value')
        assert 'the reference of every EEG channel, tool 2' in note
        assert 'Fp1 unticked: the reference declared in tool 2 cannot be applied' in note
        assert '(the reference: fails)' in nb.value('html_edits.value')

        # The button: tool 6's flags ticked again for every participant, the reference warned about, a channel unticked
        # by hand left as it is
        nb.run(f"participant_channels[{p[3]!r}]['O1'] = False")
        nb.click('btn_retick_tool6')
        message = nb.value('lbl_retick.value')
        assert f'{fid} (Fp1)' in message and f'{p[1]} (C3)' in message
        assert 'References ticked again' in message.split('<br>')[1] and f'{fid} (Fp1)' in message.split('<br>')[1]
        assert 'Already processed in this run' in message                # the chain processed them
        assert nb.value(f"participant_channels[{fid!r}]['Fp1']") is True
        assert nb.value(f"participant_channels[{p[1]!r}]['C3']") is True
        assert nb.value(f"participant_channels[{p[3]!r}]['O1']") is False
        assert 'cannot be applied' not in nb.value('lbl_flag_reason.value')     # the red line is gone
        nb.click('btn_retick_tool6')
        assert 'No channel is unticked' in nb.value('lbl_retick.value')

        nb.run(f"participant_channels[{fid!r}]['Fp1'] = False")         # unticked again: the Run fails it

    text = pipeline.run_tool7(data_copy, subset=[fid], skip=False, before_run=check_page)
    assert f'[{fid}] ❌ The reference declared in tool 2 (Fp1) cannot be applied: Fp1 unticked.' in text, text[-3000:]
    failed = pd.read_csv(data_copy / 'reports_preproc' / 'preprocessing_failed.tsv', sep='\t', dtype={'file_id': str})
    assert failed.set_index('file_id').loc[fid, 'reason'] == 'reference: Fp1 unticked'


@pytest.mark.tool6
def test_tool6_points_at_the_reference(chain, data_copy):
    fid = ids(chain)[0]
    declare_reference(data_copy, fid, ['Fp1'])
    text = pipeline.run_tool6(data_copy, subset=[fid], skip=False)
    assert 'Fp1 is the reference declared in tool 2 and is flagged' in text, text[-3000:]     # the log
    reports = data_copy / 'reports_quality_overview'
    report = next(reports.rglob(f'{fid}_quality_overview.html')).read_text(encoding='utf-8')
    assert 'the reference of every EEG channel, tool 2' in report
    assert 'is the reference declared in tool 2 and is flagged' in report
    overview = (reports / 'dataset_overview.html').read_text(encoding='utf-8')
    assert 'Reference electrode of tool 2 flagged (1)' in overview and f'<b>{fid}</b> Fp1' in overview


@pytest.mark.tool8bis
def test_tool8bis_says_its_epoch_threshold_in_channels(chain):
    # The chain's tool 7: 2 good channels for the clipping and dead-channel participants, 3 for the others
    with NotebookSession(pipeline.T8BIS) as nb:
        assert nb.value('html_ep_channels.value') == ''                 # nothing before the Scan
        nb.pick('fc_raw', chain['data'] / 'derivatives' / 'preproc_epo')
        nb.pick('fc_reports', chain['data'] / 'reports_preproc')
        nb.click('btn_scan')
        assert 'flagged: 1 of 2, 1 of 3.' in nb.value('html_ep_channels.value')
        nb.set('ft_ep_pct', 40.0)
        assert 'flagged: 1 of 2, 2 of 3.' in nb.value('html_ep_channels.value')
