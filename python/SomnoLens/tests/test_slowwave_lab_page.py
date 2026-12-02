"""The slow-wave lab page (lab_slowwave_detectors_voila), driven as a user would: nothing drawn at opening, the preview
on demand (wrong settings said instead of crashing, the trace following the slider, a changed setting said until the
next preview), a dataset and a sweep written in a lab folder, two methods run on them, the outputs, a dataset removed.
Synthetic signals only."""
import json

import pandas as pd
import pytest

from nbdriver import NotebookSession

pytestmark = pytest.mark.toolsw

PAGE = 'tools/lab_slowwave_detectors_voila.ipynb'


def test_lab_page(tmp_path):
    lab = tmp_path / 'lab'
    lab.mkdir()
    with NotebookSession(PAGE) as nb:
        assert 'Click Preview' in nb.value('lbl_preview.value')      # nothing drawn while the page opens
        assert nb.value('img_trace.layout.display') == 'none'
        # settings that cannot be simulated: said by the preview
        nb.run("BLOCK_ROWS[0]['minutes'].value = 0.7")
        nb.click('btn_preview')
        assert 'multiple of 0.5' in nb.value('lbl_preview.value')
        nb.run("set_blocks([{'stage': 'N3', 'minutes': 2.0, 'sw_density': 6.0}])")
        nb.click('btn_preview')
        assert 'slow waves' in nb.value('lbl_preview.value') and nb.value('lbl_stale.value') == ''
        assert nb.value('img_trace.layout.display') == '' and nb.value('len(img_summary.value)') > 0
        assert nb.value('lbl_drawing.value') == ''
        # the slider redraws the trace alone
        trace, summary = nb.value('hash(img_trace.value)'), nb.value('hash(img_summary.value)')
        nb.set('sl_preview_start', 60)
        assert nb.value('hash(img_trace.value)') != trace and nb.value('hash(img_summary.value)') == summary
        # a setting changed after the preview is said, and no longer once it is back
        nb.set('P["sw_ptp_uV"]', 80.0)
        assert 'Settings changed since the preview' in nb.value('lbl_stale.value')
        nb.set('P["sw_ptp_uV"]', 123.0)
        assert nb.value('lbl_stale.value') == ''
        nb.click('btn_add')
        assert 'pick the lab folder first' in nb.value('lbl_add.value')

        nb.pick('fc_lab', lab)
        nb.set('txt_name', 'young')
        nb.click('btn_add')
        assert 'young added' in nb.value('lbl_add.value')
        nb.click('btn_add')
        assert 'already in the lab folder' in nb.value('lbl_add.value')
        nb.set('txt_sweep', '60, 140')
        nb.click('btn_sweep')
        assert set(nb.value('list(sel_datasets.value)')) == {'young', 'young_sw_ptp_uV_60', 'young_sw_ptp_uV_140'}

        nb.click('btn_untick_all')
        nb.set('METHOD_BOXES["carrier2011"]', True)
        nb.set('METHOD_BOXES["muehlroth2019"]', True)
        nb.set('txt_run', 'first')
        nb.click('btn_run')
        assert 'Done, 3 dataset(s) x 2 method(s), 0 failed' in nb.value('lbl_run.value')
        nb.click('btn_run')
        assert 'choose another run name' in nb.value('lbl_run.value')

        nb.set('sel_datasets', ('young_sw_ptp_uV_60',))
        nb.click('btn_remove')
        nb.click('btn_remove_yes')
        assert nb.value('[o[1] for o in sel_datasets.options]') == ['young', 'young_sw_ptp_uV_140']

    assert not (lab / 'young_sw_ptp_uV_60.json').exists() and not (lab / 'young_sw_ptp_uV_60.edf').exists()
    meta = json.loads((lab / 'young_sw_ptp_uV_140.json').read_text(encoding='utf-8'))
    assert meta['sweep'] == {'parameter': 'sw_ptp_uV', 'value': 140.0} and meta['params']['sw_ptp_uV'] == 140.0
    run = lab / 'results' / 'first'
    metrics = pd.read_csv(run / 'metrics.tsv', sep='\t')
    assert set(metrics['method']) == {'carrier2011', 'muehlroth2019'}
    assert set(metrics['dataset']) == {'young', 'young_sw_ptp_uV_60', 'young_sw_ptp_uV_140'}
    assert len(list((run / 'detections').glob('*.tsv'))) == 6
    report = (run / 'report.html').read_text(encoding='utf-8')
    assert 'Metrics on F3' in report and 'recall on F3 against sw_ptp_uV' in report
    assert json.loads((run / 'settings.json').read_text(encoding='utf-8'))['methods'] == ['carrier2011', 'muehlroth2019']
