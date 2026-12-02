"""The slow-wave lab page (lab_slowwave_detectors_voila), driven as a user would: the night in cycles (Add a cycle following
a typical night, Remove), nothing drawn at opening, the preview on demand (wrong settings said instead of crashing, the
trace following the slider and the window menu, a changed setting said until the next preview), a dataset and a sweep
written in a lab folder (the sweep menu naming the settings of the shape table in full), two methods run on them, the
outputs, a dataset removed. Synthetic signals only."""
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
        # the Younger adult night: one cycle of 45 min
        assert nb.value('len(CYCLE_ROWS)') == 1 and '45 min in 1 cycle' in nb.value('lbl_night.value')
        # Add a cycle: the minutes of the next cycle of a typical night, the slow waves per minute of the last one
        nb.click('btn_add_cycle')
        assert nb.value('get_cycles()[1]') == {s: {'minutes': m, 'sw_density': d, 'amp_scale': 1.0} for s, m, d in
                                               [('W', 1.0, 0.0), ('N1', 1.5, 0.0), ('N2', 22.5, 2.1), ('N3', 10.0, 5.8),
                                                ('R', 10.0, 0.0)]}
        assert '90 min in 2 cycles' in nb.value('lbl_night.value')
        nb.click("CYCLE_ROWS[1]['remove']")
        assert nb.value('len(CYCLE_ROWS)') == 1 and nb.value("CYCLE_ROWS[0]['remove'].disabled")
        # settings that cannot be simulated: said under the cycles, then by the preview
        nb.run("CYCLE_ROWS[0]['fields'][('N2', 'minutes')].value = 0.7")
        assert 'cycle 1, N2: 0.7 min is not a multiple of 0.5' in nb.value('lbl_night.value')
        nb.click('btn_preview')
        assert 'multiple of 0.5' in nb.value('lbl_preview.value')
        nb.run("set_blocks([{'stage': 'N3', 'minutes': 2.0, 'sw_density': 6.0}])")
        nb.click('btn_preview')
        assert 'slow waves' in nb.value('lbl_preview.value') and nb.value('lbl_stale.value') == ''
        assert '2 min (1 cycle: N3 2)' in nb.value('lbl_preview.value')
        assert nb.value('img_trace.layout.display') == '' and nb.value('len(img_summary.value)') > 0
        assert nb.value('lbl_drawing.value') == ''
        # the slider redraws the trace alone, the window menu too and fits the slider to the window
        trace, summary = nb.value('hash(img_trace.value)'), nb.value('hash(img_summary.value)')
        nb.set('sl_preview_start', 60)
        assert nb.value('hash(img_trace.value)') != trace and nb.value('hash(img_summary.value)') == summary
        trace = nb.value('hash(img_trace.value)')
        nb.set('dd_window', 60)
        assert nb.value('hash(img_trace.value)') != trace and nb.value('hash(img_summary.value)') == summary
        assert nb.value('[sl_preview_start.step, sl_preview_start.max, sl_preview_start.value]') == [20, 60, 60]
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
        sweep_menu = dict(nb.value('[[label, key] for label, key in dd_sweep.options]'))
        assert sweep_menu['PTP on F3 (µV)'] == 'sw_ptp_uV'
        assert sweep_menu['PTP on F3, SD between waves (µV)'] == 'sw_ptp_sd_uV'
        assert sweep_menu['Trough position, SD between waves'] == 'sw_trough_pos_sd'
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
