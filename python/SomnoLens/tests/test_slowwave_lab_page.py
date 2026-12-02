"""The slow-wave lab page (lab_slowwave_detectors_voila), driven as a user would: the night in cycles of free columns (Add a
cycle following a typical night, Add a stage, a column's menu and its ×, Remove cycle), the size of the night and its
memory note, the mean wave drawn beside the shape table, nothing else drawn at opening, the preview on demand (wrong
settings said instead of crashing, the trace following the two sliders, a changed setting said until the next preview),
a dataset and a sweep written in a lab folder (the sweep menu naming the settings of the shape table in full), the
datasets to compare ticked in 5.1 (all at first, the earlier runs said), two methods run on them, the outputs, a dataset
removed. Synthetic signals only."""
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
        # but the mean wave of the shape table, redrawn when a mean changes
        shape = nb.value('hash(img_shape.value)')
        assert nb.value('len(img_shape.value)') > 0
        nb.set('P["sw_ratio"]', 1.0)
        assert nb.value('hash(img_shape.value)') != shape
        nb.set('P["sw_ratio"]', 0.6)
        # the background by stage: its table shown, the single settings of the uniform one hidden and out of the sweeps
        assert nb.value('dd_background.value') == 'by stage'
        assert nb.value('[stage_table.layout.display, box_uniform.layout.display]') == ['', 'none']
        assert 'bg_uV' not in nb.value('[k for _label, k in dd_sweep.options]')
        nb.set("STAGE_FIELDS[('N3', 'bg_exponent')]", 3.0)
        assert nb.value("get_params()['stage_background']['N3']['bg_exponent']") == 3.0
        # a dataset of versions 1-2 (no background key) is loaded as the same in every stage
        nb.run('set_params({})')
        assert nb.value('dd_background.value') == 'uniform'
        assert nb.value('[stage_table.layout.display, box_uniform.layout.display]') == ['none', '']
        assert 'bg_uV' in nb.value('[k for _label, k in dd_sweep.options]')
        nb.set('dd_scenario', 'Older adult')
        nb.set('dd_scenario', 'Younger adult')
        assert nb.value("get_params()['stage_background']['N3']['bg_exponent']") == 2.8
        # the Younger adult night: one cycle of 45 min, its size said
        assert nb.value('len(CYCLE_ROWS)') == 1
        assert '45 min in 1 cycle, 0.03 GB of signal (PSG)' in nb.value('lbl_night.value')
        # Add a cycle: the minutes of the next cycle of a typical night, the slow waves per minute of the last one
        nb.click('btn_add_cycle')
        assert nb.value('get_cycles()[1]') == [{'stage': s, 'minutes': m, 'sw_density': d, 'amp_scale': 1.0}
                                               for s, m, d in [('W', 1.0, 0.0), ('N1', 1.5, 0.0), ('N2', 22.5, 2.1),
                                                               ('N3', 10.0, 5.8), ('R', 10.0, 0.0)]]
        assert '90 min in 2 cycles' in nb.value('lbl_night.value')
        # four cycles on 32 electrodes: 0.71 GB, the memory note
        nb.click('btn_add_cycle')
        nb.click('btn_add_cycle')
        nb.set('dd_montage', '32 electrodes')
        assert '0.71 GB of signal' in nb.value('lbl_night.value') and 'About 3 times' in nb.value('lbl_night.value')
        nb.set('dd_montage', 'PSG')
        assert 'About 3 times' not in nb.value('lbl_night.value')
        for _ in range(3):
            nb.click("CYCLE_ROWS[1]['remove']")
        assert nb.value('len(CYCLE_ROWS)') == 1 and nb.value("CYCLE_ROWS[0]['remove'].disabled")
        # Add a stage: an N2 column of 5 min at the end of the cycle (its slow waves per minute those of the cycle's
        # N2), its menu changes its stage, its × removes it
        nb.click("CYCLE_ROWS[0]['add']")
        assert nb.value('get_cycles()[0][5]') == {'stage': 'N2', 'minutes': 5.0, 'sw_density': 2.1, 'amp_scale': 1.0}
        assert '50 min in 1 cycle' in nb.value('lbl_night.value')
        nb.set("CYCLE_ROWS[0]['columns'][5]['stage']", 'W')
        assert nb.value('[c["stage"] for c in get_cycles()[0]]') == ['W', 'N1', 'N2', 'N3', 'R', 'W']
        nb.click("CYCLE_ROWS[0]['columns'][5]['remove']")
        assert nb.value('len(get_cycles()[0])') == 5 and '45 min in 1 cycle' in nb.value('lbl_night.value')
        # settings that cannot be simulated: said under the cycles, then by the preview
        nb.set("CYCLE_ROWS[0]['columns'][2]['fields']['minutes']", 0.7)
        assert 'cycle 1, column 3 (N2): 0.7 min is not a multiple of 0.5' in nb.value('lbl_night.value')
        nb.click('btn_preview')
        assert 'multiple of 0.5' in nb.value('lbl_preview.value')
        nb.run("set_blocks([{'stage': 'N3', 'minutes': 2.0, 'sw_density': 6.0}])")
        assert nb.value("CYCLE_ROWS[0]['columns'][0]['remove'].disabled")       # the only column of the cycle
        nb.click('btn_preview')
        assert 'slow waves' in nb.value('lbl_preview.value') and nb.value('lbl_stale.value') == ''
        assert '2 min (1 cycle: N3 2)' in nb.value('lbl_preview.value')
        assert nb.value('img_trace.layout.display') == '' and nb.value('len(img_summary.value)') > 0
        assert nb.value('lbl_drawing.value') == ''
        # the slider redraws the trace alone, the window slider too and fits the first one to the window
        trace, summary = nb.value('hash(img_trace.value)'), nb.value('hash(img_summary.value)')
        nb.set('sl_preview_start', 60)
        assert nb.value('hash(img_trace.value)') != trace and nb.value('hash(img_summary.value)') == summary
        trace = nb.value('hash(img_trace.value)')
        nb.set('sl_window', 60)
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
        # section 3 selects for Load / Remove only; 5.1 ticks every dataset written since the lab folder was picked
        assert nb.value('list(sel_datasets.value)') == []
        assert set(nb.value('run_datasets()')) == {'young', 'young_sw_ptp_uV_60', 'young_sw_ptp_uV_140'}
        assert '3 of 3 datasets ticked' in nb.value('lbl_run_datasets.value')

        # section 4: one method per idea and the team's pipelines ticked, the rest unticked in Other methods
        assert set(nb.value('chosen_methods()')) == set(nb.value('SWL.DEFAULT_METHODS'))
        assert nb.value('other_box.titles[0]') == 'Other methods'
        assert nb.value("VALUE_BOXES['massimini2004'][0].layout.display") == 'none'     # unticked: its values hidden
        nb.click('btn_untick_all')
        nb.set('METHOD_BOXES["carrier2011"]', True)
        nb.set('METHOD_BOXES["muehlroth2019"]', True)
        nb.set('txt_run', 'first')
        nb.click('btn_run')
        assert 'Done, 3 dataset(s) x 2 method(s), 0 failed' in nb.value('lbl_run.value')
        nb.click('btn_run')
        assert 'choose another run name' in nb.value('lbl_run.value')
        # 5.1 now says the run that compared each dataset the same way, until the tolerance changes
        assert 'compared in first (carrier2011, muehlroth2019)' in nb.value('box_run_datasets.children[2].value')
        assert 'already compared' in nb.value('lbl_run_datasets.value')
        nb.set('txt_tolerance', 200)
        assert 'already compared' not in nb.value('lbl_run_datasets.value')
        nb.set('txt_tolerance', 150)
        nb.set('box_run_datasets.children[0]', False)             # untick young
        assert nb.value('run_datasets()') == ['young_sw_ptp_uV_140', 'young_sw_ptp_uV_60']
        assert '2 of 3 datasets ticked' in nb.value('lbl_run_datasets.value')

        nb.set('sel_datasets', ('young_sw_ptp_uV_60',))
        nb.click('btn_remove')
        nb.click('btn_remove_yes')
        assert nb.value('[o[1] for o in sel_datasets.options]') == ['young', 'young_sw_ptp_uV_140']
        assert nb.value('run_datasets()') == ['young_sw_ptp_uV_140']           # the ticks kept

        # a changed value: said in its Values box's title, sent to the run, and the earlier run no longer counts for it
        nb.set("VALUE_WIDGETS[('carrier2011', 'amp_ptp')][0]", 60.0)
        assert 'PTP (µV) min' in nb.value("VALUE_BOXES['carrier2011'][0].titles[0]")
        assert nb.value("method_overrides()['carrier2011']") == {'settings': {'amp_ptp': [60.0, 350.0]}}
        assert 'compared in first (muehlroth2019)' in nb.value('box_run_datasets.children[5].value')
        # a min above its max: refused at Run, the method and the value named
        nb.set("VALUE_WIDGETS[('carrier2011', 'amp_ptp')][0]", 400.0)
        nb.set('txt_run', 'second')
        nb.click('btn_run')
        assert 'Carrier 2011 (YASA), PTP (µV): the min is above the max' in nb.value('lbl_run.value')
        nb.click("PAPER_BUTTONS['carrier2011']")
        assert nb.value("VALUE_BOXES['carrier2011'][0].titles[0]") == 'Values'
        # a method of Other methods, ticked with a changed value, run on the one ticked dataset
        nb.set('METHOD_BOXES["carrier2011"]', False)
        nb.set('METHOD_BOXES["muehlroth2019"]', False)
        nb.set('METHOD_BOXES["massimini2004"]', True)
        assert 'Massimini 2004 (YASA)' in nb.value('other_box.titles[0]')
        assert nb.value("VALUE_BOXES['massimini2004'][0].layout.display") == ''
        nb.set("VALUE_WIDGETS[('massimini2004', 'amp_ptp')][0]", 120.0)
        nb.click('btn_run')
        assert 'Done, 1 dataset(s) x 1 method(s), 0 failed' in nb.value('lbl_run.value')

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
    # the second run records only what differs from Massimini's values, and the first one its papers' values
    second = json.loads((lab / 'results' / 'second' / 'settings.json').read_text(encoding='utf-8'))
    assert second['methods'] == ['massimini2004'] and second['datasets'] == ['young_sw_ptp_uV_140']
    assert second['overrides'] == {'massimini2004': {'settings': {'amp_ptp': [120.0, 350.0]}}}
    assert json.loads((run / 'settings.json').read_text(encoding='utf-8'))['overrides'] == {}
