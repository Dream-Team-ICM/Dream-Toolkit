"""The slow-wave lab page (lab_slowwave_detectors_voila), driven as a user would: the night in cycles of free columns (Add a
cycle following a typical night, Add a stage, a column's menu and its ×, Remove cycle), the size of the night and its
memory note, the mean wave drawn beside the shape table, nothing else drawn at opening, the preview on demand (wrong
settings said instead of crashing, the trace following the two sliders, a changed setting said until the next preview),
a dataset and a sweep written in a lab folder (the sweep menu naming the settings of the shape table in full), the
datasets to compare ticked in 5.1 (all at first, the earlier runs said), two methods run on them, the outputs, a dataset
removed; the scenario of the real nights (slow waves by stage) and its targets. Synthetic signals only."""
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
        # the scenario of the real nights first: the slow waves by stage, their table shown, the one law hidden
        assert nb.value('dd_scenario.value') == 'Younger adult (ANPHY)'
        assert nb.value('dd_slow_waves.value') == 'by stage'
        assert nb.value('[wave_table.layout.display, shape_table.layout.display]') == ['', 'none']
        assert nb.value('[box_by_stage_space.layout.display, box_one_law_placement.layout.display]') == ['', 'none']
        assert nb.value("get_params()['stage_waves']['N3']['train_share']") == 0.7
        # the help of the table: a closed panel under it, its figure drawn at opening, shown with the table
        assert nb.value('acc_wave_rows.selected_index is None') is True
        assert nb.value('len(img_wave_parameters.value)') > 0
        assert nb.value('[acc_wave_rows.layout.display, lbl_wave_parameters.value]') == ['', '']
        # the two sub-titles of 2.3: the waves of each stage, then what holds for every stage
        assert 'The waves of each stage' in nb.value('lbl_waves_title.value')
        assert 'Shape, space and target (for every stage)' in nb.value('lbl_common_title.value')
        assert nb.value("[get_params()[k] for k in ('target_ptp_uV', 'sw_origin', 'fast_spindle_origin')]") == [
            75.0, 'Fz', 'CPz']
        sweep_keys = nb.value('[k for _label, k in dd_sweep.options]')
        assert 'sw_ptp_uV' not in sweep_keys and 'target_ptp_uV' in sweep_keys and 'sw_spread_cm' in sweep_keys
        # a cell of the table reaches the settings and the drawing of the median waves
        shape = nb.value('hash(img_shape.value)')
        nb.set("WAVE_FIELDS[('N3', 'ptp_uV')]", 120.0)
        assert nb.value("get_params()['stage_waves']['N3']['ptp_uV']") == 120.0
        assert nb.value('hash(img_shape.value)') != shape
        # the Younger adult of Muehlroth: one law; one slope stays one slope (the exponent above 12 Hz follows)
        nb.set('dd_scenario', 'Younger adult')
        assert nb.value('[wave_table.layout.display, shape_table.layout.display]') == ['none', '']
        assert nb.value('acc_wave_rows.layout.display') == 'none'
        assert 'one law for every stage' in nb.value('lbl_waves_title.value')
        assert 'Shape, placement, space and target' in nb.value('lbl_common_title.value')
        assert nb.value("STAGE_FIELDS[('N2', 'bg_exponent_high')].value") == 2.4
        nb.set("STAGE_FIELDS[('N2', 'bg_exponent')]", 2.6)
        assert nb.value("get_params()['stage_background']['N2']['bg_exponent_high']") == 2.6
        nb.set("STAGE_FIELDS[('N2', 'bg_exponent')]", 2.4)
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
        nb.set('dd_sweep', 'sw_ptp_uV')         # the menu kept the target chosen while the slow waves were by stage
        nb.set('txt_sweep', '60, 140')
        nb.click('btn_sweep')
        # section 3 selects for Load / Remove only; 5.1 ticks every dataset written since the lab folder was picked
        assert nb.value('list(sel_datasets.value)') == []
        assert set(nb.value('run_datasets()')) == {'young', 'young_sw_ptp_uV_60', 'young_sw_ptp_uV_140'}
        assert '3 of 3 datasets ticked' in nb.value('lbl_run_datasets.value')

        # section 4: YASA once (on Carrier 2011) and each relative selection ticked, the rest unticked in Other methods
        assert nb.value('chosen_methods()') == ['carrier2011', 'inventory_top', 'arthur_exgauss', 'andrillon2021',
                                                'muehlroth2019']
        assert nb.value('other_box.titles[0]') == 'Other methods'
        assert nb.value("slot_of('inventory_ptp75')['box'].layout.display") == 'none'    # unticked: its values hidden
        nb.set("slot_of('inventory_morphology')['checkbox']", True)
        assert 'Inventory + morphology' in nb.value('other_box.titles[0]')
        nb.set("slot_of('inventory_morphology')['checkbox']", False)
        nb.click('btn_untick_all')
        nb.set("slot_of('carrier2011')['checkbox']", True)
        nb.set("slot_of('muehlroth2019')['checkbox']", True)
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
        nb.set("slot_of('carrier2011')['fields']['amp_ptp'][0]", 60.0)
        assert 'PTP (µV) min' in nb.value("slot_of('carrier2011')['box'].titles[0]")
        assert nb.value("method_overrides()['carrier2011']") == {'settings': {'amp_ptp': [60.0, 350.0]}}
        assert 'compared in first (muehlroth2019)' in nb.value('box_run_datasets.children[5].value')
        # a min above its max: refused at Run, the method and the value named
        nb.set("slot_of('carrier2011')['fields']['amp_ptp'][0]", 400.0)
        nb.set('txt_run', 'second')
        nb.click('btn_run')
        assert 'YASA (Carrier 2011), PTP (µV): the min is above the max' in nb.value('lbl_run.value')
        nb.click("slot_of('carrier2011')['paper_button']")
        assert nb.value("slot_of('carrier2011')['box'].titles[0]") == 'Values'
        # variants of YASA: a second line on Carrier is numbered; its preset changed to Thomas Carl, its values and
        # its name follow; a third line on Carrier with another PTP
        nb.set("slot_of('muehlroth2019')['checkbox']", False)
        nb.click("MAIN_SLOTS[0]['add']")
        assert nb.value("[s['label'] for s in MAIN_SLOTS[0]['variants']]") == ['YASA (Carrier 2011) #2']
        # every YASA line is named YASA, its preset (the paper) beside it
        assert nb.value("[s['checkbox'].description for s in (MAIN_SLOTS[0], *MAIN_SLOTS[0]['variants'])]") == [
            'YASA', 'YASA']
        assert 'Carrier 2011 #2' in nb.value("MAIN_SLOTS[0]['variants'][0]['preset_text'].value")
        assert nb.value("[label for label, _m in MAIN_SLOTS[0]['preset'].options]") == [
            'Carrier 2011', 'Massimini 2004', 'YASA defaults', 'Thomas, Carl', 'Thomas, Noemie']
        nb.set("MAIN_SLOTS[0]['variants'][0]['preset']", 'thomas_carl')
        assert nb.value("slot_of('thomas_carl')['fields']['freq_sw'][0].value") == 0.5
        assert nb.value("slot_of('thomas_carl')['box'].titles[0]") == 'Values'
        nb.click("MAIN_SLOTS[0]['add']")
        nb.set("slot_of('carrier2011_v2')['fields']['amp_ptp'][0]", 60.0)
        assert nb.value('chosen_methods()') == ['carrier2011', 'thomas_carl', 'carrier2011_v2']
        nb.click('btn_run')
        assert 'Done, 1 dataset(s) x 3 method(s), 0 failed' in nb.value('lbl_run.value')
        # Remove: the line after it takes its number back
        nb.click("MAIN_SLOTS[0]['variants'][0]['remove']")
        assert nb.value('chosen_methods()') == ['carrier2011', 'carrier2011_v2']
        nb.click("slot_of('carrier2011_v2')['remove']")
        assert nb.value('chosen_methods()') == ['carrier2011']
        # a dataset of the real nights' scenario (two short blocks): its targets said in 5.1, scored with neutral waves
        nb.set('dd_scenario', 'Younger adult (ANPHY)')
        nb.run("set_blocks([{'stage': 'N2', 'minutes': 1.0, 'sw_density': 8.0}, "
               "{'stage': 'N3', 'minutes': 1.0, 'sw_density': 44.0}])")
        nb.set('txt_name', 'anphy')
        nb.click('btn_add')
        assert 'anphy added' in nb.value('lbl_add.value')
        assert nb.value('run_datasets()') == ['anphy', 'young_sw_ptp_uV_140']        # in the order of their names
        assert 'targets ≥ 75 µV' in nb.value('box_run_datasets.children[1].value')
        nb.set('txt_run', 'third')
        nb.click('btn_run')
        assert 'Done, 2 dataset(s) x 1 method(s), 0 failed' in nb.value('lbl_run.value')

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
    # the second run: Carrier, the Thomas Carl preset and a Carrier variant side by side, only the changed value
    # recorded, the variant said; the first run with the papers' values
    second = json.loads((lab / 'results' / 'second' / 'settings.json').read_text(encoding='utf-8'))
    assert second['methods'] == ['carrier2011', 'thomas_carl', 'carrier2011_v2']
    assert second['datasets'] == ['young_sw_ptp_uV_140']
    assert second['overrides'] == {'carrier2011_v2': {'settings': {'amp_ptp': [60.0, 350.0]}}}
    assert second['variants'] == {'carrier2011_v2': {'base': 'carrier2011', 'label': 'YASA (Carrier 2011) #2'}}
    metrics = pd.read_csv(lab / 'results' / 'second' / 'metrics.tsv', sep='\t')
    assert set(metrics['method']) == {'carrier2011', 'thomas_carl', 'carrier2011_v2'}
    f3 = metrics[metrics['channel'] == 'F3'].set_index('method')
    assert f3.loc['carrier2011_v2', 'n_detected'] >= f3.loc['carrier2011', 'n_detected']     # a lower PTP threshold
    assert f3.loc['carrier2011_v2', 'label'] == 'YASA (Carrier 2011) #2'
    assert json.loads((run / 'settings.json').read_text(encoding='utf-8'))['overrides'] == {}
    # the third run: the waves of the ANPHY dataset under 75 uV neutral, every wave of the former one a target
    third = pd.read_csv(lab / 'results' / 'third' / 'metrics.tsv', sep='	').set_index(['dataset', 'channel'])
    assert third.loc[('anphy', 'F3'), 'target_ptp_uV'] == 75.0 and third.loc[('anphy', 'F3'), 'n_small'] > 0
    assert third.loc[('young_sw_ptp_uV_140', 'F3'), 'n_small'] == 0
    assert 'Targets (the true PTP' in (lab / 'results' / 'third' / 'report.html').read_text(encoding='utf-8')


# --- section 6: real recordings ------------------------------------------------------------------------------------

def write_study(root):
    """A SomnoLens study of two simulated nights (p01, p02): their EDF and hypnograms, tool 2's configuration, a run of
    tool 7 (its epochs found by their names, its sidecar) with an 8bis-like decision rejecting two epochs of p01, and p02
    excluded in the registry."""
    from test_slowwave_real_lib import make_study, write_decision
    import participant_selection_lib as PSL
    entries = {}
    for name in ('p01', 'p02'):
        _edf, entry, _hypno, d = make_study(root, name, minutes=4)
        entries[name] = entry
    (root / 'config_param' / 'channel_config.json').write_text(json.dumps(entries), encoding='utf-8')
    _decision, epochs = write_decision(root, 'p01', len(d['stages']), {2, 3}, set())
    (epochs / 'data' / 'p01_all-epo.fif').write_bytes(b'')
    PSL.write_registry_rows(root, '5bis_manual', [{'file_id': 'p02', 'decision': 'exclude', 'reason': 'a test',
                                                   'comment': ''}])


def test_real_mode_on_a_study(tmp_path):
    lab, study = tmp_path / 'lab', tmp_path / 'study'
    lab.mkdir()
    write_study(study)
    with NotebookSession(PAGE) as nb:
        # 6.3 before any lab folder: the Run menu empty says why, Show the results says what to do (no turning sign)
        assert 'Pick the lab folder' in nb.value('lbl_real_view.value')
        nb.click('btn_real_show')
        message = nb.value('lbl_real_show.value')
        assert 'Pick the lab folder first' in message and '<svg' not in message
        nb.pick('fc_lab', lab)
        assert 'No run on real recordings in this lab folder yet' in nb.value('lbl_real_view.value')
        nb.pick('fc_study', study)
        # 6.1: the inputs found in the study, the participants of tool 2's configuration
        assert "2 participants in tool 2's configuration" in nb.value('lbl_study.value')
        assert nb.value('txt_hypno.value') == '_Hypnogram_remapped.txt'
        assert 'rejection_auto' in nb.value('str(fc_decision.selected_path)')
        assert nb.value('selector.selected_ids()') == ['p01', 'p02']
        # 6.2: two methods on both participants
        nb.click('btn_untick_all')
        nb.set("slot_of('carrier2011')['checkbox']", True)
        nb.set("slot_of('muehlroth2019')['checkbox']", True)
        nb.set('txt_real_run', 'night1')
        nb.click('btn_real_run')
        assert 'Done, 2 participant(s) x 2 method(s), 0 failed' in nb.value('lbl_real_run.value')
        nb.click('btn_real_run')
        assert 'choose another run name' in nb.value('lbl_real_run.value')
        # 6.3: the new run chosen, nothing drawn before Show the results (the earlier message gone)
        assert 'excluded left out: p02' in nb.value('dd_real_who.options[0][0]')
        assert nb.value('lbl_real_show.value') == '' and 'Show the results' in nb.value('lbl_real_view.value')
        assert nb.value('len(box_real_figures.children)') == 0
        assert nb.value('box_real_trace.layout.display') == 'none'
        # the participants pooled: the trace of the first one kept (p02 excluded), then the figures in rows (no cap: the
        # average wave alone, the maps, agreement beside density, the measures)
        nb.click('btn_real_show')
        assert nb.value('lbl_real_show.value') == '' and nb.value('box_real_trace.layout.display') == ''
        assert 'The trace of p01' in nb.value('lbl_real_trace_of.value')
        assert 'first participant kept' in nb.value('lbl_real_trace_of.value')
        assert nb.value('[len(row.children) for row in box_real_figures.children]') == [1, 1, 2, 1]
        assert 'the participants pooled, p02 excluded' in nb.value('lbl_real_figures.value')
        loaded = nb.value('id(R6["trace"]["p"])')
        # another view: the results taken away until Show the results; p01's recording not read again
        nb.set('dd_real_who', 'p01')
        assert nb.value('len(box_real_figures.children)') == 0
        assert nb.value('box_real_trace.layout.display') == 'none'
        nb.click('btn_real_show')
        assert nb.value('[len(row.children) for row in box_real_figures.children]') == [1, 1, 2, 1]
        assert nb.value('id(R6["trace"]["p"])') == loaded
        assert 'first participant kept' not in nb.value('lbl_real_trace_of.value')
        assert nb.value('img_real_trace.layout.display') == '' and nb.value('dd_real_channel.value') == 'F3'
        trace = nb.value('hash(img_real_trace.value)')
        nb.set('sl_real_start', 60)
        assert nb.value('hash(img_real_trace.value)') != trace
        # the display low-pass (30 Hz first, none offered) and the detection signal of each method ticked (the first
        # one at first), a row each: the image grows with a second row
        png_height = "int.from_bytes(img_real_trace.value[20:24], 'big')"
        assert nb.value('dd_real_lowpass.value') == 30.0
        assert nb.value('{m: [cb.description, cb.value] for m, cb in REAL_METHOD_CHECKS.items()}') == {
            'carrier2011': ['YASA Carrier', True], 'muehlroth2019': ['Muehlroth 2019', False]}
        one_row = nb.value(png_height)
        for widget, value in (("REAL_METHOD_CHECKS['muehlroth2019']", True), ('dd_real_lowpass', None)):
            trace = nb.value('hash(img_real_trace.value)')
            nb.set(widget, value)
            assert nb.value('hash(img_real_trace.value)') != trace, widget
        assert nb.value(png_height) > one_row
        assert nb.value('sorted(R6["trace"]["detection"])') == [['F3', 'carrier2011'], ['F3', 'muehlroth2019']]
        nb.set("REAL_METHOD_CHECKS['carrier2011']", False)
        assert nb.value(png_height) == one_row
        # another channel: its signals computed, the former channel's let go
        nb.set('dd_real_channel', 'C3')
        assert nb.value('sorted(R6["trace"]["detection"])') == [['C3', 'muehlroth2019']]
        # a run still working in another tab of the page (its settings.json alone, the most recent): marked in the Run
        # menu, not chosen when the lab folder is picked, said when chosen
        night2 = lab / 'real_results' / 'night2'
        night2.mkdir()
        (night2 / 'settings.json').write_text('{}', encoding='utf-8')
        nb.pick('fc_lab', lab)
        assert nb.value('[label for label, _ in dd_real_runs.options]') == ['night2 (unfinished)', 'night1']
        assert nb.value('Path(dd_real_runs.value).name') == 'night1'
        assert 'Show the results' in nb.value('lbl_real_view.value')
        nb.set('dd_real_runs', nb.value('dd_real_runs.options[0][1]'))
        assert 'This run is unfinished' in nb.value('lbl_real_view.value')
        assert nb.value('R6["view"]') is None and nb.value('dd_real_who.options') == []
        nb.click('btn_real_show')
        assert 'This run is unfinished: choose a finished one' in nb.value('lbl_real_show.value')
    run = lab / 'real_results' / 'night1'
    settings = json.loads((run / 'settings.json').read_text(encoding='utf-8'))
    assert settings['mode'] == 'real' and settings['participants'] == ['p01', 'p02'] and settings['map_channel'] == 'F3'
    assert settings['highpass_hz'] == 0.1 and settings['resample_hz'] == 256
    assert settings['methods'] == ['carrier2011', 'muehlroth2019'] and settings['decision_folder'].endswith('rejection_auto')
    table = pd.read_csv(run / 'summary.tsv', sep='\t')
    assert set(table['participant']) == {'p01', 'p02'}
    assert set(table.loc[table['participant_excluded'], 'participant']) == {'p02'}
    det = pd.read_csv(run / 'detections' / 'p01__carrier2011.tsv', sep='\t')
    assert (det['rejected'] == det['epoch_idx'].isin([2, 3])).all()
    assert len(list((run / 'detections').glob('*.tsv'))) == 4 and (run / 'curves' / 'p01.npz').is_file()
    assert 'Slow-wave detectors on real recordings' in (run / 'report.html').read_text(encoding='utf-8')
