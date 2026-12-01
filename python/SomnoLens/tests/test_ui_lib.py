"""tools/ui_lib.py: the look shared by every Voila page (SPEC *Cross-cutting -> Voila page conventions*)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import ui_lib as UI  # noqa: E402

pytestmark = pytest.mark.quick

# Every Voila page (one per tool, whatever the format of the recordings)
PAGES = sorted(ROOT.glob('tools/*_voila.ipynb'))


def cells(page):
    """(cell type, text) of every cell of a notebook."""
    nb = json.loads(page.read_text(encoding='utf-8'))
    return [(c['cell_type'], c['source'] if isinstance(c['source'], str) else ''.join(c['source']))
            for c in nb['cells']]


def test_messages_carry_their_colour_and_symbol():
    assert UI.msg('warn', '2 recordings have no hypnogram.') == \
        f'<span style="color:{UI.WARN_COLOR}">{UI.WARN} 2 recordings have no hypnogram.</span>'
    assert UI.ERROR not in UI.msg('error', 'failed', symbol=False)
    assert UI.msg('muted', 'details') == f'<span style="color:{UI.MUTED_COLOR}">details</span>'
    box = UI.box('ok', '<b>Done</b>')
    assert f'border-left:4px solid {UI.OK_COLOR}' in box and f'{UI.OK} <b>Done</b>' in box


def test_section_headers():
    html = UI.section_html(2, 'Parameters', '<p>Set them.</p>')
    assert html.startswith(f'<div class="{UI.MARKDOWN_CLASS}">{UI.SECTION_RULE}')
    assert '<h2>2. Parameters</h2>' in html and '<p>Set them.</p>' in html
    assert '<h2>References</h2>' in UI.section_html(None, 'References')
    assert '<h3>2.1 Epoching</h3>' in UI.subsection_html('2.1', 'Epoching')
    assert UI.section_markdown(1, 'Study folder') == f'{UI.SECTION_RULE}\n\n## 1. Study folder'


def test_picker_title_puts_the_detail_on_its_own_line():
    # the widget HTML's line height is a one-line field's (28 px): the title sets its own
    title = UI.picker_title('Study folder', '(holds <code>derivatives/</code>)')
    assert title.startswith('<div style="line-height:1.4;"><b>Study folder</b><br>')
    assert UI.MUTED_COLOR in title and '(holds <code>derivatives/</code>)' in title
    assert '<br>' not in UI.picker_title('Study folder')


def test_long_texts_get_a_normal_line_height():
    assert UI.text_block('<small>a long help text</small>') == '<div style="line-height:1.4;"><small>a long help text</small></div>'
    assert 'line-height:1.4' in UI.help_html('help') and 'line-height:1.4' in UI.box_style('warn')


@pytest.mark.parametrize('role', list(UI.BUTTON_ROLES))
def test_buttons_follow_their_role(role):
    btn = UI.button('Do it', role, tooltip='a tooltip')
    assert (btn.button_style, btn.icon) == UI.BUTTON_ROLES[role]
    assert btn.layout.width == 'max-content' and btn.tooltip == 'a tooltip'
    assert UI.button('Preview', 'read', icon='eye').icon == 'eye'


def test_progress_bar_text_follows_the_bar():
    bar, row = UI.progress_bar('Participants:')
    label, in_row, text = row.children
    assert in_row is bar and 'Participants:' in label.value and text.value == ''
    bar.max, bar.value = 10, 3
    assert '3 / 10' in text.value and text.value.startswith(UI._BAR_TEXT_BLOCK)
    UI.finish_progress(bar)
    assert bar.bar_style == 'success'
    UI.finish_progress(bar, n_failed=1)
    assert bar.bar_style == 'warning'


def test_a_pipeline_bar_lines_up_with_the_bar_above_it():
    bar, row = UI.progress_bar('Participants:')
    step, step_row, set_phases, step_text = UI.phase_bar('Pipeline:')
    # the label column and the bar have the same widths in both rows, and the bars carry no label of their own
    column = step_row.children[1]
    shown, legend = column.children
    assert row.children[0].layout.width == step_row.children[0].layout.width == UI.LABEL_WIDTH
    assert bar.layout.width == shown.layout.width == UI.PROGRESS_TRACK and bar.description == shown.description == ''
    assert step.layout.display == 'none' and legend.layout.width == UI.PROGRESS_TRACK and legend.value == ''
    set_phases([('Load', 10, 'Load'), ('Report', 30, 'Report building')])
    assert 'width:25.0%' in legend.value and 'width:75.0%' in legend.value and 'title="Report building"' in legend.value
    step.max, step.value = 40, 10                         # the end of the first step: the end of its segment
    assert shown.value == UI.SHOWN_STEPS // 4
    UI.finish_progress(step)
    assert shown.bar_style == 'success'
    set_phases([])
    assert legend.value == ''
    step_text.value = 'x · loading…'
    assert step_row.children[2] is step_text


def test_a_short_step_keeps_its_name_and_the_bar_follows_its_segment():
    """Tool 8's report bar: 'Figures' and 'HTML' cost 6 % and 4 % of the time, too narrow for their names ('Figur', 'HTM')."""
    step, step_row, set_phases, _ = UI.phase_bar('Report:')
    shown, legend = step_row.children[1].children
    phases = [('PSD', 45, 'PSD'), ('Metrics + 1/f', 45, 'Metrics'), ('Figures', 6, 'Figures'), ('HTML', 4, 'HTML')]
    set_phases(phases)
    widths = UI._legend_widths(phases)
    track = int(UI.PROGRESS_TRACK[:-2])
    for (name, _, _), width in zip(phases, widths):
        assert width * track >= UI.LEGEND_CHAR_PX * len(name) + 8 - 1e-9, name
        assert f'width:{100 * width:.1f}%' in legend.value
    assert abs(sum(widths) - 1) < 1e-9 and widths[0] == widths[1]          # the long steps share the rest by cost
    step.max = 100
    for done, edge in ((45, widths[0]), (90, widths[0] + widths[1]), (96, sum(widths[:3])), (100, 1.0)):
        step.value = done                                 # the end of each step: the end of its segment
        assert abs(shown.value - UI.SHOWN_STEPS * edge) <= 1, done
    step.value = 93                                       # half of 'Figures': half of its segment
    assert abs(shown.value - UI.SHOWN_STEPS * (widths[0] + widths[1] + widths[2] / 2)) <= 1


def test_a_narrow_page_puts_the_text_under_the_bar_instead_of_cutting_it():
    _, row = UI.progress_bar('Participants:')
    _, step_row, _, _ = UI.phase_bar('Pipeline:')
    for r in (row, step_row):
        assert r.layout.flex_flow == 'row wrap'
        assert r.children[2].layout.min_width == UI.PROGRESS_TEXT_MIN


def test_the_step_at_work_shows_a_turning_sign_until_the_run_ends():
    bar, _ = UI.progress_bar('Participants:')
    _, _, _, step_text = UI.phase_bar('Pipeline:')
    step_text.value = '<small>p1: computing the PSD</small>'
    assert UI.SPINNER in step_text.value and 'p1: computing the PSD' in step_text.value and 'line-height:1.4' in step_text.value
    # the same size as the text of the participants' bar above it, whatever the tool writes
    assert '<small>' not in step_text.value and step_text.value.startswith(UI._BAR_TEXT_BLOCK)
    step_text.value = 'p1 · done ✅'                     # a step done: no sign
    assert UI.SPINNER not in step_text.value and 'p1 · done ✅' in step_text.value
    step_text.value = 'p2 · loading'
    UI.finish_progress(bar)                               # the run is over: the sign stops, the text stays
    assert UI.SPINNER not in step_text.value and 'p2 · loading' in step_text.value
    step_text.value = ''
    assert step_text.value == ''


def test_a_log_line_takes_the_colour_of_its_symbol(capsys):
    UI.log('[p1] ⚠ channel check: C3 is noisy')
    UI.log('❌ Error saving: ⚠ disk full')                 # the first symbol decides
    UI.log('12 participants to process')
    UI.log('✅ done', kind='warn')
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == '\x1b[38;2;230;81;0m[p1] ⚠ channel check: C3 is noisy\x1b[0m'      # WARN_COLOR
    assert lines[1].startswith('\x1b[38;2;198;40;40m❌')                                  # ERROR_COLOR
    assert lines[2] == '12 participants to process'
    assert lines[3].startswith('\x1b[38;2;230;81;0m✅')
    # a log written as HTML lines (tools 5 and 9)
    assert UI.log_html('  ⚠️ band skipped') == f'<span style="color:{UI.WARN_COLOR}">  ⚠️ band skipped</span>'
    assert UI.log_html('12 participants') == '12 participants'


def test_a_status_line_turns_while_its_step_works():
    import ipywidgets as widgets
    assert UI.SPINNER in UI.working('Reading the recording…') and 'Reading the recording…' in UI.working('Reading the recording…')
    status = UI.working_text(widgets.HTML(''))           # tool 0's step lines
    status.value = '<i>Metrics: C3 (1/62)…</i>'
    assert UI.SPINNER in status.value
    UI.stop_working()
    assert UI.SPINNER not in status.value and 'Metrics: C3 (1/62)…' in status.value


def test_suffix_menu_lists_the_suffixes_and_follows_its_field():
    import ipywidgets as widgets
    field = widgets.Text(value='_x.txt', description='Hypno suffix:', layout=widgets.Layout(width='420px'))
    info = widgets.HTML('')
    menu, fill = UI.suffix_menu(field, info)
    assert menu.layout.display == 'none' and field.layout.display != 'none'      # nothing detected yet
    fill({'_a.txt': ['s1', 's2'], '_b.txt': ['s1']}, ['s1', 's2'])
    assert menu.options[0] == ('_a.txt  (2/2)', '_a.txt') and menu.options[-1][1] == UI.OTHER_SUFFIX
    assert menu.value == UI.OTHER_SUFFIX and field.description == 'Other suffix:'   # '_x.txt': typed by hand
    field.value = '_a.txt'           # set by a test or by the tool's own detection: the menu follows
    assert menu.value == '_a.txt' and field.layout.display == 'none' and '2/2 recordings' in info.value
    menu.value = '_b.txt'            # chosen in the menu: the field, the value the tool reads, follows
    assert field.value == '_b.txt' and 'missing: s2' in info.value
    menu.value = UI.OTHER_SUFFIX
    assert field.layout.display == '' and field.value == '_b.txt'
    fill({}, [])                     # another folder, nothing found: back to the plain field
    assert menu.layout.display == 'none' and field.description == 'Hypno suffix:'


def test_input_row_says_what_was_found_and_follows_a_file_chosen_by_hand(tmp_path):
    from ipyfilechooser import FileChooser
    study = tmp_path / 'study'
    (study / 'config_param').mkdir(parents=True)
    found = study / 'config_param' / 'channels.json'
    found.write_text('{}', encoding='utf-8')
    mine = tmp_path / 'mine.json'
    mine.write_text('{}', encoding='utf-8')
    study_picker, picker, changes = FileChooser(), FileChooser(), []
    row, locate = UI.input_row(picker, 'Channel configuration', 'required', 'run tool 2 first',
                               check=lambda p: ('ok', '11 participants') if Path(p) == found else ('warn', 'empty'),
                               on_change=lambda fc: changes.append(fc.selected))
    line = row.children[0].children[0]
    assert row.layout.display == 'none'                                    # no study folder yet
    assert study_picker.layout.display != 'none'      # the pickers share a default Layout: only this one is hidden
    locate(study, None, '', study / 'config_param')
    assert row.layout.display == '' and UI.ERROR in line.value and 'not found: run tool 2 first' in line.value
    assert picker.selected is None and changes == [None]
    locate(study, found, 'default location', found.parent)
    assert picker.selected == str(found) and picker.layout.display == 'none'   # selected without a click
    assert 'config_param/channels.json' in line.value and '(default location)' in line.value
    assert '11 participants' in line.value and UI.OK in line.value
    picker.reset(path=str(tmp_path), filename='mine.json')                 # chosen by hand, as with the dialog
    picker._show_dialog()
    picker._on_select_click(None)
    assert '(chosen by hand)' in line.value and str(mine) in line.value    # outside the study: shown in full
    assert UI.WARN in line.value and changes[-1] == str(mine)
    locate(None)
    assert row.layout.display == 'none' and picker.selected is None
    for need, symbol in [('recommended', UI.WARN), ('optional', UI.INFO)]:
        row, locate = UI.input_row(FileChooser(), 'Event remap', need, 'no event flagging')
        locate(study, None, '', study)
        assert symbol in row.children[0].children[0].value


def test_input_row_of_a_folder_and_its_note(tmp_path):
    from ipyfilechooser import FileChooser
    folder = tmp_path / 'derivatives' / 'preproc_epo'
    folder.mkdir(parents=True)
    picker = FileChooser()
    picker.show_only_dirs = True
    row, locate = UI.input_row(picker, 'Preprocessed epochs', 'optional', 'run tool 7 first')
    line = row.children[0].children[0]
    locate(tmp_path, folder, 'the only run found', tmp_path)
    assert Path(picker.selected_path) == folder                            # the folder itself, not its parent
    assert 'derivatives/preproc_epo' in line.value and '(the only run found)' in line.value
    locate(tmp_path, None, '', tmp_path, note='none chosen: no rejection is applied')
    assert picker.selected_path is None and 'none chosen' in line.value and 'not found' not in line.value
    locate(tmp_path, None, '', tmp_path)
    assert 'not found: run tool 7 first' in line.value


def test_choice_menu_shows_only_with_several_candidates():
    chosen = []
    menu, fill = UI.choice_menu('Run:', chosen.append)
    assert menu.layout.display == 'none'
    fill([('one', 'a')])
    assert menu.layout.display == 'none' and menu.value == 'a' and chosen == []     # filling chooses nothing
    fill([('one', 'a'), ('two', 'b')])
    assert menu.layout.display == '' and menu.value == 'a' and chosen == []
    menu.value = 'b'
    assert chosen == ['b']
    fill([])
    assert menu.layout.display == 'none' and chosen == ['b']


def test_inputs_list_waits_for_the_study_folder():
    import ipywidgets as widgets
    field = widgets.Text()
    widget, show = UI.inputs_list([field])
    wait, box = widget.children
    assert 'Pick the study folder' in wait.value and box.layout.display == 'none' and field in box.children
    show(True)
    assert box.layout.display == '' and wait.layout.display == 'none'
    show(False)
    assert box.layout.display == 'none' and wait.layout.display == ''


def test_recent_studies_select_the_study_like_the_dialog(tmp_path):
    from ipyfilechooser import FileChooser
    tmp_path = tmp_path.resolve()          # the picker gives the long names of Windows (not YVAN~1.NED)
    first, second = tmp_path / 'first', tmp_path / 'second study'
    first.mkdir()
    second.mkdir()
    picker, picked = FileChooser(), []
    picker.show_only_dirs = True
    picker.register_callback(lambda fc: picked.append(fc.selected_path))
    studies = [{'path': str(first), 'last_used': '2026-11-20 09:00', 'tool': '7'},
               {'path': str(tmp_path / 'gone'), 'last_used': '2026-11-19 09:00', 'tool': '2'}]
    row, note = UI.recent_studies_row(picker, studies)
    menu, (field, use), line = row.children[0], row.children[1].children, row.children[2]
    assert menu.layout.display == '' and menu.value == ''                           # nothing chosen on its own
    assert menu.options[1] == (f'{first}  (tool 7, 2026-11-20)', str(first)) and picked == []
    menu.value = str(first)                                                         # the tool's callback runs
    assert picked == [str(first)] and Path(picker.selected_path) == first and menu.value == ''
    menu.value = str(tmp_path / 'gone')                                             # a study no longer reachable
    assert 'not reachable' in line.value and UI.ERROR in line.value and picked == [str(first)]
    field.value = f'  "{second}" '                                                  # Copy as path: between quotes
    use.click()
    assert picked[-1] == str(second) and field.value == '' and line.value == ''
    for wrong in ('second study', str(tmp_path / 'nowhere')):                       # relative, or not a folder
        field.value = wrong
        use.click()
        assert UI.ERROR in line.value and picked[-1] == str(second) and field.value == wrong
    note('the list of recent studies is unreadable')
    assert UI.WARN in line.value and 'unreadable' in line.value
    note(None)
    assert line.value == ''
    empty, _ = UI.recent_studies_row(FileChooser(), [], 'the list of recent studies is unreadable')
    assert empty.children[0].layout.display == 'none' and empty.children[1].layout.display != 'none'
    assert 'unreadable' in empty.children[2].value                                  # the warning of the list, at once


def test_custom_stages_line_says_where_they_come_from():
    assert 'custom_stages.json' in UI.custom_stages_html(['N4'], ['N4']) and UI.OK in UI.custom_stages_html(['N4'], ['N4'])
    assert 'changed in Advanced' in UI.custom_stages_html(['N4', 'N5'], ['N4'])
    assert 'none' in UI.custom_stages_html([], ['N4']) and 'changed in Advanced' in UI.custom_stages_html([], ['N4'])
    assert 'none registered' in UI.custom_stages_html([], [])


def test_advanced_box_is_closed_and_says_when_a_default_was_changed():
    import ipywidgets as widgets
    box, mark = UI.advanced_box([widgets.Text()])
    assert box.selected_index is None and box.get_title(0) == 'Advanced'
    mark(['output folder'])
    assert box.get_title(0) == f'Advanced  {UI.WARN} default changed: output folder'
    mark([])
    assert box.get_title(0) == 'Advanced'


# ---------------------------------------------------------------------------
# Guards: every page keeps to the conventions (no drift back to a page's own style)
# ---------------------------------------------------------------------------
def test_details_open_shows_it_can_be_opened():
    line = UI.details_open('Details')
    assert line.startswith('<details style=') and 'cursor:pointer' in line and '(click to open)</span></summary>' in line
    assert '\n' not in line        # one line, then a blank one: the Markdown inside the block is still rendered


def test_there_are_pages():
    assert len(PAGES) >= 14, [p.name for p in PAGES]     # one page per tool (the Curry twins are gone: phase 6)


@pytest.mark.parametrize('page', PAGES, ids=lambda p: p.name)
def test_page_follows_the_conventions(page):
    found = cells(page)
    code = '\n'.join(text for kind, text in found if kind == 'code')
    assert found[0][0] == 'markdown' and found[0][1].startswith('# Tool '), 'the page must open on its "# Tool N: ..." title'
    assert re.search(r'^\s*import ui_lib as UI\b', code, re.M), 'the page must import ui_lib as UI'
    assert not re.search(r"button_style\s*=\s*['\"]info['\"]", code), "no 'info' button style: use UI.button and a role"
    assert 'IntProgress' not in code, 'a progress bar comes from UI.progress_bar / UI.phase_bar (they line up)'
    for kind, text in found:
        if kind == 'markdown':
            assert '<details>' not in text, 'a Details block opens with UI.details_open (it shows it can be opened)'
            assert text.count('<details ') == text.count(f'<details style="{UI.DETAILS_BOX_STYLE}">')
            assert text.count('<details ') == text.count(f'<summary style="{UI.DETAILS_TITLE_STYLE}">')
        if kind == 'markdown' and re.search(r'^## ', text, re.M):
            assert text.startswith(UI.SECTION_RULE + '\n\n## '), f'section cell without the thick rule: {text[:60]!r}'


# Every page whose first picker is the study folder: all but tool 1bis (its folder holds the identifying originals) and
# the slow-wave lab (a lab folder of simulated datasets, no study, until its real mode: phase 6 of plan_slowwave_lab)
STUDY_PAGES = [p for p in PAGES if not p.name.startswith(('1bis_', 'lab_'))]


@pytest.mark.parametrize('page', STUDY_PAGES, ids=lambda p: p.name)
def test_page_remembers_its_study_folder(page):
    code = '\n'.join(text for kind, text in cells(page) if kind == 'code')
    assert 'UI.recent_studies_row(' in code, 'the study folder picker gets the Recent studies row'
    assert 'SF.remember_study(' in code, "the study folder's callback remembers the folder"
    assert len(re.findall(r'\brecent_row\b', code)) >= 2, 'the Recent studies row is placed in the page'
