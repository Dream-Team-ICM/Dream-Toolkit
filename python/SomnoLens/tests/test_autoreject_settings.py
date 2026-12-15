"""What separates a participant's decision record from the run's settings in tools/autoreject_lib.py (tool 8bis's question
when Skip is ticked), the fingerprint of tool 7's settings included."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import autoreject_lib as AR     # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.tool8bis]

SETTINGS = dict(channel_reject_pct=20.0, epoch_reject_pct=20.0, stages_of_interest='N2+N3+R',
                methods_used='amplitude+flat', event_types_used='', event_thresholds='', preproc_fingerprint='abc')


@pytest.fixture
def record(tmp_path):
    path = tmp_path / 'p_autoreject_decision.tsv'
    pd.DataFrame([dict(SETTINGS, file_id='p')]).to_csv(path, sep='\t', index=False)
    return path


def differences(record, **changes):
    return AR.settings_differences(record, dict(SETTINGS, **changes))


def test_the_same_settings_make_no_difference(record):
    assert differences(record) == []


@pytest.mark.parametrize('changes, row', [
    ({'channel_reject_pct': 50.0}, ('channel reject (%)', '20', '50')),
    ({'epoch_reject_pct': 12.5}, ('epoch reject (%)', '20', '12.5')),
    ({'stages_of_interest': 'N2'}, ('reference stages', 'N2+N3+R', 'N2')),
    ({'methods_used': 'amplitude'}, ('flagging methods', 'amplitude+flat', 'amplitude')),
    ({'event_types_used': 'plm'}, ('event types', 'none', 'plm')),
    ({'event_thresholds': 'plm:10'}, ('event thresholds', 'none', 'plm:10')),
    ({'preproc_fingerprint': 'def'}, ('tool 7 settings', 'as at the last decision', 'changed since')),
])
def test_each_setting_is_reported_with_both_values(record, changes, row):
    assert differences(record, **changes) == [row]


def test_a_fingerprint_missing_on_one_side_is_no_difference(record, tmp_path):
    assert differences(record, preproc_fingerprint='') == []                 # no readable sidecar now
    old = tmp_path / 'old_autoreject_decision.tsv'
    pd.read_csv(record, sep='\t').drop(columns=['preproc_fingerprint', 'event_thresholds']).to_csv(old, sep='\t', index=False)
    assert AR.settings_differences(old, SETTINGS) == []                      # a record written before these columns


def test_an_unreadable_record_counts_as_different(tmp_path):
    assert AR.settings_differences(tmp_path / 'absent.tsv', SETTINGS) == [('decision record', 'unreadable', 'this run')]


def test_the_recorded_settings_read_back(tmp_path):
    path = tmp_path / 'p_autoreject_decision.tsv'
    pd.DataFrame([dict(SETTINGS, file_id='p', event_types_used='plm+hypopnea', event_thresholds='hypopnea:5+plm:10',
                       methods_used='amplitude+event')]).to_csv(path, sep='\t', index=False)
    assert AR.recorded_settings(path) == {
        'channel_reject_pct': 20.0, 'epoch_reject_pct': 20.0, 'stages': ['N2', 'N3', 'R'], 'methods': ['amplitude', 'event'],
        'event_types': ['plm', 'hypopnea'], 'event_thresholds': {'hypopnea': 5, 'plm': 10}}


def test_the_recorded_settings_of_an_older_record_have_no_event_threshold(tmp_path):
    path = tmp_path / 'p_autoreject_decision.tsv'
    pd.DataFrame([dict(SETTINGS, file_id='p', methods_used='(none)')]).drop(columns=['event_thresholds']).to_csv(
        path, sep='\t', index=False)
    settings = AR.recorded_settings(path)
    assert settings['event_thresholds'] == {} and settings['methods'] == []


# ---- The epoch threshold said in channels (2026-12-15, tools/plan_reference_electrode.md) ----
def test_the_flagged_channels_that_reject_an_epoch():
    # the rule of auto_reject_decision: flagged fraction > threshold (1/5 is not over 20 %)
    assert [AR.channels_to_reject_epoch(n, 0.2) for n in (1, 2, 3, 4, 5, 6, 10)] == [1, 1, 1, 1, 2, 2, 3]
    assert [AR.channels_to_reject_epoch(n, 0.4) for n in (2, 3, 4, 5, 6)] == [1, 2, 2, 3, 3]
    assert AR.channels_to_reject_epoch(3, 1.0) is None


def test_the_epoch_threshold_text():
    assert AR.epoch_threshold_text(20, []) == ''
    text = AR.epoch_threshold_text(20, [3, 2, 3])
    assert 'flagged: 1 of 2, 1 of 3.' in text and 'is not counted' in text
    assert 'flagged: 1 of 2, 2 of 3.' in AR.epoch_threshold_text(40, [3, 2])
    assert 'flagged: never with 3.' in AR.epoch_threshold_text(100, [3])
    assert 'flagged: 12 of 58, 13 of 64.' in AR.epoch_threshold_text(20, [58, 60, 61, 62, 64])   # more than four
