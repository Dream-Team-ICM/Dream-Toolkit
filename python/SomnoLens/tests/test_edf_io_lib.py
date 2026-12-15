"""The rules of tools/edf_io_lib.py, lifted from the batch tools (tool-0 redesign): the hypnogram length
rule of tool 7, the context-channel guess of tool 2, tool 1's header table. (The companion-suffix choices moved
to study_files_lib: tests/test_study_files_lib.py.)"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import edf_io_lib as EIO     # noqa: E402

pytestmark = [pytest.mark.quick, pytest.mark.tool0]


def test_hypnogram_length_rule_of_tool7():
    assert EIO.hypno_length_status(480, 480) == 'ok'
    assert EIO.hypno_length_status(481, 480) == 'trim'        # recording ends inside its last epoch
    assert EIO.hypno_length_status(482, 480) == 'mismatch'    # tool 7 skips the participant
    assert EIO.hypno_length_status(479, 480) == 'mismatch'


def test_mid_recording_question_marks_of_tool3():
    hyp = ['?'] * 3 + ['W'] * 20 + ['?'] + ['N2'] * 20 + ['?'] * 2
    assert EIO.mid_recording_unscored(hyp) == [23]         # the ones near both ends are lights off / on


def test_context_channels_guess_of_tool2():
    df = pd.DataFrame({'channel': ['C3', 'E2', 'E1', 'Menton', 'ECG'],
                       'transducer_type': ['', '', '', '', '']})
    assert EIO.detect_context_channels(df) == {'eog_left': 'E1', 'eog_right': 'E2', 'eog_horizontal': None,
                                               'eog_vertical': None, 'emg': 'Menton', 'ecg': 'ECG'}
    # no transducer column (Curry): names only
    assert EIO.detect_context_channels(df[['channel']])['emg'] == 'Menton'


def test_context_channels_do_not_follow_the_order_of_the_file():
    """ANPHY (2026-12-10): EOG1 before EOG2 in one recording, after it in the 28 others, and ECG2 before ECG1. The guess
    followed the first recording of each configuration, so one configuration had EOG Left = EOG1, the others EOG2. The
    side is read in the name, then the order is alphabetical (that of tool 2's menus)."""
    names = ['C3', 'ChEMG1', 'ChEMG2', 'EOG2', 'EOG1', 'ECG2', 'ECG1']
    expected = {'eog_left': 'EOG1', 'eog_right': 'EOG2', 'eog_horizontal': None, 'eog_vertical': None,
                'emg': 'ChEMG1', 'ecg': 'ECG1'}
    for order in (names, names[::-1]):
        assert EIO.detect_context_channels(pd.DataFrame({'channel': order})) == expected
    # the side read in the name: alphabetical order alone would put the unsided 'EOG' first
    for left, right in [('EOG1', 'EOG2'), ('EOG L', 'EOG R'), ('EOG_L', 'EOG-R'), ('LEOG', 'REOG'), ('L-EOG', 'R EOG'),
                        ('EOG Left', 'EOG Right'), ('E1-M2', 'E2-M1'), ('LOC-A2', 'ROC-A1')]:
        guess = EIO.detect_context_channels(pd.DataFrame({'channel': ['EOG', right, left]}))
        assert (guess['eog_left'], guess['eog_right']) == (left, right), (left, right, guess)
    # a reference suffix or a two-digit number says no side
    for name in ['EOG-Ref', 'EOG REF', 'EOG12', 'EOG21', 'EOG', 'PLEOG']:
        assert not re.search(EIO.EOG_LEFT_NAME_RE, name, re.I) and not re.search(EIO.EOG_RIGHT_NAME_RE, name, re.I), name


def test_header_table_of_tool1():
    hdr = {'channel': ['C3', 'EOG'], 'transducer_type': ['', ''], 'dimension': ['uV', 'mV'],
           'physical_min': ['-250', '-1'], 'physical_max': ['250', '1'], 'digital_min': ['-32768', '-32768'],
           'digital_max': ['32767', '32767'], 'prefiltering': ['HP:0.3Hz LP:35Hz', ''],
           'samples_per_record': ['256', '256'], 'sampling_frequency': ['256', '256']}
    df = EIO.header_channel_table(hdr)
    assert df['res_theoretical'].round(6).tolist() == [round(500 / 65536, 6), round(2 / 65536 * 1000, 6)]
    assert df.loc[0, 'highpass'] == 0.3 and df.loc[0, 'lowpass'] == 35.0
