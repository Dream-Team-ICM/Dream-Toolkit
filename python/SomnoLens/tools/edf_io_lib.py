"""
Shared EDF reading helpers: header, channel types, configuration files, hypnogram, scored events,
context channels. The signal reads (read_eeg_raw, read_context_raw, the recording start of load_events) go through
recording_lib, so they read a BrainVision or Curry recording too; their EDF branch is the former reading. recording_lib
imports this module, so they import it at call time.

Part of the tool-0 redesign (tools/plan_tool0_redesign.md): tool 0 walks ONE participant through the whole
pipeline and must read a recording exactly like the batch tools do, so the reading code lives here once.
Every function below is MOVED VERBATIM from the tool named in its section header; when the code was
written inline in a notebook loop, it is lifted unchanged into a small function.

Consumed by:
  - 0_live_explore_1file_voila.ipynb
  - (phase 8 of the plan) the batch tools named below switch to these functions; until then their own copy
    is the reference, and tests/test_tool0.py compares tool 0's results with theirs.
"""
import datetime
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import chardet
import numpy as np
import pandas as pd
import mne


# ---------------------------------------------------------------------------------------------------------
# EDF header (from 1_inspect_edf_voila; same parser in 1bis / 2 / 0)
# ---------------------------------------------------------------------------------------------------------
def detect_encoding(byte_string, min_confidence=0.6, fallback=None):
    """Encoding of the 256-byte EDF header. Tool 1 raises when chardet is not confident; tool 0 passes
    fallback='latin-1' instead (latin-1 maps every byte, so an odd header can still be displayed)."""
    result = chardet.detect(byte_string)
    encoding = result['encoding']
    confidence = result['confidence']
    if encoding is None or confidence < min_confidence:
        if fallback is not None:
            return fallback
        raise UnicodeDecodeError("chardet", byte_string, 0, len(byte_string),
                                 f"\tUnable to reliably detect encoding. Detected: {encoding} with confidence {confidence}")
    return encoding


def read_edf_header_custom(file_path, fallback_encoding=None):
    """Read the EDF header octet by octet (never the signal). Returns a dict: global fields + one list per
    channel field. `sampling_frequency` = samples_per_record / duration_data_record (the 8-byte field is
    the number of samples PER DATA RECORD, not the rate; the two coincide only for 1 s records)."""
    with open(file_path, 'rb') as f:
        header = {}
        raw_header = f.read(256)
        encoding = detect_encoding(raw_header, fallback=fallback_encoding)
        f.seek(0)
        header['version'] = f.read(8).decode(encoding).strip()
        header['patient_id'] = f.read(80).decode(encoding).strip()
        header['recording_id'] = f.read(80).decode(encoding).strip()
        header['start_date'] = f.read(8).decode(encoding).strip()
        header['start_time'] = f.read(8).decode(encoding).strip()
        header['header_bytes'] = int(f.read(8).decode(encoding).strip())
        header['reserved'] = f.read(44).decode(encoding).strip()
        header['n_data_records'] = int(f.read(8).decode(encoding).strip())
        header['duration_data_record'] = float(f.read(8).decode(encoding).strip())
        header['n_channels'] = int(f.read(4).decode(encoding).strip())

        n = header['n_channels']
        channel_fields = {
            'channel': [],
            'transducer_type': [],
            'dimension': [],
            'physical_min': [],
            'physical_max': [],
            'digital_min': [],
            'digital_max': [],
            'prefiltering': [],
            'samples_per_record': [],
            'reserved': [],
        }
        for key in channel_fields:
            length = {
                'channel': 16,
                'transducer_type': 80,
                'dimension': 8,
                'physical_min': 8,
                'physical_max': 8,
                'digital_min': 8,
                'digital_max': 8,
                'prefiltering': 80,
                'samples_per_record': 8,
                'reserved': 32,
            }[key]
            channel_fields[key] = [f.read(length).decode(encoding).strip() for _ in range(n)]
        header.update(channel_fields)

        dur = header['duration_data_record']
        sf_list = []
        for s in header['samples_per_record']:
            try:
                sf = float(s) / dur
                sf_list.append(str(int(sf)) if sf == int(sf) else str(sf))
            except (ValueError, ZeroDivisionError):
                sf_list.append(s)  # fall back to the raw field if non-numeric or zero duration
        header['sampling_frequency'] = sf_list
    return header


def extract_filter_value(s, tag):
    """Value of a hardware filter written in the EDF 'prefiltering' field, e.g. 'HP:0.3Hz LP:35Hz'."""
    if pd.isna(s):
        return None
    match = re.search(rf'{tag}[:\s]*([\d\.]+)\s*', s, re.IGNORECASE)
    return float(match.group(1)) if match else None


def check_anonymization(patient_id, file_stem):
    """
    Inspect the EDF+ 'Local Patient ID' field for a real patient name.
    EDF+ format: 'code sex birthdate name' (space-separated).
    Compumedics encodes the name as 'LASTNAME_FIRSTNAME'; anonymized = 'X_X'.
    The name subfield (4th token onward) is isolated, placeholder chars
    (X/x/_ and whitespace) are stripped; anything remaining is a real name.
    Filename cross-check: each name token with >=3 chars is searched in the
    file stem (case-insensitive) to detect PII leaking into the file name.
    """
    parts = str(patient_id).split()
    if len(parts) >= 4:
        name_subfield = ' '.join(parts[3:])
        id_format = 'edf+'
    else:
        name_subfield = str(patient_id).strip()
        id_format = 'non-standard'
    cleaned = re.sub(r'[Xx_,;\s]', '', name_subfield)
    header_anonymized = (cleaned == '')
    name_in_filename = False
    if not header_anonymized:
        stem_low = file_stem.lower()
        for token in re.split(r'[_\s]+', name_subfield):
            if len(token) >= 3 and token.lower() in stem_low:
                name_in_filename = True
                break
    warning = ''
    if not header_anonymized:
        if name_in_filename:
            warning = 'PII in header AND file name'
        else:
            warning = 'header NOT anonymized (file name looks clean)'
    return {
        'patient_id'        : str(patient_id).strip(),
        'name_subfield'     : name_subfield,
        'patient_id_format' : id_format,
        'header_anonymized' : header_anonymized,
        'name_in_filename'  : name_in_filename,
        'anon_warning'      : warning,
    }


# Tool 1 flags an EEG channel whose exported dynamic range (|physical min| + |physical max|, µV) is at or
# below this value: a ±250 µV range clips large slow waves and movement artefacts.
DYNAMIC_RANGE_THRESHOLD_UV = 500.0


def header_channel_table(header):
    """One row per channel of the header, with tool 1's derived columns (lifted from its inspection loop):
    res_theoretical = (|physical_min| + |physical_max|) / 2^16 (EDF stores 16-bit samples), in µV when the
    dimension is mV; highpass / lowpass / notch read from the prefiltering field."""
    df = pd.DataFrame({k: header[k] for k in ('channel', 'transducer_type', 'dimension', 'physical_min',
                                              'physical_max', 'digital_min', 'digital_max', 'prefiltering',
                                              'samples_per_record', 'sampling_frequency')})
    df['res_theoretical'] = (abs(pd.to_numeric(df['physical_min'])) + abs(pd.to_numeric(df['physical_max']))) / pow(2, 16)
    df.loc[df['dimension'].str.contains('mv', case=False, na=False), 'res_theoretical'] *= 1000
    df['lowpass'] = df['prefiltering'].apply(lambda x: extract_filter_value(x, 'LP'))
    df['highpass'] = df['prefiltering'].apply(lambda x: extract_filter_value(x, 'HP'))
    df['notch'] = df['prefiltering'].apply(lambda x: extract_filter_value(x, 'NOTCH'))
    return df


# ---------------------------------------------------------------------------------------------------------
# Channel types (detect_channel_types from 0_live_explore_1file; detect_context_channels from
# 2_select&remap_channels_edf, Section 3)
# ---------------------------------------------------------------------------------------------------------
# Anchored full 10-10 system + mastoid / auricular references (M1/M2, A1/A2, as in tools 1 and 2) + older
# 10-20 temporal labels (T3/T4/T5/T6) + literal 'EEG'. Since 2026-12-10 also the extended rows of high-density caps
# (F9-F12, FT9-FT12, T9/T10, TP9-TP12, P9-P12, AF9/AF10, PO9/PO10, O9/O10, I1/I2, Iz, Nz: the open ANPHY database writes
# TP10 or F11 with no transducer type); tool 1's COMMON_EEG_label (three copies) gained the same names.
KNOWN_EEG_CHANNEL_RE = (
    r'\bFp1\b|\bFpz\b|\bFp2\b|\bAF7\b|\bAF3\b|\bAFz\b|\bAF4\b|\bAF8\b|\bF7\b|\bF5\b|\bF3\b|\bF1\b'
    r'|\bFz\b|\bF2\b|\bF4\b|\bF6\b|\bF8\b|\bFT7\b|\bFC5\b|\bFC3\b|\bFC1\b|\bFCz\b|\bFC2\b|\bFC4\b'
    r'|\bFC6\b|\bFT8\b|\bT7\b|\bC5\b|\bC3\b|\bC1\b|\bCz\b|\bC2\b|\bC4\b|\bC6\b|\bT8\b|\bTP7\b|\bCP5\b'
    r'|\bCP3\b|\bCP1\b|\bCPz\b|\bCP2\b|\bCP4\b|\bCP6\b|\bTP8\b|\bP7\b|\bP5\b|\bP3\b|\bP1\b|\bPz\b'
    r'|\bP2\b|\bP4\b|\bP6\b|\bP8\b|\bPO7\b|\bPO5\b|\bPO3\b|\bPOz\b|\bPO4\b|\bPO6\b|\bPO8\b|\bO1\b'
    r'|\bOz\b|\bO2\b|\bM1\b|\bM2\b|\bA1\b|\bA2\b|\bT3\b|\bT4\b|\bT5\b|\bT6\b|EEG'
    r'|\bAF9\b|\bAF10\b|\bF9\b|\bF10\b|\bF11\b|\bF12\b|\bFT9\b|\bFT10\b|\bFT11\b|\bFT12\b|\bT9\b|\bT10\b'
    r'|\bTP9\b|\bTP10\b|\bTP11\b|\bTP12\b|\bP9\b|\bP10\b|\bP11\b|\bP12\b|\bPO9\b|\bPO10\b|\bO9\b|\bO10\b'
    r'|\bI1\b|\bI2\b|\bIz\b|\bNz\b'
)
# Tool 2's scan (2026-12-10): a channel name that IS an electrode of the 10-10 / 10-05 system, one or two digits (the
# extended rows above), or a mastoid / auricular reference, or a common EOG label, with an optional 'EEG ' prefix and an
# optional reference suffix ('-Ref', '-M2', '-A1', or a bare '-'): what tool 2's renaming strips. Anchored on the whole
# name, so 'SpO2', 'PTT', 'Pulse' or 'RCC1' never pass. An electrode outside the system (the face's SO1 or ZY1 in ANPHY)
# is not EEG. Every name the former rule of the notebook (one digit, nothing around it) accepted still passes.
EEG_LABEL_RE = (
    r'(?i)^\s*(?:EEG[\s_-]+)?'
    r'(?:Fp[12z]|Nz|Iz|I[12]|(?:AF|FT|FC|CP|TP|PO|F|T|C|P|O)(?:[0-9]{1,2}|z)|M[12]|A[12]'
    r'|LOC|ROC|E[12]|EOG[_\s]?[LRlr]?)'
    r'(?:[\s_-]*(?:REF|M[12]|A[12]))?[\s_-]*$'
)
# A bipolar EOG recorded on one channel, one pair of electrodes: horizontal (the two outer canthi) or vertical (above
# and below one eye). hEOG, HEOG, H-EOG, EOG-H, and HEO / VEO, the names of a Neuroscan amplifier's bipolar inputs.
HEOG_NAME_RE = r'^(H[-_ ]?EOG?|EOG[-_ ]?H)$'
VEOG_NAME_RE = r'^(V[-_ ]?EOG?|EOG[-_ ]?V)$'
# The eye of a one-electrode EOG read in its name (AASM: E1 below the left outer canthus, E2 above the right one): E1, LOC,
# left, EOG1, EOG L, L-EOG for the left eye, the same with 2 / R for the right. The 1 / L / R stands alone ('EOG-Ref' and
# 'EOG12' say no side). Since 2026-12-10: the ANPHY database names them EOG1 / EOG2.
EOG_LEFT_NAME_RE = r'E1|LOC|left|gauche|EOG[\s_-]*(?:1|L)(?![0-9a-z])|(?<![a-z])L[\s_-]*EOG'
EOG_RIGHT_NAME_RE = r'E2|ROC|right|droit|EOG[\s_-]*(?:2|R)(?![0-9a-z])|(?<![a-z])R[\s_-]*EOG'


def detect_channel_types(channels, transducers):
    """Classify each channel as EEG / EOG / EMG / ECG / other from name + transducer type.
    EOG: transducer~EOG or name~eog (or the bipolar HEO / VEO). EMG: transducer~EMG or name~emg|chin|menton.
    ECG: transducer~ECG or name~ecg. EEG: known 10-10 name or transducer EEG/AGAGCL,
    excluding anything already matched as eog/ecg/emg. Returns dict name -> type."""
    types = {}
    for ch, td in zip(channels, transducers):
        td = td or ''
        is_eog = bool(re.search(r'EOG', td, re.I)) or bool(re.search(r'eog|^[HV]EO$', ch.strip(), re.I))
        is_emg = bool(re.search(r'EMG', td, re.I)) or bool(re.search(r'emg|chin|menton', ch, re.I))
        is_ecg = bool(re.search(r'ECG|EKG', td, re.I)) or bool(re.search(r'ecg|ekg', ch, re.I))
        is_eeg = (bool(re.search(r'\bEEG\b|\bAGAGCL ELECTRODE\b', td, re.I))
                  or bool(re.search(KNOWN_EEG_CHANNEL_RE, ch, re.I)))
        if is_eog:
            types[ch] = 'EOG'
        elif is_emg:
            types[ch] = 'EMG'
        elif is_ecg:
            types[ch] = 'ECG'
        elif is_eeg:
            types[ch] = 'EEG'
        else:
            types[ch] = 'other'
    return types


def detect_context_channels(df_sub):
    """Guess EOG-left/right, horizontal / vertical bipolar EOG, EMG and ECG channels from the scanned header dataframe of
    one configuration's participants. Follows the toolkit convention 'transducer type OR channel
    name' but works on the header scan (tool 2 never loads signal). Tolerant of a missing
    'transducer_type' column (name-only then).
    The names are taken in alphabetical order (the order of tool 2's menus), never in the order of the file: two
    configurations holding the same names get the same guess (ANPHY: EOG1 before EOG2 in one recording, after it in the
    28 others, and the first recording of each configuration decided which eye was left)."""
    chans = sorted(dict.fromkeys(df_sub['channel'].tolist()))
    if 'transducer_type' in df_sub.columns:
        trans = dict(zip(df_sub['channel'], df_sub['transducer_type'].astype(str)))
    else:
        trans = {}
    def td(ch):
        return trans.get(ch, '') or ''
    eog_h = next((c for c in chans if re.search(HEOG_NAME_RE, c.strip(), re.I)), None)
    eog_v = next((c for c in chans if re.search(VEOG_NAME_RE, c.strip(), re.I)), None)
    # a bipolar EOG is never taken for one eye: hEOG and vEOG would otherwise fill EOG left / right in file order
    eog = [c for c in chans if c not in (eog_h, eog_v)
           and (re.search(r'\bEOG\b', td(c), re.I)
                or re.search(r'LOC|ROC|\bE1\b|\bE2\b|eog', c, re.I))]
    eog_left  = next((c for c in eog if re.search(EOG_LEFT_NAME_RE, c, re.I)), None)
    eog_right = next((c for c in eog if re.search(EOG_RIGHT_NAME_RE, c, re.I)), None)
    for c in eog:
        if c in (eog_left, eog_right):
            continue
        if eog_left is None:
            eog_left = c
        elif eog_right is None:
            eog_right = c
    emg = next((c for c in chans
                if re.search(r'\bEMG\b', td(c), re.I)
                or re.search(r'emg|chin|menton', c, re.I)), None)
    ecg = next((c for c in chans
                if re.search(r'\bE[CK]G\b', td(c), re.I)
                or re.search(r'ecg|ekg', c, re.I)), None)
    return {'eog_left': eog_left, 'eog_right': eog_right, 'eog_horizontal': eog_h, 'eog_vertical': eog_v,
            'emg': emg, 'ecg': ecg}


# ---------------------------------------------------------------------------------------------------------
# Configuration files (lenient JSON loader shared by tools 0, 2, 4)
# ---------------------------------------------------------------------------------------------------------
def load_json_lenient(path):
    """Parse JSON strictly; on failure, repair a single trailing comma before }/] and retry."""
    text = Path(path).read_text(encoding='utf-8')
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = re.sub(r',(\s*[}\]])', r'\1', text)
        return json.loads(repaired)


def participant_config(config, file_id):
    """The entry of remap_reref_persubject.json (tool 2) for one recording, matched on the file name stem
    with os.path.normcase on both sides (tool 0 rule). None when the participant is not in the file."""
    key = next((k for k in config if os.path.normcase(k) == os.path.normcase(file_id)), None)
    return None if key is None else config[key]


# ---------------------------------------------------------------------------------------------------------
# MNE reading helpers (from 7_preprocessing_voila / 6_quality_overview_voila)
# ---------------------------------------------------------------------------------------------------------
def drop_suffix_duplicates(raw):
    """Keep only the -0 variant when MNE creates -0/-1 duplicates for repeated channel names."""
    groups = {}
    for ch in raw.ch_names:
        if ch.endswith('-0') or ch.endswith('-1'):
            base = ch.rsplit('-', 1)[0]
            groups.setdefault(base, []).append(ch)
    to_drop = []
    for base, ch_list in groups.items():
        if any(c.endswith('-0') for c in ch_list):
            to_drop.extend(c for c in ch_list if not c.endswith('-0'))
    if to_drop:
        raw.drop_channels(to_drop)
    return raw, to_drop


def adapt_remap_dict_to_suffixes(raw, remap_dict):
    """Handle MNE's -0 suffix when the remap config uses the base channel name."""
    ch_set = set(raw.ch_names)
    new_remap = {}
    for base_label, target in remap_dict.items():
        if base_label in ch_set:
            new_remap[base_label] = target
        elif f'{base_label}-0' in ch_set:
            new_remap[f'{base_label}-0'] = target
    return new_remap


def get_phys_bounds_uV(extras, ch_idx):
    """Reconstruct physical_min/max (µV) from MNE _raw_extras (MNE 1.9 stores physical_max + offset).
    physical_max/offset are in the channel's native EDF unit (uV, mV, V...); extras['units'] is the
    multiplier to volts (1e-6 uV, 1e-3 mV, 1.0 V), so * units * 1e6 converts to uV to match get_data()*1e6.
    Without it an mV channel (EOG/EMG/ECG, physical_max=1.0 mV) gets a 1 uV bound and flags ~100% of samples."""
    to_uV = float(extras['units'][ch_idx]) * 1e6
    phys_max = float(extras['physical_max'][ch_idx]) * to_uV
    offset = float(extras['offsets'][ch_idx]) * to_uV
    return -phys_max + 2 * offset, phys_max


def phys_bounds_for_remap(edf_path, remap):
    """Tool 6's 'physical bounds before channel manipulation' (lines of its load block), from the header only:
    ({original channel name: (phys_min_uV, phys_max_uV)}, {harmonised name: original name}), the two dicts
    quality_lib.compute_channel_metrics takes for bounds_pct. Same read as tool 6 (`include=` the original
    names of the tool-2 remap). Tool 6 keeps its own copy of these lines until it reads the EDF through this
    library (plan phase 8): its Curry generator replaces that load block. A BrainVision recording declares no physical
    range: no bounds at all (so no bounds_pct), the channels known by their original names."""
    import recording_lib   # here, not at the top: recording_lib imports this module
    if recording_lib.file_format(edf_path) != 'edf':
        return {}, {new: orig for orig, new in remap.items()}
    raw = mne.io.read_raw_edf(str(edf_path), preload=False, encoding='latin-1', include=list(remap.keys()),
                              verbose=False)
    extras = raw._raw_extras[0]
    phys_bounds_by_name = {}
    for idx, ch in enumerate(raw.ch_names):
        base = ch.rsplit('-', 1)[0] if (ch.endswith('-0') or ch.endswith('-1')) else ch
        phys_bounds_by_name[base] = get_phys_bounds_uV(extras, idx)
    raw, _ = drop_suffix_duplicates(raw)
    remap_adapted = adapt_remap_dict_to_suffixes(raw, remap)
    final_to_orig = {}
    for orig, new in remap_adapted.items():
        base = orig.rsplit('-', 1)[0] if (orig.endswith('-0') or orig.endswith('-1')) else orig
        final_to_orig[new] = base
    return phys_bounds_by_name, final_to_orig


def read_eeg_raw(edf_path, remap):
    """Tool 7's EEG read ([load] + [B]): `include=` evaluated AT READ TIME with the original names of the
    tool-2 remap (excludes faster off-montage channels, which avoids MNE's partial-read AssertionError and
    keeps the native EEG rate), suffix duplicates dropped, channels renamed to their harmonised names, then
    the data loaded. Returns the preloaded Raw (no re-reference, no filter). Any format (recording_lib.read_raw: the
    online reference of a BrainVision recording is recreated when the remap names it)."""
    import recording_lib   # here, not at the top: recording_lib imports this module
    raw = recording_lib.read_raw(edf_path, include=list(remap.keys()))
    raw, _ = drop_suffix_duplicates(raw)
    raw.rename_channels(adapt_remap_dict_to_suffixes(raw, remap))
    # every channel of the montage as EEG, as an EDF read types them (tool 7 does the same): a BrainVision reader types a
    # channel without a position (an eye electrode on an EEG input) as misc
    not_eeg = {ch: 'eeg' for ch, t in zip(raw.ch_names, raw.get_channel_types()) if t != 'eeg'}
    if not_eeg:
        raw.set_channel_types(not_eeg, on_unit_change='ignore', verbose=False)
    raw.load_data()
    recording_lib.check_finite(raw)   # samples that are not numbers (NaN, infinite): a damaged file, raises
    return raw


# ---------------------------------------------------------------------------------------------------------
# Recordings (the companion suffixes are counted and chosen by study_files_lib)
# ---------------------------------------------------------------------------------------------------------
def list_edf_files(folder):
    """Every .edf under `folder` (recursive), macOS '._' shadow files excluded, sorted."""
    return [f for f in sorted(Path(folder).rglob('*')) if f.suffix.lower() == '.edf' and not f.name.startswith('._')]


# ---------------------------------------------------------------------------------------------------------
# Hypnogram (7_preprocessing_voila)
# ---------------------------------------------------------------------------------------------------------
def load_hypno_labels(path):
    """One stage label per 30 s epoch, as tool 7 reads it."""
    return np.loadtxt(str(path), dtype=str).astype('<U10')


def hypno_length_status(n_hyp, n_epochs):
    """Tool 7's length rule between a hypnogram and the complete 30 s epochs of the signal:
    'ok' (equal), 'trim' (one extra score: the recording ends mid-epoch, the last score is dropped),
    'mismatch' (anything else: tool 7 skips the participant)."""
    n_over = n_hyp - n_epochs
    if n_over == 0:
        return 'ok'
    if 0 < n_over <= 1:
        return 'trim'
    return 'mismatch'


def mid_recording_unscored(labels):
    """Tool 3's Scan rule (3_remap_hypno_voila): the unscored '?' epochs more than 10 epochs away from both
    ends of the night. A '?' at the very start or end is lights-off / lights-on; one in the middle of the
    night is an epoch the scorer skipped, to look at. Returns their 0-based indices."""
    hypno = np.asarray(labels)
    q_idx = np.where(hypno == '?')[0]
    return [int(i) for i in q_idx if i > 10 and i < len(hypno) - 10]


# ---------------------------------------------------------------------------------------------------------
# Scored events (from 5_compute_sleep_macrostructure_voila: tool 7's TXT -> CSV -> XML chain, plus the
# additive Desaturation column of the XML parser)
# ---------------------------------------------------------------------------------------------------------
_TXT_DUR_RE = re.compile(r'^(\d+):(\d+(?:\.\d+)?)$')   # duration column "M:SS" or "M:SS.s"


def read_edf_start_datetime(edf_path):
    """Read the EDF recording-start datetime from the fixed header (offset 168 = date
    'dd.mm.yy', 176 = time 'hh.mm.ss'), applying the EDF 2-digit-year clipping
    (00-84 -> 20xx, 85-99 -> 19xx). Header-only read; returns a datetime or None on failure."""
    try:
        with open(edf_path, 'rb') as f:
            f.seek(168)
            date_str = f.read(8).decode('ascii', 'replace').strip()   # dd.mm.yy
            time_str = f.read(8).decode('ascii', 'replace').strip()   # hh.mm.ss
        dd, mm, yy = (int(x) for x in date_str.split('.'))
        hh, mi, ss = (int(x) for x in time_str.split('.'))
        year = 2000 + yy if yy <= 84 else 1900 + yy
        return datetime.datetime(year, mm, dd, hh, mi, ss)
    except Exception:
        return None


def read_start_datetime(path):
    """The start of a recording of any format (recording_lib.read_start_datetime): the EDF header, the .vmrk of a
    BrainVision recording or the .dpo of a Curry one, None when unknown or when the recording was paused (its clock no
    longer follows the samples)."""
    import recording_lib   # here, not at the top: recording_lib imports this module
    return recording_lib.read_start_datetime(path)


def event_companion_paths(edf_path, txt_suffix='_ScoredEvents_Export.txt', csv_suffix='_event_xml.csv', xml=True):
    """Return (txt_path_or_None, csv_path_or_None, xml_path_or_None) for an EDF stem. A kind the study declares absent
    in tool 4 (suffix None, xml=False: study_files_lib.declared_event_files) is not looked for."""
    edf_path = Path(edf_path)
    txt = edf_path.with_name(f'{edf_path.stem}{txt_suffix}') if txt_suffix else None
    txt = txt if txt is not None and txt.exists() else None
    csv = edf_path.with_name(f'{edf_path.stem}{csv_suffix}') if csv_suffix else None
    csv = csv if csv is not None and csv.exists() else None
    xml_path = None
    for cand in ((f'{edf_path.name}.XML', f'{edf_path.name}.xml') if xml else ()):
        p = edf_path.with_name(cand)
        if p.exists():
            xml_path = p
            break
    return txt, csv, xml_path


def _events_df_from_txt(txt_path, rec_start):
    """Parse a Compumedics/Curry French text export (*_ScoredEvents_Export.txt)
    -> DataFrame Name/Start/Duration (seconds), or None. Comma-separated, no header, columns:
        HH:MM:SS , epoch# , stage_FR , event_label_FR , M:SS[.s] , - , - , position
    Encoding varies (UTF-16 with BOM on some exports, UTF-8/ANSI on others) -> the BOM is sniffed.
    Clock times are converted to seconds-from-recording-start (with midnight rollover) using rec_start."""
    raw = Path(txt_path).read_bytes()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = raw.decode('utf-16')
    else:
        text = raw.decode('utf-8', errors='replace')
    rec_date = rec_start.date()
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 5:
            continue
        name = parts[3]
        try:
            hh, mm, ss = parts[0].split(':')   # hours may be single-digit
            clock_t = datetime.time(int(hh), int(mm), int(ss))
        except (ValueError, TypeError):
            continue
        event_dt = datetime.datetime.combine(rec_date, clock_t)
        # events recorded after midnight fall on the next calendar day
        if (rec_start - event_dt).total_seconds() > 3600:
            event_dt += datetime.timedelta(days=1)
        start_sec = (event_dt - rec_start).total_seconds()
        m = _TXT_DUR_RE.match(parts[4])
        dur_sec = int(m.group(1)) * 60 + float(m.group(2)) if m else 0.0
        rows.append((name, start_sec, dur_sec))
    if not rows:
        return None
    return pd.DataFrame(rows, columns=['Name', 'Start', 'Duration'])


def _events_df_from_csv(csv_path):
    """Parse a Compumedics event CSV -> DataFrame Name/Start/Duration, or None."""
    df = pd.read_csv(str(csv_path))
    cols = {c.lower(): c for c in df.columns}
    if 'name' in cols and 'start' in cols and 'duration' in cols:
        return df.rename(columns={cols['name']: 'Name', cols['start']: 'Start',
                                  cols['duration']: 'Duration'})[['Name', 'Start', 'Duration']]
    return None


def _events_df_from_xml(xml_path):
    """Parse the <ScoredEvents> of a Profusion CMPStudyConfig .edf.XML
    -> DataFrame Name/Start/Duration (seconds) + Desaturation (depth in %, NaN when the
    event has no <Desaturation> child - only SpO2 desaturations carry one), or None.
    Tool 7's parser plus the additive Desaturation column (needed by the ODI threshold)."""
    root = ET.parse(str(xml_path)).getroot()
    rows = []
    for se in root.iter('ScoredEvent'):
        name_el = se.find('Name')
        if name_el is None or name_el.text is None:
            continue
        start_el = se.find('Start')
        dur_el = se.find('Duration')
        desat_el = se.find('Desaturation')
        start = float(start_el.text) if (start_el is not None and start_el.text) else np.nan
        dur = float(dur_el.text) if (dur_el is not None and dur_el.text) else np.nan
        try:
            desat = float(desat_el.text) if (desat_el is not None and desat_el.text) else np.nan
        except ValueError:
            desat = np.nan
        rows.append((name_el.text.strip(), start, dur, desat))
    if not rows:
        return None
    return pd.DataFrame(rows, columns=['Name', 'Start', 'Duration', 'Desaturation'])


def _events_df_from_manual(manual_path):
    """Read a tool-8 manual-annotation table ({stem}_manual_events.tsv: type / onset_s / duration_s,
    written by the reviewer in tool 8's navigator) -> the same Name/Start/Duration DataFrame as the
    scored companions, or None. These labels are ALREADY canonical (see augment_remap_for_manual)."""
    df = pd.read_csv(manual_path, sep='\t')
    if not {'type', 'onset_s'}.issubset(df.columns):
        return None
    out = pd.DataFrame({'Name': df['type'].astype(str),
                        'Start': pd.to_numeric(df['onset_s'], errors='coerce'),
                        'Duration': (pd.to_numeric(df['duration_s'], errors='coerce')
                                     if 'duration_s' in df.columns else np.nan),
                        'Source': 'manual'})   # tags the rows augment_remap_for_manual may map by identity
    out = out[out['Start'].notna()]
    return out if len(out) else None


def augment_remap_for_manual(event_remap, events_df):
    """Manual annotations already carry a CANONICAL label (tool 8 offers the canonical vocabulary), but
    compute_event_epoch_mask maps every name through event_remap.get(name) and would drop them as
    unknown. Return a copy of the remap with an identity entry per manual label. ONLY the rows tagged
    Source == 'manual' are treated this way: a SCORED label missing from the remap stays unmapped on
    purpose (the user chose not to map it in tool 4). The event_remap.json file itself is never
    rewritten — this lives in memory, for this run only."""
    if events_df is None or not len(events_df) or 'Source' not in events_df.columns:
        return event_remap
    out = dict(event_remap)
    manual = events_df[events_df['Source'].astype(str) == 'manual']
    for name in manual['Name'].astype(str).unique():
        out.setdefault(name, name)
    return out


def load_events(edf_path, txt_suffix='_ScoredEvents_Export.txt', csv_suffix='_event_xml.csv',
                manual_suffix='_manual_events.tsv', include_manual=False, xml=True, warn=None):
    """Load scored events next to the EDF, TXT-first then CSV then *.edf.XML fallback.
    Returns (DataFrame Name/Start/Duration in seconds, source) with source in
    {'txt', 'csv', 'xml'}, or (None, None) when no usable event companion is found.
    The .txt onsets need the recording-start datetime (read_start_datetime), so a .txt present
    without a usable start datetime is skipped in favour of the CSV/XML companions.
    A kind the study declares absent (suffix None, xml=False) is not looked for (event_companion_paths).

    A companion found but not used (unreadable, no event in it, a .txt without a recording start) is never
    skipped silently: one line per recording names the file, why, and what was read instead, given to
    `warn` (a tool's log) or, without it, to the logging module. Nothing is said when every file found is read.

    With include_manual=True the tool-8 manual annotations ({stem}_manual_events.tsv) are APPENDED to
    whichever scored source won the priority chain (source tag e.g. 'csv+manual'), or used alone when
    there is no scored companion at all ('manual'). They are an ADDITION to the scored corpus, never an
    alternative source, so the priority chain above is untouched. Default False -> byte-identical to the
    pre-annotation tool."""
    txt, csv, xml = event_companion_paths(edf_path, txt_suffix, csv_suffix, xml)
    df, source = None, None
    skipped = []   # one '<file> <why>' per companion found but not used
    if txt is not None:
        rec_start = read_start_datetime(edf_path)
        if rec_start is None:
            skipped.append(f'{txt.name} not read: the recording start is unknown (or the recording was paused)')
        else:
            try:
                d = _events_df_from_txt(txt, rec_start)
                if d is not None:
                    df, source = d, 'txt'
                else:
                    skipped.append(f'{txt.name}: no event line in the expected format')
            except Exception as exc:
                skipped.append(f'{txt.name} unreadable ({type(exc).__name__}: {exc})')
    if df is None and csv is not None:
        try:
            d = _events_df_from_csv(csv)
            if d is not None:
                df, source = d, 'csv'
            else:
                skipped.append(f'{csv.name}: no Name / Start / Duration columns')
        except Exception as exc:
            skipped.append(f'{csv.name} unreadable ({type(exc).__name__}: {exc})')
    if df is None and xml is not None:
        try:
            d = _events_df_from_xml(xml)
            if d is not None:
                df, source = d, 'xml'
            else:
                skipped.append(f'{xml.name}: no <ScoredEvent>')
        except Exception as exc:
            skipped.append(f'{xml.name} unreadable ({type(exc).__name__}: {exc})')
    message = ''
    if skipped:
        used = {'txt': txt, 'csv': csv, 'xml': xml}.get(source)
        message = '; '.join(skipped) + (f': events read from {used.name} instead' if used is not None
                                        else ': no scored event read')
    if include_manual:
        # Tool-8 annotations are ADDED to whatever the chain above found (never a replacement).
        manual_path = Path(edf_path).with_name(f'{Path(edf_path).stem}{manual_suffix}')
        if manual_path.exists():
            try:
                m = _events_df_from_manual(manual_path)
                if m is not None:
                    df = m if df is None else pd.concat([df, m], ignore_index=True)
                    source = 'manual' if source is None else f'{source}+manual'
            except Exception as exc:
                # a broken annotation file must never cost us the scored events
                manual_msg = (f'{manual_path.name} unreadable ({type(exc).__name__}: {exc}): '
                              f'the manual annotations are left out')
                message = f'{message}; {manual_msg}' if message else manual_msg
    if message:
        if warn is None:
            import logging
            warn = logging.getLogger(__name__).warning
        warn(message)
    if df is None:
        return None, None
    return df, source


def load_event_file(path, recording_path):
    """One scored-event file chosen by hand (tool 0's menu), read by its kind: a text export (.txt, its clock times
    placed with the start of `recording_path`), a CSV (.csv) or a Profusion XML (.xml). Returns (DataFrame
    Name/Start/Duration in seconds, source) like load_events, or (None, None): a .txt without a usable recording start
    (e.g. a paused BrainVision recording), another kind of file."""
    path = Path(path)
    kind = path.suffix.lower()
    df = None
    if kind == '.txt':
        rec_start = read_start_datetime(recording_path)
        df = _events_df_from_txt(path, rec_start) if rec_start is not None else None
    elif kind == '.csv':
        df = _events_df_from_csv(path)
    elif kind == '.xml':
        df = _events_df_from_xml(path)
    return (df, kind[1:]) if df is not None else (None, None)


def load_event_remap(path):
    """Lenient loader for event_remap.json (strict parse, then repair one trailing comma
    before a closing } or ]). Returns {raw_label: canonical_label_or_None}."""
    with open(path, encoding='utf-8') as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(re.sub(r',(\s*[}\]])', r'\1', text))


# ---------------------------------------------------------------------------------------------------------
# Context channels (7_preprocessing_voila, block [H]: the EOG / EMG / ECG companion of the EEG epochs)
# ---------------------------------------------------------------------------------------------------------
# eog_left / eog_right: one electrode per eye; eog_horizontal / eog_vertical: one bipolar channel per pair (tool 2)
CONTEXT_ROLES = ('eog_left', 'eog_right', 'eog_horizontal', 'eog_vertical', 'emg', 'ecg')
CONTEXT_ROLE_TYPE = {'eog_left': 'eog', 'eog_right': 'eog', 'eog_horizontal': 'eog', 'eog_vertical': 'eog',
                     'emg': 'emg', 'ecg': 'ecg'}
CONTEXT_ROLE_LABEL = {'eog_left': 'EOG-L', 'eog_right': 'EOG-R', 'eog_horizontal': 'hEOG', 'eog_vertical': 'vEOG',
                      'emg': 'EMG', 'ecg': 'ECG'}


def context_gain(cfg_entry):
    """Tool 2's `context_gain` block: {role: divide by}, for a context channel recorded through an input with its own gain
    that the file does not declare (an auxiliary input behind an adapter such as BIP2AUX, gain 100, reads 100 times too
    large). Only the roles that have a context channel and a factor other than 1 (a factor that is not a positive number
    is ignored); {} without the block. Every tool that reads a context channel divides it by this factor first, before
    any derivation."""
    ctx = (cfg_entry or {}).get('context_channels') or {}
    gains = {}
    for role, value in ((cfg_entry or {}).get('context_gain') or {}).items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if ctx.get(role) and value > 0 and value != 1:
            gains[role] = value
    return gains


def context_divisors(cfg_entry):
    """context_gain by channel: {name in the recording: divide by}."""
    ctx = (cfg_entry or {}).get('context_channels') or {}
    return {ctx[role]: value for role, value in context_gain(cfg_entry).items()}


def read_context_raw(edf_path, ctx_map, eeg_sfreq, cfg_entry=None):
    """The declared context channels ({role: original EDF name}, tool 2's `context_channels` block), read
    like tool 7 does: include= at read time, renamed to their role labels (EOG-L / EOG-R / hEOG / vEOG / EMG /
    ECG), resampled to the EEG rate, then filtered for DISPLAY per role (AASM-like: EOG band-pass 0.3-35 Hz,
    EMG high-pass 10 Hz, ECG band-pass 0.5-40 Hz). Returns the Raw, or None when no declared channel is
    in the file. Any format; given tool 2's entry `cfg_entry`, a channel is first divided by tool 2's factor
    (context_gain), and an EOG of one eye recorded against a BrainVision online reference gets tool 2's reference,
    like the EEG it is shown under (recording_lib.eog_reference). A bipolar hEOG / vEOG holds no reference term: as
    recorded."""
    import recording_lib   # here, not at the top: recording_lib imports this module
    orig_to_role = {}
    for _role in CONTEXT_ROLES:
        _orig = (ctx_map or {}).get(_role)
        if _orig:
            orig_to_role[_orig] = _role
    if not orig_to_role:
        return None
    eog = {CONTEXT_ROLE_LABEL[r]: o for o, r in orig_to_role.items() if r in ('eog_left', 'eog_right')}
    refs = recording_lib.eog_reference(edf_path, cfg_entry, eog, False)[0] if cfg_entry and eog else {}
    inverse = {target: orig for orig, target in ((cfg_entry or {}).get('remap') or {}).items()}
    ref_orig = [inverse[h] for h in dict.fromkeys(h for r in refs.values() for h in r) if h in inverse]
    ctx_probe = recording_lib.read_raw(edf_path, include=list(orig_to_role.keys()) + ref_orig)
    ctx_probe, _ = drop_suffix_duplicates(ctx_probe)
    present = [o for o in orig_to_role if o in ctx_probe.ch_names]
    if not present:
        return None
    ctx_raw = ctx_probe.pick(present + [o for o in ref_orig if o in ctx_probe.ch_names and o not in present])
    ctx_raw.load_data()
    recording_lib.check_finite(ctx_raw)   # samples that are not numbers (NaN, infinite): a damaged file, raises
    for orig, value in context_divisors(cfg_entry).items():
        if orig in present:
            ctx_raw.apply_function(lambda x, value=value: x / value, picks=[orig], channel_wise=True)
    for label, ref in refs.items():
        ref_present = [inverse[h] for h in ref if inverse[h] in ctx_raw.ch_names]
        if eog[label] in present and ref_present:
            mean_ref = ctx_raw.get_data(picks=ref_present).mean(axis=0)
            ctx_raw.apply_function(lambda x: x - mean_ref, picks=[eog[label]], channel_wise=True)
    references_read = [ch for ch in ctx_raw.ch_names if ch not in present]
    if references_read:
        ctx_raw.drop_channels(references_read)
    ctx_raw.rename_channels({o: CONTEXT_ROLE_LABEL[orig_to_role[o]] for o in present})
    ctx_raw.set_channel_types(
        {CONTEXT_ROLE_LABEL[orig_to_role[o]]: CONTEXT_ROLE_TYPE[orig_to_role[o]] for o in present},
        on_unit_change='ignore', verbose=False)
    if not np.isclose(ctx_raw.info['sfreq'], eeg_sfreq):
        ctx_raw.resample(eeg_sfreq, npad='auto', verbose=False)
    _nyq = ctx_raw.info['sfreq'] / 2.0
    _eog = [CONTEXT_ROLE_LABEL[orig_to_role[o]] for o in present if CONTEXT_ROLE_TYPE[orig_to_role[o]] == 'eog']
    _emg = [CONTEXT_ROLE_LABEL[orig_to_role[o]] for o in present if orig_to_role[o] == 'emg']
    _ecg = [CONTEXT_ROLE_LABEL[orig_to_role[o]] for o in present if orig_to_role[o] == 'ecg']
    if _eog:
        ctx_raw.filter(0.3, min(35.0, _nyq - 0.5), picks=_eog, verbose=False)
    if _emg:
        ctx_raw.filter(10.0, None, picks=_emg, verbose=False)
    if _ecg:
        ctx_raw.filter(0.5, min(40.0, _nyq - 0.5), picks=_ecg, verbose=False)
    return ctx_raw


# ---------------------------------------------------------------------------------------------------------
# Study configuration: the custom (non-AASM) sleep stages of config_param/custom_stages.json (written by tool
# 3), their colours and heights on a hypnogram. One copy for the libraries and tool 3 (quality_lib keeps
# its own, checked by tests/test_edf_io_sync.py: the tool-6 Curry generator copies that library)
# ---------------------------------------------------------------------------------------------------------
# --- Custom (non-AASM) sleep stages -------------------------------------------
# Declared in config_param/custom_stages.json (written by 3_remap_hypno) and recognised here
# so per-stage rejection thresholds, summaries and the heatmap include them.
BASE_STAGE_COLORS = {'W': '#969696', 'N1': '#9e9ac8', 'N2': '#807dba', 'N3': '#6a51a3', 'R': '#c994c7'}
# Distinct, non-red palette for custom stages (red is reserved for REM on the hypnogram).
CUSTOM_STAGE_PALETTE = ['#8dd3c7', '#ffffb3', '#bebada', '#80b1d3', '#fdb462', '#b3de69', '#fccde5', '#d9d9d9']


def load_custom_stages(folder):
    """Read config_param/custom_stages.json; return list of kept non-AASM labels ([] if absent/unreadable)."""
    if not folder:
        return []
    path = Path(folder) / 'config_param' / 'custom_stages.json'
    if not path.exists():
        return []
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        stages = data.get('custom_stages', []) if isinstance(data, dict) else []
        return [str(s) for s in stages]
    except Exception:
        return []


def parse_custom_field(text):
    """Parse the comma-separated 'Custom stages' field into a clean, de-duplicated list."""
    seen = []
    for tok in str(text).split(','):
        tok = tok.strip()
        if tok and tok not in seen:
            seen.append(tok)
    return seen


def custom_stage_style(custom_stages):
    """Stage -> y-position, stage -> colour, and axis ticks for AASM + custom stages.
    AASM keeps YASA heights (W top ... N3 bottom); custom stages stack below N3 (-1, -2, ...).
    Returns (stage_y, stage_colors, ytick_pos, ytick_labels)."""
    stage_y = {'W': 4, 'R': 3, 'N1': 2, 'N2': 1, 'N3': 0}
    stage_colors = dict(BASE_STAGE_COLORS)
    for i, cs in enumerate(custom_stages):
        stage_y[cs] = -1 - i
        stage_colors[cs] = CUSTOM_STAGE_PALETTE[i % len(CUSTOM_STAGE_PALETTE)]
    ordered = sorted(stage_y.items(), key=lambda kv: kv[1])
    ytick_pos = [y for _, y in ordered]
    ytick_labels = ['REM' if s == 'R' else s for s, _ in ordered]
    return stage_y, stage_colors, ytick_pos, ytick_labels


def unexpected_stage_labels(labels, custom_stages=()):
    """The stage labels tool 3 does not write, as {label: number of epochs}: anything but W/N1/N2/N3/R, MT, '?' and
    the declared custom stages. They come from a hypnogram that skipped tool 3 ('Wake', 'REM', 'S1', 0 to 5...);
    tools 3bis, 7 and 9 warn about them, each saying what it does with them."""
    known = {'W', 'N1', 'N2', 'N3', 'R', 'MT', '?'} | set(custom_stages)
    found, counts = np.unique(np.asarray(labels, dtype=str), return_counts=True)
    return {str(lab): int(n) for lab, n in zip(found, counts) if lab not in known}


def labels_listing(found):
    """{label: number of epochs} -> "'Wake' x2, 'REM' x1" (the most frequent first), for a warning."""
    return ', '.join(f"'{lab}' x{n}" for lab, n in sorted(found.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------------------------------------
# The hypnogram: one look for every hypnogram of the toolkit (SPEC *Cross-cutting -> Display conventions*). Tools 3bis,
# 5, 6, 7, 8, 8bis, 9 and 0 draw it with draw_hypnogram; an overlay on a coloured image (tool 0's navigator, tool 3bis's
# hypnodensity) keeps the contrasting colour it needs there.
# ---------------------------------------------------------------------------------------------------------
HYPNO_LINE_COLOR = '#555555'
HYPNO_LINE_WIDTH = 1.2
HYPNO_REM_COLOR = '#c0392b'


def draw_hypnogram(ax, x_edges, stages, custom_stages=(), colors=None, x_axis=True, fontsize=8):
    """Draws `stages` (one label per epoch) as the toolkit's hypnogram in `ax`: a grey step line, REM in red and each
    custom stage in its colour at the line's own width (never bold), the stage names on the left axis (W at the top,
    N3 at the bottom, the custom stages below it, custom_stage_style), no frame at the top and on the right.
    `x_edges` = len(stages) + 1 edges in the figure's unit (epoch index, hours, minutes). A label that is no stage (an
    epoch left out, an unknown label) leaves a gap. `colors` = {custom stage: colour} replacing the default ones (tool
    3bis's MT and other, grey). `x_axis=False`: no bottom frame and no x ticks, for a strip above a panel that carries
    the time axis (with shared axes the panel below keeps its ticks)."""
    stage_y, stage_colors, ytick_pos, ytick_labels = custom_stage_style(list(custom_stages))
    stage_colors.update(colors or {})
    labels = np.array([str(s) for s in stages], dtype=object)
    y = np.array([stage_y.get(s, np.nan) for s in labels], dtype=float)
    x = np.asarray(x_edges, dtype=float)
    ax.step(x, np.append(y, y[-1] if len(y) else np.nan), where='post', color=HYPNO_LINE_COLOR,
            lw=HYPNO_LINE_WIDTH, zorder=2)
    for stage in ['R'] + list(custom_stages):
        colour = HYPNO_REM_COLOR if stage == 'R' else stage_colors.get(stage)
        for i in np.flatnonzero(labels == stage):
            ax.plot(x[i:i + 2], [stage_y[stage]] * 2, color=colour, lw=HYPNO_LINE_WIDTH, solid_capstyle='butt',
                    zorder=3)
    ax.set_yticks(ytick_pos)
    ax.set_yticklabels(ytick_labels, fontsize=fontsize)
    ax.set_ylim(min(ytick_pos) - 0.6, max(ytick_pos) + 0.6)
    if len(x):
        ax.set_xlim(x[0], x[-1])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if not x_axis:
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)


# ---------------------------------------------------------------------------------------------------------
# High-density montages: one threshold for every display library (qc_rejected_epochs_lib, preprocessing_lib,
# spectral_lib, quality_lib). Above it the figures switch to their dense layout; at or below it they are drawn
# as before, so a 3-6 channel PSG study is unchanged. Here because every library already imports this module.
# ---------------------------------------------------------------------------------------------------------
HD_CHANNEL_THRESHOLD = 12
