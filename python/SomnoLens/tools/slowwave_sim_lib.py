"""Simulated sleep EEG with known slow waves, for the slow-wave lab page (lab_slowwave_detectors_voila).

A dataset is one simulated recording (one condition of a comparison) on a PSG montage (F3, C3, O1 + M1, M2) or a
32-electrode cap. Every slow wave is injected at a known time and the ground truth is written beside the recording, so
the detections of each method can be scored against it (slowwave_compare_lib).

How the signal is built:
- every source (a slow wave, the alpha, the spindles, a blink) has an origin on the scalp and a Gaussian spread: its
  amplitude on an electrode falls with the distance to the origin. The mastoids are electrodes like the others and see
  part of each wave, as in a real recording (a quarter of what F3 sees for a global wave, by default);
- the potentials are computed against a point at infinity (the "ideal" reference, which no amplifier records: harmless,
  each method re-references before detecting). A recording reference (an electrode subtracted from every channel and
  not written) is an option;
- the background (1/f noise with a spatially smooth part, alpha in W, spindles in N2 / N3) uses the smooth spectral
  shapes of tests/synthetic.py, copied here (a tool never imports from tests/).

The amplitude a user sets is the peak-to-peak of a slow wave on F3 in linked-mastoid reference, the way papers report it
(Muehlroth et al. 2019: frontal channels, linked mastoids).

Each part of the signal draws from its own random stream (one seed, split): changing the slow waves keeps the same
background, so a sweep over one parameter compares like with like.

A slow wave's trough lies at `sw_trough_pos` of its negative half-wave (0.5 = the middle, the half-sine of version 1).
The trough positions draw from a 7th stream, only when their sd is above 0: a dataset written by version 1 regenerates
identically.

The night is a list of stage blocks. The page shows it as sleep cycles, each an ordered list of columns (a stage, its
minutes, slow waves per minute and amplitude factor): cycles_to_blocks / blocks_to_cycles go from one to the other, so
the generator keeps its blocks (each one also carries the number of its cycle, which the generator does not read).

The background (version 3) is either the same in every stage (`background` 'uniform', versions 1 and 2: one 1/f noise,
alpha in W, spindles in N2 / N3, distractors per minute of the whole night) or set stage by stage ('by stage', the
scenarios and the page: the `stage_background` table, see STAGE_BACKGROUND). A dataset written before version 3 has no
`background` key and keeps its uniform background, so it regenerates identically. By stage, the 1/f noise of each block
has the spectrum of its stage and the rhythms the amplitude of the stage, both blended over CROSSFADE_S at a stage
change; theta and beta draw from an 8th and a 9th stream.

Version 4 (calibrated on 22 nights of the open ANPHY database, tests/slowwave_calibration.py): the slow waves set
stage by stage (`slow_waves` 'by stage', the `stage_waves` table, see STAGE_WAVES): a log-normal amplitude (many small
waves, a few large ones, no gap between them), waves in order with trains and random gaps, an origin drawn on the scalp
around `sw_origin` and a spread of its own for each wave. Every setting it added means the former behaviour when it is
absent, so a dataset written before regenerates identically: `slow_waves` 'uniform' (the one normal law of versions
1-3), the shape of the template (`sw_sharpness`, `sw_pos_sharpness`, `sw_pos_peak`: a half-sine at 1, 1, 0.5),
`sw_origin` FCz, the background's slope above KNEE_HZ (`bg_exponent_high`: the same exponent) and its floor (`bg_floor_hz`: 1 Hz),
the fast spindles at Cz (`fast_spindle_origin`). `target_ptp_uV` changes the scoring only (slowwave_compare_lib): a wave
smaller on the channel scored is neither a hit nor a miss; 0 = every wave is a target, as before.
"""
import copy
import datetime
import json
import re
from pathlib import Path

import edfio
import mne
import numpy as np
import pandas as pd
from scipy.fft import next_fast_len
from scipy.stats import norm

LIB_VERSION = 4                     # 2: the trough position (truth column trough_pos); 3: the background by stage;
#                                     4: the slow waves by stage, calibrated on real nights
EPOCH_S = 30
STAGES = ('W', 'N1', 'N2', 'N3', 'R')
PLACEMENTS = ('isolated', 'trains', 'mixed')

MONTAGES = {
    'PSG': ['F3', 'C3', 'O1', 'M1', 'M2'],
    # the Brain Products 32-channel layout, TP9 / TP10 as the mastoids
    '32 electrodes': ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'Cz', 'C4',
                      'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10', 'P7', 'P3', 'Pz', 'P4', 'P8', 'PO9', 'O1', 'Oz',
                      'O2', 'PO10'],
}
MASTOIDS = {'PSG': ('M1', 'M2'), '32 electrodes': ('TP9', 'TP10')}
FRONTAL = 'F3'                      # the channel the slow-wave amplitude is given on (both montages)
GLOBAL_ORIGIN = 'FCz'               # global slow waves are largest frontocentrally
ALPHA_ORIGIN, ALPHA_SPREAD_CM = 'Oz', 6.0
SPINDLE_ORIGIN, SPINDLE_SPREAD_CM = 'Cz', 5.0
BLINK_ORIGIN, BLINK_SPREAD_CM = 'Fpz', 4.0
BACKGROUND_SOURCES, BACKGROUND_SPREAD_CM = 8, 6.0
HEAD_SPAN_M = 0.25                  # longest distance on the scalp, bounds a propagation delay
EDGE_S = 2.0                        # no event within 2 s of the recording edges (filter edge effects)
EVENT_GAP_S = 0.3                   # distractors and artefacts kept this far from any other event
PLACE_ATTEMPTS = 500
TROUGH_POS_RANGE = (0.15, 0.85)     # where a trough may lie in its negative half-wave (a drawn value is clipped to it)

# --- the background by stage (version 3) ---
BACKGROUNDS = ('uniform', 'by stage')
CROSSFADE_S = 1.0                   # a stage change blends the backgrounds of the two stages over 1 s
# the 1/f noise by stage is flat below 1 Hz: its exponent shapes 1-40 Hz, where the aperiodic slope is measured, and the
# delta of sleep comes from the slow waves and the distractors (in the truth), not from an unlabelled drift
STAGE_NOISE_FLOOR_HZ = 1.0
# version 4: a second exponent above KNEE_HZ (the real spectra bend near 12 Hz, which one exponent cannot give)
KNEE_HZ = 12.0
# the rows of the stage table: (key, what it is). The amplitudes are at the source's origin: an RMS for the noise (on
# every electrode) and the rhythms (on for the whole stage), the peak for a spindle. bg_exponent_high, when a table does
# not give it, is the stage's bg_exponent (one slope, versions 1-3)
STAGE_BACKGROUND_ROWS = [('bg_uV', '1/f noise, RMS (µV)'), ('bg_exponent', '1/f exponent'),
                         ('bg_exponent_high', f'1/f exponent above {KNEE_HZ:g} Hz'),
                         ('bg_floor_hz', '1/f noise flat below (Hz)'),
                         ('alpha_uV', 'alpha, RMS at Oz (µV)'), ('theta_uV', 'theta, RMS at Cz (µV)'),
                         ('beta_uV', 'beta, RMS at Cz (µV)'), ('spindle_density', 'spindles (/min)'),
                         ('spindle_uV', 'spindle peak at origin (µV)'), ('distractor_density', 'distractors (/min)')]
# first guesses (decided with the user on 2026-12-02, to check against real recordings in the real mode): alpha in W,
# theta in N1 and REM, spindles in N2, delta in N3 (AASM), the aperiodic slope steeper in sleep than in wake (Lendner et
# al. 2020); the delta of N2 / N3 comes from the slow waves and the distractors (both in the truth), not from the noise.
# The noise sd keeps its power at 2 Hz at the level of the uniform background's (W and REM a little lower): louder, it
# made waves of its own (Carrier's precision fell to 0.65) and hid the effect of a fixed threshold in older adults
STAGE_BACKGROUND = {
    'W': {'bg_uV': 4.5, 'bg_exponent': 1.6, 'bg_floor_hz': 1.0, 'alpha_uV': 12.0, 'theta_uV': 2.0, 'beta_uV': 4.0,
          'spindle_density': 0.0, 'spindle_uV': 20.0, 'distractor_density': 0.0},
    'N1': {'bg_uV': 5.0, 'bg_exponent': 2.0, 'bg_floor_hz': 1.0, 'alpha_uV': 4.0, 'theta_uV': 8.0, 'beta_uV': 2.0,
           'spindle_density': 0.0, 'spindle_uV': 20.0, 'distractor_density': 2.0},
    'N2': {'bg_uV': 6.0, 'bg_exponent': 2.4, 'bg_floor_hz': 1.0, 'alpha_uV': 0.0, 'theta_uV': 4.0, 'beta_uV': 1.0,
           'spindle_density': 4.0, 'spindle_uV': 20.0, 'distractor_density': 6.0},
    'N3': {'bg_uV': 6.5, 'bg_exponent': 2.8, 'bg_floor_hz': 1.0, 'alpha_uV': 0.0, 'theta_uV': 2.0, 'beta_uV': 0.5,
           'spindle_density': 2.0, 'spindle_uV': 15.0, 'distractor_density': 10.0},
    'R': {'bg_uV': 4.5, 'bg_exponent': 2.2, 'bg_floor_hz': 1.0, 'alpha_uV': 2.0, 'theta_uV': 6.0, 'beta_uV': 2.0,
          'spindle_density': 0.0, 'spindle_uV': 20.0, 'distractor_density': 1.0},
}
# the rhythms by stage: (key, origin, spread in cm, centre and width of their spectral bump in Hz). Alpha spreads wider
# than in the uniform background so the frontal channels see a little of it through the mastoids
STAGE_RHYTHMS = [('alpha_uV', 'Oz', 8.0, 10.0, 0.8), ('theta_uV', 'Cz', 8.0, 5.5, 1.5), ('beta_uV', 'Cz', 10.0, 20.0, 4.0)]
# spindles by stage: half slow and frontal, half fast and central (origin, spread in cm, frequency range in Hz)
SLOW_SPINDLES = ('Fz', 6.0, (11.0, 13.0))
FAST_SPINDLES = ('Cz', 6.0, (13.0, 15.0))       # the origin: `fast_spindle_origin` (Cz absent, Pz on the real nights)

# --- the slow waves by stage (version 4) ----------------------------------------------------------------------------
SLOW_WAVE_MODES = ('uniform', 'by stage')
# the rows of the slow-wave table, stages in columns: (key, what it is). Every wave draws its PTP and its ratio (the
# height of the positive peak / the depth of the trough, both from zero: trough = PTP / (1 + ratio)) from a log-normal
# law (the median and the SD of the log: 0.6 puts half of the waves between 0.67 and 1.5 times the median), its
# half-wave durations and trough position from a normal law kept within limits. `train_share` = the share of the waves
# that follow the previous one at once (a train); the others come after a random pause
STAGE_WAVE_ROWS = [('ptp_uV', 'PTP on F3, median (µV)'), ('ptp_log_sd', 'PTP, SD of its log'),
                   ('ratio', 'peak / trough amplitude, median'),
                   ('ratio_log_sd', 'peak / trough amplitude, SD of its log'),
                   ('d_neg_s', 'negative half-wave duration, mean (s)'),
                   ('d_neg_sd_s', 'negative half-wave duration, SD (s)'),
                   ('d_pos_s', 'positive half-wave duration, mean (s)'),
                   ('d_pos_sd_s', 'positive half-wave duration, SD (s)'),
                   ('trough_pos', 'trough position, mean'), ('trough_pos_sd', 'trough position, SD'),
                   ('train_share', 'share following the previous wave')]
# measured on 22 nights of ANPHY (F3, linked mastoids, the authors' cleaning matrices, tests/slowwave_calibration.py)
# and adjusted until the simulated nights gave the same counts by PTP, the same methods' counts, shapes and spectra. The
# density per minute stays in the night structure (the blocks). The trains: in N2 the large waves follow each other more
# than their count per epoch explains (a large wave followed at once by another one: 27 % against 10 %), hence 45 %;
# in N3 their density alone puts them in trains
STAGE_WAVES = {
    'W': {'ptp_uV': 42.0, 'ptp_log_sd': 0.65, 'ratio': 1.0, 'ratio_log_sd': 0.4, 'd_neg_s': 0.5, 'd_neg_sd_s': 0.2,
          'd_pos_s': 0.55, 'd_pos_sd_s': 0.22, 'trough_pos': 0.49, 'trough_pos_sd': 0.1, 'train_share': 0.1},
    'N1': {'ptp_uV': 42.0, 'ptp_log_sd': 0.65, 'ratio': 0.45, 'ratio_log_sd': 0.4, 'd_neg_s': 0.45, 'd_neg_sd_s': 0.17,
           'd_pos_s': 0.55, 'd_pos_sd_s': 0.22, 'trough_pos': 0.46, 'trough_pos_sd': 0.1, 'train_share': 0.1},
    'N2': {'ptp_uV': 80.0, 'ptp_log_sd': 0.72, 'ratio': 0.32, 'ratio_log_sd': 0.45, 'd_neg_s': 0.5, 'd_neg_sd_s': 0.17,
           'd_pos_s': 0.5, 'd_pos_sd_s': 0.22, 'trough_pos': 0.42, 'trough_pos_sd': 0.1, 'train_share': 0.45},
    'N3': {'ptp_uV': 65.0, 'ptp_log_sd': 0.58, 'ratio': 0.62, 'ratio_log_sd': 0.4, 'd_neg_s': 0.46, 'd_neg_sd_s': 0.17,
           'd_pos_s': 0.46, 'd_pos_sd_s': 0.22, 'trough_pos': 0.36, 'trough_pos_sd': 0.1, 'train_share': 0.7},
    'R': {'ptp_uV': 32.0, 'ptp_log_sd': 0.5, 'ratio': 0.9, 'ratio_log_sd': 0.4, 'd_neg_s': 0.55, 'd_neg_sd_s': 0.17,
          'd_pos_s': 0.65, 'd_pos_sd_s': 0.22, 'trough_pos': 0.55, 'trough_pos_sd': 0.1, 'train_share': 0.1},
}
HALF_WAVE_RANGE_S = (0.1, 2.0)      # a drawn half-wave is kept within these limits (version 4)
SPREAD_RANGE_CM = (5.0, 25.0)       # and the spread of a wave
# the sphere that fits the electrodes of colin27_1005 best (least squares, the fiducials left out; within 3 mm of the
# 10-20 electrodes): a version-4 origin is drawn on it
HEAD_CENTRE_M = np.array([0.0008, -0.0163, -0.0012])
HEAD_RADIUS_M = 0.0985
# where the global waves may start (`sw_origin`) and the fast spindles (`fast_spindle_origin`): the midline
MIDLINE = ['Fpz', 'AFz', 'Fz', 'FCz', 'Cz', 'CPz', 'Pz', 'POz', 'Oz']

# positions in metres (MNE's colin27_1005, the former standard_1005)
POSITIONS = mne.channels.make_standard_montage('colin27_1005').get_positions()['ch_pos']
# where a local slow wave can start: any electrode of the 32-electrode cap but the mastoids
LOCAL_ORIGINS = [c for c in MONTAGES['32 electrodes'] if c not in MASTOIDS['32 electrodes']]

DEFAULT_PARAMS = {
    'montage': 'PSG',
    'sfreq': 256,
    'recording_reference': 'ideal',          # or an electrode name (FCz, Cz, ...)
    'seed': 1,
    # a dataset is a list of stage blocks; minutes in multiples of 0.5 (30 s epochs). By default one sleep cycle of
    # 45 min (CYCLE_DEFAULTS[0], half a classical cycle so the preview stays fast), 2.1 and 5.8 slow waves per minute of
    # N2 and N3: ~3.8 per minute of N2 + N3 as measured in younger adults (scenario Younger adult)
    'blocks': [{'stage': 'W', 'minutes': 5.0, 'sw_density': 0.0, 'amp_scale': 1.0},
               {'stage': 'N1', 'minutes': 2.5, 'sw_density': 0.0, 'amp_scale': 1.0},
               {'stage': 'N2', 'minutes': 17.5, 'sw_density': 2.1, 'amp_scale': 1.0},
               {'stage': 'N3', 'minutes': 15.0, 'sw_density': 5.8, 'amp_scale': 1.0},
               {'stage': 'R', 'minutes': 5.0, 'sw_density': 0.0, 'amp_scale': 1.0}],
    # slow waves: PTP on F3 in linked-mastoid reference (a global wave from the nominal origin), mean and sd
    'sw_ptp_uV': 123.0, 'sw_ptp_sd_uV': 30.0,
    'sw_ratio': 0.6, 'sw_ratio_sd': 0.1,     # height of the positive half-wave / depth of the negative one
    'sw_d_neg_s': 0.55, 'sw_d_neg_sd_s': 0.1,
    'sw_d_pos_s': 0.72, 'sw_d_pos_sd_s': 0.15,
    # where the trough lies in the negative half-wave: 0.5 = the middle (descent and rise to zero equally steep),
    # below 0.5 = a steeper descent
    'sw_trough_pos': 0.5, 'sw_trough_pos_sd': 0.0,
    # version 4: the slow waves by stage ('uniform' = the one law above, versions 1-3) and their table
    'slow_waves': 'uniform',
    'stage_waves': copy.deepcopy(STAGE_WAVES),
    # the shape of every wave (both modes): the negative half-wave raised to `sw_sharpness` (1 = the half-sine, above =
    # a narrower trough), the positive one to `sw_pos_sharpness`, its peak at `sw_pos_peak` of it (0.5 = the middle)
    'sw_sharpness': 1.0, 'sw_pos_sharpness': 1.0, 'sw_pos_peak': 0.5,
    # where a global wave starts (both modes, the amplitude given for a wave from there); by stage, around it on the
    # scalp (SD left-right and front-back) with a spread of its own (log-normal: median, SD of its log)
    'sw_origin': GLOBAL_ORIGIN,
    'origin_sd_lr_cm': 4.0, 'origin_sd_ap_cm': 13.0, 'sw_spread_cm': 20.0, 'sw_spread_log_sd': 0.3,
    # the scoring (slowwave_compare_lib): a target = a wave of at least this true PTP on the channel scored, in the
    # method's reference; 0 = every wave (versions 1-3)
    'target_ptp_uV': 0.0,
    'mastoid_fraction': 0.25,                # share of a frontal global wave a mastoid sees (decided 2026-12-01)
    'origin_jitter_cm': 1.0,
    'local_share': 0.0, 'local_spread_cm': 3.0, 'local_amp_scale': 0.5,
    'speed_m_s': 0.0,                        # propagation speed, 0 = the same time on every electrode
    # placement
    'placement': 'isolated',                 # isolated / trains / mixed
    'train_share': 0.5,                      # mixed only: share of the waves in trains
    'train_min': 3, 'train_max': 6, 'train_gap_sd_s': 0.05,
    'min_gap_s': 1.0,                        # between two units (an isolated wave or a train)
    # distractors: smaller, faster delta waves, not slow waves (the density: uniform background only, by stage it is a
    # row of the stage table)
    'distractor_density': 0.0, 'distractor_amp_scale': 0.3, 'distractor_dur_scale': 0.5,
    # background: 'uniform' = versions 1 and 2 (what a dataset written then means, having no such key); the scenarios and
    # the page use 'by stage' and the table below. Shared by both: bg_spatial_corr, white_uV
    'background': 'uniform',
    'stage_background': copy.deepcopy(STAGE_BACKGROUND),
    'bg_exponent': 2.0, 'bg_uV': 10.0, 'bg_spatial_corr': 0.5, 'white_uV': 0.7,
    'alpha_uV': 8.0,                         # W blocks only, occipital
    'spindle_density': 3.0, 'spindle_uV': 15.0,   # per minute of N2 and N3, centroparietal
    'fast_spindle_origin': FAST_SPINDLES[0],      # by stage: where the fast spindles are largest
    # artefacts
    'blink_density': 0.0, 'blink_uV': 150.0,      # per minute of W
    'sweat_episodes': 0, 'sweat_uV': 100.0,
    'movement_bursts': 0, 'movement_uV': 300.0,
}

# the background of the real nights (version 4): a 1/f noise louder than the first guesses, with two slopes, flat
# below a frequency of its own in each stage, fitted by least squares on the real spectra once the waves and rhythms
# were set (slowwave_calibration.py fit-noise); no theta nor beta bump (the two slopes give them), alpha in W (as F3
# shows it), spindles in N2 and N3, no distractor (the many small waves of the log-normal law take their place)
ANPHY_BACKGROUND = {
    'W': {'bg_uV': 7.3, 'bg_exponent': 0.75, 'bg_exponent_high': 1.33, 'bg_floor_hz': 0.16, 'alpha_uV': 22.0,
          'theta_uV': 0.0, 'beta_uV': 0.0, 'spindle_density': 0.0, 'spindle_uV': 20.0, 'distractor_density': 0.0},
    'N1': {'bg_uV': 8.9, 'bg_exponent': 1.09, 'bg_exponent_high': 2.69, 'bg_floor_hz': 0.21, 'alpha_uV': 0.0,
           'theta_uV': 0.0, 'beta_uV': 0.0, 'spindle_density': 0.0, 'spindle_uV': 20.0, 'distractor_density': 0.0},
    'N2': {'bg_uV': 12.8, 'bg_exponent': 1.37, 'bg_exponent_high': 3.6, 'bg_floor_hz': 0.37, 'alpha_uV': 0.0,
           'theta_uV': 0.0, 'beta_uV': 0.0, 'spindle_density': 8.0, 'spindle_uV': 20.0, 'distractor_density': 0.0},
    'N3': {'bg_uV': 17.5, 'bg_exponent': 2.15, 'bg_exponent_high': 3.2, 'bg_floor_hz': 0.65, 'alpha_uV': 0.0,
           'theta_uV': 0.0, 'beta_uV': 0.0, 'spindle_density': 1.5, 'spindle_uV': 20.0, 'distractor_density': 0.0},
    'R': {'bg_uV': 8.8, 'bg_exponent': 1.06, 'bg_exponent_high': 3.18, 'bg_floor_hz': 0.22, 'alpha_uV': 0.0,
          'theta_uV': 0.0, 'beta_uV': 0.0, 'spindle_density': 0.0, 'spindle_uV': 20.0, 'distractor_density': 0.0},
}
# what the real nights hold per minute of each stage, all sizes (the 45 min cycle of the other scenarios); in W, N1 and
# REM small ones, the fluctuations the methods also meet there (the large waves of wake, mostly eye and body movements,
# are left to the artefacts)
ANPHY_DENSITY = {'W': 11.0, 'N1': 11.0, 'N2': 8.0, 'N3': 55.0, 'R': 11.0}
ANPHY_PARAMS = {'slow_waves': 'by stage', 'background': 'by stage', 'stage_background': ANPHY_BACKGROUND,
                'sw_sharpness': 1.5, 'sw_pos_sharpness': 1.2, 'sw_pos_peak': 0.42, 'sw_origin': 'Fz',
                'origin_sd_lr_cm': 4.0, 'origin_sd_ap_cm': 13.0, 'sw_spread_cm': 20.0, 'sw_spread_log_sd': 0.3,
                'speed_m_s': 4.5, 'white_uV': 0.12, 'fast_spindle_origin': 'CPz', 'target_ptp_uV': 75.0}
# older adults against younger ones (Muehlroth et al. 2019; Muehlroth & Werkle-Bergner 2020, Table 2): PTP 75 against
# 123 uV, 3.6 against 3.8 slow oscillations per minute of NREM (their relative threshold, which an amplitude factor does
# not move: the same factor for the waves of every size), 0.78 against 0.79 Hz, little N3 (3.8 % of TST)
OLDER_PTP_FACTOR = 75.0 / 123.0
OLDER_DENSITY_FACTOR = 3.6 / 3.8
OLDER_DURATION_FACTOR = 0.79 / 0.78
OLDER_MINUTES = {'W': 5.0, 'N1': 4.0, 'N2': 26.5, 'N3': 1.5, 'R': 8.0}       # the night of the Older adult scenario


def _anphy_blocks(minutes, density_factor=1.0):
    return [{'stage': s, 'minutes': m, 'sw_density': round(ANPHY_DENSITY[s] * density_factor, 2), 'amp_scale': 1.0}
            for s, m in minutes.items()]


def _older_waves():
    """The table of the real nights with the amplitudes and durations of older adults."""
    out = {}
    for stage, v in STAGE_WAVES.items():
        out[stage] = dict(v, ptp_uV=round(v['ptp_uV'] * OLDER_PTP_FACTOR, 1),
                          d_neg_s=round(v['d_neg_s'] * OLDER_DURATION_FACTOR, 3),
                          d_pos_s=round(v['d_pos_s'] * OLDER_DURATION_FACTOR, 3))
    return out


# scenarios = documented overrides of DEFAULT_PARAMS. The two ANPHY scenarios (version 4) come from real nights;
# Younger / Older adult from published values, with the first-guess background by stage (STAGE_BACKGROUND: alpha in W,
# theta in N1 and REM, spindles in N2, distractors mostly in N2 and N3).
SCENARIOS = {
    'Younger adult (ANPHY)': {
        'source': '22 nights of healthy adults aged 23 to 44 (ANPHY-Sleep, Wei et al. 2024, open data), F3 against '
                  'linked mastoids, the artefacts their authors marked left out: slow waves of every size (a '
                  'log-normal PTP; per min 55 in N3, 70 % of them in trains, 8 in N2, 45 % in trains, 11 small ones '
                  'in W, N1 and '
                  'REM), their shape, where they start (around Fz, SD 4 cm left-right and 13 cm front-back, drawn '
                  'in the plane tangent to the scalp), how far they spread (20 cm) and travel (4.5 m/s), the '
                  'background by stage (two slopes, fitted on the real spectra), fast spindles at CPz. Half of the '
                  'participants set the values, the '
                  'other half checked them: the counts by amplitude, the counts of the methods, the shapes, the map '
                  'and the spectra (tests/slowwave_calibration.py). A target = a wave of at least 75 µV on the channel '
                  'scored (AASM): the smaller ones are neither found nor missed. One sleep cycle of 45 min, as the '
                  'other scenarios.',
        'params': {**ANPHY_PARAMS, 'blocks': _anphy_blocks({'W': 5.0, 'N1': 2.5, 'N2': 17.5, 'N3': 15.0, 'R': 5.0})},
    },
    'Older adult (ANPHY)': {
        'source': 'Younger adult (ANPHY) with what changes with age in Muehlroth et al. 2019 and Muehlroth & '
                  'Werkle-Bergner 2020 (Table 2): the amplitudes x 0.61 (PTP 75 against 123 µV), the densities x 0.95 '
                  '(3.6 against 3.8 per min of NREM), the half-waves x 1.01 (0.78 against 0.79 Hz), little N3 (1.5 min '
                  'of a 45 min cycle, 3.8 % of TST), the night of Older adult. ANPHY stops at 44 years: the background '
                  'and the other values are those of the younger nights. Targets: 75 µV, as for every age (AASM).',
        'params': {**ANPHY_PARAMS, 'stage_waves': _older_waves(),
                   'blocks': _anphy_blocks(OLDER_MINUTES, OLDER_DENSITY_FACTOR)},
    },
    'Younger adult': {
        'source': 'Muehlroth et al. 2019 (Sci Rep), Results and Fig. 4a; Muehlroth & Werkle-Bergner 2020, Table 2: '
                  'frontal slow oscillations in linked-mastoid reference, median PTP ~123 uV, ~0.79 Hz, ~3.8 /min of '
                  'NREM. One sleep cycle of 45 min (half a classical one); the N2 / N3 densities (2.1 / 5.8 per min) '
                  'keep ~3.8 /min of N2 + N3. The stage durations, the N2 / N3 split, the background by stage and the '
                  'distractors are first guesses.',
        'params': {'background': 'by stage'},
    },
    'Older adult': {
        'source': 'Same papers: median PTP ~75 uV, ~0.78 Hz, ~3.6 /min of NREM, little N3 (3.8 % of TST). One sleep '
                  'cycle of 45 min with 1.5 min of N3 (3.75 % of sleep); the N2 / N3 densities (3.4 / 6.5 per min) give '
                  '~3.6 /min of N2 + N3. The stage durations, the N2 / N3 split, the background by stage and the '
                  'distractors are first guesses.',
        'params': {'background': 'by stage', 'sw_ptp_uV': 75.0, 'sw_ptp_sd_uV': 20.0, 'sw_d_pos_s': 0.73,
                   'blocks': [{'stage': 'W', 'minutes': 5.0, 'sw_density': 0.0, 'amp_scale': 1.0},
                              {'stage': 'N1', 'minutes': 4.0, 'sw_density': 0.0, 'amp_scale': 1.0},
                              {'stage': 'N2', 'minutes': 26.5, 'sw_density': 3.4, 'amp_scale': 1.0},
                              {'stage': 'N3', 'minutes': 1.5, 'sw_density': 6.5, 'amp_scale': 1.0},
                              {'stage': 'R', 'minutes': 8.0, 'sw_density': 0.0, 'amp_scale': 1.0}]},
    },
    'No slow waves': {
        'source': 'Negative control: the Younger adult night, background and distractors with no slow wave.',
        'params': {'background': 'by stage',
                   'blocks': [{'stage': 'W', 'minutes': 5.0, 'sw_density': 0.0, 'amp_scale': 1.0},
                              {'stage': 'N1', 'minutes': 2.5, 'sw_density': 0.0, 'amp_scale': 1.0},
                              {'stage': 'N2', 'minutes': 17.5, 'sw_density': 0.0, 'amp_scale': 1.0},
                              {'stage': 'N3', 'minutes': 15.0, 'sw_density': 0.0, 'amp_scale': 1.0},
                              {'stage': 'R', 'minutes': 5.0, 'sw_density': 0.0, 'amp_scale': 1.0}]},
    },
    'Trains in N3': {
        'source': 'First guess: slow oscillations in trains of 3 to 8 waves (~0.8 Hz), dense N3, the distractors of '
                  'N3.',
        'params': {'background': 'by stage', 'placement': 'trains', 'train_min': 3, 'train_max': 8,
                   'sw_ptp_uV': 100.0,
                   'blocks': [{'stage': 'N3', 'minutes': 20.0, 'sw_density': 12.0, 'amp_scale': 1.0}]},
    },
    'Isolated waves in N2': {
        'source': 'First guess: large isolated waves in N2 (K-complex-like), the distractors of N2.',
        'params': {'background': 'by stage', 'placement': 'isolated', 'sw_ptp_uV': 120.0,
                   'blocks': [{'stage': 'N2', 'minutes': 20.0, 'sw_density': 3.0, 'amp_scale': 1.0}]},
    },
    'Wake local sleep': {
        'source': 'Andrillon et al. 2021 (wake, 32+ electrodes): selection threshold ~31 uV (top 10 %), 3 to 8 /min, '
                  'frontal or local waves. Durations, shares and background (W, alpha 10 uV) are first guesses. A '
                  'target = a wave of at least 20 µV on the channel scored.',
        'params': {'background': 'by stage', 'montage': '32 electrodes', 'target_ptp_uV': 20.0,
                   'sw_ptp_uV': 40.0, 'sw_ptp_sd_uV': 10.0,
                   'sw_d_neg_s': 0.2, 'sw_d_neg_sd_s': 0.05, 'sw_d_pos_s': 0.3, 'sw_d_pos_sd_s': 0.08,
                   'local_share': 0.5, 'local_amp_scale': 1.0,
                   'stage_background': {'W': {'alpha_uV': 10.0}},
                   'blocks': [{'stage': 'W', 'minutes': 20.0, 'sw_density': 5.0, 'amp_scale': 1.0}]},
    },
}

NAME_RE = re.compile(r'[A-Za-z0-9_\-]+')


# --- parameters ----------------------------------------------------------------------------------------------------

def complete_params(params):
    """`params` over DEFAULT_PARAMS (a dataset written by an older version keeps working when a setting is added). The
    stage tables are completed value by value: a scenario gives only what it changes. A stage whose background gives no
    exponent above KNEE_HZ keeps one slope (its bg_exponent, versions 1-3)."""
    full = copy.deepcopy(DEFAULT_PARAMS)
    given = copy.deepcopy(params or {})
    tables = {key: given.pop(key, None) or {} for key in ('stage_background', 'stage_waves')}
    full.update(given)
    full['blocks'] = [{'sw_density': 0.0, 'amp_scale': 1.0, **b} for b in full['blocks']]
    for key, table in tables.items():
        for stage, values in table.items():
            full[key].setdefault(stage, {}).update(values)
    for values in full['stage_background'].values():
        if 'bg_exponent' in values:
            values.setdefault('bg_exponent_high', values['bg_exponent'])
    return full


def scenario_params(name):
    """The full parameters of a scenario of SCENARIOS."""
    return complete_params(SCENARIOS[name]['params'])


def check_params(params):
    """Raise ValueError naming every problem of `params` (completed first)."""
    p = complete_params(params)
    problems = []
    if p['montage'] not in MONTAGES:
        problems.append(f"unknown montage {p['montage']!r}")
    if not float(p['sfreq']).is_integer() or not 64 <= p['sfreq'] <= 2048:
        problems.append(f"sfreq must be a whole number of Hz between 64 and 2048, not {p['sfreq']}")
    if p['recording_reference'] != 'ideal' and p['recording_reference'] not in POSITIONS:
        problems.append(f"recording reference {p['recording_reference']!r} is not an electrode of the 10-05 system")
    if not p['blocks']:
        problems.append('no stage block')
    for i, block in enumerate(p['blocks'], 1):
        if block.get('stage') not in STAGES:
            problems.append(f"block {i}: stage {block.get('stage')!r} not in {', '.join(STAGES)}")
        minutes = block.get('minutes', 0)
        if minutes <= 0 or abs(minutes * 2 - round(minutes * 2)) > 1e-9:
            problems.append(f'block {i}: {minutes} min is not a positive multiple of 0.5 (30 s epochs)')
        if block.get('sw_density', 0) < 0 or block.get('amp_scale', 1) < 0:
            problems.append(f'block {i}: negative density or amplitude scale')
    if p['placement'] not in PLACEMENTS:
        problems.append(f"placement {p['placement']!r} not in {', '.join(PLACEMENTS)}")
    if p['background'] not in BACKGROUNDS:
        problems.append(f"background {p['background']!r} not in {', '.join(BACKGROUNDS)}")
    if p['slow_waves'] not in SLOW_WAVE_MODES:
        problems.append(f"slow_waves {p['slow_waves']!r} not in {', '.join(SLOW_WAVE_MODES)}")
    for stage in STAGES:
        values = p['stage_background'].get(stage, {})
        for key, label in STAGE_BACKGROUND_ROWS:
            if key not in values:
                problems.append(f'stage background, {STAGE_NAMES[stage]}: no {label}')
            elif values[key] < 0:
                problems.append(f'stage background, {STAGE_NAMES[stage]}: {label} must not be negative')
        if values.get('bg_floor_hz', 1.0) <= 0:
            problems.append(f'stage background, {STAGE_NAMES[stage]}: the noise must be flat below a frequency above 0')
        waves = p['stage_waves'].get(stage, {})
        for key, label in STAGE_WAVE_ROWS:
            if key not in waves:
                problems.append(f'slow waves, {STAGE_NAMES[stage]}: no {label}')
            elif waves[key] < 0:
                problems.append(f'slow waves, {STAGE_NAMES[stage]}: {label} must not be negative')
        if waves.get('ptp_uV', 1.0) <= 0 or waves.get('ratio', 1.0) <= 0:
            problems.append(f'slow waves, {STAGE_NAMES[stage]}: the median PTP and ratio must be above 0')
        if not HALF_WAVE_RANGE_S[0] <= waves.get('d_neg_s', 0.5) <= HALF_WAVE_RANGE_S[1] or \
                not HALF_WAVE_RANGE_S[0] <= waves.get('d_pos_s', 0.5) <= HALF_WAVE_RANGE_S[1]:
            problems.append(f'slow waves, {STAGE_NAMES[stage]}: the half-waves must last {HALF_WAVE_RANGE_S[0]:g} to '
                            f'{HALF_WAVE_RANGE_S[1]:g} s')
        if not TROUGH_POS_RANGE[0] <= waves.get('trough_pos', 0.5) <= TROUGH_POS_RANGE[1]:
            problems.append(f'slow waves, {STAGE_NAMES[stage]}: the trough position must be between '
                            f'{TROUGH_POS_RANGE[0]} and {TROUGH_POS_RANGE[1]}')
        if waves.get('train_share', 0.0) > 1:
            problems.append(f'slow waves, {STAGE_NAMES[stage]}: the share in trains must be between 0 and 1')
    for key in ('sw_origin', 'fast_spindle_origin'):
        if p[key] not in POSITIONS:
            problems.append(f'{key} {p[key]!r} is not an electrode of the 10-05 system')
    if p['sw_sharpness'] <= 0 or p['sw_pos_sharpness'] <= 0:
        problems.append('the sharpness of the half-waves must be above 0')
    if not 0.1 <= p['sw_pos_peak'] <= 0.9:
        problems.append('sw_pos_peak must be between 0.1 and 0.9')
    if p['sw_spread_cm'] <= 0:
        problems.append('sw_spread_cm must be above 0')
    if p['train_min'] < 2 or p['train_max'] < p['train_min']:
        problems.append('trains need 2 <= train_min <= train_max')
    for key in ('train_share', 'local_share', 'bg_spatial_corr'):
        if not 0 <= p[key] <= 1:
            problems.append(f'{key} must be between 0 and 1')
    if not 0 < p['mastoid_fraction'] < 1:
        problems.append('mastoid_fraction must be between 0 and 1 (both excluded)')
    if p['sw_d_neg_s'] <= 0 or p['sw_d_pos_s'] <= 0:
        problems.append('the half-wave durations must be positive')
    low, high = TROUGH_POS_RANGE
    if not low <= p['sw_trough_pos'] <= high:
        problems.append(f'sw_trough_pos must be between {low} and {high}')
    for key in ('sw_ptp_uV', 'sw_ptp_sd_uV', 'sw_ratio', 'sw_ratio_sd', 'sw_d_neg_sd_s', 'sw_d_pos_sd_s',
                'sw_trough_pos_sd',
                'origin_jitter_cm', 'local_spread_cm', 'local_amp_scale', 'speed_m_s', 'train_gap_sd_s', 'min_gap_s',
                'distractor_density', 'distractor_amp_scale', 'distractor_dur_scale', 'bg_exponent', 'bg_uV',
                'white_uV', 'alpha_uV', 'spindle_density', 'spindle_uV', 'blink_density', 'blink_uV',
                'sweat_episodes', 'sweat_uV', 'movement_bursts', 'movement_uV', 'seed', 'origin_sd_lr_cm',
                'origin_sd_ap_cm', 'sw_spread_log_sd', 'target_ptp_uV'):
        if p[key] < 0:
            problems.append(f'{key} must not be negative')
    if problems:
        raise ValueError('; '.join(problems))
    return p


def scaled_blocks(blocks, max_minutes):
    """The blocks shortened in proportion to `max_minutes` in all (short datasets for the tests), each kept >= 0.5
    min."""
    total = sum(b['minutes'] for b in blocks)
    if max_minutes is None or total <= max_minutes:
        return copy.deepcopy(blocks)
    out = copy.deepcopy(blocks)
    for b in out:
        b['minutes'] = max(0.5, round(b['minutes'] * max_minutes / total * 2) / 2)
    return out


def stages_per_epoch(blocks):
    """The 30 s hypnogram of the blocks."""
    out = []
    for b in blocks:
        out += [b['stage']] * int(round(b['minutes'] * 60 / EPOCH_S))
    return out


# --- the night as sleep cycles (how the page shows the blocks) -----------------------------------------------------

STAGE_NAMES = {'W': 'W', 'N1': 'N1', 'N2': 'N2', 'N3': 'N3', 'R': 'REM'}
# the minutes of each stage in the successive cycles of a typical night: less N3 and more REM from cycle to cycle, on a
# 45 min base (a classical cycle lasts ~90 min, halved so the preview stays fast). The W of cycle 1 is the sleep
# latency, the later ones a brief awakening between cycles. The last row is repeated for cycles 5 and beyond.
CYCLE_DEFAULTS = [{'W': 5.0, 'N1': 2.5, 'N2': 17.5, 'N3': 15.0, 'R': 5.0},
                  {'W': 1.0, 'N1': 1.5, 'N2': 22.5, 'N3': 10.0, 'R': 10.0},
                  {'W': 1.0, 'N1': 1.5, 'N2': 25.0, 'N3': 5.0, 'R': 12.5},
                  {'W': 1.0, 'N1': 1.5, 'N2': 27.5, 'N3': 0.0, 'R': 15.0}]


NEW_COLUMN = {'stage': 'N2', 'minutes': 5.0}      # what "Add a stage" appends to a cycle


def column(stage, minutes=0.0, sw_density=0.0, amp_scale=1.0):
    """One column of a cycle (one stage block on the page): {stage, minutes, sw_density, amp_scale}."""
    return {'stage': stage, 'minutes': float(minutes), 'sw_density': float(sw_density), 'amp_scale': float(amp_scale)}


def _last_column(cycle, stage):
    """The last column of `cycle` with `stage`, or None."""
    found = [c for c in cycle if c['stage'] == stage]
    return found[-1] if found else None


def blocks_to_cycles(blocks):
    """The blocks shown as cycles, each an ordered list of columns. Blocks that carry their cycle number (`cycle`,
    written by cycles_to_blocks) are grouped by it, so a night comes back as it was typed. Blocks without it (the
    datasets written before the columns, the scenarios): a new cycle starts when a block's stage does not come after the
    previous block's in W, N1, N2, N3, REM."""
    full = complete_params({'blocks': blocks})['blocks']
    numbered = all('cycle' in b for b in full)
    cycles, last = [], None
    for b in full:
        key = b['cycle'] if numbered else STAGES.index(b['stage'])
        if last is None or (key != last if numbered else key <= last):
            cycles.append([])
        cycles[-1].append(column(b['stage'], b['minutes'], b['sw_density'], b['amp_scale']))
        last = key
    return cycles


def cycles_to_blocks(cycles):
    """The blocks of `cycles`: each column with minutes above 0, in its order, with the number of its cycle (`cycle`, a
    key the generator does not read). Raises ValueError naming the cycle and the column of every problem."""
    blocks, problems = [], []
    if not cycles:
        problems.append('no sleep cycle')
    for k, cycle in enumerate(cycles, 1):
        found = 0
        for j, c in enumerate(cycle, 1):
            where = f'cycle {k}, column {j} ({STAGE_NAMES.get(c.get("stage"), c.get("stage"))})'
            if c.get('stage') not in STAGES:
                problems.append(f'{where}: not a stage of {", ".join(STAGE_NAMES.values())}')
                continue
            minutes = float(c.get('minutes', 0.0))
            if minutes < 0 or abs(minutes * 2 - round(minutes * 2)) > 1e-9:
                problems.append(f'{where}: {minutes:g} min is not a multiple of 0.5 (30 s epochs)')
            elif minutes > 0:
                found += 1
                blocks.append({**column(c['stage'], minutes, c.get('sw_density', 0.0), c.get('amp_scale', 1.0)),
                               'cycle': k})
            if c.get('sw_density', 0.0) < 0 or c.get('amp_scale', 1.0) < 0:
                problems.append(f'{where}: negative density or amplitude factor')
        if not found and not any(p.startswith(f'cycle {k},') for p in problems):
            problems.append(f'cycle {k} is empty (every column at 0 min)')
    if problems:
        raise ValueError('; '.join(problems))
    return blocks


def next_cycle(cycles):
    """The cycle "Add a cycle" appends: the columns W, N1, N2, N3, REM with the minutes of the next row of CYCLE_DEFAULTS
    (the last row from cycle 4 on), each with the slow waves per minute and amplitude factor of the last cycle's last
    column of its stage (0 and 1 when it has none)."""
    minutes = CYCLE_DEFAULTS[min(len(cycles), len(CYCLE_DEFAULTS) - 1)]
    new = []
    for stage in STAGES:
        before = _last_column(cycles[-1], stage) if cycles else None
        new.append(column(stage, minutes[stage], before['sw_density'] if before else 0.0,
                          before['amp_scale'] if before else 1.0))
    return new


def new_column(cycle):
    """The column "Add a stage" appends to `cycle`: NEW_COLUMN, with the slow waves per minute and amplitude factor of
    the cycle's last column of that stage (0 and 1 when it has none)."""
    before = _last_column(cycle, NEW_COLUMN['stage'])
    return column(NEW_COLUMN['stage'], NEW_COLUMN['minutes'], before['sw_density'] if before else 0.0,
                  before['amp_scale'] if before else 1.0)


MEMORY_NOTE_GB = 0.5
# simulating takes about 3 times the signal in memory (measured on 45 min on 32 electrodes: 0.18 GB of signal, 0.54 GB
# at the peak)
MEMORY_PEAK_FACTOR = 3


def signal_gb(params):
    """The size of a dataset's signal in GB (written channels x samples x 8 bytes), from its settings, before generating:
    a long night on 32 electrodes takes memory (MEMORY_PEAK_FACTOR times as much while it is simulated)."""
    p = complete_params(params)
    names = MONTAGES.get(p['montage'], [])
    n_channels = len(names) - (p['recording_reference'] in names)
    minutes = sum(float(b.get('minutes', 0)) for b in p['blocks'])
    return n_channels * minutes * 60 * float(p['sfreq']) * 8 / 1e9


# --- spatial model -------------------------------------------------------------------------------------------------

def gains(origin, spread_m, names):
    """Amplitude on each electrode of `names` of a source at `origin` (metres) with a Gaussian spread: 1 at the origin."""
    pos = np.array([POSITIONS[n] for n in names])
    d2 = np.sum((pos - np.asarray(origin)) ** 2, axis=1)
    return np.exp(-d2 / (2 * spread_m ** 2))


def global_spread_m(montage, mastoid_fraction, origin=GLOBAL_ORIGIN):
    """Spread of a global slow wave so that a mastoid sees `mastoid_fraction` of what F3 sees (from `origin`, an
    electrode): solves exp(-(dM^2 - dF^2) / (2 sigma^2)) = fraction, dM^2 = the mean squared distance of the two
    mastoids."""
    origin = POSITIONS[origin]
    d2_frontal = np.sum((POSITIONS[FRONTAL] - origin) ** 2)
    d2_mastoid = np.mean([np.sum((POSITIONS[m] - origin) ** 2) for m in MASTOIDS[montage]])
    return float(np.sqrt((d2_mastoid - d2_frontal) / (2 * np.log(1 / mastoid_fraction))))


def frontal_linked_gain(montage, spread_m, origin=GLOBAL_ORIGIN):
    """What a global wave from `origin` (an electrode, or a point in metres) gives on F3 in linked-mastoid reference,
    per unit at the origin."""
    centre = POSITIONS[origin] if isinstance(origin, str) else np.asarray(origin)
    g = gains(centre, spread_m, [FRONTAL, *MASTOIDS[montage]])
    return float(g[0] - np.mean(g[1:]))


def on_scalp(point):
    """`point` brought onto the head's sphere (HEAD_CENTRE_M, HEAD_RADIUS_M), along its radius."""
    radial = np.asarray(point, dtype=float) - HEAD_CENTRE_M
    return HEAD_CENTRE_M + HEAD_RADIUS_M * radial / np.linalg.norm(radial)


def scalp_offset(centre, left_right_m, front_back_m):
    """The point of the scalp `left_right_m` to the right and `front_back_m` to the front of `centre` (both in the
    plane tangent to the scalp at the centre, then brought back onto the sphere along its radius: a large offset lands
    closer than its length): how a version-4 origin is drawn."""
    centre = on_scalp(centre)
    radial = (centre - HEAD_CENTRE_M) / HEAD_RADIUS_M
    tangents = []
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):      # MNE head axes: x right, y front
        t = axis - (axis @ radial) * radial
        tangents.append(t / np.linalg.norm(t))
    return on_scalp(centre + left_right_m * tangents[0] + front_back_m * tangents[1])


def rendered_electrodes(params):
    """The electrodes the generator computes: the montage, plus the recording reference when it is not in it."""
    names = list(MONTAGES[params['montage']])
    ref = params['recording_reference']
    if ref != 'ideal' and ref not in names:
        names.append(ref)
    return names


def written_channels(params):
    """The channels written in the recording: the montage without the recording reference electrode."""
    return [c for c in MONTAGES[params['montage']] if c != params['recording_reference']]


# --- signal pieces (the spectral shapes copied from tests/synthetic.py) ---------------------------------------------

def _shaped_noise(rng, n, sfreq, shape):
    """Gaussian noise of unit sd whose amplitude spectrum is `shape(f)` (smooth shapes only: a brick-wall band would put
    a step in the PSD that no 1/f model fits)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sfreq)
    spec *= shape(f)
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    sd = x.std()
    return x / sd if sd > 0 else x


def _peak(center, width):
    """A rhythm = a smooth spectral bump."""
    return lambda f: np.exp(-0.5 * ((f - center) / width) ** 2)


def _power_law(exponent, floor_hz=0.3):
    """Aperiodic activity: power ~ 1/f**exponent (amplitude ~ f**-exponent/2), flat below `floor_hz`."""
    return lambda f: np.maximum(f, floor_hz) ** (-exponent / 2.0)


def _two_slopes(exponent, exponent_high, floor_hz):
    """_power_law with its exponent turning into `exponent_high` around KNEE_HZ (a smooth bend); the same exponent =
    _power_law itself (versions 1-3)."""
    low = _power_law(exponent, floor_hz)
    if exponent_high == exponent:
        return low
    return lambda f: low(f) * (1 + (f / KNEE_HZ) ** 4) ** (-(exponent_high - exponent) / 8)


def wave_template(sfreq, d_neg, d_pos, ratio, trough_pos=0.5, sharpness=1.0, pos_sharpness=1.0, pos_peak=0.5):
    """One slow wave of unit depth starting at a down-going zero crossing (sample 0): a negative half-wave of d_neg s
    with its trough at `trough_pos` of it, then a positive half-sine of d_pos s and height `ratio`. At 0.5 the negative
    half-wave is a half-sine (version 1, kept as written so former datasets regenerate identically). Elsewhere it is
    two quarter-sines meeting at the trough: the descent over trough_pos x d_neg, the rise over the rest.
    Version 4: the negative half-wave raised to the power `sharpness` (above 1: a narrower trough, the same depth and
    zero crossings), the positive one to `pos_sharpness`, its peak moved to `pos_peak` of it; 1, 1 and 0.5 give the
    waves of versions 1-3 as they were written."""
    t = np.arange(int(round((d_neg + d_pos) * sfreq))) / sfreq
    positive = ratio * np.sin(np.pi * (t - d_neg) / d_pos)
    if trough_pos == 0.5:
        wave = np.where(t < d_neg, -np.sin(np.pi * t / d_neg), positive)
    else:
        t_trough = trough_pos * d_neg
        descent = -np.sin(np.pi / 2 * t / t_trough)
        rise = -np.cos(np.pi / 2 * (t - t_trough) / (d_neg - t_trough))
        wave = np.where(t < t_trough, descent, np.where(t < d_neg, rise, positive))
    if sharpness == 1.0 and pos_sharpness == 1.0 and pos_peak == 0.5:
        return wave
    # the positive phase: its time warped so that its peak lies at pos_peak (v ** warp = 0.5 there)
    v = np.clip((t - d_neg) / d_pos, 0.0, 1.0)
    warp = np.log(0.5) / np.log(pos_peak)
    positive = ratio * np.sin(np.pi * v ** warp) ** pos_sharpness
    return np.where(t < d_neg, -np.abs(wave) ** sharpness, positive)


def blink_template(sfreq, duration):
    """A blink seen on the scalp: a smooth positive deflection of unit height."""
    return np.hanning(max(int(round(duration * sfreq)), 3))


# --- placement -----------------------------------------------------------------------------------------------------

def _is_free(occupied, start, end, gap):
    return all(end + gap <= s or start - gap >= e for s, e in occupied)


def _place(rng, duration, t0, t1, occupied, gap, sfreq):
    """A random start (on a sample) for an event of `duration` s inside [t0, t1], `gap` s from every occupied interval,
    or None when none was found. The interval is added to `occupied`."""
    first, last = int(np.ceil(t0 * sfreq)), int(np.floor((t1 - duration) * sfreq))
    if last < first:
        return None
    for _ in range(PLACE_ATTEMPTS):
        start = int(rng.integers(first, last + 1)) / sfreq
        if _is_free(occupied, start, start + duration, gap):
            occupied.append((start, start + duration))
            return start
    return None


def _unit_sizes(rng, p, n_waves):
    """Split `n_waves` into trains and isolated waves as the placement asks: the sizes of the units (1 = isolated). A
    rest too small for a train (< train_min) becomes isolated waves."""
    share = {'isolated': 0.0, 'trains': 1.0, 'mixed': p['train_share']}[p['placement']]
    left = int(round(share * n_waves))
    sizes = []
    while left >= p['train_min']:
        k = min(int(rng.integers(p['train_min'], p['train_max'] + 1)), left)
        sizes.append(k)
        left -= k
    sizes += [1] * (n_waves - sum(sizes))
    return sorted(sizes, reverse=True)      # the trains first: harder to fit


def _draw_wave(rng, p, scale_ptp, scale_dur):
    """One wave's PTP (F3, linked mastoids), ratio and half-wave durations, drawn always in the same order."""
    ptp = max(rng.normal(p['sw_ptp_uV'], p['sw_ptp_sd_uV']), 1.0) * scale_ptp
    ratio = max(rng.normal(p['sw_ratio'], p['sw_ratio_sd']), 0.0)
    d_neg = max(rng.normal(p['sw_d_neg_s'], p['sw_d_neg_sd_s']), 0.05) * scale_dur
    d_pos = max(rng.normal(p['sw_d_pos_s'], p['sw_d_pos_sd_s']), 0.05) * scale_dur
    return ptp, ratio, d_neg, d_pos


def _draw_troughs(rng, p, size):
    """The trough positions of `size` waves: the mean when the sd is 0 (nothing drawn, so the stream of version 1
    datasets is untouched), else drawn and clipped to TROUGH_POS_RANGE."""
    if p['sw_trough_pos_sd'] <= 0:
        return [float(p['sw_trough_pos'])] * size
    return [float(v) for v in np.clip(rng.normal(p['sw_trough_pos'], p['sw_trough_pos_sd'], size), *TROUGH_POS_RANGE)]


def _origin(rng, p, extent):
    """Where a wave starts: around `sw_origin` (global) or around a random electrode of the cap (local)."""
    centre = (POSITIONS[p['sw_origin']] if extent == 'global'
              else POSITIONS[LOCAL_ORIGINS[rng.integers(len(LOCAL_ORIGINS))]])
    return centre + rng.normal(0, p['origin_jitter_cm'] / 100, 3)


# --- the slow waves by stage (version 4) ----------------------------------------------------------------------------

def _truncated_normal(rng, mean, sd, low, high, size):
    """`size` values of a normal law kept within [low, high], drawn through its inverse: exactly `size` uniform draws
    whatever the values, so the next draws of the stream do not move when a mean changes. SD 0: the mean (the draws
    made all the same)."""
    u = rng.random(size)
    if sd <= 0:
        return np.full(size, float(np.clip(mean, low, high)))
    a, b = norm.cdf([(low - mean) / sd, (high - mean) / sd])
    return np.clip(mean + sd * norm.ppf(a + u * (b - a)), low, high)


def _draw_stage_waves(rng, law, k, scale_ptp=1.0, scale_dur=1.0):
    """`k` waves of one stage's law (a column of `stage_waves`): their PTP (F3, linked mastoids) and ratio
    (log-normal), half-waves and trough positions (normal, kept within limits), drawn in that order."""
    ptp = law['ptp_uV'] * np.exp(law['ptp_log_sd'] * rng.standard_normal(k)) * scale_ptp
    ratio = law['ratio'] * np.exp(law['ratio_log_sd'] * rng.standard_normal(k))
    d_neg = _truncated_normal(rng, law['d_neg_s'], law['d_neg_sd_s'], *HALF_WAVE_RANGE_S, k) * scale_dur
    d_pos = _truncated_normal(rng, law['d_pos_s'], law['d_pos_sd_s'], *HALF_WAVE_RANGE_S, k) * scale_dur
    trough = _truncated_normal(rng, law['trough_pos'], law['trough_pos_sd'], *TROUGH_POS_RANGE, k)
    return ptp, ratio, d_neg, d_pos, trough


def _draw_origins(rng, p, k, local_allowed=True):
    """Where `k` waves start and how far they spread (version 4): a global wave on the scalp around `sw_origin`
    (origin_sd_lr_cm left-right, origin_sd_ap_cm front-back) with a spread of its own (log-normal around sw_spread_cm,
    kept within SPREAD_RANGE_CM); a local one (`local_share`) around a random electrode of the cap (origin_jitter_cm)
    with local_spread_cm. Returns (extents, origins, spreads in m), drawn in the same order whatever the values."""
    local = (rng.random(k) < p['local_share']) & local_allowed
    electrodes = rng.integers(len(LOCAL_ORIGINS), size=k)
    offsets = rng.standard_normal((k, 2))
    spreads = np.clip(p['sw_spread_cm'] * np.exp(p['sw_spread_log_sd'] * rng.standard_normal(k)), *SPREAD_RANGE_CM)
    extents, origins, out = [], [], []
    for j in range(k):
        if local[j]:
            jitter = p['origin_jitter_cm'] / 100
            origins.append(scalp_offset(POSITIONS[LOCAL_ORIGINS[electrodes[j]]], jitter * offsets[j, 0],
                                        jitter * offsets[j, 1]))
            extents.append('local')
            out.append(p['local_spread_cm'] / 100)
        else:
            origins.append(scalp_offset(POSITIONS[p['sw_origin']], p['origin_sd_lr_cm'] / 100 * offsets[j, 0],
                                        p['origin_sd_ap_cm'] / 100 * offsets[j, 1]))
            extents.append('global')
            out.append(float(spreads[j]) / 100)
    return extents, origins, out


def _waves_by_stage(rng, p, block, t0, t1, sfreq, names, max_delay, frontal_gain, ids, truth, channels, occupied):
    """Version 4: the slow waves of one block, in order. Each wave follows the previous one at once (a train) with the
    chance `train_share` of its stage, after a pause otherwise: the pauses are exponential and share the block's free
    time (one more pause's worth left at its end). Waves that do not fit in the block are left out. `ids` = [last event
    number, last train number], updated. Returns a warning or None."""
    law = p['stage_waves'][block['stage']]
    k = int(round(block['sw_density'] * block['minutes']))
    if k == 0:
        return None
    ptp, ratio, d_neg, d_pos, trough = _draw_stage_waves(rng, law, k, block['amp_scale'])
    linked = rng.random(k) < law['train_share']
    jitter = np.abs(rng.normal(0.0, p['train_gap_sd_s'], k))
    pauses = rng.exponential(1.0, k)
    extents, origins, spreads = _draw_origins(rng, p, k)
    linked[0] = False                       # the first wave of a block starts a unit
    lengths = np.round((d_neg + d_pos) * sfreq).astype(int)
    in_train = np.where(linked, np.round(jitter * sfreq).astype(int), 0)
    room = int(np.floor((t1 - t0 - max_delay) * sfreq))
    fit = int(np.searchsorted(np.cumsum(lengths + in_train), room, side='right'))
    warning = None
    if fit < k:
        warning = (f"{k - fit} of {k} slow waves of block {block['stage']} ({block['minutes']} min) could not be "
                   f"placed: they last longer than the block, lower the density")
    if fit == 0:
        return warning
    lengths, in_train, linked = lengths[:fit], in_train[:fit], linked[:fit]
    free = room - int(np.sum(lengths + in_train))
    pauses = np.where(linked, 0.0, pauses[:fit])
    units = int(np.sum(~linked))
    pause_samples = np.floor(pauses / pauses.sum() * free * units / (units + 1)).astype(int)
    starts = (int(np.ceil(t0 * sfreq)) + np.cumsum(in_train + pause_samples)
              + np.concatenate([[0], np.cumsum(lengths)[:-1]]))
    shape = (float(p['sw_sharpness']), float(p['sw_pos_sharpness']), float(p['sw_pos_peak']))
    unit = np.cumsum(~linked)               # the unit (a train or an isolated wave) of each wave, in order
    sizes = np.bincount(unit)
    first = np.searchsorted(unit, unit)     # the first wave of each wave's unit
    for j in range(fit):
        size = sizes[unit[j]]
        if size > 1 and not linked[j]:
            ids[1] += 1
        position = j - int(first[j]) + 1
        ids[0] += 1
        ptp_ref = float(ptp[j]) * (p['local_amp_scale'] if extents[j] == 'local' else 1.0)
        amp = ptp_ref / ((1 + ratio[j]) * frontal_gain)
        truth.append(_wave_rows(ids[0], 'sw', extents[j], ids[1] if size > 1 else 0, position if size > 1 else 0,
                                block['stage'], origins[j], spreads[j], int(starts[j]), sfreq, float(d_neg[j]),
                                float(d_pos[j]), amp, float(ratio[j]), ptp_ref, float(trough[j]), shape))
        channels += _channel_rows(ids[0], origins[j], spreads[j], starts[j] / sfreq, trough[j] * d_neg[j], names,
                                  p['speed_m_s'], sfreq)
        occupied.append((starts[j] / sfreq, (starts[j] + lengths[j]) / sfreq + max_delay))
    return warning


# --- the generator -------------------------------------------------------------------------------------------------

# ground truth: one row per event (times at its origin), one row per event x electrode (what each electrode sees)
TRUTH_COLUMNS = ['event_id', 'kind', 'subtype', 'extent', 'train_id', 'train_pos', 'stage', 'origin_x_m', 'origin_y_m',
                 'origin_z_m', 'spread_cm', 'start_s', 'neg_peak_s', 'mid_crossing_s', 'pos_peak_s', 'end_s', 'd_neg_s',
                 'd_pos_s', 'amp_uV', 'ratio', 'trough_pos', 'ptp_ref_uV', 'sharpness', 'pos_sharpness', 'pos_peak']
# the truth columns version 4 added (a table written before has none: its waves are half-sines)
SHAPE_COLUMNS = ['sharpness', 'pos_sharpness', 'pos_peak']
TRUTH_CHANNEL_COLUMNS = ['event_id', 'channel', 'gain', 'delay_s', 'start_s', 'neg_peak_s']


def _wave_rows(event_id, kind, extent, train_id, train_pos, stage, origin, spread_m, start_sample, sfreq, d_neg, d_pos,
               amp, ratio, ptp_ref, trough_pos=0.5, shape=(1.0, 1.0, 0.5)):
    """The ground-truth row of a slow wave or a distractor (times at the origin, on samples). `shape` = the
    sharpness of the negative and positive half-waves and where the positive peak lies (version 4)."""
    n = int(round((d_neg + d_pos) * sfreq))
    start = start_sample / sfreq
    sharpness, pos_sharpness, pos_peak = shape
    return {'event_id': event_id, 'kind': kind, 'subtype': '', 'extent': extent, 'train_id': train_id,
            'train_pos': train_pos, 'stage': stage, 'origin_x_m': origin[0], 'origin_y_m': origin[1],
            'origin_z_m': origin[2], 'spread_cm': spread_m * 100, 'start_s': start,
            'neg_peak_s': start + trough_pos * d_neg, 'mid_crossing_s': start + d_neg,
            'pos_peak_s': start + d_neg + pos_peak * d_pos, 'end_s': (start_sample + n) / sfreq,
            'd_neg_s': d_neg, 'd_pos_s': d_pos, 'amp_uV': amp, 'ratio': ratio, 'trough_pos': trough_pos,
            'ptp_ref_uV': ptp_ref, 'sharpness': sharpness, 'pos_sharpness': pos_sharpness, 'pos_peak': pos_peak}


def _channel_rows(event_id, origin, spread_m, start_s, trough_s, names, speed, sfreq, gain_override=None):
    """One ground-truth row per electrode: its gain, its delay (on samples) and the times seen on it (`trough_s` = the
    trough's time after the start, None for an artefact)."""
    g = gains(origin, spread_m, names) if gain_override is None else gain_override
    rows = []
    for name, gain in zip(names, g):
        delay = 0.0
        if speed > 0:
            delay = round(np.linalg.norm(POSITIONS[name] - origin) / speed * sfreq) / sfreq
        rows.append({'event_id': event_id, 'channel': name, 'gain': float(gain), 'delay_s': delay,
                     'start_s': start_s + delay,
                     'neg_peak_s': start_s + delay + trough_s if trough_s is not None else np.nan})
    return rows


def generate(params, max_minutes=None, progress=None):
    """One simulated dataset. `max_minutes` shortens the blocks in proportion (tests). `progress(done, total)` is
    called once per electrode of the background (by stage: once per block x electrode). Returns a dict: data (written
    channels x samples, uV), ch_names,
    sfreq, stages (per 30 s epoch), truth, truth_channels (DataFrames), params (complete), rendered_names (the electrodes
    the truth covers), global_spread_cm, warnings (list of str)."""
    p = check_params(params)
    blocks = scaled_blocks(p['blocks'], max_minutes)
    p['blocks'] = blocks            # the parameters say what was generated (a preview regenerates as a preview)
    sfreq = float(p['sfreq'])
    montage = p['montage']
    names = rendered_electrodes(p)
    stages = stages_per_epoch(blocks)
    n = int(round(len(stages) * EPOCH_S * sfreq))
    total_s = n / sfreq
    # spawn(9) gives the same first six streams as version 1's spawn(6) and the same seven as version 2's spawn(7): the
    # trough positions came with version 2, theta and beta (background by stage) with version 3
    streams = np.random.SeedSequence(int(p['seed'])).spawn(9)
    (rng_bg, rng_alpha, rng_spindle, rng_sw, rng_dist, rng_art, rng_trough, rng_theta,
     rng_beta) = [np.random.default_rng(s) for s in streams]
    by_stage = p['background'] == 'by stage'
    waves_by_stage = p['slow_waves'] == 'by stage'
    shape = (float(p['sw_sharpness']), float(p['sw_pos_sharpness']), float(p['sw_pos_peak']))
    warnings = []

    # a global wave's spread: set by the mastoid fraction (versions 1-3) or the median of its law (by stage, from the
    # point of the scalp under sw_origin)
    if waves_by_stage:
        spread_global = p['sw_spread_cm'] / 100
        nominal_origin = on_scalp(POSITIONS[p['sw_origin']])
    else:
        spread_global = global_spread_m(montage, p['mastoid_fraction'], p['sw_origin'])
        nominal_origin = p['sw_origin']
    # converts a PTP on F3 in linked-mastoid reference into the depth of the negative half-wave at the origin
    frontal_gain = frontal_linked_gain(montage, spread_global, nominal_origin)
    speed = p['speed_m_s']
    max_delay = HEAD_SPAN_M / speed if speed > 0 else 0.0

    block_bounds = []
    t = 0.0
    for b in blocks:
        block_bounds.append((t, t + b['minutes'] * 60))
        t += b['minutes'] * 60

    truth, channels, occupied = [], [], []
    event_id = 0

    # slow waves: isolated waves and trains, placed block by block
    train_id = 0
    for (b0, b1), b in zip(block_bounds, blocks):
        t0, t1 = max(b0, EDGE_S), min(b1, total_s - EDGE_S)
        if waves_by_stage:
            ids = [event_id, train_id]
            warning = _waves_by_stage(rng_sw, p, b, t0, t1, sfreq, names, max_delay, frontal_gain, ids, truth,
                                      channels, occupied)
            event_id, train_id = ids
            if warning:
                warnings.append(warning)
            continue
        n_waves = int(round(b['sw_density'] * b['minutes']))
        skipped = 0
        for size in _unit_sizes(rng_sw, p, n_waves):
            waves = [_draw_wave(rng_sw, p, b['amp_scale'], 1.0) for _ in range(size)]
            troughs = _draw_troughs(rng_trough, p, size)
            gaps = np.abs(rng_sw.normal(0, p['train_gap_sd_s'], size - 1)) if size > 1 else np.array([])
            extent = 'local' if rng_sw.random() < p['local_share'] else 'global'
            origin = _origin(rng_sw, p, extent)
            spread = spread_global if extent == 'global' else p['local_spread_cm'] / 100
            local_scale = p['local_amp_scale'] if extent == 'local' else 1.0
            lengths = [int(round((dn + dp) * sfreq)) for _, _, dn, dp in waves]
            gap_samples = [int(round(g * sfreq)) for g in gaps]
            duration = (sum(lengths) + sum(gap_samples)) / sfreq + max_delay
            start = _place(rng_sw, duration, t0, t1, occupied, p['min_gap_s'], sfreq)
            if start is None:
                skipped += size
                continue
            if size > 1:
                train_id += 1
            sample = int(round(start * sfreq))
            for k, (ptp, ratio, d_neg, d_pos) in enumerate(waves):
                event_id += 1
                ptp_ref = ptp * local_scale
                amp = ptp_ref / ((1 + ratio) * frontal_gain)
                truth.append(_wave_rows(event_id, 'sw', extent, train_id if size > 1 else 0, k + 1 if size > 1 else 0,
                                        b['stage'], origin, spread, sample, sfreq, d_neg, d_pos, amp, ratio, ptp_ref,
                                        troughs[k], shape))
                channels += _channel_rows(event_id, origin, spread, sample / sfreq, troughs[k] * d_neg, names, speed,
                                          sfreq)
                sample += lengths[k] + (gap_samples[k] if k < size - 1 else 0)
        if skipped:
            warnings.append(f"{skipped} of {n_waves} slow waves of block {b['stage']} ({b['minutes']} min) could not be "
                            f"placed: the density is too high for the block, lower it or the minimal gap")

    # distractors: smaller, faster delta waves (global), kept EVENT_GAP_S from the slow waves; per minute of the whole
    # night (uniform background) or of each stage (by stage). With the slow waves by stage, each one is a wave of its
    # stage's law, scaled, starting where a global wave would
    for (b0, b1), b in zip(block_bounds, blocks):
        t0, t1 = max(b0, EDGE_S), min(b1, total_s - EDGE_S)
        density = p['stage_background'][b['stage']]['distractor_density'] if by_stage else p['distractor_density']
        n_dist = int(round(density * b['minutes']))
        for _ in range(n_dist):
            if waves_by_stage:
                drawn = _draw_stage_waves(rng_dist, p['stage_waves'][b['stage']], 1,
                                          p['distractor_amp_scale'] * b['amp_scale'], p['distractor_dur_scale'])
                ptp, ratio, d_neg, d_pos, trough = [float(v[0]) for v in drawn]
                _extents, origins, spreads = _draw_origins(rng_dist, p, 1, local_allowed=False)
                origin, spread = origins[0], spreads[0]
            else:
                ptp, ratio, d_neg, d_pos = _draw_wave(rng_dist, p, p['distractor_amp_scale'] * b['amp_scale'],
                                                      p['distractor_dur_scale'])
                origin = _origin(rng_dist, p, 'global')
                trough, spread = 0.5, spread_global
            length = int(round((d_neg + d_pos) * sfreq)) / sfreq
            start = _place(rng_dist, length + max_delay, t0, t1, occupied, EVENT_GAP_S, sfreq)
            if start is None:
                continue
            event_id += 1
            sample = int(round(start * sfreq))
            amp = ptp / ((1 + ratio) * frontal_gain)
            truth.append(_wave_rows(event_id, 'distractor', 'global', 0, 0, b['stage'], origin, spread, sample,
                                    sfreq, d_neg, d_pos, amp, ratio, ptp, trough, shape))
            channels += _channel_rows(event_id, origin, spread, sample / sfreq, trough * d_neg, names, speed, sfreq)

    # artefacts: blinks in W (frontal, positive), movement bursts (all channels), sweat episodes (slow drift)
    artefact_rows = []
    for (b0, b1), b in zip(block_bounds, blocks):
        if b['stage'] != 'W':
            continue
        t0, t1 = max(b0, EDGE_S), min(b1, total_s - EDGE_S)
        for _ in range(int(round(p['blink_density'] * b['minutes']))):
            duration = round(rng_art.uniform(0.3, 0.5) * sfreq) / sfreq
            origin = POSITIONS[BLINK_ORIGIN] + rng_art.normal(0, 0.01, 3)
            start = _place(rng_art, duration, t0, t1, occupied, EVENT_GAP_S, sfreq)
            if start is not None:
                artefact_rows.append(('blink', b['stage'], start, start + duration, origin, BLINK_SPREAD_CM / 100,
                                      p['blink_uV'], None))
    for _ in range(int(p['movement_bursts'])):
        duration = round(rng_art.uniform(2.0, 5.0) * sfreq) / sfreq
        start = _place(rng_art, duration, EDGE_S, total_s - EDGE_S, occupied, EVENT_GAP_S, sfreq)
        if start is not None:
            artefact_rows.append(('movement', '', start, start + duration, None, None, p['movement_uV'],
                                  rng_art.uniform(0.5, 1.0, len(names))))
    for _ in range(int(p['sweat_episodes'])):
        duration = round(rng_art.uniform(30.0, 90.0) * sfreq) / sfreq
        first, last = int(np.ceil(EDGE_S * sfreq)), int(np.floor((total_s - EDGE_S - duration) * sfreq))
        if last < first:
            continue
        start = int(rng_art.integers(first, last + 1)) / sfreq
        origin = _origin(rng_art, p, 'local')
        artefact_rows.append(('sweat', '', start, start + duration, origin, spread_global, p['sweat_uV'], None))
    for subtype, stage, start, end, origin, spread, amp, factors in artefact_rows:
        event_id += 1
        if stage == '':
            stage = stages[min(int(start // EPOCH_S), len(stages) - 1)]
        truth.append({'event_id': event_id, 'kind': 'artefact', 'subtype': subtype, 'extent': '', 'train_id': 0,
                      'train_pos': 0, 'stage': stage,
                      'origin_x_m': origin[0] if origin is not None else np.nan,
                      'origin_y_m': origin[1] if origin is not None else np.nan,
                      'origin_z_m': origin[2] if origin is not None else np.nan,
                      'spread_cm': spread * 100 if spread is not None else np.nan,
                      'start_s': start, 'neg_peak_s': np.nan, 'mid_crossing_s': np.nan,
                      'pos_peak_s': (start + end) / 2 if subtype == 'blink' else np.nan, 'end_s': end,
                      'd_neg_s': np.nan, 'd_pos_s': np.nan, 'amp_uV': amp, 'ratio': np.nan, 'trough_pos': np.nan,
                      'ptp_ref_uV': np.nan})
        if factors is not None:
            gain = factors
        else:
            gain = gains(origin, spread, names)
        channels += _channel_rows(event_id, origin if origin is not None else np.zeros(3), spread or 1.0, start, None,
                                  names, 0.0, sfreq, gain_override=gain)

    truth = pd.DataFrame(truth, columns=TRUTH_COLUMNS)
    channels = pd.DataFrame(channels, columns=TRUTH_CHANNEL_COLUMNS)

    # the signal, in the ideal reference
    if by_stage:
        data = _background_by_stage(rng_bg, p, names, n, sfreq, blocks, progress)
        for rng, rhythm in zip((rng_alpha, rng_theta, rng_beta), STAGE_RHYTHMS):
            data += _rhythm_by_stage(rng, p, rhythm, names, n, sfreq, blocks)
        data += _spindles_by_stage(rng_spindle, p, names, n, sfreq, blocks, block_bounds)
    else:
        data = _background(rng_bg, p, names, n, sfreq, progress)
        data += _alpha(rng_alpha, p, names, n, sfreq, blocks)
        data += _spindles(rng_spindle, p, names, n, sfreq, blocks, block_bounds)
    data += render_events(truth, channels, names, sfreq, n, kinds=('sw', 'distractor', 'blink'))
    data += _noise_artefacts(rng_art, truth, channels, names, n, sfreq)

    # the recording reference: its potential subtracted from every channel, the electrode not written
    ref = p['recording_reference']
    if ref != 'ideal':
        data = data - data[names.index(ref)]
    written = written_channels(p)
    data = data[[names.index(c) for c in written]]

    return {'data': data, 'ch_names': written, 'sfreq': sfreq, 'stages': stages, 'truth': truth,
            'truth_channels': channels, 'params': p, 'blocks': blocks, 'rendered_names': names,
            'global_spread_cm': spread_global * 100, 'warnings': warnings}


def _background(rng, p, names, n, sfreq, progress):
    """1/f^beta noise on every electrode: a spatially smooth part (a few random sources) mixed with an independent
    part, plus the white amplifier floor."""
    out = np.zeros((len(names), n))
    if p['bg_uV'] > 0:
        smooth = np.zeros((len(names), n))
        for _ in range(BACKGROUND_SOURCES):
            origin = POSITIONS[LOCAL_ORIGINS[rng.integers(len(LOCAL_ORIGINS))]] + rng.normal(0, 0.01, 3)
            course = _shaped_noise(rng, n, sfreq, _power_law(p['bg_exponent']))
            smooth += np.outer(gains(origin, BACKGROUND_SPREAD_CM / 100, names), course)
        sd = smooth.std(axis=1, keepdims=True)
        smooth = np.divide(smooth, sd, out=np.zeros_like(smooth), where=sd > 0)
    c = p['bg_spatial_corr']
    # electrode by electrode: a recording-reference electrode added last leaves the montage's noise as it is
    for i in range(len(names)):
        if p['bg_uV'] > 0:
            independent = _shaped_noise(rng, n, sfreq, _power_law(p['bg_exponent']))
            out[i] = p['bg_uV'] * (np.sqrt(1 - c) * independent + np.sqrt(c) * smooth[i])
        out[i] += p['white_uV'] * rng.standard_normal(n)
        if progress:
            progress(i + 1, len(names))
    return out


def _stage_mask(blocks, n, sfreq, wanted):
    mask = np.zeros(n, dtype=bool)
    t = 0
    for b in blocks:
        length = int(round(b['minutes'] * 60 * sfreq))
        if b['stage'] in wanted:
            mask[t:t + length] = True
        t += length
    return mask


def _alpha(rng, p, names, n, sfreq, blocks):
    """Occipital alpha (10 Hz bump) during the W blocks."""
    out = np.zeros((len(names), n))
    mask = _stage_mask(blocks, n, sfreq, ('W',))
    if p['alpha_uV'] > 0 and mask.any():
        course = _shaped_noise(rng, n, sfreq, _peak(10.0, 0.8)) * mask
        out += np.outer(p['alpha_uV'] * gains(POSITIONS[ALPHA_ORIGIN], ALPHA_SPREAD_CM / 100, names), course)
    return out


def _spindles(rng, p, names, n, sfreq, blocks, block_bounds):
    """Sleep spindles (12-14 Hz, 0.5-2 s, centroparietal) at random times in the N2 and N3 blocks."""
    course = np.zeros(n)
    for (b0, b1), b in zip(block_bounds, blocks):
        if b['stage'] not in ('N2', 'N3'):
            continue
        for _ in range(int(round(p['spindle_density'] * b['minutes']))):
            dur = rng.uniform(0.5, 2.0)
            m = int(dur * sfreq)
            start = int(rng.uniform(b0, max(b0, b1 - dur)) * sfreq)
            freq = rng.uniform(12.0, 14.0)
            end = min(start + m, n)
            course[start:end] += (np.sin(2 * np.pi * freq * np.arange(m) / sfreq) * np.hanning(m))[:end - start]
    return np.outer(p['spindle_uV'] * gains(POSITIONS[SPINDLE_ORIGIN], SPINDLE_SPREAD_CM / 100, names), course)


# --- the background by stage (version 3) ---------------------------------------------------------------------------

def _block_samples(blocks, n, sfreq):
    """The (start, end) sample of each block (as _stage_mask counts them)."""
    bounds, start = [], 0
    for b in blocks:
        end = min(start + int(round(b['minutes'] * 60 * sfreq)), n)
        bounds.append((start, end))
        start = end
    return bounds


def _crossfade_weights(start, end, n, half):
    """The weights of a block's noise over [start - half, end + half) (clipped to the recording): 1 inside, a quarter
    sine up at its start and a quarter cosine down at its end. The squared weights of two neighbouring blocks sum to 1
    sample by sample (equal power): two independent noises blended keep their amplitude, with neither a dip nor a step."""
    lo, hi = max(0, start - half), min(n, end + half)
    w = np.ones(hi - lo)
    ramp = (np.arange(2 * half) + 0.5) / (2 * half)
    if start > 0:
        w[:2 * half] = np.sin(np.pi / 2 * ramp)
    if end < n:
        w[-2 * half:] = np.cos(np.pi / 2 * ramp)
    return lo, hi, w


def _background_by_stage(rng, p, names, n, sfreq, blocks, progress):
    """1/f noise with the spectrum of each block's stage (its sd `bg_uV` and `bg_exponent` in the stage table), on the
    spatial model of _background (BACKGROUND_SOURCES smooth sources whose origins are drawn once, mixed with an
    independent part per electrode), generated block by block and blended over CROSSFADE_S at each change; plus the white
    amplifier floor. Each source and each electrode draws from its own stream (spawned in order): a recording-reference
    electrode added last leaves the montage's noise as it is."""
    out = np.zeros((len(names), n))
    origins = [POSITIONS[LOCAL_ORIGINS[rng.integers(len(LOCAL_ORIGINS))]] + rng.normal(0, 0.01, 3)
               for _ in range(BACKGROUND_SOURCES)]
    source_rngs, electrode_rngs = rng.spawn(BACKGROUND_SOURCES), rng.spawn(len(names))
    source_gains = [gains(o, BACKGROUND_SPREAD_CM / 100, names) for o in origins]
    c = p['bg_spatial_corr']
    half = int(round(CROSSFADE_S / 2 * sfreq))
    done, total = 0, len(blocks) * len(names)
    for (start, end), b in zip(_block_samples(blocks, n, sfreq), blocks):
        values = p['stage_background'][b['stage']]
        lo, hi, w = _crossfade_weights(start, end, n, half)
        shape = _two_slopes(values['bg_exponent'], values['bg_exponent_high'], values['bg_floor_hz'])
        # each piece is drawn on a length the FFT handles fast, then cut (a block plus its blend can be a prime-heavy
        # length that made the FFT three times slower)
        n_fft = next_fast_len(hi - lo, real=True)
        if values['bg_uV'] > 0:
            smooth = np.zeros((len(names), hi - lo))
            for g, source_rng in zip(source_gains, source_rngs):
                smooth += np.outer(g, _shaped_noise(source_rng, n_fft, sfreq, shape)[:hi - lo])
            sd = smooth.std(axis=1, keepdims=True)
            smooth = np.divide(smooth, sd, out=np.zeros_like(smooth), where=sd > 0)
        for i in range(len(names)):
            if values['bg_uV'] > 0:
                independent = _shaped_noise(electrode_rngs[i], n_fft, sfreq, shape)[:hi - lo]
                out[i, lo:hi] += values['bg_uV'] * w * (np.sqrt(1 - c) * independent + np.sqrt(c) * smooth[i])
            done += 1
            if progress:
                progress(done, total)
    for i in range(len(names)):
        out[i] += p['white_uV'] * electrode_rngs[i].standard_normal(n)
    return out


def _stage_envelope(blocks, n, sfreq, values):
    """The amplitude of each block's stage (`values`: {stage: amplitude}) sample by sample, ramped linearly over
    CROSSFADE_S at each change."""
    env = np.zeros(n)
    bounds = _block_samples(blocks, n, sfreq)
    for (start, end), b in zip(bounds, blocks):
        env[start:end] = values[b['stage']]
    half = int(round(CROSSFADE_S / 2 * sfreq))
    for (start, _), before, b in zip(bounds[1:], blocks[:-1], blocks[1:]):
        lo, hi = max(0, start - half), min(n, start + half)
        env[lo:hi] = np.linspace(values[before['stage']], values[b['stage']], hi - lo)
    return env


def _rhythm_by_stage(rng, p, rhythm, names, n, sfreq, blocks):
    """One rhythm of STAGE_RHYTHMS (alpha, theta or beta): a smooth spectral bump over the night at the amplitude of each
    stage, from its origin."""
    key, origin, spread_cm, centre, width = rhythm
    values = {stage: p['stage_background'][stage][key] for stage in STAGES}
    if not any(values[b['stage']] > 0 for b in blocks):
        return np.zeros((len(names), n))
    course = _shaped_noise(rng, n, sfreq, _peak(centre, width)) * _stage_envelope(blocks, n, sfreq, values)
    return np.outer(gains(POSITIONS[origin], spread_cm / 100, names), course)


def _spindles_by_stage(rng, p, names, n, sfreq, blocks, block_bounds):
    """Sleep spindles (0.5-2 s) per minute of each stage at the amplitude of the stage (the stage table), each slow and
    frontal or fast with the same chance (SLOW_SPINDLES, FAST_SPINDLES; the fast ones largest at
    `fast_spindle_origin`)."""
    courses = {'slow': np.zeros(n), 'fast': np.zeros(n)}
    for (b0, b1), b in zip(block_bounds, blocks):
        values = p['stage_background'][b['stage']]
        for _ in range(int(round(values['spindle_density'] * b['minutes']))):
            kind = 'slow' if rng.random() < 0.5 else 'fast'
            low, high = (SLOW_SPINDLES if kind == 'slow' else FAST_SPINDLES)[2]
            dur = rng.uniform(0.5, 2.0)
            m = int(dur * sfreq)
            start = int(rng.uniform(b0, max(b0, b1 - dur)) * sfreq)
            freq = rng.uniform(low, high)
            end = min(start + m, n)
            spindle = np.sin(2 * np.pi * freq * np.arange(m) / sfreq) * np.hanning(m)
            courses[kind][start:end] += values['spindle_uV'] * spindle[:end - start]
    out = np.zeros((len(names), n))
    origins = {'slow': SLOW_SPINDLES[0], 'fast': p['fast_spindle_origin']}
    for kind, (_origin_name, spread_cm, _) in (('slow', SLOW_SPINDLES), ('fast', FAST_SPINDLES)):
        out += np.outer(gains(POSITIONS[origins[kind]], spread_cm / 100, names), courses[kind])
    return out


def _noise_artefacts(rng, truth, channels, names, n, sfreq):
    """Movement bursts (broadband noise, each channel its own) and sweat episodes (slow drift < 0.5 Hz), from the
    ground truth rows (noise-based: not rebuilt by render_events)."""
    out = np.zeros((len(names), n))
    index = {c: i for i, c in enumerate(names)}
    for row in truth[truth['subtype'].isin(['movement', 'sweat'])].itertuples():
        s, e = int(round(row.start_s * sfreq)), int(round(row.end_s * sfreq))
        length = e - s
        rows = channels[channels['event_id'] == row.event_id]
        for ch, gain in zip(rows['channel'], rows['gain']):
            if row.subtype == 'movement':
                burst = rng.normal(0, 1, length) * np.hanning(length)
            else:
                burst = _shaped_noise(rng, length, sfreq, _peak(0.15, 0.1)) * np.hanning(length)
            peak = np.max(np.abs(burst))
            if peak > 0:
                out[index[ch], s:e] += gain * row.amp_uV * burst / peak
    return out


def render_events(truth, truth_channels, names, sfreq, n_samples, kinds=('sw',)):
    """The noise-free signal of the events of `kinds` ('sw', 'distractor', 'blink') on the electrodes `names`, in the
    ideal reference (uV), rebuilt from the ground-truth tables only: what the generator added, sample for sample."""
    out = np.zeros((len(names), n_samples))
    index = {c: i for i, c in enumerate(names)}
    wanted = truth[truth['kind'].isin(kinds) | truth['subtype'].isin(kinds)]
    if wanted.empty:
        return out
    per_event = dict(tuple(truth_channels[truth_channels['event_id'].isin(wanted['event_id'])].groupby('event_id')))
    for row in wanted.itertuples():
        if row.kind in ('sw', 'distractor'):
            # a truth table written by version 1 has no trough_pos (its troughs are in the middle), one written before
            # version 4 no sharpness (half-sines)
            shape = row.amp_uV * wave_template(sfreq, row.d_neg_s, row.d_pos_s, row.ratio,
                                               getattr(row, 'trough_pos', 0.5), getattr(row, 'sharpness', 1.0),
                                               getattr(row, 'pos_sharpness', 1.0), getattr(row, 'pos_peak', 0.5))
        else:
            shape = row.amp_uV * blink_template(sfreq, row.end_s - row.start_s)
        rows = per_event.get(row.event_id)
        if rows is None:
            continue
        for ch, gain, start_s in zip(rows['channel'], rows['gain'], rows['start_s']):
            if ch not in index:
                continue
            s = int(round(start_s * sfreq))
            e = min(s + len(shape), n_samples)
            if e > s:
                out[index[ch], s:e] += gain * shape[:e - s]
    return out


# --- files ---------------------------------------------------------------------------------------------------------

def dataset_files(folder, name):
    """The files of a dataset: edf, hypnogram, truth, truth_channels, json."""
    folder = Path(folder)
    return {'edf': folder / f'{name}.edf', 'hypnogram': folder / f'{name}_Hypnogram_remapped.txt',
            'truth': folder / f'{name}_truth.tsv', 'truth_channels': folder / f'{name}_truth_channels.tsv',
            'json': folder / f'{name}.json'}


def write_dataset(dataset, folder, name, extra=None):
    """Write a dataset: the EDF, the hypnogram, the two truth tables, then the JSON last (its presence says the dataset
    is complete). `extra` = more keys for the JSON (the scenario it started from, the value of a sweep). Returns the
    paths."""
    if not NAME_RE.fullmatch(name or ''):
        raise ValueError(f'dataset name {name!r}: letters, digits, _ and - only')
    files = dataset_files(folder, name)
    Path(folder).mkdir(parents=True, exist_ok=True)
    sfreq = dataset['sfreq']
    signals = []
    for ch, x in zip(dataset['ch_names'], dataset['data']):
        # a range wide enough that nothing is clipped, at least +-500 uV (16-bit steps of 0.015 uV)
        bound = max(500.0, 100.0 * np.ceil(np.max(np.abs(x)) / 100.0))
        signals.append(edfio.EdfSignal(x, sampling_frequency=sfreq, label=ch, physical_dimension='uV',
                                       physical_range=(-bound, bound)))
    edfio.Edf(signals, data_record_duration=1).write(str(files['edf']))
    files['hypnogram'].write_text('\n'.join(dataset['stages']) + '\n', encoding='utf-8')
    dataset['truth'].to_csv(files['truth'], sep='\t', index=False)
    dataset['truth_channels'].to_csv(files['truth_channels'], sep='\t', index=False)
    counts = dataset['truth'].groupby(['kind', 'subtype']).size()
    meta = {'generator': 'slowwave_sim_lib', 'library_version': LIB_VERSION,
            'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'params': dataset['params'], 'channels_written': dataset['ch_names'],
            'electrodes_rendered': dataset['rendered_names'],
            'recording_reference': dataset['params']['recording_reference'],
            'duration_s': dataset['data'].shape[1] / sfreq, 'global_spread_cm': dataset['global_spread_cm'],
            'n_events': {f'{k}/{s}' if s else k: int(v) for (k, s), v in counts.items()},
            'warnings': dataset['warnings']}
    meta.update(extra or {})
    files['json'].write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return files


def remove_dataset(folder, name):
    """Delete the files of a dataset (the JSON first: what is left is no longer listed). Returns the names deleted."""
    removed = []
    files = dataset_files(folder, name)
    for key in ('json', 'edf', 'hypnogram', 'truth', 'truth_channels'):
        if files[key].exists():
            files[key].unlink()
            removed.append(files[key].name)
    return removed


def read_meta(folder, name):
    """The JSON of a dataset (its parameters regenerate it: generate(meta['params']))."""
    return json.loads(dataset_files(folder, name)['json'].read_text(encoding='utf-8'))


def read_truth(folder, name):
    """The two ground-truth tables of a dataset."""
    files = dataset_files(folder, name)
    truth = pd.read_csv(files['truth'], sep='\t', keep_default_na=False, na_values=[''])
    truth['subtype'] = truth['subtype'].fillna('')
    truth['extent'] = truth['extent'].fillna('')
    return truth, pd.read_csv(files['truth_channels'], sep='\t')


def list_datasets(folder):
    """The complete datasets of `folder` (a JSON of this library and its EDF), and the problems met (unreadable JSON)."""
    names, problems = [], []
    for path in sorted(Path(folder).glob('*.json')):
        try:
            meta = json.loads(path.read_text(encoding='utf-8'))
        except Exception as e:
            problems.append(f'{path.name}: unreadable ({e})')
            continue
        if meta.get('generator') == 'slowwave_sim_lib' and dataset_files(folder, path.stem)['edf'].exists():
            names.append(path.stem)
    return names, problems
