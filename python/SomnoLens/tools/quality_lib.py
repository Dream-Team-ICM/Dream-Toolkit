"""Signal-quality computation of tool 6 (6_quality_overview_voila), shared with tool 0.

Moved verbatim from tool 6 (its shared-function cell, and the computation lines of its run loop): tool 6 and
tool 0's step 5 call the same code, so they give the same numbers by construction. Edit here, never in a
notebook.

Format-agnostic: everything works on an already-loaded mne Raw (µV = get_data() * 1e6). Reading the recording
(EDF, BrainVision, Curry: recording_lib) stays in the notebooks.
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import kurtosis as scipy_kurtosis, skew as scipy_skew

import channel_check_lib as CC
from edf_io_lib import HD_CHANNEL_THRESHOLD   # the dense layout of the figures above 12 channels (same folder)
from edf_io_lib import draw_hypnogram         # the toolkit's hypnogram, one look everywhere


# ---------------------------------------------------------------------------------------------------------
# Metrics, flags and figures (tool 6's shared-function cell)
# ---------------------------------------------------------------------------------------------------------
def odd(x):
    """Return nearest odd integer to x (required by savgol_filter)."""
    n = int(round(x))
    if n % 2 != 0:
        return n
    return n - 1 if abs(x - (n - 1)) <= abs((n + 1) - x) else n + 1


# Robust percentiles bounding the histogram used for the Savitzky-Golay curve + peak detection
# (see compute_signal_metrics); keeps the amplitude range from being stretched by rare extremes.
HIST_CLIP_PCT = (0.5, 99.5)
DISPLAY_YLIM_UV = 500.0     # see display_limits


FLAT_MIN_S = 0.05     # a flat stretch counts from 50 ms on (see compute_signal_metrics)


def compute_signal_metrics(sig_uV, phys_min_uV, phys_max_uV, sfreq):
    """Compute all quality metrics for one EEG channel (unfiltered signal, in uV, sampled at `sfreq` Hz)."""
    cur_std = float(np.std(sig_uV))
    u = np.unique(sig_uV)

    # Flat signal: share of the samples inside a stretch where the signal holds still (consecutive samples within
    # 2x the ADC resolution, at least 0.06 uV) for FLAT_MIN_S or more. No EEG holds still for 50 ms, while a quiet
    # channel at a high sampling rate often has neighbouring samples closer than 0.06 uV: counting every still pair,
    # as before 2026-11-12, flagged clean channels at 500 Hz.
    if len(u) > 1:
        res = float(np.min(np.abs(np.diff(u))))
        flat_atol = max(2 * res, 0.06)
    else:
        flat_atol = 0.06
    still = np.isclose(np.diff(sig_uV), 0, atol=flat_atol, rtol=0.0)
    edges = np.diff(np.concatenate([[0], still.astype(np.int8), [0]]))
    run_lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    min_run = int(np.ceil(FLAT_MIN_S * sfreq))
    flat_pct = float(run_lengths[run_lengths >= min_run].sum() / max(still.size, 1)) * 100

    # EDF physical bounds: fraction of samples at/near the header declared limits.
    # Detects saturation at the EDF dynamic range boundary (hard clipping).
    if not (np.isnan(phys_min_uV) or np.isnan(phys_max_uV)):
        bounds_pct = float(
            ((sig_uV <= phys_min_uV + 0.5) | (sig_uV >= phys_max_uV - 0.5)).mean()
        ) * 100
    else:
        bounds_pct = 0.0

    # Histogram + Savitzky-Golay smoothing + peak detection.
    # The histogram feeding the SG curve + peaks is bounded to robust percentiles (HIST_CLIP_PCT).
    # Without it, rare extreme samples (DC drift/artifacts on DC-coupled data, occasional spikes on
    # EDF) stretch the amplitude range, inflating the Scott bin count and the 0.02*n_bins smoothing
    # window -> the curve over-smooths into a dome/flat line. Clipping concentrates the bins on the
    # bulk of the signal so the curve tracks the distribution and resolves real modes.
    # SG window = 2% of bin count (at least 5); peak prominence = 25% of the histogram maximum.
    # hist_extreme_pct stays on the FULL-range histogram (it is a clipping proxy on the outer bins).
    if cur_std < 1e-10 or len(u) < 3:
        histo_full, edges_full = np.histogram(sig_uV, bins=10)
    else:
        histo_full, edges_full = np.histogram(sig_uV, bins='scott')

    if cur_std < 1e-10 or len(u) < 3:
        histo, edges = histo_full, edges_full          # degenerate/flat channel: no clip
        sg_window = 5
    else:
        lo, hi = np.percentile(sig_uV, HIST_CLIP_PCT)
        if hi > lo:
            histo, edges = np.histogram(sig_uV, bins='scott', range=(float(lo), float(hi)))
        else:
            histo, edges = histo_full, edges_full      # degenerate robust range: fall back to full
        sg_window = max(5, odd(0.02 * len(histo)))
    bin_centers = (edges[:-1] + edges[1:]) / 2
    y_smooth = savgol_filter(histo.astype(float), window_length=sg_window, polyorder=3)
    prom_thresh = 0.25 * float(np.max(y_smooth)) if np.max(y_smooth) > 0 else 0.0
    peaks, _ = find_peaks(y_smooth, prominence=prom_thresh)

    # Extreme histogram bins: fraction of samples in the outermost bins.
    # Proxy for in-range clipping (signal saturating within the declared EDF physical range).
    total = float(np.sum(histo_full))
    hist_extreme_pct = float((histo_full[0] + histo_full[-1]) / total * 100) if total > 0 else 0.0

    # Percentile-based amplitude metrics: robust characterization of the signal tail.
    # p99 / p99.9 of |amplitude| capture sustained artifacts (movement bursts, electrode pops)
    # without being dominated by a single sample like the max would be.
    abs_uV = np.abs(sig_uV)

    # Distribution statistics.
    # Fischer kurtosis: 0 = normal; >0 = heavy tails/spikes; <0 = flat/platykurtic.
    return {
        'mean_uV': float(np.mean(sig_uV)),
        'std_uV': cur_std,
        'kurtosis': float(scipy_kurtosis(sig_uV, fisher=True)),
        'skewness': float(scipy_skew(sig_uV)),
        'p99_abs_uV': float(np.percentile(abs_uV, 99.0)),
        'p999_abs_uV': float(np.percentile(abs_uV, 99.9)),
        'flat_pct': flat_pct,
        'bounds_pct': bounds_pct,
        'hist_extreme_pct': hist_extreme_pct,
        'n_peaks': int(len(peaks)),
        'histo': histo,
        'edges': edges,
        'bin_centers': bin_centers,
        'y_smooth': y_smooth,
        'peaks': peaks,
    }


def flag_channel(metrics, thresholds):
    """Return list of flag reasons for a channel, or empty list if within all thresholds."""
    reasons = []
    if metrics['flat_pct'] > thresholds['flat_pct']:
        reasons.append(f"flat_pct={metrics['flat_pct']:.1f}% > {thresholds['flat_pct']}%")
    if metrics['bounds_pct'] > thresholds['bounds_pct']:
        reasons.append(f"bounds_pct={metrics['bounds_pct']:.2f}% > {thresholds['bounds_pct']}%")
    if metrics['n_peaks'] >= thresholds['n_peaks']:
        shape = 'bimodal' if metrics['n_peaks'] == 2 else 'multimodal'
        reasons.append(f"n_peaks={metrics['n_peaks']} ({shape})")
    # Low std detects dead or near-dead channels (normal EEG std >> 5 µV).
    # Kurtosis was removed: EEG PSG has physiologically high kurtosis (spindles, K-complexes)
    # causing too many false positives (baseline Fp1 kurtosis ~466).
    if metrics['std_uV'] < thresholds['std_low']:
        reasons.append(f"std={metrics['std_uV']:.2f} µV < {thresholds['std_low']} µV (dead/flat channel)")
    # Extreme histogram bins proxy for in-range clipping (signal saturating within
    # the declared EDF physical range, undetectable via bounds_pct alone).
    if metrics['hist_extreme_pct'] > thresholds['hist_extreme_pct']:
        reasons.append(f"hist_extreme={metrics['hist_extreme_pct']:.2f}% > {thresholds['hist_extreme_pct']}%")
    return reasons


def plot_histogram_figure(metrics, ch_name, y_max=None, x_lim=None):
    """Return a matplotlib figure with the signal amplitude distribution."""
    edges = metrics['edges']
    histo = metrics['histo']
    bin_centers = metrics['bin_centers']
    y_smooth = metrics['y_smooth']
    peaks = metrics['peaks']
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(edges[:-1], histo, width=edges[1] - edges[0], align='edge',
           color='#d4e8f5', edgecolor='#7ab4d0')
    ax.plot(bin_centers, y_smooth, color='#6a51a3', linewidth=2,
            label='Savitzky-Golay smooth')
    ax.plot(bin_centers[peaks], y_smooth[peaks], 'r+', markersize=10, markeredgewidth=2,
            label=f'{len(peaks)} peak(s) detected')
    ax.set_xlabel('Amplitude (μV)', fontsize=11)
    ax.set_ylabel('Counts', fontsize=11)
    if y_max is not None:
        ax.set_ylim(0, y_max * 1.05)
    if x_lim is not None:
        ax.set_xlim(-x_lim, x_lim)
    for sp in ['right', 'top']:
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=9)
    plt.tight_layout()
    return fig


def plot_psd_figure(sig_uV, sf):
    """Global PSD (Welch, 4 s windows, 50 % overlap) on the unfiltered signal."""
    # Frequency bands for visual annotation (non-overlapping, covers 0.5–30 Hz).
    BANDS = [
        (0.5,  4,  'δ',  '#cce0f5'),
        (4,    8,  'θ',  '#ccf0d8'),
        (8,   12,  'α',  '#fff2cc'),
        (12,  16,  'σ',  '#f5d0f0'),
        (16,  30,  'β',  "#ffbaba"),
    ]
    # n_overlap derived from n_per_seg (not independently from sf) to guarantee
    # n_overlap < n_per_seg regardless of floating-point rounding in sf.
    # n_fft passed explicitly to prevent MNE from defaulting it to 256 and silently
    # capping n_per_seg, which would cause n_overlap > n_per_seg.
    n_per_seg = int(4 * sf)
    n_overlap = n_per_seg // 2
    psds, freqs = mne.time_frequency.psd_array_welch(
        sig_uV[np.newaxis, :], sfreq=sf,
        fmin=0.5, fmax=min(100.0, sf / 2 - 0.5),
        n_per_seg=n_per_seg, n_overlap=n_overlap, n_fft=n_per_seg,
        verbose=False
    )
    psd_db = 10 * np.log10(np.maximum(psds[0], 1e-10))
    fig, ax = plt.subplots(figsize=(7, 3))
    for flo, fhi, label, color in BANDS:
        fhi_clipped = min(fhi, float(freqs[-1]))
        ax.axvspan(flo, fhi_clipped, alpha=0.20, color=color, zorder=0, linewidth=0)
        ax.text((flo + fhi_clipped) / 2, 0.97, label, ha='center', va='top',
                fontsize=8, color='#555', transform=ax.get_xaxis_transform())
    ax.plot(freqs, psd_db, linewidth=1.0, color='#2a6099', zorder=2)
    ax.axvline(50, color='#c0392b', linewidth=0.8, linestyle='--', alpha=0.6, zorder=3)
    ax.text(50, 0.97, '50 Hz', ha='center', va='top', fontsize=7.5,
            color='#c0392b', transform=ax.get_xaxis_transform())
    ax.set_xlabel('Frequency (Hz)', fontsize=11)
    ax.set_ylabel('Power (dB/Hz)', fontsize=11)
    ax.set_xlim(0.5, float(freqs[-1]))
    band_ticks = [t for t in [0.5, 4, 8, 12, 16, 30, 50, 70, 90] if t <= float(freqs[-1])]
    ax.set_xticks(band_ticks)
    ax.set_xticklabels([str(t) for t in band_ticks], fontsize=9)
    for sp in ['right', 'top']:
        ax.spines[sp].set_visible(False)
    plt.tight_layout()
    return fig


def plot_timeseries_figure(sig_uV, sf, y_lim):
    """Raw time series (downsampled to ~10 Hz for display), fixed Y-axis."""
    step = max(1, int(sf / 10))
    t_h = np.arange(0, len(sig_uV), step) / sf / 3600
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.plot(t_h, sig_uV[::step], linewidth=0.3, color='#2a6099', rasterized=True)
    ax.set_xlim(0, len(sig_uV) / sf / 3600)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel('Time (h)', fontsize=11)
    ax.set_ylabel('µV', fontsize=11)
    ax.axhline(0, color='#bbb', linewidth=0.5, linestyle='--')
    for sp in ['right', 'top']:
        ax.spines[sp].set_visible(False)
    plt.tight_layout()
    return fig


# --- Overview overlays: all channels superimposed, one colour per channel -----------------
# Feed the report's first section: a raw.plot_psd-style multi-channel view (time series,
# PSD, amplitude distribution) plus an across-channels metric summary. Format-agnostic
# (no EDF physical-bounds dependency), so the Curry twin reuses them unchanged.
def _channel_colors(n):
    """n visually distinct colours (turbo colormap)."""
    cmap = plt.get_cmap('turbo')
    return [cmap(i / max(1, n - 1)) for i in range(n)] if n > 1 else [cmap(0.5)]


def flag_legend(reasons):
    """A channel's flag reasons in a few words for a legend: 'flat_pct=5.0% > 3.5%' -> 'flat_pct=5.0%'."""
    return '; '.join(reason.split(' ')[0] for reason in reasons)


def _overlay_styles(ch_names, flagged=None):
    """The plot keywords of each channel of an overlay (color, alpha, label; 'thin' = a thinner line). Up to
    HD_CHANNEL_THRESHOLD channels: one colour per channel, all in the legend. Above (a high-density cap): the channels
    within thresholds in thin grey, under one legend entry, and only the `flagged` ones in colour, on top and named in
    the legend (63 names neither fit nor can be told apart by colour). `flagged`: the names of the flagged channels, or
    {name: its flag reasons} (ch_flags), and the legend then says why each one is flagged ('C3: flat_pct=5.0%')."""
    n = len(ch_names)
    reasons = {ch: flag_legend(r) for ch, r in flagged.items() if r} if isinstance(flagged, dict) else {}
    if n <= HD_CHANNEL_THRESHOLD:
        colors = _channel_colors(n)
        alpha = max(0.3, min(0.8, 10.0 / max(1, n)))  # more channels -> more transparent
        return [dict(color=colors[i], alpha=alpha, label=f'{ch}: {reasons[ch]}' if ch in reasons else ch)
                for i, ch in enumerate(ch_names)]
    flagged = [ch for ch in ch_names if ch in set(flagged or [])]
    # saturated qualitative colours: a single turbo colour is a pale green, lost among the grey lines
    colors = {ch: plt.get_cmap('tab10')(i % 10) for i, ch in enumerate(flagged)}
    grey_label = f'{n - len(flagged)} channels within thresholds'
    styles = []
    for ch in ch_names:
        if ch in colors:
            styles.append(dict(color=colors[ch], alpha=0.9, zorder=3,
                               label=f'{ch}: {reasons[ch]}' if ch in reasons else f'{ch} (flagged)'))
        else:
            styles.append(dict(color='#9e9e9e', alpha=0.35, label=grey_label, zorder=2, thin=True))
            grey_label = '_nolegend_'
    return styles


def _overlay_legend(ax, thick=False):
    """Compact per-channel legend placed to the right of the axes. `thick` (a high-density overlay): the legend lines
    drawn opaque and 2 points wide, the thin transparent traces leaving them invisible."""
    handles, labels = ax.get_legend_handles_labels()
    ncol = 1 if len(labels) <= 16 else 2
    legend = ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.01, 1.0),
                       ncol=ncol, fontsize=6.5, frameon=False, handlelength=1.2, columnspacing=0.8)
    if thick:
        for line in legend.get_lines():
            line.set_linewidth(2.0)
            line.set_alpha(1.0)


def plot_overlay_timeseries(raw, sf, y_lim=None, flagged=None):
    """Butterfly view: every channel's time series overlaid on one uV axis.
    Reads one channel at a time from `raw` (a cheap slice of the preloaded data) so the
    whole multi-channel recording is never held as a second float64 array. `flagged`: see _overlay_styles."""
    ch_names = raw.ch_names
    n_times = raw.n_times
    step = max(1, int(sf / 10))   # ~10 Hz display resolution
    t_h = np.arange(0, n_times, step) / sf / 3600
    styles = _overlay_styles(ch_names, flagged)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, ch in enumerate(ch_names):
        sig = raw.get_data(picks=[i])[0] * 1e6
        style = dict(styles[i])
        ax.plot(t_h, sig[::step], lw=0.3 * (0.6 if style.pop('thin', False) else 1.0), rasterized=True, **style)
        del sig
    ax.set_xlim(0, n_times / sf / 3600)
    if y_lim is not None:
        ax.set_ylim(-y_lim, y_lim)
    ax.axhline(0, color='#bbb', lw=0.5, ls='--')
    ax.set_xlabel('Time (h)', fontsize=11)
    ax.set_ylabel('µV', fontsize=11)
    for sp in ['right', 'top']:
        ax.spines[sp].set_visible(False)
    _overlay_legend(ax, thick=len(ch_names) > HD_CHANNEL_THRESHOLD)
    fig.subplots_adjust(right=0.82)
    return fig


def plot_overlay_distribution(raw, x_lim=None, flagged=None):
    """Amplitude distribution (density) of every channel overlaid as outline curves
    (one channel at a time). `flagged`: see _overlay_styles."""
    ch_names = raw.ch_names
    styles = _overlay_styles(ch_names, flagged)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, ch in enumerate(ch_names):
        sig = raw.get_data(picks=[i])[0] * 1e6
        bins = 'scott' if float(np.std(sig)) > 1e-10 else 10
        histo, edges = np.histogram(sig, bins=bins)
        width = edges[1] - edges[0]
        total = histo.sum()
        dens = histo / (total * width) if (total > 0 and width > 0) else histo.astype(float)
        centers = (edges[:-1] + edges[1:]) / 2
        style = dict(styles[i])
        ax.plot(centers, dens, lw=1.0 * (0.6 if style.pop('thin', False) else 1.0), **style)
        del sig
    if x_lim is not None:
        ax.set_xlim(-x_lim, x_lim)
    ax.set_xlabel('Amplitude (µV)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    for sp in ['right', 'top']:
        ax.spines[sp].set_visible(False)
    _overlay_legend(ax, thick=len(ch_names) > HD_CHANNEL_THRESHOLD)
    fig.subplots_adjust(right=0.82)
    return fig


def plot_overlay_psd(raw, sf, flagged=None):
    """Welch PSD (4 s windows) of every channel overlaid on one axis (one channel at a time). `flagged`: see
    _overlay_styles."""
    ch_names = raw.ch_names
    n_per_seg = int(4 * sf)
    n_overlap = n_per_seg // 2
    styles = _overlay_styles(ch_names, flagged)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    freqs = None
    for i, ch in enumerate(ch_names):
        sig = raw.get_data(picks=[i])[0] * 1e6
        psds, freqs = mne.time_frequency.psd_array_welch(
            sig[np.newaxis, :], sfreq=sf, fmin=0.5, fmax=min(100.0, sf / 2 - 0.5),
            n_per_seg=n_per_seg, n_overlap=n_overlap, n_fft=n_per_seg, verbose=False)
        psd_db = 10 * np.log10(np.maximum(psds[0], 1e-10))
        style = dict(styles[i])
        ax.plot(freqs, psd_db, lw=0.9 * (0.6 if style.pop('thin', False) else 1.0), **style)
        del sig, psds
    if freqs is not None:
        ax.set_xlim(0.5, float(freqs[-1]))
    ax.set_xlabel('Frequency (Hz)', fontsize=11)
    ax.set_ylabel('Power (dB/Hz)', fontsize=11)
    for sp in ['right', 'top']:
        ax.spines[sp].set_visible(False)
    _overlay_legend(ax, thick=len(ch_names) > HD_CHANNEL_THRESHOLD)
    fig.subplots_adjust(right=0.82)
    return fig


 

def build_avg_metrics_html(ch_metrics, ch_names):
    """Table of per-channel metrics summarised across channels (mean/median/min/max).
    Each metric is guarded on key presence, so bounds_pct (EDF-only) is skipped for
    float-based recordings without any code change."""
    METRICS = [
        ('std_uV', 'Std dev (\u00b5V)'), ('flat_pct', 'Flat signal (%)'),
        ('bounds_pct', 'At EDF bounds (%)'), ('hist_extreme_pct', 'Extreme histogram (%)'),
        ('p99_abs_uV', 'p99 |amplitude| (\u00b5V)'), ('p999_abs_uV', 'p99.9 |amplitude| (\u00b5V)'),
        ('kurtosis', 'Kurtosis (Fischer)'), ('skewness', 'Skewness'), ('n_peaks', 'n_peaks'),
    ]
    body = ''
    for key, label in METRICS:
        vals = [ch_metrics[ch][key] for ch in ch_names if key in ch_metrics[ch]]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        body += (f'<tr><td style="padding:4px 10px;">{label}</td>'
                 f'<td style="padding:4px 10px;text-align:right;">{arr.mean():.3g}</td>'
                 f'<td style="padding:4px 10px;text-align:right;">{np.median(arr):.3g}</td>'
                 f'<td style="padding:4px 10px;text-align:right;">{arr.min():.3g}</td>'
                 f'<td style="padding:4px 10px;text-align:right;">{arr.max():.3g}</td></tr>')
    return (
        f'<p style="margin:6px 0;">Summary across the {len(ch_names)} plotted channel(s).</p>'
        '<table style="border-collapse:collapse;font-size:0.9em;">'
        '<tr style="background:#eee;">'
        '<th style="padding:4px 10px;text-align:left;">Metric</th>'
        '<th style="padding:4px 10px;text-align:right;">Mean</th>'
        '<th style="padding:4px 10px;text-align:right;">Median</th>'
        '<th style="padding:4px 10px;text-align:right;">Min</th>'
        '<th style="padding:4px 10px;text-align:right;">Max</th></tr>'
        f'{body}</table>'
    )


# Per-metric interpretation shown as a third column in the metrics table.
METRIC_INTERPRETATIONS = {
    'Kurtosis (Fischer)': 'PSG EEG: typically ~100&ndash;300; compare across channels, a channel significantly lower than the others&nbsp;=&nbsp;suspicious',
    'Skewness': '~0&nbsp;=&nbsp;symmetric; |skew|&nbsp;&gt;&nbsp;1&nbsp;=&nbsp;notable asymmetry',
    'n_peaks (distribution)': '1&nbsp;=&nbsp;unimodal; &ge;2&nbsp;=&nbsp;irregular / suspect distribution (bimodal or multimodal: inspect the channel)',
    'p99 |amplitude|': '99% of samples are below this value&nbsp;; compare across channels&nbsp;',
    'p99.9 |amplitude|': '99.9% of samples are below this value&nbsp;; compare across channels&nbsp;',
    'Noisy vs the median channel (% epochs)': 'epochs where its std exceeds 3&times; the median channel of the epoch; '
                                              '&gt;&nbsp;20&nbsp;% = alert (not a flag)',
    'Nearly flat vs the median channel (% epochs)': 'epochs where its std is under 0.1&times; the median channel; '
                                                    '&gt;&nbsp;20&nbsp;% = alert (not a flag)',
}


# --- Custom (non-AASM) sleep stages -------------------------------------------
# Projects may intentionally keep labels outside the AASM set (W/N1/N2/N3/R). They are declared in
# config_param/custom_stages.json (written by 3_remap_hypno) and recognised so the hypnospectrogram and per-stage
# tables include them. One copy of the helpers, in edf_io_lib (this module kept its own for the Curry generator of tool
# 6, gone in phase 6 of tools/plan_brainvision.md); imported here, tool 6 still finds them in this module.
from edf_io_lib import (BASE_STAGE_COLORS, CUSTOM_STAGE_PALETTE, custom_stage_style, load_custom_stages,  # noqa: E402
                        parse_custom_field)


def compute_hypnospectrogram_sxx(sig_uV, sf, fmin=0.5, fmax=40):
    """Multitaper spectrogram of one channel, in dB, restricted to [fmin, fmax].
    Split out of plot_hypnospectrogram so the same Sxx can be computed once and used twice:
    for the per-channel figure and for the across-channel median in the Overview section.
    Returns (f, t_hours, Sxx_dB)."""
    from lspopt import spectrogram_lspopt     # the function yasa.plotting re-exports

    # Multitaper spectrogram (mirrors yasa.plot_spectrogram internals).
    nperseg = int(30 * sf)
    f, t, Sxx = spectrogram_lspopt(sig_uV, sf, nperseg=nperseg, noverlap=0)
    with np.errstate(divide='ignore'):
        Sxx = 10 * np.log10(Sxx)
    good = np.logical_and(f >= fmin, f <= fmax)
    Sxx, f = Sxx[good, :], f[good]
    t = t / 3600  # seconds -> hours
    return f, t, Sxx


# --- Display conventions of every hypnogram / hypnospectrogram of the toolkit -------------------------------
REM_COLOR = '#c0392b'          # REM in red on every hypnogram, at the line's own width (the usual PSG convention)
SPECTROGRAM_CMAP = 'viridis'   # the palette of every hypnospectrogram (tool 6, tool 0's navigator and step 5)
DEAD_EPOCH_COLOR = '#d9d9d9'   # spectrogram columns without signal (flat / disconnected epochs)


def spectrogram_colour_scale(Sxx, trimperc=2.5):
    """Colour scale of a dB spectrogram (frequency x time columns), robust to flat / disconnected stretches:
    the dead columns are left out of the percentiles and drawn grey, the span is capped at 45 dB. Shared by
    every hypnospectrogram (tool 6's figures, tool 0's navigator). Returns (Sxx with the dead columns set to
    NaN, the Normalize, the colormap)."""
    from matplotlib.colors import Normalize

    # Flat / disconnected epochs (whole 30 s columns) have near-zero power -> extreme negative
    # dB; left in, they drag the percentile colour scale down and wash the plot to one colour,
    # so exclude them from vmin/vmax and render them grey ('no signal').
    Sxx = np.where(np.isfinite(Sxx), Sxx, np.nan)
    with np.errstate(invalid='ignore'):
        col_max = np.nanmax(np.where(np.isfinite(Sxx), Sxx, -np.inf), axis=0)
    col_max[~np.isfinite(col_max)] = np.nan
    ref = np.nanmedian(col_max)
    valid = np.isfinite(col_max) & (col_max > ref - 60)   # 60 dB below the median epoch peak
    pix = Sxx[:, valid]
    pix = pix[np.isfinite(pix)]
    if pix.size < 10:        # almost everything dead -> graceful fallback
        pix = Sxx[np.isfinite(Sxx)]
    vmin, vmax = np.percentile(pix, [0 + trimperc, 100 - trimperc])
    vmin = max(vmin, vmax - 45)   # cap colour span (dB): real EEG structure fits within ~35 dB, so a few degraded low-power epochs can't stretch the scale and wash the plot to one colour
    norm = Normalize(vmin=vmin, vmax=vmax)
    Sxx[:, ~valid] = np.nan   # dead epochs rendered as the colormap 'bad' colour
    spec_cmap = plt.get_cmap(SPECTROGRAM_CMAP).with_extremes(bad=DEAD_EPOCH_COLOR)   # a copy
    return Sxx, norm, spec_cmap


def render_hypnospectrogram(f, t, Sxx, hypno_labels, custom_stages, trimperc=2.5):
    """Draw the hypnogram strip + spectrogram from an already-computed dB spectrogram.
    Split out of plot_hypnospectrogram so the Overview median spectrogram reuses the exact
    same rendering (colour scaling, dead-epoch greying) as the per-channel figures.
    Returns a Figure."""
    hypno_labels = np.asarray(hypno_labels)
    Sxx, norm, spec_cmap = spectrogram_colour_scale(Sxx, trimperc)

    # Two rows (hypnogram strip, spectrogram) and a thin right column for the colour scale, used only beside
    # the spectrogram: both plots keep the same width (aligned in time) and the scale is the spectrogram's height.
    fig = plt.figure(figsize=(10, 4.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2], width_ratios=[1, 0.022], hspace=0.1, wspace=0.03)
    ax0 = fig.add_subplot(grid[0, 0])
    ax1 = fig.add_subplot(grid[1, 0])
    cax = fig.add_subplot(grid[1, 1])

    # Hypnogram strip, one y per 30 s epoch: the toolkit's hypnogram (edf_io_lib.draw_hypnogram).
    n_ep = len(hypno_labels)
    ep_hours = np.arange(n_ep + 1) * 30 / 3600
    draw_hypnogram(ax0, ep_hours, hypno_labels, custom_stages, x_axis=False, fontsize=8)
    if not n_ep:
        ax0.set_xlim(0, 1)

    # Spectrogram.
    im = ax1.pcolormesh(t, f, Sxx, norm=norm, cmap=spec_cmap, antialiased=True, shading='auto')
    ax1.set_xlim(0, t.max() if len(t) else 1)
    ax1.set_ylabel('Frequency [Hz]', fontsize=11)
    ax1.set_xlabel('Time [hrs]', fontsize=11)
    ax1.tick_params(labelsize=8)
    # Colorbar in absolute dB. The per-channel colour scale is relative (auto-scaled to each
    # channel), so a globally attenuated / low-gain channel looks structurally normal; showing the
    # absolute dB axis exposes it -- its whole scale sits tens of dB below a healthy channel's.
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('Power (dB, µV²/Hz)', fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    return fig


def plot_hypnospectrogram(sig_uV, sf, hypno_labels, custom_stages, fmin=0.5, fmax=40, trimperc=2.5):
    """Multitaper spectrogram (YASA core) with a custom hypnogram strip that supports AASM +
    project-specific custom stages. The spectrogram is stage-agnostic (reuses yasa's
    spectrogram_lspopt); only the top hypnogram band is drawn here, so any custom label is
    plottable (YASA's own Hypnogram overlay hard-rejects non-AASM labels). Returns a Figure.
    Thin wrapper: compute then render (see compute_hypnospectrogram_sxx / render_hypnospectrogram)."""
    f, t, Sxx = compute_hypnospectrogram_sxx(sig_uV, sf, fmin=fmin, fmax=fmax)
    return render_hypnospectrogram(f, t, Sxx, hypno_labels, custom_stages, trimperc=trimperc)


def plot_median_hypnospectrogram(f, t, sxx_stack, hypno_labels, custom_stages, trimperc=2.5):
    """Across-channel median spectrogram for the Overview section of a dense montage.

    All channels are kept, including the flagged ones — the Overview plots show everything, and
    the median (not the mean) is what makes that safe: it tolerates up to half the channels being
    aberrant, so one dead or saturated electrode cannot dominate the single aggregate image.
    The median is taken on the dB spectrogram (log power), which is the scale-robust quantity;
    a linear-power mean would be driven by the noisiest channels. No per-channel normalisation:
    a dead channel has ~zero variance, so z-scoring would explode instead of being absorbed.

    The dead-epoch greying of render_hypnospectrogram then applies to the median, which gives
    majority-of-channels semantics for free: a column is grey only when most channels are dead.
    """
    Sxx_med = np.median(np.stack(sxx_stack, axis=0), axis=0).astype(np.float64)
    return render_hypnospectrogram(f, t, Sxx_med, hypno_labels, custom_stages, trimperc=trimperc)


# --- Per-participant "All electrodes" figures (Overview section) --------------------------------
# The dataset_overview.html "All electrodes" section pools every participant's channels together.
# The two figures below are the per-participant analogue, restricted to a single recording's own
# channels, so an outlier channel is spotted at a glance in that participant's report. The key
# metrics and their labels are shared with generate_dataset_overview through these module-level
# constants so the dataset-level and per-participant views stay in sync.
OVERVIEW_KEY_METRICS = [
    "std_uV", "flat_pct", "bounds_pct", "hist_extreme_pct",
    "p99_abs_uV", "p999_abs_uV",
]
OVERVIEW_METRIC_LABELS = {
    "std_uV": "Std dev (µV)",
    "flat_pct": "Flat signal (%)",
    "bounds_pct": "At EDF bounds (%)",
    "hist_extreme_pct": "Extreme histogram (%)",
    "p99_abs_uV": "p99 |amplitude| (µV)",
    "p999_abs_uV": "p99.9 |amplitude| (µV)",
    "mean_uV": "Mean (µV)",
    "kurtosis": "Kurtosis (Fischer)",
    "skewness": "Skewness",
}


def _overview_flag_legend(fig):
    """Flagged (red) / not-flagged (grey) dot legend, upper-right of the figure."""
    handles = [
        matplotlib.lines.Line2D([0], [0], marker="o", color="w",
                                markerfacecolor="#c0392b", markersize=8, label="Flagged"),
        matplotlib.lines.Line2D([0], [0], marker="o", color="w",
                                markerfacecolor="#555555", markersize=8, label="Not flagged"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.9)


def plot_participant_pooled_boxplots(df_sub, df_stage_sub=None, custom_stages=None):
    """Pooled distribution of each metric across THIS participant's channels (one box per metric).

    Each dot is one channel of the montage (red = flagged, grey = within thresholds). When the
    participant has a valid hypnogram (df_stage_sub non-empty), a per-stage inset in the upper-right
    of each subplot shows the same metric split by sleep stage (a box across channels per stage).
    Per-participant analogue of generate_dataset_overview's pooled boxplots.
    """
    custom_stages = custom_stages or []
    _sy, SS_COLORS, _ytp, _ytl = custom_stage_style(custom_stages)
    STAGE_ORDER = ["W", "N1", "N2", "N3", "R"] + list(custom_stages)
    file_id = str(df_sub["file_id"].iloc[0]) if "file_id" in df_sub.columns and len(df_sub) else ""

    present_stages = []
    if df_stage_sub is not None and len(df_stage_sub) > 0:
        present_stages = [s for s in STAGE_ORDER if s in df_stage_sub["stage"].values]

    ncols = min(3, len(OVERVIEW_KEY_METRICS))
    nrows = int(np.ceil(len(OVERVIEW_KEY_METRICS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    axes = axes.flatten()
    for ax, m in zip(axes, OVERVIEW_KEY_METRICS):
        if m not in df_sub.columns:
            ax.set_visible(False)
            continue
        valid = df_sub[m].notna()
        vals = df_sub.loc[valid, m].values
        flags = (df_sub.loc[valid, "exclude"].fillna(False).astype(bool).values
                 if "exclude" in df_sub.columns else np.zeros(len(vals), dtype=bool))
        if len(vals) == 0:
            ax.set_visible(False)
            continue
        bp = ax.boxplot(
            [vals], patch_artist=True, showfliers=False,
            medianprops=dict(color="#c0392b", linewidth=2),
            whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
        )
        bp["boxes"][0].set_facecolor("#d4e8f5")
        bp["boxes"][0].set_alpha(0.8)
        # One dot per channel, jittered around x=1, red when the channel is flagged.
        # Fixed seed: the same jitter on every run, so a report can be compared with an earlier one.
        jitter = np.random.default_rng(0).uniform(-0.07, 0.07, len(vals))
        for v, j, f in zip(vals, jitter, flags):
            ax.scatter(1 + j, v, color="#c0392b" if f else "#555555", s=28, alpha=0.75,
                       zorder=3, linewidths=0)
        ax.set_title(OVERVIEW_METRIC_LABELS.get(m, m), fontsize=11, fontweight="bold")
        ax.set_xticks([])
        for sp in ["right", "top"]:
            ax.spines[sp].set_visible(False)

        # Per-stage inset (upper-right), same layout as the dataset overview: widen the x-limits so
        # the main box (x=1) is pushed left and the inset gets the right ~half of the axes.
        if present_stages and m in df_stage_sub.columns:
            ax.set_xlim(0.65, 2.6)
            ax_in = ax.inset_axes([0.42, 0.20, 0.56, 0.74])
            groups_in = [df_stage_sub[df_stage_sub["stage"] == s][m].dropna().values
                         for s in present_stages]
            bp_in = ax_in.boxplot(
                groups_in, tick_labels=present_stages, patch_artist=True, showfliers=False,
                medianprops=dict(color="#333", linewidth=1.5),
                whiskerprops=dict(linewidth=1.0), capprops=dict(linewidth=1.0),
            )
            for patch, stage in zip(bp_in["boxes"], present_stages):
                patch.set_facecolor(SS_COLORS[stage])
                patch.set_alpha(0.85)
            ax_in.tick_params(axis="x", labelsize=7)
            ax_in.tick_params(axis="y", labelsize=7)
            for sp in ["right", "top"]:
                ax_in.spines[sp].set_visible(False)
            ax_in.patch.set_facecolor("#fafafa")
            ax_in.patch.set_alpha(0.9)

    for ax in axes[len(OVERVIEW_KEY_METRICS):]:
        ax.set_visible(False)
    _overview_flag_legend(fig)
    fig.suptitle(f"{file_id}: All electrodes pooled (n={len(df_sub)} channels)",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    return fig


def plot_participant_electrode_scatter(df_sub, custom_stages=None):
    """One subplot per metric; x-axis = electrode (montage order), one point per electrode.

    Point is red when the channel is flagged, grey otherwise, so an outlier channel is obvious at a
    glance for this participant. Per-participant analogue of generate_dataset_overview's grouped
    boxplots (a boxplot degenerates here since each electrode carries a single value).
    """
    file_id = str(df_sub["file_id"].iloc[0]) if "file_id" in df_sub.columns and len(df_sub) else ""
    channels = list(df_sub["channel"])
    x = np.arange(len(channels))
    hd = len(channels) > HD_CHANNEL_THRESHOLD
    ncols = min(3, len(OVERVIEW_KEY_METRICS))
    nrows = int(np.ceil(len(OVERVIEW_KEY_METRICS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)
    axes = axes.flatten()
    for ax, m in zip(axes, OVERVIEW_KEY_METRICS):
        # a metric without values (At EDF bounds: no declared range, e.g. BrainVision): no panel, as in the pooled view
        if m not in df_sub.columns or not df_sub[m].notna().any():
            ax.set_visible(False)
            continue
        vals = df_sub[m].values
        flags = (df_sub["exclude"].fillna(False).astype(bool).values
                 if "exclude" in df_sub.columns else np.zeros(len(vals), dtype=bool))
        colors = ["#c0392b" if f else "#555555" for f in flags]
        ax.scatter(x, vals, color=colors, s=14 if hd else 40, alpha=0.85, zorder=3, linewidths=0)
        ax.set_title(OVERVIEW_METRIC_LABELS.get(m, m), fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        if hd:
            # a high-density cap: the electrode names written upright, small, so that 64 of them do not overlap
            ax.set_xticklabels(channels, rotation=90, fontsize=5.5, ha="center")
        else:
            rot = 30 if len(channels) > 4 else 0
            ax.set_xticklabels(channels, rotation=rot, fontsize=9, ha="right" if rot else "center")
        ax.margins(x=0.05)
        for sp in ["right", "top"]:
            ax.spines[sp].set_visible(False)
    for ax in axes[len(OVERVIEW_KEY_METRICS):]:
        ax.set_visible(False)
    _overview_flag_legend(fig)
    fig.suptitle(f"{file_id}: metric by electrode", fontsize=12, y=1.02)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------------
# One recording's computation (lifted from run_analysis of 6_quality_overview_voila: the lines are tool 6's
# own, its progress-bar updates became the optional `status` / `on_channel` callbacks and its notebook
# prints the `warn` callback)
# ---------------------------------------------------------------------------------------------------------
def hypno_vector(expert_hypno, custom_stages):
    """Stage labels -> numeric stage vector (W 0, N1 1, N2 2, N3 3, R 4, custom stages 5, 6, ...).
    Returns (hypno_vec, hypno_warning, hypno_warning_plain); hypno_vec is None when more than 10 % of the
    epochs carry an unrecognised label (the per-stage metrics and the spectrogram are then skipped)."""
    hypno_vec = None
    hypno_warning = None
    hypno_warning_plain = None
    try:
        stage_map = {'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'R': 4}
        for _i, _cs in enumerate(custom_stages):
            stage_map[_cs] = 5 + _i
        hypno_vec = np.full(len(expert_hypno), np.nan)
        for stage, val in stage_map.items():
            hypno_vec[expert_hypno == stage] = val
        # MT (movement time) is tolerated: YASA treats it as artifact (NaN), no warning needed.
        # Any other unrecognised label means the hypnogram was not converted to AASM convention.
        _tolerated = {'MT'}
        _unknown_mask = np.array([s not in stage_map and s not in _tolerated for s in expert_hypno])
        _unknown_labels = sorted(set(expert_hypno[_unknown_mask]))
        _n_unknown = int(_unknown_mask.sum())
        _pct_unknown = _n_unknown / len(expert_hypno) * 100
        if _pct_unknown > 10:
            hypno_vec = None
            hypno_warning = (
                f'Hypnogram labels not AASM: {_n_unknown}/{len(expert_hypno)} epochs '
                f'({_pct_unknown:.1f}%) have unrecognised labels '
                f'({", ".join(_unknown_labels)}). Spectrogram skipped. '
                f'Run <i>3_remap_hypno_voila</i> to convert labels to W/N1/N2/N3/R.'
            )
            hypno_warning_plain = (
                f'Hypnogram labels not AASM: {_n_unknown}/{len(expert_hypno)} epochs '
                f'({_pct_unknown:.1f}%) have unrecognised labels '
                f'({", ".join(_unknown_labels)}). Spectrogram skipped.'
            )
        elif _unknown_labels:
            hypno_warning = (
                f'{_n_unknown} epoch(s) ({_pct_unknown:.1f}%) have unrecognised label(s): '
                f'{", ".join(_unknown_labels)}. These epochs will be treated as artifact '
                f'in the spectrogram.'
            )
            hypno_warning_plain = (
                f'{_n_unknown} epoch(s) ({_pct_unknown:.1f}%) have unrecognised label(s): '
                f'{", ".join(_unknown_labels)}. Treated as artifact in the spectrogram.'
            )
    except Exception as e:
        hypno_warning = f'Error loading hypnogram: {e}'
        hypno_warning_plain = f'Error loading hypnogram: {e}'
    return hypno_vec, hypno_warning, hypno_warning_plain


def signal_preparation_label(resampled_to=None, highpassed_at=None):
    """Tool 6's signal-preparation label, written in the `signal_preparation` column of its tables and shown in
    its reports: 'none', 'resampled to 128 Hz', 'high-pass 0.5 Hz' or 'resampled to 128 Hz, high-pass 0.5 Hz'
    (the steps in the order prepare_signal applies them)."""
    steps = []
    if resampled_to is not None:
        steps.append(f'resampled to {resampled_to:g} Hz')
    if highpassed_at is not None:
        steps.append(f'high-pass {highpassed_at:g} Hz')
    return ', '.join(steps) if steps else 'none'


def signal_preparation_mismatch(stored, do_resample, target_freq, do_highpass, hp_freq_val, native_sf=None):
    """Why a participant's stored `signal_preparation` label differs from this run's settings ('' when it does
    not, or cannot be told). The high-pass is always compared. A stored resampling too. A file stored without
    resampling counts as different only when this run would really resample it, which takes `native_sf`, its rate
    in the header: it may simply have been at or below the target already (prepare_signal never upsamples), and
    without `native_sf` this cannot be told. An empty label (a table written before the column existed) is never
    reported."""
    if not isinstance(stored, str) or not stored.strip():
        return ''
    parts = [p.strip() for p in stored.split(',')]
    stored_hp = next((p for p in parts if p.startswith('high-pass')), None)
    stored_rs = next((p for p in parts if p.startswith('resampled to')), None)
    run_hp = f'high-pass {hp_freq_val:g} Hz' if (do_highpass and hp_freq_val is not None) else None
    run_rs = f'resampled to {target_freq:g} Hz' if (do_resample and target_freq is not None) else None
    newly_resampled = (stored_rs is None and run_rs is not None and native_sf is not None
                       and target_freq < native_sf)
    if stored_hp == run_hp and (stored_rs is None or stored_rs == run_rs) and not newly_resampled:
        return ''
    run_label = signal_preparation_label(target_freq if do_resample else None,
                                         hp_freq_val if do_highpass else None)
    return f'made with {stored.strip()}, this run: {run_label}'


def flag_thresholds_text(thresholds):
    """{'flat_pct': 3.5, ...} -> 'bounds_pct:1+flat_pct:3.5+...' (sorted), the flag_thresholds column of tool 6's
    tables."""
    return '+'.join(f'{key}:{value:g}' for key, value in sorted(thresholds.items()))


def parse_flag_thresholds(text):
    """The reverse of flag_thresholds_text. {} for an empty cell (a table written before the column existed)."""
    parsed = {}
    if isinstance(text, str):
        for item in text.split('+'):
            key, _, value = item.partition(':')
            try:
                parsed[key] = float(value)
            except ValueError:
                pass
    return parsed


def flag_criteria(reasons):
    """The criteria behind a channel's flag reasons: 'flat_pct=5.0% > 3.5%' -> 'flat_pct'. The reasons themselves
    hold the threshold, so their text changes with it even when the same channel stays flagged for the same cause."""
    return sorted(reason.split('=')[0].strip() for reason in reasons)


def recorded_preparation(stored):
    """The signal_preparation label of a participant's table, '' when the table was written before the column."""
    if 'signal_preparation' not in stored.columns or stored.empty:
        return ''
    label = stored['signal_preparation'].iloc[0]
    return label.strip() if isinstance(label, str) else ''


def recorded_settings(stored):
    """What a participant's table records of the settings of tool 6's page. preparation_known False: a table written
    before the column, which says nothing of the high-pass and of the resampling. thresholds {}: before its own column."""
    prepared = recorded_preparation(stored)
    settings = {'preparation_known': bool(prepared), 'highpass': None, 'resampled_to': None, 'thresholds': {}}
    for part in prepared.split(','):
        words = part.split()
        if part.strip().startswith('high-pass'):
            settings['highpass'] = float(words[1])
        elif part.strip().startswith('resampled to'):
            settings['resampled_to'] = float(words[2])
    if 'flag_thresholds' in stored.columns and not stored.empty:
        settings['thresholds'] = parse_flag_thresholds(stored['flag_thresholds'].iloc[0])
    return settings


def settings_differences(stored, do_resample, target_freq, do_highpass, hp_freq_val, thresholds, native_sf=None):
    """What separates a participant's {file_id}_quality_metrics.tsv (`stored`) from this run's settings, as
    (setting, recorded, this run) rows. [] when nothing does.
    The signal preparation changes every metric. A threshold changes only the flags, so it counts only through
    them: flag_channel is run again on the stored metrics, and a threshold that moves no flag is not a difference
    (the report keeps the former threshold in its text). The former thresholds are given when a flag moves."""
    rows = []
    prepared = recorded_preparation(stored)
    if signal_preparation_mismatch(prepared, do_resample, target_freq, do_highpass, hp_freq_val, native_sf):
        rows.append(('signal preparation', prepared,
                     signal_preparation_label(target_freq if do_resample else None,
                                              hp_freq_val if do_highpass else None)))
    flag_rows = []
    for _, channel_row in stored.iterrows():
        reason = channel_row['suspect_reason']
        old = flag_criteria(reason.split(';')) if isinstance(reason, str) and reason.strip() else []
        new = flag_criteria(flag_channel(channel_row, thresholds)
                            + comparison_flag(channel_row.get('noisy_vs_median_pct', np.nan),
                                              channel_row.get('flat_vs_median_pct', np.nan), len(stored)))
        if old != new:
            flag_rows.append((f"flags of {channel_row['channel']}", ', '.join(old) or 'none', ', '.join(new) or 'none'))
    if flag_rows and 'flag_thresholds' in stored.columns:
        recorded = parse_flag_thresholds(stored['flag_thresholds'].iloc[0])
        for key, value in sorted(thresholds.items()):
            if key in recorded and f'{recorded[key]:g}' != f'{value:g}':
                rows.append((f'flag threshold {key}', f'{recorded[key]:g}', f'{value:g}'))
    return rows + flag_rows


def prepare_signal(raw, sf, file_id, do_resample, target_freq, do_highpass, hp_freq_val, warn=print, status=None):
    """Tool 6's two optional signal steps, in place on `raw`: resampling (never upsamples) THEN high-pass
    (analysis only). `status(text)` is called before each step, `warn(text)` when a step fails (the run goes
    on without it). Returns (the sampling frequency after the resampling, the signal_preparation_label of
    the steps actually applied: a skipped or failed step is not in it)."""
    resampled_to = None
    highpassed_at = None
    # --- Optional resampling (speeds up processing; off by default) ---
    # Resampling changes the signal, so shape metrics (flat_pct, histograms) and the
    # spectrogram are computed on the resampled data. Guarded to never upsample.
    # Done BEFORE the high-pass: mne.io.Raw.resample already anti-aliases (FFT method),
    # so resampling first introduces no aliasing, and any resampling edge transients
    # stay at the recording ends (wake). See the AFTER-resampling note below on order.
    if do_resample and target_freq is not None and target_freq < sf:
        if status:
            status(f'{file_id} · resampling to {target_freq} Hz…')
        try:
            raw.resample(target_freq, npad='auto', verbose=False)
            sf = raw.info['sfreq']
            resampled_to = sf
        except Exception as _rs_err:
            warn(f'  ⚠ {file_id}: resample to {target_freq} Hz failed: {_rs_err}')

    # --- Optional high-pass (analysis only; applied AFTER resampling) ---
    # Removes DC offset / slow drift. Off by default; useful to harmonise a heterogeneous
    # dataset (or for DC-coupled data, e.g. Curry). Order vs resampling does not change the
    # result: both operations are linear, so swapping them leaves the signal interior
    # identical to <0.2 uV (verified empirically) — the resampler's anti-alias step rings
    # the same on an abrupt amplitude change either way, since a low-corner high-pass does
    # not touch the sharp edge that causes the ring. High-passing the already-downsampled
    # signal just runs on far fewer samples, so it is markedly faster.
    if do_highpass and hp_freq_val is not None:
        if status:
            status(f'{file_id} · high-pass {hp_freq_val:g} Hz…')
        try:
            raw.filter(l_freq=hp_freq_val, h_freq=None, verbose=False)
            highpassed_at = hp_freq_val
        except Exception as _hp_err:
            warn(f'  ⚠ {file_id}: high-pass ({hp_freq_val:g} Hz) failed: {_hp_err}')
    return sf, signal_preparation_label(resampled_to, highpassed_at)


def check_hypno_length(raw, sf, expert_hypno, hypno_vec, hypno_warning, hypno_warning_plain):
    """Tool 6's hypnogram length rule: a score past the last complete 30 s epoch is dropped, any other
    mismatch disables the per-stage metrics and the spectrogram (hypno_vec None).
    Returns (expert_hypno, hypno_vec, hypno_warning, hypno_warning_plain)."""
    if hypno_vec is not None:
        expected = int(np.floor(raw.n_times / sf / 30))
        n_hyp = len(hypno_vec)
        overhang = n_hyp - expected
        if 0 < overhang <= 1:
            # Recording ends mid-epoch: the last epoch is partial (< 30 s) but was still
            # scored. Drop the overhanging score (no full 30 s of signal to analyse).
            last_sec = raw.n_times / sf - expected * 30
            expert_hypno = expert_hypno[:expected]
            hypno_vec = hypno_vec[:expected]
            hypno_warning = (
                f'Recording ends mid-epoch: the last epoch is only {last_sec:.1f}s '
                f'(< 30s) so its score is skipped. Hypnogram trimmed from {n_hyp} to '
                f'{expected} epochs to match the complete 30s signal epochs.'
            )
            hypno_warning_plain = (
                f'Last epoch {last_sec:.1f}s (< 30s) skipped; hypnogram trimmed '
                f'{n_hyp} -> {expected} to match complete 30s signal epochs.'
            )
        elif overhang != 0:
            hypno_warning = (
                f'Length mismatch: EEG has {expected} 30s-epochs, '
                f'hypnogram has {n_hyp}. Spectrogram skipped.'
            )
            hypno_warning_plain = (
                f'Length mismatch: EEG has {expected} 30s-epochs, '
                f'hypnogram has {n_hyp}. Spectrogram skipped.'
            )
            hypno_vec = None
    return expert_hypno, hypno_vec, hypno_warning, hypno_warning_plain


def compute_channel_metrics(raw, sf, file_id, thresholds, hypno_vec, custom_stages, phys_bounds_by_name,
                            final_to_orig, on_channel=None, signal_preparation=None):
    """Tool 6's metrics and flags of every channel on the whole night, plus the per-stage metrics when a
    valid hypnogram vector is given (the 30 s epochs of each stage, concatenated). `phys_bounds_by_name`
    {original channel name: (min, max) µV} and `final_to_orig` {harmonised name: original name} give the EDF
    physical range of each channel (bounds_pct). `on_channel(ci, ch)` is called before each channel.
    `signal_preparation` (prepare_signal's label) fills the column of the same name of every whole-night row.
    Returns (ch_metrics, ch_flags, file_rows, file_stage_rows): the rows of {file_id}_quality_metrics.tsv
    and of {file_id}_quality_by_stage.tsv."""
    file_rows = []        # this file's per-channel metric rows → {file_id}_quality_metrics.tsv
    file_stage_rows = []  # this file's per-stage rows → {file_id}_quality_by_stage.tsv (if hypnogram)
    # A format that declares no physical range (no bounds given at all): the metric does not exist, rather than 0 %.
    has_bounds = bool(phys_bounds_by_name)

    # --- Compute metrics for all channels (unfiltered signal) ---
    # Memory: a full-night, high-rate recording with many channels (e.g. 32 EEG @ 1024 Hz)
    # is ~10 GiB as one float64 array. We never materialise the whole thing — each channel
    # is read on demand with raw.get_data(picks=[ci]) (a cheap slice of the preloaded data),
    # and the shared amplitude limits are derived from the per-channel p99.9 metric below.

    ch_metrics = {}
    ch_flags = {}
    epoch_len = int(30 * sf)
    for ci, ch in enumerate(raw.ch_names):
        if on_channel:
            on_channel(ci, ch)
        sig_uV = raw.get_data(picks=[ci])[0] * 1e6
        orig_base = final_to_orig.get(ch, ch)
        phys_min, phys_max = phys_bounds_by_name.get(orig_base, (np.nan, np.nan))
        m = compute_signal_metrics(sig_uV, phys_min, phys_max, sf)
        ch_metrics[ch] = m
        ch_flags[ch] = flag_channel(m, thresholds)
        if not has_bounds:
            del m['bounds_pct']
        file_rows.append({
            'file_id': file_id,
            'channel': ch,
            'mean_uV': m['mean_uV'],
            'std_uV': m['std_uV'],
            'kurtosis': m['kurtosis'],
            'skewness': m['skewness'],
            'p99_abs_uV': m['p99_abs_uV'],
            'p999_abs_uV': m['p999_abs_uV'],
            'flat_pct': m['flat_pct'],
            'bounds_pct': m['bounds_pct'] if has_bounds else np.nan,
            'hist_extreme_pct': m['hist_extreme_pct'],
            'n_peaks': m['n_peaks'],
            'signal_preparation': signal_preparation,
            'flag_thresholds': flag_thresholds_text(thresholds),
            'suspect_reason': '; '.join(ch_flags[ch]),
            'exclude': bool(ch_flags[ch]),
        })

        # Per-stage key metrics: split the signal into 30s epochs by hypnogram stage.
        # Skipped if no valid hypnogram (not found, length mismatch, or bad labels).
        if hypno_vec is not None:
            _stage_pairs = [(0, 'W'), (1, 'N1'), (2, 'N2'), (3, 'N3'), (4, 'R')]
            _stage_pairs += [(5 + _i, _cs) for _i, _cs in enumerate(custom_stages)]
            for stage_int, stage_str in _stage_pairs:
                stage_indices = np.where(hypno_vec == stage_int)[0]
                if len(stage_indices) == 0:
                    continue
                stage_samples = []
                for ep_idx in stage_indices:
                    start_samp = ep_idx * epoch_len
                    end_samp = start_samp + epoch_len
                    if end_samp <= len(sig_uV):
                        stage_samples.append(sig_uV[start_samp:end_samp])
                if not stage_samples:
                    continue
                stage_sig = np.concatenate(stage_samples)
                sm = compute_signal_metrics(stage_sig, phys_min, phys_max, sf)
                file_stage_rows.append({
                    'file_id': file_id,
                    'channel': ch,
                    'stage': stage_str,
                    'mean_uV': sm['mean_uV'],
                    'std_uV': sm['std_uV'],
                    'flat_pct': sm['flat_pct'],
                    'bounds_pct': sm['bounds_pct'] if has_bounds else np.nan,
                    'hist_extreme_pct': sm['hist_extreme_pct'],
                    'p99_abs_uV': sm['p99_abs_uV'],
                    'p999_abs_uV': sm['p999_abs_uV'],
                })
    comparison = compare_channels(raw, sf)
    for row in file_rows:
        row.update(comparison[row['channel']])
        extra = comparison_flag(row['noisy_vs_median_pct'], row['flat_vs_median_pct'], len(raw.ch_names))
        if extra:
            ch_flags[row['channel']] = ch_flags[row['channel']] + extra
            row['suspect_reason'] = '; '.join(ch_flags[row['channel']])
            row['exclude'] = True
    return ch_metrics, ch_flags, file_rows, file_stage_rows


def comparison_flag(noisy_pct, flat_pct, n_channels):
    """The comparison with the median channel as a flag criterion, above HD_CHANNEL_THRESHOLD channels only: [] or one
    reason, e.g. 'noisy_vs_median=100% of the epochs > 20% (over 3 times the median channel)'. On a cap, the median
    channel of an epoch is a sound reference, and a disconnected electrode clips nothing (no physical range): none of the
    criteria of flag_channel sees it. With fewer channels (a PSG), the electrodes differ too much from one another: the
    comparison stays an alert apart (compare_channels)."""
    if n_channels <= HD_CHANNEL_THRESHOLD:
        return []
    share = 100 * CC.SHARE
    if noisy_pct > share:      # NaN (fewer than 3 channels, a table written before the columns) is never over
        return [f'noisy_vs_median={noisy_pct:.0f}% of the epochs > {share:g}% (over {CC.NOISY_RATIO:g} times the median '
                'channel)']
    if flat_pct > share:
        return [f'flat_vs_median={flat_pct:.0f}% of the epochs > {share:g}% (under {CC.DEAD_RATIO:g} times the median '
                'channel)']
    return []


def compare_channels(raw, sf):
    """Every channel compared with the median channel of the same 30-s epoch (channel_check_lib, every epoch of the
    night, filtered 0.3-35 Hz): {channel: {'noisy_vs_median_pct', 'flat_vs_median_pct', 'vs_median_epochs',
    'comparison_alert'}}. The flags judge each channel alone; this sees what only a comparison shows on a dense montage:
    a disconnected electrode is many times larger than its neighbours. Up to HD_CHANNEL_THRESHOLD channels an alert
    apart, never a flag (not in suspect_reason / exclude, so tool 7 unticks nothing more); above, also a flag
    (comparison_flag). An epoch whose median channel holds no signal (under 1 uV) is left out: vs_median_epochs = the
    epochs the two shares are counted over. NaN and no alert with fewer than 3 channels (no median); shares NaN and no
    alert when no epoch holds a signal (vs_median_epochs 0)."""
    names = list(raw.ch_names)
    empty = {ch: {'noisy_vs_median_pct': np.nan, 'flat_vs_median_pct': np.nan, 'vs_median_epochs': np.nan,
                  'comparison_alert': ''} for ch in names}
    epochs = np.arange(int(raw.n_times // (CC.EPOCH_S * sf)))
    if len(names) < CC.MIN_POOL or not len(epochs):
        return empty
    noisy_share, flat_share, n_compared = CC.compared_with_median(CC.epoch_std_uV(raw, names, epochs),
                                                                  list(range(len(names))))
    of_epochs = 'of the epochs' if n_compared == len(epochs) else f'of the {n_compared} epochs holding a signal'
    out = {}
    for i, ch in enumerate(names):
        noisy, flat = 100 * float(noisy_share[i]), 100 * float(flat_share[i])
        alert = ''
        if noisy > 100 * CC.SHARE:
            alert = f'noisy on {noisy:.0f}% {of_epochs} (over {CC.NOISY_RATIO:g} times the median channel)'
        elif flat > 100 * CC.SHARE:
            alert = f'nearly flat on {flat:.0f}% {of_epochs} (under {CC.DEAD_RATIO:g} times the median channel)'
        out[ch] = {'noisy_vs_median_pct': noisy, 'flat_vs_median_pct': flat, 'vs_median_epochs': n_compared,
                   'comparison_alert': alert}
    return out


def comparison_epochs_note(rows, raw, sf):
    """The line of tool 6's report and log (and of tool 0's step 5) when the comparison with the median channel left
    epochs out (compare_channels), '' otherwise. `rows` = the per-channel rows of compute_channel_metrics (their
    vs_median_epochs), `raw` / `sf` = the recording they were computed on."""
    n_epochs = int(raw.n_times // (CC.EPOCH_S * sf))
    compared = rows[0].get('vs_median_epochs', np.nan) if rows else np.nan
    if pd.isna(compared) or compared >= n_epochs:
        return ''
    return (f'Compared with the other channels on {compared:.0f} of {n_epochs} epochs: {n_epochs - compared:.0f} hold '
            f'no signal (median channel under {CC.FLAT_UV:g} µV), left out.')


# ---------------------------------------------------------------------------------------------------------
# The reference electrode of tool 2 (2026-12-15, tools/plan_reference_electrode.md). Tool 6 analyses it like any
# channel, as recorded; once tool 7 re-references, its noise is in every EEG channel. Flagged, it starts unticked in
# tool 7, where the participant then fails (a reference that cannot be applied). Tool 6 only says it: no table changes.
# ---------------------------------------------------------------------------------------------------------
REFERENCE_ROLE = 'the reference of every EEG channel, tool 2'


def reference_channels(cfg_entry):
    """The reference channels tool 2 declares for a participant (its `ref_channels`): a list, empty for an average
    reference (no single electrode) or none (or an entry that is not a participant's)."""
    if not isinstance(cfg_entry, dict):
        return []
    ref = cfg_entry.get('ref_channels', [])
    return list(ref) if isinstance(ref, list) else []


def reference_note(references, flagged, compared):
    """The line of tool 6's Overview (and log) when a reference of tool 2 is flagged (`flagged`: channels) or pointed at
    by the comparison with the other channels (`compared`: channels), '' otherwise."""
    hit_flag = [ch for ch in references if ch in flagged]
    hit_cmp = [ch for ch in references if ch in compared and ch not in flagged]
    parts = []
    if hit_flag:
        parts.append(f'{", ".join(hit_flag)} is the reference declared in tool 2 and is flagged: once tool 7 re-references, '
                     'its noise enters every EEG channel. It starts unticked in tool 7, where the participant then fails: '
                     'decide in tool 7\'s editor (tick it again if you judge it good, or choose another reference in '
                     'tool 2).')
    if hit_cmp:
        parts.append(f'{", ".join(hit_cmp)} is the reference declared in tool 2 and differs from the other channels: once '
                     'tool 7 re-references, its noise enters every EEG channel. Inspect it.')
    return ' '.join(parts)


def flagged_references(df, references):
    """[(file_id, channel, what)] for the reference channels of tool 2 that tool 6 flagged (`what` = its suspect_reason)
    or that the comparison with the other channels points at (`what` = the alert), from a quality_summary table.
    `references` = {file_id: [channels]} (reference_channels of each participant)."""
    refs = {_norm_id(k): v for k, v in references.items()}
    rows = []
    for _, row in df.iterrows():
        if row.get('channel') not in refs.get(_norm_id(row.get('file_id')), []):
            continue
        alert = row.get('comparison_alert')
        if bool(row.get('exclude', False)):
            rows.append((str(row['file_id']), row['channel'], str(row.get('suspect_reason', ''))))
        elif isinstance(alert, str) and alert:
            rows.append((str(row['file_id']), row['channel'], f'compared with the other channels: {alert}'))
    return rows


def _norm_id(file_id):
    """A participant id as compared (normcase: the ids of tool 2's JSON and of the tables may differ in case)."""
    return os.path.normcase(str(file_id))


def display_limits(ch_metrics, ch_flags, cap_uV=None):
    """Shared amplitude limits of the time-series and histogram figures. `cap_uV` caps them at a wide physiological
    ceiling, for data with no declared range (DISPLAY_YLIM_UV): nothing clips them, so drifts and artefacts can push the
    p99.9 far past the EEG and crush it, while clean channels still zoom in below the cap.
    Returns (y_lim_ts, x_lim_hist, hist_y_max)."""
    # Shared time-series / histogram amplitude limits from the per-channel p99.9 metric
    # (avoids materialising the whole recording just to take a global percentile).
    _p999 = [m['p999_abs_uV'] for m in ch_metrics.values()]
    y_lim_ts = float(max(_p999)) if _p999 else 1.0
    if cap_uV is not None:
        y_lim_ts = min(y_lim_ts, cap_uV)
    x_lim_hist = y_lim_ts

    # Shared Y-axis for histograms: computed from non-suspect channels only.
    # A flat or dead channel concentrates all samples in 1-2 bins, giving a
    # y_max that would crush the distributions of healthy channels.
    # Flagged channels are plotted with their own auto-scale (y_max=None) to
    # avoid their distribution being clipped by the healthy-channel scale.
    healthy_chs = [ch for ch, f in ch_flags.items() if not f]
    if healthy_chs:
        hist_y_max = max(float(np.max(ch_metrics[ch]['histo'])) for ch in healthy_chs)
    elif ch_metrics:
        hist_y_max = max(float(np.max(m['histo'])) for m in ch_metrics.values())
    else:
        hist_y_max = None
    return y_lim_ts, x_lim_hist, hist_y_max


def compute_channel_spectrograms(raw, sf, file_id, hypno_vec, warn=print, on_channel=None):
    """Each channel's dB hypnospectrogram (display band-pass 0.1-40 Hz, zero phase like tool 7's band-pass, 30 s
    multitaper windows, float32), computed once for the per-channel figures and the across-channel median.
    Nothing without a valid hypnogram vector. `on_channel(ci, ch, done)` is called before (done False) and
    after (done True) each channel. Returns (ch_sxx, sxx_f, sxx_t)."""
    # --- Spectrograms: computed once here, used twice ---
    # Each channel's dB spectrogram is needed both for its own report figure and for the
    # across-channel median in the Overview. The median needs every channel at once, so the
    # stack has to be held in memory anyway (~300 MB float32 on a 44 ch / 12 h montage);
    # given that, recomputing it in the report loop would be pure waste (~8 min per file).
    # float32 halves the stack and is far below the display's dB resolution.
    # Frequency resolution is set by the 30 s window (1/30 Hz), not by sfreq, so resampling
    # shrinks the compute time but not this stack.
    ch_sxx = {}
    sxx_f, sxx_t = None, None
    if hypno_vec is not None:
        for ci, ch in enumerate(raw.ch_names):
            if on_channel:
                on_channel(ci, ch, False)
            try:
                _sig = raw.get_data(picks=[ci])[0] * 1e6
                _sig_filt = mne.filter.filter_data(
                    _sig[np.newaxis, :], sfreq=sf, l_freq=0.1, h_freq=40,
                    method='fir', phase='zero', fir_window='hamming', verbose=False
                )[0]
                del _sig
                sxx_f, sxx_t, _sxx = compute_hypnospectrogram_sxx(
                    _sig_filt, sf, fmin=0.5, fmax=40)
                del _sig_filt
                ch_sxx[ch] = _sxx.astype(np.float32)
                del _sxx
            except Exception as _sx_err:
                warn(f'  ⚠ {file_id}/{ch}: spectrogram computation failed: {_sx_err}')
            if on_channel:
                on_channel(ci, ch, True)
    return ch_sxx, sxx_f, sxx_t
