# -*- coding: utf-8 -*-
"""
Bulk dye-uptake timing per region: tip, protrusion, body pole, body.

Pools, over every experiment, what the single-experiment dye analysis
writes for each pulsed trap:

  * the onset after the pulse per region and the delays between regions
    (0_Overview/trap_summary.csv, read by loader.read_dye_summary);
  * the time to half of each region's own final rise (t50, same file);
    with a common post-pulse window the t50 is recomputed here from the
    dF/F0 traces, with the final rise read at the end of that window;
  * the per-frame dF/F0 trace of each region (Trap_XX_dye_uptake.csv).

Outputs, one set per treatment (end up in 2_Electroporation/Tables/ and Figures/Conditions_compared/):

  Dye_region_timing_per_trap.csv   one row per pulsed trap with dye data
  Dye_region_timing_summary.csv    n / median / IQR per pulse, fate, quantity;
                                   for the delays also the fraction > 0 and a
                                   Wilcoxon signed-rank test against 0
  Dye_region_onset_t50_<T>.pdf     onset and t50 per region, per pulse
  Dye_region_delays_<T>.pdf        prot - tip, pole - tip, body - pole
  Dye_region_mean_traces_<T>.pdf   mean +/- SEM dF/F0 per region, aligned
                                   to the pulse, one panel per pulse

Figures show intact cells; the tables carry both fates (column Fate).
A delay > 0 means the second region rises later: e.g. prot - tip > 0 is
the whole protrusion rising after its tip, as expected when dye enters at
the tip and is diluted over the larger region.
"""

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from mfae.bulk import utils
from mfae.bulk.loader import DYE_REGIONS, DYE_SUMMARY_COLUMNS

logger = logging.getLogger(__name__)

# Same colours as the single-experiment dye figures (mfae/plotting/figures.py).
REGION_COLORS = {'Tip': '#F0A800', 'Prot': '#1BA8B0', 'Pole': '#D6409F', 'Body': '#5A6B8C'}
REGION_LABELS = {'Tip': 'Protrusion tip', 'Prot': 'Whole protrusion',
                 'Pole': 'Body pole', 'Body': 'Whole body'}
DELAYS = (('Prot_minus_tip_onset_s', 'Prot − tip'),
          ('Pole_minus_tip_onset_s', 'Pole − tip'),
          ('Body_minus_pole_onset_s', 'Body − pole'))
FATES = {'intact': 'Intact', 'ruptured_post': 'Ruptured'}
TRACE_STEP_S = 2.0
MIN_TRACES = 3
T50_END_FRAMES = 10   # as DyeUptakeConfig.t50_end_frames


def _pulse_label(meta) -> str:
    """'100V_5ms'; '100V_5ms_1100Pa' when this run's pulses use several pressures."""
    label = f"{meta.voltage}V_{meta.duration_label}"
    p = utils._num(getattr(meta, 'pressure', None))
    if utils.SPLIT_BY_PRESSURE and p is not None:
        label += f"_{p:g}Pa"
    return label


def _pulse_sort_key(meta) -> Tuple[float, float, float]:
    return (float(meta.voltage), float(meta.duration),
            utils._num(getattr(meta, 'pressure', None)) or 0.0)


def t50_in_window(trap, region: str, window: float) -> float:
    """
    Half rise of one region within the common post-pulse window: the first
    time after the pulse at which the smoothed dF/F0 (5-frame running
    median) reaches half of its value at the end of the window (median of
    the last T50_END_FRAMES frames up to `window`). The same rule as the
    single-experiment t50, but every cell is cut at the same time, so the
    value does not grow with recording length when there is no plateau.
    NaN when the cell is left out of the common window
    (mechanics.uptake_included), the region has no onset inside the window,
    or its rise at the end of the window is not above 0.
    """
    from mfae.bulk import mechanics as bm
    onset = float((getattr(trap, 'dye_summary', None) or {}).get(f'{region}_onset_after_pulse_s', np.nan))
    if not (np.isfinite(onset) and onset <= window) or not bm.uptake_included(trap, window):
        return np.nan
    ud = trap.uptake_data or {}
    t = bm.uptake_time_from_pulse(trap)
    if t is None or f'{region}_dF_F0' not in ud:
        return np.nan
    y = np.asarray(ud[f'{region}_dF_F0'], dtype=float)[:t.size]
    t = t[:y.size]
    keep = np.isfinite(t) & (t <= window + 1e-6)
    t, y = t[keep], y[keep]
    # smooth before cutting at the pulse, as the single-experiment t50
    smooth = pd.Series(y).rolling(5, center=True, min_periods=3).median().to_numpy()
    post = (t >= 0) & np.isfinite(smooth)
    t, smooth = t[post], smooth[post]
    if t.size < T50_END_FRAMES:
        return np.nan
    end = float(np.median(smooth[-T50_END_FRAMES:]))
    if not end > 0:
        return np.nan
    hit = np.nonzero(smooth >= 0.5 * end)[0]
    return float(t[hit[0]]) if hit.size else np.nan


def dye_region_table(grouped_data: Dict) -> pd.DataFrame:
    """One row per pulsed trap with dye data: metadata, fate and dye timing columns.

    With a common post-pulse window (utils.UPTAKE_WINDOW_S) the half-rise
    columns are recomputed inside that window (t50_in_window) instead of the
    per-experiment value over each cell's whole record; T50_Window_s says which.
    """
    window = utils.UPTAKE_WINDOW_S
    rows: List[Dict] = []
    if grouped_data is None:
        return pd.DataFrame()
    for _key, traps in grouped_data.items():
        for trap in traps or []:
            meta = trap.metadata
            if getattr(meta, 'condition_type', None) != 'EP' or not trap.uptake_data:
                continue
            summary = getattr(trap, 'dye_summary', None) or {}
            row = {
                'Experiment_Folder': meta.full_path.name,
                'Trap_ID': trap.trap_id,
                'Cell_Type': meta.cell_type,
                'Treatment': meta.treatment,
                'Voltage_V': meta.voltage,
                'Duration_ms': meta.duration,
                'Pulse': _pulse_label(meta),
                'Fate': FATES.get(trap.fate_status, trap.fate_status),
            }
            row.update({c: float(summary.get(c, np.nan)) for c in DYE_SUMMARY_COLUMNS})
            if window:
                for R in DYE_REGIONS:
                    row[f'{R}_t50_after_pulse_s'] = t50_in_window(trap, R, window)
            row['T50_Window_s'] = window if window else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(['Treatment', 'Voltage_V', 'Duration_ms', 'Experiment_Folder', 'Trap_ID'],
                          ignore_index=True)


def summarise_dye_regions(table: pd.DataFrame) -> pd.DataFrame:
    """n, median and IQR of every timing column per treatment, pulse and fate."""
    if table is None or table.empty:
        return pd.DataFrame()
    delay_cols = {c for c, _ in DELAYS}
    rows = []
    for (treat, pulse, fate), g in table.groupby(['Treatment', 'Pulse', 'Fate'], sort=False):
        for col in DYE_SUMMARY_COLUMNS:
            v = pd.to_numeric(g[col], errors='coerce').dropna().to_numpy()
            row = {'Treatment': treat, 'Pulse': pulse, 'Fate': fate, 'Quantity': col,
                   'N_traps': int(len(g)), 'N_values': int(v.size),
                   'Median_s': np.median(v) if v.size else np.nan,
                   'Q25_s': np.percentile(v, 25) if v.size else np.nan,
                   'Q75_s': np.percentile(v, 75) if v.size else np.nan}
            if col in delay_cols:
                row['Fraction_above_0'] = float(np.mean(v > 0)) if v.size else np.nan
                nz = v[v != 0]
                row['Wilcoxon_p_vs_0'] = (float(wilcoxon(nz).pvalue) if nz.size >= 5
                                          else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


ASP_PULSE = 'ASP'   # pulse label of the aspiration-only control in mean_region_traces


def mean_region_traces(grouped_data: Dict, treatment: str, pulse: str,
                       fate: str = 'intact', step_s: float = TRACE_STEP_S,
                       control_t: Optional[float] = None,
                       ) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Median dF/F0 per region of one treatment and pulse, aligned to the pulse.

    Each trace is put on a common time grid (step_s) by linear interpolation
    inside its own record, never extrapolated. Returns
    {region: (t, median, iqr, n)}, iqr of shape (2, len(t)) holding
    (median - q25, q75 - median) as utils.median_iqr; a grid point is kept where at least MIN_TRACES
    traps contribute. The median, not the mean, so a few cells with a large
    signal do not carry the curve.

    The pulse is located by absolute time (mechanics.align_to_pulse): the
    dye CSV starts at cell entry, so the recording's pulse frame does not
    index it. pulse == ASP_PULSE gives the aspiration-only cells (any fate),
    aligned to control_t seconds after cell entry (the typical entry-to-pulse
    time of the pulsed cells).

    Common window: when the run has set one (utils.UPTAKE_WINDOW_S), every
    condition is shown over the same span, from utils.UPTAKE_PRE_S before
    the pulse to UPTAKE_WINDOW_S after it, and a cell whose dye record ends
    before the end of the window is left out, so the late part of a curve
    is not carried by the few longest recordings.

    Quality (with a window): a cell enters only if its trace is complete over
    the window, and a pulsed cell only if it shows no efflux
    (mechanics.uptake_included); the aspiration-only control is kept.
    """
    from mfae.bulk import mechanics as bm
    window = utils.UPTAKE_WINDOW_S
    is_ctrl = utils.is_asp_key(pulse)
    ctrl_p = utils.asp_pressure(pulse)   # 'ASP_1900Pa': only the controls at 1900 Pa
    per_region: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {R: [] for R in DYE_REGIONS}
    for _key, traps in (grouped_data.items() if grouped_data is not None else []):
        for trap in traps or []:
            meta = trap.metadata
            ctype = getattr(meta, 'condition_type', None)
            if meta.treatment != treatment:
                continue
            if is_ctrl:
                if ctype != 'ASP':
                    continue
                if ctrl_p is not None and utils._num(getattr(meta, 'pressure', None)) != ctrl_p:
                    continue
            elif ctype != 'EP' or _pulse_label(meta) != pulse or trap.fate_status != fate:
                continue
            ud = trap.uptake_data or {}
            if 'Time_s' not in ud:
                continue
            # By absolute time: the dye CSV starts at cell entry, so the
            # recording's pulse frame does not index it (bm.align_to_pulse).
            t = bm.align_to_pulse(trap, ud['Time_s'], control_t if is_ctrl else None)
            if t is None or (is_ctrl and not control_t and bm.pulse_time(trap) is None):
                continue
            if window is not None and not bm.uptake_included(trap, window, control_t):
                continue
            for R in DYE_REGIONS:
                col = f'{R}_dF_F0'
                if col not in ud:
                    continue
                y = np.asarray(ud[col], dtype=float)[:t.size]
                ok = np.isfinite(t[:y.size]) & np.isfinite(y)
                if ok.sum() < 3:
                    continue
                tt, yy = t[:y.size][ok], y[ok]
                if window is not None:
                    if tt[-1] < window - 1e-6:
                        continue          # too short for the common window
                    keep = (tt >= -utils.UPTAKE_PRE_S - step_s) & (tt <= window + step_s)
                    tt, yy = tt[keep], yy[keep]
                    if tt.size < 3:
                        continue
                per_region[R].append((tt, yy))

    out = {}
    for R, traces in per_region.items():
        if len(traces) < MIN_TRACES:
            continue
        lo = min(tt[0] for tt, _ in traces)
        hi = max(tt[-1] for tt, _ in traces)
        if window is not None:
            lo, hi = max(lo, -utils.UPTAKE_PRE_S), window
        grid = np.arange(np.floor(lo / step_s) * step_s, hi + step_s / 2, step_s)
        if window is not None:
            grid = np.unique(np.append(grid[grid < window], window))   # end exactly at the window
        stack = np.full((len(traces), grid.size), np.nan)
        for i, (tt, yy) in enumerate(traces):
            inside = (grid >= tt[0]) & (grid <= tt[-1])
            stack[i, inside] = np.interp(grid[inside], tt, yy)
        n = np.sum(np.isfinite(stack), axis=0)
        keep = n >= MIN_TRACES
        if not keep.any():
            continue
        med, band = utils.median_iqr(stack[:, keep])
        out[R] = (grid[keep], med, band, n[keep])
    return out


def _pulses_in(table: pd.DataFrame) -> List[str]:
    order = (table[['Pulse', 'Voltage_V', 'Duration_ms']].drop_duplicates()
             .sort_values(['Voltage_V', 'Duration_ms']))
    return list(order['Pulse'])


def _strip_box(ax, groups: List[np.ndarray], positions, colors, rng):
    for pos, vals, colr in zip(positions, groups, colors):
        if vals.size == 0:
            continue
        ax.boxplot([vals], positions=[pos], widths=0.6, showfliers=False,
                   medianprops={'color': 'black'}, boxprops={'color': colr},
                   whiskerprops={'color': colr}, capprops={'color': colr})
        jitter = rng.uniform(-0.18, 0.18, vals.size)
        ax.scatter(pos + jitter, vals, s=12, color=colr, alpha=0.75, linewidths=0, zorder=3)
        ax.text(pos, 1.0, f"n={vals.size}", transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=7)


def plot_dye_region_onset_t50(table: pd.DataFrame, treatment: str, out_path: Path) -> Optional[Path]:
    """Onset (top) and t50 (bottom) per region, one column per pulse (intact cells)."""
    sub = table[(table['Treatment'] == treatment) & (table['Fate'] == 'Intact')]
    if sub.empty:
        return None
    pulses = _pulses_in(sub)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, len(pulses), figsize=(2.6 * len(pulses) + 0.8, 6.0),
                             squeeze=False, sharey='row', constrained_layout=True)
    w = pd.to_numeric(sub.get('T50_Window_s'), errors='coerce')
    w = float(w.dropna().iloc[0]) if w is not None and w.notna().any() else None
    t50_label = f'Half rise after pulse (s)\nwithin first {w:.0f} s' if w else 'Half rise after pulse (s)'
    for j, pulse in enumerate(pulses):
        g = sub[sub['Pulse'] == pulse]
        for i, (suffix, ylabel) in enumerate((('onset_after_pulse_s', 'Onset after pulse (s)'),
                                              ('t50_after_pulse_s', t50_label))):
            ax = axes[i, j]
            vals = [pd.to_numeric(g[f'{R}_{suffix}'], errors='coerce').dropna().to_numpy()
                    for R in DYE_REGIONS]
            _strip_box(ax, vals, range(len(DYE_REGIONS)), [REGION_COLORS[R] for R in DYE_REGIONS], rng)
            ax.set_xticks(range(len(DYE_REGIONS)), DYE_REGIONS)
            ax.set_xlim(-0.6, len(DYE_REGIONS) - 0.4)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(pulse.replace('_', ', '), pad=14)
    fig.suptitle(f"{treatment}: dye timing per region (intact cells)")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_dye_region_delays(table: pd.DataFrame, treatment: str, out_path: Path) -> Optional[Path]:
    """Onset delays between regions, one column per pulse (intact cells)."""
    sub = table[(table['Treatment'] == treatment) & (table['Fate'] == 'Intact')]
    if sub.empty:
        return None
    pulses = _pulses_in(sub)
    rng = np.random.default_rng(0)
    colors = [REGION_COLORS['Prot'], REGION_COLORS['Pole'], REGION_COLORS['Body']]
    fig, axes = plt.subplots(1, len(pulses), figsize=(2.6 * len(pulses) + 0.8, 3.4),
                             squeeze=False, sharey=True, constrained_layout=True)
    for j, pulse in enumerate(pulses):
        ax = axes[0, j]
        g = sub[sub['Pulse'] == pulse]
        vals = [pd.to_numeric(g[c], errors='coerce').dropna().to_numpy() for c, _ in DELAYS]
        ax.axhline(0, color='0.6', lw=0.8, ls='--', zorder=0)
        _strip_box(ax, vals, range(len(DELAYS)), colors, rng)
        ax.set_xticks(range(len(DELAYS)), [lab for _, lab in DELAYS], rotation=20)
        ax.set_xlim(-0.6, len(DELAYS) - 0.4)
        ax.set_title(pulse.replace('_', ', '), pad=14)
        if j == 0:
            ax.set_ylabel('Onset delay (s)\n> 0: second region later')
    fig.suptitle(f"{treatment}: onset delays between regions (intact cells)")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_dye_region_mean_traces(grouped_data: Dict, table: pd.DataFrame, treatment: str,
                                out_path: Path) -> Optional[Path]:
    """Median dF/F0 (IQR band) per region aligned to the pulse, one panel per pulse (intact cells)."""
    sub = table[(table['Treatment'] == treatment) & (table['Fate'] == 'Intact')]
    if sub.empty:
        return None
    pulses = _pulses_in(sub)
    traces = {p: mean_region_traces(grouped_data, treatment, p) for p in pulses}
    pulses = [p for p in pulses if traces[p]]
    if not pulses:
        return None
    fig, axes = plt.subplots(1, len(pulses), figsize=(3.4 * len(pulses) + 0.6, 3.4),
                             squeeze=False, sharey=True, constrained_layout=True)
    for j, pulse in enumerate(pulses):
        ax = axes[0, j]
        for R in DYE_REGIONS:
            if R not in traces[pulse]:
                continue
            t, m, s, n = traces[pulse][R]
            ax.plot(t, m, color=REGION_COLORS[R], lw=1.4,
                    marker=utils.region_marker(R), ms=utils.SYMBOL_SIZE, markevery=max(1, len(t) // 8),
                    label=f"{REGION_LABELS[R]} (n≤{int(n.max())})")
            ax.fill_between(t, m - s[0], m + s[1], color=REGION_COLORS[R], alpha=0.2, lw=0)
        ax.axvline(0, color='0.4', lw=0.8, ls=':')
        ax.axhline(0, color='0.8', lw=0.6)
        ax.set_xlabel('Time after pulse (s)')
        ax.set_title(pulse.replace('_', ', '))
        if j == 0:
            ax.set_ylabel('ΔF/F0 (median, IQR)')
        ax.legend(fontsize=7, frameon=False, loc='upper left')
    fig.suptitle(f"{treatment}: dye uptake per region (intact cells)")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_dye_region_analysis(grouped_data: Dict, output_dir: Path,
                            treatments: Iterable[str] = ('WT',)) -> Optional[pd.DataFrame]:
    """Write the region timing tables and figures for every treatment."""
    output_dir = Path(output_dir)
    table = dye_region_table(grouped_data)
    if table.empty:
        logger.info("Dye region timing: no pulsed traps with dye data.")
        return table
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / 'Dye_region_timing_per_trap.csv', index=False)
    summarise_dye_regions(table).to_csv(output_dir / 'Dye_region_timing_summary.csv', index=False)
    n_timed = int(table[list(DYE_SUMMARY_COLUMNS)].notna().any(axis=1).sum())
    if n_timed == 0:
        logger.warning("Dye region timing: no trap_summary.csv with onset/t50 columns was found; "
                       "rerun the single-experiment analysis to get them. Mean traces only.")
    for treatment in treatments:
        tag = str(treatment).replace(' ', '_')
        for label, func, args in (
                ('onset/t50', plot_dye_region_onset_t50,
                 (table, treatment, output_dir / f'Dye_region_onset_t50_{tag}.pdf')),
                ('delays', plot_dye_region_delays,
                 (table, treatment, output_dir / f'Dye_region_delays_{tag}.pdf')),
                ('mean traces', plot_dye_region_mean_traces,
                 (grouped_data, table, treatment, output_dir / f'Dye_region_mean_traces_{tag}.pdf'))):
            if label != 'mean traces' and n_timed == 0:
                continue
            try:
                func(*args)
            except Exception as e:
                logger.error(f"Dye region {label} figure ({treatment}) failed: {e}")
    logger.info(f"Dye region timing: {len(table)} pulsed traps ({n_timed} with onset/t50) "
                f"-> {output_dir}")
    return table
