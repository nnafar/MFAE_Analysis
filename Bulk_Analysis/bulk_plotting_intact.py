# -*- coding: utf-8 -*-
"""
bulk_plotting_intact.py  (revised v2)
=======================================
Intact-cells-only plotting for bulk MFAE analysis.

Changes vs v1
-------------
B  All panels share the same y-axis range for easy cross-trap comparison.
C  Now runs for EVERY condition including control (voltage = 0).
D  t_common fixed at 8.5 s.  All conditions on one plot; Control shown as
   its own x-axis group.  Colours: Control=blue, 100us=red, others=grey.
"""

import logging
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
from scipy.stats import pearsonr

import bulk_file_handling as bfh

logger = logging.getLogger(__name__)

# [plt.style](http://plt.style).use('seaborn-v0_8-whitegrid') # Commented out to potentially allow user's global style, or specific style for this script
sns.set_context("talk", font_scale=0.85)

PALETTE_COND = {"Control": "#1f77b4", "100us": "#d62728"}
COLOR_MEAN = "#000000"
COLOR_INDIVIDUAL_TRACE = '#aaaaaa' # New color for individual traces in ensemble plot
COLOR_INDIVIDUAL_ALPHA = 0.30     # Alpha for individual traces
COLOR_MEAN_STD_SHADE = '#333333' # Color for mean +/- SD shaded area
COLOR_FIT_PRE = "#2ca02c"
COLOR_FIT_POST = "#9467bd"
COLOR_J = "#e377c2"
COLOR_KV = "#17becf"

SAVE_DPI = 300
PANEL_DPI = 150
PALETTE_CONTROL_COLOR = "#1f77b4"
T_COMMON = 10 # fixed time horizon for Plot D (seconds)

# =============================================================================
# HELPERS
# =============================================================================

def _is_intact(trap: bfh.TrapData) -> bool:
    t = trap.protrusion_data.get('Time_s', np.array([]))
    if len(t) == 0 or trap.full_experiment_duration == 0:
        return False
    return t[-1] >= 0.95 * trap.full_experiment_duration

def _cond_label(meta: bfh.ExperimentMetadata) -> str:
    if meta.voltage == 0:
        return f"{meta.pressure}Pa_Control"
    return f"{meta.pressure}Pa_{meta.voltage}V_{meta.duration_label}"

def _cond_tag(meta: bfh.ExperimentMetadata) -> str:
    if meta.voltage == 0:
        return "Control"
    label = meta.duration_label.lower().replace("\xb5", "u")
    return "100us" if label == "100us" else f"{meta.voltage}V_{meta.duration_label}"

def _align_to_pulse(time_array: np.ndarray, pulse_frame: int) -> np.ndarray:
    if len(time_array) <= pulse_frame:
        dt = (time_array[1] - time_array[0]) if len(time_array) > 1 else 1.0
        return time_array - pulse_frame * dt
    return time_array - time_array[pulse_frame]

def _slope(t: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    return np.polyfit(t, y, 1) if len(t) >= 2 else (np.nan, np.nan)

def _interp_common(time_list, data_list, dt):
    valid = [(t, y) for t, y in zip(time_list, data_list) if len(t) >= 2]
    if not valid:
        return np.array([]), np.array([])
    
    # Calculate a broader range for common_t to encompass all data in the lists
    all_times_flat = np.concatenate([t_arr for t_arr, _ in valid])
    t_min_overall = float(np.nanmin(all_times_flat))
    t_max_overall = float(np.nanmax(all_times_flat))
    
    # Ensure common_t starts at or before the earliest data point and ends at or after the latest
    common = np.arange(np.floor(t_min_overall), np.ceil(t_max_overall) + dt, dt) # Added +dt to ensure upper bound is included
    
    rows = [interp1d(ts, ys, kind='linear', bounds_error=False, fill_value=np.nan)(common) for ts, ys in valid]
    return common, np.array(rows)

def _pick_color(cond: str) -> str:
    if 'Control' in cond or '0V' in cond:
        return PALETTE_COND.get('Control', '#1f77b4')
    if '100us' in cond.lower().replace('\xb5', 'u'):
        return PALETTE_COND.get('100us', '#d62728')
    return '#888888'

def _save(fig, path: Path, dpi: int = SAVE_DPI):
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logger.info(f" -> Saved {path.name}")

def _find_entry_idx(raw: np.ndarray, smooth_size: int = 3,
                    threshold_um: float = 1.0) -> int:
    smoothed = uniform_filter1d(raw.astype(float), size=smooth_size)
    idx_min  = int(np.argmin(smoothed))

    # Baseline from the minimum point itself, not from preceding frames
    baseline  = float(smoothed[idx_min])
    threshold = baseline + threshold_um

    # Search AFTER the minimum (not from it)
    search = smoothed[idx_min + 1:]          # ← +1 here is the key change
    above  = search > threshold
    runs   = np.where(above[:-1] & above[1:])[0]

    if len(runs) > 0:
        return idx_min + 1 + int(runs[0])   # ← +1 offset to match
    return idx_min

# =============================================================================
# MECHANICAL MODELS
# =============================================================================

def _kv(t, E, eta):
    return (1.0 / E) * (1.0 - np.exp(-t * E / eta))

def _jeffreys(t, E, eta1, eta2):
    return (1.0 / E) * (1.0 - np.exp(-t * E / eta1)) + t / eta2

def _bic(n, k, ss):
    return np.inf if (ss <= 0 or n <= k) else n * np.log(ss / n) + k * np.log(n)

def _fit_best_model(t_rel, L_norm):
    mask = np.isfinite(t_rel) & np.isfinite(L_norm) & (t_rel >= 0)
    t, y = t_rel[mask], L_norm[mask]
    if len(t) < 6:
        return None, None, {}

    results = {}
    Lmax = max(float(np.nanmax(y)), 1e-9)

    try:
        p, _ = curve_fit(_kv, t, y, p0=[1/Lmax, 10.0], bounds=([1e-12]*2, [1e9]*2), maxfev=30000)
        ss = float(np.sum((y - _kv(t, *p))**2))
        results['Kelvin-Voigt'] = dict(params={'E': p[0], 'eta': p[1]}, curve=_kv(t_rel, *p), bic=_bic(len(t), 2, ss))
    except Exception:
        pass

    try:
        p, _ = curve_fit(_jeffreys, t, y, p0=[1/Lmax, 10.0, 1e4], bounds=([1e-12]*3, [1e9]*3), maxfev=30000)
        ss = float(np.sum((y - _jeffreys(t, *p))**2))
        results['Jeffreys'] = dict(params={'E': p[0], 'eta1': p[1], 'eta2': p[2]}, curve=_jeffreys(t_rel, *p), bic=_bic(len(t), 3, ss))
    except Exception:
        pass

    if not results:
        return None, None, {}

    best = min(results, key=lambda k: results[k]['bic'])
    return best, results[best]['curve'], results[best]['params']

# =============================================================================
# PLOT A – Correlation length vs uptake (Control vs 100 us)
# =============================================================================

# ── Colour maps for each pulsed condition ────────────────────────────────────
# (cmap_name, shade_lo, shade_hi, base_line_color)
COND_STYLE = {
    "100us":    ("Purples", 0.35, 0.95, "#6a0dad"),
    "5ms":      ("Oranges", 0.35, 0.95, "#d97300"),
    "100V_5ms": ("Oranges", 0.35, 0.95, "#d97300"),   # alias in case tag comes out this way
}
TRAP_ID_MIN = 1
TRAP_ID_MAX = 18


def plot_intact_correlation_length_vs_uptake(grouped_data, output_dir: Path,
                                             T_DELTA: float = 100.0):
    """
    Scatter: Delta-L (T_DELTA seconds after pulse) vs max protrusion dye uptake
    in the same T_DELTA window post-pulse.

    Delta-L = L(t=T_DELTA after pulse) - L(t=0 at pulse moment).
    For Control cells, t=0 is still defined as pulse_frame * dt (which is
    typically the start of the recording), so Delta-L reflects passive drift
    over T_DELTA seconds and uptake stays near 0.

    Parameters
    ----------
    T_DELTA : float
        Seconds post-pulse to measure Delta-L and max uptake (default 300 s).
        Lower to e.g. 100 if experiments are shorter.
    """
    logger.info(f"Plot A (v4): Correlation length vs uptake (T_DELTA={T_DELTA} s)...")

    # ── DIAGNOSTIC ────────────────────────────────────────────────────────────
    logger.info("  === DIAGNOSTIC ===")
    for key in sorted(grouped_data.keys()):
        for trap in grouped_data[key]:
            meta = trap.metadata
            t    = trap.protrusion_data.get('Time_s', np.array([]))
            logger.info(
                f"  key={key!r}  exp={meta.experiment_id}  trap={trap.trap_id}"
                f"  voltage={meta.voltage}  dur={meta.duration_label!r}"
                f"  tag={_cond_tag(meta)!r}  intact={_is_intact(trap)}"
                f"  prot_dur={round(float(t[-1]),1) if len(t) else 'N/A'}s"
                f"  pulse_frame={meta.pulse_frame}"
            )
    logger.info("  === END DIAGNOSTIC ===")

    drop_counts = {
        'not_intact': 0,
        'no_prot_data': 0,
        'too_short_after_pulse': 0,
        'nan_interp': 0,
        'no_uptake_col': 0,
        'no_post_pulse_uptake': 0,
    }

    records = []
    for key in sorted(grouped_data.keys()):
        for trap in grouped_data[key]:

            # ── 1. Intact check ───────────────────────────────────────────
            if not _is_intact(trap):
                drop_counts['not_intact'] += 1
                continue

            tag = _cond_tag(trap.metadata)

            # ── 2. Protrusion data ────────────────────────────────────────
            pd_d = trap.protrusion_data
            if 'Time_s' not in pd_d or 'Protrusion_Length_um' not in pd_d:
                drop_counts['no_prot_data'] += 1
                continue

            t_prot = pd_d['Time_s'].copy().astype(float)
            L_prot = pd_d['Protrusion_Length_um'].copy().astype(float)
            valid  = np.isfinite(t_prot) & np.isfinite(L_prot)
            t_prot, L_prot = t_prot[valid], L_prot[valid]
            if len(t_prot) < 2:
                drop_counts['no_prot_data'] += 1
                continue

            # ── 3. Align to pulse on the FULL array (before any slicing) ─
            #    This ensures t=0 (pulse moment) is always inside the array.
            t_aligned = _align_to_pulse(t_prot, trap.metadata.pulse_frame)

            # ── 4. Check coverage: need data from t=0 to t=T_DELTA ────────
            if t_aligned[-1] < T_DELTA:
                drop_counts['too_short_after_pulse'] += 1
                logger.debug(
                    f"  SKIP {trap.metadata.experiment_id} T{trap.trap_id}: "
                    f"aligned trace ends at {t_aligned[-1]:.1f}s < {T_DELTA}s"
                )
                continue

            # ── 5. Interpolate L at pulse moment (t=0) and t=T_DELTA ──────
            f_interp = interp1d(t_aligned, L_prot, kind='linear',
                                bounds_error=False, fill_value=np.nan)
            L0 = float(f_interp(0.0))
            Lt = float(f_interp(T_DELTA))

            if not np.isfinite(L0) or not np.isfinite(Lt):
                drop_counts['nan_interp'] += 1
                logger.debug(
                    f"  SKIP {trap.metadata.experiment_id} T{trap.trap_id}: "
                    f"NaN interp  L0={L0:.2f}  Lt={Lt:.2f}"
                )
                continue

            ml = Lt - L0

            # ── 6. Max dye uptake (protrusion, post-pulse window) ─────────
            ud  = trap.uptake_data
            col = next((c for c in ['Protrusion_Normalized_dF_F0'] if c in ud), None)
            if col is None:
                drop_counts['no_uptake_col'] += 1
                logger.debug(
                    f"  SKIP {trap.metadata.experiment_id} T{trap.trap_id}: "
                    f"missing Protrusion_Normalized_dF_F0  cols={list(ud.keys())}"
                )
                continue

            at_up     = _align_to_pulse(ud['Time_s'], trap.metadata.pulse_frame)
            post_mask = (at_up >= 0) & (at_up <= T_DELTA)
            post      = ud[col][post_mask]

            if len(post) == 0 or not np.any(np.isfinite(post)):
                drop_counts['no_post_pulse_uptake'] += 1
                continue

            mu = float(np.nanmax(post))

            if np.isfinite(ml) and np.isfinite(mu):
                records.append({
                    'Condition':       tag,
                    'Delta_L_um':      ml,
                    'Max_Uptake':      mu,
                    'Trap_ID':         trap.trap_id,
                    'Experiment':      trap.metadata.experiment_id,
                })

    logger.info(f"  Drop counts: {drop_counts}")
    logger.info(f"  Total records kept: {len(records)}")

    if not records:
        logger.warning("  No data for Plot A — check drop counts and DIAGNOSTIC above.")
        return

    df = pd.DataFrame(records)
    logger.info(f"  Per-condition counts: {df['Condition'].value_counts().to_dict()}")

    ctrl_df    = df[df['Condition'] == 'Control']
    pulse_tags = sorted([t for t in df['Condition'].unique() if t != 'Control'])

    n_cbars   = len(pulse_tags)
    fig_width = 9 + 1.2 * n_cbars
    fig, ax   = plt.subplots(figsize=(fig_width, 7))
    legend_handles = []
    r_text_y  = 0.97

    # ── Control ───────────────────────────────────────────────────────────────
    if len(ctrl_df) > 0:
        ax.scatter(ctrl_df['Delta_L_um'], ctrl_df['Max_Uptake'],
                   color=PALETTE_CONTROL_COLOR, s=90, alpha=0.88,
                   edgecolors='white', linewidths=0.5, zorder=3)
        if len(ctrl_df) >= 3:
            x, y = ctrl_df['Delta_L_um'].values, ctrl_df['Max_Uptake'].values
            r, p = pearsonr(x, y)
            m, b = np.polyfit(x, y, 1)
            xl   = np.linspace(x.min(), x.max(), 200)
            # ax.plot(xl, m*xl+b, color=PALETTE_CONTROL_COLOR, lw=1.6, ls='--', alpha=0.75)
            # ps = f"p={p:.3f}" if p >= 0.001 else "p<0.001"
            # ax.text(0.04, r_text_y, f"Control  r={r:.2f}, {ps}",
            #         transform=ax.transAxes, fontsize=9,
            #         color=PALETTE_CONTROL_COLOR, va='top', fontweight='bold')
            #r_text_y -= 0.08
        legend_handles.append(
            mlines.Line2D([], [], color=PALETTE_CONTROL_COLOR,
                          marker='o', lw=0, ms=8, label=f'Control (n={len(ctrl_df)})'))
    else:
        logger.warning(
            "  No Control records in Plot A.\n"
            "  Most likely cause: Control recordings are shorter than T_DELTA after\n"
            f"  pulse alignment.  Try lowering T_DELTA (currently {T_DELTA} s),\n"
            "  or check drop_counts above for the exact reason."
        )

    # ── Pulsed groups ─────────────────────────────────────────────────────────
    for p_idx, ptag in enumerate(pulse_tags):
        pulse = df[df['Condition'] == ptag].copy()
        if len(pulse) == 0:
            continue

        # Normalise tag for style lookup (handles "100V_5ms" → "5ms" alias)
        style_key = ptag
        if style_key not in COND_STYLE:
            # Try stripping voltage prefix e.g. "100V_5ms" → "5ms"
            parts = style_key.split('_', 1)
            if len(parts) == 2 and parts[1] in COND_STYLE:
                style_key = parts[1]

        if style_key in COND_STYLE:
            cmap_name, lo, hi, base_color = COND_STYLE[style_key]
        else:
            cmap_name, lo, hi, base_color = ('Greens', 0.35, 0.95, '#228833')

        cmap = cm.get_cmap(cmap_name)
        norm = mcolors.Normalize(vmin=TRAP_ID_MIN, vmax=TRAP_ID_MAX)

        for tid in sorted(pulse['Trap_ID'].unique()):
            sub   = pulse[pulse['Trap_ID'] == tid]
            frac  = float(norm(tid)) * (hi - lo) + lo
            color = cmap(frac)
            ax.scatter(sub['Delta_L_um'], sub['Max_Uptake'],
                       color=color, s=80, alpha=0.88,
                       edgecolors='white', linewidths=0.5, zorder=3)

        if len(pulse) >= 3:
            x, y = pulse['Delta_L_um'].values, pulse['Max_Uptake'].values
            r, p = pearsonr(x, y)
            m, b = np.polyfit(x, y, 1)
            xl   = np.linspace(x.min(), x.max(), 200)
            # ax.plot(xl, m*xl+b, color=base_color, lw=1.8, ls='--', alpha=0.75)
            # ps = f"p={p:.3f}" if p >= 0.001 else "p<0.001"
            # ax.text(0.04, r_text_y, f"{ptag}  r={r:.2f}, {ps}",
            #         transform=ax.transAxes, fontsize=9,
            #         color=base_color, va='top', fontweight='bold')
            # r_text_y -= 0.08

        sm = cm.ScalarMappable(
            cmap=cmap,
            norm=mcolors.Normalize(vmin=TRAP_ID_MIN, vmax=TRAP_ID_MAX))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02 + p_idx * 0.09, shrink=0.65, aspect=20)
        cbar.set_label(f'Trap ({ptag})', fontsize=9)
        cbar.set_ticks(range(TRAP_ID_MIN, TRAP_ID_MAX + 1, 3))

        # ── Uptake % caption beneath this colorbar ────────────────────────
        UPTAKE_THRESHOLD = 0.0
        n_total  = len(pulse)
        n_uptake = int((pulse['Max_Uptake'] > UPTAKE_THRESHOLD).sum())
        pct      = 100.0 * n_uptake / n_total
        cbar.ax.text(
            0.5, -0.08,
            f"{n_uptake}/{n_total} with\nuptake > {UPTAKE_THRESHOLD}\n({pct:.0f}%)",
            transform=cbar.ax.transAxes,
            ha='center', va='top',
            fontsize=8, color=base_color, fontweight='bold',
        )
        logger.info(f"  Uptake >{UPTAKE_THRESHOLD}: {ptag}  {n_uptake}/{n_total} ({pct:.1f}%)")

        legend_handles.append(
            mlines.Line2D([], [], color=base_color,
                        marker='o', lw=0, ms=8, label=f'{ptag} (n={len(pulse)})'))

    ax.set_xlabel(f"Change in Protrusion Length ({int(T_DELTA)} s - post pulse) (µm)", fontsize=12)
    ax.set_ylabel(f"Max Normalised Dye Uptake (dF/F0) ({int(T_DELTA)} s - post pulse)", fontsize=12)
    # ax.set_title(
    #     f"Change in Protrusion Length ({int(T_DELTA)} s) vs. Dye Uptake\n"
    #     "(Intact cells only — all conditions, trap colour gradients)",
    #     fontsize=12, fontweight='bold')
    ax.legend(handles=legend_handles, frameon=True, fontsize=9, loc='upper right')

    plt.tight_layout()
    _save(fig, Path(output_dir) / "Intact_A_Correlation_Length_Uptake.png")


        

# =============================================================================
# PLOT B – Recoil fits multipanel, shared y-axis
# =============================================================================

def plot_intact_recoil_fits_multipanel(grouped_data, output_dir: Path):
    logger.info("Plot B: Recoil fits multipanel (intact only, shared y-axis)...")
    for key in sorted(grouped_data.keys()):
        traps = [t for t in grouped_data[key] if _is_intact(t)]
        if not traps:
            continue
        
        cond = _cond_label(traps[0].metadata)
        
        by_id: Dict[int, list] = {}
        for t in traps:
            by_id.setdefault(t.trap_id, []).append(t)
        
        sorted_ids = sorted(by_id.keys())
        n = len(sorted_ids)
        cols = min(5, n)
        rows = math.ceil(n / cols)
        
        # Pass 1: global y-limits
        g_ymin, g_ymax = np.inf, -np.inf
        for tid in sorted_ids:
            for trap in by_id[tid]:
                pd_d = trap.protrusion_data
                if 'Time_s' not in pd_d:
                    continue
                t_raw = pd_d['Time_s']
                L = pd_d.get('Protrusion_Length_um', np.array([]))
                if len(t_raw) < 5:
                    continue
                at = _align_to_pulse(t_raw, trap.metadata.pulse_frame)
                win = (at >= -10) & (at <= 10) & np.isfinite(L)
                if np.any(win):
                    g_ymin = min(g_ymin, float(np.nanmin(L[win])))
                    g_ymax = max(g_ymax, float(np.nanmax(L[win])))
        
        if np.isfinite(g_ymin) and np.isfinite(g_ymax):
            pad = (g_ymax - g_ymin) * 0.08
            y_lim = (g_ymin - pad, g_ymax + pad)
        else:
            y_lim = (None, None)
            
        # Pass 2: draw
        fig, axes = plt.subplots(rows, cols, figsize=(4.5*cols, 3.5*rows), squeeze=False)
        axes_flat = axes.flatten()
        
        handles = [
            mlines.Line2D([], [], color='#555555', marker='o', lw=0, ms=4, label='Data (intact)'),
            mlines.Line2D([], [], color=COLOR_FIT_PRE, lw=2, label='Pre-pulse fit (-5 to 0 s)'),
            mlines.Line2D([], [], color=COLOR_FIT_POST, lw=2, label='Post-pulse fit (0 to +2 s)'),
        ]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=10)
        fig.text(0.5, 0.005, 'Time from Pulse (s)', ha='center', fontsize=12)
        fig.text(0.005, 0.5, 'Protrusion Length (um)', va='center', rotation='vertical', fontsize=12)
        
        for i, tid in enumerate(sorted_ids):
            ax = axes_flat[i]
            ax.set_title(f"Trap {tid}", fontsize=9, fontweight='bold')
            if y_lim[0] is not None:
                ax.set_ylim(y_lim)
            
            for trap in by_id[tid]:
                pd_d = trap.protrusion_data
                if 'Time_s' not in pd_d:
                    continue
                t_raw = pd_d['Time_s']
                L = pd_d.get('Protrusion_Length_um', np.array([]))
                if len(t_raw) < 5:
                    continue
                
                at = _align_to_pulse(t_raw, trap.metadata.pulse_frame)
                win = (at >= -10) & (at <= 10)
                ax.plot(at[win], L[win], 'o', c='#555555', ms=2, alpha=0.45)
                
                mp = (at >= -5) & (at < 0) & np.isfinite(L)
                if np.sum(mp) > 2:
                    s, b = _slope(at[mp], L[mp])
                    ax.plot(at[mp], s*at[mp]+b, c=COLOR_FIT_PRE, lw=1.8)
                    ax.text(0.04, 0.93, f"Pre: {s:+.2f} um/s", transform=ax.transAxes, fontsize=7, color=COLOR_FIT_PRE, fontweight='bold')
                
                mpo = (at >= 0) & (at <= 2) & np.isfinite(L)
                if np.sum(mpo) > 2:
                    s, b = _slope(at[mpo], L[mpo])
                    ax.plot(at[mpo], s*at[mpo]+b, c=COLOR_FIT_POST, lw=1.8)
                    ax.text(0.04, 0.80, f"Post: {s:+.2f} um/s", transform=ax.transAxes, fontsize=7, color=COLOR_FIT_POST, fontweight='bold')
            
            ax.axvline(0, color='black', ls=':', lw=0.9)
            
        for j in range(i + 1, len(axes_flat)):
            axes_flat[j].axis('off')
            
        plt.tight_layout(rect=[0.03, 0.03, 1, 0.96])
        _save(fig, output_dir / f"Intact_B_Recoil_Fits_{cond}.png", dpi=PANEL_DPI)


# =============================================================================
# NEW PLOT B_Ensemble – Recoil fits ensemble, mean and std dev
# =============================================================================

def plot_intact_recoil_fits_ensemble(grouped_data, output_dir: Path):
    logger.info("Plot B_Ensemble: Recoil fits ensemble (intact only, pulse-centred)...")

    for key in sorted(grouped_data.keys()):
        traps = [t for t in grouped_data[key] if _is_intact(t)]
        if not traps:
            continue

        cond = _cond_label(traps[0].metadata)
        time_list_aligned = []
        len_list_aligned  = []
        trap_list         = []

        for trap in traps:
            pd_d = trap.protrusion_data
            if 'Time_s' not in pd_d or 'Protrusion_Length_um' not in pd_d:
                continue
            t_raw = pd_d['Time_s'].copy().astype(float)
            L_raw = pd_d['Protrusion_Length_um'].copy().astype(float)

            valid = np.isfinite(t_raw) & np.isfinite(L_raw)
            t_raw, L_raw = t_raw[valid], L_raw[valid]
            if len(t_raw) < 5:
                continue

            dt = float(np.median(np.diff(t_raw)))
            if not np.isfinite(dt) or dt <= 0:
                continue

            pulse_time_s = trap.metadata.pulse_frame * dt
            at = t_raw - pulse_time_s

            # Window: -5s to +60s around pulse
            win = (at >= -5) & (at <= 60) & np.isfinite(L_raw)
            if np.sum(win) < 5:
                continue

            time_list_aligned.append(at[win])
            len_list_aligned.append(L_raw[win])
            trap_list.append(trap)

        if not time_list_aligned:
            logger.warning(f"  No aligned data for ensemble plot: {cond}")
            continue

        diffs = [np.diff(t) for t in time_list_aligned if len(t) > 1]
        dt_common = float(np.median(np.concatenate(diffs))) if diffs else 0.5
        if not np.isfinite(dt_common) or dt_common <= 0:
            dt_common = 0.5

        common_t, matrix = _interp_common(time_list_aligned, len_list_aligned,
                                          dt=dt_common)
        if len(common_t) == 0 or matrix.shape[0] == 0:
            continue

        # ── Centre each trace on its PRE-PULSE mean (-5→0) ───────────────
        # This preserves the pre-pulse slope shape rather than collapsing
        # everything to zero at t=0, making the pre-pulse fit meaningful.
        pre_win_mask = (common_t >= -5) & (common_t < 0)
        centred    = matrix.copy()
        n_valid    = 0
        valid_mask = np.zeros(matrix.shape[0], dtype=bool)
        for i, row in enumerate(matrix):
            pre_vals = row[pre_win_mask]
            finite_pre = pre_vals[np.isfinite(pre_vals)]
            if len(finite_pre) >= 2:
                centred[i]    = row - float(np.mean(finite_pre))
                valid_mask[i] = True
                n_valid      += 1
            else:
                centred[i] = np.full_like(row, np.nan)

        # ── Sparse mask: require ≥30% of traces ──────────────────────────
        n_contributing = np.sum(np.isfinite(centred), axis=0)
        sparse = n_contributing < (n_valid * 0.30)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_L = np.nanmean(centred, axis=0)
            std_L  = np.nanstd(centred,  axis=0)
        mean_L[sparse] = np.nan
        std_L[sparse]  = np.nan

        # ── Pre-pulse fit on mean (-5 → 0) ───────────────────────────────
        mp = (common_t >= -5) & (common_t < 0) & np.isfinite(mean_L)
        pre_slope, pre_intercept = (np.nan, np.nan)
        if np.sum(mp) > 2:
            pre_slope, pre_intercept = _slope(common_t[mp], mean_L[mp])

        # ── Post-pulse fit on mean (0 → +10s) ────────────────────────────
        mpo = (common_t >= 0) & (common_t <= 10) & np.isfinite(mean_L)
        post_slope, post_intercept = (np.nan, np.nan)
        if np.sum(mpo) > 2:
            post_slope, post_intercept = _slope(common_t[mpo], mean_L[mpo])

        # ── Outlier detection (pre and post windows) ──────────────────────
        def _outlier_ids(t_lo, t_hi):
            win_mask = (common_t >= t_lo) & (common_t <= t_hi)
            rep = np.array([
                float(np.nanmean(centred[i][win_mask]))
                if valid_mask[i] else np.nan
                for i in range(len(trap_list))
            ])
            finite = rep[np.isfinite(rep)]
            if len(finite) < 4:
                return {}
            q1, q3 = float(np.percentile(finite, 25)), float(np.percentile(finite, 75))
            iqr = q3 - q1
            out = {}
            for i, (val, trap) in enumerate(zip(rep, trap_list)):
                # 3×IQR fence — only flag genuine extremes
                if np.isfinite(val) and (val < q1 - 3.0*iqr or val > q3 + 3.0*iqr):
                    t_mid   = (t_lo + t_hi) / 2
                    idx_mid = int(np.argmin(np.abs(common_t - t_mid)))
                    y_val   = float(centred[i][idx_mid]) \
                              if np.isfinite(centred[i][idx_mid]) else val
                    out[i]  = (t_mid, y_val,
                               f"{trap.metadata.experiment_id} T{trap.trap_id}")
            return out

        pre_outliers  = _outlier_ids(-5, 0)
        post_outliers = _outlier_ids(0, 10)
        all_outliers  = {**pre_outliers, **post_outliers}

        # ── Plot ──────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(12, 6))

        # Individual traces
        for i, row in enumerate(centred):
            color = '#cc0000' if i in all_outliers else COLOR_INDIVIDUAL_TRACE
            alpha = 0.55      if i in all_outliers else COLOR_INDIVIDUAL_ALPHA
            lw    = 1.0       if i in all_outliers else 0.6
            ax.plot(common_t, row, color=color, lw=lw, alpha=alpha, zorder=2)

        # Mean ± SD
        ax.fill_between(common_t, mean_L - std_L, mean_L + std_L,
                        color=COLOR_MEAN_STD_SHADE, alpha=0.15,
                        edgecolor='none', label='Mean +/- SD', zorder=3)
        ax.plot(common_t, mean_L, color=COLOR_MEAN, lw=2.2,
                label=f"Mean (n={n_valid})", zorder=4)

        # Pre-pulse fit line: drawn only over -5→0, but EXTRAPOLATED to +10s
        # as a dashed line so you can compare the "no-pulse" counterfactual
        if np.isfinite(pre_slope):
            # Solid over measured pre-pulse window
            t_pre_plot = common_t[(common_t >= -5) & (common_t <= 0)]
            ax.plot(t_pre_plot, pre_slope * t_pre_plot + pre_intercept,
                    c=COLOR_FIT_PRE, lw=2.0, ls='-', zorder=5,
                    label=f"Pre-pulse slope={pre_slope:+.3f} um/s")
            # Dashed extrapolation into post-pulse window
            t_extrap = common_t[(common_t > 0) & (common_t <= 10)]
            ax.plot(t_extrap, pre_slope * t_extrap + pre_intercept,
                    c=COLOR_FIT_PRE, lw=1.6, ls='--', zorder=5,
                    label='Pre-pulse trend (extrapolated)')

        # Post-pulse fit line: 0 → +10s in pink
        if np.isfinite(post_slope):
            t_post_plot = common_t[(common_t >= 0) & (common_t <= 10)]
            ax.plot(t_post_plot, post_slope * t_post_plot + post_intercept,
                    c='#e377c2', lw=2.0, ls='-', zorder=5,
                    label=f"Post-pulse slope={post_slope:+.3f} um/s")

        # Annotate outliers with staggered y positions to avoid overlap
        for offset_idx, (i, (t_pos, y_pos, label)) in enumerate(all_outliers.items()):
            ax.annotate(label,
                        xy=(t_pos, y_pos),
                        xytext=(12, offset_idx * 18),  # stagger vertically
                        textcoords='offset points',
                        fontsize=7, color='#cc0000', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='#cc0000', lw=0.8),
                        va='center')

        ax.axvline(0, color='black', ls=':', lw=1.2, label='Pulse', zorder=6)
        ax.axhline(0, color='black', ls='--', lw=0.7, alpha=0.4, zorder=1)

        ax.set_xlabel("Time from Pulse (s)", fontsize=12)
        ax.set_ylabel("Delta L from pulse moment (um)", fontsize=12)
        ax.set_xlim(-5, 60)
        ax.set_title(
            f"Ensemble Protrusion Response to Pulse — {cond}\n"
            f"Intact cells only  |  centred on length at pulse (t=0)",
            fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, frameon=True, loc='upper left')
        ax.grid(False)
        plt.tight_layout()
        _save(fig, output_dir / f"Intact_B_Recoil_Ensemble_{cond}.png")


# =============================================================================
# PLOT C – Normalised protrusion, all conditions including control
# =============================================================================

def plot_intact_protrusion_normalized(grouped_data, output_dir: Path):
    logger.info("Plot C: Normalised protrusion + fit (all conditions, intact only)...")
    for key in sorted(grouped_data.keys()):
        intact = [t for t in grouped_data[key] if _is_intact(t)]
        if not intact:
            continue
        
        cond = _cond_label(intact[0].metadata)
        
        time_list, len_list = [], []
        for trap in intact:
            pd_d = trap.protrusion_data
            if 'Time_s' not in pd_d or 'Protrusion_Length_um' not in pd_d:
                continue
            
            t = pd_d['Time_s'].copy().astype(float)
            raw = pd_d['Protrusion_Length_um'].copy().astype(float)
            
            valid = np.isfinite(t) & np.isfinite(raw)
            t, raw = t[valid], raw[valid]
            
            if len(t) < 6:
                continue
            
            # Normalize to entry point (t=0)

            #idx0 = int(entry_candidates[0]) if len(entry_candidates) > 0 else 0

            idx0 = _find_entry_idx(raw)
            t = t[idx0:] - t[idx0]
            raw = raw[idx0:]
            
            # Outlier filtering for large deltas
            deltas = np.abs(np.diff(raw))
            if len(deltas) > 0:
                thresh = float(np.median(deltas)) + 3.0 * float(
                    np.percentile(deltas, 75) - np.percentile(deltas, 25))
                raw = raw.copy()
                raw[np.where(deltas > thresh)[0] + 1] = np.nan # Mark as NaN points that follow large jumps
            
            time_list.append(t)
            len_list.append(raw)
        
        if not time_list:
            continue
        
        dt = float(np.median([np.median(np.diff(t)) for t in time_list if len(t) > 1]))
        common_t, matrix = _interp_common(time_list, len_list, dt=dt)
        
        if len(common_t) == 0:
            continue
            
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_L = np.nanmean(matrix, axis=0)
            std_L = np.nanstd(matrix, axis=0)
        
        best_model, fit_curve, fit_params = _fit_best_model(common_t, mean_L)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot individual traces
        for row in matrix:
            ax.plot(common_t, row, color='#aaaaaa', lw=1.0, alpha=0.50)
            
        ax.fill_between(common_t, mean_L - std_L, mean_L + std_L,
                        color='#333333', alpha=0.15, edgecolor='none', label='Mean +/- SD')
        ax.plot(common_t, mean_L, color=COLOR_MEAN, lw=2.2, label=f"Mean (n={len(matrix)})")
        
        if fit_curve is not None:
            fc = COLOR_J if best_model == 'Jeffreys' else COLOR_KV
            param_str = " ".join(f"{k}={v:.3g}" for k, v in fit_params.items())
            ax.plot(common_t, fit_curve, color=fc, lw=2.4, ls='--', label=f"{best_model} fit\n{param_str}")
            
        ax.set_xlabel("Time from entry (s)", fontsize=12)
        ax.set_ylabel("Delta L (um, baseline = 0)", fontsize=12)
        ax.set_title(
            f"Normalised Protrusion Dynamics - {cond}\n"
            "Intact cells only | baseline-shifted to entry", fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, frameon=True, loc='upper left')
        ax.set_ylim(bottom=-0.5) # Maintain a common lower y-limit for comparison across C plots if needed
        ax.grid(False)

        plt.tight_layout()
        _save(fig, output_dir / f"Intact_C_Protrusion_Normalised_{cond}.png")

# =============================================================================
# PLOT D (revised) – annotate outliers with experiment ID
# =============================================================================




def plot_intact_protrusion_delta(grouped_data, output_dir: Path):
    """
    Delta_L = L(T_COMMON) - L(entry) for every intact cell.
    Outliers (beyond 1.5 * IQR from Q1/Q3) are annotated with their
    experiment ID so you can trace them back to the raw data.
    """
    logger.info(f"Plot D (revised): Delta-L at t={T_COMMON} s with outlier labels...")

    all_traces = []
    for key in sorted(grouped_data.keys()):
        for trap in grouped_data[key]:
            if not _is_intact(trap):
                continue
            pd_d = trap.protrusion_data
            if 'Time_s' not in pd_d or 'Protrusion_Length_um' not in pd_d:
                continue
            t   = pd_d['Time_s'].copy().astype(float)
            raw = pd_d['Protrusion_Length_um'].copy().astype(float)
            valid = np.isfinite(t) & np.isfinite(raw)
            t, raw = t[valid], raw[valid]
            if len(t) < 3:
                continue
            idx_entry = _find_entry_idx(raw, smooth_size=3, threshold_um=1.0)
            t   = t[idx_entry:] - t[idx_entry]   # time reset to 0 at true entry
            raw = raw[idx_entry:]                 
            all_traces.append((
                _cond_label(trap.metadata),
                trap.metadata.experiment_id,
                trap.trap_id,
                t, raw
            ))

    if not all_traces:
        logger.warning("  No intact data.")
        return

    logger.info(f"  t_common = {T_COMMON} s (fixed), n = {len(all_traces)} cells")

    records, skipped = [], 0
    for cond, exp_id, trap_id, t, raw in all_traces:
        if t[-1] < T_COMMON:
            skipped += 1
            continue
        f = interp1d(t, raw, kind='linear', bounds_error=False, fill_value=np.nan)
        L0, Lt = float(f(0.0)), float(f(T_COMMON))
        if np.isfinite(L0) and np.isfinite(Lt):
            records.append({
                'Condition':   cond,
                'Experiment':  exp_id,
                'Trap_ID':     trap_id,
                'Delta_L_um':  Lt - L0,
            })
        else:
            skipped += 1

    if skipped:
        logger.info(f"  Skipped {skipped} cells shorter than {T_COMMON} s")
    if not records:
        logger.warning("  No records computed.")
        return

    df = pd.DataFrame(records)
    cond_order = sorted(
        df['Condition'].unique(),
        key=lambda c: (0 if ('Control' in c or '0V' in c) else 1, c)
    )
    cond_palette = {c: _pick_color(c) for c in cond_order}

    fig, ax = plt.subplots(figsize=(max(7, 2.8 * len(cond_order)), 6))

    sns.boxplot(data=df, x='Condition', y='Delta_L_um',
                order=cond_order, palette=cond_palette,
                showfliers=False, boxprops=dict(alpha=0.45), ax=ax)
    sns.stripplot(data=df, x='Condition', y='Delta_L_um',
                  order=cond_order, palette=cond_palette,
                  size=7, jitter=True, edgecolor='white',
                  linewidth=0.5, alpha=0.85, ax=ax)

    ax.axhline(0, color='black', ls='--', lw=1.0, alpha=0.55)

    # # ── Annotate outliers per condition ───────────────────────────────────────
    # for idx, cond in enumerate(cond_order):
    #     sub = df[df['Condition'] == cond]['Delta_L_um']

    #     # n label
    #     ax.text(idx, float(sub.max()) + 0.15, f"n={len(sub)}",
    #             ha='center', fontsize=9, color='#333333')

    #     # IQR fence
    #     q1, q3  = float(sub.quantile(0.25)), float(sub.quantile(0.75))
    #     iqr     = q3 - q1
    #     lo_fence = q1 - 1.5 * iqr
    #     hi_fence = q3 + 1.5 * iqr

    #     outlier_rows = df[(df['Condition'] == cond) &
    #                       ((df['Delta_L_um'] < lo_fence) |
    #                        (df['Delta_L_um'] > hi_fence))]

    #     for _, row in outlier_rows.iterrows():
    #         label = f"{row['Experiment']}\nT{int(row['Trap_ID'])}"
    #         ax.annotate(
    #             label,
    #             xy=(idx, row['Delta_L_um']),
    #             xytext=(14, 0),
    #             textcoords='offset points',
    #             fontsize=7,
    #             color='#cc0000',
    #             fontweight='bold',
    #             arrowprops=dict(arrowstyle='->', color='#cc0000', lw=0.8),
    #             va='center',
    #         )

    ax.set_xlabel("Condition", fontsize=12)
    ax.set_ylabel(f"Delta L (um)  [L({T_COMMON}s) - L(entry)]", fontsize=12)
    ax.set_title(
        f"Protrusion Length Change at t = {T_COMMON} s\n"
        "(Intact cells only  |  outliers labelled by Experiment ID + Trap)",
        fontsize=12, fontweight='bold')
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    _save(fig, output_dir / "Intact_D_Protrusion_DeltaL.png")

# ----------------------------------------------------------------------
# PULSE SHADING SETTINGS  (you can change these numbers globally)
# ----------------------------------------------------------------------
PULSE_PRE_START  = 5.0   # seconds before the pulse (pre‑pulse window)
PULSE_POST_END   =  32.0   # seconds after the pulse (post‑pulse window) (exp1.2_4.2.26_trap16)
PULSE_SHADE_COLOR = "#ff0000"
PULSE_SHADE_ALPHA = 0.25

# =============================================================================
# PLOT E – Normalised protrusion + pulse shading
# =============================================================================

def plot_intact_protrusion_normalized_with_pulse_shade(
    grouped_data, output_dir: Path
) -> None:
    """
    Same as ``plot_intact_protrusion_normalized`` (Plot C) but adds a
    semi‑transparent rectangle covering the pulse interval
    (PULSE_PRE_START → PULSE_POST_END).

    The figure is saved as ``Intact_E_Protrusion_Normalised_{cond}.png``.
    """
    logger.info(
        "Plot E: Normalised protrusion with pulse‑shading (intact only)..."
    )
    for key in sorted(grouped_data.keys()):
        intact = [t for t in grouped_data[key] if _is_intact(t)]
        if not intact:
            continue
        cond = _cond_label(intact[0].metadata)

        # ------------------------------------------------------------------
        # Build the aligned time/length lists (exactly as in Plot C)
        # ------------------------------------------------------------------
        time_list, len_list = [], []
        for trap in intact:
            pd_d = trap.protrusion_data
            if "Time_s" not in pd_d or "Protrusion_Length_um" not in pd_d:
                continue
            t = pd_d["Time_s"].astype(float).copy()
            raw = pd_d["Protrusion_Length_um"].astype(float).copy()
            valid = np.isfinite(t) & np.isfinite(raw)
            t, raw = t[valid], raw[valid]
            if len(t) < 6:
                continue

            # Normalise to entry point (t=0)
            idx0 = _find_entry_idx(raw)
            t   = t[idx0:] - t[idx0]
            raw = raw[idx0:]                

            # Outlier filter (identical to Plot C)
            deltas = np.abs(np.diff(raw))
            if len(deltas) > 0:
                thresh = float(np.median(deltas)) + 3.0 * float(
                    np.percentile(deltas, 75) - np.percentile(deltas, 25)
                )
                raw = raw.copy()
                raw[np.where(deltas > thresh)[0] + 1] = np.nan

            time_list.append(t)
            len_list.append(raw)

        if not time_list:
            continue

        # ------------------------------------------------------------------
        # Interpolate onto a common time base
        # ------------------------------------------------------------------
        dt = float(
            np.median([np.median(np.diff(t)) for t in time_list if len(t) > 1])
        )
        common_t, matrix = _interp_common(time_list, len_list, dt=dt)
        if len(common_t) == 0:
            continue

        # ------------------------------------------------------------------
        # Statistics & model fit (identical to Plot C)
        # ------------------------------------------------------------------
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_L = np.nanmean(matrix, axis=0)
            std_L = np.nanstd(matrix, axis=0)

        best_model, fit_curve, fit_params = _fit_best_model(common_t, mean_L)

        # ------------------------------------------------------------------
        # Plot
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 6))

        # Individual traces (light gray)
        for row in matrix:
            ax.plot(common_t, row, color="#aaaaaa", lw=1.0, alpha=0.50)

        # Mean ± SD shading
        ax.fill_between(
            common_t,
            mean_L - std_L,
            mean_L + std_L,
            color="#333333",
            alpha=0.15,
            edgecolor="none",
            label="Mean ± SD",
        )
        # Mean line
        ax.plot(
            common_t,
            mean_L,
            color=COLOR_MEAN,
            lw=2.2,
            label=f"Mean (n={matrix.shape[0]})",
        )

        # Model fit (if available)
        if fit_curve is not None:
            fc = COLOR_J if best_model == "Jeffreys" else COLOR_KV
            param_str = " ".join(f"{k}={v:.3g}" for k, v in fit_params.items())
            ax.plot(
                common_t,
                fit_curve,
                color=fc,
                lw=2.4,
                ls="--",
                label=f"{best_model} fit\n{param_str}",
            )

        # --------------------------------------------------------------
        # **Pulse‑shading**
        # --------------------------------------------------------------
        ax.axvspan(
            PULSE_PRE_START,
            PULSE_POST_END,
            color=PULSE_SHADE_COLOR,
            alpha=PULSE_SHADE_ALPHA,
            label="Pulse window",
        )
 

        # Labels / title / legend
        ax.set_xlabel("Time from entry (s)", fontsize=12)
        ax.set_ylabel("Delta L (µm, baseline = 0)", fontsize=12)
        ax.set_title(
            f"Normalised Protrusion Dynamics – {cond}\n"
            "(Intact cells only | baseline-shifted to entry)",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(fontsize=8, frameon=True, loc="upper left")
        ax.set_ylim(bottom=-0.5)  # keep the same lower limit as Plot C
        ax.grid(False)
        plt.tight_layout()

        _save(fig, output_dir / f"Intact_E_Protrusion_Normalised_{cond}.png")

# =============================================================================
# PLOT F – Uptake exponential time constant tau (intact cells only)
# =============================================================================

def _exp_uptake(t, A, tau):
    """Single exponential saturation: A * (1 - exp(-t/tau))."""
    return A * (1.0 - np.exp(-t / tau))


def _fit_tau(time: np.ndarray, data: np.ndarray):
    """
    Fit A*(1-exp(-t/tau)) to post-pulse data.
    Returns (A, tau, r2) or (nan, nan, nan) on failure.
    """
    mask  = (time > 0) & np.isfinite(data)
    t_fit = time[mask]
    y_fit = data[mask]
    if len(t_fit) < 5:
        return np.nan, np.nan, np.nan
    p0 = [float(np.nanmax(y_fit)), float((t_fit[-1] - t_fit[0]) / 2)]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(_exp_uptake, t_fit, y_fit,
                                p0=p0, maxfev=8000,
                                bounds=([0, 0.1], [np.inf, 1000]))
        A, tau = popt
        residuals = y_fit - _exp_uptake(t_fit, A, tau)
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((y_fit - np.mean(y_fit))**2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return A, tau, r2
    except Exception:
        return np.nan, np.nan, np.nan


PALETTE_REGION = {
    "Body":       "#1f77b4",
    "Protrusion": "#ff7f0e",
    "Total":      "#333333",
}


def plot_intact_uptake_tau(grouped_data, output_dir: Path,
                           r2_min: float = 0.8,
                           tau_max: float = 300.0):
    """
    Uptake exponential time constant (tau) for intact cells only.

    For each intact trap, fits A*(1-exp(-t/tau)) to the post-pulse portion
    of Body, Protrusion, and Total normalised fluorescence.  Only fits with
    r2 >= r2_min and tau <= tau_max are kept (same criteria as the original
    plot_uptake_exponential_fit in bulk_plotting.py).

    Saved as: Intact_F_Uptake_Tau.png
    """
    logger.info("Plot F: Uptake tau (intact only)...")

    records = []
    for key in sorted(grouped_data.keys()):
        traps = grouped_data[key]
        if not traps:
            continue
        cond = _cond_label(traps[0].metadata)

        for trap in traps:
            if not _is_intact(trap):
                continue
            ud = trap.uptake_data
            if 'Time_s' not in ud:
                continue
            at = _align_to_pulse(ud['Time_s'], trap.metadata.pulse_frame)

            region_cols = {
                'Body':       'Body_Normalized_dF_F0',
                'Protrusion': 'Protrusion_Normalized_dF_F0',
                'Total':      'Total_Normalized_dF_F0',
            }
            for region, col in region_cols.items():
                if col not in ud:
                    continue
                _, tau, r2 = _fit_tau(at, ud[col])
                if np.isfinite(tau) and r2 >= r2_min and tau <= tau_max:
                    records.append({
                        'Condition': cond,
                        'Region':    region,
                        'Tau':       tau,
                        'R2':        r2,
                        'Trap_ID':   trap.trap_id,
                        'Experiment': trap.metadata.experiment_id,
                    })

    if not records:
        logger.warning("  No valid tau fits for Plot F.")
        return

    df = pd.DataFrame(records)

    # Sort conditions: Control first
    cond_order = sorted(
        df['Condition'].unique(),
        key=lambda c: (0 if ('Control' in c or '0V' in c) else 1, c)
    )

    fig, ax = plt.subplots(figsize=(max(9, 3.5 * len(cond_order)), 6))

    sns.boxplot(
        data=df, x='Condition', y='Tau', hue='Region',
        order=cond_order, palette=PALETTE_REGION,
        showfliers=False,   # ← was True, outliers already shown by stripplot
        boxprops=dict(alpha=0.55), ax=ax,
    )
    sns.stripplot(
        data=df, x='Condition', y='Tau', hue='Region',
        order=cond_order, palette=PALETTE_REGION,
        dodge=True, size=5, jitter=True,
        edgecolor='white', linewidth=0.4, alpha=0.80, ax=ax,
    )

    ax.set_yscale('log')
    ax.set_xlabel("Condition", fontsize=12)
    ax.set_ylabel("Tau (s)  [log scale]", fontsize=12)
    ax.set_title(
        f"Uptake Time Constant — Intact Cells Only\n"
        f"(r² ≥ {r2_min}, tau ≤ {tau_max} s)",
        fontsize=12, fontweight='bold')

    # Clean up duplicate legend entries from stripplot
    handles, labels = ax.get_legend_handles_labels()
    n_regions = len(PALETTE_REGION)
    ax.legend(handles[:n_regions], labels[:n_regions],
              title='Region', frameon=True, fontsize=9)

    # Annotate n per condition × region
    for c_idx, cond in enumerate(cond_order):
        for r_idx, region in enumerate(PALETTE_REGION.keys()):
            sub = df[(df['Condition'] == cond) & (df['Region'] == region)]
            if len(sub) == 0:
                continue
            # Slight x-offset mirrors seaborn's dodge spacing (3 groups → ±0.27)
            dodge_offsets = {0: -0.27, 1: 0.0, 2: 0.27}
            x_pos = c_idx + dodge_offsets.get(r_idx, 0)
            y_pos = float(sub['Tau'].max()) * 1.25
            ax.text(x_pos, y_pos, f"n={len(sub)}",
                    ha='center', fontsize=7, color='#444444')

    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    _save(fig, output_dir / "Intact_F_Uptake_Tau.png")



# =============================================================================
# PLOT G – Per-cell power law fit (all conditions) + mechanical model 
#          fits (Control only: Kelvin-Voigt, Jeffreys, Burgers)
# =============================================================================

# ── Power law ────────────────────────────────────────────────────────────────
def _power_law(t, L0, A, alpha):
    """
    Empirical creep power law: L(t) = L0 + A * t^alpha
    L0    : length at t=0 (entry)
    A     : compliance prefactor (um)
    alpha : creep exponent (0=elastic, 1=viscous, 0<alpha<1=viscoelastic)
    """
    return L0 + A * np.power(np.maximum(t, 1e-9), alpha)

def _fit_power_law(t: np.ndarray, L: np.ndarray):
    """
    Fit power law to entry-aligned trace.
    Returns (L0, A, alpha, r2) or (nan, nan, nan, nan) on failure.
    """
    mask   = (t >= 0) & np.isfinite(L)
    t_fit  = t[mask]
    L_fit  = L[mask]
    if len(t_fit) < 6:
        return np.nan, np.nan, np.nan, np.nan

    L0_guess = float(L_fit[0])
    A_guess  = float(np.nanmax(L_fit) - L0_guess) if np.nanmax(L_fit) > L0_guess else 1.0
    p0       = [L0_guess, max(A_guess, 0.1), 0.5]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(
                _power_law, t_fit, L_fit,
                p0=p0,
                bounds=([0, 1e-6, 0.01], [200, 1e6, 2.0]),
                maxfev=20000,
            )
        L0, A, alpha = popt
        residuals = L_fit - _power_law(t_fit, L0, A, alpha)
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((L_fit - np.mean(L_fit))**2))
        r2     = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return float(L0), float(A), float(alpha), float(r2)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan

# ── Burgers model ─────────────────────────────────────────────────────────────
def _burgers(t, E1, eta1, E2, eta2):
    """
    Burgers model (Maxwell + Kelvin-Voigt in series):
    L(t) = (1/E1) + (t/eta1) + (1/E2)*(1 - exp(-t*E2/eta2))

    E1    : Maxwell spring (instantaneous elasticity)
    eta1  : Maxwell dashpot (long-term viscous flow)
    E2    : Kelvin-Voigt spring
    eta2  : Kelvin-Voigt dashpot (retarded elasticity timescale)
    """
    return (1.0/E1) + (t/eta1) + (1.0/E2)*(1.0 - np.exp(-t * E2 / eta2))

def _fit_burgers(t: np.ndarray, L: np.ndarray):
    """
    Fit Burgers model to entry-aligned trace (Control only).
    Returns (E1, eta1, E2, eta2, r2) or all-nan on failure.
    """
    mask   = (t >= 0) & np.isfinite(L)
    t_fit  = t[mask]
    L_fit  = L[mask]
    if len(t_fit) < 8:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    Lmax = max(float(np.nanmax(L_fit)), 1e-9)
    p0   = [1/Lmax, 1e3, 1/Lmax, 10.0]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(
                _burgers, t_fit, L_fit,
                p0=p0,
                bounds=([1e-12]*4, [1e9]*4),
                maxfev=30000,
            )
        E1, eta1, E2, eta2 = popt
        residuals = L_fit - _burgers(t_fit, *popt)
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((L_fit - np.mean(L_fit))**2))
        r2     = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return float(E1), float(eta1), float(E2), float(eta2), float(r2)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan

def _fit_best_model_control(t_fit: np.ndarray, L_fit: np.ndarray):
    """
    Fits KV, Jeffreys, and Burgers to Control data.
    Returns (best_model_name, params_dict, r2) selected by BIC.
    """
    results = {}
    Lmax = max(float(np.nanmax(L_fit)), 1e-9)

    # Kelvin-Voigt
    try:
        p, _ = curve_fit(_kv, t_fit, L_fit,
                         p0=[1/Lmax, 10.0],
                         bounds=([1e-12]*2, [1e9]*2), maxfev=30000)
        ss = float(np.sum((L_fit - _kv(t_fit, *p))**2))
        r2 = 1 - ss/float(np.sum((L_fit - np.mean(L_fit))**2))
        results['Kelvin-Voigt'] = {
            'params': {'E': p[0], 'eta': p[1]},
            'r2': r2, 'bic': _bic(len(t_fit), 2, ss)
        }
    except Exception:
        pass

    # Jeffreys
    try:
        p, _ = curve_fit(_jeffreys, t_fit, L_fit,
                         p0=[1/Lmax, 10.0, 1e4],
                         bounds=([1e-12]*3, [1e9]*3), maxfev=30000)
        ss = float(np.sum((L_fit - _jeffreys(t_fit, *p))**2))
        r2 = 1 - ss/float(np.sum((L_fit - np.mean(L_fit))**2))
        results['Jeffreys'] = {
            'params': {'E': p[0], 'eta1': p[1], 'eta2': p[2]},
            'r2': r2, 'bic': _bic(len(t_fit), 3, ss)
        }
    except Exception:
        pass

    # Burgers
    try:
        p, _ = curve_fit(_burgers, t_fit, L_fit,
                         p0=[1/Lmax, 1e3, 1/Lmax, 10.0],
                         bounds=([1e-12]*4, [1e9]*4), maxfev=30000)
        ss = float(np.sum((L_fit - _burgers(t_fit, *p))**2))
        r2 = 1 - ss/float(np.sum((L_fit - np.mean(L_fit))**2))
        results['Burgers'] = {
            'params': {'E1': p[0], 'eta1': p[1], 'E2': p[2], 'eta2': p[3]},
            'r2': r2, 'bic': _bic(len(t_fit), 4, ss)
        }
    except Exception:
        pass

    if not results:
        return None, {}, np.nan

    best = min(results, key=lambda k: results[k]['bic'])
    return best, results[best]['params'], results[best]['r2']


def plot_intact_protrusion_model_params(grouped_data, output_dir: Path,
                                        r2_min_power: float = 0.85,
                                        r2_min_control: float = 0.80):
    """
    Plot G: Per-cell model parameter distributions.

    ALL conditions:
      - Power law fit: L(t) = L0 + A*t^alpha
      - Boxplots of A and alpha comparing conditions

    CONTROL only:
      - Best mechanical model (KV / Jeffreys / Burgers) selected by BIC
      - Boxplots of mechanical parameters
      - Gives reference parameter ranges for comparison with 100us

    Saved as:
      Intact_G1_PowerLaw_Parameters.png
      Intact_G2_Control_MechanicalModel_Parameters.png
    """
    logger.info("Plot G: Per-cell power law + control mechanical model fits...")

    power_records   = []
    control_records = []

    for key in sorted(grouped_data.keys()):
        for trap in grouped_data[key]:
            if not _is_intact(trap):
                continue
            pd_d = trap.protrusion_data
            if 'Time_s' not in pd_d or 'Protrusion_Length_um' not in pd_d:
                continue

            t   = pd_d['Time_s'].copy().astype(float)
            raw = pd_d['Protrusion_Length_um'].copy().astype(float)
            valid = np.isfinite(t) & np.isfinite(raw)
            t, raw = t[valid], raw[valid]
            if len(t) < 6:
                continue

            # Entry detection + jump masking (same as Plot C)
            idx0 = _find_entry_idx(raw, smooth_size=3, threshold_um=1.0)
            t    = t[idx0:] - t[idx0]
            raw  = raw[idx0:]
            deltas = np.abs(np.diff(raw))
            if len(deltas) > 0:
                thresh = float(np.median(deltas)) + 3.0 * float(
                    np.percentile(deltas, 75) - np.percentile(deltas, 25))
                raw = raw.copy()
                raw[np.where(deltas > thresh)[0] + 1] = np.nan

            finite_mask = np.isfinite(raw)
            t_fit   = t[finite_mask]
            raw_fit = raw[finite_mask]
            if len(t_fit) < 6:
                continue

            cond    = _cond_label(trap.metadata)
            tag     = _cond_tag(trap.metadata)
            exp_id  = trap.metadata.experiment_id
            trap_id = trap.trap_id

            # ── Power law fit (ALL conditions) ────────────────────────────
            L0, A, alpha, r2_pl = _fit_power_law(t_fit, raw_fit)
            if np.isfinite(alpha) and r2_pl >= r2_min_power:
                power_records.append({
                    'Condition': cond,
                    'Experiment': exp_id,
                    'Trap_ID':   trap_id,
                    'L0':        L0,
                    'A':         A,
                    'alpha':     alpha,
                    'R2':        r2_pl,
                })
            else:
                logger.debug(f"  PL failed: {exp_id} T{trap_id} "
                             f"r2={r2_pl:.2f}")

            # ── Mechanical model fit (CONTROL only) ───────────────────────
            if tag == 'Control':
                best_model, params, r2_m = _fit_best_model_control(t_fit, raw_fit)
                if best_model is not None and r2_m >= r2_min_control:
                    control_records.append({
                        'Condition': cond,
                        'Experiment': exp_id,
                        'Trap_ID':   trap_id,
                        'Model':     best_model,
                        'R2':        r2_m,
                        # Store all possible params, NaN if not applicable
                        'E1':   params.get('E1',  params.get('E',   np.nan)),
                        'eta1': params.get('eta1', params.get('eta', np.nan)),
                        'E2':   params.get('E2',   np.nan),
                        'eta2': params.get('eta2', np.nan),
                    })

    # =========================================================================
    # G1 — Power law parameters (all conditions)
    # =========================================================================
    if not power_records:
        logger.warning("  No power law fits passed quality threshold.")
    else:
        df_pl = pd.DataFrame(power_records)
        cond_order = sorted(
            df_pl['Condition'].unique(),
            key=lambda c: (0 if ('Control' in c or '0V' in c) else 1, c)
        )
        cond_palette = {c: _pick_color(c) for c in cond_order}

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        for ax, (col, ylabel) in zip(axes, [
            ('alpha', 'α (0=elastic, 1=viscous)'),
            ('A',     'A (µm)'),
        ]):
            sns.boxplot(
                data=df_pl, x='Condition', y=col,
                order=cond_order, palette=cond_palette,
                showfliers=False, boxprops=dict(alpha=0.45), ax=ax,
            )
            sns.stripplot(
                data=df_pl, x='Condition', y=col,
                order=cond_order, palette=cond_palette,
                size=6, jitter=True,
                edgecolor='white', linewidth=0.4, alpha=0.85, ax=ax,
            )

            # n labels + outlier annotations
            for c_idx, cond in enumerate(cond_order):
                sub = df_pl[df_pl['Condition'] == cond]
                vals = sub[col]
                if len(vals) == 0:
                    continue
                ax.text(c_idx, float(vals.max()) * 1.15,
                        f"n={len(vals)}",
                        ha='center', fontsize=8, color='#333333')

                q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
                iqr    = q3 - q1
                for o_idx, (_, row) in enumerate(sub[
                    (sub[col] < q1 - 1.5*iqr) | (sub[col] > q3 + 1.5*iqr)
                ].iterrows()):
                    ax.annotate(
                        f"{row['Experiment']}\nT{int(row['Trap_ID'])}",
                        xy=(c_idx, row[col]),
                        xytext=(14, o_idx * 16),
                        textcoords='offset points',
                        fontsize=6, color='#cc0000', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='#cc0000', lw=0.7),
                        va='center',
                    )

            ax.set_xlabel("Condition", fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_title(ylabel.split('\n')[0], fontsize=11, fontweight='bold')
            plt.setp(ax.get_xticklabels(), rotation=25, ha='right')

        # Reference line at alpha=1 (pure viscous) and alpha=0.5 (typical cell)
        axes[0].axhline(1.0, color='grey', ls=':', lw=1.0, alpha=0.6,
                        label='α=1 (viscous)')
        axes[0].axhline(0.5, color='grey', ls='--', lw=1.0, alpha=0.6,
                        label='α=0.5 (reference)')
        axes[0].legend(fontsize=7, frameon=True)

        fig.suptitle(
            f"Power Law: L(t) = L0 + Atᵅ\n"
            f"Intact cells only  |  r² ≥ {r2_min_power}",
            fontsize=13, fontweight='bold')
        plt.tight_layout()
        _save(fig, output_dir / "Intact_G1_PowerLaw_Parameters.png")

    # =========================================================================
    # G2 — Mechanical model parameters (Control only)
    # =========================================================================
    if not control_records:
        logger.warning("  No control mechanical model fits passed quality threshold.")
    else:
        df_ctrl = pd.DataFrame(control_records)
        ctrl_color = PALETTE_COND.get('Control', '#1f77b4')

        # Log model selection
        counts = df_ctrl['Model'].value_counts()
        logger.info(f"  Control model selection: {dict(counts)} "
                    f"(n={len(df_ctrl)} cells)")

        fig, axes = plt.subplots(1, 4, figsize=(18, 6))

        param_panels = [
            ('E1',   'E1 — Instantaneous\nelasticity (Pa⁻¹)',  True),
            ('eta1', 'eta1 — Short-term\nviscosity (Pa·s⁻¹)', True),
            ('E2',   'E2 — Retarded\nelasticity (Pa⁻¹)\n[Burgers/KV only]', True),
            ('eta2', 'eta2 — Long-term\nviscous flow (Pa·s⁻¹)\n[Burgers/Jeffreys]', True),
        ]

        for ax, (col, ylabel, use_log) in zip(axes, param_panels):
            plot_df = df_ctrl[np.isfinite(df_ctrl[col])].copy()
            if plot_df.empty:
                ax.text(0.5, 0.5, 'No data\n(model not selected)',
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=10, color='#888888')
                ax.set_title(ylabel.split('\n')[0], fontsize=10)
                continue

            sns.boxplot(
                data=plot_df, x='Model', y=col,
                palette='Blues',
                showfliers=False, boxprops=dict(alpha=0.5), ax=ax,
            )
            sns.stripplot(
                data=plot_df, x='Model', y=col,
                palette='Blues',
                size=6, jitter=True,
                edgecolor='white', linewidth=0.4, alpha=0.85, ax=ax,
            )

            if use_log:
                ax.set_yscale('log')

            for m_idx, model in enumerate(plot_df['Model'].unique()):
                sub = plot_df[plot_df['Model'] == model][col]
                ax.text(m_idx, float(sub.max()) * 1.3,
                        f"n={len(sub)}",
                        ha='center', fontsize=8, color='#333333')

                # Annotate outliers
                q1, q3 = float(sub.quantile(0.25)), float(sub.quantile(0.75))
                iqr    = q3 - q1
                for o_idx, (_, row) in enumerate(plot_df[
                    (plot_df['Model'] == model) &
                    ((plot_df[col] < q1 - 1.5*iqr) | (plot_df[col] > q3 + 1.5*iqr))
                ].iterrows()):
                    ax.annotate(
                        f"{row['Experiment']}\nT{int(row['Trap_ID'])}",
                        xy=(m_idx, row[col]),
                        xytext=(14, o_idx * 16),
                        textcoords='offset points',
                        fontsize=6, color='#cc0000', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='#cc0000', lw=0.7),
                        va='center',
                    )

            ax.set_xlabel("Model", fontsize=10)
            ax.set_ylabel(ylabel.replace('\n', ' '), fontsize=10)
            ax.set_title(ylabel.split('\n')[0], fontsize=10, fontweight='bold')
            plt.setp(ax.get_xticklabels(), rotation=20, ha='right')

        fig.suptitle(
            f"Control — Mechanical Model Parameters\n"
            f"KV / Jeffreys / Burgers  |  BIC selection  |  r² ≥ {r2_min_control}",
            fontsize=13, fontweight='bold')
        plt.tight_layout()
        _save(fig, output_dir / "Intact_G2_Control_MechanicalModel_Parameters.png")



# =============================================================================
# RUNNER
# =============================================================================

def run_intact_plots(grouped_data, output_dir: Path):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    # List of plotting functions and their labels
    # Added the new ensemble plot function
    plotting_functions = [
        (plot_intact_correlation_length_vs_uptake, "A - Correlation"),
        (plot_intact_recoil_fits_multipanel, "B - Recoil fits (multipanel)"), # Renamed for clarity
        (plot_intact_recoil_fits_ensemble, "B_Ensemble - Recoil fits (ensemble)"), # New plot
        (plot_intact_protrusion_normalized, "C - Normalised protrusion"),
        (plot_intact_protrusion_delta, "D - Delta-L at 8.5 s"),
        (plot_intact_protrusion_normalized_with_pulse_shade,
        "E - Normalised protrusion with pulse shading"),
        (plot_intact_uptake_tau, "F - Uptake time constant"),
        (plot_intact_protrusion_model_params, "G - Per-cell power law + control models"),

    ]
    
    for fn, label in plotting_functions:
        try:
            fn(grouped_data, out)
        except Exception as exc:
            logger.error(f"Plot {label} failed: {exc}", exc_info=True)
            
    logger.info("=== Intact-only plots complete ===")

