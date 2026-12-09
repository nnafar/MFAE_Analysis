"""
mfae/bulk/plots/actin_by_fate.py
=================================

Companion module to `mfae/bulk/plots/figures.py`. Adds fate-split (`intact`
vs `ruptured_post`) variants of the two pooled actin figures produced by
the main plotting module:

* `Thesis_EP_Actin_PrePost_Paired.pdf`
    -> `Thesis_EP_Actin_PrePost_Paired_ByFate.pdf`
* `Thesis_EP_Actin_Around_Pulse_{dur}.pdf`
    -> `Thesis_EP_Actin_Around_Pulse_{dur}_ByFate.pdf`

The original functions in `mfae/bulk/plots/figures.py` are left untouched, so
the pooled figures are still generated for the supplement and any
downstream references to those filenames continue to resolve. The
by-fate figures are intended for the main-text `sec:ep_actin_around_pulse`
subsection of Chapter 3.

Both plotters share the pulse-frame indexing caveat noted in
`mfae/bulk/plots/figures.py`: the exact pre-vs-post pairing may shift by one
frame once the 0-based / 1-based offset in the pipeline is fixed. The
direction of every paired shift and every between-fate contrast is
stable to that correction. The corresponding LaTeX draft carries a
red-text flag at the point of use rather than in the plotters.

Register the two functions by calling `register_by_fate_actin_plots(...)`
next to the existing `_try` block in
`thesis_plotting.plot_thesis_uptake_actin_figures` (or wherever the
paired- and around-pulse plotters are dispatched from).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import interp1d

# Grammar helpers, palette, save-plot wrapper, and the shared p-value
# helper come from the same modules the main plotter imports from, so
# the two files stay in lockstep on style.
from mfae.bulk import utils, parts
from mfae.bulk.plots import common as bp

logger = logging.getLogger(__name__)


# =============================================================================
# Constants defined locally rather than imported from `thesis_plotting`.
#
# The main plotting module imports `register_by_fate_actin_plots` from
# this file so it can wire the by-fate plotters into its dispatcher; if
# this file imported names back the other way we would get a circular
# import at module load. Values below are duplicated verbatim from
# `mfae/bulk/plots/figures.py` (see the definitions of `_TREATMENT_ORDER`,
# `_EP_PULSE_ORDER`, and `_duration_sort_key` in that module) and must
# be kept in sync with the main module by hand.
# =============================================================================
_TREATMENT_ORDER = utils.TREATMENT_ORDER   # this run's treatments, WT first (utils.set_treatments)

_EP_PULSE_ORDER = utils.DURATION_ORDER   # kept for old callers; plots use the durations present


def _arm(voltage, duration_label, pressure=None) -> str:
    """Pulse condition '50V_1ms' (or the bare duration when the voltage is unknown)."""
    if utils._num(voltage) is None:
        return str(duration_label)
    return utils.condition_key(voltage, duration_label, pressure)


def _arm_sort_key(key: str):
    """Weakest first: shortest pulse, then lowest voltage, then lowest pressure."""
    if utils.is_condition_key(key):
        return utils._condition_sort_key(key)
    return (_duration_sort_key(key), 0.0, 0.0)


def _arm_label(key: str) -> str:
    """'50V_1ms' -> '50 V, 1 ms'."""
    m = re.fullmatch(r"([\d.]+)V_([\d.]+)\s*(us|µs|ms|s)(?:_([\d.]+)Pa)?", str(key))
    if not m:
        return str(key)
    unit = 'µs' if m.group(3) in ('us', 'µs') else m.group(3)
    return f"{m.group(1)} V, {m.group(2)} {unit}" + (f", {m.group(4)} Pa" if m.group(4) else "")


def _duration_sort_key(label: str) -> float:
    """Sort duration labels so 100us < 5ms < 10ms < 100ms etc."""
    label = str(label).strip().lower()
    for unit, factor in (('us', 1e-3), ('ms', 1.0), ('s', 1e3)):
        if label.endswith(unit):
            try:
                return float(label[:-len(unit)]) * factor
            except ValueError:
                return float('inf')
    return float('inf')


# =============================================================================
# Fate ordering. Intact first so the leftmost columns in each subplot show
# the reference cohort and ruptured columns sit to their right.
# =============================================================================
_FATE_ORDER: Tuple[str, str] = ('intact', 'ruptured_post')
# Pseudo fate / duration of the aspiration-only control block.
_ASP_FATE = 'aspiration'
_ASP_DUR = 'Aspiration only'
_FATE_TICK_LABEL: Dict[str, str] = {
    'intact':        'intact',
    'ruptured_post': 'ruptured',
}


# =============================================================================
# Paired pre/post actin, split by fate
# =============================================================================
def plot_thesis_actin_prepulse_vs_postpulse_paired_by_fate(
    mechanics_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Paired pre/post actin boxplot with within-cell lines, split by fate.

    Layout: 2 panels (rows) — top = Body region, bottom = Protrusion —
    each holding every (treatment, fate, duration) combination side by
    side. For a WT-only EP cohort with both fates present, each panel
    reads left-to-right as:

        [WT intact  100 µs pre / post]
        [WT intact   5 ms   pre / post]
        [WT ruptured 100 µs pre / post]
        [WT ruptured  5 ms  pre / post]

    with narrow gaps between (duration) blocks and a wider gap between
    fate blocks. If both WT and CytD are present, the whole sequence is
    repeated for CytD after a bigger gap. Each cell contributes two dots
    (pre, post) joined by a thin grey line so the within-cell direction
    is visible.

    Statistics annotated:
      * Wilcoxon signed-rank p-value on the within-cell (pre, post) pair,
        printed above each duration block.
      * Mann-Whitney U p-value on the post-pulse values between fate
        cohorts of the same (treatment, duration), printed as a bracket
        between the two post columns of a matched duration.

    Only cells with `Condition_Type == 'EP'` and `Fate_Status` in
    (`intact`, `ruptured_post`) are used, matching the filter of the
    pooled variant in `mfae/bulk/plots/figures.py`.

    Output filename: `Thesis_EP_Actin_PrePost_Paired_ByFate.pdf`.
    """
    if mechanics_df is None or mechanics_df.empty:
        logger.warning(
            "Paired actin (by fate) plot skipped: empty mechanics_df.")
        return

    df = mechanics_df.copy()
    df = df.loc[
        (df['Condition_Type'] == 'EP')
        & df['Fate_Status'].isin(list(_FATE_ORDER))
    ]
    if df.empty:
        logger.warning(
            "Paired actin (by fate) plot skipped: no EP cells pass filter.")
        return

    # Windows compared. With the window columns (mechanics.attach_actin_
    # pulse_windows): mean actin over equal windows of W s just before and
    # just after the pulse, every cell covering both in full. Without them
    # (older tables): the mean over the whole recording before the pulse vs
    # the whole recording after it.
    use_windows = all(f'Actin_{r}_{w}Window_F0Norm' in mechanics_df.columns
                      for r in ('Body', 'Prot') for w in ('Before', 'After'))
    window_s = None
    if use_windows:
        ws = pd.to_numeric(mechanics_df.get('Actin_Window_s'), errors='coerce').dropna()
        window_s = float(ws.iloc[0]) if len(ws) else None
        use_windows = window_s is not None
    if use_windows:
        for region in ('Body', 'Prot'):
            df[f'Actin_{region}_PrePulse_F0Norm'] = df[f'Actin_{region}_BeforeWindow_F0Norm']
            df[f'Actin_{region}_PostPulse_F0Norm'] = df[f'Actin_{region}_AfterWindow_F0Norm']

    # Aspiration-only control: the same cells' actin before and after the
    # typical pulse time, shown first.
    asp = mechanics_df.loc[mechanics_df['Condition_Type'] == 'ASP'].copy()
    for region in ('Body', 'Prot'):
        pairs = ((('PrePulse', 'BeforeWindow'), ('PostPulse', 'AfterWindow')) if use_windows
                 else (('PrePulse', 'ControlBefore'), ('PostPulse', 'ControlAfter')))
        for a, b in pairs:
            src = f'Actin_{region}_{b}_F0Norm'
            asp[f'Actin_{region}_{a}_F0Norm'] = asp[src] if src in asp.columns else np.nan
    asp['Fate_Status'] = _ASP_FATE
    asp['Duration_label'] = _ASP_DUR
    asp = asp.dropna(subset=['Actin_Body_PostPulse_F0Norm', 'Actin_Prot_PostPulse_F0Norm'], how='all')
    if not asp.empty:
        df = pd.concat([asp, df], ignore_index=True)
    # One block per pulse condition (voltage, length, and pressure when there
    # are several), so 50, 100 and 150 V at 1 ms stay apart.
    # the aspiration-only control: one block per pressure when the run uses several
    df['Arm'] = [utils.asp_key(p) if f == _ASP_FATE else _arm(v, d, p) for f, v, d, p in
                 zip(df['Fate_Status'], df.get('Voltage_V', pd.Series(np.nan, index=df.index)),
                     df['Duration_label'], df.get('Pressure_Pa', pd.Series(np.nan, index=df.index)))]

    durations_present = sorted(
        (d for d in df['Arm'].dropna().astype(str).unique() if not utils.is_asp_key(d)),
        key=_arm_sort_key)
    if not durations_present:
        logger.warning(
            "Paired actin (by fate) plot skipped: no pulse durations in EP cohort.")
        return

    def _blocks(treatment):
        """(fate, duration) blocks of one treatment: control first, then fate x pulse."""
        out = []
        here = df.loc[(df['Treatment'] == treatment) & (df['Fate_Status'] == _ASP_FATE), 'Arm']
        out += [(_ASP_FATE, a) for a in sorted(set(here.astype(str)), key=utils.asp_rank)]
        out += [(f, d) for f in _FATE_ORDER for d in durations_present]
        return out

    treatments_present = [
        t for t in _TREATMENT_ORDER if (df['Treatment'] == t).any()
    ]
    if not treatments_present:
        logger.warning(
            "Paired actin (by fate) plot skipped: no known treatments "
            "in EP cohort.")
        return

    # -------------------------------------------------------------------
    # Column geometry: single row per region. Loop order is
    #   treatment -> fate -> duration
    # so all durations of the same (treatment, fate) sit next to each
    # other. Gaps: 0.6 between durations within a fate block, 1.6 between
    # fates within a treatment, 2.4 between treatments.
    # -------------------------------------------------------------------
    positions: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    xticks: list = []
    xticklabels: list = []
    block_labels: list = []      # (centre, label) written once under each pre/post pair
    cursor = 0.0
    for treatment in treatments_present:
        last_fate = None
        for fate, dur in _blocks(treatment):
            if last_fate is not None and fate != last_fate:
                cursor += 1.6  # extra gap between fates within a treatment
            last_fate = fate
            p_pre, p_post = cursor, cursor + 1.0
            positions[(treatment, fate, dur)] = (p_pre, p_post)
            xticks.extend([p_pre, p_post])
            # Compact two-line label so ticks don't collide.
            if fate == _ASP_FATE:
                block_labels.append((cursor + 0.5, utils.asp_label(dur).replace(', ', '\n', 1)))
                xticklabels.extend(["before", "after"])
            else:
                # '50 V, 1 ms' on one line, the pressure (if any) and fate below
                parts = _arm_label(dur).split(', ')
                head = ', '.join(parts[:2])
                block_labels.append((cursor + 0.5, '\n'.join([head] + parts[2:] + [_FATE_TICK_LABEL[fate]])))
                xticklabels.extend(["before", "after"])
            cursor += 2.6  # duration-block width
        cursor += 1.6 + 2.4  # extra gap between treatments

    # Figure size scales with the number of columns.
    n_cols = len(xticks)
    fig_w = max(9.0, 0.8 * n_cols + 2.0)
    fig, axes = plt.subplots(
        2, 1, figsize=(fig_w, 7.6), squeeze=False, sharex=True,
    )

    for row_idx, region in enumerate(('Body', 'Prot')):
        ax = axes[row_idx, 0]

        pre_col  = f'Actin_{region}_PrePulse_F0Norm'
        post_col = f'Actin_{region}_PostPulse_F0Norm'
        if pre_col not in df.columns or post_col not in df.columns:
            ax.set_visible(False)
            continue

        # Cache post-pulse values per (treatment, dur, fate) for the
        # between-fate Mann-Whitney annotation after all boxes are drawn.
        post_by_group: Dict[Tuple[str, str, str], np.ndarray] = {}

        for treatment in treatments_present:
            for fate, dur in _blocks(treatment):
                if True:
                    pts = df.loc[
                        (df['Arm'] == dur)
                        & (df['Treatment'] == treatment)
                        & (df['Fate_Status'] == fate),
                        [pre_col, post_col],
                    ].dropna(subset=[pre_col, post_col])
                    if pts.empty:
                        continue
                    x_pre, x_post = positions[(treatment, fate, dur)]

                    # Grammar routing: colour follows (treatment, dur);
                    # fate encoded via linestyle / marker fill.
                    proto = dur   # an aspiration-only block's dur is its asp key
                    lkw = utils.get_line_kwargs(
                        treatment, proto,
                        fate='intact' if fate == _ASP_FATE else fate,
                        size=utils.SYMBOL_SIZE,
                    )
                    colour = lkw['color']
                    linestyle = lkw['linestyle']
                    # Pulse durations share a colour family; the marker
                    # tells them apart without colour.
                    marker = utils.protocol_marker(proto)

                    pre_vals  = pts[pre_col].to_numpy()
                    post_vals = pts[post_col].to_numpy()
                    post_by_group[(treatment, dur, fate)] = post_vals

                    # Within-cell connectors.
                    for pv, qv in zip(pre_vals, post_vals):
                        ax.plot(
                            [x_pre, x_post], [pv, qv],
                            color='0.75', lw=0.5, alpha=0.7, zorder=1,
                        )

                    # Fate-aware boxplot styling.
                    ax.boxplot(
                        [pre_vals, post_vals],
                        positions=[x_pre, x_post], widths=0.55,
                        patch_artist=True,
                        boxprops=dict(
                            facecolor='lightgray', alpha=0.4,
                            edgecolor=colour, linestyle=linestyle,
                        ),
                        medianprops=dict(
                            color=colour, lw=1.4, linestyle=linestyle,
                        ),
                        whiskerprops=dict(color=colour),
                        capprops=dict(color=colour),
                        showfliers=False,
                    )

                    # Individual points, ruptured -> open markers.
                    face = 'none' if fate == 'ruptured_post' else colour
                    edge = colour
                    lw_pt = 0.6 if fate == 'ruptured_post' else 0.4
                    rng = np.random.default_rng(
                        42 + row_idx * 100
                        + hash((treatment, fate, dur)) % 1000
                    )
                    for x_, vals in ((x_pre, pre_vals),
                                      (x_post, post_vals)):
                        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
                        ax.scatter(
                            np.full(len(vals), x_) + jitter, vals,
                            s=utils.SYMBOL_AREA, marker=marker,
                            facecolors=face, edgecolors=edge,
                            linewidths=lw_pt, alpha=0.85, zorder=3,
                        )

                    # Within-cell Wilcoxon.
                    if len(pre_vals) >= 5:
                        try:
                            _, p_val = stats.wilcoxon(pre_vals, post_vals)
                            med_delta = float(
                                np.median(post_vals - pre_vals))
                            logger.info(
                                f"  [PairedActin Wilcoxon] region={region} "
                                f"treatment={treatment} fate={fate} "
                                f"dur={dur}: n={len(pre_vals)} "
                                f"med_delta={med_delta:+.4g} p={p_val:.4g}"
                            )
                            p_str = (
                                f"W p={p_val:.3f}" if p_val >= 0.001
                                else "W p<0.001"
                            )
                            y_top = float(np.nanmax(np.concatenate(
                                [pre_vals, post_vals])))
                            ax.text(
                                (x_pre + x_post) / 2, y_top * 1.02,
                                p_str, ha='center', va='bottom',
                                fontsize=6.5, color=colour,
                            )
                        except ValueError:
                            pass

        # Between-fate Mann-Whitney on post-pulse values, one per
        # (treatment, duration). Bracket spans the two post columns of
        # the matched duration.
        for treatment in treatments_present:
            for dur in durations_present:
                intact_post = post_by_group.get(
                    (treatment, dur, 'intact'), np.array([]))
                rup_post = post_by_group.get(
                    (treatment, dur, 'ruptured_post'), np.array([]))
                if len(intact_post) < 3 or len(rup_post) < 3:
                    continue
                try:
                    _, p_mw = stats.mannwhitneyu(
                        intact_post, rup_post, alternative='two-sided')
                    A = intact_post[:, None]
                    B = rup_post[None, :]
                    delta = (
                        (A > B).sum() - (A < B).sum()
                    ) / (len(intact_post) * len(rup_post))
                    logger.info(
                        f"  [PairedActin MW post] region={region} "
                        f"treatment={treatment} dur={dur}: "
                        f"n=({len(intact_post)},{len(rup_post)}) "
                        f"delta={delta:+.3f} p={p_mw:.4g}"
                    )
                    p_str = (
                        f"MW p={p_mw:.3g}" if p_mw >= 0.001
                        else "MW p<0.001"
                    )
                    _, x_intact_post = positions[
                        (treatment, 'intact', dur)]
                    _, x_rup_post = positions[
                        (treatment, 'ruptured_post', dur)]
                    y_all = np.concatenate([intact_post, rup_post])
                    y_top = float(np.nanmax(y_all)) * 1.14
                    ax.plot(
                        [x_intact_post, x_rup_post],
                        [y_top, y_top],
                        color='0.35', lw=0.7,
                    )
                    ax.text(
                        (x_intact_post + x_rup_post) / 2,
                        y_top * 1.01,
                        p_str, ha='center', va='bottom',
                        fontsize=7.0, color='0.15',
                    )
                except ValueError:
                    pass

        ax.axhline(1.0, color='0.6', lw=0.6, ls='--', zorder=0)
        ax.set_ylabel(f"{region}\n" r"Actin $I/F_0$")
        ax.set_title(f"{region} region", fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Shared x-axis: apply ticks / labels once to the bottom panel.
    bottom_ax = axes[1, 0]
    bottom_ax.set_xticks(xticks)
    bottom_ax.set_xticklabels(xticklabels, fontsize=7.0)
    for centre, text in block_labels:
        bottom_ax.annotate(text, xy=(centre, 0), xycoords=('data', 'axes fraction'),
                           xytext=(0, -18), textcoords='offset points',
                           ha='center', va='top', fontsize=7.0)
    if xticks:
        bottom_ax.set_xlim(min(xticks) - 0.7, max(xticks) + 0.7)

    if use_windows:
        what = (f"mean actin over {window_s:.0f} s just before vs {window_s:.0f} s just after the pulse "
                "(aspiration only: around the typical pulse time); every cell covers both windows")
    else:
        what = ("mean actin over the whole recording before the pulse vs the whole recording "
                "after it (no common window in this table)")
    fig.suptitle(f"Actin before vs after the pulse: {what}", fontsize=8.5)
    plt.tight_layout()
    utils.save_plot_pdf(
        output_dir / "Thesis_EP_Actin_PrePost_Paired_ByFate.pdf"
    )
    plt.close()
    logger.info(
        "Paired pre/post actin boxplot (by fate) written "
        "(pulse-frame bug caveat applies)."
    )


# =============================================================================
# Time-resolved actin around the pulse, split by fate
# =============================================================================
def plot_thesis_actin_asp_baselines(
    grouped_data: Dict,
    output_dir: Path,
    title_fontsize: float = 13,
    label_fontsize: float = 13,
    legend_fontsize: float = 13,
) -> None:
    """
    Extracts ASP baseline data (WT and CytD) and saves a dedicated 
    standalone PDF plot with treatment-specific colors: 'Thesis_ASP_Actin_Baselines.pdf'.
    """
    asp_baselines: Dict[Tuple[str, str], list] = {}

    for gk, traps in grouped_data.items():
        if not traps:
            continue
        cond_type = traps[0].metadata.condition_type

        # Process ASP baseline conditions only
        if cond_type != 'ASP':
            continue

        for trap in traps:
            treatment = trap.metadata.treatment
            if treatment not in _TREATMENT_ORDER:
                continue

            ad = getattr(trap, 'actin_data', {}) or {}
            for region in ('Body', 'Prot'):
                mean_key = f'Actin_{region}_Mean'
                f0_key = f'F0_{region}'
                if mean_key not in ad or f0_key not in ad:
                    continue

                intensity = np.asarray(ad[mean_key], dtype=float)
                f0_arr = np.asarray(ad[f0_key], dtype=float)
                f0_scalar = next(
                    (float(v) for v in f0_arr if np.isfinite(v) and v > 0),
                    None,
                )
                if f0_scalar is None:
                    continue

                valid = np.isfinite(intensity) & (intensity > 0)
                if valid.sum() >= 5:
                    asp_baselines.setdefault((treatment, region), []).append(
                        intensity[valid] / f0_scalar
                    )

    if not asp_baselines:
        logger.warning("ASP baseline plot skipped: no valid ASP data found.")
        return

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 5.6), sharex=True, squeeze=False)

    for row_idx, region in enumerate(('Body', 'Prot')):
        ax = axes[row_idx, 0]
        ax.axhline(1.0, color='0.7', lw=0.6, ls=':', zorder=0)

        for treatment in _TREATMENT_ORDER:
            asp_list = asp_baselines.get((treatment, region), [])
            if not asp_list:
                continue

            all_asp = np.concatenate(asp_list)
            mu_asp = float(np.nanmean(all_asp))
            sd_asp = float(np.nanstd(all_asp))
            n_asp = len(asp_list)

            # FIX: Call get_line_kwargs with a placeholder duration so it retrieves
            # the exact treatment color map used across your thesis figures
            lkw = utils.get_line_kwargs(treatment, "0s", size=5)
            color_asp = lkw.get('color', 'gray')

            label_asp = f"{treatment} ASP baseline (n={n_asp})"

            ax.axhline(
                mu_asp, color=color_asp, ls=':', lw=1.2,
                label=label_asp, zorder=2,
            )
            ax.axhspan(
                mu_asp - sd_asp, mu_asp + sd_asp,
                color=color_asp, alpha=0.08, linewidth=0, zorder=1,
            )

        if row_idx == 0:
            ax.set_ylabel(r"Body $I(t)/F_0$", fontsize=label_fontsize)
        else:
            ax.set_xlabel("Time (s)", fontsize=label_fontsize)
            ax.set_ylabel(r"Protrusion $I(t)/F_0$", fontsize=label_fontsize)

        ax.tick_params(axis='both', labelsize=label_fontsize * 0.9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle("ASP Baseline Traces", fontsize=title_fontsize, y=0.98)
    axes[0, 0].legend(frameon=False, fontsize=legend_fontsize, loc='best')
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    utils.save_plot_pdf(output_dir / "Thesis_ASP_Actin_Baselines.pdf")
    plt.close()
    logger.info("ASP baseline plot written to Thesis_ASP_Actin_Baselines.pdf")

def plot_thesis_actin_around_pulse_trace_by_fate(
    grouped_data: Dict,
    mechanics_df: pd.DataFrame,
    output_dir: Path,
    output_dir_map: Optional[Dict[str, Path]] = None,
    window_pre_s: float = 15.0,
    window_post_s: float = 15.0,
    title_fontsize: float =  18,
    label_fontsize: float =  18,
    legend_fontsize: float = 18,
) -> None:
    """
    Time-resolved mean F0-normalised actin fluorescence aligned to the
    pulse frame, one figure per pulse duration, with intact and
    ruptured_post overlaid as separate traces per treatment.

    Automatically extracts ASP baseline controls and writes a separate PDF
    ('Thesis_ASP_Actin_Baselines.pdf') alongside the main duration plots.
    """
    # -----------------------------------------------------------------
    # 1. Generate standalone ASP Baseline PDF
    # -----------------------------------------------------------------
    # The aspiration-only control is drawn in every around-pulse figure, so
    # the separate baseline trace (Thesis_ASP_Actin_Baselines.pdf, which also
    # took the name of the F0 SuperPlot) is only made with --extras.
    try:
        if not parts.SKIP_EXTRAS:
            plot_thesis_actin_asp_baselines(
                grouped_data=grouped_data,
                output_dir=output_dir,
                title_fontsize=title_fontsize,
                label_fontsize=label_fontsize,
                legend_fontsize=legend_fontsize,
            )
    except Exception as e:
        logger.error(f"Failed to generate ASP baseline plot: {e}")

    # -----------------------------------------------------------------
    # 2. Main EP By-Fate Traces Execution
    # -----------------------------------------------------------------
    if mechanics_df is None or mechanics_df.empty:
        logger.warning(
            "Actin-around-pulse (by fate) plot skipped: empty mechanics_df."
        )
        return

    df = mechanics_df.copy()
    df_ep = df.loc[
        (df['Condition_Type'] == 'EP')
        & df['Fate_Status'].isin(list(_FATE_ORDER))
    ]
    fate_map: Dict[Tuple[str, int], str] = {
        (row.Experiment_Folder, int(row.Trap_ID)): row.Fate_Status
        for row in df_ep.itertuples(index=False)
    }
    if not fate_map:
        logger.warning(
            "Actin-around-pulse (by fate) plot skipped: no EP cells accepted."
        )
        return

    traces: Dict[Tuple[str, str, str, str], list] = {}
    durations_seen: set = set()
    from mfae.bulk import mechanics as bm
    control_times: Dict[str, Optional[float]] = {}

    def control_t(meta):
        """Typical pulse time at this aspiration-only cell's pressure."""
        k = utils.asp_key(getattr(meta, 'pressure', None))
        if k not in control_times:
            control_times[k] = bm.typical_pulse_time(grouped_data, getattr(meta, 'pressure', None))
        return control_times[k]

    for gk, traps in grouped_data.items():
        if not traps:
            continue
        cond_type = traps[0].metadata.condition_type

        if cond_type not in ('EP', 'ASP'):
            continue

        for trap in traps:
            meta = trap.metadata
            key = (meta.full_path.name, trap.trap_id)
            if cond_type == 'ASP':
                # Aspiration-only control, drawn in every pulse panel at
                # its pressure (all of them when the controls are not split).
                fate, duration = _ASP_FATE, utils.asp_key(getattr(meta, 'pressure', None))
            else:
                fate = fate_map.get(key)
                duration = _arm(meta.voltage, meta.duration_label, meta.pressure)
            if fate is None:
                continue
            treatment = meta.treatment
            if treatment not in _TREATMENT_ORDER:
                continue
            if cond_type == 'EP':
                durations_seen.add(duration)

            ad = getattr(trap, 'actin_data', {}) or {}
            if 'Time_s' not in ad:
                continue
            t_raw = np.asarray(ad['Time_s'], dtype=float)
            if len(t_raw) == 0:
                continue
            # By absolute time: the actin CSV starts at cell entry.
            ct = control_t(meta) if cond_type == 'ASP' else None
            if cond_type == 'ASP' and not ct and bm.pulse_time(trap) is None:
                continue
            if cond_type != 'ASP' and bm.pulse_time(trap) is None \
                    and not (0 < meta.pulse_frame < len(t_raw)):
                continue
            t_pulse_zero = bm.align_to_pulse(trap, t_raw, ct)
            if t_pulse_zero is None:
                continue

            for region in ('Body', 'Prot'):
                mean_key = f'Actin_{region}_Mean'
                f0_key = f'F0_{region}'
                if mean_key not in ad or f0_key not in ad:
                    continue
                intensity = np.asarray(ad[mean_key], dtype=float)
                f0_arr = np.asarray(ad[f0_key], dtype=float)
                f0_scalar = next(
                    (float(v) for v in f0_arr if np.isfinite(v) and v > 0),
                    None,
                )
                if f0_scalar is None:
                    continue
                valid = (
                    np.isfinite(t_pulse_zero)
                    & np.isfinite(intensity)
                    & (intensity > 0)
                    & (t_pulse_zero >= -window_pre_s)
                    & (t_pulse_zero <= window_post_s)
                )
                if valid.sum() < 5:
                    continue
                traces.setdefault(
                    (treatment, fate, duration, region), []
                ).append(
                    (t_pulse_zero[valid], intensity[valid] / f0_scalar)
                )

    durations = sorted(durations_seen, key=_arm_sort_key)
    if not durations:
        logger.warning(
            "Actin-around-pulse (by fate) plot skipped: no valid EP durations."
        )
        return

    common_t = np.linspace(-window_pre_s, window_post_s, 90)

    def _agg(trs: list) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
        if not trs:
            return None, None, 0
        stack = []
        for t, y in trs:
            f = interp1d(
                t, y, bounds_error=False, fill_value=np.nan, assume_sorted=True,
            )
            stack.append(f(common_t))
        if not stack:
            return None, None, 0
        arr = np.vstack(stack)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            m, band = utils.median_iqr(arr)   # median and IQR band
            return m, band, len(trs)

    for dur in durations:
        fig, axes = plt.subplots(
            2, 1, figsize=(6.0, 5.6), sharex=True, squeeze=False,
        )
        any_data_this_dur = False

        for row_idx, region in enumerate(('Body', 'Prot')):
            ax = axes[row_idx, 0]
            ax.axvline(
                0.0, color=utils.MFA_COLORS.get('pulse', 'gray'),
                lw=1.0, ls='--', zorder=1,
            )
            ax.axhline(1.0, color='0.7', lw=0.6, ls=':', zorder=0)

            for treatment in _TREATMENT_ORDER:
                for fate in (_ASP_FATE,) + tuple(_FATE_ORDER):
                    d_key = utils.control_key(dur) if fate == _ASP_FATE else dur
                    mu, sd, n = _agg(
                        traces.get((treatment, fate, d_key, region), [])
                    )
                    if mu is None:
                        continue
                    if fate == _ASP_FATE:
                        lkw = utils.get_line_kwargs(
                            treatment, 'ASP', size=utils.SYMBOL_SIZE)
                        lkw['color'] = '0.45'
                        lkw['markerfacecolor'] = '0.45'
                        label = f"{treatment} aspiration only{utils.asp_pressure_text(utils.asp_pressure(d_key))} (n={n})"
                    else:
                        any_data_this_dur = True
                        lkw = utils.get_line_kwargs(
                            treatment, dur, fate=fate, size=utils.SYMBOL_SIZE,
                        )
                        label = f"{treatment} {_FATE_TICK_LABEL[fate]} (n={n})"
                    colour = lkw['color']
                    ax.plot(
                        common_t, mu,
                        markevery=max(1, len(common_t) // 10),
                        label=label, zorder=3, **lkw,
                    )
                    ax.fill_between(
                        common_t, mu - sd[0], mu + sd[1],
                        color=colour, alpha=0.12, linewidth=0, zorder=2,
                    )

            if row_idx == 0:
                ax.set_ylabel(r"Body $I(t)/F_0$", fontsize=label_fontsize)
            else:
                ax.set_xlabel("Time from pulse (s)", fontsize=label_fontsize)
                ax.set_ylabel(r"Protrusion $I(t)/F_0$", fontsize=label_fontsize)

            ax.tick_params(axis='both', labelsize=label_fontsize * 0.9)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        if not any_data_this_dur:
            plt.close(fig)
            logger.info(f"  Skipping {dur} (by fate): no valid actin traces.")
            continue

        fig.suptitle(_arm_label(dur), fontsize=title_fontsize, y=0.98)
        axes[0, 0].legend(frameon=False, fontsize=legend_fontsize, loc='best')
        plt.tight_layout()

        target_dir = output_dir
        if output_dir_map is not None and dur in output_dir_map:
            target_dir = output_dir_map[dur]
        target_dir.mkdir(parents=True, exist_ok=True)
        utils.save_plot_pdf(
            target_dir / f"Thesis_EP_Actin_Around_Pulse_{dur}_ByFate.pdf"
        )
        plt.close()
        logger.info(f"Actin-around-pulse trace ({dur}, by fate) written.")

# =============================================================================
# Dispatcher registration helper
# =============================================================================
def register_by_fate_actin_plots(
    grouped_data: Dict,
    mechanics_df: pd.DataFrame,
    output_dir: Path,
    output_dir_map: Optional[Dict[str, Path]] = None,
) -> None:
    """
    Run both by-fate plotters with the same error-swallowing behaviour
    the main dispatcher uses. Intended to be called next to the existing
    `_try(...)` calls in `thesis_plotting.plot_thesis_uptake_actin_figures`
    (or the equivalent dispatcher in the caller's pipeline).

    A minimal wiring in the caller looks like:

        from mfae.bulk.plots.actin_by_fate import register_by_fate_actin_plots
        ...
        register_by_fate_actin_plots(
            grouped_data, mechanics_df, output_dir, output_dir_map,
        )

    Exceptions from either plotter are logged and swallowed so the rest
    of the dispatcher continues.
    """
    def _try(label: str, func, *args, **kwargs) -> None:
        try:
            func(*args, **kwargs)
        except Exception as e:
            logger.error(
                f"Actin-by-fate plot '{label}' failed: {e}",
                exc_info=False,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    _try(
        "Paired actin pre/post (by fate)",
        plot_thesis_actin_prepulse_vs_postpulse_paired_by_fate,
        mechanics_df, output_dir,
    )
    _try(
        "Actin around pulse trace (by fate)",
        plot_thesis_actin_around_pulse_trace_by_fate,
        grouped_data, mechanics_df, output_dir, output_dir_map,
    )