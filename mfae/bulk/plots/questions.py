"""
Figures written for the central questions of the bulk analysis that no older
figure answered directly:

* Q3  Creep_rate_before_vs_after_pulse: the linear creep rate of the
      protrusion in equal windows before and after the pulse (jump skipped),
      paired per cell, with the aspiration-only cells as a control.
* Q3  Power_law_parameters_whole_recording: the power law L = a t^b + c fitted
      to the whole recording, every cell (not only those where it won).
* Q5  Parameter_correlation_matrix: Spearman correlations between trap
      number, maximum protrusion length before the pulse, the pre-pulse
      viscoelastic parameters and the cell size; and, in a second panel, of
      the uptake at the common time against trap number, the simulated field
      per trap, protrusion length, the viscoelastic parameters and cell size,
      per pulse condition.
* Q2  Uptake_over_time_by_region / _tip_and_pole: mean dye dF/F0 per region
      over the common post-pulse window.
* Q2  Uptake_at_common_time_by_condition / _vs_trap: every cell's dye dF/F0
      read off its trace at the end of the common window (no fit: the traces
      do not plateau), per condition, and per trap against the simulated
      electric field (config/efield_per_trap.csv).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.lines as mlines
from matplotlib.ticker import LogLocator, NullFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mfae.bulk import utils
from mfae.bulk.plots import common as bp

logger = logging.getLogger(__name__)

FATES = ('intact', 'ruptured_post')
FATE_LABEL = {'intact': 'Intact', 'ruptured_post': 'Ruptured'}
from mfae.bulk.mechanics import POWER_LAW_R2_FLOOR as PL_R2_FLOOR  # whole-recording power-law fit quality
MATRIX_ALPHA = 0.05      # after Benjamini-Hochberg over the whole matrix
MATRIX_MAX_AREA = 260.0


# --------------------------------------------------------------------------
# Cohort: aspiration-only cells of the baseline treatment + pulsed cells by fate
# --------------------------------------------------------------------------
def _cohort(mechanics_df: pd.DataFrame, need: List[str]) -> pd.DataFrame:
    """Rows with every column in `need`, labelled with the pre-pulse categories."""
    if mechanics_df is None or mechanics_df.empty:
        return pd.DataFrame()
    df = mechanics_df.copy()
    for c in need:
        if c not in df.columns:
            return pd.DataFrame()
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=need)
    base = bp.base_treatment(mechanics_df)
    keep = (((df['Condition_Type'] == 'ASP') & (df['Treatment'] == base))
            | ((df['Condition_Type'] == 'EP') & df['Fate_Status'].isin(FATES)))
    df = df[keep].copy()
    if df.empty:
        return df
    df['Category'] = df.apply(bp._prepulse_new_category_label, axis=1,
                              baseline=bp.asp_baseline_treatment(df))
    return df


def _colour_marker(row: pd.Series):
    if row['Condition_Type'] == 'ASP':
        a = utils.asp_key(row.get('Pressure_Pa'))
        return utils.get_style_color(str(row['Treatment']), a), utils.protocol_marker(a)
    key = utils.condition_key(row.get('Voltage_V'), row.get('Duration_label'), row.get('Pressure_Pa'))
    return utils.get_style_color(str(row['Treatment']), key), utils.protocol_marker(key)


def _p_text(p: float) -> str:
    if not np.isfinite(p):
        return ''
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def _grid(n: int, max_cols: int = 4):
    cols = min(n, max_cols)
    rows = int(np.ceil(n / cols))
    return rows, cols


# --------------------------------------------------------------------------
# Q3: creep rate before vs after the pulse
# --------------------------------------------------------------------------
def plot_creep_rate_before_after(mechanics_df: pd.DataFrame, output_dir: Path) -> Optional[Path]:
    """Paired creep rate (um/s) before and after the pulse, one panel per condition.

    Each line is one cell; the black bar is the median. The p value is a
    Wilcoxon signed-rank test of after vs before within the panel. Only cells
    whose two straight-line fits both describe their window are shown
    (Creep_Fit_OK, mechanics.creep_line_quality: no gaps, no jumps, and
    R² >= 0.85 or residual scatter <= 0.5 um).
    """
    from mfae.bulk import mechanics as bm
    df = _creep_cohort(mechanics_df)
    if df.empty:
        logger.warning("Creep rate figure skipped: no cell has two good creep fits.")
        return None
    cats = bp._prepulse_category_order(df)
    rows, cols = _grid(len(cats))
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols + 0.6, 2.6 * rows),
                             sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, cat in zip(axes.flat, cats):
        sub = df[df['Category'] == cat]
        colour, marker = _colour_marker(sub.iloc[0])
        pre = sub['Creep_Rate_Pre_um_s'].to_numpy(float)
        post = sub['Creep_Rate_Post_um_s'].to_numpy(float)
        jit = rng.uniform(-0.06, 0.06, size=pre.size)
        for a, b, j in zip(pre, post, jit):
            ax.plot([0 + j, 1 + j], [a, b], color=colour, alpha=0.35, lw=0.8, zorder=1)
        ax.scatter(0 + jit, pre, s=14, color=colour, marker=marker, zorder=2, linewidths=0)
        ax.scatter(1 + jit, post, s=14, color=colour, marker=marker, zorder=2, linewidths=0)
        for x, v in ((0, pre), (1, post)):
            ax.plot([x - 0.22, x + 0.22], [np.median(v)] * 2, color='black', lw=2, zorder=3)
        p = np.nan
        if pre.size >= 5 and np.any(post - pre != 0):
            p = stats.wilcoxon(post, pre).pvalue
        # panel label as text, so it stays even when there is a single panel
        ax.text(0.5, 1.02, f"{cat}\n(n = {pre.size})", transform=ax.transAxes,
                ha='center', va='bottom', fontsize=8)
        ax.text(0.5, 0.97, _p_text(p), transform=ax.transAxes, ha='center', va='top', fontsize=7)
        ax.axhline(0, color='0.6', lw=0.6, ls=':', zorder=0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Before', 'After'])
        ax.set_xlim(-0.5, 1.5)
    for ax in axes.flat[len(cats):]:
        ax.set_visible(False)
    for r in range(rows):
        axes[r, 0].set_ylabel('Creep rate (µm/s)')
    win = pd.to_numeric(df.get('Creep_Window_s'), errors='coerce')
    fig.text(0.5, -0.02,
             f"Linear fit over equal windows ending at the pulse and starting "
             f"{_skip_s():g} s after it (median window {np.nanmedian(win):.0f} s); "
             f"only cells whose lines fit both windows (≥ {bm.CREEP_MIN_COVERAGE:.0%} of frames, "
             f"no jump > {bm.CREEP_MAX_JUMP_UM:g} µm, R² ≥ {bm.CREEP_R2_FLOOR:g} or RMSE ≤ "
             f"{bm.CREEP_MAX_RMSE_UM:g} µm). "
             "Aspiration only: same windows around the typical pulse time after entry.",
             ha='center', va='top', fontsize=7)
    fig.tight_layout()
    out = Path(output_dir) / "Creep_rate_before_vs_after_pulse.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out.name}")
    return out


def _creep_cohort(mechanics_df: pd.DataFrame, gate: bool = True) -> pd.DataFrame:
    """Cells with both creep rates; with `gate`, only those whose two line fits
    pass the R² floor (Creep_Fit_OK). Logs how many were left out."""
    df = _cohort(mechanics_df, ['Creep_Rate_Pre_um_s', 'Creep_Rate_Post_um_s'])
    if df.empty or not gate:
        return df
    if 'Creep_Fit_OK' not in df.columns:
        logger.warning("Creep_Fit_OK missing (old mechanics table): creep fits not gated by R².")
        return df
    ok = df['Creep_Fit_OK'].fillna(False).astype(bool)
    if (~ok).any():
        reasons = df.loc[~ok, 'Creep_Fit_Reason'] if 'Creep_Fit_Reason' in df.columns else pd.Series(dtype=str)
        logger.info(f"Creep rate: {int((~ok).sum())} of {len(df)} cells left out (line does not fit "
                    f"a window: {reasons.fillna('').str.cat(sep=' | ')})")
    return df[ok]


def _skip_s() -> float:
    from mfae.bulk import mechanics as bm
    return bm.CREEP_SKIP_S


# --------------------------------------------------------------------------
# Q3: power law over the whole recording
# --------------------------------------------------------------------------
def _power_law_pairs(df: pd.DataFrame, cats: List[str]) -> List[Tuple[int, int]]:
    """Brackets of the power-law figure: every pulsed category against the
    aspiration-only control at its pressure (both fitted over cell entry to the
    same time after the pulse, the controls after the typical pulse time), and
    intact against ruptured for each pulse."""
    asp_cat: Dict[str, str] = {}
    ep_ctrl: Dict[str, str] = {}
    for _, r in df.iterrows():
        if r['Condition_Type'] == 'ASP':
            asp_cat.setdefault(utils.asp_key(r.get('Pressure_Pa')), r['Category'])
        else:
            ck = utils.condition_key(r.get('Voltage_V'), r.get('Duration_label'), r.get('Pressure_Pa'))
            ep_ctrl.setdefault(r['Category'], utils.control_key(ck))
    pairs = []
    for c, ctrl in ep_ctrl.items():
        a = asp_cat.get(ctrl) or (next(iter(asp_cat.values())) if len(asp_cat) == 1 else None)
        if a in cats and c in cats:
            pairs.append((cats.index(a), cats.index(c)))
    for i, c in enumerate(cats):
        if '(Intact)' in c and c.replace('(Intact)', '(Ruptured)') in cats:
            pairs.append((i, cats.index(c.replace('(Intact)', '(Ruptured)'))))
    return sorted(set(pairs))


def plot_power_law_whole(mechanics_df: pd.DataFrame, output_dir: Path,
                         r2_floor: float = PL_R2_FLOOR) -> Optional[Path]:
    """SuperPlot of the power-law exponent b and prefactor a, condition x fate,
    with the aspiration-only controls. The power law is fitted from cell entry
    to the common time after the pulse (utils.WHOLE_POST_S; aspiration-only
    cells: after the typical pulse time); cells whose recording ends earlier
    have no fit."""
    df = _cohort(mechanics_df, ['MI_Whole_PL_a', 'MI_Whole_PL_b', 'MI_Whole_PL_R2'])
    if df.empty:
        logger.warning("Power-law figure skipped: no whole-recording power-law fits.")
        return None
    df = df[df['MI_Whole_PL_R2'] >= r2_floor]
    if df.empty:
        logger.warning(f"Power-law figure skipped: no fit with R² ≥ {r2_floor}.")
        return None
    cats = bp._prepulse_category_order(df)
    pairs = _power_law_pairs(df, cats)
    out = Path(output_dir) / "Power_law_parameters_whole_recording.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    bp.render_visco_parameter_superplot(
        df=df,
        panels=[('MI_Whole_PL_b', r'Exponent $b$', 'Power-law exponent'),
                ('MI_Whole_PL_a', r'Prefactor $a$ (µm/s$^b$)', 'Power-law prefactor')],
        output_pdf=out, category_col='Category', categories=cats,
        figsize=(11, 4.6), grid_shape=(1, 3), bracket_pairs=pairs,
    )
    logger.info(f"  Saved: {out.name}")
    return out


# --------------------------------------------------------------------------
# Q5: parameter correlation matrix
# --------------------------------------------------------------------------
MATRIX_VARIABLES = [
    ('Trap_ID',                       'Trap number'),
    ('Max_Prot_length_PrePulse_um',   'Max. protrusion length'),
    ('PrePulse_E_Pa',                 r'$E$'),
    ('PrePulse_eta1_Pa_s',            r'$\eta_1$'),
    ('PrePulse_Tau_s',                r'$\tau$'),
    ('Cell_Body_Area_PrePulse_um2',   'Cell body area'),
    ('Cell_Body_Solidity',            'Cell body solidity'),
    ('F0_Body',                       'Actin F0 (body)'),
]
# E1 and eta2 exist only for the models that have them (a minority of cells),
# so they are left out of the matrix; they are in mechanics_results_all_traps.csv.
VISCO_COLUMNS = ('PrePulse_E_Pa', 'PrePulse_E1_Pa', 'PrePulse_eta1_Pa_s',
                 'PrePulse_eta2_Pa_s', 'PrePulse_Tau_s')
# Predictors of the uptake panel (rows), and the uptake regions (column groups).
UPTAKE_PREDICTORS = ['Trap_ID', 'Max_Prot_length_PrePulse_um', 'PrePulse_E_Pa',
                     'PrePulse_eta1_Pa_s', 'PrePulse_Tau_s', 'Cell_Body_Area_PrePulse_um2']
UPTAKE_MATRIX_REGIONS = (('Prot', 'Protrusion'), ('Body', 'Body'))


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values (NaN kept)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    q = p[ok]
    order = np.argsort(q)
    ranked = q[order] * q.size / np.arange(1, q.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(q)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def _gate_visco(mechanics_df: pd.DataFrame) -> pd.DataFrame:
    """Copy with the pre-pulse viscoelastic parameters blanked where the fit failed its R² gate."""
    df = mechanics_df.copy()
    if 'PrePulse_Visco_R2_Flag' in df.columns:
        bad = df['PrePulse_Visco_R2_Flag'] != True
        for c in VISCO_COLUMNS:
            if c in df.columns:
                df.loc[bad, c] = np.nan
    return df


def correlation_table(df: pd.DataFrame, min_n: int = 6) -> pd.DataFrame:
    """Spearman rho, p, BH-adjusted p and n for every pair of MATRIX_VARIABLES present."""
    cols = [(c, l) for c, l in MATRIX_VARIABLES
            if c in df.columns and pd.to_numeric(df[c], errors='coerce').notna().sum() >= min_n]
    recs = []
    for i, (a, la) in enumerate(cols):
        for b, lb in cols[i + 1:]:
            x = pd.to_numeric(df[a], errors='coerce')
            y = pd.to_numeric(df[b], errors='coerce')
            ok = x.notna() & y.notna()
            n = int(ok.sum())
            rho = p = np.nan
            if n >= min_n and x[ok].nunique() > 1 and y[ok].nunique() > 1:
                rho, p = stats.spearmanr(x[ok], y[ok])
            recs.append(dict(Var_A=a, Var_B=b, Label_A=la, Label_B=lb, n=n, rho=rho, p=p))
    tab = pd.DataFrame(recs)
    if not tab.empty:
        tab['p_BH'] = bh_adjust(tab['p'].to_numpy())
    return tab


def _field_predictors(df: pd.DataFrame) -> List[tuple]:
    """(column, label) of the simulated field per trap, added to df in place (efield.SHOWN_SERIES)."""
    from mfae.bulk import efield as ef
    field = ef.load_efield()
    out = []
    if field.empty or 'Trap_ID' not in df.columns:
        return out
    tid = pd.to_numeric(df['Trap_ID'], errors='coerce')
    for j, name in enumerate(ef.shown_series(field)):
        col = f'EField_{j}'
        df[col] = tid.map(field[name])
        out.append((col, f"E field ({name.split(',')[-1].strip()})"))
    return out


def uptake_correlation_table(mechanics_df: pd.DataFrame, min_n: int = 6) -> pd.DataFrame:
    """Spearman ρ of the uptake read at the common time against each predictor, per region and
    pulse condition (intact cells), with BH-adjusted p over the whole table."""
    if mechanics_df is None or mechanics_df.empty:
        return pd.DataFrame()
    from mfae.bulk import mechanics as bm
    df = _gate_visco(mechanics_df)
    # Only cells that pass both the pre-pulse and the uptake filter, so every
    # predictor is correlated over the same cells.
    keep = ((df['Condition_Type'] == 'EP') & (df['Fate_Status'] == 'intact')
            & bm.passes_prepulse_and_uptake(df))
    df = df[keep].copy()
    if df.empty:
        return pd.DataFrame()
    labels = dict(MATRIX_VARIABLES)
    preds = [(c, labels.get(c, c)) for c in UPTAKE_PREDICTORS if c in df.columns]
    preds += _field_predictors(df)
    df['Arm'] = df.apply(_arm_of_row, axis=1)
    recs = []
    for treatment in utils.order_treatments(df['Treatment'].dropna().unique()):
        for arm in _arm_order(df.loc[df['Treatment'] == treatment, 'Arm']):
            sub = df[(df['Treatment'] == treatment) & (df['Arm'] == arm)]
            for R, rlab in UPTAKE_MATRIX_REGIONS:
                ycol = uptake_col(R)
                if ycol not in sub.columns:
                    continue
                y = pd.to_numeric(sub[ycol], errors='coerce')
                for xcol, xlab in preds:
                    x = pd.to_numeric(sub[xcol], errors='coerce')
                    ok = x.notna() & y.notna()
                    n = int(ok.sum())
                    rho = p = np.nan
                    if n >= min_n and x[ok].nunique() > 1 and y[ok].nunique() > 1:
                        rho, p = stats.spearmanr(x[ok], y[ok])
                    recs.append(dict(Treatment=treatment, Condition=arm,
                                     Condition_label=_arm_label(arm), Region=rlab,
                                     Predictor=xcol, Predictor_label=xlab, n=n, rho=rho, p=p))
    tab = pd.DataFrame(recs)
    if not tab.empty:
        tab['p_BH'] = bh_adjust(tab['p'].to_numpy())
        tab['Read_Time_s'] = uptake_read_time(mechanics_df)
    return tab


def _matrix_dot(ax, x, y, rho, p_adj):
    neg, pos = utils.BLUE_TO_RED[0], utils.BLUE_TO_RED[-1]
    colour = pos if rho >= 0 else neg
    filled = np.isfinite(p_adj) and p_adj < MATRIX_ALPHA
    ax.scatter(x, y, s=max(abs(rho), 0.03) * MATRIX_MAX_AREA,
               facecolor=colour if filled else 'white', edgecolor=colour, linewidth=1.2, zorder=3)


def _plain_axes(ax):
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_parameter_correlation_matrix(mechanics_df: pd.DataFrame, output_dir: Path) -> Optional[Path]:
    """Spearman correlations of the pre-pulse parameters, and of uptake against them.

    Cohort (both panels): only cells that pass both the pre-pulse filter (a
    viscoelastic fit over the common window that passed its R² floor) and the
    uptake filter (Uptake_Included); mechanics.passes_prepulse_and_uptake.
    Left: lower-triangle dot matrix between trap number, maximum protrusion
    length, the pre-pulse viscoelastic parameters, cell size and actin
    baseline, pooled over aspiration-only and pulsed cells (every variable
    is measured before the pulse, over the common pre-pulse window, so the
    pulse cannot have changed it).
    Right: uptake (dye dF/F0 read at the common time after the pulse) of the
    protrusion and the body against trap number, the simulated field at the
    trap, protrusion length, viscoelastic parameters and cell size; one
    column per pulse condition, intact cells only (pooling pulses would mix
    their very different uptake levels).
    Dot area = |ρ|, red positive, blue negative, filled = BH-adjusted p <
    0.05 (each panel corrected on its own), open = not significant, blank =
    fewer than 6 cells. Numbers in the .csv (and _uptake.csv).
    """
    if mechanics_df is None or mechanics_df.empty:
        return None
    from mfae.bulk import mechanics as bm
    # Both panels: only cells that pass the pre-pulse and the uptake filter.
    both = mechanics_df[bm.passes_prepulse_and_uptake(mechanics_df)]
    logger.info(f"Parameter correlation matrix: {len(both)} of {len(mechanics_df)} cells pass "
                "the pre-pulse and uptake filters.")
    df = _gate_visco(both)
    tab = correlation_table(df)
    up = uptake_correlation_table(both)
    have_up = not up.empty and up['rho'].notna().any()
    if (tab.empty or tab['rho'].notna().sum() == 0) and not have_up:
        logger.warning("Parameter correlation matrix skipped: too few cells.")
        return None
    labels = list(dict.fromkeys(list(tab['Label_A']) + list(tab['Label_B']))) if not tab.empty else []
    n = len(labels)

    up_rows, up_cols = [], []
    if have_up:
        up = up[up.groupby(['Treatment', 'Condition'])['rho'].transform(lambda r: r.notna().any())]
        up_rows = list(dict.fromkeys(up['Predictor_label']))
        several_t = up['Treatment'].nunique() > 1
        for (_, rlab) in UPTAKE_MATRIX_REGIONS:
            for (t, c, cl) in dict.fromkeys(zip(up['Treatment'], up['Condition'], up['Condition_label'])):
                if ((up['Region'] == rlab) & (up['Condition'] == c) & (up['Treatment'] == t)).any():
                    up_cols.append((rlab, t, c, f"{t}: {cl}" if several_t else cl))
    w_left = 0.48 * max(n - 1, 1) if n > 1 else 0.0
    w_right = 0.5 * len(up_cols) + 0.6 if up_cols else 0.0
    height = 1.4 + 0.42 * max(n, len(up_rows) + 1)
    fig = plt.figure(figsize=(1.8 + w_left + (1.8 if up_cols else 0) + w_right + 1.6, height))
    gs = fig.add_gridspec(1, 2 if (n > 1 and up_cols) else 1,
                          width_ratios=[w_left, w_right] if (n > 1 and up_cols) else None,
                          wspace=0.9)
    k = 0
    if n > 1:
        ax = fig.add_subplot(gs[0, k]); k += 1
        idx = {l: i for i, l in enumerate(labels)}
        for i in range(n):
            ax.axhline(i, color='0.92', lw=0.6, zorder=0, xmax=(i + 0.5) / n)
            ax.axvline(i, color='0.92', lw=0.6, zorder=0, ymin=0, ymax=(n - 0.5 - i) / n)
        for _, r in tab.iterrows():
            if np.isfinite(r['rho']):
                row, col = sorted((idx[r['Label_A']], idx[r['Label_B']]), reverse=True)
                _matrix_dot(ax, col, row, r['rho'], r['p_BH'])
        ax.set_xticks(range(n - 1))
        ax.set_xticklabels(labels[:-1], rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(1, n))
        ax.set_yticklabels(labels[1:], fontsize=8)
        ax.set_xlim(-0.6, n - 1.4)
        ax.set_ylim(n - 0.4, 0.4)
        _plain_axes(ax)
        win = f", first {utils.PREPULSE_WINDOW_S:.0f} s from entry" if utils.PREPULSE_WINDOW_S else ""
        ax.set_title(f"Before the pulse (cells passing pre-pulse and uptake filters{win})",
                     fontsize=9, loc='left')
    if up_cols:
        ax = fig.add_subplot(gs[0, k])
        t_ref = uptake_read_time(mechanics_df)
        ri = {l: i for i, l in enumerate(up_rows)}
        x_of, x, last = {}, 0.0, None
        for key in up_cols:
            if last is not None and key[0] != last:
                x += 0.8                                 # gap between the region groups
            x_of[key] = x
            last = key[0]
            x += 1.0
        for xx in x_of.values():
            ax.axvline(xx, color='0.92', lw=0.6, zorder=0)
        for y in range(len(up_rows)):
            ax.axhline(y, color='0.92', lw=0.6, zorder=0)
        for key, xx in x_of.items():
            rlab, t, c, _ = key
            hit = up[(up['Region'] == rlab) & (up['Treatment'] == t) & (up['Condition'] == c)]
            for _, r in hit.iterrows():
                if np.isfinite(r['rho']):
                    _matrix_dot(ax, xx, ri[r['Predictor_label']], r['rho'], r['p_BH'])
        ax.set_yticks(range(len(up_rows)))
        ax.set_yticklabels(up_rows, fontsize=8)
        ax.set_ylim(len(up_rows) - 0.4, -0.6)
        ax.set_xticks(list(x_of.values()))
        ns = {key: int(up[(up['Region'] == key[0]) & (up['Treatment'] == key[1])
                          & (up['Condition'] == key[2])]['n'].max()) for key in up_cols}
        ax.set_xticklabels([f"{k_[3]} (n={ns[k_]})" for k_ in up_cols], rotation=45, ha='right',
                           fontsize=7.5, rotation_mode='anchor')
        lo, hi = min(x_of.values()) - 0.6, max(x_of.values()) + 0.6
        ax.set_xlim(lo, hi)
        _plain_axes(ax)
        for _, rlab in UPTAKE_MATRIX_REGIONS:
            xs = [v for k_, v in x_of.items() if k_[0] == rlab]
            if xs:
                ax.annotate(f"Uptake, {rlab.lower()}", xy=((np.mean(xs) - lo) / (hi - lo), 1.0),
                            xycoords='axes fraction', xytext=(0, 4), textcoords='offset points',
                            ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        ax.set_title(f"Uptake at {t_ref:.0f} s after the pulse (intact cells)\n\n" if t_ref
                     else "Uptake (intact cells)\n\n", fontsize=9, loc='left')

    def _dot(face, edge, area, label):
        return mlines.Line2D([], [], ls='', marker='o', markersize=np.sqrt(area),
                             markerfacecolor=face, markeredgecolor=edge,
                             markeredgewidth=1.2, label=label)
    neg, pos = utils.BLUE_TO_RED[0], utils.BLUE_TO_RED[-1]
    handles = [_dot('0.4', '0.4', v * MATRIX_MAX_AREA, f"|ρ| = {v:g}") for v in (0.2, 0.5, 0.8)]
    handles += [_dot(pos, pos, 60, 'positive'), _dot(neg, neg, 60, 'negative'),
                _dot('0.4', '0.4', 60, f'p < {MATRIX_ALPHA:g} (BH)'),
                _dot('white', '0.4', 60, 'not significant')]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(0.995, 0.5),
               frameon=False, fontsize=8, labelspacing=0.9, title='Spearman ρ', title_fontsize=8)
    out = Path(output_dir) / "Parameter_correlation_matrix.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    tab.to_csv(out.with_suffix('.csv'), index=False)
    if not up.empty:
        up.to_csv(out.with_name(out.stem + '_uptake.csv'), index=False)
    logger.info(f"  Saved: {out.name}")
    return out


# --------------------------------------------------------------------------
# Q2: dye uptake per region (tip, protrusion, body pole, body)
# --------------------------------------------------------------------------
def _pulse_panels(grouped_data) -> List[tuple]:
    """(label, pulse key, style key) of the pulses present, shortest and lowest voltage first."""
    from mfae.bulk.plots import dye_regions as dr
    metas = {}
    for traps in grouped_data.values():
        for trap in traps or []:
            m = trap.metadata
            if m.condition_type == 'EP':
                metas.setdefault(dr._pulse_label(m), m)
    keys = sorted(metas, key=lambda k: dr._pulse_sort_key(metas[k]))
    return [(bp.format_condition_label(condition_type='EP', voltage_v=metas[k].voltage,
                                       duration_label=metas[k].duration_label,
                                       pressure_pa=getattr(metas[k], 'pressure', None),
                                       include_voltage=True), k,
             utils.condition_key(metas[k].voltage, metas[k].duration_label,
                                 getattr(metas[k], 'pressure', None)))
            for k in keys]


def _region_groups(grouped_data, treatment: str) -> List[dict]:
    """Mean dF/F0 per region of every condition of one treatment, aligned to the pulse.

    The aspiration-only controls come first (one per pressure when they are
    split), aligned to the typical pulse time at their pressure; then the
    pulses, intact cells. Each entry: label, key (asp or condition key) and
    data ({region: (t, mean, sem, n)}); conditions without traces are left out.
    """
    from mfae.bulk import mechanics as bm
    from mfae.bulk.plots import dye_regions as dr
    asp_keys = sorted({utils.asp_key(getattr(trap.metadata, 'pressure', None))
                       for traps in grouped_data.values() for trap in traps or []
                       if trap.metadata.condition_type == 'ASP'
                       and trap.metadata.treatment == treatment}, key=utils.asp_rank)
    out = []
    for a in asp_keys:
        d = dr.mean_region_traces(grouped_data, treatment, a,
                                  control_t=bm.typical_pulse_time(grouped_data, utils.asp_pressure(a)))
        if d:
            out.append(dict(label=utils.asp_label(a), key=a, data=d))
    for lab, pulse, style in _pulse_panels(grouped_data):
        d = dr.mean_region_traces(grouped_data, treatment, pulse)
        if d:
            out.append(dict(label=lab, key=style, data=d))
    return out


def _median_line(ax, t, m, band, colour, marker, label, ls='-'):
    """Median line with its interquartile band (band as utils.median_iqr)."""
    ax.plot(t, m, color=colour, lw=1.4, ls=ls, marker=marker, markersize=utils.SYMBOL_SIZE * 0.8,
            markevery=max(1, len(t) // 8), markeredgecolor='white', markeredgewidth=0.4,
            label=label)
    ax.fill_between(t, m - band[0], m + band[1], color=colour, alpha=0.18, lw=0)


def _n_cells(d, regions) -> int:
    return max([int(d[R][3].max()) for R in regions if R in d] or [0])


def plot_uptake_by_region(grouped_data, output_dir: Path, treatment: str,
                          max_cols: int = 4) -> Optional[Path]:
    """Median dF/F0 (band: interquartile range) per region: one column per
    condition, intact cells.

    Top row the protrusion (tip and whole protrusion), bottom row the body
    (pole and whole body), so the lines of one compartment are compared on
    their own. The aspiration-only control(s) come first, aligned to the
    typical pulse time. More conditions than max_cols wrap onto further
    row pairs. The legend sits to the right.
    """
    from mfae.bulk.plots import dye_regions as dr
    groups = _region_groups(grouped_data, treatment)
    if not any(not utils.is_asp_key(g['key']) for g in groups):
        logger.warning(f"Uptake by region skipped for {treatment}: no pulsed cells with dye traces.")
        return None
    compartments = (('Protrusion', ('Tip', 'Prot')), ('Body', ('Pole', 'Body')))
    cols = min(len(groups), max_cols)
    blocks = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(2 * blocks, cols, figsize=(2.7 * cols + 1.6, 2.1 * 2 * blocks),
                             sharex=True, sharey=True, squeeze=False)
    for i, g in enumerate(groups):
        b, c = divmod(i, cols)
        for r, (name, regions) in enumerate(compartments):
            ax = axes[2 * b + r, c]
            for R in regions:
                if R in g['data']:
                    t, m, se, _n = g['data'][R]
                    _median_line(ax, t, m, se, dr.REGION_COLORS[R], utils.region_marker(R),
                               dr.REGION_LABELS[R])
            ax.axvline(0, color='0.5', lw=0.8, ls='--')
            if r == 0:
                ax.set_title(f"{g['label']} (n = {_n_cells(g['data'], dr.DYE_REGIONS)})", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{name}\n" + r'dye $\Delta F/F_0$ (median)')
    for j in range(len(groups), blocks * cols):
        b, c = divmod(j, cols)
        axes[2 * b, c].set_visible(False)
        axes[2 * b + 1, c].set_visible(False)
    for c in range(cols):
        axes[-1, c].set_xlabel('Time from pulse (s)')
        axes[-1, c].xaxis.set_tick_params(labelbottom=True)
    handles = [mlines.Line2D([], [], color=dr.REGION_COLORS[R], marker=utils.region_marker(R),
                             markersize=utils.SYMBOL_SIZE * 0.8, lw=1.4, label=dr.REGION_LABELS[R])
               for R in dr.DYE_REGIONS]
    fig.tight_layout(rect=(0, 0, (2.7 * cols) / (2.7 * cols + 1.6), 1))
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=((2.7 * cols) / (2.7 * cols + 1.6), 0.5),
               frameon=False, fontsize=8)
    out = Path(output_dir) / f"Uptake_over_time_by_region_{treatment}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out.name}")
    return out


def plot_uptake_tip_and_pole(grouped_data, output_dir: Path, treatment: str) -> Optional[Path]:
    """Median dF/F0 (band: IQR) of the protrusion tip and the body pole, conditions overlaid.

    Like Uptake_over_time_body_and_protrusion, but for the two ends of the
    cell (from the kymograph): one panel per region, one line per condition
    (aspiration-only control(s) dashed, then each pulse in its shade and
    marker), intact cells, aligned to the pulse.
    """
    groups = _region_groups(grouped_data, treatment)
    if not any(not utils.is_asp_key(g['key']) for g in groups):
        logger.warning(f"Uptake tip and pole skipped for {treatment}: no pulsed cells with dye traces.")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), sharey=True)
    for ax, (R, title) in zip(axes, (('Tip', 'Protrusion tip'), ('Pole', 'Body pole'))):
        for g in groups:
            if R not in g['data']:
                continue
            t, m, se, n = g['data'][R]
            asp = utils.is_asp_key(g['key'])
            _median_line(ax, t, m, se, utils.get_style_color(treatment, g['key']),
                       utils.protocol_marker(g['key']), f"{g['label']} (n = {int(n.max())})",
                       ls='--' if asp else '-')
        ax.axvline(0, color='0.5', lw=0.8, ls='--')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Time from pulse (s)')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel(r'Dye $\Delta F/F_0$ (median, IQR)')
    # one legend, right of the panels (n differs per region, so the tip's n is given)
    handles, labels = axes[0].get_legend_handles_labels() or axes[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 0.74, 1))
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.74, 0.5), frameon=False,
               fontsize=8)
    out = Path(output_dir) / f"Uptake_over_time_tip_and_pole_{treatment}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out.name}")
    return out


UPTAKE_FIT_R2_FLOOR = 0.85     # kept for old callers of the fit figures
UPTAKE_REGIONS = ('Tip', 'Prot', 'Pole', 'Body')


def uptake_col(region: str) -> str:
    """Column of the dye dF/F0 read at the common post-pulse time (mechanics.attach_uptake_at_common_time)."""
    return f'Uptake_{region}_dFF0_at_T'


def uptake_read_time(df: pd.DataFrame) -> Optional[float]:
    """Time after the pulse at which uptake was read (s)."""
    if utils.UPTAKE_WINDOW_S is not None:
        return float(utils.UPTAKE_WINDOW_S)
    t = pd.to_numeric(df.get('Uptake_Read_Time_s', pd.Series(dtype=float)), errors='coerce').dropna()
    return float(t.iloc[0]) if len(t) else None


def _uptake_cells(mechanics_df: pd.DataFrame, treatment: str, with_control: bool = True) -> pd.DataFrame:
    """Intact pulsed cells (and, with_control, the aspiration-only controls) of one treatment
    with an uptake reading, labelled with their condition ('Arm')."""
    if mechanics_df is None or mechanics_df.empty:
        return pd.DataFrame()
    cols = [uptake_col(R) for R in UPTAKE_REGIONS if uptake_col(R) in mechanics_df.columns]
    if not cols:
        return pd.DataFrame()
    df = mechanics_df[mechanics_df['Treatment'] == treatment].copy()
    keep = (df['Condition_Type'] == 'EP') & (df['Fate_Status'] == 'intact')
    if with_control:
        keep |= df['Condition_Type'] == 'ASP'
    if 'Uptake_Included' in df.columns:
        # complete trace over the window; pulsed cells without efflux
        # (mechanics.uptake_included); the control is kept whatever its sign
        keep &= df['Uptake_Included'].astype(bool)
    df = df[keep]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=cols, how='all')
    if df.empty:
        return df
    df['Arm'] = df.apply(_arm_of_row, axis=1)
    return df


def _arm_order(arms) -> List[str]:
    """Aspiration-only control(s) first, then the pulses, weakest first."""
    arms = list(dict.fromkeys(arms))
    asp = sorted((a for a in arms if utils.is_asp_key(a)), key=utils.asp_rank)
    ep = sorted((a for a in arms if not utils.is_asp_key(a)), key=utils._condition_sort_key)
    return asp + ep


def plot_uptake_at_common_time(mechanics_df: pd.DataFrame, output_dir: Path,
                               treatment: str) -> Optional[Path]:
    """Dye dF/F0 of every cell read at the common time after the pulse, per region and condition.

    One panel per region (protrusion tip, whole protrusion, body pole, whole
    body), one column per condition (aspiration-only control first, then each
    pulse; intact cells). The value is read off each cell's own trace at the
    end of the common post-pulse window, which every cell in the figure
    reaches; no curve is fitted (the traces do not plateau). Pulsed cells
    with efflux (below -5 % of baseline) or gaps in the trace are left out
    (mechanics.uptake_included); the control is kept. Black bar:
    median. p: Mann-Whitney U against the aspiration-only control at the
    pulse's pressure. Numbers in the .csv.
    """
    from mfae.bulk.plots import dye_regions as dr
    df = _uptake_cells(mechanics_df, treatment)
    t_ref = uptake_read_time(mechanics_df) if mechanics_df is not None else None
    if df.empty or t_ref is None or not (df['Condition_Type'] == 'EP').any():
        logger.warning(f"Uptake at the common time skipped for {treatment}: no readings.")
        return None
    regions = [R for R in UPTAKE_REGIONS if uptake_col(R) in df.columns and df[uptake_col(R)].notna().any()]
    arms = _arm_order(df['Arm'])
    fig, axes = plt.subplots(1, len(regions), figsize=(1.2 + 1.1 * len(arms) * len(regions), 3.8),
                             sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    rows = []
    for ax, R in zip(axes[0], regions):
        col = uptake_col(R)
        ticks = {x: _arm_label(a) for x, a in enumerate(arms)}
        for x, arm in enumerate(arms):
            sub = df[df['Arm'] == arm]
            v = sub[col].dropna().to_numpy(float)
            ctrl = None
            if not utils.is_asp_key(arm):
                ck = utils.asp_key(sub['Pressure_Pa'].iloc[0]) if len(sub) else utils.asp_key()
                ctrl = df.loc[df['Arm'] == ck, col].dropna().to_numpy(float)
            p = np.nan
            if ctrl is not None and v.size >= 3 and ctrl.size >= 3:
                p = stats.mannwhitneyu(v, ctrl, alternative='two-sided').pvalue
            rows.append(dict(Treatment=treatment, Region=R, Condition=_arm_label(arm), n=int(v.size),
                             Median=np.median(v) if v.size else np.nan,
                             Q25=np.percentile(v, 25) if v.size else np.nan,
                             Q75=np.percentile(v, 75) if v.size else np.nan,
                             Mean=np.mean(v) if v.size else np.nan,
                             SEM=(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else np.nan,
                             p_vs_control=p, Read_Time_s=t_ref))
            if v.size == 0:
                continue
            colour = utils.get_style_color(treatment, arm)
            ax.scatter(x + rng.uniform(-0.17, 0.17, v.size), v, s=13, color=colour,
                       marker=utils.protocol_marker(arm), alpha=0.8, linewidths=0, zorder=2)
            ax.plot([x - 0.27, x + 0.27], [np.median(v)] * 2, color='black', lw=1.8, zorder=3)
            ticks[x] = f"{_arm_label(arm)}\nn = {v.size}" + (f"\n{_p_text(p).replace(' ', '')}" if np.isfinite(p) else '')
        ax.axhline(0, color='0.75', lw=0.6, zorder=0)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([ticks[x].replace(', ', ',\n', 1) if len(ticks[x].split('\n')[0]) > 9 else ticks[x]
                            for x in range(len(arms))], fontsize=6.5, linespacing=1.1)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_title(dr.REGION_LABELS[R], fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel(f"Dye $\\Delta F/F_0$ at {t_ref:.0f} s\nafter pulse")
    fig.tight_layout()
    out = Path(output_dir) / f"Uptake_at_common_time_by_condition_{treatment}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out.with_suffix('.csv'), index=False)
    logger.info(f"  Saved: {out.name}")
    return out


def plot_uptake_vs_trap(mechanics_df: pd.DataFrame, output_dir: Path, treatment: str,
                        efield: Optional[pd.DataFrame] = None) -> Optional[Path]:
    """Uptake at the common time against trap number, with the simulated field per trap.

    One panel per region; one line per pulse condition (intact cells): median
    of the cells in each trap with its interquartile range, cells as faint
    points. Grey, on the right
    axis: the simulated electric field per trap (config/efield_per_trap.csv,
    the series in efield.SHOWN_SERIES). Per condition the panel gives
    Spearman ρ of the cells' uptake against trap number and against each
    field series. Numbers per trap in the .csv.
    """
    from mfae.bulk import efield as ef
    from mfae.bulk.plots import dye_regions as dr
    df = _uptake_cells(mechanics_df, treatment, with_control=False)
    t_ref = uptake_read_time(mechanics_df) if mechanics_df is not None else None
    if df.empty or t_ref is None:
        logger.warning(f"Uptake vs trap skipped for {treatment}: no readings.")
        return None
    df['Trap_ID'] = pd.to_numeric(df['Trap_ID'], errors='coerce')
    df = df.dropna(subset=['Trap_ID'])
    field = ef.load_efield() if efield is None else efield
    series = ef.shown_series(field) if not field.empty else []
    regions = [R for R in UPTAKE_REGIONS if uptake_col(R) in df.columns and df[uptake_col(R)].notna().any()]
    arms = _arm_order(df['Arm'])
    rows_n, cols_n = _grid(len(regions), 2)
    fig, axes = plt.subplots(rows_n, cols_n, figsize=(5.2 * cols_n + 1.6, 3.3 * rows_n),
                             sharex=True, squeeze=False)
    rng = np.random.default_rng(1)
    traps = np.arange(1, int(max(18, df['Trap_ID'].max())) + 1)
    field_styles = [':', '-', '--', '-.']
    rows = []
    for ax, R in zip(axes.flat, regions):
        col = uptake_col(R)
        notes = []
        for k, arm in enumerate(arms):
            sub = df[(df['Arm'] == arm)].dropna(subset=[col])
            if sub.empty:
                continue
            colour, marker = utils.get_style_color(treatment, arm), utils.protocol_marker(arm)
            off = (k - (len(arms) - 1) / 2) * 0.12          # side by side, not on top of each other
            ax.scatter(sub['Trap_ID'] + off + rng.uniform(-0.04, 0.04, len(sub)), sub[col],
                       s=8, color=colour, marker=marker, alpha=0.35, linewidths=0, zorder=2)
            g = sub.groupby('Trap_ID')[col]
            med, n = g.median(), g.count()
            q25, q75 = g.quantile(0.25), g.quantile(0.75)
            yerr = np.vstack([(med - q25).to_numpy(float), (q75 - med).to_numpy(float)])
            ax.errorbar(med.index + off, med.values, yerr=yerr, color=colour,
                        marker=marker, ms=utils.SYMBOL_SIZE * 0.8, lw=1.3, capsize=2, zorder=3,
                        markeredgecolor='white', markeredgewidth=0.4, label=_arm_label(arm))
            txt = []
            x, y = sub['Trap_ID'].to_numpy(float), sub[col].to_numpy(float)
            rho_t = p_t = np.nan
            if len(sub) >= 5 and np.unique(x).size > 1:
                rho_t, p_t = stats.spearmanr(x, y)
                txt.append(f"trap ρ={rho_t:.2f}")
            rec = dict(Treatment=treatment, Region=R, Condition=_arm_label(arm), n=int(len(sub)),
                       rho_trap=rho_t, p_trap=p_t, Read_Time_s=t_ref)
            for j, sname in enumerate(series):
                e = field[sname].reindex(sub['Trap_ID'].astype(int)).to_numpy(float)
                ok = np.isfinite(e)
                rho_e = p_e = np.nan
                if ok.sum() >= 5 and np.unique(e[ok]).size > 1:
                    rho_e, p_e = stats.spearmanr(e[ok], y[ok])
                    txt.append(f"E{'+×'[j] if j < 2 else j} ρ={rho_e:.2f}")
                rec[f'rho_field[{sname}]'] = rho_e
                rec[f'p_field[{sname}]'] = p_e
            rows.append(rec)
            for tid in med.index:
                rows.append(dict(Treatment=treatment, Region=R, Condition=_arm_label(arm),
                                 Trap_ID=int(tid), n=int(n[tid]), Median=float(med[tid]),
                                 Q25=float(q25[tid]), Q75=float(q75[tid]),
                                 Read_Time_s=t_ref,
                                 **{f'E_V_cm[{sn}]': float(field.at[int(tid), sn])
                                    for sn in series if int(tid) in field.index}))
            if txt:
                notes.append((colour, f"{_arm_label(arm)}: " + ", ".join(txt)))
        for i, (colour, t) in enumerate(notes):
            ax.text(0.02, 0.97 - 0.075 * i, t, transform=ax.transAxes, ha='left', va='top',
                    fontsize=6, color=colour)
        ax.set_title(dr.REGION_LABELS[R], fontsize=9)
        ax.set_ylabel(f"Dye $\\Delta F/F_0$ at {t_ref:.0f} s\nafter pulse")
        ax.spines[['top']].set_visible(False)
        if series:
            ax2 = ax.twinx()
            for j, sname in enumerate(series):
                e = field[sname].reindex(traps)
                ax2.plot(traps, e.values, color='0.55', lw=1.0, ls=field_styles[j % 4],
                         marker='+' if j == 0 else 'x', ms=4, zorder=1, label=f"E field: {sname}")
            ax2.set_ylabel('Simulated E field (V/cm)', color='0.4', fontsize=8)
            ax2.tick_params(axis='y', colors='0.4', labelsize=7)
            ax2.set_ylim(bottom=0)
            ax2.spines[['top']].set_visible(False)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
    for ax in axes.flat[len(regions):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('Trap number')
        ax.set_xticks(traps)
        ax.tick_params(axis='x', labelsize=7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if series:
        handles += [mlines.Line2D([], [], color='0.55', ls=field_styles[j % 4], marker='+' if j == 0 else 'x',
                                  ms=4, label=f"E field: {s_}") for j, s_ in enumerate(series)]
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    fig.legend(handles, [h.get_label() for h in handles], loc='center left',
               bbox_to_anchor=(0.83, 0.5), frameon=False, fontsize=7)
    fig.text(0.42, -0.01, f"Intact cells; median (bars: IQR) per trap of dF/F0 read at {t_ref:.0f} s after the "
                          "pulse (no fit), cells as points. ρ: Spearman, cells pooled per condition."
                          + (" E field: simulation, config/efield_per_trap.csv." if series else ""),
             ha='center', va='top', fontsize=6.5)
    out = Path(output_dir) / f"Uptake_at_common_time_vs_trap_{treatment}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out.with_suffix('.csv'), index=False)
    logger.info(f"  Saved: {out.name}")
    return out


def plot_uptake_fit_parameters(mechanics_df: pd.DataFrame, output_dir: Path,
                               treatment: str) -> Optional[Path]:
    """Fitted plateau A, time constant τ and share of bi-exponential fits, per region.

    No longer part of the bulk run: the uptake traces do not plateau within
    the recording, so A and τ are extrapolations. See
    plot_uptake_at_common_time for the readout that replaces it.
    """
    from mfae.bulk import mechanics as bm
    from mfae.bulk.plots import dye_regions as dr
    if mechanics_df is None or mechanics_df.empty:
        return None
    df = mechanics_df[mechanics_df['Treatment'] == treatment].copy()
    df = df[(df['Condition_Type'] == 'ASP')
            | ((df['Condition_Type'] == 'EP') & (df['Fate_Status'] == 'intact'))]
    regions = [R for R in bm.REGION_FIT_COLUMNS if f'Uptake_{R}_dFF0_A' in df.columns]
    if df.empty or not regions:
        logger.warning(f"Uptake fit parameters skipped for {treatment}: no region fits.")
        return None
    df['Category'] = df.apply(bp._prepulse_new_category_label, axis=1, baseline=treatment)
    df['Category'] = df['Category'].str.replace(r' \(Intact\)$', '', regex=True)
    cats = [c for c in bp._prepulse_category_order(
        df.assign(Fate_Status=np.where(df['Condition_Type'] == 'EP', 'intact', df['Fate_Status'])))
        if c in set(df['Category'])]
    if not cats:
        return None
    fig, axes = plt.subplots(2, len(regions), figsize=(2.2 * len(regions) + 0.8, 5.0),
                             sharex=True, squeeze=False)
    xs = np.arange(len(cats))
    for j, R in enumerate(regions):
        A, tau = f'Uptake_{R}_dFF0_A', f'Uptake_{R}_dFF0_tau'
        good = pd.to_numeric(df.get(f'Uptake_{R}_dFF0_R2'), errors='coerce') >= UPTAKE_FIT_R2_FLOOR
        for i, (col, ylab) in enumerate(((A, r'Plateau $A$ ($\Delta F/F_0$)'), (tau, r'$\tau$ (s)'))):
            ax = axes[i, j]
            for x, cat in zip(xs, cats):
                keep = good | ((df['Condition_Type'] == 'ASP') & (i == 0))
                sub = df[(df['Category'] == cat) & keep]
                v = pd.to_numeric(sub[col], errors='coerce').dropna().to_numpy()
                if v.size == 0:
                    continue
                colour, marker = _colour_marker(sub.iloc[0])
                off = np.random.default_rng(j * 31 + i * 7 + x).uniform(-0.18, 0.18, v.size)
                ax.scatter(x + off, v, s=12, color=colour, marker=marker, alpha=0.8, linewidths=0)
                ax.plot([x - 0.25, x + 0.25], [np.median(v)] * 2, color='black', lw=1.8)
            if i == 1:
                ax.set_yscale('log')
            if j == 0:
                ax.set_ylabel(ylab)
        axes[1, j].set_xticks(xs)
        axes[1, j].set_xticklabels(cats, rotation=40, ha='right', fontsize=7)
        axes[0, j].set_title(dr.REGION_LABELS[R], fontsize=9)
    fig.tight_layout()
    out = Path(output_dir) / f"Uptake_fit_parameters_by_region_{treatment}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out.name}")
    return out


# --------------------------------------------------------------------------
# Supplementary figures: what lies behind the summary figures
# --------------------------------------------------------------------------
def scatter_grid(panels: List[dict], out_path: Path, note: str = '',
                 max_cols: int = 4) -> Optional[Path]:
    """
    One scatter per panel. Each panel dict: df (with columns x, y, Arm),
    x, y, title, xlabel, ylabel, logx, rho, p, n (optional), colour_of,
    marker_of, label_of (Arm -> colour / marker / legend text).
    A legend of every condition shown sits under the grid.
    """
    panels = [pn for pn in panels if pn['df'] is not None and len(pn['df'])]
    if not panels:
        logger.warning(f"Scatter grid {Path(out_path).name} skipped: no points.")
        return None
    rows, cols = _grid(len(panels), max_cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.9 * cols, 2.5 * rows), squeeze=False)
    seen = {}
    for ax, pn in zip(axes.flat, panels):
        d = pn['df']
        for arm, sub in d.groupby(d['Arm'].fillna('ASP'), sort=False):
            colour, marker = pn['colour_of'](arm), pn['marker_of'](arm)
            h = ax.scatter(sub[pn['x']], sub[pn['y']], s=14, color=colour, marker=marker,
                           alpha=0.8, linewidths=0)
            seen.setdefault(pn['label_of'](arm), h)
        for axis, key, col in ((ax.xaxis, 'logx', pn['x']), (ax.yaxis, 'logy', pn['y'])):
            v = pd.to_numeric(d[col], errors='coerce')
            if pn.get(key) and (v > 0).all():
                (ax.set_xscale if axis is ax.xaxis else ax.set_yscale)('log')
                # a narrow log range otherwise labels every minor tick
                axis.set_minor_formatter(NullFormatter())
                axis.set_major_locator(LogLocator(numticks=4))
        rho, p = pn.get('rho', np.nan), pn.get('p', np.nan)
        txt = f"ρ = {rho:.2f}, {_p_text(p)}" if np.isfinite(rho) else "ρ n/a"
        ax.text(0.03, 0.97, f"{txt}\nn = {pn.get('n', len(d))}", transform=ax.transAxes,
                ha='left', va='top', fontsize=6.5)
        ax.text(0.5, 1.02, pn['title'], transform=ax.transAxes, ha='center', va='bottom', fontsize=7)
        ax.set_xlabel(pn['xlabel'], fontsize=7)
        ax.set_ylabel(pn['ylabel'], fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout()
    if seen:
        fig.legend(list(seen.values()), list(seen.keys()), loc='upper center',
                   bbox_to_anchor=(0.5, 0.0), ncol=min(len(seen), 5), frameon=False, fontsize=7)
    if note:
        fig.text(0.5, -0.04 if seen else 0.0, note, ha='center', va='top', fontsize=6.5)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out_path.name}")
    return out_path


def _arm_of_row(row) -> str:
    if row.get('Condition_Type') == 'ASP':
        return utils.asp_key(row.get('Pressure_Pa'))
    return utils.condition_key(row.get('Voltage_V'), row.get('Duration_label'), row.get('Pressure_Pa'))


def _arm_label(arm: str) -> str:
    from mfae.bulk.plots.actin_by_fate import _arm_label as lab
    return utils.asp_label(arm) if utils.is_asp_key(arm) else lab(arm)


def plot_parameter_correlation_scatter(mechanics_df: pd.DataFrame, output_dir: Path) -> Optional[Path]:
    """Supplementary to Parameter_correlation_matrix: the scatter of every pair.

    Same cells and the same ρ / BH-adjusted p as the matrix; points coloured
    and shaped by condition (no pulse, each pulse).
    """
    if mechanics_df is None or mechanics_df.empty:
        return None
    from mfae.bulk import mechanics as bm
    df = _gate_visco(mechanics_df[bm.passes_prepulse_and_uptake(mechanics_df)])
    tab = correlation_table(df)
    if tab.empty:
        return None
    df['Arm'] = df.apply(_arm_of_row, axis=1)
    treatment = bp.base_treatment(mechanics_df) or ''
    log_cols = {'PrePulse_E_Pa', 'PrePulse_E1_Pa', 'PrePulse_eta1_Pa_s',
                'PrePulse_eta2_Pa_s', 'PrePulse_Tau_s'}
    plain = dict(MATRIX_VARIABLES)
    plain.update({'PrePulse_E_Pa': r'$E$ (Pa)', 'PrePulse_E1_Pa': r'$E_1$ (Pa)',
                  'PrePulse_eta1_Pa_s': r'$\eta_1$ (Pa·s)', 'PrePulse_eta2_Pa_s': r'$\eta_2$ (Pa·s)',
                  'PrePulse_Tau_s': r'$\tau$ (s)', 'Max_Prot_length_PrePulse_um': 'Max. protrusion length (µm)',
                  'Cell_Body_Area_PrePulse_um2': r'Cell body area (µm$^2$)', 'F0_Body': 'Actin F0, body (ADU)'})
    panels = []
    for _, r in tab.iterrows():
        a, b = r['Var_A'], r['Var_B']
        d = df[[a, b, 'Arm']].apply(lambda c: pd.to_numeric(c, errors='coerce') if c.name != 'Arm' else c)
        d = d.dropna(subset=[a, b])
        panels.append(dict(df=d, x=a, y=b, title=f"{r['Label_B']} vs {r['Label_A']}",
                           xlabel=plain.get(a, a), ylabel=plain.get(b, b),
                           logx=a in log_cols, logy=b in log_cols,
                           rho=r['rho'], p=r['p_BH'], n=int(r['n']),
                           colour_of=lambda arm: utils.get_style_color(treatment, arm),
                           marker_of=utils.protocol_marker, label_of=_arm_label))
    return scatter_grid(panels, Path(output_dir) / "Parameter_correlation_scatter.pdf",
                        note="Spearman ρ and Benjamini-Hochberg-adjusted p, as in "
                             "Parameter_correlation_matrix; all cells pooled.", max_cols=5)


def plot_creep_rate_fits(grouped_data, mechanics_df: pd.DataFrame, output_dir: Path,
                         max_cols: int = 6) -> List[Path]:
    """Supplementary to Creep_rate_before_vs_after_pulse: every cell's fits.

    One figure per condition (no pulse, each pulse): the protrusion length
    around the pulse, the two fitted lines (before: dashed blue, after:
    solid red), both rates, R² and residual scatter. Every cell with both fits
    is shown; those left out of the summary figure (mechanics.creep_line_
    quality) are marked 'excluded' in red with the reason.
    """
    from mfae.bulk import mechanics as bm
    df = _creep_cohort(mechanics_df, gate=False)
    if df.empty:
        return []
    keep = {(f, int(t)): (r['Category'], r['Fate_Status'])
            for f, t, r in zip(df['Experiment_Folder'], df['Trap_ID'], df.to_dict('records'))}
    times = {}

    def control_t(meta):
        """Typical pulse time at this aspiration-only cell's pressure."""
        p = getattr(meta, 'pressure', None)
        k = utils.asp_key(p)
        if k not in times:
            times[k] = bm.typical_pulse_time(grouped_data, p)
        return times[k]

    cells = {}
    for traps in grouped_data.values():
        for trap in traps or []:
            meta = trap.metadata
            hit = keep.get((meta.full_path.name, int(trap.trap_id)))
            if hit is None:
                continue
            t = np.asarray(trap.protrusion_data.get('Time_s', []), dtype=float)
            y = np.asarray(trap.protrusion_data.get('Protrusion_Length_um', []), dtype=float)
            n = min(t.size, y.size)
            t, y = t[:n], y[:n]
            if n == 0:
                continue
            if 0 < meta.pulse_frame < n:
                ta = t - t[meta.pulse_frame]
            elif meta.condition_type == 'ASP' and control_t(meta):
                k = bm.entry_index(y)
                ta = t - (t[k] if k is not None else t[0]) - control_t(meta)
            else:
                continue
            fit = bm.creep_fits(ta, y)
            if fit:
                cells.setdefault(hit[0], []).append((meta, trap.trap_id, hit[1], ta, y, fit))
    written = []
    blue, red = utils.BLUE_TO_RED[0], utils.BLUE_TO_RED[-1]
    for cat in bp._prepulse_category_order(df):
        lst = cells.get(cat)
        if not lst:
            continue
        lst.sort(key=lambda c: (c[0].full_path.name, c[1]))
        rows, cols = _grid(len(lst), max_cols)
        fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 1.7 * rows), squeeze=False)
        for ax, (meta, tid, fate, ta, y, fit) in zip(axes.flat, lst):
            w = fit['window']
            m = (ta >= -w - 0.25 * w) & (ta <= bm.CREEP_SKIP_S + w + 0.25 * w)
            ax.plot(ta[m], y[m], color='0.6', lw=0.8)
            for (lo, hi), (k, b), colour, ls in (((-w, 0), fit['pre'], blue, '--'),
                                                 ((bm.CREEP_SKIP_S, bm.CREEP_SKIP_S + w), fit['post'], red, '-')):
                xx = np.array([lo, hi])
                ax.plot(xx, k * xx + b, color=colour, lw=1.5, ls=ls)
            ax.axvline(0, color='0.3', lw=0.6, ls=':')
            qp, qa = fit['pre_q'], fit['post_q']
            ax.text(0.03, 0.97, f"{fit['pre'][0]:.3f} → {fit['post'][0]:.3f} µm/s\n"
                                f"R² {qp['r2']:.2f} / {qa['r2']:.2f}, "
                                f"RMSE {qp['rmse']:.2f} / {qa['rmse']:.2f} µm",
                    transform=ax.transAxes, ha='left', va='top', fontsize=5.5)
            if not (qp['ok'] and qa['ok']):
                why = '; '.join(f"{s_}: {q_['reason']}" for s_, q_ in (('before', qp), ('after', qa))
                                if q_['reason'])
                ax.text(0.97, 0.03, f"excluded ({why})", transform=ax.transAxes, ha='right',
                        va='bottom', fontsize=5.5, color='red', fontweight='bold')
            ax.text(0.5, 1.02, f"{meta.date}, chip {meta.chip}, exp. {meta.experiment_number}, trap {tid}",
                    transform=ax.transAxes, ha='center', va='bottom', fontsize=5.5)
            ax.tick_params(labelsize=5)
        for ax in axes.flat[len(lst):]:
            ax.set_visible(False)
        for r in range(rows):
            axes[r, 0].set_ylabel('L (µm)', fontsize=6)
        for c in range(cols):
            axes[-1, c].set_xlabel('Time from pulse (s)', fontsize=6)
        fig.tight_layout()
        fig.text(0.5, -0.01, f"{cat}: straight lines before (dashed) and after (solid) the pulse, "
                             f"equal windows, first {bm.CREEP_SKIP_S:g} s after the pulse left out; "
                             f"'excluded' (not in the summary figure): gaps (< {bm.CREEP_MIN_COVERAGE:.0%} of frames), "
                             f"jump (> {bm.CREEP_MAX_JUMP_UM:g} µm between frames) or scatter "
                             f"(R² < {bm.CREEP_R2_FLOOR:g} and RMSE > {bm.CREEP_MAX_RMSE_UM:g} µm).",
                 ha='center', va='top', fontsize=6.5)
        arm = _arm_of_row(df[df['Category'] == cat].iloc[0])
        is_asp = utils.is_asp_key(arm)
        p = utils.asp_pressure(arm)
        tag = (f"aspiration_{p:g}Pa" if p is not None else 'aspiration') if is_asp else arm
        fate_tag = '' if is_asp else ('_' + ('ruptured' if '(Ruptured)' in cat else 'intact'))
        out = Path(output_dir) / f"Creep_rate_fits_per_cell_{tag}{fate_tag}.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches='tight')
        plt.close(fig)
        written.append(out)
        logger.info(f"  Saved: {out.name}")
    return written
