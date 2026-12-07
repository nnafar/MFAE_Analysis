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
      viscoelastic parameters and the cell size.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mfae.bulk import utils
from mfae.bulk.plots import common as bp

logger = logging.getLogger(__name__)

FATES = ('intact', 'ruptured_post')
FATE_LABEL = {'intact': 'Intact', 'ruptured_post': 'Ruptured'}
PL_R2_FLOOR = 0.80       # power-law fit quality for the whole-recording figure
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
        return utils.get_style_color(str(row['Treatment']), 'ASP'), utils.protocol_marker('ASP')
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
    Wilcoxon signed-rank test of after vs before within the panel.
    """
    df = _cohort(mechanics_df, ['Creep_Rate_Pre_um_s', 'Creep_Rate_Post_um_s'])
    if df.empty:
        logger.warning("Creep rate figure skipped: no cell has both creep rates.")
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
             f"{_skip_s():g} s after it (median window {np.nanmedian(win):.0f} s). "
             "Aspiration only: same windows around the typical pulse time.",
             ha='center', va='top', fontsize=7)
    fig.tight_layout()
    out = Path(output_dir) / "Creep_rate_before_vs_after_pulse.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out.name}")
    return out


def _skip_s() -> float:
    from mfae.bulk import mechanics as bm
    return bm.CREEP_SKIP_S


# --------------------------------------------------------------------------
# Q3: power law over the whole recording
# --------------------------------------------------------------------------
def plot_power_law_whole(mechanics_df: pd.DataFrame, output_dir: Path,
                         r2_floor: float = PL_R2_FLOOR) -> Optional[Path]:
    """SuperPlot of the power-law exponent b and prefactor a, condition x fate."""
    df = _cohort(mechanics_df, ['MI_Whole_PL_a', 'MI_Whole_PL_b', 'MI_Whole_PL_R2'])
    if df.empty:
        logger.warning("Power-law figure skipped: no whole-recording power-law fits.")
        return None
    df = df[df['MI_Whole_PL_R2'] >= r2_floor]
    if df.empty:
        logger.warning(f"Power-law figure skipped: no fit with R² ≥ {r2_floor}.")
        return None
    cats = bp._prepulse_category_order(df)
    pairs = []
    for i, c in enumerate(cats):
        if '(Intact)' in c and c.replace('(Intact)', '(Ruptured)') in cats:
            pairs.append((i, cats.index(c.replace('(Intact)', '(Ruptured)'))))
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
    ('Max_Prot_length_PrePulse_um',   'Max. protrusion length before pulse'),
    ('PrePulse_E_Pa',                 r'$E$'),
    ('PrePulse_E1_Pa',                r'$E_1$'),
    ('PrePulse_eta1_Pa_s',            r'$\eta_1$'),
    ('PrePulse_eta2_Pa_s',            r'$\eta_2$'),
    ('PrePulse_Tau_s',                r'$\tau$'),
    ('Cell_Body_Area_PrePulse_um2',   'Cell body area'),
    ('Cell_Body_Solidity',            'Cell body solidity'),
    ('F0_Body',                       'Actin F0 (body)'),
]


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


def plot_parameter_correlation_matrix(mechanics_df: pd.DataFrame, output_dir: Path) -> Optional[Path]:
    """Lower-triangle dot matrix of Spearman rho; filled dots: BH-adjusted p < 0.05.

    Pooled over aspiration-only and pulsed cells: every variable is measured
    before the pulse, so the pulse cannot have changed it.
    """
    if mechanics_df is None or mechanics_df.empty:
        return None
    df = mechanics_df.copy()
    if 'PrePulse_Visco_R2_Flag' in df.columns:
        bad = df['PrePulse_Visco_R2_Flag'] != True
        for c in ('PrePulse_E_Pa', 'PrePulse_E1_Pa', 'PrePulse_eta1_Pa_s',
                  'PrePulse_eta2_Pa_s', 'PrePulse_Tau_s'):
            if c in df.columns:
                df.loc[bad, c] = np.nan
    tab = correlation_table(df)
    if tab.empty or tab['rho'].notna().sum() == 0:
        logger.warning("Parameter correlation matrix skipped: too few cells.")
        return None
    labels = list(dict.fromkeys(list(tab['Label_A']) + list(tab['Label_B'])))
    idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    fig, ax = plt.subplots(figsize=(1.6 + 0.48 * n, 1.0 + 0.42 * n))
    neg, pos = utils.BLUE_TO_RED[0], utils.BLUE_TO_RED[-1]
    for i in range(n):
        ax.axhline(i, color='0.92', lw=0.6, zorder=0, xmax=(i + 0.5) / n)
        ax.axvline(i, color='0.92', lw=0.6, zorder=0, ymin=0, ymax=(n - 0.5 - i) / n)
    for _, r in tab.iterrows():
        if not np.isfinite(r['rho']):
            continue
        row, col = sorted((idx[r['Label_A']], idx[r['Label_B']]), reverse=True)
        colour = pos if r['rho'] >= 0 else neg
        filled = np.isfinite(r['p_BH']) and r['p_BH'] < MATRIX_ALPHA
        ax.scatter(col, row, s=max(abs(r['rho']), 0.03) * MATRIX_MAX_AREA,
                   facecolor=colour if filled else 'white', edgecolor=colour,
                   linewidth=1.2, zorder=3)
    ax.set_xticks(range(n - 1))
    ax.set_xticklabels(labels[:-1], rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(1, n))
    ax.set_yticklabels(labels[1:], fontsize=8)
    ax.set_xlim(-0.6, n - 1.4)
    ax.set_ylim(n - 0.4, 0.4)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    def _dot(face, edge, area, label):
        return mlines.Line2D([], [], ls='', marker='o', markersize=np.sqrt(area),
                             markerfacecolor=face, markeredgecolor=edge,
                             markeredgewidth=1.2, label=label)
    handles = [_dot('0.4', '0.4', v * MATRIX_MAX_AREA, f"|ρ| = {v:g}") for v in (0.2, 0.5, 0.8)]
    handles += [_dot(pos, pos, 60, 'positive'), _dot(neg, neg, 60, 'negative'),
                _dot('0.4', '0.4', 60, f'p < {MATRIX_ALPHA:g} (BH)'),
                _dot('white', '0.4', 60, 'not significant')]
    ax.legend(handles=handles, loc='upper right', bbox_to_anchor=(1.0, 1.0),
              frameon=False, fontsize=8, labelspacing=0.9, title='Spearman ρ', title_fontsize=8)
    out = Path(output_dir) / "Parameter_correlation_matrix.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    tab.to_csv(out.with_suffix('.csv'), index=False)
    logger.info(f"  Saved: {out.name}")
    return out


# --------------------------------------------------------------------------
# Q2: dye uptake per region (tip, protrusion, body pole, body)
# --------------------------------------------------------------------------
def _pulse_panels(grouped_data) -> List[tuple]:
    """(label, pulse key) of the pulses present, shortest and lowest voltage first."""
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
                                       include_voltage=True), k) for k in keys]


def plot_uptake_by_region(grouped_data, output_dir: Path, treatment: str) -> Optional[Path]:
    """Mean ± SEM dF/F0 per region, one panel per condition, intact cells.

    The first panel holds the aspiration-only cells of the same treatment,
    aligned to the typical pulse time, as the control.
    """
    from mfae.bulk import mechanics as bm
    from mfae.bulk.plots import dye_regions as dr
    control_t = bm.typical_pulse_time(grouped_data)
    panels = [(bp.format_condition_label(condition_type='ASP'), dr.ASP_PULSE)] + _pulse_panels(grouped_data)
    data = [(lab, dr.mean_region_traces(grouped_data, treatment, key, control_t=control_t))
            for lab, key in panels]
    data = [(lab, d) for lab, d in data if d]
    if not data or all(lab == panels[0][0] for lab, _ in data):
        logger.warning(f"Uptake by region skipped for {treatment}: no pulsed cells with dye traces.")
        return None
    rows, cols = _grid(len(data), 3)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.5 * rows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (lab, d) in zip(axes.flat, data):
        for R in dr.DYE_REGIONS:
            if R not in d:
                continue
            t, m, se, n = d[R]
            ax.plot(t, m, color=dr.REGION_COLORS[R], lw=1.4, label=dr.REGION_LABELS[R])
            ax.fill_between(t, m - se, m + se, color=dr.REGION_COLORS[R], alpha=0.18, lw=0)
        ax.axvline(0, color='0.5', lw=0.8, ls='--')
        n_cells = max(int(v[3].max()) for v in d.values())
        ax.text(0.03, 0.97, f"{lab}\n(n = {n_cells})", transform=ax.transAxes,
                ha='left', va='top', fontsize=8)
    axes.flat[len(data) - 1].legend(frameon=False, fontsize=7, loc='lower right')
    for ax in axes.flat[len(data):]:
        ax.set_visible(False)
    for r in range(rows):
        axes[r, 0].set_ylabel(r'Dye $\Delta F/F_0$')
    for c in range(cols):
        axes[-1, c].set_xlabel('Time from pulse (s)')
    fig.tight_layout()
    out = Path(output_dir) / f"Uptake_over_time_by_region_{treatment}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out.name}")
    return out


UPTAKE_FIT_R2_FLOOR = 0.85


def plot_uptake_fit_parameters(mechanics_df: pd.DataFrame, output_dir: Path,
                               treatment: str) -> Optional[Path]:
    """Fitted plateau A, time constant τ and share of bi-exponential fits, per region.

    Columns: tip, protrusion, body pole, body. Within a panel, one group per
    condition (aspiration-only control first, then each pulse; intact
    cells). τ is the amplitude-weighted mean when the bi-exponential won.
    Only fits with R² ≥ UPTAKE_FIT_R2_FLOOR are shown, except the plateau
    of the aspiration-only control, which is shown for every cell.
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
    fig, axes = plt.subplots(3, len(regions), figsize=(2.2 * len(regions) + 0.8, 7.2),
                             sharex=True, squeeze=False)
    xs = np.arange(len(cats))
    for j, R in enumerate(regions):
        A, tau = f'Uptake_{R}_dFF0_A', f'Uptake_{R}_dFF0_tau'
        model, r2 = f'Uptake_{R}_dFF0_Best_Model', f'Uptake_{R}_dFF0_R2'
        good = pd.to_numeric(df.get(r2), errors='coerce') >= UPTAKE_FIT_R2_FLOOR
        for i, (col, ylab) in enumerate(((A, r'Plateau $A$ ($\Delta F/F_0$)'), (tau, r'$\tau$ (s)'))):
            ax = axes[i, j]
            for x, cat in zip(xs, cats):
                # The control's plateau is shown whatever its R²: a flat
                # trace fits badly, and A near 0 is the point.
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
        ax = axes[2, j]
        shares, ns = [], []
        for cat in cats:
            m = df.loc[(df['Category'] == cat) & good, model].dropna()
            shares.append((m == 'Bi').mean() if len(m) else np.nan)
            ns.append(len(m))
        ax.bar(xs, shares, color='0.55', width=0.6)
        for x, s_, n_ in zip(xs, shares, ns):
            if n_:
                ax.text(x, (s_ if np.isfinite(s_) else 0) + 0.02, f"n={n_}", ha='center', va='bottom', fontsize=6)
        ax.set_ylim(0, 1.1)
        if j == 0:
            ax.set_ylabel('Bi-exponential\n(fraction of fits)')
        ax.set_xticks(xs)
        ax.set_xticklabels(cats, rotation=40, ha='right', fontsize=7)
        axes[0, j].text(0.5, 1.03, dr.REGION_LABELS[R], transform=axes[0, j].transAxes,
                        ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    out = Path(output_dir) / f"Uptake_fit_parameters_by_region_{treatment}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {out.name}")
    return out
