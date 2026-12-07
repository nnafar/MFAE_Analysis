# -*- coding: utf-8 -*-
"""
Cell size and shape per cohort (bulk, 1_Mechanics).

Per trap, from mechanics_results_all_traps.csv (mfae/bulk/mechanics.py): the
median over the 10 frames before the pulse (aspiration-only cells: the last
10 frames) of

    Cell_Body_Area_um2        body mask area
    Cell_Prot_Area_um2        protrusion mask area
    Cell_Body_Solidity        body area / convex hull area (1 = convex)

Cohorts use the labels of the other pre-pulse SuperPlots: 'No pulse'
(aspiration-only), then each pulse with fate, e.g. '100 V, 5 ms (Intact)'.

Outputs (all in the same folder):
    Cell_body_area_by_condition.pdf          one SuperPlot per quantity
    Cell_protrusion_area_by_condition.pdf    (colour = experiment, shape = chip,
    Cell_body_solidity_by_condition.pdf       large markers = experiment means,
                                              bar = mean of experiment means +/- SEM,
                                              brackets = Mann-Whitney U between cohorts)
    Cell_size_and_solidity_per_trap.csv      one row per trap
    Cell_size_and_solidity_summary.csv/.tex  per cohort: cells, experiments,
                                              median [IQR], mean of experiment means +/- SEM
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mfae.bulk import utils
from mfae.bulk.plots import common as bp

logger = logging.getLogger(__name__)

# column, axis label, file stem, LaTeX name
QUANTITIES = (('Cell_Body_Area_um2', 'Body area (µm²)', 'Cell_body_area_by_condition', r'Body area ($\mu$m$^2$)'),
              ('Cell_Prot_Area_um2', 'Protrusion area (µm²)', 'Cell_protrusion_area_by_condition',
               r'Protrusion area ($\mu$m$^2$)'),
              ('Cell_Body_Solidity', 'Body solidity', 'Cell_body_solidity_by_condition', 'Body solidity'))
TABLE_STEM = 'Cell_size_and_solidity'


def cell_shape_table(mechanics_df: pd.DataFrame) -> pd.DataFrame:
    """One row per trap with a cohort label ('Category') and the size / shape columns present."""
    if mechanics_df is None or mechanics_df.empty:
        return pd.DataFrame()
    cols = [q[0] for q in QUANTITIES if q[0] in mechanics_df.columns]
    if not cols:
        return pd.DataFrame()
    df = mechanics_df[mechanics_df['Condition_Type'].isin(['ASP', 'EP'])].copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df[df[cols].notna().any(axis=1)]
    if df.empty:
        return df
    df['Category'] = df.apply(bp._prepulse_new_category_label, axis=1,
                              baseline=bp.asp_baseline_treatment(df))
    order = bp._prepulse_category_order(df)
    df['_order'] = df['Category'].map({c: i for i, c in enumerate(order)})
    df = df.sort_values(['_order', 'Experiment_Folder', 'Trap_ID']).drop(columns='_order')
    keep = [c for c in ('Experiment_Folder', 'Date', 'Trap_ID', 'Treatment', 'Condition_Type', 'Voltage_V',
                        'Duration_ms', 'Duration_label', 'Fate_Status', 'Category') if c in df.columns] + cols
    return df[keep].reset_index(drop=True)


def summary_table(table: pd.DataFrame) -> pd.DataFrame:
    """Per cohort and quantity: cells, experiments, median [IQR], mean of experiment means +/- SEM."""
    rows = []
    for cat in dict.fromkeys(table['Category']):
        g = table[table['Category'] == cat]
        for col, label, _stem, _tex in QUANTITIES:
            if col not in g.columns:
                continue
            v = g[[col, 'Experiment_Folder']].dropna()
            exp_means = v.groupby('Experiment_Folder')[col].mean().to_numpy()
            rows.append({
                'Cohort': cat, 'Quantity': label, 'Column': col,
                'N_cells': int(len(v)), 'N_experiments': int(exp_means.size),
                'Median': v[col].median() if len(v) else np.nan,
                'Q25': v[col].quantile(0.25) if len(v) else np.nan,
                'Q75': v[col].quantile(0.75) if len(v) else np.nan,
                'Mean_of_experiment_means': exp_means.mean() if exp_means.size else np.nan,
                'SEM_of_experiment_means': (exp_means.std(ddof=1) / np.sqrt(exp_means.size)
                                            if exp_means.size > 1 else np.nan),
            })
    return pd.DataFrame(rows)


def _fmt(x: float, solidity: bool) -> str:
    if not np.isfinite(x):
        return '--'
    return f"{x:.3f}" if solidity else f"{x:.0f}"


def summary_latex(summary: pd.DataFrame) -> str:
    """LaTeX table (booktabs): one row per cohort, median [IQR] per quantity, n cells (experiments)."""
    quants = [q for q in QUANTITIES if q[0] in set(summary['Column'])]
    lines = [r"\begin{tabular}{l" + "c" * (len(quants) + 1) + "}", r"\toprule",
             "Cohort & $n$ cells (experiments) & " + " & ".join(q[3] for q in quants) + r" \\",
             r"\midrule"]
    for cohort in dict.fromkeys(summary['Cohort']):
        g = summary[summary['Cohort'] == cohort].set_index('Column')
        n = int(g['N_cells'].max())
        n_exp = int(g['N_experiments'].max())
        cells = []
        for col, _label, _stem, _tex in quants:
            if col not in g.index or g.loc[col, 'N_cells'] == 0:
                cells.append('--')
                continue
            sol = col == 'Cell_Body_Solidity'
            r = g.loc[col]
            cells.append(f"{_fmt(r['Median'], sol)} [{_fmt(r['Q25'], sol)}, {_fmt(r['Q75'], sol)}]")
        name = str(cohort).replace('µ', r'$\mu$')
        lines.append(f"{name} & {n} ({n_exp}) & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% median [interquartile range] per cell; values: median of the 10 frames before the pulse",
              "% (aspiration-only cells: last 10 frames)", ""]
    return "\n".join(lines)


def _superplot(table: pd.DataFrame, col: str, ylabel: str, out_path: Path) -> Optional[Path]:
    df = table[table[col].notna()].copy()
    if df.empty:
        return None
    bp.apply_thesis_rcparams()
    df['Chip_ID'] = df['Experiment_Folder'].apply(bp.parse_chip_id)
    df['Date'] = pd.to_numeric(df['Date'], errors='coerce').fillna(0).astype(int)
    categories: List[str] = list(dict.fromkeys(df['Category']))
    date_colours, date_labels, chip_markers = bp._sp_build_style_maps(df)

    fig = plt.figure(figsize=(1.6 * len(categories) + 3.6, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[max(1.0, 0.55 * len(categories)), 0.6])
    ax, leg = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    bp._sp_render_panel(ax, df, col, categories, date_colours, chip_markers, False,
                        np.random.default_rng(42), mean_markersize=60)
    ax.set_ylabel(ylabel)
    if max(len(c) for c in categories) > 8:
        ax.tick_params(axis='x', rotation=20)
    for i, c in enumerate(categories):
        ax.text(i, 1.0, f"n={int((df['Category'] == c).sum())}", transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8)
    drawn = []
    for i in range(len(categories) - 1):
        a = df.loc[df['Category'] == categories[i], col].to_numpy()
        b = df.loc[df['Category'] == categories[i + 1], col].to_numpy()
        if len(a) < 2 or len(b) < 2:
            continue
        _stars, label, lw, _delta = bp._build_stat_label(a, b)
        if label is None:
            continue
        y_top = float(np.nanmax(np.concatenate([a, b])))
        for d_top in drawn:
            y_top = max(y_top, d_top)
        top = bp._add_bracket(ax, i, i + 1, y_top, label, lw=lw)
        if top is not None:
            drawn.append(top)
    leg.axis('off')
    handles = bp._sp_build_legend_handles(df, sorted(df['Chip_ID'].unique()), date_colours, date_labels,
                                          chip_markers)
    leg.legend(handles=handles, loc='center left', frameon=False, fontsize=9)
    fig.tight_layout()
    utils.save_plot_pdf(out_path, dpi=bp.SAVE_DPI)
    plt.close(fig)
    return out_path


def plot_cell_size_and_solidity(mechanics_df: pd.DataFrame, output_dir: Path) -> List[Path]:
    """One SuperPlot per quantity, the per-trap table and the summary as .csv and .tex."""
    table = cell_shape_table(mechanics_df)
    if table.empty:
        logger.info("Cell size and solidity: no area / solidity values; skipped.")
        return []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    table.to_csv(output_dir / f'{TABLE_STEM}_per_trap.csv', index=False)
    summary = summary_table(table)
    summary.to_csv(output_dir / f'{TABLE_STEM}_summary.csv', index=False)
    (output_dir / f'{TABLE_STEM}_summary.tex').write_text(summary_latex(summary), encoding='utf-8')
    written += [output_dir / f'{TABLE_STEM}_{s}' for s in ('per_trap.csv', 'summary.csv', 'summary.tex')]
    for col, label, stem, _tex in QUANTITIES:
        if col not in table.columns:
            continue
        try:
            p = _superplot(table, col, label, output_dir / f'{stem}.pdf')
            if p is not None:
                written.append(p)
        except Exception as e:
            logger.error(f"Cell size and solidity: {label} figure failed: {e}")
    logger.info(f"Cell size and solidity: {len(table)} cells, {len(written)} files -> {output_dir}")
    return written
