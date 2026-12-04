# -*- coding: utf-8 -*-
"""
Cell size and shape per cohort (bulk, 1_Mechanics).

Per trap, from mechanics_results_all_traps.csv (mfae/bulk/mechanics.py): the
median over the 10 frames before the pulse (aspiration-only cells: the last
10 frames) of

    Cell_Body_Area_um2        body mask area
    Cell_Prot_Area_um2        protrusion mask area
    Cell_Body_Solidity        body area / convex hull area (1 = convex)

Cohorts: aspiration-only cells per treatment, then each pulse condition per
treatment (before the pulse, so pulsed and aspiration-only cells are
compared in the same state). Writes Cell_size_and_solidity_by_condition.pdf
and .csv (one row per trap).
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

QUANTITIES = (('Cell_Body_Area_um2', 'Body area (µm²)'),
              ('Cell_Prot_Area_um2', 'Protrusion area (µm²)'),
              ('Cell_Body_Solidity', 'Body solidity'))
ASP_COLOR = '#0a1e3d'
PULSE_COLORS = ['#1065ab', '#3a93c3', '#d75f4c', '#f6a482', '#1b7837', '#762a83']


def _label(row) -> str:
    if row['Condition_Type'] == 'ASP':
        return f"{row['Treatment']}\naspiration"
    dur = row.get('Duration_label') or f"{row['Duration_ms']:g}ms"
    return f"{row['Treatment']}\n{row['Voltage_V']:g}V {dur}"


def cell_shape_table(mechanics_df: pd.DataFrame) -> pd.DataFrame:
    """One row per trap with a cohort label and the size / shape columns present."""
    if mechanics_df is None or mechanics_df.empty:
        return pd.DataFrame()
    cols = [c for c, _ in QUANTITIES if c in mechanics_df.columns]
    if not cols:
        return pd.DataFrame()
    df = mechanics_df[mechanics_df['Condition_Type'].isin(['ASP', 'EP'])].copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df[df[cols].notna().any(axis=1)]
    if df.empty:
        return df
    df['Cohort'] = df.apply(_label, axis=1)
    df['_asp'] = (df['Condition_Type'] != 'ASP').astype(int)
    df = df.sort_values(['_asp', 'Treatment', 'Voltage_V', 'Duration_ms'])
    keep = [c for c in ('Experiment_Folder', 'Trap_ID', 'Treatment', 'Condition_Type', 'Voltage_V',
                        'Duration_ms', 'Fate_Status', 'Cohort') if c in df.columns] + cols
    return df[keep].reset_index(drop=True)


def plot_cell_size_and_solidity(mechanics_df: pd.DataFrame, output_dir: Path) -> Optional[Path]:
    """Body area, protrusion area and body solidity per cohort (box + points, n on top)."""
    table = cell_shape_table(mechanics_df)
    if table.empty:
        logger.info("Cell size and solidity: no area / solidity values; skipped.")
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / 'Cell_size_and_solidity_by_condition.csv', index=False)

    cohorts: List[str] = list(dict.fromkeys(table['Cohort']))
    is_asp = {c: table.loc[table['Cohort'] == c, 'Condition_Type'].iloc[0] == 'ASP' for c in cohorts}
    colors, k = {}, 0
    for c in cohorts:
        if is_asp[c]:
            colors[c] = ASP_COLOR
        else:
            colors[c] = PULSE_COLORS[k % len(PULSE_COLORS)]
            k += 1
    quantities = [(c, lab) for c, lab in QUANTITIES if c in table.columns]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(quantities), figsize=(1.0 * len(cohorts) * len(quantities) + 1.5, 3.8),
                             squeeze=False, constrained_layout=True)
    for ax, (col, ylabel) in zip(axes[0], quantities):
        for i, c in enumerate(cohorts):
            v = table.loc[table['Cohort'] == c, col].dropna().to_numpy()
            if v.size == 0:
                continue
            ax.boxplot([v], positions=[i], widths=0.6, showfliers=False,
                       medianprops={'color': 'black'}, boxprops={'color': colors[c]},
                       whiskerprops={'color': colors[c]}, capprops={'color': colors[c]})
            ax.scatter(i + rng.uniform(-0.18, 0.18, v.size), v, s=10, color=colors[c],
                       alpha=0.7, linewidths=0, zorder=3)
            ax.text(i, 1.0, f"n={v.size}", transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=7)
        ax.set_xticks(range(len(cohorts)), cohorts, fontsize=8)
        ax.set_xlim(-0.6, len(cohorts) - 0.4)
        ax.set_ylabel(ylabel)
    fig.suptitle("Cell size and shape before the pulse (aspiration only: end of recording)")
    out = output_dir / 'Cell_size_and_solidity_by_condition.pdf'
    fig.savefig(out)
    plt.close(fig)
    return out
