"""
Comparison of setups (e.g. symmetric vs asymmetric electric field) on
matched conditions only.

Each setup is analysed on its own (run.run_setup). Afterwards this module
reads every setup's results table (0_Tables/mechanics_results_all_traps.csv)
and keeps the pulsed cells whose condition (cell type, treatment, pressure,
voltage, pulse length) was measured in at least two setups. Only those are
compared, so a difference between setups is never a difference between
conditions. The aspiration-only controls are shared by all setups, so they
are left out.

Outputs in Bulk_Analysis_results/Setup_comparison/<YYMMDD>/:

  Setup_conditions.csv          every pulsed condition, cells per setup, matched or not
  Setup_comparison_stats.csv    per matched condition and quantity: n, median per
                                setup, p (Fisher for the ruptured fraction,
                                Mann-Whitney otherwise; Kruskal-Wallis for > 2 setups)
  Setup_comparison.pdf          one panel per quantity, setups side by side per
                                matched condition

With no matched condition only Setup_conditions.csv is written, and the log
says which conditions each setup has.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mfae.bulk import utils

logger = logging.getLogger(__name__)

RESULTS_TABLE = "mechanics_results_all_traps.csv"
FOLDER = "Setup_comparison"
KEY = ['Cell_Type', 'Treatment', 'Pressure_Pa', 'Voltage_V', 'Duration_label']
UPTAKE_R2_FLOOR = 0.85

# (column or derived name, axis label, cells used)
QUANTITIES = [
    ('Ruptured_fraction',  'Ruptured (fraction of cells)',          'all'),
    ('PrePulse_E_Pa',      r'$E$ before the pulse (Pa)',            'intact'),
    ('Creep_rate_change',  'Creep rate after − before (µm/s)',      'intact'),
    ('Uptake_Tip_dFF0_A',  r'Uptake plateau, tip ($\Delta F/F_0$)', 'intact'),
    ('Uptake_Prot_dFF0_A', r'Uptake plateau, protrusion',           'intact'),
    ('Uptake_Pole_dFF0_A', r'Uptake plateau, body pole',            'intact'),
    ('Uptake_Body_dFF0_A', r'Uptake plateau, body',                 'intact'),
]


def latest_full_run(setup_results: Path) -> Optional[Path]:
    """Newest full run (folder named YYMMDD, no parts suffix) of one setup."""
    runs = sorted(d for d in Path(setup_results).iterdir()
                  if d.is_dir() and re.fullmatch(r"\d{6}", d.name))
    return runs[-1] if runs else None


def load_setups(run_dirs: Dict[str, Path]) -> pd.DataFrame:
    """Pulsed cells of every setup, with a Setup column."""
    frames = []
    for setup, run_dir in run_dirs.items():
        hits = sorted(Path(run_dir).rglob(RESULTS_TABLE)) if run_dir else []
        if not hits:
            logger.warning(f"Setup comparison: no {RESULTS_TABLE} in {run_dir}; {setup} left out.")
            continue
        df = pd.read_csv(hits[0])
        df = df[df.get('Condition_Type', pd.Series(dtype=str)) == 'EP'].copy()
        df['Setup'] = setup
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # several cell types prefix the treatment ("MDAMB231 WT"); compare by the treatment alone
    df['Treatment'] = [str(t)[len(str(c)) + 1:] if str(t).startswith(f"{c} ") else str(t)
                       for c, t in zip(df['Cell_Type'], df['Treatment'])]
    return df


def condition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Cells per condition and setup; Matched = measured in at least two setups."""
    tab = (df.groupby(KEY + ['Setup']).size().unstack('Setup', fill_value=0).reset_index())
    setups = [c for c in tab.columns if c not in KEY]
    tab['Matched'] = (tab[setups] > 0).sum(axis=1) >= 2
    tab['Condition'] = [_label(r) for _, r in tab.iterrows()]
    return tab[['Condition'] + KEY + setups + ['Matched']]


def _label(r) -> str:
    return f"{r['Cell_Type']} {r['Treatment']}, {r['Voltage_V']:g} V, {r['Duration_label']}, {r['Pressure_Pa']:g} Pa"


def _values(sub: pd.DataFrame, qty: str, cells: str) -> np.ndarray:
    if qty == 'Ruptured_fraction':
        f = sub['Fate_Status'].isin(['intact', 'ruptured_post'])
        return (sub.loc[f, 'Fate_Status'] == 'ruptured_post').to_numpy(float)
    if cells == 'intact':
        sub = sub[sub['Fate_Status'] == 'intact']
    if qty == 'Creep_rate_change':
        if 'Creep_Rate_Post_um_s' not in sub or 'Creep_Rate_Pre_um_s' not in sub:
            return np.array([])
        if 'Creep_Fit_OK' in sub:   # same R² gate as the creep figure
            sub = sub[sub['Creep_Fit_OK'].fillna(False).astype(bool)]
        v = sub['Creep_Rate_Post_um_s'] - sub['Creep_Rate_Pre_um_s']
    elif qty not in sub:
        return np.array([])
    else:
        v = pd.to_numeric(sub[qty], errors='coerce')
        if qty == 'PrePulse_E_Pa' and 'PrePulse_Visco_R2_Flag' in sub:
            v = v[sub['PrePulse_Visco_R2_Flag'] == True]
        r2 = qty.replace('_A', '_R2')
        if qty.startswith('Uptake_') and r2 in sub:
            v = v[pd.to_numeric(sub[r2], errors='coerce') >= UPTAKE_R2_FLOOR]
    return pd.to_numeric(v, errors='coerce').dropna().to_numpy(float)


def _test(groups: List[np.ndarray], qty: str) -> float:
    groups = [g for g in groups if g.size]
    if len(groups) < 2:
        return np.nan
    try:
        if qty == 'Ruptured_fraction':
            table = [[int(g.sum()), int(g.size - g.sum())] for g in groups]
            if len(groups) == 2:
                return stats.fisher_exact(table)[1]
            return stats.chi2_contingency(table)[1]
        if min(g.size for g in groups) < 3:
            return np.nan
        if len(groups) == 2:
            return stats.mannwhitneyu(*groups, alternative='two-sided').pvalue
        return stats.kruskal(*groups).pvalue
    except ValueError:
        return np.nan


def compare(df: pd.DataFrame, out_dir: Path) -> Optional[Path]:
    """Write the condition table and, for matched conditions, the stats and the figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = condition_table(df)
    conds.to_csv(out_dir / "Setup_conditions.csv", index=False)
    setups = sorted(df['Setup'].unique())
    matched = conds[conds['Matched']]
    if matched.empty:
        for s in setups:
            have = conds.loc[conds[s] > 0, 'Condition'].tolist()
            logger.info(f"Setup comparison: {s} has {', '.join(have) or 'no pulsed condition'}.")
        logger.info("Setup comparison: no condition was measured in more than one setup, so "
                    f"nothing is compared yet (see {out_dir / 'Setup_conditions.csv'}).")
        return None

    recs = []
    for _, c in matched.iterrows():
        sel = np.ones(len(df), dtype=bool)
        for k in KEY:
            sel &= (df[k] == c[k]).to_numpy()
        sub = df[sel]
        for qty, ylab, cells in QUANTITIES:
            groups = [_values(sub[sub['Setup'] == s], qty, cells) for s in setups]
            if not any(g.size for g in groups):
                continue
            rec = dict(Condition=c['Condition'], Quantity=qty, p=_test(groups, qty))
            for s, g in zip(setups, groups):
                rec[f'n_{s}'] = g.size
                rec[f'{"fraction" if qty == "Ruptured_fraction" else "median"}_{s}'] = (
                    float(np.mean(g)) if qty == 'Ruptured_fraction' and g.size
                    else float(np.median(g)) if g.size else np.nan)
            recs.append(rec)
    st = pd.DataFrame(recs)
    st.to_csv(out_dir / "Setup_comparison_stats.csv", index=False)
    return _figure(df, matched, setups, out_dir)


def _figure(df, matched, setups, out_dir) -> Optional[Path]:
    qtys = [q for q in QUANTITIES if _values(df, q[0], q[2]).size]
    if not qtys:
        return None
    cols = min(len(qtys), 4)
    rows = int(np.ceil(len(qtys) / cols))
    w = max(2.6, 0.9 * len(matched) * len(setups) + 0.8)
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, 2.9 * rows), squeeze=False)
    colours = {s: c for s, c in zip(setups, [utils.BLUE_TO_RED[0], utils.BLUE_TO_RED[-1]]
                                     + list(utils.PURPLE_TO_GREEN))}
    rng = np.random.default_rng(0)
    width = 0.8 / len(setups)
    for ax, (qty, ylab, cells) in zip(axes.flat, qtys):
        for i, (_, c) in enumerate(matched.iterrows()):
            sel = np.ones(len(df), dtype=bool)
            for k in KEY:
                sel &= (df[k] == c[k]).to_numpy()
            sub = df[sel]
            groups = []
            for j, s in enumerate(setups):
                v = _values(sub[sub['Setup'] == s], qty, cells)
                groups.append(v)
                x = i + (j - (len(setups) - 1) / 2) * width
                if not v.size:
                    continue
                if qty == 'Ruptured_fraction':
                    ax.bar(x, v.mean(), width=width * 0.9, color=colours[s],
                           label=s if i == 0 else None)
                    ax.text(x, v.mean() + 0.02, f"{int(v.sum())}/{v.size}", ha='center',
                            va='bottom', fontsize=6)
                else:
                    ax.scatter(x + rng.uniform(-width / 4, width / 4, v.size), v, s=12,
                               color=colours[s], alpha=0.8, linewidths=0,
                               label=s if i == 0 else None)
                    ax.plot([x - width / 3, x + width / 3], [np.median(v)] * 2, color='black', lw=1.6)
            p = _test(groups, qty)
            if np.isfinite(p):
                ax.text(i, 1.0, 'p < 0.001' if p < 0.001 else f'p = {p:.3f}',
                        transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=7)
        ax.set_xticks(range(len(matched)))
        ax.set_xticklabels([c.split(', ', 1)[1] for c in matched['Condition']],
                           rotation=30, ha='right', fontsize=7)
        ax.set_xlim(-0.6, len(matched) - 0.4)
        ax.set_ylabel(ylab, fontsize=8)
        if qty == 'Ruptured_fraction':
            ax.set_ylim(0, 1.1)
    for ax in axes.flat[len(qtys):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(setups),
               loc='lower center', bbox_to_anchor=(0.5, 1.0))
    out = out_dir / "Setup_comparison.pdf"
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Setup comparison: {len(matched)} matched condition(s) -> {out}")
    return out


def run(run_dirs: Dict[str, Path], results_root: Path) -> Optional[Path]:
    """Compare the given setups' runs; results in <results_root>/Setup_comparison/<YYMMDD>/."""
    run_dirs = {s: d for s, d in run_dirs.items() if d is not None}
    if len(run_dirs) < 2:
        return None
    df = load_setups(run_dirs)
    if df.empty or df['Setup'].nunique() < 2:
        logger.info("Setup comparison skipped: fewer than two setups with pulsed cells.")
        return None
    from mfae.bulk.run import new_run_dir
    out_dir = new_run_dir(Path(results_root) / FOLDER)
    logger.info(f"\n{'#' * 60}\nSETUP COMPARISON: {', '.join(sorted(run_dirs))}\n{'#' * 60}")
    compare(df, out_dir)
    return out_dir
