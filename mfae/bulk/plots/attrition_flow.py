# -*- coding: utf-8 -*-
"""
Cell attrition as a flow (Sankey) figure: where the n of every plot comes from.

    condition  ->  outcome of loading            ->  viscoelastic fit
    (No pulse,     (intact, ruptured after the       (R² >= floor, R² < floor,
     50 V, 1 ms,    pulse, or the reason a cell       not fitted)
     ...)           was excluded)

Band width = number of cells. Bands keep the colour of their condition all the
way across, and every node is labelled with its name and count, so the figure
reads without colour. Excluded cells end at the middle column.

Written to 0_Tables/Cell_attrition_flow.pdf, next to attrition_per_experiment.csv
(the counts by experiment).
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

from mfae.bulk import utils

logger = logging.getLogger(__name__)

# loading outcome: attrition bucket / fate -> node label (top to bottom)
OUTCOMES: List[Tuple[str, str]] = [
    ('intact',             'Analysed: intact'),
    ('ruptured',           'Analysed: ruptured after the pulse'),
    ('ruptured_pre_pulse', 'Excluded: ruptured before the pulse'),
    ('not_viable',         'Excluded: not viable'),
    ('post_pulse_arrival', 'Excluded: arrived after the pulse'),
    ('detection_failure',  'Excluded: detection failure'),
]
ANALYSED = ('intact', 'ruptured')


def _fit_labels(r2_floor: float) -> List[Tuple[str, str]]:
    return [('pass', f'R² ≥ {r2_floor:g}'),
            ('fail', f'R² < {r2_floor:g}'),
            ('none', 'Not fitted (record too short)')]


def _pretty_ms(ms) -> str:
    ms = float(ms)
    if ms < 1:
        return f"{ms * 1000:g} µs"
    return f"{ms:g} ms"


def _condition_labels(frame: pd.DataFrame) -> pd.Series:
    """'No pulse' / '50 V, 1 ms', with the treatment and pressure added only when they differ."""
    several_treatments = frame['Treatment'].astype(str).nunique() > 1
    several_pressures = frame['Pressure_Pa'].nunique() > 1

    def one(r):
        if str(r['Condition_Type']).upper() == 'ASP':
            text = 'No pulse'
        else:
            text = f"{int(r['Voltage_V'])} V, {_pretty_ms(r['Duration_ms'])}"
        if several_pressures:
            text += f", {int(r['Pressure_Pa'])} Pa"
        if several_treatments:
            text = f"{r['Treatment']}: {text}"
        return text
    return frame.apply(one, axis=1)


def _condition_order(frame: pd.DataFrame) -> List[str]:
    keys = (frame.assign(_asp=frame['Condition_Type'].astype(str).str.upper() != 'ASP')
            .sort_values(['_order_t', '_asp', 'Voltage_V', 'Duration_ms', 'Pressure_Pa']))
    return list(dict.fromkeys(keys['Condition']))


def cell_table(attrition_df: pd.DataFrame, mechanics_df: pd.DataFrame,
               r2_floor: float = 0.85) -> pd.DataFrame:
    """
    One row per (condition, outcome, fit) with the number of cells:
    excluded cells from the attrition tally, analysed cells from the
    mechanics table (their fate and viscoelastic fit).
    """
    cols = ['Treatment', 'Condition_Type', 'Voltage_V', 'Duration_ms', 'Pressure_Pa']
    parts = []
    if attrition_df is not None and not attrition_df.empty:
        ex = attrition_df.melt(id_vars=cols, value_vars=[b for b, _ in OUTCOMES
                                                         if b not in ANALYSED and b in attrition_df],
                               var_name='Outcome', value_name='n')
        ex['Fit'] = ''
        parts.append(ex[cols + ['Outcome', 'Fit', 'n']])
    if mechanics_df is not None and not mechanics_df.empty:
        m = mechanics_df.copy()
        asp = m['Condition_Type'].astype(str).str.upper() == 'ASP'
        model = np.where(asp, m.get('Best_Model'), m.get('PrePulse_Best_Model'))
        flag = np.where(asp, m.get('Visco_R2_Flag'), m.get('PrePulse_Visco_R2_Flag'))
        fitted = pd.notna(pd.Series(model, index=m.index))
        passed = pd.Series(flag, index=m.index).fillna(False).astype(bool)
        m['Fit'] = np.where(~fitted, 'none', np.where(passed, 'pass', 'fail'))
        rupt = m['Fate_Status'].astype(str).str.lower().str.startswith('rupt')
        m['Outcome'] = np.where(rupt, 'ruptured', 'intact')
        m['n'] = 1
        parts.append(m[cols + ['Outcome', 'Fit', 'n']])
    if not parts:
        return pd.DataFrame(columns=cols + ['Outcome', 'Fit', 'n', 'Condition'])
    df = pd.concat(parts, ignore_index=True)
    df['Voltage_V'] = pd.to_numeric(df['Voltage_V'], errors='coerce').fillna(0)
    df['Duration_ms'] = pd.to_numeric(df['Duration_ms'], errors='coerce').fillna(0)
    df['Pressure_Pa'] = pd.to_numeric(df['Pressure_Pa'], errors='coerce').fillna(0)
    df = df.groupby(cols + ['Outcome', 'Fit'], as_index=False)['n'].sum()
    df = df[df['n'] > 0].copy()
    df['Condition'] = _condition_labels(df)
    order_t = {t: i for i, t in enumerate(utils.order_treatments(set(df['Treatment'].astype(str))))}
    df['_order_t'] = df['Treatment'].astype(str).map(order_t)
    return df


def _band(ax, x0, y0a, y0b, x1, y1a, y1b, colour, alpha=0.45):
    """A band from the slot (y0a..y0b) at x0 to the slot (y1a..y1b) at x1."""
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a),
             (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=colour, edgecolor='none',
                           alpha=alpha, zorder=1))


MIN_NODE_H = 0.08          # fraction of the column: room for a two-line label


def _stack(counts: Dict[str, int], order: List[str], total_h: float, gap: float):
    """
    Bottom/top of each node of a column, stacked top-down (y grows upward).
    Height is proportional to the count, but never below MIN_NODE_H, so a
    group of two cells still has room for its label.
    """
    present = [k for k in order if counts.get(k, 0) > 0]
    room = total_h - gap * max(len(present) - 1, 0)
    total = max(sum(counts[k] for k in present), 1)
    small: set = set()
    while True:                                   # the rest share what the small ones leave
        rest = sum(counts[k] for k in present if k not in small) or 1
        scale = (room - MIN_NODE_H * len(small)) / rest
        newly = {k for k in present if k not in small and counts[k] * scale < MIN_NODE_H}
        if not newly or len(small) + len(newly) >= len(present):
            break
        small |= newly
    pos, y = {}, total_h
    for k in present:
        h = MIN_NODE_H if k in small else counts[k] * scale
        if len(small) >= len(present):
            h = room * counts[k] / total
        pos[k] = (y - h, y)
        y -= h + gap
    return pos, scale


def plot_attrition_flow(attrition_df: pd.DataFrame, mechanics_df: pd.DataFrame,
                        out_path: Path, r2_floor: float = 0.85) -> Optional[Path]:
    """Draw the flow figure; returns its path (None when there are no cells)."""
    df = cell_table(attrition_df, mechanics_df, r2_floor)
    if df.empty:
        logger.warning("Attrition flow skipped: no cells.")
        return None
    conditions = _condition_order(df)
    outcome_keys = [k for k, _ in OUTCOMES]
    outcome_name = dict(OUTCOMES)
    fits = _fit_labels(r2_floor)
    fit_keys = [k for k, _ in fits]
    fit_name = dict(fits)

    # colours: the strong ends of the two palettes, one per condition (the
    # node labels name every condition, so colour is only a help to follow a band)
    strong = [utils.BLUE_TO_RED[0], utils.BLUE_TO_RED[-1], utils.PURPLE_TO_GREEN[0],
              utils.PURPLE_TO_GREEN[-1], utils.BLUE_TO_RED[1], utils.BLUE_TO_RED[-2],
              utils.PURPLE_TO_GREEN[1], utils.PURPLE_TO_GREEN[-2]]
    colour = {c: strong[i % len(strong)] for i, c in enumerate(conditions)}

    n_cond = df.groupby('Condition')['n'].sum().to_dict()
    n_out = df.groupby('Outcome')['n'].sum().to_dict()
    fitted = df[df['Outcome'].isin(ANALYSED)]
    n_fit = fitted.groupby('Fit')['n'].sum().to_dict()

    n_nodes = max(len(n_cond), len([k for k in outcome_keys if n_out.get(k)]), 3)
    height = max(2.6, 0.42 * n_nodes + 0.8)
    fig, ax = plt.subplots(figsize=(6.3, height))
    H, gap, node_w = 1.0, 0.035, 0.018
    xs = (0.0, 0.5, 1.0)
    pos_c, _ = _stack(n_cond, conditions, H, gap)
    pos_o, _ = _stack(n_out, outcome_keys, H, gap)
    # the fit column covers the analysed cells only: same scale as column 2
    analysed_h = sum(pos_o[k][1] - pos_o[k][0] for k in ANALYSED if k in pos_o)
    top_fit = max((pos_o[k][1] for k in ANALYSED if k in pos_o), default=H)
    pos_f, _ = _stack(n_fit, fit_keys, analysed_h + gap * (len(n_fit) - 1), gap)
    pos_f = {k: (a - (analysed_h + gap * (len(n_fit) - 1)) + top_fit,
                 b - (analysed_h + gap * (len(n_fit) - 1)) + top_fit) for k, (a, b) in pos_f.items()}

    # bands, condition by condition so a condition's bands line up
    fill_c = {k: v[1] for k, v in pos_c.items()}       # next free y (from the top)
    fill_o_in = {k: v[1] for k, v in pos_o.items()}
    fill_o_out = {k: v[1] for k, v in pos_o.items()}
    fill_f = {k: v[1] for k, v in pos_f.items()}
    unit_c = {k: (v[1] - v[0]) / n_cond[k] for k, v in pos_c.items()}
    unit_o = {k: (v[1] - v[0]) / n_out[k] for k, v in pos_o.items()}
    unit_f = {k: (v[1] - v[0]) / n_fit[k] for k, v in pos_f.items()}
    for o in outcome_keys:
        for c in conditions:
            n = df[(df['Condition'] == c) & (df['Outcome'] == o)]['n'].sum()
            if not n:
                continue
            h0, h1 = n * unit_c[c], n * unit_o[o]
            _band(ax, xs[0] + node_w, fill_c[c], fill_c[c] - h0,
                  xs[1], fill_o_in[o], fill_o_in[o] - h1, colour[c])
            fill_c[c] -= h0
            fill_o_in[o] -= h1
    for f in fit_keys:
        for o in ANALYSED:
            for c in conditions:
                n = fitted[(fitted['Condition'] == c) & (fitted['Outcome'] == o)
                           & (fitted['Fit'] == f)]['n'].sum()
                if not n:
                    continue
                h1, h2 = n * unit_o[o], n * unit_f[f]
                _band(ax, xs[1] + node_w, fill_o_out[o], fill_o_out[o] - h1,
                      xs[2], fill_f[f], fill_f[f] - h2, colour[c])
                fill_o_out[o] -= h1
                fill_f[f] -= h2

    def _label(x, a, b, text, n, ha, backed=False):
        tx = x - 0.015 if ha == 'right' else x + node_w + 0.012
        ax.add_patch(Rectangle((x, a), node_w, b - a, facecolor='0.15',
                               edgecolor='none', zorder=3))
        kw = dict(bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.6)) if backed else {}
        ax.text(tx, (a + b) / 2, f"{text}\n(n = {n})", ha=ha, va='center',
                fontsize=8, linespacing=1.1, zorder=4, **kw)

    for k, (a, b) in pos_c.items():
        ax.add_patch(Rectangle((xs[0], a), node_w, b - a, facecolor='0.15',
                               edgecolor='none', zorder=3))
        ax.text(xs[0] - 0.015, (a + b) / 2, f"{k}  (n = {n_cond[k]})", ha='right',
                va='center', fontsize=8, zorder=4)
    # middle labels sit just right of their node, on a white backing over the bands
    for k, (a, b) in pos_o.items():
        _label(xs[1], a, b, outcome_name[k], n_out[k], 'left', backed=True)
    for k, (a, b) in pos_f.items():
        _label(xs[2], a, b, fit_name[k], n_fit[k], 'left')

    for x, head in zip(xs, ('Condition', 'Cells', 'Viscoelastic fit')):
        ax.text(x + node_w / 2, H + 0.06, head, ha='center', va='bottom', fontsize=9)
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(min(v[0] for p in (pos_c, pos_o, pos_f) for v in p.values()) - 0.02, H + 0.12)
    ax.axis('off')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Saved attrition flow: {out_path.name}  ({int(df['n'].sum())} cells)")
    return out_path
