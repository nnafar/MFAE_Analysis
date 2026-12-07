# -*- coding: utf-8 -*-
"""
Viscoelastic fit of every cell before the pulse (bulk, 1_Mechanics).

The pre-pulse fits (PrePulse_* columns of mechanics_results_all_traps.csv,
summarised in Viscoelastic_parameters_before_pulse_by_condition.pdf) had no
per-cell figure, so they could not be checked. This draws, per cohort
(aspiration-only cells per treatment, each pulse condition per treatment),
one panel per cell: the protrusion length in the fit window and the best
model, with its name and R². Cells below the R² floor (not in the
superplot) get a red label. The fit is redone with the same window
(mechanics.prepulse_visco_window) and the same seeded fit, so it is the
fit in the table.

File: Viscoelastic_fit_per_cell_before_pulse_<cohort>.pdf, routed to the
cohort's before-pulse folder (Aspiration/ or <pulse>/).
"""

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from mfae.bulk import mechanics as bm
from mfae.bulk.plots.common import VISCO_MODEL_PALETTE

logger = logging.getLogger(__name__)

COLS = 5


def _cohort(meta) -> str:
    if meta.condition_type == 'ASP':
        return f"{meta.treatment}_aspiration"
    return f"{meta.treatment}_{meta.voltage}V_{meta.duration_label}"


def _target_dir(meta, out_all: Path, out_map: Dict) -> Path:
    key = 'ASP' if meta.condition_type == 'ASP' else meta.duration_label
    return Path(out_map.get(key, out_all)) if out_map else Path(out_all)


def plot_prepulse_visco_fit_panels(grouped_data: Dict, out_all: Path, out_map: Optional[Dict],
                                   r_eff: float, global_pre_dur: Optional[float],
                                   C: float = bm.HALFSPACE_C, r2_floor: float = 0.85) -> List[Path]:
    """One multipanel PDF per cohort with the pre-pulse viscoelastic fit of every cell."""
    cohorts: Dict[str, list] = {}
    for _key, traps in (grouped_data.items() if grouped_data is not None else []):
        for trap in traps or []:
            meta = trap.metadata
            if meta.condition_type not in ('ASP', 'EP'):
                continue
            pdat = trap.protrusion_data or {}
            if 'Time_s' not in pdat or 'Protrusion_Length_um' not in pdat:
                continue
            t, l = bm.prepulse_visco_window(pdat['Time_s'], pdat['Protrusion_Length_um'], meta, global_pre_dur)
            if t is None:
                continue
            cohorts.setdefault(_cohort(meta), []).append((trap, t, l))

    written: List[Path] = []
    for cohort, cells in sorted(cohorts.items()):
        cells.sort(key=lambda c: (c[0].metadata.full_path.name, c[0].trap_id))
        n = len(cells)
        rows = math.ceil(n / COLS)
        fig, axes = plt.subplots(rows, COLS, figsize=(3.4 * COLS, 2.6 * rows + 0.8), squeeze=False)
        axes = axes.ravel()
        exps = list(dict.fromkeys(c[0].metadata.full_path.name for c in cells))
        for ax, (trap, t, l) in zip(axes, cells):
            meta = trap.metadata
            is_ep = meta.condition_type == 'EP'
            t0 = t[0]
            visco = bm.fit_viscoelastic(t - t0, l, r_eff, meta.pressure, C)
            if is_ep:
                x_off = float(np.asarray(trap.protrusion_data['Time_s'], float)[meta.pulse_frame]) - t0
            else:
                x_off = 0.0
            tc, lc = bm._clean_trace(t - t0, l)
            ax.plot(tc - x_off, lc, 'o', color='black', ms=2, alpha=0.5)
            best = visco['best_model']
            if best is None:
                ax.text(0.97, 0.05, "fit failed", transform=ax.transAxes, ha='right', va='bottom',
                        color='red', fontsize=10)
            else:
                ts = np.linspace(0, (tc - tc[0])[-1], 200) + tc[0]
                curve = bm.visco_curve(best, visco['best_params'], ts - tc[0], r_eff, meta.pressure, C)
                colr = VISCO_MODEL_PALETTE.get(best, 'gray')
                if curve is not None:
                    ax.plot(ts - x_off, curve, color=colr, lw=2)
                r2 = visco['best_r2']
                ok = r2 is not None and r2 >= r2_floor
                ax.text(0.97, 0.05, f"{best}  R²={r2:.2f}" + ("" if ok else f" < {r2_floor}"),
                        transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
                        color=colr if ok else 'red', fontweight='bold')
            exp_no = exps.index(meta.full_path.name) + 1
            ax.set_title(f"Exp {exp_no} · Trap {trap.trap_id}", fontsize=11)
            ax.tick_params(labelsize=10)
        for ax in axes[n:]:
            ax.axis('off')
        handles = [mlines.Line2D([], [], color='black', marker='o', lw=0, ms=4, alpha=0.5, label='Data')]
        handles += [mlines.Line2D([], [], color=c, lw=2, label=m) for m, c in VISCO_MODEL_PALETTE.items()]
        fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, fontsize=11)
        is_asp = cohort.endswith('_aspiration')
        win = f", last {global_pre_dur:.0f} s" if global_pre_dur and not is_asp else (
            f", first {global_pre_dur:.0f} s" if global_pre_dur else "")
        fig.supxlabel(("Time from entry (s)" if is_asp else "Time to pulse (s)") + win, fontsize=12)
        fig.supylabel("Protrusion length (µm)", fontsize=12)
        # Key to the experiment numbers, one per line, below the panels
        # (at the top it ran under the legend).
        h_in = 2.6 * rows + 0.8
        key_h = 0.18 * len(exps) + 0.1
        fig.set_size_inches(3.4 * COLS, h_in + key_h)
        fig.text(0.01, 0.005, "\n".join(f"Exp {i + 1} = {e}" for i, e in enumerate(exps)),
                 fontsize=9, va='bottom', ha='left', color='0.35')
        fig.tight_layout(rect=(0.02, (key_h + 0.25) / (h_in + key_h), 1,
                               1 - 0.5 / (h_in + key_h)))
        target = _target_dir(cells[0][0].metadata, out_all, out_map or {})
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"Viscoelastic_fit_per_cell_before_pulse_{cohort}.pdf"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
        logger.info(f"Pre-pulse viscoelastic fits ({cohort}): {n} cells -> {path.name}")
    if not written:
        logger.info("Pre-pulse viscoelastic fits: no cell with a pre-pulse window of >= 15 frames.")
    return written
