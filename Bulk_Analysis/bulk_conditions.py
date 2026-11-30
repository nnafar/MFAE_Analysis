# -*- coding: utf-8 -*-
"""
bulk_conditions.py
==================
Bulk plots for ANY set of conditions (cell type, treatment, voltage, pulse
length), independent of the Chapter 3 thesis code.

Run from the Bulk_Analysis folder:

    python bulk_conditions.py

Edit the SETTINGS block below to choose the input folder and which
conditions to include.

What it makes (in Output/Bulk_Analysis_results/YYMMDD/conditions/):

  1_protrusion/   protrusion length from entry and around the pulse,
                  matched-window viscoelastic parameters (E, eta, tau),
                  protrusion slope just before vs just after the pulse
  2_volume/       cell body volume around the pulse, V(t)/V_pre, and the
                  % change in fixed windows after the pulse
  3_actin/        actin intensity around the pulse, I(t)/I_pre
  4_uptake/       PI uptake around the pulse (dF = I - I_pre), an
                  exponential fit per cell, A * (1 - exp(-t/tau)), giving
                  the uptake time constant tau (resealing time), plus a
                  QC page per condition showing every cell's fit
  5_voltage/      every measurement above against voltage, one line per
                  pulse length, with Spearman / Kruskal-Wallis trend tests
  conditions_mechanics.csv   one row per cell, all fitted values
  conditions_summary.csv     per-cell values used in the plots
  conditions_stats.csv       pairwise Mann-Whitney tests between conditions

Groups
------
Each condition is one group, e.g. "LifeAct 50V 1ms" or "LifeAct ASP".
With SPLIT_BY_FATE = True, EP cells tagged as ruptured ('_R' in the
detection CSV name, set manually) form their own group, drawn dashed.

Aspiration-only (ASP) cells have no pulse. In pulse-aligned plots they are
aligned at the median pulse time of the EP cells, so they show what happens
over the same period without a pulse (drift, bleaching, slow contraction).
"""

import logging
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import bulk_file_handling as bfh
import bulk_mechanics as bm
import thesis_figure_data as tfd
import bulk_utils as utils

# =============================================================================
# SETTINGS
# =============================================================================
OUTPUT_ROOT = Path(r"C:\GitHub\MFAE_Analysis\Output")

# Which conditions to include. None = everything found. Otherwise a list,
# e.g. TREATMENTS = ["LifeAct"], DURATIONS = ["1ms", "0ms"], VOLTAGES = [0, 50].
# Aspiration-only folders have voltage 0 and duration "0ms".
CELL_TYPES: Optional[List[str]] = None
TREATMENTS: Optional[List[str]] = None
VOLTAGES:   Optional[List[int]] = None
DURATIONS:  Optional[List[str]] = None
DATES:      Optional[List[str]] = None      # e.g. ["261114", "261119"]

SPLIT_BY_FATE = True          # separate group for cells tagged ruptured (_R)

# The frame number in the folder name ("frame300") as counted in ZEN, which
# starts at 1. Frame 300 is then row 299 of the CSVs. Set False if your
# pulse frame numbers already count from 0.
PULSE_FRAME_IS_ONE_BASED = True

PRE_WINDOW_S  = 60.0          # baseline window before the pulse (s)
POST_WINDOW_S = 600.0         # how long after the pulse the traces are drawn (s)
VOLUME_WINDOWS_S = [(0, 15), (15, 60), (60, 180), (180, 600)]   # % change windows
UPTAKE_FIT_MAX_S: Optional[float] = None   # cap the uptake fit window (None = full trace)
UPTAKE_REGIONS = ["Body", "Prot"]          # Body and/or Prot (protrusion)

# Protrusion slope just before vs just after the pulse. bulk_mechanics uses
# 5 s / 2 s, which is only 1-2 frames at ~3 s per frame, so it is redone here.
SLOPE_PRE_S  = 30.0           # fit window before the pulse (s)
SLOPE_POST_S = 15.0           # fit window after the pulse (s)

R2_FLOOR = 0.85               # minimum R2 for viscoelastic fits to be plotted
UPTAKE_R2_FLOOR = 0.85        # minimum R2 for an uptake fit to count
MAX_GAP_S = 30.0              # do not draw a line across gaps longer than this
                              # (gaps appear where bad points were cleaned out)
TRACE_QC_PAGES = True         # one page per group: raw vs cleaned protrusion per cell
# =============================================================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S')
logging.getLogger('fontTools').setLevel(logging.WARNING)
logger = logging.getLogger("bulk_conditions")

ASP_COLOR = "#1a243d"
EP_COLORS = ["#1065AB", "#D75F4C", "#5DA5D5", "#B31529", "#2ca02c", "#F6A482", "#7b4fa0"]


# =============================================================================
# 1. GROUPING
# =============================================================================

def base_label(meta: bfh.ExperimentMetadata) -> str:
    """Condition name without fate, e.g. 'LifeAct 50V 1ms' or 'LifeAct ASP'."""
    if meta.condition_type == "ASP":
        return f"{meta.treatment} ASP"
    return f"{meta.treatment} {meta.voltage}V {meta.duration_label}"


def group_label(trap: bfh.TrapData) -> str:
    lab = base_label(trap.metadata)
    if SPLIT_BY_FATE and trap.metadata.condition_type == "EP" and trap.fate_status == "ruptured_post":
        lab += " (ruptured)"
    return lab


def _keep(meta: bfh.ExperimentMetadata) -> bool:
    checks = [
        (CELL_TYPES, meta.cell_type), (TREATMENTS, meta.treatment),
        (VOLTAGES, meta.voltage), (DURATIONS, meta.duration_label), (DATES, meta.date),
    ]
    return all(allowed is None or value in allowed for allowed, value in checks)


def load_groups(root: Path):
    """Returns (by_condition, by_loader_key). by_condition maps group label -> traps."""
    loader = bfh.BulkDataLoader(str(root), channel_width_um=bm.CHANNEL_WIDTH_UM,
                                channel_height_um=bm.CHANNEL_HEIGHT_UM, r_eff_um=bm.DEFAULT_R_EFF)
    by_key: Dict[Tuple, List[bfh.TrapData]] = {}
    for key, traps in loader.iter_groups():
        kept = [t for t in traps if _keep(t.metadata)]
        if kept:
            by_key[key] = kept
    by_group: Dict[str, List[bfh.TrapData]] = {}
    for traps in by_key.values():
        for t in traps:
            lab = group_label(t)
            by_group.setdefault(lab, []).append(t)
            m = t.metadata
            GROUP_INFO[lab] = dict(
                treatment=m.treatment, is_asp=(m.condition_type == "ASP"),
                voltage=0 if m.condition_type == "ASP" else int(m.voltage),
                duration=m.duration_label, duration_ms=_dur_ms(m.duration_label),
                ruptured=lab.endswith("(ruptured)"))
    return by_group, by_key


# Filled by load_groups: group label -> treatment, voltage, duration, fate
GROUP_INFO: Dict[str, dict] = {}


def group_order(labels) -> List[str]:
    """ASP first, then EP by treatment, pulse length, voltage (low to high); intact before ruptured."""
    def key(lab):
        g = GROUP_INFO[lab]
        return (0 if g["is_asp"] else 1, g["treatment"], g["duration_ms"], g["voltage"], g["ruptured"])
    return sorted(labels, key=key)


def _dur_ms(label: str) -> float:
    s = str(label).lower()
    for unit, f in (("us", 1e-3), ("µs", 1e-3), ("ms", 1.0), ("s", 1e3)):
        if s.endswith(unit):
            try:
                return float(s[:-len(unit)]) * f
            except ValueError:
                return np.inf
    return np.inf


def group_styles(labels: List[str]) -> Dict[str, dict]:
    """
    ASP: dark navy. EP: one colour ramp per (treatment, pulse length), running
    from light (lowest voltage) to dark (highest voltage). Ruptured cells share
    the colour of their condition and are drawn dashed with open markers.
    """
    ramps = ["Blues", "Oranges", "Greens", "Purples", "Reds", "Greys"]
    families: Dict[Tuple, List[int]] = {}
    for lab in labels:
        g = GROUP_INFO[lab]
        if not g["is_asp"]:
            families.setdefault((g["treatment"], g["duration"]), [])
            if g["voltage"] not in families[(g["treatment"], g["duration"])]:
                families[(g["treatment"], g["duration"])].append(g["voltage"])
    fam_keys = sorted(families, key=lambda k: (k[0], _dur_ms(k[1])))
    styles = {}
    for lab in labels:
        g = GROUP_INFO[lab]
        if g["is_asp"]:
            color = ASP_COLOR
        else:
            fam = (g["treatment"], g["duration"])
            volts = sorted(families[fam])
            cmap = plt.get_cmap(ramps[fam_keys.index(fam) % len(ramps)])
            frac = 0.8 if len(volts) == 1 else 0.45 + 0.5 * volts.index(g["voltage"]) / (len(volts) - 1)
            color = matplotlib.colors.to_hex(cmap(frac))
        styles[lab] = dict(color=color, ls="--" if g["ruptured"] else "-")
    return styles


def family_color(treatment: str, duration: str, styles) -> str:
    """Darkest colour used for a (treatment, pulse length) family, for voltage plots."""
    cands = [(GROUP_INFO[l]["voltage"], st["color"]) for l, st in styles.items()
             if not GROUP_INFO[l]["is_asp"] and GROUP_INFO[l]["treatment"] == treatment
             and GROUP_INFO[l]["duration"] == duration]
    return max(cands)[1] if cands else "0.4"


# =============================================================================
# 2. TIME ALIGNMENT HELPERS
# =============================================================================

def pulse_index(meta: bfh.ExperimentMetadata) -> Optional[int]:
    if meta.condition_type != "EP" or meta.pulse_frame is None:
        return None
    return int(meta.pulse_frame) - (1 if PULSE_FRAME_IS_ONE_BASED else 0)


def pulse_time(trap: bfh.TrapData) -> Optional[float]:
    """Absolute pulse time (s), read from the protrusion time axis."""
    idx = pulse_index(trap.metadata)
    t = np.asarray(trap.protrusion_data.get("Time_s", []), float)
    if idx is None or not (0 <= idx < len(t)):
        return None
    return float(t[idx])


def reference_pulse_time(by_group) -> Optional[float]:
    """Median EP pulse time; used to align ASP controls."""
    times = [pulse_time(t) for traps in by_group.values() for t in traps]
    times = [x for x in times if x is not None]
    return float(np.median(times)) if times else None


def align_time(trap, ref_t: Optional[float]) -> Optional[float]:
    pt = pulse_time(trap)
    if pt is not None:
        return pt
    if trap.metadata.condition_type == "ASP":
        return ref_t
    return None


def channel(trap, name: str) -> Dict[str, np.ndarray]:
    return {"protrusion": trap.protrusion_data, "uptake": trap.uptake_data,
            "actin": trap.actin_data}[name] or {}


def aligned_series(trap, chan: str, col: str, t0: float):
    """(t - t0, values) using the channel's own time axis, finite points only."""
    d = channel(trap, chan)
    if col not in d or "Time_s" not in d:
        return None, None
    t = np.asarray(d["Time_s"], float)
    y = np.asarray(d[col], float)
    n = min(len(t), len(y))
    t, y = t[:n] - t0, y[:n]
    ok = np.isfinite(t) & np.isfinite(y)
    return t[ok], y[ok]


def pre_mean(t, y, window=PRE_WINDOW_S, positive=True) -> Optional[float]:
    m = (t < 0) & (t >= -window)
    if positive:
        m &= y > 0
    return float(np.mean(y[m])) if m.sum() >= 3 else None


def common_grid(by_group) -> np.ndarray:
    dts = []
    for traps in by_group.values():
        for tr in traps:
            t = np.asarray(tr.protrusion_data.get("Time_s", []), float)
            if len(t) > 2:
                dts.append(np.median(np.diff(t)))
    dt = float(np.median(dts)) if dts else 1.0
    return np.arange(-PRE_WINDOW_S, POST_WINDOW_S + dt / 2, dt)


def stack_on_grid(series, grid):
    rows = []
    for t, y in series:
        t = np.asarray(t, float); y = np.asarray(y, float)
        ok = np.isfinite(t) & np.isfinite(y)
        t, y = t[ok], y[ok]
        if len(t) >= 3:
            row = np.interp(grid, t, y, left=np.nan, right=np.nan)
            # blank grid points that fall inside a long gap in the data
            j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
            gap = t[j] - t[j - 1]
            row[gap > MAX_GAP_S] = np.nan
            rows.append(row)
    return np.vstack(rows) if rows else np.empty((0, len(grid)))


# =============================================================================
# 3. PLOTTING HELPERS
# =============================================================================

def _new_fig(w=5.0, h=3.2, nrows=1, ncols=1, **kw):
    utils.set_paper_style()
    return plt.subplots(nrows, ncols, figsize=(w, h), squeeze=False, **kw)


def plot_mean_traces(ax, curves: Dict[str, np.ndarray], grid, styles, show_cells=True,
                     mark_pulse=True):
    """Mean +/- SD per group, thin lines for individual cells."""
    for lab, M in curves.items():
        if M.shape[0] == 0:
            continue
        st = styles[lab]
        if show_cells:
            for row in M:
                ax.plot(grid, row, color=st["color"], ls=st["ls"], lw=0.3, alpha=0.25, marker="none")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
            n_t = np.sum(np.isfinite(M), 0)
        mu[n_t < max(2, 0.3 * M.shape[0])] = np.nan
        ax.plot(grid, mu, color=st["color"], ls=st["ls"], lw=1.4, marker="none",
                label=f"{lab} (n={M.shape[0]})")
        ax.fill_between(grid, mu - sd, mu + sd, color=st["color"], alpha=0.12, lw=0)
    if mark_pulse:
        ax.axvline(0, color="0.4", ls=":", lw=0.8)


def box_by_group(ax, df: pd.DataFrame, col: str, order, styles, log=False):
    data, labels, pos = [], [], []
    for i, lab in enumerate(order):
        v = df.loc[df["Group"] == lab, col].dropna().to_numpy(float)
        if log:
            v = v[v > 0]
        if len(v) == 0:
            continue
        data.append(v); labels.append(f"{lab}\n(n={len(v)})"); pos.append(len(pos))
    if not data:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color="0.5")
        return
    ax.boxplot(data, positions=pos, widths=0.55, showfliers=False,
               medianprops=dict(color="k", lw=1), boxprops=dict(lw=0.6),
               whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    rng = np.random.default_rng(0)
    for p, v, lab in zip(pos, data, [l.split("\n")[0] for l in labels]):
        st = styles[lab]
        face = "none" if st["ls"] == "--" else st["color"]
        ax.scatter(p + rng.uniform(-0.15, 0.15, len(v)), v, s=9, facecolors=face,
                   edgecolors=st["color"], linewidths=0.6, zorder=3)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    if log:
        ax.set_yscale("log")


def pairwise_stats(df: pd.DataFrame, cols: List[str], order) -> pd.DataFrame:
    rows = []
    for col in cols:
        if col not in df.columns:
            continue
        for a, b in combinations(order, 2):
            va = df.loc[df["Group"] == a, col].dropna().to_numpy(float)
            vb = df.loc[df["Group"] == b, col].dropna().to_numpy(float)
            if len(va) < 3 or len(vb) < 3:
                continue
            _, p = stats.mannwhitneyu(va, vb, alternative="two-sided")
            delta = ((va[:, None] > vb[None, :]).sum() - (va[:, None] < vb[None, :]).sum()) / (len(va) * len(vb))
            rows.append(dict(quantity=col, group_a=a, group_b=b, n_a=len(va), n_b=len(vb),
                             median_a=np.median(va), median_b=np.median(vb),
                             mannwhitney_p=p, cliffs_delta=delta))
    return pd.DataFrame(rows)


def _legend(ax):
    """Legend to the right of the axes, so it never covers the traces."""
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1.0))


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    utils.save_plot_pdf(path)
    plt.close(fig)


# =============================================================================
# 4. THE FOUR PLOT SETS
# =============================================================================

def plots_protrusion(by_group, mech: pd.DataFrame, out: Path, order, styles, grid, ref_t):
    # 4a. length from entry (first frame with L > 0)
    curves = {}
    for lab in order:
        series = []
        for tr in by_group[lab]:
            t = np.asarray(tr.protrusion_data.get("Time_s", []), float)
            L = np.asarray(tr.protrusion_data.get("Protrusion_Length_um", []), float)
            n = min(len(t), len(L)); t, L = t[:n], L[:n]
            entered = np.flatnonzero(np.isfinite(L) & (L > 0))
            if entered.size:
                series.append((t[entered[0]:] - t[entered[0]], L[entered[0]:]))
        tmax = max((np.nanmax(s[0]) for s in series), default=0)
        g = np.arange(0, tmax, np.median(np.diff(grid)))
        curves[lab] = (g, stack_on_grid(series, g))
    fig, ax = _new_fig(w=6.5)
    for lab, (g, M) in curves.items():
        if M.shape[0]:
            plot_mean_traces(ax[0, 0], {lab: M}, g, styles, mark_pulse=False)
    ax[0, 0].set_xlabel("Time from entry (s)"); ax[0, 0].set_ylabel("Protrusion length (µm)")
    _legend(ax[0, 0])
    save(fig, out / "Protrusion_from_entry.pdf")

    # 4b. change in length around the pulse
    curves = {}
    for lab in order:
        series = []
        for tr in by_group[lab]:
            t0 = align_time(tr, ref_t)
            if t0 is None:
                continue
            t, L = aligned_series(tr, "protrusion", "Protrusion_Length_um", t0)
            if t is None:
                continue
            base = pre_mean(t, L, window=10.0)
            if base is not None:
                series.append((t, L - base))
        curves[lab] = stack_on_grid(series, grid)
    fig, ax = _new_fig(w=6.5)
    plot_mean_traces(ax[0, 0], curves, grid, styles)
    ax[0, 0].axhline(0, color="0.6", lw=0.6)
    ax[0, 0].set_xlabel("Time from pulse (s)"); ax[0, 0].set_ylabel("ΔL from pre-pulse (µm)")
    _legend(ax[0, 0])
    save(fig, out / "Protrusion_around_pulse.pdf")

    # 4c. matched-window viscoelastic parameters (PrePulse_* fits: ASP and EP on the
    #     same window length, EP fitted before the pulse)
    ok = mech[(mech["PrePulse_Visco_R2_Flag"] == True)].copy()
    params = [("PrePulse_E_Pa", "E (Pa)", True), ("PrePulse_eta1_Pa_s", "η₁ (Pa·s)", True),
              ("PrePulse_eta2_Pa_s", "η₂ (Pa·s), Jeffreys/Burgers", True), ("PrePulse_Tau_s", "τ (s)", True)]
    fig, axes = _new_fig(w=9.0, h=3.4, ncols=4)
    for ax, (col, lab, lg) in zip(axes[0], params):
        box_by_group(ax, ok, col, order, styles, log=lg)
        ax.set_title(lab)
    fig.suptitle(f"Viscoelastic fit before the pulse (matched window, R² ≥ {R2_FLOOR})")
    save(fig, out / "Viscoelastic_parameters_prepulse.pdf")

    counts = ok.groupby(["Group", "PrePulse_Best_Model"]).size().unstack(fill_value=0)
    counts.to_csv(out / "best_model_counts.csv")

    # 4d. slope just before vs just after the pulse (EP only)
    rows = []
    for lab in order:
        for tr in by_group[lab]:
            t0 = pulse_time(tr)
            if t0 is None:
                continue
            t, L = aligned_series(tr, "protrusion", "Protrusion_Length_um", t0)
            if t is None:
                continue
            pre = (t >= -SLOPE_PRE_S) & (t < 0) & (L > 0)
            post = (t >= 0) & (t <= SLOPE_POST_S) & (L > 0)
            if pre.sum() >= 4 and post.sum() >= 4:
                rows.append(dict(Group=lab, Experiment_Folder=tr.metadata.full_path.name,
                                 Trap_ID=tr.trap_id,
                                 Slope_pre=np.polyfit(t[pre], L[pre], 1)[0],
                                 Slope_post=np.polyfit(t[post], L[post], 1)[0]))
    sl = pd.DataFrame(rows)
    if sl.empty:
        logger.warning("  No slopes: windows too short for the frame interval; raise SLOPE_PRE_S / SLOPE_POST_S.")
        return
    sl.to_csv(out / "protrusion_slopes.csv", index=False)
    ep_order = [g for g in order if g in set(sl["Group"])]
    fig, ax = _new_fig(w=max(3.5, 1.4 * len(ep_order) + 1.5), h=3.2)
    a = ax[0, 0]
    for i, lab in enumerate(ep_order):
        sub = sl[sl["Group"] == lab]
        st = styles[lab]
        for _, r in sub.iterrows():
            a.plot([2 * i, 2 * i + 0.8], [r.Slope_pre, r.Slope_post], color=st["color"],
                   ls=st["ls"], lw=0.5, alpha=0.7, marker="o", ms=2)
    a.axhline(0, color="0.6", lw=0.6)
    top = a.get_ylim()[1]
    for i, lab in enumerate(ep_order):
        sub = sl[sl["Group"] == lab]
        txt = f"n={len(sub)}"
        if len(sub) >= 5:
            txt += f"\nWilcoxon p={stats.wilcoxon(sub.Slope_pre, sub.Slope_post)[1]:.3g}"
        a.text(2 * i + 0.4, top, txt, ha="center", va="top", fontsize=6)
    a.set_xticks([x for i in range(len(ep_order)) for x in (2 * i, 2 * i + 0.8)])
    a.set_xticklabels([s for lab in ep_order for s in (f"{lab}\npre", "post")], rotation=30, ha="right")
    a.set_ylabel("Protrusion slope (µm/s)")
    a.set_title(f"{SLOPE_PRE_S:.0f} s before vs {SLOPE_POST_S:.0f} s after the pulse")
    save(fig, out / "Protrusion_slope_pre_vs_post.pdf")
    return sl


def _windowed_change(t, rel, windows):
    """Mean % change of rel (=X/X_pre) in each post-pulse window."""
    out = {}
    for lo, hi in windows:
        m = (t >= lo) & (t < hi)
        out[f"{lo}-{hi}s"] = float(100 * (np.mean(rel[m]) - 1)) if m.sum() >= 2 else np.nan
    return out


def plots_relative_signal(by_group, out: Path, order, styles, grid, ref_t,
                          chan: str, cols: Dict[str, str], ylabel: str, name: str,
                          summary_rows: list):
    """Shared logic for volume and actin: X(t)/X_pre around the pulse + windowed % change."""
    n_regions = len(cols)
    fig, axes = _new_fig(w=7.0, h=2.8 * n_regions, nrows=n_regions, sharex=True)
    win_rows = []
    missing = 0
    for ax, (region, col) in zip(axes[:, 0], cols.items()):
        curves = {}
        for lab in order:
            series = []
            for tr in by_group[lab]:
                t0 = align_time(tr, ref_t)
                if t0 is None:
                    continue
                t, y = aligned_series(tr, chan, col, t0)
                if t is None:
                    missing += 1
                    continue
                base = pre_mean(t, y)
                if base is None or base <= 0:
                    continue
                rel = np.where(y > 0, y / base, np.nan)
                series.append((t, rel))
                row = dict(Group=lab, Experiment_Folder=tr.metadata.full_path.name,
                           Trap_ID=tr.trap_id, Region=region, Signal=name, Pre_value=base)
                row.update(_windowed_change(t, rel, VOLUME_WINDOWS_S))
                win_rows.append(row)
            curves[lab] = stack_on_grid(series, grid)
        plot_mean_traces(ax, curves, grid, styles)
        ax.axhline(1, color="0.6", lw=0.6)
        ax.set_ylabel(f"{region}: {ylabel}")
        _legend(ax)
    axes[-1, 0].set_xlabel("Time from pulse (s)")
    if missing:
        logger.warning(f"  {name}: {missing} cells had no '{list(cols.values())}' column.")
    save(fig, out / f"{name}_around_pulse.pdf")

    wdf = pd.DataFrame(win_rows)
    if wdf.empty:
        return wdf
    wcols = [f"{lo}-{hi}s" for lo, hi in VOLUME_WINDOWS_S]
    for region in cols:
        sub = wdf[wdf["Region"] == region]
        fig, axes = _new_fig(w=2.4 * len(wcols), h=3.3, ncols=len(wcols), sharey=True)
        for ax, wc in zip(axes[0], wcols):
            box_by_group(ax, sub, wc, order, styles)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_title(f"{wc} after pulse")
        axes[0, 0].set_ylabel(f"{region} {name}: % change vs pre-pulse")
        save(fig, out / f"{name}_{region}_change_windows.pdf")
    summary_rows.append(wdf)
    return wdf


def plots_uptake(by_group, out: Path, order, styles, grid, ref_t, summary_rows: list):
    fit_rows = []
    for region in UPTAKE_REGIONS:
        col = f"{region}_Intensity"
        curves, fits_by_group = {}, {}
        for lab in order:
            series, fits = [], []
            for tr in by_group[lab]:
                t0 = align_time(tr, ref_t)
                if t0 is None:
                    continue
                t, y = aligned_series(tr, "uptake", col, t0)
                if t is None or len(t) < 10:
                    continue
                base = pre_mean(t, y, positive=False)
                if base is None:
                    continue
                series.append((t, y - base))
                if tr.metadata.condition_type != "EP":
                    continue
                keep = np.ones_like(t, bool) if UPTAKE_FIT_MAX_S is None else t <= UPTAKE_FIT_MAX_S
                f = bm.fit_exponential_uptake(t[keep], y[keep], pulse_time_s=0.0)
                fits.append((tr, t, y - base, f))
                fit_rows.append(dict(
                    Group=lab, Experiment_Folder=tr.metadata.full_path.name, Trap_ID=tr.trap_id,
                    Region=region, Best_Model=f["best_model"],
                    A=f["A"], tau_s=f["tau"], R2=f["r2"],
                    Mono_A=f["mono_A"], Mono_tau_s=f["mono_tau"], Mono_R2=f["mono_r2"],
                    Fit_OK=bool(f["mono_r2"] is not None and f["mono_r2"] >= UPTAKE_R2_FLOOR),
                ))
            curves[lab] = stack_on_grid(series, grid)
            fits_by_group[lab] = fits

        fig, ax = _new_fig(w=7.0, h=3.2)
        plot_mean_traces(ax[0, 0], curves, grid, styles)
        ax[0, 0].axhline(0, color="0.6", lw=0.6)
        ax[0, 0].set_xlabel("Time from pulse (s)")
        ax[0, 0].set_ylabel(f"{region} PI: I − I_pre (a.u.)")
        _legend(ax[0, 0])
        save(fig, out / f"Uptake_{region}_around_pulse.pdf")

        # QC: every cell's mono-exponential fit, one page per group
        for lab, fits in fits_by_group.items():
            if not fits:
                continue
            n = len(fits); nc = min(5, n); nr = int(np.ceil(n / nc))
            fig, axes = _new_fig(w=2.0 * nc, h=1.6 * nr, nrows=nr, ncols=nc)
            for a in axes.flat[n:]:
                a.axis("off")
            for a, (tr, t, dy, f) in zip(axes.flat, fits):
                m = (t >= -PRE_WINDOW_S) & (t <= POST_WINDOW_S)
                a.plot(t[m], dy[m], ".", ms=1.5, ls="none", color=styles[lab]["color"])
                if f["mono_tau"]:
                    tt = np.linspace(0, min(t.max(), POST_WINDOW_S), 200)
                    a.plot(tt, f["mono_A"] * (1 - np.exp(-tt / f["mono_tau"])), color="k", lw=0.8, marker="none")
                    a.set_title(f"T{tr.trap_id} τ={f['mono_tau']:.0f}s R²={f['mono_r2']:.2f}", fontsize=6)
                else:
                    a.set_title(f"T{tr.trap_id} fit failed", fontsize=6)
                a.axvline(0, color="0.5", ls=":", lw=0.5)
                a.tick_params(labelsize=5)
            fig.suptitle(f"{lab}: {region} PI uptake, mono-exponential fit")
            save(fig, out / "fit_QC" / f"Uptake_fits_{region}_{_safe(lab)}.pdf")

    fdf = pd.DataFrame(fit_rows)
    if fdf.empty:
        logger.warning("  No uptake fits (no EP cells with uptake data).")
        return fdf
    ep_order = [g for g in order if g in set(fdf["Group"])]
    for region in UPTAKE_REGIONS:
        sub = fdf[(fdf["Region"] == region) & fdf["Fit_OK"]]
        fig, axes = _new_fig(w=6.0, h=3.3, ncols=2)
        box_by_group(axes[0, 0], sub, "Mono_tau_s", ep_order, styles, log=True)
        axes[0, 0].set_title("Uptake time constant τ (s)")
        box_by_group(axes[0, 1], sub, "Mono_A", ep_order, styles)
        axes[0, 1].set_title("Uptake plateau A (a.u.)")
        fig.suptitle(f"{region}: A·(1 − e^(−t/τ)) fit, R² ≥ {UPTAKE_R2_FLOOR}")
        save(fig, out / f"Uptake_{region}_tau_and_plateau.pdf")
    summary_rows.append(fdf)
    return fdf


# =============================================================================
# 4b. EVERYTHING VS VOLTAGE
# =============================================================================

def plots_vs_voltage(tables: Dict[str, pd.DataFrame], mech: pd.DataFrame, out: Path, styles):
    """
    One panel per measurement, voltage on the x-axis. Each (treatment, pulse
    length) is one line through the per-voltage medians (bars = IQR), with the
    individual cells as points. ASP controls sit at 0 V where the measurement
    exists for them. Spearman rho (cells vs voltage) and Kruskal-Wallis across
    voltages are written per line to voltage_trend_stats.csv.
    """
    long = []

    def add(df, value_col, metric, family):
        if df is None or df.empty or value_col not in df.columns:
            return
        d = df[["Group", value_col]].dropna().rename(columns={value_col: "value"})
        d["metric"], d["family"] = metric, family
        long.append(d)

    up = tables.get("uptake")
    if up is not None and not up.empty:
        for reg in UPTAKE_REGIONS:
            sub = up[(up["Region"] == reg) & up["Fit_OK"]]
            add(sub, "Mono_tau_s", f"{reg} PI uptake τ (s)", "Uptake")
            add(sub, "Mono_A", f"{reg} PI plateau A (a.u.)", "Uptake")
    for key, fam in (("volume", "Volume"), ("actin", "Actin")):
        df = tables.get(key)
        if df is None or df.empty:
            continue
        for reg, sub in df.groupby("Region"):
            for lo, hi in VOLUME_WINDOWS_S:
                add(sub, f"{lo}-{hi}s", f"{reg} {fam.lower()} % change, {lo}-{hi} s",
                    f"{fam}_{reg}")
    sl = tables.get("slopes")
    if sl is not None and not sl.empty:
        sl = sl.assign(Slope_change=sl["Slope_post"] - sl["Slope_pre"])
        add(sl, "Slope_change", "Protrusion slope change, post − pre (µm/s)", "Protrusion")
    ok = mech[mech["PrePulse_Visco_R2_Flag"] == True]
    add(ok, "PrePulse_E_Pa", "E before pulse (Pa), should not depend on V", "Protrusion")
    if not long:
        logger.warning("  Nothing to plot against voltage.")
        return
    data = pd.concat(long, ignore_index=True)
    info = pd.DataFrame.from_dict(GROUP_INFO, orient="index")
    data = data.join(info, on="Group")

    volts_all = sorted(data["voltage"].unique())
    if len([v for v in volts_all if v > 0]) < 2:
        logger.info("  Only one EP voltage in the data; voltage plots still drawn, but no trend.")

    stat_rows = []
    rng = np.random.default_rng(1)
    for fam, fdat in data.groupby("family", sort=False):
        metrics = list(dict.fromkeys(fdat["metric"]))
        nc = min(4, len(metrics)); nr = int(np.ceil(len(metrics) / nc))
        fig, axes = _new_fig(w=2.6 * nc, h=2.5 * nr, nrows=nr, ncols=nc)
        for a in axes.flat[len(metrics):]:
            a.axis("off")
        for a, metric in zip(axes.flat, metrics):
            md = fdat[fdat["metric"] == metric]
            # ASP at 0 V
            asp = md[md["is_asp"]]
            if not asp.empty:
                a.scatter(rng.uniform(-1.5, 1.5, len(asp)), asp["value"], s=6, color=ASP_COLOR,
                          alpha=0.5, lw=0)
                q = asp["value"].quantile([0.25, 0.5, 0.75]).to_numpy()
                a.errorbar([0], [q[1]], yerr=[[q[1] - q[0]], [q[2] - q[1]]], color=ASP_COLOR,
                           marker="s", ms=4, capsize=2, lw=0.8, label="ASP")
            ep = md[~md["is_asp"]]
            for (treat, dur, rup), sd in ep.groupby(["treatment", "duration", "ruptured"]):
                color = family_color(treat, dur, styles)
                ls, face = ("--", "none") if rup else ("-", color)
                a.scatter(sd["voltage"] + rng.uniform(-1.5, 1.5, len(sd)), sd["value"], s=6,
                          facecolors=face, edgecolors=color, linewidths=0.4, alpha=0.6)
                agg = sd.groupby("voltage")["value"].quantile([0.25, 0.5, 0.75]).unstack()
                a.errorbar(agg.index, agg[0.5], yerr=[agg[0.5] - agg[0.25], agg[0.75] - agg[0.5]],
                           color=color, ls=ls, marker="o", ms=3.5, mfc=face, capsize=2, lw=1.0,
                           label=f"{treat} {dur}{' (ruptured)' if rup else ''}")
                if sd["voltage"].nunique() >= 2 and len(sd) >= 4:
                    rho, p_s = stats.spearmanr(sd["voltage"], sd["value"])
                    groups = [g["value"].to_numpy() for _, g in sd.groupby("voltage")]
                    p_kw = stats.kruskal(*groups)[1] if all(len(g) >= 2 for g in groups) else np.nan
                    stat_rows.append(dict(metric=metric, treatment=treat, duration=dur,
                                          ruptured=rup, n_cells=len(sd),
                                          voltages=",".join(map(str, sorted(sd["voltage"].unique()))),
                                          spearman_rho=rho, spearman_p=p_s, kruskal_p=p_kw))
            if "%" in metric:
                a.axhline(0, color="0.6", lw=0.6)
            a.set_xticks(volts_all)
            a.set_xticklabels(["ASP" if v == 0 else f"{v}" for v in volts_all])
            a.set_xlabel("Voltage (V)")
            a.set_title(metric, fontsize=7)
        axes.flat[0].legend(frameon=False, fontsize=6)
        save(fig, out / f"{fam}_vs_voltage.pdf")

    st = pd.DataFrame(stat_rows)
    st.to_csv(out / "voltage_trend_stats.csv", index=False)
    if not st.empty:
        logger.info("  Voltage trends (Spearman, cells):\n" +
                    st[["metric", "duration", "ruptured", "n_cells", "spearman_rho", "spearman_p"]]
                    .round(3).to_string(index=False))



def plots_trace_qc(by_group, out: Path, order, styles, chan="protrusion",
                   col="Protrusion_Length_um", ylabel="Protrusion length (µm)",
                   name="Protrusion"):
    """Per group, one panel per cell: raw protrusion length (grey) with the
    points the loader removed coloured by reason, and the kept trace on top.
    Use this to decide which cells to drop or to set a keep-window in
    Output/trace_windows.csv."""
    colors = {1: "#9e9e9e", 2: "#d62728", 3: "#ff7f0e", 4: "#9467bd", 5: "#17becf",
              6: "#8c564b"}
    rows = []
    for lab in order:
        traps = by_group[lab]
        if not traps:
            continue
        n = len(traps); nc = 4; nr = int(np.ceil(n / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.0 * nr), squeeze=False,
                                 sharex=True)
        for k, tr in enumerate(traps):
            ax = axes[k // nc, k % nc]
            d = channel(tr, chan)
            if col not in d:
                axes[k // nc, k % nc].axis("off"); continue
            t = np.asarray(d.get("Time_s", []), float)
            raw = np.asarray(d.get(f"{col}_raw", d.get(col, [])), float)
            L = np.asarray(d.get(col, []), float)
            why = d.get(f"{col}_Clean_Reason")
            if why is None and chan == "protrusion":
                why = d.get("Protrusion_Clean_Reason")
            why = np.zeros(len(L)) if why is None else np.asarray(why, float)
            m = min(len(t), len(raw), len(L), len(why))
            t, raw, L, why = t[:m], raw[:m], L[:m], why[:m]
            ax.plot(t, raw, color="0.8", lw=0.6, marker="none")
            for code, c in colors.items():
                sel = why == code
                if sel.any():
                    ax.plot(t[sel], raw[sel], ls="none", marker=".", ms=2.5, color=c,
                            label=bfh.CLEAN_REASONS[code])
            ax.plot(t, L, color=styles[lab]["color"], lw=1.0, marker="none")
            if np.isfinite(L).any():   # zoom on the kept trace; big spikes go off-scale
                lo, hi = np.nanmin(L), np.nanmax(L); pad = 0.5 * (hi - lo) + 1e-9
                ax.set_ylim(min(lo - pad, 0 if chan == "protrusion" else lo - pad), hi + pad)
            pt = pulse_time(tr)
            if pt is not None:
                ax.axvline(pt, color="k", ls=":", lw=0.6)
            kept = int(np.isfinite(L).sum()); entered = int((why > 0).sum() + kept)
            frac = kept / entered if entered else 0.0
            ax.set_title(f"{tr.metadata.full_path.name[:6]} trap {tr.trap_id}  ({frac:.0%} kept)",
                         fontsize=7)
            ax.tick_params(labelsize=6)
            rec = {"Group": lab, "Experiment_Folder": tr.metadata.full_path.name,
                   "Trap_ID": tr.trap_id, "Frames_after_entry": entered,
                   "Frames_kept": kept, "Fraction_kept": round(frac, 3)}
            for code, rname in bfh.CLEAN_REASONS.items():
                if code:
                    rec[f"Removed_{rname.replace(' ', '_')}"] = int((why == code).sum())
            rows.append(rec)
        for k in range(n, nr * nc):
            axes[k // nc, k % nc].axis("off")
        handles = [plt.Line2D([], [], ls="none", marker="o", ms=4, color=c, label=bfh.CLEAN_REASONS[k])
                   for k, c in colors.items()]
        fig.legend(handles=handles, loc="upper right", fontsize=7, ncol=6, frameon=False)
        fig.suptitle(f"{name} trace QC: {lab}", fontsize=9, x=0.01, ha="left")
        fig.supxlabel("Time (s)", fontsize=8); fig.supylabel(ylabel, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"TraceQC_{name}_{_safe(lab)}.pdf"); plt.close(fig)
    if rows:
        pd.DataFrame(rows).to_csv(out / f"trace_qc_summary_{name}.csv", index=False)


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s).strip("_")


# =============================================================================
# 5. MAIN
# =============================================================================

def main():
    out = OUTPUT_ROOT / "Bulk_Analysis_results" / datetime.now().strftime("%y%m%d") / "conditions"
    out.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to: {out}")

    by_group, by_key = load_groups(OUTPUT_ROOT)
    if not by_group:
        logger.error("No experiments matched the SETTINGS filters.")
        return
    order = group_order(by_group.keys())
    styles = group_styles(order)
    for g in order:
        logger.info(f"  {g}: {len(by_group[g])} cells")

    # Mechanics, with matched window lengths as in the thesis pipeline
    durs = tfd.window_durations_from_bundle(by_key)
    logger.info(f"Window durations: {durs}")
    mech = bm.run_all_mechanics(by_key, r_eff=bm.DEFAULT_R_EFF, C=bm.HALFSPACE_C,
                                r2_floor=R2_FLOOR, global_asp_dur=durs["asp"],
                                global_pre_dur=durs["pre"], global_whole_dur=durs["whole"])
    label_of = {(t.metadata.full_path.name, t.trap_id): group_label(t)
                for traps in by_group.values() for t in traps}
    mech["Group"] = [label_of.get((f, i)) for f, i in zip(mech["Experiment_Folder"], mech["Trap_ID"])]
    mech.to_csv(out / "conditions_mechanics.csv", index=False)

    grid = common_grid(by_group)
    ref_t = reference_pulse_time(by_group)
    if ref_t is not None:
        logger.info(f"ASP cells aligned at t = {ref_t:.1f} s (median EP pulse time).")

    if TRACE_QC_PAGES:
        logger.info("--- Protrusion trace QC pages ---")
        try:
            plots_trace_qc(by_group, out / "0_trace_qc", order, styles)
            for reg in UPTAKE_REGIONS:
                plots_trace_qc(by_group, out / "0_trace_qc", order, styles, chan="uptake",
                               col=f"{reg}_Intensity", ylabel=f"{reg} PI intensity (a.u.)",
                               name=f"Uptake_{reg}")
        except Exception as e:
            logger.error(f"Trace QC failed: {e}", exc_info=True)

    summary = []
    tables: Dict[str, pd.DataFrame] = {}
    steps = [
        ("slopes", "Protrusion", lambda: plots_protrusion(by_group, mech, out / "1_protrusion", order, styles, grid, ref_t)),
        ("volume", "Volume", lambda: plots_relative_signal(
            by_group, out / "2_volume", order, styles, grid, ref_t, "uptake",
            {"Body": "Volume_Body_um3"}, "V(t) / V_pre", "Volume", summary)),
        ("actin", "Actin", lambda: plots_relative_signal(
            by_group, out / "3_actin", order, styles, grid, ref_t, "actin",
            {"Body": "Actin_Body_Mean", "Prot": "Actin_Prot_Mean"}, "I(t) / I_pre", "Actin", summary)),
        ("uptake", "Uptake", lambda: plots_uptake(by_group, out / "4_uptake", order, styles, grid, ref_t, summary)),
    ]
    for key, name, fn in steps:
        logger.info(f"--- {name} plots ---")
        try:
            tables[key] = fn()
        except Exception as e:
            logger.error(f"{name} plots failed: {e}", exc_info=True)

    logger.info("--- Voltage plots ---")
    try:
        plots_vs_voltage(tables, mech, out / "5_voltage", styles)
    except Exception as e:
        logger.error(f"Voltage plots failed: {e}", exc_info=True)

    # Tables
    if summary:
        long = pd.concat(summary, ignore_index=True)
        long.to_csv(out / "conditions_summary.csv", index=False)
    stat_tables = [pairwise_stats(mech[mech["PrePulse_Visco_R2_Flag"] == True],
                                  ["PrePulse_E_Pa", "PrePulse_eta1_Pa_s", "PrePulse_Tau_s"], order)]
    for df in summary:
        if "Signal" in df.columns:
            for (sig, reg), sub in df.groupby(["Signal", "Region"]):
                t = pairwise_stats(sub, [f"{lo}-{hi}s" for lo, hi in VOLUME_WINDOWS_S], order)
                t.insert(0, "signal", f"{sig} {reg}")
                stat_tables.append(t)
        elif "Mono_tau_s" in df.columns:
            for reg, sub in df[df["Fit_OK"]].groupby("Region"):
                t = pairwise_stats(sub, ["Mono_tau_s", "Mono_A"], order)
                t.insert(0, "signal", f"Uptake {reg}")
                stat_tables.append(t)
    pd.concat(stat_tables, ignore_index=True).to_csv(out / "conditions_stats.csv", index=False)
    logger.info(f"=== Done. Results in {out} ===")


if __name__ == "__main__":
    main()