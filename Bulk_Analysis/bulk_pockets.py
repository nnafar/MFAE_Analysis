"""
bulk_pockets.py
===============
Electric-field comparison by pocket position.

The field across the chip is symmetric, so mirrored pockets see the same
field strength: 4 = 15, 5 = 14, 6 = 13, 7 = 12, 8 = 11, 9 = 10. The outer
pockets get the strongest field and the inner ones the weakest. This
script pools each mirrored pair and compares the same pair across voltages
(50 / 100 / 150 V), so a cell in pocket 4 at 50 V is compared directly with
cells in pocket 4 or 15 at 100 V and 150 V.

It uses exactly the same loading, cleaning and per-cell measurements as
bulk_conditions.py (protrusion slope around the pulse, body volume change,
actin change, PI uptake fit, pre-pulse stiffness), so the numbers match.
Only the grouping and the plots differ.

Run:   python bulk_pockets.py
Needs: bulk_conditions.py and the other bulk files in the same folder.

Output (Output/Bulk_Analysis_results/<date>/pockets/):
  Uptake_<Body|Prot>_around_pulse_by_pocket_pair.pdf
                                 the bulk_conditions uptake plot split by pocket
                                 pair: one panel per pair, one curve per voltage.
  Traces_by_pocket_pair.pdf      one column per pocket pair (outer -> inner),
                                 one row per signal, one colour per voltage.
                                 Thin lines = single cells, thick = mean.
  <family>_vs_pocket_pair.pdf    every measurement against pocket pair, one
                                 line per voltage (median, bars = IQR).
  <family>_vs_pocket_unpooled.pdf  same against the single pocket number
                                 (1-18), to check the two sides really match.
  <family>_vs_field.pdf          against field strength, only once
                                 FIELD_PER_VOLT below is filled in.
  pocket_cells.csv               every cell: pocket, pair, voltage, all metrics.
  pocket_stats.csv               per voltage: Spearman vs pair (outer -> inner);
                                 per pair: Kruskal-Wallis across voltages.
"""

import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import bulk_conditions as bc
import bulk_mechanics as bm
import thesis_figure_data as tfd

# =============================================================================
# SETTINGS
# =============================================================================
OUTPUT_ROOT = Path(r"C:\GitHub\MFAE_Analysis\Output")

# Which experiments to include (same meaning as in bulk_conditions.py).
# Aspiration-only folders have no field, so they are left out here.
CELL_TYPES: Optional[List[str]] = None
TREATMENTS: Optional[List[str]] = ["LifeAct"]
VOLTAGES:   Optional[List[int]] = [50, 100, 150]
DURATIONS:  Optional[List[str]] = ["1ms"]   # keep to one pulse length
DATES:      Optional[List[str]] = None

# Trap number -> pocket number.
# The pipeline numbers traps in the order you drew the ROIs (trap_01 is the
# first ROI), which is not necessarily the pocket number on the chip.
#  - If you always start at pocket 1 and select every pocket, trap = pocket
#    and POCKET_OFFSET = 0 is right.
#  - If you started at, say, pocket 4: POCKET_OFFSET = 3.
#  - Otherwise list them in Output/pocket_map.csv with columns
#    Experiment_Folder, Trap_ID, Pocket. Entries there override the offset.
POCKET_OFFSET = 0

# Mirrored pockets add up to this number (4 + 15 = 19), so mirror(p) = 19 - p.
MIRROR_SUM = 19

# Field strength per applied volt for each pair, from the simulations, keyed by
# the lower pocket number of the pair (e.g. 4 for 4/15). Units are up to you
# (e.g. V/cm per V). Leave None until known; once every pair present in the
# data has a value, the *_vs_field plots are made with E = voltage x value.
FIELD_PER_VOLT: Dict[int, Optional[float]] = {
    1: None, 2: None, 3: None, 4: None, 5: None, 6: None, 7: None, 8: None, 9: None,
}
FIELD_UNIT = "V/cm"

SPLIT_BY_FATE = True     # ruptured cells (_R) drawn dashed / open, kept out of medians
# =============================================================================

logger = logging.getLogger("bulk_pockets")
VOLT_CMAP = "Blues"


# -----------------------------------------------------------------------------
# Pocket bookkeeping
# -----------------------------------------------------------------------------

def load_pocket_map(root: Path) -> Dict[tuple, int]:
    f = Path(root) / "pocket_map.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    out = {(str(r.Experiment_Folder), int(r.Trap_ID)): int(r.Pocket) for r in df.itertuples(index=False)}
    logger.info(f"Loaded {len(out)} trap -> pocket entries from {f.name}")
    return out


def pocket_of(trap, pmap) -> int:
    return pmap.get((trap.metadata.full_path.name, trap.trap_id), trap.trap_id + POCKET_OFFSET)


def pair_of(pocket: int) -> int:
    """Lower pocket number of the mirrored pair (4 for both 4 and 15)."""
    return min(pocket, MIRROR_SUM - pocket)


def pair_label(pair: int) -> str:
    return f"P{pair}/P{MIRROR_SUM - pair}"


def voltage_colors(volts) -> Dict[int, str]:
    cmap = plt.get_cmap(VOLT_CMAP)
    volts = sorted(volts)
    if len(volts) == 1:
        return {volts[0]: matplotlib.colors.to_hex(cmap(0.8))}
    return {v: matplotlib.colors.to_hex(cmap(0.45 + 0.5 * i / (len(volts) - 1)))
            for i, v in enumerate(volts)}


def field_value(pair: int, volt: float) -> Optional[float]:
    k = FIELD_PER_VOLT.get(pair)
    return None if k is None else float(volt) * float(k)


# -----------------------------------------------------------------------------
# Per-cell measurements (computed by bulk_conditions, regrouped here)
# -----------------------------------------------------------------------------

def per_cell_metrics(by_group, by_key) -> pd.DataFrame:
    """Run the bulk_conditions measurements and return one long table:
    Experiment_Folder, Trap_ID, family, metric, value."""
    order = bc.group_order(by_group.keys())
    styles = bc.group_styles(order)
    grid = bc.common_grid(by_group)
    ref_t = bc.reference_pulse_time(by_group)
    durs = tfd.window_durations_from_bundle(by_key)
    mech = bm.run_all_mechanics(by_key, r_eff=bm.DEFAULT_R_EFF, C=bm.HALFSPACE_C,
                                r2_floor=bc.R2_FLOOR, global_asp_dur=durs["asp"],
                                global_pre_dur=durs["pre"], global_whole_dur=durs["whole"])
    label_of = {(t.metadata.full_path.name, t.trap_id): bc.group_label(t)
                for traps in by_group.values() for t in traps}
    mech["Group"] = [label_of.get((f, i)) for f, i in zip(mech["Experiment_Folder"], mech["Trap_ID"])]
    tables, summary = {}, []
    # The bulk_conditions plots are drawn to a scratch folder and discarded;
    # only their per-cell tables are kept.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        steps = {
            "slopes": lambda: bc.plots_protrusion(by_group, mech, tmp / "p", order, styles, grid, ref_t),
            "volume": lambda: bc.plots_relative_signal(by_group, tmp / "v", order, styles, grid, ref_t,
                                                       "uptake", {"Body": "Volume_Body_um3"},
                                                       "V/V_pre", "Volume", summary),
            "actin": lambda: bc.plots_relative_signal(by_group, tmp / "a", order, styles, grid, ref_t,
                                                      "actin", {"Body": "Actin_Body_Mean",
                                                                "Prot": "Actin_Prot_Mean"},
                                                      "I/I_pre", "Actin", summary),
            "uptake": lambda: bc.plots_uptake(by_group, tmp / "u", order, styles, grid, ref_t, summary),
        }
        for key, fn in steps.items():
            try:
                tables[key] = fn()
            except Exception as e:
                logger.error(f"{key} measurements failed: {e}", exc_info=True)
        plt.close("all")

    long = []

    def add(df, col, metric, family):
        if df is None or df.empty or col not in df.columns:
            return
        d = df[["Experiment_Folder", "Trap_ID", col]].dropna().rename(columns={col: "value"})
        d["metric"], d["family"] = metric, family
        long.append(d)

    sl = tables.get("slopes")
    if sl is not None and not sl.empty:
        sl = sl.assign(Slope_change=sl["Slope_post"] - sl["Slope_pre"])
        add(sl, "Slope_change", "Protrusion slope change, post − pre (µm/s)", "Protrusion")
        add(sl, "Slope_post", f"Protrusion slope, {bc.SLOPE_POST_S:.0f} s after pulse (µm/s)", "Protrusion")
    ok = mech[mech["PrePulse_Visco_R2_Flag"] == True]
    add(ok, "PrePulse_E_Pa", "E before pulse (Pa), control: no field yet", "Protrusion")
    for key, fam in (("volume", "Volume"), ("actin", "Actin")):
        df = tables.get(key)
        if df is None or df.empty:
            continue
        for reg, sub in df.groupby("Region"):
            for lo, hi in bc.VOLUME_WINDOWS_S:
                add(sub, f"{lo}-{hi}s", f"{reg} {fam.lower()} % change, {lo}-{hi} s", f"{fam}_{reg}")
    up = tables.get("uptake")
    if up is not None and not up.empty:
        for reg in bc.UPTAKE_REGIONS:
            sub = up[(up["Region"] == reg) & up["Fit_OK"]]
            add(sub, "Mono_tau_s", f"{reg} PI uptake τ (s)", "Uptake")
            add(sub, "Mono_A", f"{reg} PI plateau A (a.u.)", "Uptake")
    return pd.concat(long, ignore_index=True) if long else pd.DataFrame()


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------

SIGNALS = [
    # (row title, channel, column, mode)   mode: diff = y - pre, rel = y / pre
    ("Protrusion ΔL (µm)", "protrusion", "Protrusion_Length_um", "diff10"),
    ("Body volume V/V_pre", "uptake", "Volume_Body_um3", "rel"),
    ("Body actin I/I_pre", "actin", "Actin_Body_Mean", "rel"),
    ("Body PI I − I_pre (a.u.)", "uptake", "Body_Intensity", "diff"),
    ("Prot PI I − I_pre (a.u.)", "uptake", "Prot_Intensity", "diff"),
]


def _signal(tr, chan, col, mode):
    t0 = bc.pulse_time(tr)
    if t0 is None:
        return None
    t, y = bc.aligned_series(tr, chan, col, t0)
    if t is None or len(t) < 5:
        return None
    if mode == "diff10":
        base = bc.pre_mean(t, y, window=10.0)
        return None if base is None else (t, y - base)
    if mode == "rel":
        base = bc.pre_mean(t, y)
        return None if base is None or base <= 0 else (t, np.where(y > 0, y / base, np.nan))
    base = bc.pre_mean(t, y, positive=False)
    return None if base is None else (t, y - base)


def plot_traces_by_pair(cells: List[dict], out: Path, vcol, grid):
    pairs = sorted({c["pair"] for c in cells})          # 1 = outermost
    volts = sorted({c["voltage"] for c in cells})
    nr, nc = len(SIGNALS), len(pairs)
    fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc + 1.5, 1.8 * nr), squeeze=False,
                             sharex=True, sharey="row")
    for j, pr in enumerate(pairs):
        for i, (title, chan, col, mode) in enumerate(SIGNALS):
            ax = axes[i, j]
            for v in volts:
                sub = [c for c in cells if c["pair"] == pr and c["voltage"] == v]
                series = []
                for c in sub:
                    s = _signal(c["trap"], chan, col, mode)
                    if s is None:
                        continue
                    m = (s[0] >= grid[0]) & (s[0] <= grid[-1])
                    ax.plot(s[0][m], s[1][m], color=vcol[v], lw=0.5, alpha=0.6, marker="none",
                            ls="--" if c["ruptured"] else "-")
                    if not c["ruptured"]:
                        series.append(s)
                if len(series) >= 2:
                    M = bc.stack_on_grid(series, grid)
                    with np.errstate(all="ignore"):
                        mean = np.nanmean(M, axis=0)
                    mean[np.sum(np.isfinite(M), axis=0) < 2] = np.nan
                    ax.plot(grid, mean, color=vcol[v], lw=1.6, marker="none")
            ax.axvline(0, color="0.4", ls=":", lw=0.6)
            ax.axhline(1 if mode == "rel" else 0, color="0.7", lw=0.5)
            ax.tick_params(labelsize=6)
            if i == 0:
                n_by_v = ", ".join(f"{v}V:{sum(1 for c in cells if c['pair'] == pr and c['voltage'] == v)}"
                                   for v in volts)
                ax.set_title(f"{pair_label(pr)}\n(n {n_by_v})", fontsize=7)
            if j == 0:
                ax.set_ylabel(title, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time from pulse (s)", fontsize=7)
    handles = [plt.Line2D([], [], color=vcol[v], lw=2, label=f"{v} V") for v in volts]
    if SPLIT_BY_FATE:
        handles.append(plt.Line2D([], [], color="0.4", lw=0.8, ls="--", label="ruptured"))
    fig.legend(handles=handles, loc="center right", frameon=False, fontsize=7)
    fig.suptitle("Same pocket pair across voltages (outer pockets = strongest field, left)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1 - 1.2 / (2.3 * nc + 1.5), 0.97))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "Traces_by_pocket_pair.pdf")
    plt.close(fig)


def plot_uptake_by_pair(cells: List[dict], out: Path, vcol, grid):
    """
    Uptake_<region>_around_pulse, as in bulk_conditions, but one panel per
    pocket pair (outer -> inner) with one curve per voltage: I - I_pre per
    cell (thin), mean +/- SD per voltage (thick, shaded). Ruptured cells are
    drawn as their own dashed curve so they do not mix with intact ones.
    All panels share the y-axis so pairs can be compared directly.
    """
    pairs = sorted({c["pair"] for c in cells})
    volts = sorted({c["voltage"] for c in cells})
    for region in bc.UPTAKE_REGIONS:
        col = f"{region}_Intensity"
        nc = min(3, len(pairs)); nr = int(np.ceil(len(pairs) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc + 1.4, 2.6 * nr), squeeze=False,
                                 sharex=True, sharey=True)
        for a in axes.flat[len(pairs):]:
            a.axis("off")
        for a, pr in zip(axes.flat, pairs):
            for v in volts:
                for rup in (False, True):
                    sub = [c for c in cells if c["pair"] == pr and c["voltage"] == v
                           and c["ruptured"] == rup]
                    series = [s for s in (_signal(c["trap"], "uptake", col, "diff") for c in sub)
                              if s is not None]
                    if not series:
                        continue
                    ls = "--" if rup else "-"
                    M = bc.stack_on_grid(series, grid)
                    lab = f"{v} V{' (ruptured)' if rup else ''} (n={M.shape[0]})"
                    if M.shape[0] == 1:
                        # a single cell is its own curve, drawn at full weight
                        a.plot(grid, M[0], color=vcol[v], ls=ls, lw=1.2, marker="none", label=lab)
                        continue
                    for row in M:
                        a.plot(grid, row, color=vcol[v], ls=ls, lw=0.4, alpha=0.4, marker="none")
                    with np.errstate(all="ignore"):
                        mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
                    mu[np.sum(np.isfinite(M), 0) < 2] = np.nan
                    a.plot(grid, mu, color=vcol[v], ls=ls, lw=1.6, marker="none", label=lab)
                    a.fill_between(grid, mu - sd, mu + sd, color=vcol[v], alpha=0.15, lw=0)
            a.axvline(0, color="0.4", ls=":", lw=0.8)
            a.axhline(0, color="0.6", lw=0.6)
            a.set_title(pair_label(pr), fontsize=8)
            a.tick_params(labelsize=6)
            a.legend(frameon=False, fontsize=5, loc="upper left")
        for a in axes[-1]:
            a.set_xlabel("Time from pulse (s)", fontsize=7)
        for a in axes[:, 0]:
            a.set_ylabel(f"{region} PI: I − I_pre (a.u.)", fontsize=7)
        fig.suptitle(f"{region} PI uptake around the pulse, per pocket pair "
                     f"(outer = strongest field first)", fontsize=9, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"Uptake_{region}_around_pulse_by_pocket_pair.pdf")
        plt.close(fig)


def _metric_panels(data: pd.DataFrame, xcol: str, xticks, xticklabels, xlabel, vcol, path: Path,
                   stat_rows: Optional[list] = None, jitter=0.12):
    rng = np.random.default_rng(1)
    metrics = list(dict.fromkeys(data["metric"]))
    nc = min(3, len(metrics)); nr = int(np.ceil(len(metrics) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False)
    for a in axes.flat[len(metrics):]:
        a.axis("off")
    volts = sorted(data["voltage"].unique())
    offs = {v: (k - (len(volts) - 1) / 2) * jitter for k, v in enumerate(volts)}
    for a, metric in zip(axes.flat, metrics):
        md = data[data["metric"] == metric]
        for v in volts:
            sd = md[md["voltage"] == v]
            if sd.empty:
                continue
            x = sd[xcol].to_numpy(float) + offs[v]
            intact = ~sd["ruptured"].to_numpy(bool)
            a.scatter(x[intact] + rng.uniform(-jitter / 4, jitter / 4, intact.sum()),
                      sd["value"][intact], s=8, color=vcol[v], alpha=0.6, lw=0)
            if (~intact).any():
                a.scatter(x[~intact], sd["value"][~intact], s=10, facecolors="none",
                          edgecolors=vcol[v], linewidths=0.6, alpha=0.8)
            si = sd[intact]
            if not si.empty:
                agg = si.groupby(xcol)["value"].quantile([0.25, 0.5, 0.75]).unstack()
                a.errorbar(agg.index.to_numpy(float) + offs[v], agg[0.5],
                           yerr=[agg[0.5] - agg[0.25], agg[0.75] - agg[0.5]],
                           color=vcol[v], ls="-", marker="o", ms=3.5, capsize=2, lw=1.0, label=f"{v} V")
                if stat_rows is not None and si[xcol].nunique() >= 3 and len(si) >= 4:
                    rho, p = stats.spearmanr(si[xcol], si["value"])
                    stat_rows.append(dict(test=f"Spearman vs {xcol}", metric=metric,
                                          voltage=v, n_cells=len(si), rho=rho, p=p))
        if "%" in metric:
            a.axhline(0, color="0.7", lw=0.5)
        if xticks is not None:
            a.set_xticks(xticks); a.set_xticklabels(xticklabels, fontsize=6, rotation=30, ha="right")
        a.set_xlabel(xlabel, fontsize=7)
        a.set_title(metric, fontsize=7)
        a.tick_params(labelsize=6)
    axes.flat[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def pair_stats(data: pd.DataFrame) -> List[dict]:
    """Per pocket pair and metric: do the voltages differ? (intact cells)"""
    rows = []
    for (metric, pr), sd in data[~data["ruptured"]].groupby(["metric", "pair"]):
        groups = [g["value"].to_numpy() for _, g in sd.groupby("voltage")]
        if len(groups) >= 2 and all(len(g) >= 2 for g in groups):
            rows.append(dict(test="Kruskal across voltages", metric=metric, pair=pair_label(pr),
                             n_cells=len(sd), voltages=",".join(map(str, sorted(sd["voltage"].unique()))),
                             p=stats.kruskal(*groups)[1]))
    return rows


# -----------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        datefmt="%H:%M:%S")
    out = OUTPUT_ROOT / "Bulk_Analysis_results" / datetime.now().strftime("%y%m%d") / "pockets"
    out.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to: {out}")

    # same filters / fate split as bulk_conditions, set from here
    bc.CELL_TYPES, bc.TREATMENTS, bc.VOLTAGES = CELL_TYPES, TREATMENTS, VOLTAGES
    bc.DURATIONS, bc.DATES, bc.SPLIT_BY_FATE = DURATIONS, DATES, SPLIT_BY_FATE

    by_group, by_key = bc.load_groups(OUTPUT_ROOT)
    by_group = {k: v for k, v in by_group.items() if not bc.GROUP_INFO[k]["is_asp"]}
    by_key = {k: [t for t in v if t.metadata.condition_type == "EP"] for k, v in by_key.items()}
    by_key = {k: v for k, v in by_key.items() if v}
    if not by_group:
        logger.error("No EP experiments matched the SETTINGS filters.")
        return

    pmap = load_pocket_map(OUTPUT_ROOT)
    cells = []
    for lab, traps in by_group.items():
        for tr in traps:
            p = pocket_of(tr, pmap)
            cells.append(dict(trap=tr, Experiment_Folder=tr.metadata.full_path.name,
                              Trap_ID=tr.trap_id, pocket=p, pair=pair_of(p),
                              voltage=int(tr.metadata.voltage),
                              duration=tr.metadata.duration_label,
                              ruptured=bc.GROUP_INFO[lab]["ruptured"]))
    bad = [c for c in cells if not (1 <= c["pair"] <= MIRROR_SUM // 2)]
    if bad:
        logger.warning(f"{len(bad)} cells have a pocket outside 1-{MIRROR_SUM - 1}; check "
                       f"POCKET_OFFSET / pocket_map.csv. Left out.")
        cells = [c for c in cells if c not in bad]
    if len({c["duration"] for c in cells}) > 1:
        logger.warning("More than one pulse length included; set DURATIONS to compare like with like.")

    info = pd.DataFrame([{k: v for k, v in c.items() if k != "trap"} for c in cells])
    info["pair_label"] = info["pair"].map(pair_label)
    info["field"] = [field_value(p, v) for p, v in zip(info["pair"], info["voltage"])]
    logger.info("Cells per pocket pair and voltage:\n" +
                pd.crosstab(info["pair_label"], info["voltage"]).to_string())

    vcol = voltage_colors(info["voltage"].unique())
    grid = bc.common_grid(by_group)

    logger.info("--- Traces by pocket pair ---")
    try:
        plot_traces_by_pair(cells, out, vcol, grid)
    except Exception as e:
        logger.error(f"Trace plot failed: {e}", exc_info=True)
    try:
        plot_uptake_by_pair(cells, out, vcol, grid)
    except Exception as e:
        logger.error(f"Uptake-by-pair plot failed: {e}", exc_info=True)

    logger.info("--- Per-cell measurements (same as bulk_conditions) ---")
    long = per_cell_metrics(by_group, by_key)
    if long.empty:
        logger.error("No per-cell measurements; nothing more to plot.")
        return
    data = long.merge(info, on=["Experiment_Folder", "Trap_ID"], how="inner")
    wide = data.pivot_table(index=["Experiment_Folder", "Trap_ID"], columns="metric",
                            values="value", aggfunc="first").reset_index()
    info.merge(wide, on=["Experiment_Folder", "Trap_ID"], how="left") \
        .sort_values(["pair", "voltage", "pocket"]).to_csv(out / "pocket_cells.csv", index=False)

    pairs = sorted(info["pair"].unique())
    pockets = sorted(info["pocket"].unique())
    stat_rows = []
    for fam, fd in data.groupby("family", sort=False):
        _metric_panels(fd, "pair", pairs, [pair_label(p) for p in pairs],
                       "Pocket pair (outer = strongest field  →  inner = weakest)", vcol,
                       out / f"{fam}_vs_pocket_pair.pdf", stat_rows)
        _metric_panels(fd, "pocket", pockets, [str(p) for p in pockets],
                       "Pocket (mirrored pockets should match)", vcol,
                       out / f"{fam}_vs_pocket_unpooled.pdf")
    stat_rows += pair_stats(data)

    if info["field"].notna().all():
        logger.info("--- Plots against field strength ---")
        for fam, fd in data.groupby("family", sort=False):
            _metric_panels(fd, "field", None, None, f"Field strength ({FIELD_UNIT})", vcol,
                           out / f"{fam}_vs_field.pdf", jitter=0.0)
        fd = data[~data["ruptured"]]
        for metric, sd in fd.groupby("metric"):
            if sd["field"].nunique() >= 3 and len(sd) >= 4:
                rho, p = stats.spearmanr(sd["field"], sd["value"])
                stat_rows.append(dict(test="Spearman vs field (all voltages pooled)", metric=metric,
                                      n_cells=len(sd), rho=rho, p=p))
    else:
        missing = sorted(set(info.loc[info["field"].isna(), "pair"]))
        logger.info(f"FIELD_PER_VOLT not filled for pairs {[pair_label(p) for p in missing]}; "
                    f"skipping the field-strength plots.")

    pd.DataFrame(stat_rows).to_csv(out / "pocket_stats.csv", index=False)
    logger.info(f"=== Done. Results in {out} ===")


if __name__ == "__main__":
    main()