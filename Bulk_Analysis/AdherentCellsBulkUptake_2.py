#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PI Uptake — single-cell plots  [Step 2 of 2]
=============================================
Reads PI_uptake_per_cell.csv from Step 1 and makes:

  PI_cells_per_experiment.png  one panel per experiment: every cell as a thin
                               line, bold = mean ± SEM across cells
  PI_cells_per_voltage.png     one panel per voltage: every cell from every
                               experiment, bold = mean of the experiment means
                               ± SEM across experiments (n = experiments)
  PI_heatmap_per_experiment.png  cells × time, sorted by final uptake
  PI_final_uptake.png          final uptake per cell (dots) by voltage, with
                               the median of each experiment (diamonds)
  Area_per_voltage.png         relative cell area (A / A before pulse)
  PI_final_uptake_per_cell.csv the numbers behind PI_final_uptake.png

A second, identical set of plots with PI normalised to the background PI
(see MAKE_NORMALIZED_PLOTS) is saved in C_Analysis\\normalized_to_background\\.

Cells you mark as bad (suffix on their MFAE file name, see EXCLUDE_TAGS) are
left out of everything above.

  per_cell/Exp-01_50V/cell_003.png   one figure per cell, for troubleshooting:
      left    whole field (EGFP) with all outlines, this cell highlighted
      middle  zooms: EGFP + PI in the first and last frame, with the outline
              of that frame (orange) and the first-frame outline (white dashed)
      right   this cell's PI trace (other cells of the experiment in grey,
              experiment mean dashed) and its area over time

The summary plots only use the CSV. The per-cell plots also read 3 frames per
experiment from the TIFFs and need AdherentCellsBulkUptake_1.py in the same
folder (for BASE_DIR and the segmentation settings).
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
# One entry per dataset: (short name, the C_Analysis folder that Step 1 wrote).
# Run Step 1 once per dataset first, each with its own BASE_DIR / OUTPUT_DIR.
# The short name keeps experiments apart when both datasets number from 1 —
# experiments appear as "A1", "B3" etc. Optionally add a third item with the
# raw TIFF folder; otherwise <parent of C_Analysis>\B_rawdatatiff is used.
DATASETS = [
    ("A", r"D:\Sophie_Data\2026\MFAE\Bulk_40X_PI_Uptake_50V_75V_100V\C_Analysis"),
    ("B", r"D:\Sophie_Data\2026\MFAE\Bulk_40X_PI_Uptake_120V_140V_160V_240V_0V\C_Analysis"),
]

# Where the combined plots go.
OUTPUT_DIR = r"D:\Sophie_Data\2026\MFAE\Combined_Analysis"

# What to plot on the y axis:
#   "mean_pi_rel0"   PI − background, minus each cell's own pre-pulse level, so
#                    every cell starts at 0 and the plot shows only the increase
#   "mean_pi_bgsub"  PI − background, absolute (= MFAE Downstream_Intensity)
#   "mean_pi_norm"   ΔF/F0 (relative to each cell's own pre-pulse level)
PLOT_VALUE = "mean_pi_rel0"

# Which background to subtract from the PI signal:
#   "local"   a ring around each cell, measured again every frame — use this if
#             the background becomes patchy over the recording
#   "global"  one median over the whole field per frame
# "local" needs a Step 1 run from the version that writes mean_pi_bgsub_local;
# the script falls back to "global" with a message if the column is missing.
BACKGROUND = "local"

# Frames before the pulse averaged as each cell's starting level (I0). Used by
# "mean_pi_rel0" and by the background-normalised plots below.
PRE_PULSE_FRAMES  = 10

# How the bold summary line is calculated.
#   "median"  median, with the 25–75 percentile range as the band. Better when a
#             few cells respond strongly and most do not — the line then shows
#             what a typical cell does instead of being pulled up by responders.
#   "mean"    mean ± SEM
CENTRE = "median"

FINAL_WINDOW_S = 104.0  # "final uptake" = mean over the last N seconds (≈33 frames
                        # at 3.124 s/frame). Rescale if the frame interval changes.

# Set negative final values to 0 in PI_final_uptake.png (uptake cannot be
# negative, so a negative value is noise or a background mismatch). This does
# not move the medians, but it hides how much spread each condition has.
# Affects only that figure — never the CSV or any other plot.
CLIP_NEGATIVE_FINAL = True
MAX_TIME_S = 834.0     # only use data up to this many seconds after the pulse
                       # (≈267 frames at 3.124 s/frame; None = all)

# ── Second set of plots: PI normalised to the background ────────────────────
# Same plots again, saved in OUTPUT_DIR / NORMALIZED_SUBFOLDER, with
#   [ (F − B(t)) − (F − B)before pulse ] / (B0 − CAMERA_OFFSET)
# F = mean PI in the cell, B(t) = background PI (medium) in the same frame,
# B0 = the pre-pulse background of that experiment (one constant).
#   subtracting B(t)      removes the drift within a recording
#   subtracting the pre-pulse value   makes every cell start at 0
#   dividing by B0        corrects the scale between experiments: B is
#                         proportional to PI concentration × illumination ×
#                         exposure, the same factors that scale the cell signal
MAKE_NORMALIZED_PLOTS = True
NORMALIZED_SUBFOLDER  = "normalized_to_background"
CAMERA_OFFSET     = 0.0   # camera counts in complete darkness (often ~100). Check your
                          # camera; a wrong value scales all normalised numbers.
SUBTRACT_BASELINE = True  # True: start each cell at 0 (only the increase since the
                          # pulse). False: plain (F − B) / B.
PLOT_DPI       = 300

# ── Excluding cells ──────────────────────────────────────────────────────────
# Mark a cell as bad by renaming its MFAE file in C_Analysis\MFAE_format\Exp-XX\,
# adding a suffix that contains one of these words (not case-sensitive), e.g.
#   cell_006_detection_full_MASK.csv  →  cell_006_detection_full_MASK_exclude.csv
# Excluded cells are left out of all summary plots and of
# PI_final_uptake_per_cell.csv. Their per-cell figure is still made (marked
# EXCLUDED) so you can keep reviewing them.
EXCLUDE_TAGS = ["exclude", "pisignal", "poormask", "debris"]
# Note: a tag is matched as a substring of the suffix, so keep tags long enough
# to be unambiguous — "pi" would also match "_spike", "_tipped", "_pixel".

MAKE_SUMMARY_PLOTS   = True
MAKE_PER_CELL_PLOTS  = True
PER_CELL_EXPERIMENTS = None    # None = all, or a list of experiment keys as printed
                               # by the script, e.g. ["B_Exp-03_120V"]
ZOOM_UM              = 15.0    # minimum half-width of the zoom window (grows with cell size + drift)
PER_CELL_DPI         = 130

# Voltage colours (fixed order: blue, orange, aqua, yellow, magenta, green)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
HEATMAP_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# ─────────────────────────────────────────────────────────────────────────────
import re
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import matplotlib.patheffects as pe
from scipy import ndimage as ndi

Y_LABELS = {"mean_pi_rel0":  "ΔPI since pulse (a.u.)",
            "mean_pi_bgsub": "PI intensity − background (a.u.)",
            "pi_rel_bg":     ("ΔPI since pulse / pre-pulse background" if SUBTRACT_BASELINE
                              else "(PI − background) / pre-pulse background"),
            "mean_pi_norm":  "ΔF / F0"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False,
})


def vkey(v):
    return int(re.sub(r"\D", "", str(v)) or 0)


def darker(hex_color, f=0.65):
    return tuple(c * f for c in to_rgb(hex_color))


def grid_axes(n, sharey=False, w=5.0, h=3.6):
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows),
                             sharey=sharey, squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def summarise(wide: pd.DataFrame):
    """
    wide: index = time, columns = cells or experiments.
    Returns (centre, low, high) for the bold line and its band, following CENTRE.
    """
    if CENTRE == "median":
        return (wide.median(axis=1),
                wide.quantile(0.25, axis=1),
                wide.quantile(0.75, axis=1))
    m = wide.mean(axis=1)
    sem = wide.std(axis=1, ddof=1) / np.sqrt(wide.notna().sum(axis=1))
    return m, m - sem, m + sem


CENTRE_LABEL = {"median": "median", "mean": "mean"}[CENTRE]
BAND_LABEL   = {"median": "IQR", "mean": "SEM"}[CENTRE]


def mark_pulse(ax, y0=True):
    ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
    if y0:
        ax.axhline(0, color=MUTED, lw=0.6, zorder=1)


def save(fig, path, title):
    fig.suptitle(title, fontsize=12, fontweight="bold", color=TEXT, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path.name}")

# ─────────────────────────────────────────────────────────────────────────────

def pick_background(df: pd.DataFrame) -> pd.DataFrame:
    """Point mean_pi_bgsub / pi_background at the chosen background."""
    d = df.copy()
    if BACKGROUND == "local":
        if "mean_pi_bgsub_local" not in d.columns:
            print("NOTE: no local background in the CSV — using the global one. "
                  "Re-run Step 1 to get it.")
        else:
            d["mean_pi_bgsub"] = d["mean_pi_bgsub_local"]
            d["pi_background"] = d["pi_background_local"]
            print("Using the local (per-cell ring) background.")
    return d


def add_derived_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds, per cell:
      mean_pi_rel0  (F − B)(t) − (F − B) before pulse        — starts at 0
      pi_rel_bg     that, divided by B0 — the pre-pulse background of that
                    experiment, one constant per experiment
    """
    d = df.copy()
    # Baseline frames, worked out per row so each experiment gets its own window.
    # An experiment whose pulse_frame is 0 or negative (e.g. a sham run named
    # "pulseat0thframe") has no frames before the pulse — it then uses its own
    # first PRE_PULSE_FRAMES frames instead of ending up with NaN.
    pf = d["pulse_frame"]
    hi = pf.where(pf > 0, PRE_PULSE_FRAMES)
    lo = (hi - PRE_PULSE_FRAMES).clip(lower=0)
    pre = d[(d["frame"] >= lo) & (d["frame"] < hi)]
    odd = sorted(d.loc[pf <= 0, "experiment"].unique())
    if odd:
        print(f"NOTE: {', '.join(map(str, odd))} has no frames before the pulse — "
              f"using its first {PRE_PULSE_FRAMES} frames as the baseline. "
              f"Re-run Step 1 on it so t = 0 matches the pulsed experiments.")

    # each cell's own pre-pulse level
    base = pre.groupby(["experiment", "cell_id"])["mean_pi_bgsub"].mean().rename("_base")
    d = d.join(base, on=["experiment", "cell_id"])
    d["mean_pi_rel0"] = d["mean_pi_bgsub"] - d["_base"]

    # B0: the pre-pulse background, ONE constant per experiment. Dividing by
    # B(t) instead would feed the within-recording drift back in through the
    # denominator and shrink late timepoints.
    b0 = pre.groupby("experiment")["pi_background"].mean().rename("_b0")
    d = d.join(b0, on="experiment")
    d["pi_background_0"] = d["_b0"]

    denom = d["_b0"] - CAMERA_OFFSET
    sig = d["mean_pi_rel0"] if SUBTRACT_BASELINE else d["mean_pi_bgsub"]
    d["pi_rel_bg"] = sig / denom.where(denom > 0)
    return d.drop(columns=["_base", "_b0"])


def make_summary_plots(df, voltages, colors, out):
    out.mkdir(parents=True, exist_ok=True)
    plot_per_experiment(df, colors, out / "PI_cells_per_experiment.png")
    plot_per_voltage(df, voltages, colors, out / "PI_cells_per_voltage.png")
    plot_heatmaps(df, out / "PI_heatmap_per_experiment.png")
    fin = final_uptake(df)
    fin.to_csv(out / "PI_final_uptake_per_cell.csv", index=False)
    plot_final_uptake(fin, voltages, colors, out / "PI_final_uptake.png")
    if df["area_um2"].notna().any():
        plot_area(df, voltages, colors, out / "Area_per_voltage.png")


def find_excluded_cells() -> set:
    """{(experiment, cell_id)} for MFAE files whose name carries an exclude tag."""
    sets = dataset_entries()
    multi = len(sets) > 1
    excluded = set()
    for name, analysis, _ in sets:
        root = analysis / "MFAE_format"
        if not root.exists():
            continue
        for f in root.glob("Exp-*/cell_*.csv"):
            m_cell = re.match(r"cell_(\d+)_detection_full_MASK(.*)$", f.stem, re.IGNORECASE)
            if not m_cell:
                continue
            suffix = m_cell.group(2).lower()
            if suffix and any(t.lower() in suffix for t in EXCLUDE_TAGS):
                # the folder name IS the experiment key, e.g. "Exp-03_120V"
                key = (name + "_" + f.parent.name) if multi else f.parent.name
                excluded.add((key, int(m_cell.group(1))))
    return excluded


def dataset_entries():
    """[(name, analysis_dir, raw_dir), ...] from DATASETS."""
    out = []
    for i, d in enumerate(DATASETS):
        name, analysis = d[0], pathlib.Path(d[1])
        raw = pathlib.Path(d[2]) if len(d) > 2 else analysis.parent / "B_rawdatatiff"
        out.append((name, analysis, raw))
    return out


def load():
    """Reads every dataset's PI_uptake_per_cell.csv and stacks them."""
    sets = dataset_entries()
    multi = len(sets) > 1
    parts = []
    for i, (name, analysis, _) in enumerate(sets):
        csv = analysis / "PI_uptake_per_cell.csv"
        if not csv.exists():
            print(f"  WARNING: {csv} not found — dataset '{name}' skipped. "
                  f"Run Step 1 on it first.")
            continue
        d = pd.read_csv(csv, dtype={"experiment": str})
        d["dataset"] = name
        # The key for an experiment is exactly the folder tag Step 1 uses for
        # MFAE_format and segmentation: "Exp-03_120V". It includes the voltage,
        # so Experiment-3_120V and Experiment-03_0V stay apart even though both
        # carry the number 3.
        n = pd.to_numeric(d["experiment"], errors="coerce").fillna(0).astype(int)
        d["exp_num"] = n
        d["exp_tag"] = "Exp-" + n.map("{:02d}".format) + "_" + d["voltage"].astype(str)
        d["experiment"] = (name + "_" + d["exp_tag"]) if multi else d["exp_tag"]
        d["exp_order"] = i * 1000 + n
        prefix = f"{name} " if multi else ""
        d["exp_label"] = (prefix + "Exp-" + n.map("{:02d}".format)
                          + " (" + d["voltage"] + ")")
        parts.append(d)
        print(f"  {name}: {d['experiment'].nunique()} experiments, "
              f"voltages {sorted(d['voltage'].unique(), key=vkey)}  ← {analysis}")
    if not parts:
        raise SystemExit("No dataset CSVs found — check DATASETS.")
    df = pd.concat(parts, ignore_index=True)

    # The same experiment twice in one CSV (e.g. Step 1 re-ran it after the
    # folder was renamed) would break every pivot with an opaque error.
    dup = df.duplicated(subset=["experiment", "cell_id", "frame"], keep=False)
    if dup.any():
        bad = df.loc[dup].groupby("experiment")["folder"].unique()
        print("\n  WARNING: these experiments appear more than once:")
        for e, folders in bad.items():
            print(f"    {e}: " + ", ".join(map(str, folders)))
        df = df.drop_duplicates(subset=["experiment", "cell_id", "frame"], keep="last")
        print("  → kept the last copy of each. Tidy the CSV in Step 1's folder "
              "to make this permanent.\n")

    df["uid"] = df["experiment"] + "_" + df["cell_id"].astype(str)
    voltages = sorted(df["voltage"].unique(), key=vkey)
    colors = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(voltages)}
    print(f"Loaded {len(df):,} rows — {df['uid'].nunique()} cells, "
          f"{df['experiment'].nunique()} experiments, voltages {voltages}")
    return df, voltages, colors


def plot_per_experiment(df, colors, out):
    exps = df[["exp_label", "voltage", "experiment", "exp_order"]].drop_duplicates()
    exps = exps.iloc[sorted(range(len(exps)),
                            key=lambda i: (vkey(exps.iloc[i]["voltage"]),
                                           exps.iloc[i]["exp_order"]))]
    fig, axes = grid_axes(len(exps))
    for ax, (_, row) in zip(axes, exps.iterrows()):
        sub = df[df["exp_label"] == row["exp_label"]]
        wide = sub.pivot(index="timepoint_s", columns="cell_id", values=PLOT_VALUE)
        c = colors[row["voltage"]]
        ax.plot(wide.index, wide.values, color=c, lw=0.6, alpha=0.25, zorder=2)
        m, lo, hi = summarise(wide)
        ax.fill_between(m.index, lo, hi, color=c, alpha=0.3, lw=0, zorder=3)
        ax.plot(m.index, m, color=darker(c), lw=2, zorder=4)
        mark_pulse(ax)
        ax.set_title(f"{row['exp_label']}  ·  n = {wide.shape[1]} cells", color=TEXT)
        ax.set_xlabel("Time from pulse (s)")
        ax.set_ylabel(Y_LABELS[PLOT_VALUE])
    save(fig, out, f"PI uptake per experiment — thin lines = single cells, "
                   f"bold = {CENTRE_LABEL} across cells ({BAND_LABEL})")


def plot_per_voltage(df, voltages, colors, out):
    fig, axes = grid_axes(len(voltages), sharey=True)
    for ax, v in zip(axes, voltages):
        sub = df[df["voltage"] == v]
        c = colors[v]
        cells = sub.pivot(index="timepoint_s", columns="uid", values=PLOT_VALUE)
        ax.plot(cells.index, cells.values, color=c, lw=0.5, alpha=0.15, zorder=2)
        # mean of experiment means (each experiment counts once)
        exp_means = (sub.groupby(["timepoint_s", "experiment"])[PLOT_VALUE]
                        .agg(CENTRE).unstack("experiment"))
        m, lo, hi = summarise(exp_means)
        ax.fill_between(m.index, lo, hi, color=c, alpha=0.3, lw=0, zorder=3)
        ax.plot(m.index, m, color=darker(c), lw=2.2, zorder=4)
        mark_pulse(ax)
        n_exp = exp_means.shape[1]
        ax.set_title(f"{v}  ·  {cells.shape[1]} cells, {n_exp} experiment{'s' if n_exp != 1 else ''}",
                     color=TEXT)
        ax.set_xlabel("Time from pulse (s)")
        ax.set_ylabel(Y_LABELS[PLOT_VALUE])
    save(fig, out, f"PI uptake per voltage — thin = single cells, "
                   f"bold = {CENTRE_LABEL} across experiments ({BAND_LABEL})")


def plot_heatmaps(df, out):
    cmap = LinearSegmentedColormap.from_list("seq", HEATMAP_RAMP)
    labels = sorted(df["exp_label"].unique(),
                    key=lambda s: (vkey(re.search(r"\((.+)\)", s).group(1)), s))
    vmin, vmax = np.nanpercentile(df[PLOT_VALUE], [1, 99])
    fig, axes = grid_axes(len(labels), w=5.0, h=3.8)
    for ax, lab in zip(axes, labels):
        wide = df[df["exp_label"] == lab].pivot(index="cell_id", columns="timepoint_s",
                                                values=PLOT_VALUE)
        t = wide.columns.values
        final = wide.loc[:, t >= t.max() - FINAL_WINDOW_S].mean(axis=1)   # per cell
        wide = wide.loc[final.sort_values(ascending=False).index]
        im = ax.imshow(wide.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=[t.min(), t.max(), len(wide), 0], interpolation="nearest")
        ax.axvline(0, color="white", lw=1, ls="--")
        ax.grid(False)
        ax.set_title(f"{lab}  ·  {len(wide)} cells", color=TEXT)
        ax.set_xlabel("Time from pulse (s)")
        ax.set_ylabel("Cells (sorted by final uptake)")
        ax.set_yticks([])
    cb = fig.colorbar(im, ax=list(axes), shrink=0.8, pad=0.01)
    cb.set_label(Y_LABELS[PLOT_VALUE])
    fig.suptitle("PI uptake per cell — heatmap", fontsize=12, fontweight="bold",
                 color=TEXT, y=1.01)
    fig.savefig(out, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


def final_uptake(df):
    t_end = df.groupby("experiment")["timepoint_s"].transform("max")
    last = df[df["timepoint_s"] >= t_end - FINAL_WINDOW_S]
    return (last.groupby(["voltage", "experiment", "cell_id"])[PLOT_VALUE]
                .mean().rename("final_uptake").reset_index())


def plot_final_uptake(fin, voltages, colors, out):
    rng = np.random.default_rng(0)
    n_neg = int((fin["final_uptake"] < 0).sum())
    if CLIP_NEGATIVE_FINAL and n_neg:
        fin = fin.copy()
        fin["final_uptake"] = fin["final_uptake"].clip(lower=0)
        print(f"    {n_neg} negative cell value(s) drawn at 0 (medians unchanged)")
    fig, ax = plt.subplots(figsize=(1.6 * len(voltages) + 2, 4.2))
    for i, v in enumerate(voltages):
        sub = fin[fin["voltage"] == v]
        x = i + rng.uniform(-0.18, 0.18, len(sub))
        ax.scatter(x, sub["final_uptake"], s=10, color=colors[v], alpha=0.45,
                   lw=0, zorder=2)
        meds = sub.groupby("experiment")["final_uptake"].median()
        ax.scatter(np.full(len(meds), i + 0.32), meds, marker="D", s=36,
                   color=darker(colors[v]), edgecolor="white", lw=1, zorder=3)
        ax.hlines(sub["final_uptake"].median(), i - 0.25, i + 0.25, color=TEXT, lw=1.5, zorder=4)
    ax.set_xticks(range(len(voltages)))
    ax.set_xticklabels([f"{v}\n{(fin['voltage'] == v).sum()} cells · "
                        f"{fin.loc[fin['voltage'] == v, 'experiment'].nunique()} exp"
                        for v in voltages])
    ax.set_xlim(-0.6, len(voltages) - 0.4)
    ax.set_ylabel(f"Final {Y_LABELS[PLOT_VALUE]}\n(mean of last {FINAL_WINDOW_S:g} s)")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.12)
    note = " · negatives set to 0" if CLIP_NEGATIVE_FINAL and n_neg else ""
    save(fig, out, f"Final PI uptake — dots = cells, diamonds = experiment medians, "
                   f"line = median of all cells{note}")


def plot_area(df, voltages, colors, out):
    d = df.copy()
    a0 = (d[d["timepoint_s"] < 0].groupby("uid")["area_um2"].mean().rename("a0"))
    d = d.join(a0, on="uid")
    d["rel_area"] = d["area_um2"] / d["a0"]
    fig, axes = grid_axes(len(voltages), sharey=True)
    for ax, v in zip(axes, voltages):
        sub = d[d["voltage"] == v]
        exp_means = (sub.groupby(["timepoint_s", "experiment"])["rel_area"]
                        .agg(CENTRE).unstack("experiment"))
        m, lo, hi = summarise(exp_means)
        c = colors[v]
        ax.fill_between(m.index, lo, hi, color=c, alpha=0.3, lw=0)
        ax.plot(m.index, m, color=darker(c), lw=2)
        ax.axhline(1, color=MUTED, lw=0.6)
        mark_pulse(ax, y0=False)
        ax.set_title(v, color=TEXT)
        ax.set_xlabel("Time from pulse (s)")
        ax.set_ylabel("Cell area / pre-pulse area")
    save(fig, out, f"Cell area after the pulse — {CENTRE_LABEL} across experiments "
                   f"({BAND_LABEL})")


# ─────────────────────────────────────────────────────────────────────────────
# PER-CELL TROUBLESHOOTING PLOTS
# ─────────────────────────────────────────────────────────────────────────────
HIGHLIGHT = "#f47230"
OUTLINE   = "#00b894"


def import_step1():
    import importlib.util
    path = pathlib.Path(__file__).resolve().parent / "AdherentCellsBulkUptake_1.py"
    if not path.exists():
        print(f"  Per-cell plots skipped: {path.name} not found next to this script.")
        return None
    spec = importlib.util.spec_from_file_location("step1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_experiment_images(step1, folder_name, tag, pulse_frame, analysis_dir, raw_dir):
    """Reference EGFP frame, PI before pulse, PI last frame, labels, kept ids."""
    from skimage import measure
    folder = pathlib.Path(raw_dir) / folder_name
    chans = step1.frames_by_channel(folder)
    gfp_files = chans.get(step1.GFP_TAG, [])
    pi_tag = step1.pick_pi_tag(chans)
    if not gfp_files or pi_tag is None:
        print(f"  {tag}: TIFFs not found in {folder} — skipped")
        return None
    pi_files = chans[pi_tag]

    npz = pathlib.Path(analysis_dir) / "segmentation" / f"{tag}.npz"
    if npz.exists():
        z = np.load(npz)
        labels, keep, px_um = z["labels"], z["keep_ids"], float(z["px_um"])
        gfp_frame = int(z["gfp_frame"])
        labels_last = z["labels_last"] if "labels_last" in z.files else None
    else:   # older Step 1 run: redo the segmentation with the current settings
        px_um = step1.PIXEL_SIZE_UM or step1.read_pixel_size_um(gfp_files[0])
        gfp_frame = step1.GFP_MASK_FRAME
        gfp_tmp = step1.load_single_frame(gfp_files[min(gfp_frame, len(gfp_files) - 1)])
        labels, keep, _ = step1.segment_cells(gfp_tmp, px_um)
        labels_last = None
        print(f"  {tag}: no saved outlines — re-segmented with the current Step 1 settings")

    gfp = step1.load_single_frame(gfp_files[min(gfp_frame, len(gfp_files) - 1)])
    pi_pre = step1.load_single_frame(pi_files[max(0, min(pulse_frame - 1, len(pi_files) - 1))])
    pi_end = step1.load_single_frame(pi_files[-1])
    gfp_end = step1.load_single_frame(gfp_files[min(len(gfp_files), len(pi_files)) - 1])
    shown = step1.enhance_contrast(step1.smooth(gfp), px_um)
    props = {p.label: p for p in measure.regionprops(labels)}
    cells = [props[k] for k in keep]                     # index j  ↔  Cell_ID j+1
    # same contrast scaling for first and last EGFP frame
    lo, hi = np.percentile(step1.smooth(gfp), [0.5, 99.9])
    def scaled(img):
        x = np.clip((step1.smooth(img) - lo) / ((hi - lo) or 1), 0, 1)
        return np.log1p(x * 100) / np.log1p(100)
    return dict(gfp=gfp, shown=shown, zoom_first=scaled(gfp), zoom_last=scaled(gfp_end),
                pi_pre=pi_pre, pi_end=pi_end, labels=labels, labels_last=labels_last,
                cells=cells, px_um=px_um, pulse_frame=pulse_frame)


def field_rgb(img, labels, keep_ids):
    """Grey field image with all analysed outlines burnt in (drawn once per experiment)."""
    from skimage import segmentation, morphology
    rgb = np.repeat(np.clip(img, 0, 1)[..., None], 3, axis=2)
    kept = np.where(np.isin(labels, keep_ids), labels, 0)
    b = segmentation.find_boundaries(kept, mode="inner")
    b = morphology.binary_dilation(b, morphology.disk(max(1, img.shape[0] // 700)))
    rgb[b] = to_rgb(OUTLINE)
    return rgb


def _crop(img, cy, cx, half):
    y0, y1 = max(0, cy - half), min(img.shape[0], cy + half)
    x0, x1 = max(0, cx - half), min(img.shape[1], cx + half)
    return img[y0:y1, x0:x1], (x0, x1, y0, y1)


def plot_cell(info, rgb, j, sub_wide, area, exp_mean, color, tag, out_path, drift=None,
              is_excluded=False):
    p = info["cells"][j]
    cid = j + 1
    cell_mask = info["labels"] == p.label
    # zoom: centred between first- and last-frame position, big enough for both
    cy0, cx0 = p.centroid
    cy1, cx1 = cy0, cx0
    if info["labels_last"] is not None and (info["labels_last"] == p.label).any():
        cy1, cx1 = ndi.center_of_mass(info["labels_last"] == p.label)
    cy, cx = int(round((cy0 + cy1) / 2)), int(round((cx0 + cx1) / 2))
    r0, c0, r1, c1 = p.bbox
    half = int(max(ZOOM_UM / info["px_um"],
                   0.65 * max(r1 - r0, c1 - c0) + 0.5 * np.hypot(cy1 - cy0, cx1 - cx0) + 5))

    fig = plt.figure(figsize=(18, 6.5))
    gs = fig.add_gridspec(3, 3, width_ratios=[2.5, 1.5, 2.2], height_ratios=[1, 1, 1],
                          wspace=0.22, hspace=0.3)

    # ── whole field ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(rgb, interpolation="nearest")
    for k, q in enumerate(info["cells"], 1):
        y, x = q.centroid
        if k == cid:
            continue
        ax.text(x, y, str(k), color="white", fontsize=7, ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    r0, c0, r1, c1 = p.bbox
    pad = 3
    ys, xs = slice(max(0, r0 - pad), r1 + pad), slice(max(0, c0 - pad), c1 + pad)
    ax.contour(np.arange(xs.start, xs.start + cell_mask[ys, xs].shape[1]),
               np.arange(ys.start, ys.start + cell_mask[ys, xs].shape[0]),
               cell_mask[ys, xs], levels=[0.5], colors=HIGHLIGHT, linewidths=1.8)
    ax.text(cx, r0 - pad - 4, str(cid), color=HIGHLIGHT, fontsize=13, fontweight="bold",
            ha="center", va="bottom",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    ax.set_title(f"{tag} — EGFP (contrast-enhanced)", fontsize=9)
    ax.axis("off")

    # ── zooms: first vs last frame ──────────────────────────────
    zg = gs[:, 1].subgridspec(2, 2, hspace=0.18, wspace=0.05)
    m_first, ext = _crop(cell_mask, cy, cx, half)
    m_last = None
    if info["labels_last"] is not None:
        m_last, _ = _crop(info["labels_last"] == p.label, cy, cx, half)
    pre_crop, _ = _crop(info["pi_pre"], cy, cx, half)
    end_crop, _ = _crop(info["pi_end"], cy, cx, half)
    lo, hi = np.percentile(np.concatenate([pre_crop.ravel(), end_crop.ravel()]), [1, 99.8])
    x0, x1, y0, y1 = ext
    X, Y = np.arange(x0, x1), np.arange(y0, y1)
    panels = [
        (0, 0, _crop(info["zoom_first"], cy, cx, half)[0], "EGFP first", dict(vmin=0, vmax=1), False),
        (0, 1, _crop(info["zoom_last"], cy, cx, half)[0], "EGFP last", dict(vmin=0, vmax=1), True),
        (1, 0, pre_crop, "PI before pulse", dict(vmin=lo, vmax=hi), False),
        (1, 1, end_crop, "PI last", dict(vmin=lo, vmax=hi), True),
    ]
    for r, c, img, title, kw, is_last in panels:
        a = fig.add_subplot(zg[r, c])
        a.imshow(img, cmap="gray", extent=(x0, x1, y1, y0), **kw)
        if is_last and m_last is not None:
            a.contour(X, Y, m_first, levels=[0.5], colors="white", linewidths=0.8,
                      linestyles="--")
            if m_last.any():
                a.contour(X, Y, m_last, levels=[0.5], colors=HIGHLIGHT, linewidths=1.2)
        else:
            a.contour(X, Y, m_first, levels=[0.5], colors=HIGHLIGHT, linewidths=1.2)
        a.set_title(title, fontsize=8)
        a.axis("off")
    if m_last is not None:
        fig.text(0.5 * (zg[1, 0].get_position(fig).x0 + zg[1, 1].get_position(fig).x1),
                 zg[1, 0].get_position(fig).y0 - 0.04,
                 "orange = outline in that frame\nwhite dashed = first-frame outline",
                 ha="center", va="top", fontsize=7, color=MUTED)

    # ── PI trace ────────────────────────────────────────────────
    a = fig.add_subplot(gs[:2, 2])
    others = sub_wide.drop(columns=cid)
    a.plot(others.index, others.values, color="#b5b5b5", lw=0.6, alpha=0.6, zorder=1)
    a.plot(exp_mean.index, exp_mean.values, color=MUTED, lw=1.2, ls="--", zorder=2,
           label=f"experiment {CENTRE_LABEL} (included cells)")
    a.plot(sub_wide.index, sub_wide[cid], color=HIGHLIGHT, lw=2.2, zorder=3, label=f"cell {cid}")
    mark_pulse(a)
    a.set_ylabel(Y_LABELS[PLOT_VALUE])
    a.legend(loc="upper left", fontsize=8)
    a.set_title(f"Cell {cid} — PI uptake (grey = other cells in this experiment)", fontsize=9)
    a.tick_params(labelbottom=False)

    # ── area ────────────────────────────────────────────────────
    b = fig.add_subplot(gs[2, 2], sharex=a)
    b.plot(area.index, area.values, color=HIGHLIGHT, lw=1.2)
    pre = area[area.index < 0].mean()
    if np.isfinite(pre):
        b.axhline(pre, color=MUTED, lw=0.6, ls=":")
    b.axvline(0, color=MUTED, lw=1, ls="--")
    b.set_ylabel("Area (µm²)")
    b.set_xlabel("Time from pulse (s)")

    extra = ""
    if drift is not None and drift.notna().any():
        extra = f"   ·   drift {drift.iloc[-1]:.1f} µm (max {drift.max():.1f} µm)"
    if is_excluded:
        extra += "   ·   EXCLUDED"
    fig.suptitle(f"{tag}  ·  Cell {cid}{extra}", fontsize=13, fontweight="bold",
                 color="#c0392b" if is_excluded else TEXT, y=0.99)
    fig.savefig(out_path, dpi=PER_CELL_DPI, bbox_inches="tight")
    plt.close(fig)


def make_per_cell_plots(df, colors, out, excluded=frozenset()):
    step1 = import_step1()
    if step1 is None:
        return
    dirs = {name: (analysis, raw) for name, analysis, raw in dataset_entries()}
    multi = len(dirs) > 1
    cols = ["experiment", "dataset", "exp_tag", "voltage", "folder",
            "pulse_frame", "exp_order"]
    exps = df[cols].drop_duplicates("experiment").sort_values(["exp_order", "voltage"])
    for _, e in exps.iterrows():
        if PER_CELL_EXPERIMENTS and e["experiment"] not in PER_CELL_EXPERIMENTS:
            continue
        analysis_dir, raw_dir = dirs[e["dataset"]]
        step1_tag = e["exp_tag"]                                       # as Step 1 wrote it
        tag = (f"{e['dataset']}_{step1_tag}" if multi else step1_tag)  # unique output folder
        info = load_experiment_images(step1, e["folder"], step1_tag,
                                      int(e["pulse_frame"]), analysis_dir, raw_dir)
        if info is None:
            continue
        sub = df[df["experiment"] == e["experiment"]]
        wide = sub.pivot(index="timepoint_s", columns="cell_id", values=PLOT_VALUE)
        areas = sub.pivot(index="timepoint_s", columns="cell_id", values="area_um2")
        drifts = (sub.pivot(index="timepoint_s", columns="cell_id", values="drift_um")
                  if "drift_um" in sub.columns else None)
        if wide.shape[1] != len(info["cells"]):
            print(f"  {tag}: CSV has {wide.shape[1]} cells but the segmentation has "
                  f"{len(info['cells'])} — cell numbers would not match, skipped. "
                  f"Re-run Step 1 for this experiment.")
            continue
        rgb = field_rgb(info["shown"], info["labels"], [c.label for c in info["cells"]])
        cell_dir = out / "per_cell" / tag
        cell_dir.mkdir(parents=True, exist_ok=True)
        incl_cols = [c for c in wide.columns if (e["experiment"], c) not in excluded]
        ref = wide[incl_cols] if incl_cols else wide
        exp_mean = summarise(ref)[0]
        for j in range(len(info["cells"])):
            plot_cell(info, rgb, j, wide, areas[j + 1], exp_mean, colors[e["voltage"]],
                      tag, cell_dir / f"cell_{j+1:03d}.png",
                      drift=None if drifts is None else drifts[j + 1],
                      is_excluded=(e["experiment"], j + 1) in excluded)
        print(f"  ✓ per_cell/{tag}: {len(info['cells'])} cell plots")


def main():
    global PLOT_VALUE
    out = pathlib.Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    df_all, voltages, colors = load()
    df_all = add_derived_values(pick_background(df_all))

    excluded = find_excluded_cells()
    df_all["excluded"] = [(e, c) in excluded
                          for e, c in zip(df_all["experiment"], df_all["cell_id"])]
    df = df_all[~df_all["excluded"]].copy()
    if excluded:
        print(f"Excluded {len(excluded)} cell(s) marked in MFAE_format:")
        for e, c in sorted(excluded):
            print(f"   {e}  cell {c:03d}")
        print(f"→ summary plots use {df['uid'].nunique()} of {df_all['uid'].nunique()} cells")
    else:
        print("No cells marked as excluded.")
    if MAX_TIME_S is not None:
        df = df[df["timepoint_s"] <= MAX_TIME_S]
        print(f"→ summary plots use data up to {MAX_TIME_S:g} s after the pulse")

    # A voltage can lose all of its cells to exclusions — drop it from the plots
    # (colours stay tied to the full voltage list, so the others keep theirs).
    left = [v for v in voltages if (df["voltage"] == v).any()]
    for v in voltages:
        if v not in left:
            print(f"→ {v} has no cells left after exclusions — left out of the plots")
    voltages = left
    if not voltages:
        raise SystemExit("Every cell was excluded — nothing left to plot.")

    runs = [(PLOT_VALUE, out)]
    if MAKE_NORMALIZED_PLOTS:
        runs.append(("pi_rel_bg", out / NORMALIZED_SUBFOLDER))
        if CAMERA_OFFSET == 0:
            print("NOTE: CAMERA_OFFSET = 0 — set it to your camera's dark level for "
                  "correct background-normalised values.")

    for value, folder in runs:
        PLOT_VALUE = value
        print(f"\n── {Y_LABELS[value]}  →  {folder}")
        if MAKE_SUMMARY_PLOTS:
            make_summary_plots(df, voltages, colors, folder)
        if MAKE_PER_CELL_PLOTS:
            make_per_cell_plots(df_all, colors, folder, excluded)
    if MAKE_NORMALIZED_PLOTS:
        cols = ["dataset", "voltage", "experiment", "cell_id", "frame", "timepoint_s", "mean_pi",
                "pi_background", "pi_background_0", "mean_pi_bgsub",
                "mean_pi_rel0", "pi_rel_bg", "excluded"]
        df_all[cols].to_csv(out / NORMALIZED_SUBFOLDER / "PI_normalized_per_cell.csv",
                            index=False)
    print(f"\nDone! Plots saved to {out}")


if __name__ == "__main__":
    main()