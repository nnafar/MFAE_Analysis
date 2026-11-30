"""
Compare two MFA analyses of the SAME experiment (e.g. raw vs preprocessed TIFFs).

For every trap present in both output folders it overlays the time series
(protrusion length, areas, PI uptake, actin) and writes a summary table of how
much each measured quantity differs between the two runs.

Usage:
    python compare_runs.py "path\\to\\raw_output" "path\\to\\processed_output"

Optional:
    --out "path\\to\\folder"   where to save results (default: Comparison_raw_vs_processed
                               next to the processed folder)
    --labels Raw Processed     legend names for the two runs

Output:
    Trap_XX_comparison.pdf       one page per trap, both runs overlaid
    comparison_summary.csv       per trap x quantity: correlation, median difference, ratio
    comparison_overview.pdf      summary across traps for the key quantities
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Subfolder, filename pattern (with trap number), comment char used by the pipeline
SOURCES = {
    "protrusion": ("Full protrusion detection", r"trap_(\d+)_detection_full(_[A-Za-z0-9_]+)?\.csv$", None),
    "uptake":     ("Dye Uptake",               r"Trap_(\d+)_Uptake_Data\.csv$",                       "#"),
    "actin":      ("Actin Quantification",     r"Trap_(\d+)_Actin_Data\.csv$",                        "#"),
}

# Quantities drawn on the per-trap pages, if present: (source, column, axis label)
KEY_PLOTS = [
    ("protrusion", "Protrusion_Length_um", "Protrusion length (µm)"),
    ("protrusion", "Body_Area_um2",        "Body area (µm²)"),
    ("uptake",     "Body_Intensity",       "PI body intensity (a.u.)"),
    ("uptake",     "Prot_Intensity",       "PI protrusion intensity (a.u.)"),
    ("actin",      "Actin_Body_Mean",      "Actin body mean (a.u.)"),
    ("actin",      "Actin_Prot_Mean",      "Actin protrusion mean (a.u.)"),
]
TIME_COLS = ("Time_s", "Time", "time_s")
COLORS = ("#1a243d", "#D75F4C")


def load_run(folder: Path) -> dict:
    """{source: {trap_id: DataFrame}} for one output folder."""
    out = {}
    for src, (sub, pattern, comment) in SOURCES.items():
        out[src] = {}
        d = folder / sub
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            m = re.match(pattern, f.name, re.IGNORECASE)
            if not m:
                continue
            tid = int(m.group(1))
            if tid in out[src]:
                print(f"  note: trap {tid} has more than one {src} file in {folder.name}; using {out[src][tid].attrs['file']}")
                continue
            try:
                df = pd.read_csv(f, comment=comment)
            except Exception as e:
                print(f"  could not read {f.name}: {e}")
                continue
            df.attrs["file"] = f.name
            out[src][tid] = df
    return out


def time_col(df):
    return next((c for c in TIME_COLS if c in df.columns), None)


def compare_series(a: np.ndarray, b: np.ndarray) -> dict:
    n = min(len(a), len(b))
    a, b = np.asarray(a[:n], float), np.asarray(b[:n], float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return dict(n_frames=int(ok.sum()), pearson_r=np.nan, median_A=np.nan,
                    median_B=np.nan, ratio_B_over_A=np.nan,
                    median_abs_diff=np.nan, rel_diff_pct=np.nan)
    a, b = a[ok], b[ok]
    ma, mb = np.median(a), np.median(b)
    r = np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
    mad = float(np.median(np.abs(b - a)))
    return dict(n_frames=int(ok.sum()), pearson_r=float(r),
                median_A=float(ma), median_B=float(mb),
                ratio_B_over_A=float(mb / ma) if ma != 0 else np.nan,
                median_abs_diff=mad,
                rel_diff_pct=float(100 * mad / abs(ma)) if ma != 0 else np.nan)


def compare_runs(run_a: Path, run_b: Path, out: Path,
                 labels=("Raw", "Processed")) -> pd.DataFrame:
    """
    Compare two output folders of the same experiment. Writes per-trap overlay
    PDFs, comparison_summary.csv and comparison_overview.pdf into `out`.
    Returns the summary table (empty if nothing could be compared).
    """
    run_a, run_b, out = Path(run_a), Path(run_b), Path(out)
    for p in (run_a, run_b):
        if not p.is_dir():
            raise FileNotFoundError(f"Folder not found: {p}")
    out.mkdir(parents=True, exist_ok=True)
    la, lb = labels

    A, B = load_run(run_a), load_run(run_b)
    traps_a = set().union(*[set(v) for v in A.values()])
    traps_b = set().union(*[set(v) for v in B.values()])
    common = sorted(traps_a & traps_b)
    print(f"{la}: {len(traps_a)} traps   {lb}: {len(traps_b)} traps   in both: {len(common)}")
    if traps_a ^ traps_b:
        print(f"  only in {la}: {sorted(traps_a - traps_b)}   only in {lb}: {sorted(traps_b - traps_a)}")
    if not common:
        print("  No trap numbers in common. Check that both folders contain the pipeline output subfolders.")
        return pd.DataFrame()
    print("  Note: traps are matched by number. If you selected traps differently in the two runs,"
          " trap N may not be the same cell in both.")

    rows = []
    for tid in common:
        for src in SOURCES:
            da, db = A[src].get(tid), B[src].get(tid)
            if da is None or db is None:
                continue
            if len(da) != len(db):
                print(f"  trap {tid} {src}: {len(da)} vs {len(db)} frames; comparing first {min(len(da), len(db))}")
            for col in da.columns:
                if col in TIME_COLS or col not in db.columns:
                    continue
                va = pd.to_numeric(da[col], errors="coerce").to_numpy()
                vb = pd.to_numeric(db[col], errors="coerce").to_numpy()
                if np.all(~np.isfinite(va)) or np.all(~np.isfinite(vb)):
                    continue
                rows.append(dict(trap=tid, source=src, quantity=col, **compare_series(va, vb)))

        # Per-trap overlay page
        panels = [(s, c, lab) for s, c, lab in KEY_PLOTS
                  if tid in A[s] and tid in B[s] and c in A[s][tid] and c in B[s][tid]]
        if not panels:
            continue
        fig, axes = plt.subplots(len(panels), 1, figsize=(7, 2.1 * len(panels)), sharex=True, squeeze=False)
        for ax, (s, c, lab) in zip(axes[:, 0], panels):
            for df, name, colr in ((A[s][tid], la, COLORS[0]), (B[s][tid], lb, COLORS[1])):
                tc = time_col(df)
                x = df[tc].to_numpy() if tc else np.arange(len(df))
                ax.plot(x, pd.to_numeric(df[c], errors="coerce"), color=colr, lw=1.2, label=name)
            ax.set_ylabel(lab, fontsize=8)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(frameon=False, fontsize=8)
        axes[0, 0].set_title(f"Trap {tid}: {la} vs {lb}", fontsize=10)
        axes[-1, 0].set_xlabel("Time (s)" if time_col(A[panels[-1][0]][tid]) else "Frame", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"Trap_{tid:02d}_comparison.pdf")
        plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "comparison_summary.csv", index=False)

    # Overview: one box per key quantity, each point = one trap
    key = summary[summary["quantity"].isin([c for _, c, _ in KEY_PLOTS])]
    if not key.empty:
        qs = [c for _, c, _ in KEY_PLOTS if c in set(key["quantity"])]
        fig, axes = plt.subplots(1, 2, figsize=(10, 0.5 * len(qs) + 2), sharey=True)
        for ax, metric, xlabel, ref in ((axes[0], "pearson_r", "Correlation between runs (r)", 1.0),
                                        (axes[1], "ratio_B_over_A", f"Median {lb} / median {la}", 1.0)):
            data = [key.loc[key["quantity"] == q, metric].dropna().to_numpy() for q in qs]
            # Labels set separately: the boxplot keyword changed name between matplotlib versions
            ax.boxplot(data, vert=False, positions=range(1, len(qs) + 1), showfliers=False)
            ax.set_yticks(range(1, len(qs) + 1))
            ax.set_yticklabels(qs)
            for i, d in enumerate(data, 1):
                ax.scatter(d, np.random.default_rng(i).uniform(i - 0.12, i + 0.12, len(d)), s=10, color=COLORS[0], zorder=3)
            ax.axvline(ref, color="0.6", ls="--", lw=0.8)
            ax.set_xlabel(xlabel, fontsize=9)
            ax.tick_params(labelsize=8)
        fig.suptitle(f"{la} vs {lb}: {len(common)} traps", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "comparison_overview.pdf")
        plt.close(fig)

        print("\nMedian across traps:")
        print(key.groupby("quantity")[["pearson_r", "ratio_B_over_A", "rel_diff_pct"]]
              .median().reindex(qs).round(3).to_string())

    print(f"\nResults written to: {out}")
    return summary


def find_rerun_pairs(root: Path, prefix: str = "2nd_"):
    """
    Find (original, rerun) folder pairs under `root`: every folder named
    '<prefix><name>' whose '<name>' folder also exists.
    """
    root = Path(root)
    pairs = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and d.name.startswith(prefix):
            original = root / d.name[len(prefix):]
            if original.is_dir():
                pairs.append((original, d))
            else:
                print(f"  {d.name}: no matching original folder '{original.name}', skipped")
    return pairs


def compare_all_reruns(root: Path, out_root: Path, prefix: str = "2nd_",
                       labels=("Raw", "Processed")) -> pd.DataFrame:
    """
    Run compare_runs for every original/rerun pair under `root`. Each pair
    gets its own subfolder in `out_root`; a combined CSV of all pairs is
    written to out_root / 'all_reruns_summary.csv'.
    """
    pairs = find_rerun_pairs(root, prefix)
    if not pairs:
        print(f"No '{prefix}' rerun folders found in {root}.")
        return pd.DataFrame()
    out_root = Path(out_root)
    tables = []
    for original, rerun in pairs:
        print(f"\n=== {original.name}  vs  {rerun.name} ===")
        t = compare_runs(original, rerun, out_root / original.name, labels)
        if not t.empty:
            t.insert(0, "experiment", original.name)
            tables.append(t)
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if not combined.empty:
        out_root.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_root / "all_reruns_summary.csv", index=False)
    return combined


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path, help="first output folder (e.g. raw)")
    ap.add_argument("run_b", type=Path, help="second output folder (e.g. processed)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--labels", nargs=2, default=["Raw", "Processed"])
    args = ap.parse_args()
    try:
        compare_runs(args.run_a, args.run_b,
                     args.out or args.run_b.parent / "Comparison_raw_vs_processed",
                     args.labels)
    except FileNotFoundError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()