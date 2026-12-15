# -*- coding: utf-8 -*-
"""
Bulk analysis: pools the per-experiment results in Output/ into condition-level
statistics and figures.

    python run_bulk_analysis.py [--output-root PATH]

Each setup folder in Output/ (e.g. Symmetric_Efield/, Asymmetric_Efield/) is
analysed on its own and never pooled with another: results go to
Output/Bulk_Analysis_results/<setup>/<YYMMDD>/ with a README.txt
(layout and file names in mfae/bulk/layout.py):
    0_Tables/                 one row per trap, attrition, Figure_Data/
    1_Mechanics/              viscoelastic fits, max protrusion length, cell size and solidity
    2_Electroporation/        fate, dye uptake, dye timing per region
    3_Actin/                  actin traces
    4_Combined/               model-free fits and cross-category figures
each split into Tables/ (.csv, .tex) and Figures/Conditions_compared/ (cohorts
compared) or Figures/Single_condition/<cohort>/ (one cohort: fit of every cell,
value per trap). The plot code below writes into phase folders under _staging/
(the folder names in the comments); bl.sort_into_categories moves each file to
its category at the end of the run.
"""

import logging
import warnings
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd

from mfae.bulk import loader as bfh
from mfae.bulk import figure_data as tfd
from mfae.bulk import mechanics as bm
from mfae.bulk.plots import figures as tp
from mfae.bulk.plots import common as bp
from mfae.bulk.plots.uptake import register_uptake_plots
from mfae.bulk.plots.dye_regions import run_dye_region_analysis
from mfae.bulk.plots.cell_shape import plot_cell_size_and_solidity
from mfae.bulk.plots.visco_panels import plot_prepulse_visco_fit_panels
from mfae.bulk.plots import attrition_flow
from mfae.bulk.plots import paper
from mfae.bulk.plots import questions
from mfae.bulk import setup_compare
from mfae.bulk import utils
from mfae.bulk import parts as bparts
from mfae.bulk import layout as bl

from mfae.paths import DEFAULT_OUTPUT_ROOT

DEFAULT_CONTROLS = "Aspiration"   # shared aspiration-only control folder, used when it exists
RESULTS_FOLDER = "Bulk_Analysis_results"   # Output/Bulk_Analysis_results/<setup>/<YYMMDD>/
ALL_EXPERIMENTS = "All_experiments"        # setup name for experiments directly in Output/

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Console logging for a bulk run (called from main, not on import)."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    logging.getLogger('fontTools').setLevel(logging.WARNING)
    logging.getLogger('matplotlib.category').setLevel(logging.WARNING)
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message=".*DataFrame concatenation with empty or all-NA entries.*",
    )

class DiskBackedDict:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir(parents=True)
        self.keys_map = {}

    def update(self, d):
        for k, v in d.items():
            safe_k = "_".join(str(x) for x in k).replace("/", "-").replace(" ", "")
            filepath = self.cache_dir / f"{safe_k}.pkl"
            with open(filepath, 'wb') as f:
                pickle.dump(v, f)
            self.keys_map[k] = filepath

    def items(self):
        for k, filepath in self.keys_map.items():
            with open(filepath, 'rb') as f:
                yield k, pickle.load(f)

    def keys(self):
        return self.keys_map.keys()

    def values(self):
        for _k, v in self.items():
            yield v

    def get(self, k, default=None):
        return self[k] if k in self.keys_map else default

    def __contains__(self, k):
        return k in self.keys_map

    def __iter__(self):
        return iter(self.keys_map)

    def __len__(self):
        return len(self.keys_map)

    def __getitem__(self, k):
        with open(self.keys_map[k], 'rb') as f:
            return pickle.load(f)

# Per-experiment results written by run_experiment.py (repo-level "Output" folder).


def _parse_args(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        prog="python run_bulk_analysis.py",
        description="Pool per-experiment MFA results into condition-level statistics and figures.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
        help="Folder with the per-experiment results from run_experiment.py "
             f"(default: %(default)s). Each setup folder in it (e.g. Symmetric_Efield/, made by "
             "batch runs) is analysed on its own, into <output-root>/Bulk_Analysis_results/<setup>/"
             "<YYMMDD>/; experiments directly in it go to Bulk_Analysis_results/All_experiments/.",
    )
    parser.add_argument(
        "--controls", default=None, metavar="FOLDER",
        help="Folder in the output root with the aspiration-only experiments that serve as the "
             f"no-pulse controls of every setup (default: {DEFAULT_CONTROLS}, if it exists). "
             "'none' = no shared controls.",
    )
    parser.add_argument(
        "--parts", nargs="+", default=None, metavar="PART",
        help="Make only these parts of the bulk analysis (default: all). Loading and fitting "
             "always run, so the tables are complete. Parts: "
             + "; ".join(f"{k} = {v}" for k, v in bparts.PARTS.items())
             + ". Results go to <YYMMDD>_<parts>/ so a full run of the day is kept.",
    )
    parser.add_argument(
        "--extras", action="store_true",
        help="Also make the figures outside the central questions (per-trap boxplots, fate pies, "
             "model-free winner figures, scatter grids, ...). Off by default; tables are always written.",
    )
    parser.add_argument(
        "--min-prepulse-s", type=float, default=bm.MIN_PREPULSE_S, metavar="S",
        help="Shortest pre-pulse recording a cell may have (default: %(default)g s). Cells with "
             "less are left out of the pre-pulse analyses; the common pre-pulse window of every "
             "cell, treatment and condition is the shortest pre-pulse recording among the rest.",
    )
    parser.add_argument(
        "--min-postpulse-s", type=float, default=bm.MIN_POSTPULSE_S, metavar="S",
        help="Shortest dye recording after the pulse a cell may have (default: %(default)g s). "
             "The common post-pulse window of the uptake curves is the shortest post-pulse "
             "recording among the cells with at least this much; uptake is read at its end.",
    )
    parser.add_argument(
        "--compare-only", action="store_true",
        help="Only compare the setups (e.g. symmetric vs asymmetric) on the conditions they share, "
             "from the latest full bulk run of each setup; nothing is analysed again.",
    )
    return parser.parse_args(argv)


def find_setups(output_root: Path) -> List[Path]:
    """
    The setups to analyse, each on its own (never pooled together):
    every folder under `output_root` that directly holds experiment result
    folders, e.g. Output/Symmetric_Efield and Output/Asymmetric_Efield made by
    batch runs, or `output_root` itself when experiments sit directly in it.
    """
    output_root = Path(output_root)

    def holds_experiments(folder: Path) -> bool:
        try:
            return any(p.is_dir() and bfh.BulkDataLoader.FOLDER_PATTERN.match(p.name)
                       for p in folder.iterdir())
        except OSError:
            return False

    setups = [output_root] if holds_experiments(output_root) else []
    setups += [d for d in sorted(output_root.iterdir())
               if d.is_dir() and d.name != RESULTS_FOLDER
               and not bfh.BulkDataLoader.FOLDER_PATTERN.match(d.name) and holds_experiments(d)]
    return setups


def main(argv=None) -> int:
    """Run the bulk analysis, once per setup; returns 0 on success (exit code)."""
    _configure_logging()
    args = _parse_args(argv)
    output_root_dir = args.output_root
    if not output_root_dir.is_dir():
        logger.error(f"Output folder not found: {output_root_dir}. "
                     "Run run_experiment.py on your experiments first, or pass --output-root.")
        return 1
    bm.MIN_PREPULSE_S = float(args.min_prepulse_s)
    bm.MIN_POSTPULSE_S = float(args.min_postpulse_s)
    try:
        chosen = bparts.parse(args.parts)
    except ValueError as e:
        logger.error(str(e))
        return 1
    if args.parts:
        logger.info(f"Parts: {', '.join(chosen)}")
    setups = find_setups(output_root_dir)
    controls = None
    wanted = args.controls if args.controls is not None else DEFAULT_CONTROLS
    if str(wanted).lower() != "none":
        controls = next((d for d in setups if d.name == wanted), None)
    if not setups:
        logger.error(f"No experiment results found in {output_root_dir} or its sub-folders. "
                     "Run run_experiment.py on your experiments first, or pass --output-root.")
        return 1
    if len(setups) > 1:
        logger.info("Setups found (each analysed separately, never pooled): "
                    + ", ".join(d.name for d in setups))
    if controls is not None:
        logger.info(f"Aspiration-only controls for every setup: {controls}")
    elif str(wanted).lower() != "none":
        others = ", ".join(d.name for d in setups) or "-"
        msg = (f"No shared control folder '{wanted}' in {output_root_dir} (setups found: {others}). "
               "Each setup uses only its own aspiration-only (0 V) experiments as controls. "
               "If your controls are in a folder with another name, pass --controls <name>.")
        if args.controls is not None:
            logger.warning(msg)            # a folder was named explicitly but is not there
        else:
            logger.info(msg)
    results_root = output_root_dir / RESULTS_FOLDER
    pulsed_setups = [d for d in setups if d != controls]
    if args.compare_only:
        # Compare the latest full run of each setup, without analysing again.
        runs = {}
        for d in pulsed_setups:
            name = ALL_EXPERIMENTS if d == output_root_dir else d.name
            folder = results_root / name
            runs[name] = setup_compare.latest_full_run(folder) if folder.is_dir() else None
        if setup_compare.run(runs, results_root) is None and len([r for r in runs.values() if r]) < 2:
            logger.info("Setup comparison needs a bulk run of at least two setups first.")
        return 0
    runs = {}
    for setup_dir in setups:
        extra = [controls] if controls is not None and setup_dir != controls else []
        logger.info(f"\n{'#' * 60}\nSETUP: {setup_dir.name}  ({setup_dir})"
                    + (f"\n  + controls from {controls.name}/" if extra else "") + f"\n{'#' * 60}")
        run_dir = run_setup(setup_dir, extra, results_root=results_root,
                            parts=chosen, extras=args.extras)
        if run_dir is not None and setup_dir in pulsed_setups:
            runs[Path(run_dir).parent.name] = Path(run_dir)
    # Setups compared on the conditions they share (does nothing with one setup,
    # and only lists the conditions while no condition is shared).
    try:
        setup_compare.run(runs, results_root)
    except Exception as e:
        logger.error(f"Setup comparison failed: {e}")
    return 0


def run_setup(output_root_dir: Path, control_dirs: Optional[List[Path]] = None,
              results_root: Optional[Path] = None,
              parts: Optional[List[str]] = None, extras: bool = False) -> Path:
    """
    Bulk analysis of one setup: the experiments directly in `output_root_dir`,
    plus the aspiration-only experiments in `control_dirs` (shared controls).
    Results: <results_root>/<setup name>/<YYMMDD>/ (results_root defaults
    to Bulk_Analysis_results/ next to the setup folder).
    """
    output_root_dir = Path(output_root_dir)
    if results_root is None:
        results_root = output_root_dir.parent / RESULTS_FOLDER
    results_root = Path(results_root)
    # experiments directly in Output/ (no setup folder) get a name of their own
    setup = ALL_EXPERIMENTS if output_root_dir.resolve() == results_root.parent.resolve() else output_root_dir.name
    # One folder per day, named by today's date (YYMMDD); a re-run on the
    # same day replaces it. A run of some parts only (`parts`, see
    # mfae/bulk/parts.py) goes to YYMMDD_<parts>, so it never deletes the
    # full run of the day. The folders inside are made once the conditions
    # present are known (see mfae/bulk/layout.py and the README.txt
    # written at the end).
    chosen = bparts.select(parts)
    bparts.set_skip_extras(not extras)
    del paper.SKIPPED_EXTRAS[:]
    suffix = "" if bparts.all_selected() else "_".join(chosen)
    results_dir = new_run_dir(results_root / setup, suffix=suffix)
    # Working caches (pickled trap data); removed when the run ends.
    cache_root  = results_dir / "_cache"
    try:
        _run(output_root_dir, results_dir, cache_root, control_dirs or [])
    finally:
        shutil.rmtree(cache_root, ignore_errors=True)
        bparts.set_skip_extras(False)
        if paper.SKIPPED_EXTRAS:
            logger.info(f"{len(paper.SKIPPED_EXTRAS)} figure(s) outside the central questions were "
                        "not made (add --extras to make them; the tables are complete).")
        if results_dir.is_dir():
            try:
                renamed = bl.rename_outputs(results_dir)
                if renamed:
                    logger.info(f"Named {len(renamed)} output file(s) by what they show "
                                "(see README.txt; the table is in mfae/bulk/layout.py).")
            except Exception as e:
                logger.error(f"Renaming the output files failed: {e}")
            try:
                moved = bl.sort_into_categories(results_dir)
                if moved:
                    logger.info(f"Sorted {len(moved)} output file(s) into "
                                + ", ".join(n for n, _ in bl.CATEGORIES.values()) + ".")
            except Exception as e:
                logger.error(f"Sorting the output files into categories failed: {e}")
            try:
                bl.write_readme(results_dir, output_root_dir, controls=control_dirs)
            except Exception as e:
                logger.error(f"README failed: {e}")
        utils.set_common_windows(None, None)
        logger.info(f"Results: {results_dir}  (see README.txt)")
    return results_dir


def new_run_dir(setup_dir: Path, today: Optional[datetime] = None,
                suffix: str = "") -> Path:
    """
    Make and return the folder of a new run in `setup_dir`, named by
    today's date as YYMMDD (e.g. 261207), plus `_<suffix>` if given
    (e.g. 261207_uptake_actin). A run already there under that name is
    removed first, so a re-run replaces that day's results.
    """
    name = (today or datetime.now()).strftime("%y%m%d") + (f"_{suffix}" if suffix else "")
    run_dir = Path(setup_dir) / name
    if run_dir.exists():
        logger.info(f"Replacing today's earlier results in {run_dir}")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    return run_dir


def _run(output_root_dir: Path, results_dir: Path, cache_root: Path,
         control_dirs: List[Path]) -> None:
    logger.info(f"Results will be saved to: {results_dir}")

    r_eff = bm.DEFAULT_R_EFF
    r2_floor = 0.85

    logger.info(f"Using r_eff = {r_eff:.3f} um  (channel: 6.7 x 5.0 um, C=1.0)")
    logger.info(f"R² quality floor = {r2_floor}")

    def _try(label, func, *args):
        try:
            func(*args)
        except Exception as e:
            logger.error(f"{label} failed: {e}", exc_info=False)

    logger.info("\n" + "=" * 50)
    logger.info("PHASE 1: DATA LOADING & GLOBAL DURATION CALCULATION")
    logger.info("=" * 50)

    try:
        loader = bfh.BulkDataLoader(
            str(output_root_dir),
            channel_width_um=bm.CHANNEL_WIDTH_UM,
            channel_height_um=bm.CHANNEL_HEIGHT_UM,
            r_eff_um=r_eff,
            control_dirs=control_dirs,
        )
    except Exception as e:
        logger.error(f"Initialization failed: {e}", exc_info=True)
        return

    all_grouped_data = DiskBackedDict(cache_root / "all")
    for group_key, traps in loader.iter_groups():
        all_grouped_data.update({group_key: traps})

    # --- Output folders for the conditions present --------------------------
    asp_treatments, pulses, all_treatments = set(), set(), set()
    pulse_conditions, asp_pressures = set(), set()
    for gk, traps in all_grouped_data.items():
        if not traps:
            continue
        m = traps[0].metadata
        all_treatments.add(m.treatment)
        if m.condition_type == 'ASP':
            asp_treatments.add(m.treatment)
            asp_pressures.add(m.pressure)
        elif m.condition_type == 'EP':
            pulses.add((m.voltage, m.duration_label))
            pulse_conditions.add((m.voltage, m.duration_label, m.pressure))
    # Colours, markers and order of every treatment of this run (WT first,
    # CytD next, then the others), the same in every figure.
    utils.set_treatments(all_treatments)
    utils.set_durations(d for _, d in pulses)    # shades and markers of the pulse durations
    # ... and of every pulse condition (voltage, duration; pressure when the
    # pulses use several), so 50 / 100 / 150 V at 1 ms differ in shade and marker
    utils.set_pulse_conditions(pulse_conditions)
    if utils.SPLIT_BY_PRESSURE:
        logger.info("Pulsed experiments use several pressures: each pressure is its own "
                    "condition in the figures (e.g. '50 V, 1 ms, 1100 Pa').")
    # Aspiration-only controls: one group per pressure when the run uses more
    # than one pressure, so each pulse sits next to the control at its pressure.
    utils.set_asp_pressures(asp_pressures, [c[2] for c in pulse_conditions])
    if utils.ASP_SPLIT_BY_PRESSURE:
        logger.info("Aspiration-only controls split by pressure: "
                    + ", ".join(utils.asp_label(utils.asp_key(p)) for p in utils.ASP_PRESSURES) + ".")
        missing = sorted({c[2] for c in pulse_conditions} - set(utils.ASP_PRESSURES))
        if missing:
            logger.warning("No aspiration-only control at "
                           + ", ".join(f"{p:g} Pa" for p in missing)
                           + ": pulses at that pressure have no matched control.")
    out = bl.build(results_dir, asp_treatments, pulses)
    # Phase folders under _staging/; at the end of the run every file is
    # moved to its category (1_Mechanics, 2_Electroporation, 3_Actin,
    # 4_Combined) by bl.sort_into_categories, keeping its cohort folder.
    claim1_combined_dir      = out['asp_all']           # aspiration, treatments compared
    claim1_treatment_map     = out['asp_by_treatment']  # aspiration, one treatment
    prepulse_combined_dir    = out['pre_all']           # before the pulse, cohorts compared
    prepulse_bucket_map      = out['pre_by_pulse']      # before the pulse, {Aspiration,<pulse>}
    at_pulse_combined_dir    = out['at_all']            # at the pulse, conditions compared
    at_pulse_duration_map    = out['at_by_pulse']       # at the pulse, <pulse>
    whole_trace_combined_dir = out['whole_all']         # whole recording, conditions compared
    logger.info(f"Treatments: {', '.join(utils.order_treatments(all_treatments)) or '-'}")
    logger.info(f"Conditions: aspiration {sorted(asp_treatments) or '-'}; "
                f"pulses {[bl.pulse_folder(v, d) for v, d in sorted(pulses)] or '-'}")

    # --- Phase 1.5: common windows -------------------------------------------
    # Aspiration-only and whole-recording windows: within each group the
    # median trace duration from cell entry over traps with at least 15
    # points, then the minimum of those medians across groups.
    asp_meds, whole_meds = [], []
    for gk, traps in all_grouped_data.items():
        if not traps: continue
        ctype = traps[0].metadata.condition_type
        w_durs = [d for t in traps if (d := bm.duration_from_entry(t)) is not None]
        if w_durs: whole_meds.append(np.median(w_durs))
        if ctype == 'ASP' and w_durs:
            asp_meds.append(np.median(w_durs))

    global_asp_dur   = min(asp_meds) if asp_meds else None
    global_whole_dur = min(whole_meds) if whole_meds else None
    # Pre-pulse window: one duration for every cell, treatment and condition,
    # the shortest recording above the MIN_PREPULSE_S floor, so the most cells
    # are kept (mechanics.common_prepulse_duration).
    global_pre_dur, n_pre_kept, n_pre_out = bm.common_prepulse_duration(all_grouped_data)
    # Post-pulse window of the uptake curves, the same way (MIN_POSTPULSE_S).
    uptake_window, n_up_kept, n_up_out = bm.common_postpulse_duration(all_grouped_data)
    utils.set_common_windows(global_pre_dur, uptake_window)
    # Whole-trace window: cell entry to a common time after the pulse
    # (aspiration-only cells: after the typical pulse time), the shortest
    # post-pulse protrusion recording among cells with MIN_POSTPULSE_S.
    whole_post, n_wh_kept, n_wh_out = bm.common_whole_post_duration(all_grouped_data)
    utils.set_whole_window(whole_post)

    logger.info(f"Global Common ASP Duration: {global_asp_dur:.1f} s" if global_asp_dur else "Global Common ASP Duration: None")
    if whole_post:
        logger.info(f"Whole-trace window: cell entry to {whole_post:.1f} s after the pulse "
                    f"(aspiration-only cells: after the typical pulse time; {n_wh_kept} cells; "
                    f"{n_wh_out} with less than {bm.MIN_POSTPULSE_S:g} s of protrusion after the "
                    "pulse left out of the whole-trace power law)")
    else:
        logger.warning(f"No cell has {bm.MIN_POSTPULSE_S:g} s of protrusion after the pulse: "
                       "whole-trace power law runs to the end of each recording.")
    if global_pre_dur:
        logger.info(f"Common pre-pulse window: {global_pre_dur:.1f} s for every cell "
                    f"(shortest recording above the {bm.MIN_PREPULSE_S:g} s floor; "
                    f"{n_pre_kept} cells cover it, {n_pre_out} below the floor "
                    "left out of the pre-pulse analyses)")
        _pp = bm.prepulse_durations(all_grouped_data)
        logger.info("Pre-pulse recording lengths (s), sorted: ["
                    + ", ".join(f"{d:.0f}" for d in _pp)
                    + f"]; the {bm.MIN_PREPULSE_S:g} s floor set the window to {global_pre_dur:.0f} s "
                      f"and kept {n_pre_kept}. Read a better --min-prepulse-s straight off this "
                      "list (window = shortest length at or above it); no re-run needed to find it.")
    else:
        logger.warning(f"No cell has {bm.MIN_PREPULSE_S:g} s of recording before the pulse: "
                       "pre-pulse window not set (lower --min-prepulse-s).")
    if uptake_window:
        logger.info(f"Common post-pulse uptake window: {uptake_window:.1f} s for every cell "
                    f"(shortest post-pulse dye recording among the included cells; {n_up_kept} cells reach it, "
                    f"{n_up_out} with a shorter recording left out of the uptake curves); "
                    f"uptake is read at {uptake_window:.1f} s after the pulse")
    elif n_up_out:
        logger.warning(f"No cell has {bm.MIN_POSTPULSE_S:g} s of dye recording after the pulse: "
                       "uptake window not set (lower --min-postpulse-s).")

    logger.info("\n" + "=" * 50)
    logger.info("PHASE 2: PER-GROUP MECHANICS")
    logger.info("=" * 50)

    all_mechanics_dfs = []
    all_scalars_dfs   = []

    for group_key, traps in all_grouped_data.items():
        grouped_data_chunk = {group_key: traps}

        mech_df = bm.run_all_mechanics(
            grouped_data_chunk, 
            r_eff=r_eff, 
            C=bm.HALFSPACE_C, 
            r2_floor=r2_floor,
            mi_r2_floor_asp=0.85,
            mi_r2_floor_ep=0.80,
            global_asp_dur=global_asp_dur,
            global_pre_dur=global_pre_dur,
            global_whole_dur=global_whole_dur,
            control_data=all_grouped_data,
        )
        all_mechanics_dfs.append(mech_df)

        scalar_df = bfh.extract_all_scalars(grouped_data_chunk)
        all_scalars_dfs.append(scalar_df)

    if not all_mechanics_dfs:
        logger.error("No valid experiment folders found or processed. Aborting pipeline.")
        return

    logger.info("\n" + "=" * 50)
    logger.info("PHASE 3: GLOBAL AGGREGATION & THESIS PLOTS")
    logger.info("=" * 50)

    mechanics_df = pd.concat(all_mechanics_dfs, ignore_index=True)
    df_scalars   = pd.concat(all_scalars_dfs,   ignore_index=True)
    # Readouts on the common windows, without any fit: dye dF/F0 of every
    # region at the end of the uptake window, and actin in equal windows just
    # before and after the pulse.
    mechanics_df = bm.attach_uptake_at_common_time(all_grouped_data, mechanics_df, uptake_window)
    if uptake_window:
        ep_dye = mechanics_df[(mechanics_df['Condition_Type'] == 'EP')
                              & mechanics_df[[f'Uptake_{R}_dFF0_at_T' for R in bm.REGION_FIT_COLUMNS]].notna().any(axis=1)]
        logger.info(f"Uptake cohort: {int(ep_dye['Uptake_Included'].sum())} of {len(ep_dye)} pulsed cells "
                    f"reaching {uptake_window:.0f} s kept; {int(ep_dye['Uptake_Efflux'].sum())} left out for "
                    f"efflux (dF/F0 < -{bm.EFFLUX_LIMIT:g}), "
                    f"{int((~ep_dye['Uptake_Trace_Complete'].astype(bool)).sum())} for gaps in the trace "
                    "(aspiration-only control kept)")
    actin_window = min(w for w in (global_pre_dur, uptake_window) if w) if (global_pre_dur or uptake_window) else None
    mechanics_df = bm.attach_actin_pulse_windows(all_grouped_data, mechanics_df, actin_window)

    raw_path = bl.table(out, 'results')
    mechanics_df.to_csv(raw_path, index=False)
    logger.info(f"Saved results to: {raw_path.relative_to(results_dir)}  ({len(mechanics_df)} traps)")

    # ------------------------------------------------------------------
    # Filter all_grouped_data to the pure ASP viscoelastic cohort
    # ------------------------------------------------------------------
    asp_pass_mask = (
        (mechanics_df['Condition_Type'] == 'ASP')
        & mechanics_df['Best_Model'].notna()
        & mechanics_df['E_Pa'].notna()
        & (mechanics_df['Visco_R2_Flag'] == True)
    )
    accepted_pairs = set(zip(
        mechanics_df.loc[asp_pass_mask, 'Experiment_Folder'],
        mechanics_df.loc[asp_pass_mask, 'Trap_ID'],
    ))
    n_asp = int((mechanics_df.loc[asp_pass_mask, 'Condition_Type'] == 'ASP').sum())
    logger.info(
        f"Viscoelastic-passing cohort: {len(accepted_pairs)} "
        f"(Experiment_Folder, Trap_ID) pairs accepted "
        f"[{n_asp} pure ASP cells]."
    )

    filtered_grouped_data = DiskBackedDict(cache_root / "visco")
    for gk, traps in all_grouped_data.items():
        if traps and traps[0].metadata.condition_type != "ASP":
            continue
        kept = [
            t for t in traps
            if (t.metadata.full_path.name, t.trap_id) in accepted_pairs
        ]
        if kept:
            filtered_grouped_data.update({gk: kept})

    if filtered_grouped_data.keys() and (bparts.enabled('aspiration') or bparts.enabled('actin')):
        # Cross-treatment ASP figures land in claim1_combined_dir; per-
        # treatment trap boxplots and best-fit multipanels are routed
        # via claim1_treatment_map into 1_Aspiration_Mechanics/<Treatment>/.
        _try("Thesis Plot Suite",
             tp.run_thesis_plots,
             filtered_grouped_data, mechanics_df,
             claim1_combined_dir, r_eff, global_asp_dur,
             claim1_treatment_map)

    # ------------------------------------------------------------------
    # Claim 1 completion — actin, trap-dependency, body-volume sanity.
    # These are ASP-only figures showing that the platform detects the
    # CytD softening and that the readout doesn't confound with trap
    # position; body volume vs E is intentionally shown even though it
    # is not null (see chapter interpretation). All are cross-treatment
    # so they go to claim1_combined_dir.
    # ------------------------------------------------------------------
    if filtered_grouped_data.keys() and (bparts.enabled('aspiration') or bparts.enabled('actin')):
        _try("Thesis Claim 1 Plots",
             tp.run_thesis_claim1_plots,
             filtered_grouped_data, mechanics_df,
             claim1_combined_dir, global_asp_dur,
             claim1_treatment_map)

    # Actin before the pulse over time, aspiration-only and pulsed cells over
    # the common pre-pulse window (needs every cell, not only the
    # aspiration-only cohort above).
    if bparts.enabled('actin'):
        _try("Actin over time before the pulse",
             tp.plot_thesis_asp_actin_trace_by_condition,
             all_grouped_data, mechanics_df, claim1_combined_dir, global_pre_dur)

    # Cell size and solidity per cohort (before the pulse): 1_Mechanics.
    if bparts.enabled('shape'):
        _try("Cell size and solidity",
             plot_cell_size_and_solidity,
             mechanics_df, prepulse_combined_dir)

    # Pre-pulse viscoelastic fit of every cell (the fits behind the pre-pulse
    # viscoelastic SuperPlot), one PDF per cohort: 1_Mechanics/<cohort>/.
    if bparts.enabled('prepulse'):
        _try("Pre-pulse viscoelastic fit per cell",
             plot_prepulse_visco_fit_panels,
             all_grouped_data, prepulse_combined_dir, prepulse_bucket_map,
             r_eff, global_pre_dur)

    # ------------------------------------------------------------------
    # Pre-pulse cohort filter (both ASP and EP-pre): now uses the
    # matched-window viscoelastic fits (PrePulse_Visco_R2_Flag) instead
    # of the old model-independent pre-pulse fits.
    # ------------------------------------------------------------------
    pp_pass_mask = mechanics_df['PrePulse_Best_Model'].notna() & (mechanics_df['PrePulse_Visco_R2_Flag'] == True)

    ep_treatments = set(
        mechanics_df.loc[mechanics_df['Condition_Type'] == 'EP', 'Treatment'].dropna().unique()
    )
    if ep_treatments:
        asp_treatment_matches = (
            (mechanics_df['Condition_Type'] == 'ASP')
            & mechanics_df['Treatment'].isin(ep_treatments)
        )
        keep_non_asp = mechanics_df['Condition_Type'] != 'ASP'
        common_conditions_mask = asp_treatment_matches | keep_non_asp
        pp_pass_mask = pp_pass_mask & common_conditions_mask

    pp_accepted_pairs = set(zip(
        mechanics_df.loc[pp_pass_mask, 'Experiment_Folder'],
        mechanics_df.loc[pp_pass_mask, 'Trap_ID'],
    ))

    mi_filtered_grouped_data = DiskBackedDict(cache_root / "prepulse")
    for gk, traps in all_grouped_data.items():
        kept = [
            t for t in traps
            if (t.metadata.full_path.name, t.trap_id) in pp_accepted_pairs
        ]
        if kept:
            mi_filtered_grouped_data.update({gk: kept})

    # ------------------------------------------------------------------
    # MI_Whole cohort filter (whole-trace comparison)
    # ------------------------------------------------------------------
    mi_whole_pass_mask = mechanics_df['MI_Whole_Best_Model'].notna() & (mechanics_df['MI_Whole_R2_Flag'] == True)
    
    if ep_treatments:
        asp_treatment_matches_w = (
            (mechanics_df['Condition_Type'] == 'ASP')
            & mechanics_df['Treatment'].isin(ep_treatments)
        )
        keep_non_asp_w = mechanics_df['Condition_Type'] != 'ASP'
        mi_whole_pass_mask = mi_whole_pass_mask & (asp_treatment_matches_w | keep_non_asp_w)

    mi_whole_accepted_pairs = set(zip(
        mechanics_df.loc[mi_whole_pass_mask, 'Experiment_Folder'],
        mechanics_df.loc[mi_whole_pass_mask, 'Trap_ID'],
    ))

    mi_whole_filtered_grouped_data = DiskBackedDict(cache_root / "mi_whole")
    for gk, traps in all_grouped_data.items():
        kept = [
            t for t in traps
            if (t.metadata.full_path.name, t.trap_id) in mi_whole_accepted_pairs
        ]
        if kept:
            mi_whole_filtered_grouped_data.update({gk: kept})

    # ------------------------------------------------------------------
    # Attrition CSV (per-experiment tally of every candidate detection file)
    # ------------------------------------------------------------------
    attrition_df = loader.get_attrition_df()
    if not attrition_df.empty:
        attrition_path = bl.table(out, 'attrition')
        attrition_df.to_csv(attrition_path, index=False)
        logger.info(f"Saved attrition tally: {attrition_path.name}  "
                    f"({len(attrition_df)} experiments)")
        # The same counts as a flow figure, next to the table: condition ->
        # analysed / excluded (and why) -> viscoelastic fit.
        _try("Cell attrition flow", attrition_flow.plot_attrition_flow,
             attrition_df, mechanics_df,
             bl.table(out, 'attrition_flow'), r2_floor)

    # ------------------------------------------------------------------
    # Figure-data bundle: every value behind a Chapter 3 figure, written to
    # CSV so figures can be redrawn without re-running the pipeline. The
    # per-cell scalars already live in mechanics_results_all_traps.csv; this
    # adds the time series, which previously existed only in memory.
    # ------------------------------------------------------------------
    _try("Figure Data Export",
         tfd.export_all,
         all_grouped_data, mechanics_df, attrition_df, out['figure_data_parent'])

    if mi_filtered_grouped_data.keys() and bparts.enabled('prepulse'):
        # Cross-cohort pre-pulse figures land in prepulse_combined_dir;
        # per-bucket Thesis_MI_Boxplot_*.pdf files are routed via
        # prepulse_bucket_map into 2_Before_Pulse/Aspiration/ and /<pulse>/.
        _try("Thesis Pre-Pulse Plot Suite",
             tp.run_thesis_mi_prepulse_plots,
             mi_filtered_grouped_data, mechanics_df,
             prepulse_combined_dir, global_pre_dur,
             prepulse_bucket_map)

    # ------------------------------------------------------------------
    # Claim 2 core — fate-mechanics story (Batch 3a).
    # Uses the FULL grouped data (not the pre-pulse-filtered subset) so
    # ruptured EP cells are visible. Filtering by fate + fit quality
    # happens inside each plot function. Pre-pulse fate boxplot lands
    # under 2_Before_Pulse/All_conditions/, whole-trace fate boxplot and the
    # whole-trace-by-fate trace plot under 4_Whole_Trace/All_conditions/.
    # ------------------------------------------------------------------
    if bparts.enabled('prepulse') or bparts.enabled('wholetrace'):
        _try("Thesis Claim 2 Core Plots",
             tp.run_thesis_claim2_plots,
             all_grouped_data, mechanics_df,
             prepulse_combined_dir, global_whole_dur, whole_trace_combined_dir,
             global_pre_dur)

    # ------------------------------------------------------------------
    # Fate cohort figures: pie chart per pulse condition + per-trap
    # intact/ruptured stacked bar per pulse condition. Both belong to
    # 3_At_Pulse; per-condition PDFs go into 3_At_Pulse/<pulse>/
    # via at_pulse_duration_map, while the
    # cross-condition CSV (Thesis_Fate_Counts_by_Pulse.csv) stays in
    # at_pulse_combined_dir.
    # ------------------------------------------------------------------
    if bparts.enabled('fate'):
        _try("Fate Pies",       tp.plot_thesis_fate_counts,
             mechanics_df, attrition_df, at_pulse_combined_dir,
             at_pulse_duration_map)
        _try("Fate Per Trap",   tp.plot_thesis_fate_per_trap,
             mechanics_df, at_pulse_combined_dir,
             at_pulse_duration_map)

    # ------------------------------------------------------------------
    # Claim 2 EP-uptake / actin figures (Batch 3b):
    #   - Mean WT volume-normalised uptake trace I(t) across ASP / 100us / 5ms
    #   - Paired pre/post actin boxplots per treatment × pulse
    #   - Time-resolved mean actin trace aligned to the pulse frame
    # These use the full grouped data because they need the per-trap
    # actin / uptake CSVs; filtering to the analysis cohort happens
    # inside each plot function via mechanics_df. Routed to 3_At_Pulse
    # combined since all three are aligned to the pulse.
    # ------------------------------------------------------------------
    if bparts.enabled('uptake') or bparts.enabled('actin') or bparts.enabled('wholetrace'):
        _try("Thesis Claim 2 Uptake / Actin Plots",
             tp.run_thesis_claim2_uptake_actin_plots,
             all_grouped_data, mechanics_df, at_pulse_combined_dir,
             at_pulse_duration_map)

    # Dye timing per region (tip / protrusion / body pole / body): onset and
    # half-rise times from each experiment's trap_summary.csv, delays between
    # regions and mean dF/F0 per region, aligned to the pulse.
    if bparts.enabled('uptake'):
        _try("Dye region timing (onset, t50, delays, mean traces)",
             run_dye_region_analysis,
             all_grouped_data, at_pulse_combined_dir,
             bp.treatments_with_pulse(mechanics_df))

        for _t in bp.treatments_with_pulse(mechanics_df):
            _try(f"Uptake per region ({_t})", questions.plot_uptake_by_region,
                 all_grouped_data, at_pulse_combined_dir, _t)
            _try(f"Uptake tip and pole ({_t})", questions.plot_uptake_tip_and_pole,
                 all_grouped_data, at_pulse_combined_dir, _t)
            # Uptake read off every trace at the common time after the pulse
            # (no fit: the traces do not plateau), per condition and per trap.
            _try(f"Uptake at the common time ({_t})", questions.plot_uptake_at_common_time,
                 mechanics_df, at_pulse_combined_dir, _t)
            _try(f"Uptake at the common time vs trap and E field ({_t})", questions.plot_uptake_vs_trap,
                 mechanics_df, at_pulse_combined_dir, _t)

        _try("Uptake plots (mean trace, per-trap A, correlations)",
             register_uptake_plots,
             all_grouped_data, mechanics_df, whole_trace_combined_dir,
             bp.treatments_with_pulse(mechanics_df))   # e.g. ('WT',) or ('LifeAct',)

    # ------------------------------------------------------------------
    # Whole-trace MI plots (4_Whole_Trace/All_conditions/).
    # Includes the 5ms cohort which is too short pre-pulse for a matched
    # viscoelastic fit but produces usable whole-trace MI fits.
    # ------------------------------------------------------------------
    if mi_whole_filtered_grouped_data.keys() and bparts.enabled('wholetrace'):
        _try("Whole-Trace MI Plot Suite",
             tp.run_thesis_mi_wholetrace_plots,
             mi_whole_filtered_grouped_data, mechanics_df,
             whole_trace_combined_dir, global_whole_dur)

    # Central questions 3 and 5: creep rate before vs after the pulse (with
    # the aspiration-only control), power law over the whole recording, and
    # the correlations between the pre-pulse parameters.
    if bparts.enabled('wholetrace'):
        _try("Creep rate before vs after the pulse",
             questions.plot_creep_rate_before_after, mechanics_df, whole_trace_combined_dir)
        _try("Creep rate fits per cell (supplementary)",
             questions.plot_creep_rate_fits, all_grouped_data, mechanics_df, whole_trace_combined_dir)
        _try("Power law over the whole recording",
             questions.plot_power_law_whole, mechanics_df, whole_trace_combined_dir)
    if bparts.enabled('prepulse'):
        _try("Parameter correlation matrix",
             questions.plot_parameter_correlation_matrix, mechanics_df, prepulse_combined_dir)
        _try("Parameter correlation scatter plots (supplementary)",
             questions.plot_parameter_correlation_scatter, mechanics_df, prepulse_combined_dir)

    logger.info("\n=== THESIS ANALYSIS COMPLETE ===")

if __name__ == "__main__":
    import sys
    sys.exit(main())