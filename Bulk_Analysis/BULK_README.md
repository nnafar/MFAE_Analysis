# Bulk analysis: what each file does

The bulk analysis reads the per-experiment output folders made by
`MFA_analysis.py`, groups them by condition (cell type, treatment, pressure,
voltage, pulse length), fits mechanics/uptake per cell, and makes
cross-experiment plots.

Input folder: `C:\GitHub\MFAE_Analysis\Output` (set at the top of `main()`
in both master scripts). Results go to `Output\Bulk_Analysis_results\YYMMDD\`.

## How data flows

```
 Output\<experiment folders>
        |
        v
 bulk_file_handling.py   reads folder names + CSVs  ->  TrapData objects
        |
        v
 bulk_mechanics.py       fits per cell              ->  mechanics_df (one row per cell)
        |
        v
 plotting files          make figures from TrapData + mechanics_df
```

## Which script do I run?

| Script | Use it for | Run |
|---|---|---|
| **`master_bulk_thesis.py`** | Thesis figures, sorted into `claim1_asp/`, `claim2_ep_vs_asp/`, `mechanics/`, plus a `Figure_Data/` CSV bundle | `python master_bulk_thesis.py` |
| `master_bulk_pipeline.py` | Older exploratory run: per-group checking plots (multipanels, distributions, spatial) | `python master_bulk_pipeline.py` |

If unsure, use `master_bulk_thesis.py`.

## The files, by job

**Loading and maths (no plots)**

| File | Job |
|---|---|
| `bulk_file_handling.py` | Parses folder names (`YYMMDD_Cell_Treatment_Chip_Exp-xxxxPa-xxxV-xxms-framexx`), loads the per-trap CSVs, reads fate tags (`_R`, `_DOA`, `_R0`, ...), recomputes volumes |
| `bulk_mechanics.py` | All fitting: viscoelastic (KV / Jeffreys / Burgers), model-independent (linear / power law), uptake exponentials, actin pre/post means |
| `thesis_figure_data.py` | Exports every value behind the thesis figures to CSV so figures can be redrawn without re-running |

**Style**

| File | Job |
|---|---|
| `bulk_utils.py` | Colours, fonts, the cell-type x protocol colour grammar (`MFA_STYLE_COLOR`), `save_plot_pdf`. The image-processing half of this file is a copy of `Utils_MFA.py` and is not used by the bulk analysis |

**Plotting**

| File | Called by | Makes |
|---|---|---|
| `thesis_plotting.py` | thesis | Main thesis figures: ASP mechanics, pre-pulse/whole-trace comparisons, fate pies, actin around pulse |
| `thesis_plotting_uptake.py` | thesis | Dye-uptake thesis figures and tables |
| `thesis_plotting_actin_by_fate.py` | `thesis_plotting.py` | Actin figures split intact vs ruptured |
| `bulk_plotting.py` | pipeline (+ helpers used by thesis) | Per-group checking plots: multipanels, distributions, tau, Spearman |
| `bulk_spatial.py` | pipeline | EP uptake vs trap position (field gradient), heatmaps |
| `bulk_plotting_intact.py` | pipeline | Intact-only plots A-G. **Currently broken, see below** |

## Where to change things

| I want to... | Edit |
|---|---|
| Change input/output folder | `output_root_dir` in the master script |
| Change colours / fonts for all bulk plots | `MFA_STYLE_COLOR`, `PLOT_STYLE` in `bulk_utils.py` |
| Change one thesis figure | find its `plot_thesis_...` function in `thesis_plotting.py` / `thesis_plotting_uptake.py` |
| Change fit models or R2 thresholds | `bulk_mechanics.py`; `r2_floor` in the master script |
| Add a new fate tag | `ANALYSIS_TAG_MAP` / `EXCLUSION_TAG_MAP` in `bulk_file_handling.py` |

## Adding a new condition (e.g. 1 ms, LifeAct)

The thesis code has the known conditions written out in several places.
A new pulse length or treatment is loaded fine but is then dropped or drawn
grey by many thesis plots until it is added to these lists:

- `bulk_utils.py`: `STYLE_CELL_TYPES`, `STYLE_PROTOCOLS`, `MFA_STYLE_COLOR`, `get_protocol_key`
- `thesis_plotting.py`: `_TREATMENT_ORDER` (line ~2272), the `('100us', '5ms')` checks
- `thesis_plotting_uptake.py`: `CONDITION_ORDER`, `PULSE_ORDER`, `_condition_color`
- `thesis_plotting_actin_by_fate.py`: `_TREATMENT_ORDER`, `_EP_PULSE_ORDER`
- `master_bulk_thesis.py`: the `100V_100us` / `100V_5ms` output folder maps

## Known problems (Nov 2026)

1. `bulk_file_handling.py` line ~436 uses `full_duration`, which is never
   defined. Loading crashes on the first trap. Delete lines 435-440 (the
   "fall back to the filtered file" block); nothing uses the value.
2. `bulk_plotting_intact.py` uses `trap.full_experiment_duration` and
   `metadata.experiment_id`, which no longer exist, so every plot in it fails.
3. `master_bulk_pipeline.py` line 342 passes `grouped_data`, which is
   undefined (should be `all_grouped_data`). Also has duplicate imports at
   lines 32-36.
