# -*- coding: utf-8 -*-
"""
Folder layout of one bulk-analysis run (mfae/bulk/run.py).

Output/Bulk_Analysis_results/<setup>/<YYMMDD>/   (setup e.g. Asymmetric_Efield)
    README.txt                    what every folder and file holds
    0_Tables/                     the numbers: one row per trap, attrition, Figure_Data/
    1_Mechanics/                  viscoelastic fits, max protrusion length, cell size and solidity
    2_Electroporation/            what the pulse did: fate, dye uptake, dye timing per region
    3_Actin/                      actin traces and baselines
    4_Combined/                   model-free fits and everything relating two of the above
                                  (mechanics vs fate or uptake, actin vs mechanics, trap position)

Inside each category:
    Tables/                                  every .csv and .tex of the category
    Figures/Conditions_compared/             cohorts pooled and compared (SuperPlots, mean traces,
                                             correlations)
    Figures/Single_condition/<cohort>/       one cohort only (fit of every cell, value per trap, fate)
Cohorts: Aspiration_<Treatment> (aspiration-only cells of one treatment),
Aspiration_pooled (all aspiration-only cells, as a cohort of the before-pulse
comparisons), <pulse> (e.g. 100V_5ms).

The plot code writes into phase folders (aspiration / before the pulse / at
the pulse / whole recording) under _staging/; at the end of the run
rename_outputs() gives every file a plain name and sort_into_categories()
moves it to its category by that name (CATEGORY_RULES). The phase is in the
file name (..._before_pulse_..., ..._whole_recording_...).
"""

import re
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

ALL_TREATMENTS = "All_treatments"
ALL_CONDITIONS = "All_conditions"
ASPIRATION = "Aspiration"

STAGING = "_staging"

# Phase folders the plot code writes into (under _staging/), as before.
FOLDERS = {
    # key:      folder name
    'asp':      "1_Aspiration_Mechanics",
    'pre':      "2_Before_Pulse",
    'at':       "3_At_Pulse",
    'whole':    "4_Whole_Trace",
}

TABLES_FOLDER = ("0_Tables", "The numbers behind everything: one row per trap, how many cells were "
                             "found/analysed/excluded and why, and every value plotted in the figures "
                             "(Figure_Data/).")

# The four output categories: key -> (folder name, description)
CATEGORIES = {
    'mechanics':       ("1_Mechanics",       "Mechanics of the cells: viscoelastic fits of the protrusion "
                                             "length (aspiration-only cells, and pulsed cells before the "
                                             "pulse), maximum protrusion length, cell size and solidity, "
                                             "protrusion length over time before the pulse, intact vs "
                                             "ruptured before the pulse."),
    'electroporation': ("2_Electroporation", "What the pulse did: cell fate (intact / ruptured) per "
                                             "condition and trap, dye uptake over time (common window), uptake "
                                             "read at the common time per condition and per trap, and where the dye enters first (onset and half-rise "
                                             "time per region)."),
    'actin':           ("3_Actin",           "Actin: baseline per treatment, actin over time, around the "
                                             "pulse, and before vs after it."),
    'combined':        ("4_Combined",        "Model-free fits of the protrusion length (linear, power law) "
                                             "and everything relating two of the categories: uptake vs mechanics, actin vs mechanics, protrusion "
                                             "length around the pulse and over the whole recording, trap "
                                             "position and parameter correlations."),
}

# Plain file-name prefix -> category. First match wins; checked before the
# keyword fallback in category_of(). Cross-category figures go to 'combined'.
CATEGORY_RULES = [
    # combined first where a name would otherwise match a single category
    ("Protrusion_length_whole_recording",            'combined'),
    ("Protrusion_length_around_pulse",               'combined'),
    ("Actin_vs_viscoelastic",                        'combined'),
    ("Uptake_plateau_vs_",                           'combined'),
    ("Uptake_at_common_time_vs_",                           'combined'),
    ("Uptake_plateau_correlations",                  'combined'),
    ("Uptake_at_common_time_correlations",                  'combined'),
    ("Uptake_vs_mechanics",                          'combined'),
    ("Mechanics_uptake_and_trap_position",           'combined'),
    ("Cell_size_by_trap_position",                   'combined'),
    ("Trap_position_heatmap",                        'combined'),
    ("Trend_along_the_trap_row",                     'combined'),
    ("Parameter_correlations",                       'combined'),
    ("Parameter_correlation",                        'combined'),
    ("Creep_rate",                                   'combined'),
    ("Power_law_parameters",                         'combined'),
    ("Model-free",                                   'combined'),
    # mechanics
    ("Viscoelastic",                                 'mechanics'),
    ("Max_protrusion_length",                        'mechanics'),
    ("Protrusion_length_over_time",                  'mechanics'),
    ("Protrusion_length_before_pulse",               'mechanics'),
    ("Mechanics_by_trap_position",                   'mechanics'),
    ("Body_volume_vs_stiffness",                     'mechanics'),
    ("Cell_size_and_solidity",                       'mechanics'),
    ("Cell_body_",                                   'mechanics'),
    ("Cell_protrusion_area",                         'mechanics'),
    ("Protrusion_Dist",                              'mechanics'),
    # electroporation
    ("Fate_",                                        'electroporation'),
    ("Uptake",                                       'electroporation'),
    ("Dye_",                                         'electroporation'),
    # actin
    ("Actin_",                                       'actin'),
]


def category_of(filename: str) -> str:
    """Category key of one output file, from its plain name; unknown names go to 'combined'."""
    name = plain_name(Path(filename).name)
    low = name.lower()
    for prefix, cat in CATEGORY_RULES:
        if low.startswith(prefix.lower()):
            return cat
    for word, cat in (("actin", 'actin'), ("uptake", 'electroporation'), ("dye", 'electroporation'),
                      ("fate", 'electroporation'), ("visco", 'mechanics')):
        if word in low:
            return cat
    return 'combined'


TABLES = {
    'results':   ("mechanics_results_all_traps.csv",
                  "one row per trap: metadata, fate, every fitted parameter and fit-quality flag"),
    'attrition': ("attrition_per_experiment.csv",
                  "per experiment: cells found, analysed and excluded (with reason)"),
    'attrition_flow': ("Cell_attrition_flow.pdf",
                  "the same counts as a flow figure: condition -> analysed or excluded (and why) "
                  "-> viscoelastic fit passed, failed or not fitted"),
}

FIGURE_DATA_NOTE = ("every value behind the figures (traces per channel, mechanics, attrition), "
                    "to redraw figures without rerunning: thesis_figure_data.load_all(<this folder>)")

# --------------------------------------------------------------------------
# File names
# --------------------------------------------------------------------------
# The plot code saves under its historical names (Thesis_..., MI_..., ...).
# At the end of a run every file is renamed by the table below to a plain
# name: what is shown, then how it is grouped, then the cohort. The folder
# already says the phase (before the pulse / at the pulse / whole recording)
# and the condition. Abbreviations are written out:
#     ASP -> aspiration, EP -> pulsed, Visco -> viscoelastic,
#     MI -> model-free (fits of L(t) without a material model: linear, power law),
#     Uref -> uptake read at the common time after the pulse (end of the common
#     post-pulse window), A -> uptake plateau (fitted; no longer made by the run).
# (regex on the file stem, replacement); first match wins. \1 etc. is the
# cohort part of the old name, cleaned by _cohort().
RENAMES = [
    # 1_Aspiration_Mechanics
    (r"^Thesis_ASP_Actin_F0_Boxplots?$",                 "Actin_baseline_by_condition"),
    (r"^Thesis_ASP_Actin_Baselines$",                    "Actin_over_time_aspiration_only"),
    (r"^Thesis_ASP_Actin_Trace_by_Condition$",           "Actin_over_time_before_pulse_by_condition"),
    (r"^Thesis_ASP_Actin_vs_E$",                         "Actin_vs_viscoelastic_parameters"),
    (r"^Thesis_ASP_BodyVolume_vs_E$",                    "Body_volume_vs_stiffness_E"),
    (r"^Thesis_ASP_ProtLength_vs_Mechanics$",            "Max_protrusion_length_vs_viscoelastic_parameters"),
    (r"^Thesis_ASP_Trap_Dependency$",                    "Mechanics_by_trap_position"),
    (r"^Thesis_ASP_Visco_Model_Selection_Frequency$",    "Viscoelastic_model_chosen_counts"),
    (r"^MI_Model_Selection_Frequency$",                  "Model-free_model_chosen_counts"),
    (r"^Thesis_ASP_Visco_Parameter_Boxplots$",           "Viscoelastic_parameters_by_treatment"),
    (r"^Thesis_Combined_Protrusion_Dynamics_ASP$",       "Protrusion_length_over_time_by_treatment"),
    (r"^(?:Thesis_)?ASP_BestFit_Panel_(.+)$",            "Viscoelastic_fit_per_cell_{1}"),
    (r"^Thesis_Boxplot_(.+?)_ASP$",                      "Max_protrusion_length_per_trap_{1}"),
    (r"^Thesis_Boxplot_(.+)$",                           "Max_protrusion_length_per_trap_{1}"),
    # 2_Before_Pulse
    (r"^Thesis_Combined_Protrusion_Dynamics_MI$",        "Protrusion_length_before_pulse_by_condition"),
    (r"^Thesis_Combined_PrePulse_Trace_by_Fate$",        "Protrusion_length_before_pulse_by_fate"),
    (r"^Thesis_PrePulse_Visco_Parameter_Boxplots$",      "Viscoelastic_parameters_before_pulse_by_condition"),
    (r"^Thesis_Fate_PrePulse_Visco_Boxplots$",           "Viscoelastic_parameters_before_pulse_by_fate"),
    (r"^Thesis_MI_Boxplot_(.+)$",                        "Max_protrusion_length_per_trap_{1}"),
    (r"^Thesis_MI_PerTrap_Params_(.+)$",                 "Model-free_parameters_per_trap_before_pulse_{1}"),
    (r"^Thesis_MI_Parameter_Boxplots$",                  "Model-free_parameters_before_pulse_by_condition"),
    (r"^MI_Fits_Panel_(.+)$",                            "Model-free_fit_per_cell_before_pulse_{1}"),
    (r"^Thesis_PrePulse_Mechanics_Correlations_(.+?)_Uref$", "Uptake_at_common_time_vs_viscoelastic_parameters_{1}"),
    (r"^Thesis_PrePulse_Mechanics_Correlations_(.+)$",   "Uptake_plateau_vs_viscoelastic_parameters_{1}"),
    # 3_At_Pulse
    (r"^Thesis_Fate_Pie_(.+)$",                          "Fate_pie_{1}"),
    (r"^Thesis_Fate_PerTrap_(.+)$",                      "Fate_per_trap_{1}"),
    (r"^Thesis_Fate_Counts_by_Pulse$",                   "Fate_counts_by_pulse"),
    (r"^Thesis_EP_Actin_Around_Pulse_(.+)_ByFate$",      "Actin_around_pulse_by_fate_{1}"),
    (r"^Thesis_EP_Actin_Around_Pulse_(.+)$",             "Actin_around_pulse_{1}"),
    (r"^Thesis_EP_Protrusion_Around_Pulse_(.+)$",        "Protrusion_length_around_pulse_{1}"),
    (r"^Thesis_EP_Actin_PrePost_Paired_ByFate$",         "Actin_before_vs_after_pulse_by_fate"),
    (r"^Thesis_EP_Actin_PrePost_Paired$",                "Actin_before_vs_after_pulse"),
    (r"^Thesis_(.+?)_MeanUptakeTrace$",                  "Uptake_over_time_by_condition_{1}"),
    (r"^Thesis_Uptake_Mean_Trace_BodyProt_(.+)$",        "Uptake_over_time_body_and_protrusion_{1}"),
    (r"^Thesis_Uptake_Mean_Trace_ByFitSubset_(.+)$",     "Uptake_over_time_by_fit_quality_{1}"),
    (r"^Thesis_Uptake_Amplitude_Per_Trap_(.+)$",         "Uptake_plateau_per_trap_{1}"),
    (r"^Thesis_Uptake_BestFit_Panel_(.+)$",              "Uptake_fit_per_cell_{1}"),
    (r"^Thesis_Uptake_Kinetics_(.+?)_tau_only_(.+)$",    "Uptake_kinetics_table_{1}_{2}"),
    (r"^Thesis_Uptake_Kinetics_(.+)$",                   "Uptake_kinetics_table_{1}"),
    (r"^Thesis_Uptake_vs_ProtLength_(.+?)_Uref$",        "Uptake_at_common_time_vs_protrusion_length_{1}"),
    (r"^Thesis_Uptake_vs_ProtLength_(.+)$",              "Uptake_plateau_vs_protrusion_length_{1}"),
    (r"^Thesis_Uptake_Correlation_Sweep_(.+?)_Uref_dilution_check$",
                                                         "Uptake_at_common_time_correlations_{1}_dilution_check"),
    (r"^Thesis_Uptake_Correlation_Sweep_(.+?)_Uref$",    "Uptake_at_common_time_correlations_{1}"),
    (r"^Thesis_Uptake_Correlation_Sweep_(.+?)_A$",       "Uptake_plateau_correlations_{1}"),
    (r"^Thesis_Mechanics_vs_Uptake_(.+)$",               "Uptake_vs_mechanics_{1}"),
    (r"^Thesis_Spatial_Mech_Uptake_3D_(.+)$",            "Mechanics_uptake_and_trap_position_3D_{1}"),
    # 4_Whole_Trace
    (r"^Thesis_Combined_WholeTrace_Trace_by_Fate$",      "Protrusion_length_whole_recording_by_fate"),
    (r"^Thesis_EP_WholeTrace_by_Fate$",                  "Protrusion_length_whole_recording_by_pulse_and_fate"),
    (r"^Thesis_Fate_WholeTrace_MI_Boxplots$",            "Model-free_parameters_whole_recording_by_fate"),
    (r"^Thesis_EP_Fate_MI_Boxplots$",                    "Model-free_parameters_by_fate"),
    (r"^Thesis_MI_WholeTrace_Parameter_Boxplots$",       "Model-free_parameters_whole_recording_by_condition"),
    (r"^Thesis_MI_WholeTrace_Protrusion_Dynamics$",      "Protrusion_length_whole_recording_by_condition"),
    (r"^Thesis_MI_WholeTrace_PerTrap_Params_(.+)$",      "Model-free_parameters_per_trap_whole_recording_{1}"),
    (r"^MI_WholeTrace_Fits_Panel_(.+)$",                 "Model-free_fit_per_cell_whole_recording_{1}"),
    (r"^Thesis_MI_Whole_Mechanics_Correlations_(.+?)_Uref$", "Uptake_at_common_time_vs_model-free_parameters_{1}"),
    (r"^Thesis_MI_Whole_Mechanics_Correlations_(.+)$",   "Uptake_plateau_vs_model-free_parameters_{1}"),
    # trap position, correlations
    (r"^spatial_cell_size_(.+)$",                        "Cell_size_by_trap_position_{1}"),
    (r"^spatial_heatmap_(.+)$",                          "Trap_position_heatmap_{1}"),
    (r"^spatial_trap_gradient_(.+)$",                    "Trend_along_the_trap_row_{1}"),
    (r"^spearman_parameter_pairplot(.*)$",               "Parameter_correlations{1}"),
]
_COMPILED = [(re.compile(p, re.IGNORECASE), r) for p, r in RENAMES]


# --------------------------------------------------------------------------
# Core figures: the ones that answer the central questions of the bulk
# analysis. Every other figure is made only with --extras (parts.EXTRAS);
# tables (.csv, .tex) are always written. Prefixes of the plain file names.
# --------------------------------------------------------------------------
CORE_FIGURES = {
    "Q0 overview": (
        "Cell_attrition_flow",
    ),
    "Q1 mechanics before the pulse (aspiration-only and pulsed overlaid; intact vs ruptured)": (
        "Protrusion_length_before_pulse_by_fate",
        "Viscoelastic_parameters_before_pulse_by_fate",
        "Viscoelastic_parameters_by_treatment",
        "Viscoelastic_fit_per_cell",
    ),
    "Q2 dye uptake per region over a common window, uptake at the common time per condition and per trap (vs E field), aspiration-only control": (
        "Uptake_over_time_body_and_protrusion",
        "Uptake_over_time_tip_and_pole",
        "Uptake_over_time_by_region",
        "Uptake_at_common_time_by_condition",
        "Uptake_at_common_time_vs_trap",
        "Dye_region_onset",
    ),
    "Q3 mechanics after the pulse: creep rate before vs after, power law over the whole recording": (
        "Creep_rate_before_vs_after_pulse",
        "Creep_rate_fits_per_cell",
        "Protrusion_length_around_pulse",
        "Protrusion_length_whole_recording_by_pulse_and_fate",
        "Power_law_parameters_whole_recording",
        "Model-free_fit_per_cell_whole_recording",
    ),
    "Q4 actin upon the pulse, aspiration-only control": (
        "Actin_around_pulse_by_fate",
        "Actin_before_vs_after_pulse_by_fate",
        "Actin_over_time_before_pulse_by_condition",
        "Actin_baseline_by_condition",
    ),
    "Q5 relations: trap number, protrusion length, viscoelastic parameters, cell area": (
        "Parameter_correlation_matrix",
        "Parameter_correlation_scatter",
        "Uptake_vs_mechanics_correlation_matrix",
        "Uptake_vs_mechanics_scatter",
    ),
}
_CORE_PREFIXES = tuple(p.lower() for group in CORE_FIGURES.values() for p in group)
FIGURE_SUFFIXES = {".pdf", ".png", ".svg", ".jpg", ".jpeg", ".tif", ".tiff", ".eps"}


def is_core(filename: str) -> bool:
    """True when a figure file (old or plain name) answers one of the central questions."""
    stem = Path(plain_name(Path(str(filename)).name)).stem.lower()
    return stem.startswith(_CORE_PREFIXES)


def _cohort(text: str) -> str:
    """Cohort part of an old name, in plain words: 'EP-pre_100V_1ms_(intact)' -> '100V_1ms_intact'."""
    t = str(text)
    t = re.sub(r"(?i)(^|[_ ])EP-(?:pre|whole)(?=[_ ]|$)", r"\1", t)   # the folder says before / whole
    t = re.sub(r"(?i)(^|_)ASP(?=_|$)", r"\1aspiration", t)
    t = t.replace("(", "").replace(")", "")
    t = re.sub(r"[^\w\-]+", "_", t)
    return re.sub(r"_+", "_", t).strip("_")


def plain_name(filename: str) -> str:
    """New name of one output file (the extension is kept); unknown names are cleaned only."""
    p = Path(filename)
    stem = p.stem
    for rx, repl in _COMPILED:
        m = rx.match(stem)
        if m:
            parts = [_cohort(g) for g in m.groups()]
            new = repl
            for k, g in enumerate(parts, 1):
                new = new.replace("{%d}" % k, g)
            return re.sub(r"_+", "_", new).strip("_") + p.suffix
    if stem.startswith("Thesis_"):                       # not in the table: drop the prefix at least
        return _cohort(stem[len("Thesis_"):]) + p.suffix
    return p.name


def rename_outputs(root: Union[str, Path]) -> Dict[str, str]:
    """Rename every figure/table of a run to its plain name; returns {old relative path: new name}."""
    root = Path(root)
    done: Dict[str, str] = {}
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        if f.name == "README.txt" or "Figure_Data" in f.parts:
            continue
        new = plain_name(f.name)
        if new == f.name:
            continue
        target, k = f.with_name(new), 2
        while target.exists():                           # two old names -> one new name: keep both
            target = f.with_name(f"{Path(new).stem}_{k}{Path(new).suffix}")
            k += 1
        f.rename(target)
        done[f.relative_to(root).as_posix()] = target.name
    return done


# File-name prefix -> what the figure shows (for README.txt). First match wins.
PLOT_NOTES = [
    ("Viscoelastic_fit_per_cell_before_pulse", "pre-pulse viscoelastic best fit for every cell of one cohort (the fits behind the before-pulse SuperPlot)"),
    ("Viscoelastic_fit_per_cell",         "viscoelastic best fit for every aspirated cell of one treatment"),
    ("Max_protrusion_length_per_trap",    "maximum protrusion length per trap, one condition"),
    ("Protrusion_length_over_time_by_treatment", "mean protrusion length over time, treatments overlaid"),
    ("Protrusion_length_before_pulse_by_condition", "mean protrusion length before the pulse, cohorts overlaid"),
    ("Protrusion_length_before_pulse_by_fate", "mean protrusion length before the pulse, intact vs ruptured"),
    ("Protrusion_length_whole_recording_by_fate", "mean protrusion length over the recording, intact vs ruptured"),
    ("Protrusion_length_whole_recording_by_pulse_and_fate",
                                          "protrusion length over the recording per pulse, intact vs ruptured"),
    ("Protrusion_length_whole_recording_by_condition", "mean protrusion length over the whole recording"),
    ("Protrusion_length_around_pulse",    "protrusion length aligned to the pulse"),
    ("Mechanics_by_trap_position",        "fitted parameters against trap position (control)"),
    ("Body_volume_vs_stiffness_E",        "cell body volume against stiffness E (control)"),
    ("Max_protrusion_length_vs_viscoelastic", "maximum protrusion length against fitted parameters"),
    ("Actin_vs_viscoelastic",             "actin baseline F0 (ADU) against the viscoelastic parameters, aspiration-only cells"),
    ("Actin_baseline_by_condition",       "actin baseline (F0, before aspiration) per treatment and condition"),
    ("Actin_over_time_before_pulse_by_condition", "actin I/F0 (median, IQR band) from cell entry over the common pre-pulse window: aspiration-only cells and pulsed cells before their pulse, which should overlap"),
    ("Actin_over_time_aspiration_only",   "actin over time of the aspiration-only cells (extra)"),
    ("Actin_around_pulse",                "actin intensity aligned to the pulse"),
    ("Actin_before_vs_after_pulse",       "mean actin I/F0 in equal windows just before and just after the pulse (aspiration only: around the typical pulse time), paired per cell; the window is in the title"),
    ("Viscoelastic_model_chosen_counts",  "how often each viscoelastic model fitted best"),
    ("Model-free_model_chosen_counts",    "how often each model-free fit (linear, power law) fitted best"),
    ("Viscoelastic_parameters_by_treatment", "viscoelastic parameters, treatments compared"),
    ("Viscoelastic_parameters_before_pulse_by_condition", "viscoelastic parameters before the pulse, cohorts compared"),
    ("Viscoelastic_parameters_before_pulse_by_fate", "viscoelastic parameters before the pulse, intact vs ruptured"),
    ("Model-free_parameters_per_trap",    "model-free fit parameters per trap"),
    ("Model-free_parameters_before_pulse_by_condition", "model-free parameters before the pulse, cohorts compared"),
    ("Model-free_parameters_whole_recording_by_condition", "power-law exponent b and prefactor a of the whole trace (cell entry to the common time after the pulse), cohorts compared"),
    ("Model-free_parameters_whole_recording_by_fate", "power-law exponent b and prefactor a of the whole trace, aspiration-only control vs intact pulsed cells"),
    ("Model-free_fit_per_cell_whole_recording", "power law of L(t) for every cell of one condition, cell entry to the common time after the pulse (dashed line: pulse; aspiration only: typical pulse time)"),
    ("Model-free_parameters_by_fate",     "model-free parameters, intact vs ruptured"),
    ("Model-free_fit_per_cell",           "model-free fit of L(t) for every cell of one condition"),
    ("Uptake_plateau_vs_viscoelastic",    "dye uptake plateau against pre-pulse viscoelastic parameters"),
    ("Uptake_at_common_time_vs_viscoelastic",    "dye uptake at the common time against pre-pulse viscoelastic parameters"),
    ("Uptake_plateau_vs_model-free",      "dye uptake plateau against whole-recording model-free parameters"),
    ("Uptake_at_common_time_vs_model-free",      "dye uptake at the common time against whole-recording model-free parameters"),
    ("Uptake_plateau_vs_protrusion_length", "dye uptake plateau against protrusion length"),
    ("Uptake_at_common_time_vs_protrusion_length", "dye uptake at the common time against protrusion length"),
    ("Uptake_plateau_correlations",       "dye uptake plateau correlated with each parameter (table)"),
    ("Uptake_at_common_time_correlations",       "dye uptake at the common time correlated with each parameter (table)"),
    ("Uptake_over_time_by_condition",     "mean dye uptake over time, aspiration vs each pulse"),
    ("Uptake_over_time_body_and_protrusion", "mean dye uptake over time, body and protrusion"),
    ("Uptake_over_time_by_fit_quality",   "mean dye uptake over time, cells split by fit quality"),
    ("Uptake_plateau_per_trap",           "dye uptake plateau per trap position"),
    ("Uptake_fit_per_cell",               "dye uptake fit for every cell"),
    ("Uptake_over_time_by_region",        "mean dye dF/F0 per condition over the common window: protrusion (tip, whole) above, body (pole, whole) below; aspiration-only control first"),
    ("Uptake_over_time_tip_and_pole",     "mean dye dF/F0 of the protrusion tip and the body pole over the common window, conditions overlaid with the aspiration-only control"),
    ("Uptake_fit_parameters_by_region",   "fitted plateau, time constant and share of bi-exponential fits per region and condition"),
    ("Creep_rate_before_vs_after_pulse",  "creep rate in equal windows before and after the pulse, per cell; aspiration-only control"),
    ("Power_law_parameters_whole_recording", "power law L = a t^b + c of the whole trace, cell entry to the common time after the pulse (aspiration only: after the typical pulse time); exponent b and prefactor a, each pulse vs the aspiration-only control and intact vs ruptured; R^2 >= 0.80"),
    ("Parameter_correlation_matrix",      "Spearman correlations (BH-corrected). Left: trap number, max. protrusion length, pre-pulse viscoelastic parameters, cell size, actin baseline (all cells, common pre-pulse window). Right: uptake at the common time (protrusion, body) against trap number, E field, protrusion length, viscoelastic parameters, cell size, per pulse (intact cells). Numbers in the .csv and _uptake.csv"),
    ("Uptake_at_common_time_by_condition", "dye dF/F0 of every cell read at the common time after the pulse (no fit), per region and condition, vs the aspiration-only control; numbers in the .csv"),
    ("Uptake_at_common_time_vs_trap",     "dye dF/F0 at the common time per trap (median with IQR, cells as points) with the simulated E field per trap; Spearman ρ vs trap and vs field; numbers in the .csv"),
    ("Creep_rate_fits_per_cell",          "supplementary: protrusion length and both creep-rate fits of every cell, one file per condition"),
    ("Parameter_correlation_scatter",     "supplementary: the scatter behind every dot of Parameter_correlation_matrix"),
    ("Uptake_vs_mechanics_scatter",       "supplementary: the scatter behind every dot of Uptake_vs_mechanics_correlation_matrix"),
    ("Uptake_kinetics_table",             "uptake time constants and amplitudes (table)"),
    ("Cell_size_and_solidity_per_trap",   "body area, protrusion area and body solidity before the pulse, one row per trap"),
    ("Cell_size_and_solidity_summary",    "cell size and solidity per cohort: cells, experiments, median [IQR], mean of experiment means (table)"),
    ("Cell_body_area_by_condition",       "body area before the pulse per cohort (SuperPlot)"),
    ("Cell_protrusion_area_by_condition", "protrusion area before the pulse per cohort (SuperPlot)"),
    ("Cell_body_solidity_by_condition",   "body solidity (area / convex hull) before the pulse per cohort (SuperPlot)"),
    ("Dye_region_timing_per_trap",        "dye onset, half-rise time and onset delays per region, one row per pulsed trap"),
    ("Dye_region_timing_summary",         "dye timing per region: median and IQR per pulse and fate; delays vs 0 (table)"),
    ("Dye_region_onset_t50",              "dye onset and half-rise time per region (tip, protrusion, body pole, body), per pulse"),
    ("Dye_region_delays",                 "onset delays between regions (protrusion - tip, pole - tip, body - pole), per pulse"),
    ("Dye_region_mean_traces",            "mean dye dF/F0 per region aligned to the pulse, per pulse"),
    ("Uptake_vs_mechanics",               "mechanics against dye uptake"),
    ("Mechanics_uptake_and_trap_position_3D", "mechanics, uptake and trap position together"),
    ("Fate_pie",                          "intact vs ruptured cells for one treatment and pulse"),
    ("Fate_per_trap",                     "intact vs ruptured per trap position"),
    ("Fate_counts_by_pulse",              "intact / ruptured counts per pulse (table)"),
    ("Cell_size_by_trap_position",        "cell size against trap position"),
    ("Trap_position_heatmap",             "parameter per trap position"),
    ("Trend_along_the_trap_row",          "trend along the row of traps (field gradient check)"),
    ("Parameter_correlations",            "pairwise correlations between parameters"),
    ("Traces_",                           "time series of every cell (long format)"),
    ("Mechanics.csv",                     "per-cell table used for the figures"),
    ("Attrition.csv",                     "attrition table used for the figures"),
    ("Manifest.csv",                      "list of values that could not be exported, with the reason"),
]


def pulse_folder(voltage, duration_label: str) -> str:
    """Folder name of one pulse condition, e.g. (100, '5ms') -> '100V_5ms'."""
    return f"{voltage}V_{duration_label}"


def safe_name(text: str) -> str:
    return re.sub(r'[^\w.\-]+', '_', str(text)).strip('_') or 'condition'


def build(results_dir: Union[str, Path], treatments: Iterable[str] = (),
          pulses: Iterable[Tuple[int, str]] = ()) -> Dict[str, object]:
    """
    Folders of one run plus the routing maps the plot suites take.

    treatments: aspiration-only treatments present (e.g. 'WT', 'CytD').
    pulses:     (voltage, duration_label) of the pulsed conditions present.
    Map keys are what the plot code looks up: treatment names, and duration
    labels ('5ms', '100us', ...) plus 'ASP' for the aspiration cohort.
    """
    root = Path(results_dir)
    stage = root / STAGING
    out: Dict[str, object] = {'root': root, 'tables': root / TABLES_FOLDER[0]}
    out.update({k: stage / name for k, name in FOLDERS.items()})
    out['figure_data_parent'] = out['tables']

    out['asp_all'] = out['asp'] / ALL_TREATMENTS
    out['asp_by_treatment'] = {t: out['asp'] / safe_name(t) for t in sorted(set(treatments))}

    # duration label -> folder (several voltages with the same duration share it)
    by_dur: Dict[str, list] = {}
    for v, d in sorted(set(pulses)):
        by_dur.setdefault(d, []).append(v)
    names = {d: (pulse_folder(vs[0], d) if len(vs) == 1
                 else "_".join(f"{v}V" for v in vs) + f"_{d}") for d, vs in by_dur.items()}

    for key in ('pre', 'at', 'whole'):
        out[f'{key}_all'] = out[key] / ALL_CONDITIONS
        out[f'{key}_by_pulse'] = {d: out[key] / n for d, n in names.items()}
    out['pre_by_pulse'] = {'ASP': out['pre'] / ASPIRATION, **out['pre_by_pulse']}

    # Create every folder now: some plot functions write without creating
    # their folder. write_readme() removes the ones left empty at the end.
    folders = [out['tables']]
    for v in list(out.values()):
        if isinstance(v, dict):
            folders += list(v.values())
        elif isinstance(v, Path) and v not in (root, stage):
            folders.append(v)
    for d in folders:
        d.mkdir(parents=True, exist_ok=True)
    return out


def table(out: Dict[str, object], key: str) -> Path:
    """Path of one of the result tables in 0_Tables/."""
    return Path(out['tables']) / TABLES[key][0]


def _note(name: str) -> str:
    for fname, desc in TABLES.values():
        if name == fname:
            return desc
    for candidate in (name, plain_name(name)):          # old names are described too
        low = candidate.lower()
        for prefix, desc in PLOT_NOTES:
            if low.startswith(prefix.lower()):
                return desc
    return ""


def remove_empty_folders(root: Union[str, Path]) -> None:
    """Remove folders a run wrote nothing to (deepest first; only empty ones)."""
    for d in sorted((p for p in Path(root).rglob('*') if p.is_dir()),
                    key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()


FIGURES_DIR = "Figures"
TABLES_DIR = "Tables"
COMPARED = "Conditions_compared"      # figures pooling and comparing cohorts
SINGLE = "Single_condition"           # figures of one cohort (per-cell fits, per-trap values)
ASPIRATION_POOLED = f"{ASPIRATION}_pooled"
TABLE_SUFFIXES = {".csv", ".tex"}

# Figures about one cohort only (fit of every cell, a value per trap, fate of one
# pulse, trap-position maps of one cohort). When the plot code wrote one into the
# All_conditions folder, its cohort is read from the file name.
SINGLE_CONDITION_PREFIXES = (
    "Viscoelastic_fit_per_cell", "Model-free_fit_per_cell", "Uptake_fit_per_cell",
    "Max_protrusion_length_per_trap", "Model-free_parameters_per_trap", "Uptake_plateau_per_trap",
    "Fate_pie", "Fate_per_trap", "Cell_size_by_trap_position", "Trap_position_heatmap",
    "Trend_along_the_trap_row",
)
# Supplementary figures (the fits or scatters behind a summary figure):
# file-name prefix -> subfolder of <category>/Figures/Supplementary/.
SUPPLEMENTARY = "Supplementary"
SUPPLEMENTARY_FOLDERS = (
    ("Creep_rate_fits_per_cell",      "Creep_rate_fits_per_cell"),
    ("Parameter_correlation_scatter", "Parameter_correlations"),
    ("Uptake_vs_mechanics_scatter",   "Uptake_vs_mechanics_correlations"),
)
_PULSE_RX = re.compile(r"(?:^|_)((?:\d+V_)?\d+(?:\.\d+)?(?:us|ms))(?=_|$)", re.IGNORECASE)


def _staged_cohort(parts: Tuple[str, ...]) -> Optional[str]:
    """
    Cohort folder of a staged file from its path below _staging/ (without the
    file name), or None for an All_conditions / All_treatments folder.
    """
    if len(parts) < 2:
        return None
    phase, cohort = parts[0], parts[1]
    if cohort in (ALL_CONDITIONS, ALL_TREATMENTS):
        return None
    if phase == FOLDERS['asp']:
        return f"{ASPIRATION}_{cohort}"
    if cohort == ASPIRATION:
        return ASPIRATION_POOLED
    return cohort


def _cohort_from_name(stem: str, known: Iterable[str]) -> Optional[str]:
    """Cohort folder named in a file name: '..._100V_5ms_...' -> '100V_5ms', '..._aspiration' -> Aspiration_pooled."""
    m = _PULSE_RX.search(stem)
    if m:
        token = m.group(1)
        if "V_" in token:
            return token
        hits = [k for k in known if k.lower().endswith("_" + token.lower())]
        return hits[0] if len(hits) == 1 else token
    if re.search(r"(?:^|_)aspiration(?:_|$)", stem, re.IGNORECASE):
        return ASPIRATION_POOLED
    return None


def destination(rel_parts: Tuple[str, ...], known_cohorts: Iterable[str] = ()) -> Tuple[str, ...]:
    """
    Folders (below the run folder) and file name an output file is moved to,
    from its path relative to the run folder:

        <category>/Tables/<file>                                 .csv, .tex
        <category>/Figures/Single_condition/<cohort>/<file>      one cohort
        <category>/Figures/Conditions_compared/<file>            cohorts pooled / compared
        <category>/Figures/Supplementary/<topic>/<file>          fits / scatters behind a figure

    A table written for one cohort gets the cohort appended to its name.
    """
    name = rel_parts[-1]
    stem, suffix = Path(name).stem, Path(name).suffix
    cat = CATEGORIES[category_of(name)][0]
    staged = rel_parts[0] == STAGING
    cohort = _staged_cohort(tuple(rel_parts[1:-1])) if staged else None
    if suffix.lower() in TABLE_SUFFIXES:
        if cohort and cohort.lower() not in stem.lower():
            name = f"{stem}_{cohort}{suffix}"
        return (cat, TABLES_DIR, name)
    for prefix, sub in SUPPLEMENTARY_FOLDERS:
        if stem.lower().startswith(prefix.lower()):
            return (cat, FIGURES_DIR, SUPPLEMENTARY, sub, name)
    single = stem.lower().startswith(tuple(p.lower() for p in SINGLE_CONDITION_PREFIXES))
    m = _PULSE_RX.search(stem)
    if m and "V_" in m.group(1) and (single or cohort is not None) and cohort != m.group(1):
        cohort = m.group(1)          # the exact pulse (a staged folder may hold 50 V and 100 V of one duration)
    elif cohort is None and single:
        cohort = _cohort_from_name(stem, known_cohorts)
    if cohort:
        return (cat, FIGURES_DIR, SINGLE, cohort, name)
    return (cat, FIGURES_DIR, COMPARED, name)


def sort_into_categories(root: Union[str, Path]) -> Dict[str, str]:
    """
    Move every output file of a run into its category (CATEGORIES), split into
    Tables/ and Figures/ (Single_condition/<cohort>/ or Conditions_compared/),
    see destination(). Run after rename_outputs(). Returns {old relative path:
    new relative path}. 0_Tables/ and README.txt stay where they are.
    """
    root = Path(root)
    tables = root / TABLES_FOLDER[0]
    cat_dirs = {root / name for name, _ in CATEGORIES.values()}
    files = []
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        if f.name == "README.txt" and f.parent == root:
            continue
        if tables in f.parents or any(d in f.parents for d in cat_dirs):
            continue
        files.append(f)
    known = {c for f in files for c in [_staged_cohort(f.relative_to(root).parts[1:-1])]
             if f.relative_to(root).parts[0] == STAGING and c}
    moved: Dict[str, str] = {}
    for f in files:
        rel = f.relative_to(root)
        dest = destination(rel.parts, known)
        target_dir = root.joinpath(*dest[:-1])
        target_dir.mkdir(parents=True, exist_ok=True)
        target, k = target_dir / dest[-1], 2
        while target.exists():                           # same name from two places: keep both
            target = target_dir / f"{Path(dest[-1]).stem}_{k}{f.suffix}"
            k += 1
        f.rename(target)
        moved[rel.as_posix()] = target.relative_to(root).as_posix()
    remove_empty_folders(root)
    return moved


def write_readme(results_dir: Union[str, Path], source: Union[str, Path, None] = None,
                 controls=None) -> Path:
    """README.txt listing the folders and files of this run, with what they show."""
    root = Path(results_dir)
    remove_empty_folders(root)
    title = f"Bulk analysis run {root.name}"
    lines = [title, "=" * len(title), ""]
    if source is not None:
        lines += [f"Pooled from the per-experiment results in: {source}"]
    for c in controls or []:
        lines += [f"Aspiration-only controls (no pulse) added from: {c}"]
    if source is not None or controls:
        lines += [""]
    lines += [
        "Start with 0_Tables/mechanics_results_all_traps.csv (one row per trap) and",
        "0_Tables/attrition_per_experiment.csv (which cells were analysed and why others were not;",
        "0_Tables/Cell_attrition_flow.pdf shows the same as a flow figure).",
        "Aspiration = no pulse; pulsed = electroporated. Pulse folders are named <voltage>_<duration>.",
        "Model-free = fits of the protrusion length L(t) without a material model: the whole trace with a",
        "power law only; straight lines only for the creep rates before and after the pulse;",
        "viscoelastic = Burgers fits, Jeffreys where the trace starts from zero (L(0) <= 1 um).",
        "  A cell whose trace plateaus has no detectable flow in the window: its fit is kept, flow viscosity",
        "  (eta2) is left empty and Flow_Viscosity_Censored / PrePulse_Flow_Viscosity_Censored is True",
        "  (flow viscosity above the fit bound, 1e6 Pa s).",
    ]
    from mfae.bulk import mechanics as _bm, utils as _ut
    pre, up, wh = _ut.PREPULSE_WINDOW_S, _ut.UPTAKE_WINDOW_S, _ut.WHOLE_POST_S
    lines += [
        "Common windows, the same for every cell, treatment and condition:",
        (f"  before the pulse: {pre:.1f} s from cell entry (every cell, pulsed or aspiration only: from "
         f"its entry to entry + {pre:.1f} s), the window that maximises the total trace fitted "
         f"(cells covering it x its length) above the {_bm.MIN_PREPULSE_S:g} s floor; cells with a shorter "
         "recording are left out of the pre-pulse analyses."
         if pre else f"  before the pulse: not set (no cell with {_bm.MIN_PREPULSE_S:g} s before the pulse)."),
        (f"  after the pulse (uptake): {up:.1f} s, the shortest dye recording after the pulse among the "
         f"included cells (at least {_bm.MIN_POSTPULSE_S:g} s, no gaps in the trace, pulsed cells without "
         "efflux), over every condition of this setup; uptake curves end there, and 'uptake at the "
         f"common time' is each cell's dF/F0 read off its own trace at {up:.1f} s (no fit: the traces "
         "do not plateau, so exponential plateaus are not reported)."
         if up else "  after the pulse (uptake): not set."),
        (f"  whole trace (power law): from cell entry to {wh:.1f} s after the pulse (aspiration only: after "
         f"the typical entry-to-pulse time of the pulsed cells), the shortest protrusion recording after the "
         f"pulse among the cells with at least {_bm.MIN_POSTPULSE_S:g} s; cells whose recording ends earlier "
         "have no whole-trace fit."
         if wh else "  whole trace (power law): not set (each cell to the end of its recording)."),
    ]
    lines += [
        "Each category has Tables/ (every .csv and .tex) and Figures/, split into",
        "Figures/Conditions_compared/ (cohorts pooled and compared: SuperPlots, mean traces, correlations)",
        "and Figures/Single_condition/<cohort>/ (one cohort: fit of every cell, a value per trap, fate pie);",
        "Figures/Supplementary/<topic>/ holds what lies behind a summary figure (the creep-rate fit of",
        "every cell, the scatter behind every dot of a correlation matrix).",
        "Cohorts: Aspiration_<treatment>, Aspiration_pooled (all aspiration-only cells), <pulse> (e.g. 100V_5ms).",
        "File names say the phase (before the pulse, around it, whole recording).",
        "",
    ]
    for name, desc in [TABLES_FOLDER] + list(CATEGORIES.values()) + [(STAGING, "files not sorted (run interrupted)")]:
        d = root / name
        if not d.is_dir():
            continue
        lines += [f"{name}/", f"    {desc}"]
        files = sorted(p for p in d.rglob('*') if p.is_file())
        for f in files:
            rel = f.relative_to(d).as_posix()
            lines.append(f"    {rel:<58} {_note(f.name)}".rstrip())
        if (d / "Figure_Data").is_dir():
            lines.append(f"    Figure_Data/: {FIGURE_DATA_NOTE}")
        lines.append("")
    path = root / "README.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
