# -*- coding: utf-8 -*-
"""
A collection of shared utility functions for the MFA analysis pipeline.

ROLE IN PIPELINE:
This is the "toolbox" module. It contains generic functions used by multiple
parts of the pipeline to avoid code duplication.

KEY COMPONENTS:
1.  Logging: Sets up the system to record errors and progress to a file.
2.  Unified Styling: Centralized color palette and Matplotlib settings.
3.  Image Processing: Helper functions for rotation, normalization, and display.
4.  Interactive Windows: Tools for managing OpenCV GUI windows.
5.  Frame Caching: LRU cache for smooth scrolling in the setup phase.
6.  Worker Safety: Standalone functions for parallel processing.
"""
import gc
import os
import time
import logging
import re
import sys
import tkinter as tk
from typing import List, Dict, Any, Tuple, Optional, Union, TYPE_CHECKING
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from mfae.files.readers import FileRead
    from mfae.bulk import utils

logger = logging.getLogger(__name__)

# =============================================================================
# 1. LOGGING CONFIGURATION
# =============================================================================

def setup_logging(debug_mode: bool = False, log_file: Path = Path('mfa_analysis.log')) -> None:
    """
    Configures the Python logging system.
    - Console: Shows INFO (progress) or DEBUG (detailed) messages.
    - File: Always records DEBUG messages for post-mortem analysis.
    """
    level = logging.DEBUG if debug_mode else logging.INFO
    
    # Base configuration
    root_logger = logging.getLogger()
    
    # Check if handlers already exist to prevent duplication
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
        
    root_logger.setLevel(logging.DEBUG) # Set root to DEBUG to capture all levels
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)-20s - %(levelname)-8s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level) # User-facing level
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    try:
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(logging.DEBUG) # Always log DEBUG to file
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except (IOError, PermissionError) as e:
        root_logger.warning(f"Could not open log file {log_file}: {e}. Logging to console only.")

    # Suppress overly verbose logs from third-party libraries
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)

# =============================================================================
# 2. PLOTTING AND STYLING UTILITIES
# =============================================================================

# --- Centralized Color Palette (Blue to Red Scheme) ---
# Extracted from user reference image 'Blue to Red'
MFA_COLORS = {
    # Reference Palette (Hex)
    'dark_blue':   '#1065AB', # R 016, G 101, B 171
    'medium_blue': '#3A93C3', # R 058, G 147, B 195
    'light_blue':  '#8EC4DE', # R 142, G 196, B 222
    'pale_blue':   '#D1E5F0', # R 209, G 229, B 240
    'light_grey':  '#E7E6E3', # R 231, G 230, B 227
    'white':       '#F9F9F9', # R 249, G 249, B 249
    'pale_red':    '#FDDBC7', # R 254, G 219, B 199
    'light_red':   '#F6A482', # R 246, G 164, B 130
    'medium_red':  '#D75F4C', # R 215, G 095, B 076
    'dark_red':    '#B31529', # R 179, G 021, B 041
    
    # UI Semantic Mapping
    'ui_guide':    '#3A93C3', # Medium Blue (ROI Box, Rotation Line)
    'ui_pipette':  '#1065AB', # Dark Blue   (Pipette Entrance Line)
    'ui_mask':     '#B31529', # Dark Red    (Threshold Mask)
    'ui_text':     '#F9F9F9', # White       (Overlay Text)

    # Plotting Defaults
    'primary':     '#000000', # Black (Raw Data Points / Main Trace)
    'secondary':   '#D75F4C', # Medium Red (Protrusion / Fits)
    'tertiary':    '#8EC4DE', # Light Blue (Cell Body / Mask Overlay)
    'quaternary':  '#B31529', # Dark Red (Rupture Haze / Intensity Trace)
    
    'pulse':       '#3A93C3', # Medium Blue (Vertical line for pulse)
    'rupture':     '#B31529', # Dark Red (Vertical line for rupture)
    
    'grid':        '#D1E5F0', # Pale Blue
    'background':  '#FFFFFF',
    
    'time_gradient_start': '#1065AB', 
    'time_gradient_end':   '#B31529'
}

# =============================================================================
# THESIS-WIDE STYLE GRAMMAR (cell type x EP protocol x fate)
# =============================================================================
# Every categorical plot in Chapter 3 obeys one grammar so a reader can
# decode any figure without a legend lookup:
#
#   - CELL TYPE sets the MARKER.
#       WT   -> circle
#       CytD -> square
#
#   - (CELL TYPE, PROTOCOL) sets the COLOUR.
#       WT   ramp: near-black -> mid blue -> sky blue (ASP -> 5 ms -> 100 us)
#       CytD ramp: dark red   -> mid red  -> light red (ASP -> 5 ms -> 100 us)
#     Darkness maps to protocol slot the same way across both cell types,
#     so a dark tone always means ASP and a light tone always means the
#     shortest pulse, regardless of cell type.
#
#   - FATE sets FILL (for markers/wedges) and LINESTYLE (for line traces).
#       intact         -> filled marker, no edge; solid line; solid wedge/bar
#       ruptured_post  -> open marker (face='none', coloured edge);
#                         dashed line; hatched wedge/bar in the same colour
#
#   - EXCLUDED (aggregate of attrition buckets) stays neutral grey in
#     stacked bars and pies. It has no marker/line role.
#
# ASP-BASELINE ROLE. When a WT-ASP or CytD-ASP cohort appears alongside EP
# cohorts as a control baseline (not as a condition being compared),
# helpers accept `is_baseline=True` and drop the alpha to
# MFA_STYLE_BASELINE_ALPHA so the reader can see it is background context.
# The colour and marker stay on-grammar so the cell-type identity is
# preserved.
#
# NOTE ON MFA_COLORS. The grammar defines its own hex values in
# MFA_STYLE_COLOR rather than aliasing keys from MFA_COLORS, because the
# canonical WT-ASP colour (#1a243d, near-black blue) is NOT present in
# MFA_COLORS (whose 'dark_blue' is #1065AB, the saturated blue used for
# UI overlays and mid-shade WT-5ms in the grammar).
#
# Model-fit palettes (Linear vs Power-Law, Kelvin-Voigt/Jeffreys/Burgers)
# and the region palette (Body/Protrusion/Total) are orthogonal to this
# grammar and are unaffected.

# ---- Canonical keys -------------------------------------------------------
STYLE_CELL_TYPES = ('WT', 'CytD')   # with their own colours; other treatments: set_treatments
STYLE_PROTOCOLS  = ('ASP', '5ms', '100us', '0s')  # Added '0s'
STYLE_FATES      = ('intact', 'ruptured_post')

# ---- The two diverging schemes every colour is taken from ------------------
# Blue to red (WT blue half, CytD red half) and purple to green (the next two
# treatments). Each half, from its end towards the white middle, gives a
# treatment four shades: aspiration only is darker still, then the longest
# pulse, ..., the shortest pulse (see get_style_color).
BLUE_TO_RED = ('#1065AB', '#3A93C3', '#8EC4DE', '#D1E5F0', '#F9F9F9',
               '#FEDBC7', '#F6A482', '#D7604C', '#B31529')
PURPLE_TO_GREEN = ('#742881', '#986EAC', '#C3A4CF', '#E5D4E8', '#F9F9F9',
                   '#D9F1D5', '#ADD4A0', '#5CAE63', '#1B7939')
TREATMENT_SHADES: Dict[str, Tuple[str, ...]] = {
    'blue':   BLUE_TO_RED[:4],
    'red':    BLUE_TO_RED[::-1][:4],
    'purple': PURPLE_TO_GREEN[:4],
    'green':  PURPLE_TO_GREEN[::-1][:4],
}
# Aspiration only (no pulse): darker than the treatment's darkest shade.
ASP_SHADE = {'blue': '#1a243d', 'red': '#6b0c19', 'purple': '#45174d', 'green': '#0f4a22'}

# ---- Colour: (cell_type, protocol) -> hex: only fixed exceptions ------------
# Everything else follows get_style_color (treatment family x pulse rank).
MFA_STYLE_COLOR: Dict[Tuple[str, str], str] = {}

# ---- Marker: cell_type -> matplotlib marker symbol ------------------------
MFA_STYLE_MARKER = {
    'WT':   'o',
    'CytD': 's',
}

# ---- Excluded-fate neutral grey (bars and pies only) ----------------------
MFA_STYLE_EXCLUDED_COLOR = '#B0B0B0'

# ---- Hatch patterns for pie/bar wedges by fate ---------------------------
# The intact cohort is the "positive result" that should draw the eye
# first, so intact wedges/bars are solid colour with a WHITE forward-slash
# hatch cutting through them (dense, colourful, visually loud).
#
# Ruptured wedges/bars are recessive: no colour fill, just backward-slash
# diagonal lines in the condition colour so they read as "the outline of
# what was there" rather than as another loud category.
#
# Excluded stays neutral grey with no hatch (see MFA_STYLE_EXCLUDED_COLOR).
MFA_STYLE_INTACT_HATCH   = '///'    # solid colour + white forward slashes
MFA_STYLE_RUPTURED_HATCH = '\\\\\\'  # no fill + colour backward slashes

# ---- Alpha for ASP baseline shown alongside EP cohorts -------------------
# Full grammar for standalone ASP plots, dimmed for baseline role.
MFA_STYLE_BASELINE_ALPHA = 0.5

# ---- Line width and marker edge width defaults ---------------------------
MFA_STYLE_MARKER_EDGE_LW = 1.2
MFA_STYLE_LINE_LW        = 1.8


# =============================================================================
# TREATMENTS: any name, not only WT and CytD
# =============================================================================
# The treatment comes from the experiment name, so it can be anything (WT,
# CytD, LifeAct, Blebb, ...). WT and CytD keep the colours and markers above;
# every other treatment gets its own colour family and marker, assigned in
# alphabetical order once the run knows which treatments it has
# (set_treatments), so the same set of treatments is drawn the same way in
# every figure and every run. With several cell types the label is
# "<cell type> <treatment>" (see loader.unify_names); treatment_base() gives
# the treatment alone.
REFERENCE_TREATMENT = 'WT'
# Colour families: WT blue, CytD red, then purple, green, then extra hues
# (shades generated) for a fifth treatment and more.
EXTRA_TREATMENT_COLORS = ('#742881', '#1B7939', '#e08214', '#01665e', '#8c510a',
                          '#4d4d4d', '#c51b7d', '#5e3c99')
_FAMILY_OF_COLOR = {'#1065AB': 'blue', '#B31529': 'red', '#742881': 'purple', '#1B7939': 'green'}
EXTRA_TREATMENT_MARKERS = ('^', 'D', 'v', 'P', 'X', '*', 'h', '<')
_TREATMENT_BASE_COLOR = {'WT': '#1065AB', 'CytD': '#B31529'}
_TREATMENT_COLOR: Dict[str, str] = {}
_TREATMENT_MARKER: Dict[str, str] = {}
# The treatments of this run in plotting order (filled by set_treatments; the
# same list object throughout, so modules may keep a reference to it).
TREATMENT_ORDER: List[str] = ['WT', 'CytD']


def treatment_base(label: Any) -> str:
    """The treatment of a label: 'HeLa WT' -> 'WT', 'LifeAct' -> 'LifeAct'."""
    return str(label).strip().rsplit(' ', 1)[-1]


def is_reference(label: Any) -> bool:
    """True for the reference treatment (WT), with or without a cell type in front."""
    return treatment_base(label).lower() == REFERENCE_TREATMENT.lower()


def order_treatments(labels) -> List[str]:
    """
    Treatments in plotting order: the reference (WT) first, CytD next (the
    usual comparison), then the others alphabetically. Cell types keep
    their treatments together in the same order.
    """
    def key(label):
        base = treatment_base(label).lower()
        rank = 0 if base == REFERENCE_TREATMENT.lower() else 1 if base == 'cytd' else 2
        cell = str(label)[:-len(treatment_base(label))].strip().lower()
        return (cell, rank, base)
    return sorted(dict.fromkeys(str(x) for x in labels if x is not None and str(x) != 'nan'), key=key)


def reference_treatment(labels) -> Optional[str]:
    """The treatment others are compared with: WT if present, else the first in order."""
    ordered = order_treatments(labels)
    if not ordered:
        return None
    return next((t for t in ordered if is_reference(t)), ordered[0])


def cell_of(label: Any) -> str:
    """The cell type in front of a treatment label ('HeLa WT' -> 'HeLa'; 'WT' -> '')."""
    s = str(label).strip()
    return s[:-len(treatment_base(s))].strip()


def reference_for(label: Any, labels) -> Optional[str]:
    """
    The treatment `label` is compared with: the reference treatment (WT) of
    the same cell type, else the first treatment of that cell type in order.
    """
    same = [x for x in labels if cell_of(x) == cell_of(label)]
    return reference_treatment(same)


def tick_label(label: Any) -> str:
    """Axis label of a treatment: the cell type on a second line ('HeLa WT' -> 'WT\\nHeLa')."""
    s = str(label)
    cell = cell_of(s)
    return f"{treatment_base(s)}\n{cell}" if cell and s in _TREATMENT_COLOR else s


def set_treatments(labels) -> None:
    """
    Fix the colour family and marker of every treatment of this run. WT and
    CytD (alone, as treatment labels) keep theirs; the others, and the
    labels with a cell type in front, get the next free colour and marker in
    alphabetical order.
    """
    _TREATMENT_COLOR.clear()
    _TREATMENT_MARKER.clear()
    ordered = order_treatments(labels)
    TREATMENT_ORDER[:] = ordered
    k = 0
    for label in ordered:
        if label in _TREATMENT_BASE_COLOR:
            _TREATMENT_COLOR[label] = _TREATMENT_BASE_COLOR[label]
            _TREATMENT_MARKER[label] = MFA_STYLE_MARKER[label]
            continue
        _TREATMENT_COLOR[label] = EXTRA_TREATMENT_COLORS[k % len(EXTRA_TREATMENT_COLORS)]
        _TREATMENT_MARKER[label] = EXTRA_TREATMENT_MARKERS[k % len(EXTRA_TREATMENT_MARKERS)]
        k += 1


# condition_prefix lives in the loader (no plotting imports there); re-exported here.
from mfae.bulk.loader import condition_prefix  # noqa: E402


def treatment_from_condition(label: Any) -> str:
    """
    The treatment label of a condition label made with condition_prefix
    ('MDAMB231_CytD_1100Pa_ASP' -> 'CytD'; with several cell types,
    'HeLa_WT_...' -> 'HeLa WT'). A bare treatment is returned as it is.
    """
    s = str(label)
    if s in _TREATMENT_COLOR:
        return s
    parts = s.split('_')
    if len(parts) < 2:
        return s
    both = f"{parts[0]} {parts[1]}"
    return both if both in _TREATMENT_COLOR else parts[1]


def bold_mathtext(text: Any) -> str:
    """Bold legend text for any treatment name (spaces and special characters kept)."""
    import re as _re
    esc = _re.sub(r"([_#%&$\\{}^~])", r"\\\1", str(text)).replace(" ", r"\ ")
    return r"$\bf{" + esc + "}$"


def _hashed(label: str, options):
    import hashlib
    return options[int(hashlib.md5(label.encode()).hexdigest(), 16) % len(options)]


def treatment_color(label: Any) -> str:
    """Main colour of a treatment (WT blue, CytD red, others from set_treatments)."""
    label = str(label)
    if label in _TREATMENT_COLOR:
        return _TREATMENT_COLOR[label]
    if label in _TREATMENT_BASE_COLOR:
        return _TREATMENT_BASE_COLOR[label]
    return _hashed(label, EXTRA_TREATMENT_COLORS)


def treatment_ramp(label: Any, n: int = 6) -> List[str]:
    """
    n shades of a treatment's colour, like the WT ramp: the colour itself,
    then lighter and lighter, then darker (for experiment days).
    """
    import matplotlib.colors as mcolors
    base = np.array(mcolors.to_rgb(treatment_color(label)))
    steps = [('mix', 0.0), ('mix', 0.35), ('mix', 0.6), ('mix', 0.8), ('dark', 0.7), ('dark', 0.45)]
    out = []
    for i in range(max(n, 1)):
        kind, f = steps[i % len(steps)]
        if i >= len(steps):                       # more days than shades: in-between tones
            f = min(f + 0.1 * (i // len(steps)), 0.9)
        c = base + (1 - base) * f if kind == 'mix' else base * f
        out.append(mcolors.to_hex(np.clip(c, 0, 1)))
    return out


def _duration_ms(label: str) -> Optional[float]:
    import re as _re
    m = _re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(us|µs|ms|s)\s*", str(label), _re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1)) * {'us': 1e-3, 'µs': 1e-3, 'ms': 1.0, 's': 1000.0}[m.group(2).lower()]


def get_protocol_key(meta: Any) -> str:
    """
    The protocol slot of one ExperimentMetadata record: 'ASP' for
    aspiration-only cells, else the pulse duration label ('5ms', '100us',
    '1ms', ...). Any duration is fine: get_style_color shades it.
    """
    if getattr(meta, 'condition_type', None) == 'ASP':
        return 'ASP'
    return str(getattr(meta, 'duration_label', None))


# ---- Pulse durations of the run --------------------------------------------
# Every pulse duration gets a place by length (longest first): its shade
# (darker = longer) and its marker. set_durations fixes them once per run;
# unknown durations are placed among the known ones by length.
DURATION_ORDER: List[str] = ['5ms', '100us']          # longest first; same list object always
# Markers by condition: aspiration only = circle, then by pulse place.
PULSE_MARKERS = ('s', '^', 'D', 'v', 'P', 'X', '*', 'h')
ASP_MARKER = 'o'


def duration_sort_key(label: Any) -> float:
    """Duration in ms for sorting ('100us' -> 0.1); unknown labels last."""
    ms = _duration_ms(label)
    return ms if ms is not None else float('inf')


def set_durations(labels) -> None:
    """Fix the order (longest first), shades and markers of this run's pulse durations."""
    found = [str(x) for x in dict.fromkeys(labels) if x is not None and str(x) not in ('ASP', 'nan', '0ms')]
    DURATION_ORDER[:] = sorted(found, key=duration_sort_key, reverse=True)


def pulses_shortest_first() -> List[str]:
    """This run's pulse durations, shortest first ('100us', '1ms', '5ms')."""
    return list(reversed(DURATION_ORDER))


def duration_rank(protocol: Any) -> int:
    """Place of a pulse duration by length, longest = 0."""
    p = str(protocol)
    if p not in DURATION_ORDER:
        # Not announced by set_durations (the bulk run announces every one):
        # add it, so two durations never share a place.
        DURATION_ORDER[:] = sorted(DURATION_ORDER + [p], key=duration_sort_key, reverse=True)
    return DURATION_ORDER.index(p)


# Common time windows of this run, the same for every cell, treatment and
# condition (set once by the bulk run, see mechanics.common_prepulse_duration
# and mechanics.common_postpulse_duration):
#   PREPULSE_WINDOW_S  length of the pre-pulse window (the last seconds before
#                      the pulse; aspiration-only cells: the first seconds of
#                      aspiration). Cells with less pre-pulse recording are
#                      left out of every pre-pulse analysis.
#   UPTAKE_WINDOW_S    length of the post-pulse window of the uptake curves;
#                      uptake is read off every cell at this time
#                      (Uptake_<region>_dFF0_at_T). Cells with a shorter
#                      post-pulse recording are left out of the uptake curves.
#   UPTAKE_PRE_S       seconds before the pulse shown on the uptake curves.
#   WHOLE_POST_S       post-pulse part of the whole-trace window: the power
#                      law is fitted from cell entry to this many seconds after
#                      the pulse (aspiration-only cells: after the typical
#                      pulse time). Cells whose protrusion recording ends
#                      earlier are left out of the whole-trace analyses.
PREPULSE_WINDOW_S: Optional[float] = None
UPTAKE_WINDOW_S: Optional[float] = None
UPTAKE_PRE_S: float = 30.0
WHOLE_POST_S: Optional[float] = None


def median_iqr(matrix, axis: int = 0):
    """Median over cells and the interquartile range around it, for the
    averaged traces: returns (median, band) with band of shape (2, n) holding
    (median - q25, q75 - median), so a band is drawn as
    fill_between(t, m - band[0], m + band[1]). NaN where no cell contributes."""
    import warnings
    import numpy as np
    M = np.asarray(matrix, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        q25, med, q75 = np.nanpercentile(M, [25, 50, 75], axis=axis)
    return med, np.vstack([med - q25, q75 - med])


def set_common_windows(prepulse_s: Optional[float], uptake_s: Optional[float]) -> None:
    global PREPULSE_WINDOW_S, UPTAKE_WINDOW_S
    PREPULSE_WINDOW_S = None if prepulse_s is None else float(prepulse_s)
    UPTAKE_WINDOW_S = None if uptake_s is None else float(uptake_s)


def set_whole_window(post_s: Optional[float]) -> None:
    global WHOLE_POST_S
    WHOLE_POST_S = None if post_s is None else float(post_s)


# Pulse conditions of this run: voltage and duration, and the aspiration
# pressure when the pulsed experiments use more than one ('50V_1ms',
# '50V_1ms_1100Pa'). Several voltages of one duration (50, 100, 150 V at 1 ms)
# then get their own shade and marker; with one voltage per duration they
# look exactly as the durations do. Strongest first (longest, then highest
# voltage, then highest pressure), like DURATION_ORDER.
PULSE_CONDITIONS: List[str] = []
PULSE_PRESSURES: List[float] = []
SPLIT_BY_PRESSURE = False
_CONDITION_RX = re.compile(r"^(\d+(?:\.\d+)?)V_(\d+(?:\.\d+)?(?:us|µs|ms|s))(?:_(\d+(?:\.\d+)?)Pa)?$",
                           re.IGNORECASE)


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def condition_key(voltage: Any, duration_label: Any, pressure: Any = None) -> str:
    """'50V_1ms', or '50V_1ms_1100Pa' when this run's pulses use several pressures."""
    v = _num(voltage)
    key = f"{v:g}V_{duration_label}" if v is not None else f"{voltage}V_{duration_label}"
    p = _num(pressure)
    if SPLIT_BY_PRESSURE and p is not None:
        key += f"_{p:g}Pa"
    return key


def is_condition_key(label: Any) -> bool:
    return bool(_CONDITION_RX.match(str(label)))


def _condition_sort_key(key: str):
    m = _CONDITION_RX.match(str(key))
    if not m:
        return (float('inf'), float('inf'), float('inf'))
    return (duration_sort_key(m.group(2)), float(m.group(1)), float(m.group(3) or 0))


def set_pulse_conditions(conditions) -> None:
    """
    This run's pulse conditions as (voltage, duration_label, pressure)
    tuples: fixes whether pressure is part of a condition, and the order,
    shades and markers of the conditions.
    """
    global SPLIT_BY_PRESSURE
    conds = [c for c in conditions if c is not None]
    pressures = {_num(c[2]) for c in conds if len(c) > 2 and _num(c[2]) is not None}
    SPLIT_BY_PRESSURE = len(pressures) > 1
    PULSE_PRESSURES[:] = sorted(pressures)
    keys = {condition_key(*c) for c in conds}
    PULSE_CONDITIONS[:] = sorted(keys, key=_condition_sort_key, reverse=True)


# Aspiration-only (no pulse) cells: one group per aspiration pressure when the
# run uses more than one pressure (aspiration-only and pulsed experiments
# together), so every pulse can be read against the control at its own
# pressure. Key 'ASP', or 'ASP_1900Pa' when split.
ASP_PRESSURES: List[float] = []
ASP_SPLIT_BY_PRESSURE = False
ASP_MARKERS = ('o', '8', 'p', 'H')


def set_asp_pressures(asp_pressures, all_pressures=()) -> None:
    """This run's aspiration-only pressures, and every pressure used (to decide on the split)."""
    global ASP_SPLIT_BY_PRESSURE
    asp = sorted({_num(p) for p in asp_pressures if _num(p) is not None})
    every = {_num(p) for p in list(asp_pressures) + list(all_pressures) if _num(p) is not None}
    ASP_PRESSURES[:] = asp
    ASP_SPLIT_BY_PRESSURE = len(every) > 1


def asp_key(pressure: Any = None) -> str:
    """'ASP', or 'ASP_1900Pa' when the aspiration-only cells are split by pressure."""
    p = _num(pressure)
    if ASP_SPLIT_BY_PRESSURE and p is not None:
        return f"ASP_{p:g}Pa"
    return 'ASP'


def is_asp_key(key: Any) -> bool:
    k = str(key)
    return k in ('ASP', '0s', 'None') or bool(re.fullmatch(r"ASP_\d+(?:\.\d+)?Pa", k))


def asp_pressure(key: Any) -> Optional[float]:
    m = re.fullmatch(r"ASP_(\d+(?:\.\d+)?)Pa", str(key))
    return float(m.group(1)) if m else None


def asp_rank(key: Any) -> int:
    """Place of an aspiration-only group among this run's pressures (lowest first)."""
    p = asp_pressure(key)
    if p is None:
        return 0
    if p not in ASP_PRESSURES:
        ASP_PRESSURES[:] = sorted(ASP_PRESSURES + [p])
    return ASP_PRESSURES.index(p)


def control_key(condition: Any = None, pressure: Any = None) -> str:
    """
    The aspiration-only group a pulse condition is compared with: the one
    at the pulse's pressure (from the condition key, the given pressure,
    or the run's only pulse pressure); 'ASP' when the controls are not split.
    """
    if not ASP_SPLIT_BY_PRESSURE:
        return 'ASP'
    p = _num(pressure)
    if p is None:
        m = _CONDITION_RX.match(str(condition))
        if m and m.group(3):
            p = float(m.group(3))
    if p is None and len(PULSE_PRESSURES) == 1:
        p = PULSE_PRESSURES[0]
    return asp_key(p)


def flag_mask(values) -> "pd.Series":
    """True where a yes/no flag column is True (missing, False or anything else -> False)."""
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    return s.map(lambda v: str(v).strip().lower() in ('true', '1', '1.0')).astype(bool)


def asp_label(key: Any = 'ASP') -> str:
    """'No pulse', or 'No pulse, 1900 Pa'."""
    p = asp_pressure(key)
    return "No pulse" if p is None else f"No pulse, {p:g} Pa"


def asp_pressure_text(pressure: Any) -> str:
    """', 1900 Pa' for an aspiration-only group when split by pressure, else ''."""
    p = _num(pressure)
    return f", {p:g} Pa" if ASP_SPLIT_BY_PRESSURE and p is not None else ""


def condition_rank(key: Any) -> int:
    """Place of a pulse condition, strongest = 0 (unknown conditions are added)."""
    k = str(key)
    if k not in PULSE_CONDITIONS:
        PULSE_CONDITIONS[:] = sorted(PULSE_CONDITIONS + [k], key=_condition_sort_key, reverse=True)
    return PULSE_CONDITIONS.index(k)


def pressure_text(pressure: Any) -> str:
    """', 1100 Pa' when conditions are split by pressure, else ''."""
    p = _num(pressure)
    return f", {p:g} Pa" if SPLIT_BY_PRESSURE and p is not None else ""


def protocol_marker(protocol: Any) -> str:
    """Marker of a condition: aspiration only a circle, pulses by length (square, triangle, ...)."""
    if is_asp_key(protocol):
        return ASP_MARKERS[asp_rank(protocol) % len(ASP_MARKERS)]
    if is_condition_key(protocol):
        return PULSE_MARKERS[condition_rank(protocol) % len(PULSE_MARKERS)]
    return PULSE_MARKERS[duration_rank(protocol) % len(PULSE_MARKERS)]


def _family_shades(cell_type: str) -> Tuple[Tuple[str, ...], str]:
    """The four pulse shades (darkest first) and the aspiration shade of a treatment."""
    import matplotlib.colors as mcolors
    base = treatment_color(cell_type)
    fam = _FAMILY_OF_COLOR.get(base.upper()) or _FAMILY_OF_COLOR.get(base)
    if fam:
        return TREATMENT_SHADES[fam], ASP_SHADE[fam]
    rgb = np.array(mcolors.to_rgb(base))
    shades = tuple(mcolors.to_hex(np.clip(rgb + (1 - rgb) * f, 0, 1)) for f in (0.0, 0.3, 0.55, 0.78))
    return shades, mcolors.to_hex(rgb * 0.55)


def get_style_color(cell_type: str, protocol: str) -> str:
    """
    Colour for a (treatment, condition) pair. ('cell_type' is the treatment
    label here, a name kept from when there were only WT and CytD cells.)

    The treatment sets the colour family (WT blue, CytD red, next purple,
    green, ...; from BLUE_TO_RED and PURPLE_TO_GREEN), the condition the
    shade: aspiration only darkest, then the pulses from the longest (the
    family's darkest shade) to the shortest. With more than four pulse
    durations the shades are interpolated. Shades alone are hard to tell
    apart, so plots also give every condition its own marker
    (protocol_marker).
    """
    key = (cell_type, protocol)
    if key in MFA_STYLE_COLOR:
        return MFA_STYLE_COLOR[key]
    shades, asp = _family_shades(cell_type)
    if is_asp_key(protocol):
        r = asp_rank(protocol)
        if r == 0:
            return asp
        # further pressures: the aspiration shade lightened step by step
        import matplotlib.colors as mcolors
        rgb = np.array(mcolors.to_rgb(asp))
        return mcolors.to_hex(np.clip(rgb + (1 - rgb) * min(0.25 * r, 0.6), 0, 1))
    if is_condition_key(protocol):
        r = condition_rank(protocol)
        n = max(len(PULSE_CONDITIONS), r + 1)
        # Lines and dots need a visible shade: with more than three
        # conditions the shades run from the family's darkest to its third
        # (the fourth is nearly white), and markers tell them apart.
        if n > len(shades) - 1:
            import matplotlib.colors as mcolors
            cmap = mcolors.LinearSegmentedColormap.from_list('_shades', list(shades[:3]))
            return mcolors.to_hex(cmap(r / max(n - 1, 1)))
        return shades[r]
    else:
        n = max(len(DURATION_ORDER), duration_rank(protocol) + 1)
        r = duration_rank(protocol)
    if n <= len(shades):
        return shades[r]
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list('_shades', list(shades))
    return mcolors.to_hex(cmap(r / (n - 1)))


def get_style_marker(cell_type: str) -> str:
    """Marker symbol for a treatment: WT circle, CytD square, others from set_treatments."""
    label = str(cell_type)
    if label in _TREATMENT_MARKER:
        return _TREATMENT_MARKER[label]
    if label in MFA_STYLE_MARKER:
        return MFA_STYLE_MARKER[label]
    return _hashed(label, EXTRA_TREATMENT_MARKERS)


# Markers and line styles for the other categories plotted together, so no
# figure tells series apart by colour alone.
REGION_MARKERS = {'Total': 'o', 'Body': 's', 'Protrusion': '^', 'Prot': '^',
                  'Tip': 'D', 'Pole': 'v'}
MODEL_MARKERS = {'Linear': 'o', 'Power-Law': 's'}
MODEL_LINESTYLES = {'Linear': '-', 'Power-Law': '--'}
_OTHER_MARKERS = ('D', 'v', 'P', 'X', '*', 'h', '<', '>')


def region_marker(region: Any) -> str:
    """Marker of a cell region: total circle, body square, protrusion triangle, ..."""
    return REGION_MARKERS.get(str(region)) or _hashed(str(region), _OTHER_MARKERS)


def model_marker(model: Any) -> str:
    """Marker of a fitted model: linear circle, power law square, others hashed."""
    return MODEL_MARKERS.get(str(model)) or _hashed(str(model), _OTHER_MARKERS)


def model_linestyle(model: Any) -> str:
    """Line style of a fitted model: linear solid, power law dashed, others dotted."""
    return MODEL_LINESTYLES.get(str(model), ':')


# Size of the symbols that tell groups apart (condition, treatment, region,
# model). Large enough that a circle and a square are easy to tell apart:
# SYMBOL_SIZE is a marker diameter in points (ax.plot markersize, legend),
# SYMBOL_AREA the same for ax.scatter (s, in points^2).
SYMBOL_SIZE = 7.0
SYMBOL_AREA = SYMBOL_SIZE ** 2


def beeswarm_offsets(y, y_diam: float, x_diam: float, max_half: float) -> np.ndarray:
    """
    Horizontal offsets that lay points out as a beeswarm: each point sits as
    close to the centre line as it can without overlapping the points already
    placed (lowest value first), so the width of the swarm shows where values
    cluster. `y` is in the units the axis is drawn in (log10 of the value on a
    log axis); `y_diam` and `x_diam` are one dot's diameter in y units and in
    x data units. A swarm wider than +/- max_half is squeezed to fit, letting
    dots overlap, rather than running into the next category.
    """
    y = np.asarray(y, dtype=float)
    out = np.zeros(len(y))
    if len(y) == 0 or not (y_diam > 0 and x_diam > 0):
        return out
    yn = y / y_diam                                   # in dot diameters
    placed_x: List[float] = []
    placed_y: List[float] = []
    for i in np.argsort(yn, kind="stable"):
        near = [(px, py) for px, py in zip(placed_x, placed_y) if abs(py - yn[i]) < 1.0]
        candidates = [0.0]
        for px, py in near:
            dx = np.sqrt(max(0.0, 1.0 - (py - yn[i]) ** 2))
            candidates += [px - dx, px + dx]
        best = 0.0
        for cx in sorted(candidates, key=abs):
            if all((cx - px) ** 2 + (yn[i] - py) ** 2 >= 0.999 for px, py in near):
                best = cx
                break
        out[i] = best
        placed_x.append(best)
        placed_y.append(yn[i])
    out *= x_diam
    widest = np.max(np.abs(out))
    if widest > max_half:
        out *= max_half / widest
    return out


def get_scatter_kwargs(cell_type: str, protocol: str,
                       fate: str = 'intact',
                       size: float = SYMBOL_AREA,
                       is_baseline: bool = False) -> Dict[str, Any]:
    """
    Kwargs bundle for ax.scatter that encodes (cell_type, protocol, fate).

        intact         -> filled marker, no edge
        ruptured_post  -> open marker (facecolors='none'), coloured edge

    `size` is passed straight through as matplotlib's `s` (marker area in
    points^2, NOT diameter); never below SYMBOL_AREA, so shapes stay
    readable.

    `is_baseline=True` dims the marker to MFA_STYLE_BASELINE_ALPHA for use
    when an ASP cohort appears alongside EP cohorts as background context.
    """
    color  = get_style_color(cell_type, protocol)
    marker = get_style_marker(cell_type)
    alpha  = MFA_STYLE_BASELINE_ALPHA if is_baseline else 1.0
    size   = max(float(size), SYMBOL_AREA)
    if fate == 'ruptured_post':
        return dict(marker=marker, s=size,
                    facecolors='none', edgecolors=color,
                    linewidths=MFA_STYLE_MARKER_EDGE_LW,
                    alpha=alpha)
    return dict(marker=marker, s=size,
                facecolors=color, edgecolors='none',
                linewidths=0, alpha=alpha)


def get_line_kwargs(cell_type: str, protocol: str,
                    fate: str = 'intact',
                    size: float = SYMBOL_SIZE,
                    is_baseline: bool = False) -> Dict[str, Any]:
    """
    Kwargs bundle for ax.plot that encodes (cell_type, protocol, fate).

        intact         -> solid line, filled marker, no marker edge
        ruptured_post  -> dashed line, open marker, coloured marker edge

    Colour applies to both the line and the marker so a legend proxy can
    be built with the same colour argument.

    `is_baseline=True` dims the line to MFA_STYLE_BASELINE_ALPHA.
    The marker is never smaller than SYMBOL_SIZE.
    """
    color  = get_style_color(cell_type, protocol)
    marker = get_style_marker(cell_type)
    alpha  = MFA_STYLE_BASELINE_ALPHA if is_baseline else 1.0
    size   = max(float(size), SYMBOL_SIZE)
    if fate == 'ruptured_post':
        return dict(color=color, linestyle='--', lw=MFA_STYLE_LINE_LW,
                    marker=marker, markerfacecolor='none',
                    markeredgecolor=color,
                    markeredgewidth=MFA_STYLE_MARKER_EDGE_LW,
                    markersize=size, alpha=alpha)
    return dict(color=color, linestyle='-', lw=MFA_STYLE_LINE_LW,
                marker=marker, markerfacecolor=color,
                markeredgecolor='none', markeredgewidth=0,
                markersize=size, alpha=alpha)


def get_bar_kwargs(cell_type: str, protocol: str,
                   fate: str = 'intact') -> Dict[str, Any]:
    """
    Kwargs bundle for ax.bar / plt.pie wedges.

        intact         -> solid fill in the condition colour, no hatch.
                          Reads as the loud, dense category so intact
                          wedges catch the eye first.
        ruptured_post  -> NO colour fill, edge and hatch in the condition
                          colour (MFA_STYLE_RUPTURED_HATCH). Reads as the
                          recessive "outline" category.

    For the "excluded" bucket, callers pass MFA_STYLE_EXCLUDED_COLOR as
    facecolor directly rather than going through this helper.
    """
    color = get_style_color(cell_type, protocol)
    if fate == 'ruptured_post':
        return dict(facecolor='white', edgecolor=color,
                    hatch=MFA_STYLE_RUPTURED_HATCH, linewidth=1.0)
    return dict(facecolor=color, edgecolor=color, linewidth=0.6)


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Converts hex string to BGR tuple for OpenCV."""
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (rgb[2], rgb[1], rgb[0])

# Pre-calculate BGR colors for OpenCV UI
UI_COLORS = {
    'guide':   hex_to_bgr(MFA_COLORS['ui_guide']),
    'pipette': hex_to_bgr(MFA_COLORS['ui_pipette']),
    'mask':    hex_to_bgr(MFA_COLORS['ui_mask']),
    'text':    hex_to_bgr(MFA_COLORS['ui_text']),
}

def get_ui_color(element_type: str) -> Tuple[int, int, int]:
    """Returns the standardized BGR color for a UI element."""
    return UI_COLORS.get(element_type, (255, 255, 255))

def get_bgr_color(color_name: str) -> Tuple[int, int, int]:
    """Retrieves a BGR tuple from the MFA_COLORS palette by name."""
    hex_val = MFA_COLORS.get(color_name, MFA_COLORS['white'])
    return hex_to_bgr(hex_val)

# --- Marker & linestyle cycles for group-by-condition figures ---------------
# Used across boxplots/stripplots (markers) and mean-trace overlays
# (linestyles) so that groups remain distinguishable in greyscale prints
# and for colour-blind readers. Cycles wrap when the number of groups
# exceeds the palette length.
MFA_MARKERS = ('o', 's', '^', 'D', 'v', 'P', '*', 'X')
MFA_LINESTYLES = ('-', '--', ':', '-.', (0, (3, 1, 1, 1)), (0, (5, 1)))


def get_group_marker(i: int) -> str:
    """Return the i-th marker from MFA_MARKERS (wraps modulo length)."""
    return MFA_MARKERS[i % len(MFA_MARKERS)]


def get_group_linestyle(i: int):
    """Return the i-th linestyle from MFA_LINESTYLES (wraps modulo length)."""
    return MFA_LINESTYLES[i % len(MFA_LINESTYLES)]


# =============================================================================
# 2a. PRINT-SIZE STYLE SYSTEM
# =============================================================================
# Every thesis figure is drawn at the size it is printed at. LaTeX then
# scales it by 1.0, so a font set to 7 pt here arrives on the page as 7 pt.
#
# The alternative (draw large, let \includegraphics shrink it) is what this
# pipeline used to do, and it made the printed font size a function of the
# canvas width and the \includegraphics fraction. Neither was recorded
# anywhere, so printed text ranged from 1.9 pt to 11.4 pt across Chapter 3.

PLOT_STYLE = {
    "font_family":          "Arial",

    # Text block of the printed page: 12.75 cm = 5.02 in.
    "page_textwidth_in":    5.02,

    # Font sizes in points. These are printed sizes, not drawn sizes:
    # readable on A4, at least 8 pt for ticks, legends and notes and 9 pt
    # for axis and panel labels (mfae/bulk/plots/paper.py enforces the
    # same floor on every saved figure).
    "fontsize_title_pt":    9.0,
    "fontsize_label_pt":    9.0,
    "fontsize_tick_pt":     8.0,
    "fontsize_legend_pt":   8.0,
    "fontsize_annot_pt":    8.0,

    # Line and marker weights in points, matched to 7 pt type on a small
    # canvas. The previous values (1.5 / 2.0 / 6) were chosen for a canvas
    # LaTeX later shrank, so at print size they read as heavy.
    "axes_linewidth":       0.6,
    "tick_linewidth":       0.6,
    "tick_length":          2.0,
    "trace_linewidth":      0.9,
    "marker_size":          2.5,
    "marker_edge_width":    0.6,

    "dpi_raster":           600,
}


def _fs(role: str) -> float:
    """
    Font size in points for a text role: title, label, tick, legend, annot.

    Because figures are drawn at printed size there is no scaling step and
    no conversion to do, so the number in PLOT_STYLE is used directly.
    """
    try:
        return PLOT_STYLE[f"fontsize_{role}_pt"]
    except KeyError:
        raise KeyError(
            f"Unknown text role {role!r}. Valid roles: title, label, tick, "
            "legend, annot."
        ) from None


def canvas_width_for(include_frac: float) -> float:
    r"""
    Canvas width in inches for a figure LaTeX will include at
    `include_frac` of the text width.

    A subfigure written as

        \includegraphics[width=\linewidth]{...}

    inside a 0.49\textwidth minipage has include_frac = 0.49, giving a
    canvas of 5.02 * 0.49 = 2.46 in.
    """
    if not 0.0 < include_frac <= 1.0:
        raise ValueError(
            f"include_frac must be in (0, 1], got {include_frac}. It is the "
            "fraction of \\textwidth used in \\includegraphics, not a width "
            "in inches."
        )
    return PLOT_STYLE["page_textwidth_in"] * include_frac


def canvas_size_for(include_frac: float,
                    height_in: Optional[float] = None,
                    aspect: float = 0.65) -> Tuple[float, float]:
    """
    (width, height) in inches, ready for plt.subplots(figsize=...).

    Pass `height_in` when the height is set by something external, such as
    matching the height of a neighbouring subfigure. Otherwise the height
    follows from `aspect`, which is height / width.
    """
    width = canvas_width_for(include_frac)
    height = height_in if height_in is not None else width * aspect
    return (width, height)


def check_panel_area(figsize: Tuple[float, float],
                     nrows: int,
                     ncols: int,
                     min_side_in: float = 0.85) -> bool:
    """
    Warn when a grid leaves each panel less room than 7 pt type can use.
    Returns True when the grid passes.

    This is the one failure mode the print-size system cannot absorb. The
    font can no longer be shrunk to rescue a crowded figure, so a grid that
    is too dense has to lose panels or gain width instead.
    """
    panel_w = figsize[0] / max(1, ncols)
    panel_h = figsize[1] / max(1, nrows)
    if panel_w < min_side_in or panel_h < min_side_in:
        logger.warning(
            f"Panel size {panel_w:.2f} x {panel_h:.2f} in falls below the "
            f"{min_side_in} in guideline ({nrows}x{ncols} grid on a "
            f"{figsize[0]:.2f} x {figsize[1]:.2f} in canvas). Axis labels "
            "will probably collide; widen the figure or drop a panel."
        )
        return False
    return True


def set_paper_style(*_legacy_args, **_legacy_kwargs) -> None:
    """
    The single style entry point for every thesis figure.

    Sets fonts, line weights and tick geometry from PLOT_STYLE. Figures are
    drawn at printed size, so the point sizes set here are the ones that
    land on the page.

    Legacy positional and keyword arguments (base_fontsize, dpi) are
    accepted and ignored so existing call sites keep working; those values
    now live in PLOT_STYLE.

    The default cycler combines the MFA blue-to-red palette with the marker
    and linestyle cycles, so grouped plots differ by colour, symbol AND
    stroke pattern out of the box (colour-blind fallback, greyscale
    legibility).
    """
    if _legacy_args or _legacy_kwargs:
        logger.debug(
            "set_paper_style() received legacy arguments "
            f"{_legacy_args} {_legacy_kwargs}; ignoring them in favour of "
            "PLOT_STYLE."
        )

    plt.rcdefaults()
    mpl.rcParams.update({
        'font.family':       'sans-serif',
        'font.sans-serif':   [PLOT_STYLE['font_family'], 'DejaVu Sans'],

        # Text: 8 pt ticks, legends, notes; 9 pt labels.
        'font.size':         _fs('annot'),
        'axes.labelsize':    _fs('label'),
        'axes.titlesize':    _fs('title'),
        'axes.titleweight':  'normal',
        'xtick.labelsize':   _fs('tick'),
        'ytick.labelsize':   _fs('tick'),
        'legend.fontsize':   _fs('legend'),
        'legend.title_fontsize': _fs('legend'),
        'legend.frameon':    False,

        # Rules and ticks. Matplotlib's defaults (0.8 pt spines, 3.5 pt
        # ticks) are heavy on a 2.5 in canvas, so both come down.
        'axes.linewidth':    PLOT_STYLE['axes_linewidth'],
        'xtick.major.width': PLOT_STYLE['tick_linewidth'],
        'ytick.major.width': PLOT_STYLE['tick_linewidth'],
        'xtick.major.size':  PLOT_STYLE['tick_length'],
        'ytick.major.size':  PLOT_STYLE['tick_length'],
        'xtick.minor.width': PLOT_STYLE['tick_linewidth'] * 0.75,
        'ytick.minor.width': PLOT_STYLE['tick_linewidth'] * 0.75,
        'xtick.minor.size':  PLOT_STYLE['tick_length'] * 0.6,
        'ytick.minor.size':  PLOT_STYLE['tick_length'] * 0.6,

        # Data marks.
        'lines.linewidth':   PLOT_STYLE['trace_linewidth'],
        'lines.markersize':  PLOT_STYLE['marker_size'],
        'lines.markeredgewidth': PLOT_STYLE['marker_edge_width'],

        # Output. fonttype 42 embeds TrueType rather than Type 3, which
        # keeps the text selectable and searchable in the final thesis PDF.
        'pdf.fonttype':      42,
        'ps.fonttype':       42,
        'svg.fonttype':      'none',
        'savefig.dpi':       PLOT_STYLE['dpi_raster'],
        'savefig.bbox':      'standard',

        'figure.facecolor':  'white',
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'grid.alpha':        0.4,
        'grid.color':        MFA_COLORS['grid'],
        'grid.linewidth':    PLOT_STYLE['axes_linewidth'],

        # Blue-to-red colour cycle paired with linestyle & marker cycles.
        # Six entries so grouped plots have distinct symbols out to n=6
        # before wrapping.
        'axes.prop_cycle': (
            mpl.cycler(color=[
                MFA_COLORS['dark_blue'],
                MFA_COLORS['medium_blue'],
                MFA_COLORS['medium_red'],
                MFA_COLORS['dark_red'],
                MFA_COLORS['light_blue'],
                MFA_COLORS['light_red'],
            ])
            + mpl.cycler(linestyle=list(MFA_LINESTYLES[:6]))
            + mpl.cycler(marker=list(MFA_MARKERS[:6]))
        ),
    })


def get_time_colormap(n_steps: int) -> List[Tuple[float, float, float, float]]:
    """Returns a list of colors forming the full Blue -> Red gradient."""
    # Define the full 9-color gradient from the user's palette
    colors = [
        MFA_COLORS['dark_blue'], MFA_COLORS['medium_blue'], MFA_COLORS['light_blue'],
        MFA_COLORS['pale_blue'], MFA_COLORS['light_grey'], MFA_COLORS['pale_red'],
        MFA_COLORS['light_red'], MFA_COLORS['medium_red'], MFA_COLORS['dark_red']
    ]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("mfa_full_gradient", colors)
    
    if n_steps == 1:
        return [cmap(0.5)]
    return [cmap(i / (n_steps - 1)) for i in range(n_steps)]

def get_mfa_continuous_cmap() -> mpl.colors.LinearSegmentedColormap:
    """Returns a continuous matplotlib colormap for Kymographs (Blue->White->Red)."""
    # Optimized for heatmaps: Dark Blue (Low) -> White (Mid) -> Dark Red (High)
    nodes = [0.0, 0.2, 0.5, 0.8, 1.0]
    colors = [
        '#000000', # Black (Background)
        MFA_COLORS['dark_blue'],
        MFA_COLORS['light_blue'],
        MFA_COLORS['medium_red'],
        MFA_COLORS['dark_red']
    ]
    return mpl.colors.LinearSegmentedColormap.from_list("mfa_kymo", list(zip(nodes, colors)))

def save_plot_png(save_path: Union[str, Path], dpi: int = 300) -> None:
    save_path_png = Path(save_path).with_suffix(".png")
    save_path_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path_png), dpi=dpi, bbox_inches='tight', format='png')
    logger.info(f"Plot saved: {save_path_png.name}")

def save_plot_pdf(save_path: Union[str, Path], dpi: int = 300) -> None:
    """
    Save the current matplotlib figure as a PDF (vector format).

    Mirror of save_plot_png. Use for figures intended for the thesis or a
    publication -- PDF stays sharp at any zoom level and embeds fonts as
    text rather than rasterizing them. Any raster elements in the figure
    (e.g. scatter markers, images) still respect the `dpi` argument.
    """
    save_path_pdf = Path(save_path).with_suffix(".pdf")
    save_path_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path_pdf), dpi=dpi, bbox_inches='tight', format='pdf')
    logger.info(f"Plot saved: {save_path_pdf.name}")

# =============================================================================
# 3. IMAGE PROCESSING AND DISPLAY UTILITIES
# =============================================================================

def normalize_to_8bit(image: np.ndarray) -> np.ndarray:
    """Normalizes an image using 1st and 99.9th percentiles to ignore hot pixels."""
    if image is None:
        logger.warning("normalize_to_8bit received a None image. Returning black square.")
        return np.zeros((100, 100), dtype=np.uint8)
    if image.dtype == np.uint8:
        return image
    
    try:
        # Percentile-based contrast stretching
        p_low, p_high = np.percentile(image, (1.0, 99.9))
        if p_high > p_low:
            normalized = np.clip((image - p_low) / (p_high - p_low) * 255.0, 0, 255)
        else:
            normalized = np.zeros_like(image, dtype=float)
        return normalized.astype(np.uint8)
    except Exception as e:
        logger.warning(f"Failed to normalize image. Returning as is. Error: {e}")
        if image.ndim > 2:
             return image[..., 0].astype(np.uint8)
        return image.astype(np.uint8)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotates an image by a specified angle around its center."""
    if image is None:
        logger.error("Attempted to rotate a None image.")
        return np.zeros((100, 100), dtype=np.uint8) # Return a dummy image
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, rotation_matrix, (width, height))

def prepare_display_image(image: np.ndarray, window_width: int, window_height: int) -> np.ndarray:
    """Prepares an image for display by resizing and centering it on a black canvas."""
    image_8bit = normalize_to_8bit(image)
    if len(image_8bit.shape) == 2:
        image_8bit = cv2.cvtColor(image_8bit, cv2.COLOR_GRAY2BGR)

    h, w = image_8bit.shape[:2]
    scale = min((window_width * 0.95) / w, (window_height * 0.95) / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image_8bit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((window_height, window_width, 3), dtype=np.uint8)
    y_offset = (window_height - new_h) // 2
    x_offset = (window_width - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas

def generate_dual_masks(image: np.ndarray, pipette_x: int, threshold_prot: int, 
                        threshold_body: int, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Centrally managed mask generation for Protrusion and Cell Body.
    Prevents circular imports between quantification modules.
    """
    img_8u = normalize_to_8bit(image)
    gray = img_8u if len(img_8u.shape) == 2 else cv2.cvtColor(img_8u, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    img_params = params.get('image_processing', {})
    guv_settings = params.get('guv_settings', {})
    is_guv = guv_settings.get('enable', False)
    
    # FIX: Explicitly abort if called in GUV mode to prevent thresholding the lumen
    if is_guv:
        logger.error("generate_dual_masks called in GUV mode! Thresholding is invalid for GUVs. Returning empty masks.")
        return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)

    margin_fraction = img_params.get('wall_clip_margin', 0.25)

    # fill_membrane_holes is a GUV-specific technique: it fills the hollow
    # interior of a vesicle membrane ring using convex hulls.  For regular cells,
    # applying convex hulls replaces the actual (possibly irregular/concave) cell
    # boundary with a smoothed bounding polygon — exactly what causes the mask to
    # not follow the cell contour.  Default is False so this never fires unless
    # the config explicitly sets it, which only makes sense in GUV mode.
    fill_holes = guv_settings.get('fill_membrane_holes', False)
    
    clahe = cv2.createCLAHE(clipLimit=img_params.get('clahe_clip_limit', 2.0), tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, tuple(img_params.get('gaussian_kernel_size', (3,3))), 0)
    
    margin = int(h * margin_fraction)
    pip_x = max(0, min(w, int(pipette_x)))
    
    # 1. Protrusion Mask 
    _, bin_prot = cv2.threshold(blurred, threshold_prot, 255, cv2.THRESH_BINARY)
    mask_prot = _clean_mask_internal(bin_prot, fill_holes, pip_x)
    if margin > 0:
        mask_prot[:margin, :] = 0
        mask_prot[h-margin:, :] = 0
    mask_prot[:, pip_x:] = 0
    
    # 2. Body Mask 
    _, bin_body = cv2.threshold(blurred, threshold_body, 255, cv2.THRESH_BINARY)
    mask_body = _clean_mask_internal(bin_body, fill_holes, pip_x)
    mask_body[:, :pip_x] = 0
    mask_body = _keep_blob_nearest_to_x(mask_body, pip_x)

    return mask_prot, mask_body

def _clean_mask_internal(binary: np.ndarray, fill_holes: bool = False, pipette_x: Optional[int] = None) -> np.ndarray:
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
    
    # Advanced Split-Convex Hull filling for patchy GUV membranes
    if fill_holes and pipette_x is not None:
        left_half = closed.copy()
        left_half[:, pipette_x:] = 0
        
        right_half = closed.copy()
        right_half[:, :pipette_x] = 0
        
        filled = np.zeros_like(closed)
        
        pts_left = cv2.findNonZero(left_half)
        if pts_left is not None:
            hull_left = cv2.convexHull(pts_left)
            cv2.drawContours(filled, [hull_left], -1, 255, -1)
            
        pts_right = cv2.findNonZero(right_half)
        if pts_right is not None:
            hull_right = cv2.convexHull(pts_right)
            cv2.drawContours(filled, [hull_right], -1, 255, -1)
            
        closed = filled
        
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

def _keep_blob_nearest_to_x(binary_mask: np.ndarray, reference_x: int) -> np.ndarray:
    """
    Keeps only the blob whose left edge is closest to reference_x.
    
    Why this works for our experiment:
        The main cell body always sits directly to the right of the pipette
        entrance, so its left edge is near reference_x. A passing cell that
        drifts through the pocket sits further right, giving it a larger
        left-edge distance. We discard everything except the nearest blob.
    
    Parameters
    ----------
    binary_mask  : uint8 binary image (255 = foreground)
    reference_x  : the pipette entrance x-coordinate
    
    Returns
    -------
    A new mask containing only the single nearest blob, or an empty mask
    if no blobs are found.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    
    if num_labels <= 1:
        # Only background label — nothing to keep.
        return np.zeros_like(binary_mask)
    
    best_label    = -1
    best_distance = float('inf')
    
    for i in range(1, num_labels):   # skip label 0 = background
        # CC_STAT_LEFT is the x-coordinate of the blob's leftmost pixel.
        left_edge = stats[i, cv2.CC_STAT_LEFT]
        
        # Distance between this blob's left edge and the pipette entrance.
        # The main cell will have the smallest value here.
        distance = abs(left_edge - reference_x)
        
        if distance < best_distance:
            best_distance = distance
            best_label    = i
    
    if best_label == -1:
        return np.zeros_like(binary_mask)
    
    output = np.zeros_like(binary_mask)
    output[labels == best_label] = 255
    return output

def generate_cortex_masks(mask_total: np.ndarray, cortex_thickness_px: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Splits a binary cell mask into a cortex shell and an interior (lumen).

    Steps:
        1. Erode the full cell mask inward by cortex_thickness_px pixels → lumen.
        2. Subtract lumen from original → cortex shell (the ring that eroded away).

    Parameters
    ----------
    mask_total : np.ndarray
        Binary mask of the whole cell region (255 = cell, 0 = background).
    cortex_thickness_px : int
        Shell thickness in pixels. At 0.629 µm/px, 3 px ≈ 1.9 µm.
        Configurable in config.yaml under actin_parameters → cortex_thickness_px.

    Returns
    -------
    mask_cortex : np.ndarray
        Binary mask of just the outer shell.
    mask_lumen : np.ndarray
        Binary mask of just the interior.
    """
    # Elliptical kernel erodes evenly in all directions (avoids over-eroding corners).
    kernel_size = 2 * cortex_thickness_px + 1   # must be odd, e.g. 3 px → 7×7
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    mask_lumen  = cv2.erode(mask_total, kernel, iterations=1)
    mask_cortex = cv2.subtract(mask_total, mask_lumen)   # clamps at 0, no negatives

    return mask_cortex, mask_lumen


def calculate_spatial_profile(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Calculates mean intensity per column within the mask."""
    col_sums = np.sum(image * (mask > 0), axis=0)
    col_counts = np.sum((mask > 0), axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        profile = col_sums / col_counts
        profile[col_counts == 0] = 0
    return profile

def _keep_connected_to_pipette_internal(mask: np.ndarray, pip_x: int, tolerance: int = 5) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1: return mask
    new_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        x, y, w, h_rect, area = stats[i]
        if (x + w) >= (pip_x - tolerance):
            new_mask[labels == i] = 255
    return new_mask

# =============================================================================
# 4. INTERACTIVE WINDOW UTILITIES
# =============================================================================

def draw_ui_text(img: np.ndarray, text: str, pos: Tuple[int, int], 
                 scale: float = 0.8, color: Optional[Tuple[int,int,int]] = None, thickness: int = 2) -> None:
    """
    Standardized text drawing function with high-contrast drop shadow.
    Increased size and thickness for better visibility.
    """
    if color is None: color = UI_COLORS['text']
    
    # Stronger Drop Shadow (Thick Black Outline) for contrast
    cv2.putText(img, text, (pos[0]+1, pos[1]+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+3)
    # Main Text
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
    
def add_text_overlay(img: np.ndarray, text_lines: List[str], bottom_margin: int = 30) -> None:
    """
    Adds multiple lines of text to an image's bottom-left corner.
    Includes a semi-transparent background box to ensure readability.
    """
    if not text_lines: return
    
    h, w = img.shape[:2]
    
    # Settings for larger, readable text
    font_scale = 0.8
    font_thickness = 2
    line_height = 35
    padding = 15
    
    # Calculate Box Dimensions
    num_lines = len(text_lines)
    text_block_height = num_lines * line_height
    
    # Estimate width (approximate, usually sufficient)
    max_char_count = max(len(line) for line in text_lines)
    box_width = int(max_char_count * 15 * font_scale) + (padding * 2)
    box_width = min(box_width, w) # Clamp to image width
    
    # Box Coordinates
    y_start = h - bottom_margin - text_block_height - padding
    y_end = h - bottom_margin + padding
    
    # Draw Semi-Transparent Background Box
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y_start), (box_width, y_end), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    # Draw Lines
    # We iterate forward to draw Top-to-Bottom within the calculated box
    current_y = y_start + line_height + 5
    for text in text_lines:
        draw_ui_text(img, text, (padding, current_y), scale=font_scale, thickness=font_thickness, color=UI_COLORS['text'])
        current_y += line_height

def create_centered_window(window_name: str, width: int, height: int) -> None:
    """Creates and centers a resizable OpenCV window on the screen."""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)
    screen_w, screen_h = get_screen_dimensions()
    pos_x = max(0, (screen_w - width) // 2)
    pos_y = max(0, (screen_h - height) // 2)
    cv2.moveWindow(window_name, pos_x, pos_y)

def get_screen_dimensions() -> Tuple[int, int]:
    """Retrieves the primary screen's width and height in pixels.
    
    Uses Tkinter to get screen size. Falls back to a default if Tkinter fails.
    """
    try:
        root = tk.Tk()
        root.withdraw()
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return screen_w, screen_h
    except (ImportError, tk.TclError):
        logger.warning("Tkinter not available. Using default screen size of 1920x1080.")
        return 1920, 1080

# =============================================================================
# 5. DATA EXPORT UTILITIES
# =============================================================================

def save_protrusion_and_fit_csv(trap_index: int, time_points: np.ndarray, protrusions: np.ndarray, E: float, eta1: float, eta2: float, r_squared: float, output_dir: Union[str, Path]) -> None:
    """Saves time-series protrusion data and Jeffreys model parameters to a CSV."""
    df = pd.DataFrame({
        'Time_s': time_points,
        f'Trap_{trap_index+1}_Protrusion_um': protrusions
    })
    # Add fit parameters as single-value columns that repeat
    df['E_Pa'] = E
    df['eta1_Pa_s'] = eta1
    df['eta2_Pa_s'] = eta2
    df['R_squared'] = r_squared
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_filename = f"trap_{trap_index+1:02d}_timeseries_and_fit.csv"
    csv_path = output_path / csv_filename
    df.to_csv(csv_path, index=False)
    logger.info(f"   Detailed CSV saved: {csv_path.name}")

# =============================================================================
# 6. WORKFLOW AND DATA LOADING UTILITIES
# =============================================================================

class ProgressTracker:
    """A simple class to track and display progress through trap processing."""
    def __init__(self, total_traps: int) -> None:
        self.total_traps = total_traps
        self.start_time = time.time()
        self.trap_times: List[float] = []
        self.processed_count = 0
        self.trap_start_time = time.time() # Initialize

    def start_trap(self, trap_index: int) -> None:
        """Marks the start of processing for a new trap."""
        self.trap_start_time = time.time()
        elapsed = self.trap_start_time - self.start_time
        # Use trap_index for total, but processed_count for ETA
        logger.info(f"\n--- Processing Trap {trap_index+1}/{self.total_traps} (Elapsed: {elapsed:.1f}s) ---")

    def finish_trap(self, trap_index: int, skipped: bool = False) -> None:
        """Marks the end of processing for a trap and updates ETA."""
        if not skipped:
            trap_time = time.time() - self.trap_start_time
            self.trap_times.append(trap_time)
            self.processed_count += 1
            avg_time = np.mean(self.trap_times)
            remaining_traps = self.total_traps - (trap_index + 1)
            eta = remaining_traps * avg_time
            logger.info(f"Trap #{trap_index+1} done in {trap_time:.1f}s (ETA: {eta:.1f}s)")
        else:
            logger.warning(f"Trap #{trap_index+1} skipped.")

    def print_final_summary(self) -> None:
        """Prints a final summary of the total processing time."""
        total_time = time.time() - self.start_time
        logger.info("\n=== ANALYSIS COMPLETE ===")
        logger.info(f"Total time: {total_time:.1f}s | Traps processed: {self.processed_count}/{self.total_traps}")

class MemoryEfficientFrameLoader:
    """
    Caches a limited number of image frames in memory to reduce I/O.
    Crucial for the interactive setup phase where the user scrolls through frames.
    """
    def __init__(self, file_reader: 'FileRead', max_cache_size: int = 50) -> None:
        self.file_reader = file_reader
        self.max_cache_size = max_cache_size
        self.cache: Dict[int, np.ndarray] = {}
        self.order: List[int] = []

    def get_frame(self, idx: int) -> np.ndarray:
        """Retrieves a frame by index, checking the cache first."""
        # 1. Hit: Return cached image
        if idx in self.cache:
            return self.cache[idx]
        
        # 2. Miss: Load from disk
        img = self.file_reader.read_img(self.file_reader.tif_files[idx])
        if img is None:
            logger.error(f"Failed to read image at index {idx}: {self.file_reader.tif_files[idx]}")
            # Return a blank image to prevent crashes
            return np.zeros((100, 100), dtype=np.uint8) 
        
        # 3. Update Cache (Evict oldest if full)
        self.cache[idx] = img
        self.order.append(idx)
        
        if len(self.order) > self.max_cache_size:
            oldest_idx = self.order.pop(0)
            del self.cache[oldest_idx]
            
        return img

    def clear_cache(self) -> None:
        """Manually dumps the cache to free RAM.
        
        Note: gc.collect() is included here because this cache holds large
        image arrays (often 100+ MB per frame). Explicit collection ensures
        memory is released immediately rather than waiting for Python's
        automatic GC, which is important during the interactive setup phase
        where users may scroll through hundreds of frames rapidly.
        """
        self.cache.clear()
        self.order.clear()
        gc.collect()

# =============================================================================
# 7. IMAGE MANIPULATION UTILITIES (WORKER SAFE)
# =============================================================================

def crop_single_trap(frame: np.ndarray, roi: List[int], rotation_angle: float = 0.0) -> Optional[np.ndarray]:
    """
    Worker-safe cropping. If rotation_angle is 0, it uses high-speed slicing.
    This prevents redundant rotation of pre-processed frames in shared memory.
    """
    if frame is None or roi is None:
        return None
        
    # Only rotate if the angle is not zero (handles raw frame processing)
    if rotation_angle != 0:
        frame = rotate_image(frame, rotation_angle)
    
    y_min, y_max, x_min, x_max = roi
    h, w = frame.shape[:2]
    
    # Safety clipping
    y_min, x_min = max(0, y_min), max(0, x_min)
    y_max, x_max = min(h, y_max), min(w, x_max)
    
    return frame[y_min:y_max, x_min:x_max].copy()