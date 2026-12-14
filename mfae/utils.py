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
    from mfae import utils

logger = logging.getLogger(__name__)

# =============================================================================
# 1. LOGGING CONFIGURATION
# =============================================================================

class _ShortNameFormatter(logging.Formatter):
    """Shows logger names without the package prefix: 'membrane.detection', not 'mfae.membrane.detection'."""

    def format(self, record: logging.LogRecord) -> str:
        record.short_name = record.name[5:] if record.name.startswith("mfae.") else record.name
        return super().format(record)


def setup_logging(debug_mode: bool = False, log_file: Optional[Path] = Path('mfa_analysis.log'),
                  mode: str = 'w') -> None:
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
    formatter = _ShortNameFormatter(
        '%(asctime)s - %(short_name)-26s - %(levelname)-8s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level) # User-facing level
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    if log_file is not None:                    # None: console only
        try:
            file_handler = logging.FileHandler(log_file, mode=mode)
            file_handler.setLevel(logging.DEBUG) # Always log DEBUG to file
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except (IOError, PermissionError) as e:
            root_logger.warning(f"Could not open log file {log_file}: {e}. Logging to console only.")

    # Suppress overly verbose logs from third-party libraries
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    # fontTools: matplotlib delegates PDF font embedding (pdf.fonttype=42) to
    # fontTools, which by default logs an INFO line per glyph-table subset and
    # a DEBUG line per table read. Silencing the parent logger covers every
    # child (fontTools.subset, fontTools.ttLib.ttFont, fontTools.subset.timer,
    # fontTools.ttLib.tables.otBase, ...).
    logging.getLogger('fontTools').setLevel(logging.WARNING)

# =============================================================================
# 2. PLOTTING AND STYLING UTILITIES
# =============================================================================
# This block was ported from the GUV chapter's plotting.py so that every
# figure in every chapter of the thesis prints at the same physical size,
# with the same fonts, at the same target point size. The core idea: define
# ONE canonical printed width (page_textwidth_in, derived from an A5 page at
# hscale=0.75) and one target point size for each text role (title, label,
# tick, legend, annot). Figures drawn at a non-standard width use
# _fs_for_width() so their fonts are scaled to come out at the right point
# size after LaTeX resizes them on the final page.
#
# The categorical data palette has been swapped to the same blue ramp used
# in the GUV chapter so both chapters read as one visual family. The blue
# -> red time gradient (kymographs / time-color sequences) is kept — it
# encodes time DIRECTION, which a monochrome ramp cannot express.
#
# Pulse and rupture event markers use warm accent hues so they stay
# distinguishable against the now-all-blue data traces.
# =============================================================================

import seaborn as sns  # required by set_paper_style() below

# --- Centralized Color Palette (Blue-family with warm event accents) -------
MFA_COLORS = {
    # ── Blue ramp (canonical categorical palette) ──────────────────────────
    # Same hex codes as the GUV chapter's CONDITION_PALETTE. Legacy keys
    # 'dark_blue' / 'medium_blue' / 'light_blue' / 'pale_blue' are kept so
    # any old references still resolve — they just now point at blue-purple
    # tones instead of the previous saturated-blue tones.
    'dark_blue':   '#1a243d',
    'medium_blue': '#34487a',
    'light_blue':  '#5d6ea6',
    'pale_blue':   '#9896bb',

    # ── Neutrals for grid lines, empty states, etc. ────────────────────────
    'light_grey':  '#E7E6E3',
    'white':       '#F9F9F9',

    # ── Warm accents (RESERVED for event markers / annotations) ────────────
    # Data traces should not draw from these — they are reserved so pulse
    # and rupture vertical lines stay visible against blue data.
    'pale_red':    '#FDDBC7',
    'light_red':   '#F6A482',
    'medium_red':  '#D75F4C',
    'dark_red':    '#B31529',

    # ── UI semantic mapping (OpenCV overlays — kept unchanged) ─────────────
    # OpenCV UI elements sit on live microscopy frames, not data plots, so
    # they keep their high-contrast blue/red hues for clarity against
    # grayscale image data.
    'ui_guide':    '#3A93C3',
    'ui_pipette':  '#1065AB',
    'ui_mask':     '#B31529',
    'ui_text':     '#F9F9F9',

    # ── Plotting defaults (semantic slots — DO NOT rename) ─────────────────
    # Downstream plotting code references these by name. Only the hex
    # values have been rewired to the blue palette; keys are unchanged.
    'primary':     '#1a243d',  # darkest blue — main trace / raw points
    'secondary':   '#5d6ea6',  # medium blue  — protrusion / fits
    'tertiary':    '#9896bb',  # pale blue    — cell body
    'quaternary':  '#34487a',  # dark blue    — total / intensity trace

    # ── Event markers (warm, for contrast against blue data) ───────────────
    'pulse':       '#D75F4C',  # medium red — pulse vertical dashed line
    'rupture':     '#B31529',  # dark red   — rupture vertical dashed line

    'grid':        '#D9E4E9',
    'background':  '#FFFFFF',

    # ── Blue -> red time gradient (kymograph / time-colored traces) ────────
    # Diverging on purpose. Blue = early, red = late is the strongest
    # time-direction cue available and no monochrome ramp matches it.
    'time_gradient_start': '#1a243d',
    'time_gradient_end':   '#B31529',
}

# --- Region palette (parallel to bulk_plotting's PALETTE_REGION) -----------
# Mirrors the GUV cortex-density gradient logic: the region of primary
# interest sits at medium tone, contextual regions at lighter tones, and
# aggregate summaries at the darkest tone.
MFA_REGION_PALETTE = {
    'Protrusion': '#5d6ea6',  # medium — the focal region of interest
    'Body':       '#9896bb',  # light  — contextual backdrop
    'Total':      '#1a243d',  # darkest — aggregate summary
    'Tip':        '#34487a',  # dark   — top-N% subregion within protrusion
}

# =============================================================================
# 2a. PAGE-AWARE FIGURE SIZING (ported from GUV chapter plotting.py)
# =============================================================================

# The single shared "settings sheet" for every figure. Downstream plotting
# code should read canvas widths and target font sizes from here so a
# single edit changes the whole thesis's visual proportions.
PLOT_STYLE = {
    "font_family":          "Arial",
    "sns_style":            "ticks",
    "sns_context":          "paper",

    # A5 page 17 cm wide x hscale 0.75 = 12.75 cm = 5.02 in.
    # This is the width _fs() targets when computing font sizes, so text
    # is drawn at the correct point size after LaTeX resizes the figure
    # to fit this width on the final page.
    "page_textwidth_in":    5.02,

    # Target PRINTED font sizes (points) on the final page.
    "fontsize_title_pt":    12.0,
    "fontsize_label_pt":    12.0,
    "fontsize_tick_pt":     12.0,
    "fontsize_legend_pt":   12.0,
    "fontsize_annot_pt":    12.0,

    # Line widths (unitless — no pt-conversion needed).
    "axes_linewidth":       1.5,
    "tick_linewidth":       1.5,

    # Canvas widths (inches). "Single column" = one Axes.
    # Grids multiply per_panel_* by nrows / ncols.
    "single_col_width_in":      7.0,
    "single_col_height_in":     5.5,
    "per_panel_width_in":       3.0,
    "per_panel_height_in":      3.6,

    "dpi_raster":               600,   # for raster elements embedded in PDF
}


def _fs(role: str) -> float:
    """
    Returns the matplotlib fontsize needed for text to PRINT at the target
    point size in PLOT_STYLE, assuming the figure is drawn at the standard
    single-column width. Roles: title, label, tick, legend, annot.

    For grids or other non-standard widths, use _fs_for_width() instead —
    pass in that figure's actual width so the conversion accounts for how
    much the figure will be scaled on the printed page.
    """
    return _fs_for_width(role, PLOT_STYLE["single_col_width_in"])


def _fs_for_width(role: str, drawn_width_in: float) -> float:
    """
    Same as _fs() but for figures whose canvas width isn't the standard
    single-column width. Pass in the width (inches) actually used in
    plt.subplots(figsize=(drawn_width_in, ...)).
    """
    target_pt = PLOT_STYLE[f"fontsize_{role}_pt"]
    scale_factor = PLOT_STYLE["page_textwidth_in"] / drawn_width_in
    return target_pt / scale_factor


def _get_figsize_single_col() -> Tuple[float, float]:
    """Standard (width, height) in inches for a one-panel figure."""
    return (PLOT_STYLE["single_col_width_in"], PLOT_STYLE["single_col_height_in"])


def _get_figsize_grid(nrows: int, ncols: int) -> Tuple[float, float]:
    """
    (width, height) in inches for an nrows x ncols grid. Because width
    scales with ncols, downstream code MUST use _fs_for_width(role, width)
    when setting fonts on grid figures.
    """
    width  = PLOT_STYLE["per_panel_width_in"]  * ncols
    height = PLOT_STYLE["per_panel_height_in"] * nrows
    return (width, height)

# =============================================================================
# 2b. OPENCV UI COLORS (unchanged)
# =============================================================================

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

def baseline_window(start_idx: int, end_excl: int, pulse_idx: Optional[int],
                    n: int, has_pulse: bool) -> Tuple[int, int]:
    """
    Frames [b0, b1) for the F0 baseline of dye/actin, inside the tracked cell
    only (start_idx = its entry, end_excl = its exit + 1).

    With a pulse: the n frames just before the pulse, clipped to the cell
    (a cell that left before the pulse gets its own last n frames). Without
    a pulse, or if that window is empty (cell entered at the pulse): the
    cell's first n frames.
    """
    start_idx, end_excl, n = int(start_idx), int(end_excl), max(1, int(n))
    if has_pulse and pulse_idx is not None:
        b1 = min(int(pulse_idx), end_excl)
        b0 = max(start_idx, b1 - n)
        if b1 > b0:
            return b0, b1
        logger.warning("Baseline: the tracked cell has no frames before the pulse; "
                       "using its first %d frames instead.", n)
    return start_idx, min(start_idx + n, end_excl)


# Outline colours (BGR) of the LineDetection masks, shared by the tracking
# movie and the dye/actin debug movies so the same mask looks the same in all.
MASK_OUTLINE_PROT = (220, 80, 255)   # magenta
MASK_OUTLINE_BODY = (255, 210, 60)   # cyan


def draw_mask_outlines(display: np.ndarray, mask_prot: Optional[np.ndarray],
                       mask_body: Optional[np.ndarray], frame_idx: Optional[int] = None,
                       n_frames: Optional[int] = None) -> np.ndarray:
    """
    Draw the LineDetection protrusion (magenta) and body (cyan) outlines on a
    debug frame, in place, plus 'frame N/total' (1-based, as in the tracking
    movie) in the bottom-left corner when frame_idx is given.
    """
    for mask, colour in ((mask_body, MASK_OUTLINE_BODY), (mask_prot, MASK_OUTLINE_PROT)):
        if mask is None or not np.any(mask):
            continue
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(display, contours, -1, colour, 1)
    if frame_idx is not None:
        label = f"f{frame_idx + 1}" + (f"/{n_frames}" if n_frames else "")
        cv2.putText(display, label, (2, display.shape[0] - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return display


def get_bgr_color(color_name: str) -> Tuple[int, int, int]:
    """Retrieves a BGR tuple from the MFA_COLORS palette by name."""
    hex_val = MFA_COLORS.get(color_name, MFA_COLORS['white'])
    return hex_to_bgr(hex_val)

# =============================================================================
# 2c. GLOBAL STYLE + SAVE HELPERS
# =============================================================================

def set_paper_style(*_legacy_args, **_legacy_kwargs) -> None:
    """
    Applies the shared seaborn theme and matplotlib rcParams used by every
    figure in the pipeline. Ports the GUV chapter's set_paper_style():
        - seaborn "ticks" style, "paper" context
        - Arial (falling back to DejaVu Sans)
        - top/right spines off
        - pdf.fonttype = 42 (Type-3-free PDFs)
        - Tick/label/title/legend sizes come from PLOT_STYLE via _fs()

    Grid figures with a non-standard width should still call
    _fs_for_width(role, width) locally when setting sizes; the rcParams
    here only cover the standard-width case.

    *args/**kwargs are absorbed so legacy call sites that used to pass
    base_fontsize / dpi still work — those parameters are now controlled
    centrally through PLOT_STYLE.
    """
    sns.set_theme(
        style   = PLOT_STYLE["sns_style"],
        context = PLOT_STYLE["sns_context"],
    )
    mpl.rcParams.update({
        "font.family":        "sans-serif",
        "font.sans-serif":    [PLOT_STYLE["font_family"], "DejaVu Sans"],
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.linewidth":     PLOT_STYLE["axes_linewidth"],
        "xtick.major.width":  PLOT_STYLE["tick_linewidth"],
        "ytick.major.width":  PLOT_STYLE["tick_linewidth"],
        "xtick.labelsize":    _fs("tick"),
        "ytick.labelsize":    _fs("tick"),
        "axes.labelsize":     _fs("label"),
        "axes.titlesize":     _fs("title"),
        "legend.fontsize":    _fs("legend"),
        "legend.frameon":     False,
        "figure.facecolor":   MFA_COLORS['background'],
        "grid.color":         MFA_COLORS['grid'],
        "grid.alpha":         0.4,
        "pdf.fonttype":       42,
        "svg.fonttype":       "none",
    })

def get_time_colormap(n_steps: int) -> List[Tuple[float, float, float, float]]:
    """
    Discrete sample of the blue -> red time gradient. Kept diverging on
    purpose: blue -> red encodes time direction in kymographs and time-
    colored trace overlays. No monochrome ramp is equivalent.
    """
    colors = [
        MFA_COLORS['dark_blue'],   MFA_COLORS['medium_blue'], MFA_COLORS['light_blue'],
        MFA_COLORS['pale_blue'],   MFA_COLORS['light_grey'],  MFA_COLORS['pale_red'],
        MFA_COLORS['light_red'],   MFA_COLORS['medium_red'],  MFA_COLORS['dark_red'],
    ]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("mfa_full_gradient", colors)
    if n_steps == 1:
        return [cmap(0.5)]
    return [cmap(i / (n_steps - 1)) for i in range(n_steps)]

def get_mfa_continuous_cmap() -> mpl.colors.LinearSegmentedColormap:
    """
    Continuous colormap for kymographs (Black -> Blue -> White -> Red).
    Same rationale as get_time_colormap: kymographs need direction, not
    category, so the diverging axis is preserved.
    """
    nodes = [0.0, 0.2, 0.5, 0.8, 1.0]
    colors = [
        '#000000',
        MFA_COLORS['dark_blue'],
        MFA_COLORS['light_blue'],
        MFA_COLORS['medium_red'],
        MFA_COLORS['dark_red'],
    ]
    return mpl.colors.LinearSegmentedColormap.from_list("mfa_kymo", list(zip(nodes, colors)))

def save_plot_pdf(save_path: Union[str, Path], dpi: Optional[int] = None) -> None:
    """
    Saves the current matplotlib figure as a PDF at the standardized DPI.

    Why PDF instead of PNG:
        PDFs store drawings as vectors, so they stay perfectly sharp at any
        print/zoom level — important for thesis figures embedded in LaTeX.
        dpi still matters for RASTER elements baked into the figure (e.g.
        scatter markers, imshow images); PLOT_STYLE["dpi_raster"] controls
        that so it's consistent across every figure.

    Whatever extension is in save_path is replaced with '.pdf'. This keeps
    existing call sites — which pass '.png' paths — working during the
    migration.
    """
    if dpi is None:
        dpi = PLOT_STYLE["dpi_raster"]
    save_path_pdf = Path(save_path).with_suffix(".pdf")
    save_path_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path_pdf), dpi=dpi, bbox_inches='tight', format='pdf')
    logger.info(f"Plot saved: {save_path_pdf.name}")

# Backward-compat alias: any legacy code still calling save_plot_png() now
# transparently writes a PDF. Safe to remove once every call site has been
# migrated to save_plot_pdf().
def save_plot_png(save_path: Union[str, Path], dpi: Optional[int] = None) -> None:
    """DEPRECATED shim during the PNG -> PDF migration.
    Writes a PDF regardless of the extension in save_path."""
    save_plot_pdf(save_path, dpi=dpi)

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

# =============================================================================
# MEMBRANE-CHANNEL ENHANCEMENT (mask generation only)
# =============================================================================
# The membrane channel is used for one thing only: building binary masks of
# the protrusion and the cell body. No intensity is ever measured from it, so
# we can transform it however we like to make the cell/background boundary
# crisp and, above all, *consistent from frame to frame*.
#
# The older path (per-frame percentile stretch -> CLAHE -> fixed threshold)
# had two problems:
#   1. normalize_to_8bit stretches every frame by its own 1-99.9 percentiles,
#      so the same 0-255 threshold means a different raw intensity in each
#      frame (a bright protrusion tip makes the body look dim, bleaching
#      changes the stretch, ...).
#   2. CLAHE with an 8x8/16x16 tile grid on a ~70 px tall trap ROI equalises
#      tiles only a few pixels wide. Background noise is amplified locally,
#      and the cell/background separation gets flattened, so the histogram
#      turns unimodal and no single threshold separates cell from background.
#
# The enhancement below replaces both with a background-referenced
# signal-to-noise image:
#       SNR(x, y) = (smoothed(x, y) - background) / noise
# where background and noise are re-estimated in every frame from the
# background peak of the histogram. A threshold therefore means "k noise
# units above the local background" in every frame, regardless of exposure,
# bleaching, or how bright other structures in the ROI are.
#
# IMPORTANT: these functions always return NEW arrays and never modify the
# input. Intensity-based analyses (actin, dye uptake) must keep reading the
# raw ROI pixels and only borrow the masks.

def _membrane_enhancement_settings(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    img_p = (params or {}).get('image_processing', {}) or {}
    return {
        'enable':          bool(img_p.get('membrane_enhancement', True)),
        'denoise_sigma':   float(img_p.get('membrane_denoise_sigma', 1.0)),
        'denoise_sigma_along': float(img_p.get('membrane_denoise_sigma_along', 1.0)),
        'snr_full_scale':  float(img_p.get('membrane_snr_full_scale', 40.0)),
        'fill_holes':      bool(img_p.get('membrane_fill_holes', True)),
        'max_hole_frac':   float(img_p.get('membrane_max_hole_fraction', 0.25)),
        'relative_level':  float(img_p.get('membrane_relative_level', 0.3)),
        'hysteresis':      float(img_p.get('membrane_hysteresis', 0.35)),
        'hysteresis_min_snr': float(img_p.get('membrane_hysteresis_min_snr', 4.0)),
        'hysteresis_min_seed': int(img_p.get('min_area_threshold', 100)),
        'wall_margin':     float(img_p.get('wall_clip_margin', 0.25)),
    }


def membrane_enhancement_enabled(params: Optional[Dict[str, Any]]) -> bool:
    """True when the SNR enhancement replaces the CLAHE path (cell mode only)."""
    if (params or {}).get('guv_settings', {}).get('enable', False):
        return False
    return _membrane_enhancement_settings(params)['enable']


def _half_max_crossing(hist: np.ndarray, centers: np.ndarray, peak: int, step: int) -> Optional[float]:
    """Distance from the peak to where the histogram first drops below half max (linear interp)."""
    half = hist[peak] / 2.0
    i = peak
    while 0 <= i + step < len(hist):
        j = i + step
        if hist[j] < half:
            # interpolate between i (>= half) and j (< half)
            f = (hist[i] - half) / max(hist[i] - hist[j], 1e-12)
            x = centers[i] + f * (centers[j] - centers[i])
            return abs(x - centers[peak])
        i = j
    return None


def estimate_background_and_noise(image: np.ndarray) -> Tuple[float, float]:
    """
    Robust background level and noise of a (smoothed) membrane image.

    Background = mode of the intensity histogram (the medium around the cell
    is the most common intensity in a trap ROI).

    Noise = width of the background peak, from its half-width at half maximum
    (HWHM / 1.1774 = sigma for a Gaussian peak). The narrower of the two
    flanks is used: dark channel walls/PDMS only widen the left flank and
    cell pixels only widen the right flank, and neither touches the flank
    on the other side. This is measured on the image actually being
    thresholded, so smoothing, interpolation from rotation and mild
    illumination gradients are all included automatically.

    (An earlier version used the MAD of all pixels below the mode. Thick
    dark walls make up a large share of those pixels and inflated the noise
    several-fold, so dim cells showed up at only 2-5 sigma.)
    """
    v = np.asarray(image, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size < 16:
        return (float(v.mean()) if v.size else 0.0), 1.0
    lo, hi = np.percentile(v, (0.5, 99.5))
    if hi <= lo:
        return float(lo), 1.0
    k = np.array([1, 4, 6, 4, 1], dtype=np.float64); k /= k.sum()

    # Pass 1: coarse mode over the full range.
    hist, edges = np.histogram(v, bins=256, range=(lo, hi))
    hist = np.convolve(hist.astype(np.float64), k, mode='same')
    i = int(np.argmax(hist))
    bg = 0.5 * (edges[i] + edges[i + 1])
    sigma = (hi - lo) / 8.0  # generous start, refined below

    # Passes 2-4: zoom in on the background peak and measure its width.
    for _ in range(3):
        r = max(5.0 * sigma, 1e-6)
        sel = v[(v >= bg - r) & (v <= bg + r)]
        if sel.size < 16:
            break
        hist, edges = np.histogram(sel, bins=128, range=(bg - r, bg + r))
        hist = np.convolve(hist.astype(np.float64), k, mode='same')
        centers = 0.5 * (edges[:-1] + edges[1:])
        i = int(np.argmax(hist))
        bg = float(centers[i])
        widths = [w for w in (_half_max_crossing(hist, centers, i, -1),
                              _half_max_crossing(hist, centers, i, +1)) if w is not None]
        if not widths:
            break
        new_sigma = min(widths) / 1.1774
        bin_w = edges[1] - edges[0]
        new_sigma = max(new_sigma, bin_w)
        if abs(new_sigma - sigma) < 0.02 * sigma:
            sigma = new_sigma
            break
        sigma = new_sigma
    return float(bg), float(max(sigma, 1e-6))


def membrane_snr_image(image: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """
    Unclipped signal-to-noise image of the membrane channel (float32):
    float conversion of the raw pixels -> anisotropic Gaussian denoise ->
    per-frame background/noise estimate -> (smoothed - background) / noise.
    enhance_membrane_image maps it to 8 bit for thresholding; comparisons of
    signal levels (e.g. the protrusion leak cut) use it unclipped, since the
    8-bit image saturates at membrane_snr_full_scale.
    """
    if image is None:
        return np.zeros((100, 100), dtype=np.float32)
    cfg = _membrane_enhancement_settings(params)
    img = np.asarray(image)
    if img.ndim == 3:
        img = img[..., 0] if img.shape[2] == 1 else cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2GRAY)
    img_f = img.astype(np.float32)  # always a copy -> raw ROI is never touched
    # Anisotropic denoising: stronger smoothing ALONG the channel (x, the
    # ROI is rotated so the channel is horizontal) than across it. The
    # protrusion is a long horizontal structure, so averaging along x raises
    # its SNR (~2x for sigma_along=3 vs 1) while the across-channel blur stays
    # small and keeps its upper/lower edges sharp. This is what makes faint
    # cells segmentable without pushing the threshold into the noise.
    sy = max(cfg['denoise_sigma'], 0.0)
    sx = max(cfg['denoise_sigma_along'], sy)
    if sx > 0:
        img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sx, sigmaY=sy if sy > 0 else 1e-3)
    bg, noise = estimate_background_and_noise(img_f)
    snr = (img_f - bg) / noise
    return snr.astype(np.float32)


def enhance_membrane_image(image: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """
    Contrast-enhanced 8-bit membrane image used ONLY for thresholding: the
    signal-to-noise image (membrane_snr_image) mapped so that
    SNR = membrane_snr_full_scale becomes 255 and background (SNR <= 0) is 0.
    A threshold T on this image corresponds to T * snr_full_scale / 255
    noise units above background (see threshold_to_snr).
    """
    if image is None:
        return np.zeros((100, 100), dtype=np.uint8)
    gain = 255.0 / max(_membrane_enhancement_settings(params)['snr_full_scale'], 1e-3)
    return np.clip(membrane_snr_image(image, params) * gain, 0, 255).astype(np.uint8)


# Along-channel smoothing levels offered in the threshold window (F key).
MEMBRANE_SMOOTHING_LEVELS = (1.0, 2.0, 3.0, 5.0)


def suggest_membrane_smoothing(image: np.ndarray, pipette_x: int,
                               params: Optional[Dict[str, Any]] = None) -> float:
    """
    Starting along-channel smoothing for one trap, from how faint the cell is.

    Bright cells keep light smoothing (sharpest edges, most accurate length);
    faint cells get stronger smoothing along the channel, which roughly
    doubles the protrusion SNR at 3 px. Brightness is the 99th percentile
    SNR of the trap at light smoothing, ignoring the clipped channel walls.
    """
    levels = MEMBRANE_SMOOTHING_LEVELS
    p = {**(params or {}), 'image_processing': {**((params or {}).get('image_processing', {}) or {}),
                                                'membrane_denoise_sigma_along': levels[0]}}
    full_scale = _membrane_enhancement_settings(p)['snr_full_scale']
    enh = enhance_membrane_image(image, p).astype(np.float32) * full_scale / 255.0
    h = enh.shape[0]
    m = int(h * float(p['image_processing'].get('wall_clip_margin', 0.25)))
    region = enh[m:h - m, :] if m > 0 else enh
    peak = float(np.percentile(region, 99)) if region.size else 0.0
    if peak >= 12.0:
        return levels[0]
    if peak >= 8.0:
        return levels[1]
    if peak >= 5.0:
        return levels[2]
    return levels[3]


def suggest_membrane_full_scale(image: np.ndarray, params: Optional[Dict[str, Any]] = None) -> float:
    """
    SNR to map to 255 for one trap, so the threshold range covers the cell.

    The background is the most common intensity of the ROI, which is often
    the dark PDMS rather than the medium. The medium (and any free dye in it)
    is then already tens of noise units above "background" and a bright cell
    hundreds, so with a fixed 40-sigma full scale the medium, the halo and the
    cell all clip to 255: the slider cannot separate them, and the mask fills
    the whole channel lumen at any threshold.

    Returns the configured membrane_snr_full_scale, or more when the trap's
    brightest signal (99.5th percentile SNR, at the current smoothing) would
    clip, rounded up to two significant digits with 10 % headroom.
    """
    cfg_scale = _membrane_enhancement_settings(params)['snr_full_scale']
    snr = membrane_snr_image(image, params)
    if snr.size == 0:
        return cfg_scale
    peak = float(np.percentile(snr, 99.5)) * 1.1
    if not np.isfinite(peak) or peak <= cfg_scale:
        return cfg_scale
    mag = 10.0 ** (np.floor(np.log10(peak)) - 1)
    return float(np.ceil(peak / mag) * mag)


def threshold_to_snr(threshold: float, params: Optional[Dict[str, Any]] = None) -> float:
    """Convert a 0-255 threshold on the enhanced image into noise units (sigma)."""
    return float(threshold) * _membrane_enhancement_settings(params)['snr_full_scale'] / 255.0


def fill_small_holes(mask: np.ndarray, max_hole_area: Optional[int] = None) -> np.ndarray:
    """
    Fill enclosed background regions of a binary mask.

    Membrane stains are brightest at the cell periphery, so a threshold often
    returns a ring or crescent instead of the full cell. Any background region
    that does not touch the image border is enclosed by the cell and is filled.
    Holes larger than max_hole_area are left alone (safety net against filling
    large regions enclosed by debris or bright trap structures).
    """
    m = (mask > 0).astype(np.uint8)
    inv = (1 - m).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n <= 1:
        return (m * 255).astype(np.uint8)
    h, w = m.shape
    out = m.copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if touches_border:
            continue
        if max_hole_area is not None and area > max_hole_area:
            continue
        out[labels == i] = 1
    return (out * 255).astype(np.uint8)


def prepare_membrane_for_threshold(image: np.ndarray, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """
    Single source of truth for the 8-bit image that the membrane threshold is
    applied to. Used by the interactive preview, LineDetection, and
    generate_dual_masks, so the threshold the user confirms is applied to
    exactly the same signal during batch processing.
    """
    if membrane_enhancement_enabled(params):
        return enhance_membrane_image(image, params)

    # Legacy path: percentile stretch -> CLAHE -> Gaussian blur.
    img_p = (params or {}).get('image_processing', {}) or {}
    img_8u = normalize_to_8bit(image)
    gray = img_8u if img_8u.ndim == 2 else cv2.cvtColor(img_8u, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=img_p.get('clahe_clip_limit', 2.0),
        tileGridSize=tuple(img_p.get('clahe_tile_grid_size', (8, 8))),
    )
    enhanced = clahe.apply(gray)
    return cv2.GaussianBlur(enhanced, tuple(img_p.get('gaussian_kernel_size', (5, 5))), 0)


def temporal_median_frame(frames: List[Optional[np.ndarray]], idx: int, window: int = 3) -> np.ndarray:
    """
    Pixel-wise median of the frames centred on idx (window frames, odd; missing
    frames at the ends or None entries are skipped). Returns float32; the
    input frames are never modified.
    """
    half = max(0, int(window) // 2)
    lo, hi = max(0, idx - half), min(len(frames), idx + half + 1)
    stack = [np.asarray(f, dtype=np.float32) for f in frames[lo:hi] if f is not None]
    if not stack:
        return np.asarray(frames[idx], dtype=np.float32)
    if len(stack) == 1:
        return stack[0]
    return np.median(np.stack(stack, axis=0), axis=0).astype(np.float32)


def relative_level_mask(snr: np.ndarray, level: float, wall_margin: float = 0.25) -> np.ndarray:
    """
    Pixels at least `level` x as bright (above background) as the brightest
    signal across the channel around them (255 = keep; all 255 if level <= 0).

    The noise threshold alone cannot tell a bright cell's out-of-focus halo
    from the cell: around a bright body or protrusion the halo is 10-20 % of
    the cell's brightness but still 5-10 noise units above background, so the
    masks came out wider and blobbier than the cell. Comparing each pixel with
    the local maximum puts the mask edge on the cell's own intensity edge.

    The reference is a maximum over a tall, narrow window (5 px along the
    channel x one channel height across it): across the channel, each pixel
    is compared with the protrusion/body centre in its column, which sets the
    width; along the channel only 2 px either side count, so the dim shaft
    next to a bright spot inside the protrusion is not cut away.
    """
    if level <= 0:
        return np.full(np.asarray(snr).shape[:2], 255, np.uint8)
    s = np.clip(np.asarray(snr, dtype=np.float32), 0, None)
    h = s.shape[0]
    kh = max(9, int(round(h * max(1.0 - 2.0 * wall_margin, 0.2)))) | 1
    ref = cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_RECT, (5, kh)))
    return ((s >= level * ref) & (s > 0)).astype(np.uint8) * 255


def threshold_membrane(image: np.ndarray, threshold: int, params: Optional[Dict[str, Any]] = None,
                       seed: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Full-frame binary mask of the membrane channel: threshold the prepared
    image and (with enhancement on) also require membrane_relative_level x the
    local cell signal, then fill enclosed holes. Hole filling is done
    on the full frame, before the ROI is split at the pipette entrance, so a
    membrane ring cut by the entrance line is still closed.

    seed: optional mask of the cell in the previous frame. Dim regions that
    overlap it are kept as well (see the hysteresis step), so a cell that
    fades below the threshold over time is still followed.
    """
    if not membrane_enhancement_enabled(params):
        prepared = prepare_membrane_for_threshold(image, params)
        _, binary = cv2.threshold(prepared, int(threshold), 255, cv2.THRESH_BINARY)
        return binary
    cfg = _membrane_enhancement_settings(params)
    snr = membrane_snr_image(image, params)
    gain = 255.0 / max(cfg['snr_full_scale'], 1e-3)
    prepared = np.clip(snr * gain, 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(prepared, int(threshold), 255, cv2.THRESH_BINARY)
    # keep only pixels that are also a fair fraction of the local cell signal
    # (drops the out-of-focus halo around bright cells; see relative_level_mask)
    rel = relative_level_mask(snr, cfg['relative_level'], cfg['wall_margin'])
    binary = cv2.bitwise_and(binary, rel)
    # Hysteresis: grow into dimmer pixels (>= hysteresis x threshold) that touch
    # the thresholded cell. Rescues dim tips and cells that bleached since the
    # threshold was chosen; adds no object without a seed above the threshold.
    # Grown pixels must reach half the local cell signal, so the edge stops at
    # the cell's half-maximum and bright cells (threshold below it) are unchanged.
    frac = cfg['hysteresis']
    seeds = binary if seed is None else cv2.bitwise_or(binary, (np.asarray(seed) > 0).astype(np.uint8) * 255)
    if 0 < frac < 1 and seeds.any():
        low = max(frac * threshold_to_snr(threshold, params), cfg['hysteresis_min_snr'])
        weak = cv2.bitwise_and(((snr >= low) * 255).astype(np.uint8),
                               relative_level_mask(snr, max(0.5, cfg['relative_level']), cfg['wall_margin']))
        n, labels = cv2.connectedComponents(weak, connectivity=8)
        # a seed needs min_area_threshold pixels above the threshold (smaller
        # blobs are debris anyway), so speckles in a glowing empty channel cannot flood it
        strong = np.bincount(labels[seeds > 0], minlength=n)
        keep = strong >= cfg['hysteresis_min_seed']
        keep[0] = False
        binary = np.where(keep[labels], 255, binary).astype(np.uint8)
    if cfg['fill_holes']:
        max_area = int(cfg['max_hole_frac'] * binary.size) if cfg['max_hole_frac'] > 0 else None
        binary = fill_small_holes(binary, max_area)
    return binary


def generate_dual_masks(image: np.ndarray, pipette_x: int, threshold_prot: int,
                        threshold_body: int, params: Dict[str, Any],
                        seed: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Centrally managed mask generation for Protrusion and Cell Body.
    Prevents circular imports between quantification modules.

    Masks are built from the (enhanced) membrane channel only; the input image
    is never modified, so callers can keep measuring raw intensities.
    """
    h, w = np.asarray(image).shape[:2]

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

    margin = int(h * margin_fraction)
    pip_x = max(0, min(w, int(pipette_x)))

    # 1. Protrusion Mask
    bin_prot = threshold_membrane(image, threshold_prot, params, seed)
    mask_prot = _clean_mask_internal(bin_prot, fill_holes, pip_x)
    if margin > 0:
        mask_prot[:margin, :] = 0
        mask_prot[h-margin:, :] = 0
    mask_prot[:, pip_x:] = 0

    # 2. Body Mask
    bin_body = bin_prot if threshold_body == threshold_prot else threshold_membrane(image, threshold_body, params, seed)
    mask_body = _clean_mask_internal(bin_body, fill_holes, pip_x)
    mask_body[:, :pip_x] = 0
    mask_body = _keep_blob_nearest_to_x(
        mask_body, pip_x,
        min_area=int(img_params.get('min_area_threshold', 100)),
        max_gap=int(img_params.get('max_body_entrance_gap_px', 8)))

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

def _keep_blob_nearest_to_x(binary_mask: np.ndarray, reference_x: int,
                            min_area: int = 0, max_gap: Optional[int] = None) -> np.ndarray:
    """
    Keeps only the blob whose left edge is closest to reference_x.

    With min_area / max_gap (as generate_dual_masks passes them): blobs
    smaller than min_area are ignored, and of the blobs whose left edge is
    within max_gap of reference_x the largest is kept. Without them a speck
    of a few pixels at the entrance won over the cell body (equal distance:
    the topmost blob won), was then dropped as too small, and the body mask
    of that frame came out empty (Exp 2 trap 5: body missing in single frames).
    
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
    
    big = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if max_gap is not None:
        near = [i for i in big if abs(stats[i, cv2.CC_STAT_LEFT] - reference_x) <= max_gap]
        if near:
            best = max(near, key=lambda i: stats[i, cv2.CC_STAT_AREA])
            output = np.zeros_like(binary_mask)
            output[labels == best] = 255
            return output
    candidates = big if big else range(1, num_labels)

    best_label    = -1
    best_distance = float('inf')
    
    for i in candidates:   # label 0 = background is never a candidate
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
        Configurable in config/pipeline/defaults.yaml under actin_parameters → cortex_thickness_px.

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

def pole_profile(image: np.ndarray, regions) -> np.ndarray:
    """
    One row of the pole kymograph: for each (mask, F0) in regions, the
    column's mean inside the mask minus F0, clipped at 0; NaN in columns
    outside every mask, so only the poles are shown.  F0 is subtracted from
    the mean, not from each pixel, so pixel noise does not add a false
    positive offset (the mean of clipped noise is above 0).
    """
    out = np.full(image.shape[1], np.nan)
    for mask, f0 in regions:
        if mask is None or not np.any(mask):
            continue
        prof = np.maximum(calculate_spatial_profile(image, mask) - float(f0), 0)
        cols = np.any(mask > 0, axis=0)
        out[cols] = prof[cols]
    return out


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
# 3b. SHARED SPATIAL-ZONE UTILITIES
#
# These are consumed by both the actin analysis (quantification/actin.py) and the dye uptake analysis (quantification/dye_uptake.py) so
# the two modules use identical geometric definitions for the "tip" region and
# for the four-zone split.  Keeping the logic here is the single source of
# truth; any change to how a zone is defined propagates to every downstream
# quantification module.
# =============================================================================

def build_zone_masks(mask_prot: np.ndarray,
                     mask_body: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Split the protrusion and body into four spatial zones based on their
    x-column extents.

    Protrusion (leftward of the pipette entrance):
        tip  -> left half (deepest in channel, farthest from entrance)
        base -> right half (nearest to entrance)

    Body (rightward of the pipette entrance):
        perinuclear -> near 1/3 of the body (adjacent to entrance)
        distal      -> far  2/3 of the body (away from entrance)

    Empty inputs return zero-filled masks so downstream mean() calls stay
    graceful.
    """
    # --- Protrusion split at midpoint --------------------------------------
    prot_cols = np.where(mask_prot.any(axis=0))[0]
    if prot_cols.size >= 2:
        tip_x_start = int(prot_cols[0])     # deepest column
        prot_x_end  = int(prot_cols[-1])    # column nearest entrance
        midpoint    = (tip_x_start + prot_x_end) // 2

        mask_tip  = mask_prot.copy()
        mask_tip[:, midpoint + 1:] = 0

        mask_base = mask_prot.copy()
        mask_base[:, :midpoint + 1] = 0
    else:
        mask_tip  = np.zeros_like(mask_prot)
        mask_base = np.zeros_like(mask_prot)

    # --- Body split at 1/3 -------------------------------------------------
    body_cols = np.where(mask_body.any(axis=0))[0]
    if body_cols.size >= 2:
        body_x_start = int(body_cols[0])
        body_x_end   = int(body_cols[-1])
        body_extent  = body_x_end - body_x_start
        split_x      = body_x_start + max(1, body_extent // 3)

        mask_perinuclear = mask_body.copy()
        mask_perinuclear[:, split_x + 1:] = 0

        mask_distal = mask_body.copy()
        mask_distal[:, :split_x + 1] = 0
    else:
        mask_perinuclear = np.zeros_like(mask_body)
        mask_distal      = np.zeros_like(mask_body)

    return {
        'tip':         mask_tip,
        'base':        mask_base,
        'perinuclear': mask_perinuclear,
        'distal':      mask_distal,
    }


def build_end_mask(mask: np.ndarray, fraction: float = 0.10, side: str = 'left') -> np.ndarray:
    """
    The end of a mask on one side: whole columns taken from its left-most
    (side='left') or right-most (side='right') column inwards until they hold
    at least `fraction` of the mask's pixels (0.10 = 10%).  Sized by area, not
    by a fixed depth, so it grows with the region and holds enough pixels for
    a steady mean even where the region tapers.  Empty mask -> empty result.
    """
    col_counts = np.count_nonzero(mask, axis=0)
    cols = np.nonzero(col_counts)[0]
    out = np.zeros_like(mask)
    if cols.size == 0:
        return out
    need = max(1.0, float(fraction) * float(col_counts.sum()))
    if side == 'left':
        first = int(cols[0])
        last = first + int(np.searchsorted(np.cumsum(col_counts[first:]), need - 1e-9))
        out[:, first:last + 1] = mask[:, first:last + 1]
    else:
        end = int(cols[-1])
        k = int(np.searchsorted(np.cumsum(col_counts[end::-1]), need - 1e-9))
        out[:, end - k:end + 1] = mask[:, end - k:end + 1]
    return out


def build_tip_mask(mask_prot: np.ndarray, fraction: float = 0.10) -> np.ndarray:
    """
    The tip of the protrusion: its deepest `fraction` of pixels (the end
    farthest into the channel, left).  One pole of the cell along the field,
    where the membrane voltage of the pulse is highest.  Moves with the tip.
    """
    return build_end_mask(mask_prot, fraction, side='left')


def build_pole_mask(mask_body: np.ndarray, fraction: float = 0.10) -> np.ndarray:
    """
    The outer pole of the cell body: its right-most `fraction` of pixels (the
    end farthest from the channel entrance).  The other pole of the cell along
    the field, opposite the protrusion tip.
    """
    return build_end_mask(mask_body, fraction, side='right')


def onset_noise(values: np.ndarray) -> float:
    """
    Frame-to-frame noise (SD) of a region's mean intensity, from the
    differences between consecutive frames: 1.4826 x median |difference| / sqrt(2).
    Robust to a single bad frame and to slow drift (focus, bleaching), so it
    can use every frame before the pulse, not only the few baseline frames.
    NaN frames are left out.  0 if fewer than 3 usable frames.
    """
    v = np.asarray(values, dtype=float)
    d = np.diff(v)
    d = d[np.isfinite(d)]
    if d.size < 2:
        return 0.0
    return float(1.4826 * np.median(np.abs(d)) / np.sqrt(2.0))


def detect_uptake_onset(delta: np.ndarray, start: int, threshold: float,
                        n_consecutive: int = 2) -> Optional[int]:
    """
    First index >= start where delta (rise above baseline) exceeds threshold
    for n_consecutive frames in a row; None if it never does.  NaN frames
    (no mask) break a run.
    """
    delta = np.asarray(delta, dtype=float)
    n = max(1, int(n_consecutive))
    run = 0
    for i in range(max(0, int(start)), delta.size):
        if np.isfinite(delta[i]) and delta[i] > threshold:
            run += 1
            if run == n:
                return i - n + 1
        else:
            run = 0
    return None


def kymograph_noise(matrices) -> float:
    """
    Frame-to-frame noise (SD) of kymograph values, from the differences between
    consecutive frames (robust: median absolute difference).  Uptake changes
    slowly, so these differences are mostly noise.  Padding (0) and NaN are
    left out.  0 if it cannot be estimated.
    """
    diffs = []
    for m in matrices:
        m = np.asarray(m, dtype=float)
        if m.ndim != 2 or m.shape[0] < 2:
            continue
        a, b = m[1:], m[:-1]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        diffs.append(np.abs(a[ok] - b[ok]))
    d = np.concatenate(diffs) if diffs else np.array([])
    if d.size == 0:
        return 0.0
    return float(1.4826 * np.median(d) / np.sqrt(2.0))


def uptake_level_edges(vmax: float, n_levels: int = 7,
                       levels: Optional[List[float]] = None,
                       floor: float = 0.0) -> np.ndarray:
    """
    Category edges of the dye kymograph colour scale (a.u.), ascending.

    Default: each step doubles, counting down from vmax (vmax/2^n_levels,
    ..., vmax/2, vmax), so a rise 100x smaller than the brightest cell still
    gets a colour of its own.  Steps below floor (the noise, see
    kymograph_noise) are dropped so the background stays black.  levels (a
    fixed list from the config) replaces all this, e.g. to compare
    experiments on the same scale.  Values below the first edge are 'no
    detectable uptake' (black), values above the last are drawn in the top
    colour.
    """
    if levels:
        edges = np.unique(np.asarray([float(v) for v in levels if float(v) > 0]))
        if edges.size:
            return edges
    vmax = float(vmax) if vmax and np.isfinite(vmax) and vmax > 0 else 1.0
    n = max(1, int(n_levels))
    edges = vmax / 2.0 ** np.arange(n, -1, -1)
    if floor and np.isfinite(floor) and floor > 0:
        above = edges[edges >= float(floor)]
        edges = above if above.size >= 2 else edges[-2:]
    return edges


def uptake_level_cmap(edges: np.ndarray):
    """(cmap, norm) for uptake_level_edges: black below the first edge, then one colour per step."""
    edges = np.asarray(edges, dtype=float)
    if edges.size == 1:
        edges = np.array([edges[0], 2.0 * edges[0]])
    # intervals [0, e0) black, [e0, e1), ..., [e_n-1, e_n); values above e_n are clipped
    # into the top interval
    bounds = np.concatenate([[0.0], edges])
    ramp = get_mfa_continuous_cmap()(np.linspace(0.3, 1.0, edges.size - 1))
    colors = [(0.0, 0.0, 0.0, 1.0)] + [tuple(c) for c in ramp]
    cmap = mpl.colors.ListedColormap(colors, name="mfa_uptake_levels")
    norm = mpl.colors.BoundaryNorm(bounds, ncolors=len(colors), clip=True)
    return cmap, norm


def format_level(v: float) -> str:
    """Short label for a colour-scale edge: 2 significant digits."""
    if v >= 100:
        return f"{float(f'{v:.2g}'):.0f}"
    return f"{v:.2g}"


# =============================================================================
# 3c. PULSE-FRAME INDEX HELPERS
#
# The imaging software counts frames starting at either 0 (files t0000, t0001,
# ...) or 1 (files t0001, t0002, ...).  The config field `pulse_frame` refers
# to the filename suffix of the pulsed frame -- e.g. pulse_frame: 10 means
# file t0010 -- but the analysis pipeline needs a 0-based position within the
# sorted file list.  The offset between "filename suffix" and "list position"
# equals the first file's numeric suffix, so we detect it once and reuse.
# =============================================================================

import re as _re  # local alias to avoid re-importing at module top


def extract_frame_number_from_filename(filename) -> Optional[int]:
    """
    Parse the numeric suffix from a frame filename.

    Recognizes '_t123' (preferred) and, as a fallback, trailing digits before
    the '.tif' / '.tiff' extension.  Returns None if no number can be parsed.
    """
    name = str(filename)
    # Preferred pattern: '_t' followed by digits
    m = _re.search(r'_t(\d+)', name)
    if m:
        return int(m.group(1))
    # Fallback: trailing digits before .tif / .tiff
    m = _re.search(r'(\d+)\.(tif|tiff)$', name, _re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def get_first_frame_number(file_list) -> int:
    """
    Return the numeric suffix of the first file in a sorted file list.
    Defaults to 1 (the historical assumption in this codebase) if the number
    can't be parsed, since t0001-start is the more common Zeiss convention.
    """
    if not file_list:
        return 1
    # CZI frames carry their (1-based) frame number directly.
    if hasattr(file_list[0], 'frame_number'):
        return int(file_list[0].frame_number)
    n = extract_frame_number_from_filename(file_list[0])
    return n if n is not None else 1


def pulse_frame_to_index(config_pulse_frame, first_frame_number: int = 1) -> int:
    """
    Convert the config's `pulse_frame` (which matches the filename suffix
    of the pulsed frame) into a 0-based array position within the sorted
    file list.

    Example:
        Files start at t0000: first_frame_number = 0
            pulse_frame = 10 -> file t0010 -> position 10
        Files start at t0001: first_frame_number = 1
            pulse_frame = 10 -> file t0010 -> position 9

    General rule: position = pulse_frame - first_frame_number.
    Clamped to >= 0 for safety.
    """
    if config_pulse_frame is None:
        return 0
    return max(0, int(config_pulse_frame) - int(first_frame_number))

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
    
def add_text_overlay(img: np.ndarray, text_lines: List[str], bottom_margin: int = 30,
                     max_width: Optional[int] = None, max_scale: float = 0.8) -> None:
    """
    Adds multiple lines of text to an image's bottom-left corner.
    Includes a semi-transparent background box to ensure readability.

    max_width: keep the box within the leftmost max_width pixels (e.g. one
    panel of a window with several panels); the font shrinks until the
    longest line fits, down to a readable minimum. max_scale: largest font.
    """
    if not text_lines: return
    
    h, w = img.shape[:2]
    avail = min(w, max_width) if max_width else w
    padding = 12

    # Largest font (<= max_scale) whose longest line fits the available width
    font_scale, font_thickness = max_scale, 2
    while True:
        widest = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0][0]
                     for t in text_lines)
        if widest + 2 * padding <= avail or font_scale <= 0.4:
            break
        font_scale = round(font_scale - 0.05, 2)
    if font_scale < 0.6:
        font_thickness = 1
    line_height = int(round(44 * font_scale))

    # Calculate Box Dimensions
    num_lines = len(text_lines)
    text_block_height = num_lines * line_height
    box_width = min(widest + 2 * padding, avail)
    
    # Box Coordinates
    y_start = max(0, h - bottom_margin - text_block_height - padding)
    y_end = h - bottom_margin + padding
    
    # Draw Semi-Transparent Background Box
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y_start), (box_width, y_end), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    # Draw Lines
    # We iterate forward to draw Top-to-Bottom within the calculated box
    current_y = y_start + line_height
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