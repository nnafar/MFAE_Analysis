# -*- coding: utf-8 -*-
"""
Pydantic models for configuration file validation.

ROLE IN PIPELINE:
This module enforces strict type checking on the config files.
It ensures that the pipeline never starts with invalid parameters.
"""
import os
import math
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Union, Optional, Any

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError
from pydantic import ConfigDict
from pydantic import field_validator, model_validator

logger = logging.getLogger(__name__)

# =============================================================================
# HELPER FUNCTIONS FOR AUTOMATIC f* CALCULATION  
# =============================================================================

def calculate_recommended_fstar(width_um: float, height_um: float) -> Tuple[float, float, float]:
    """
    Calculates the exact f* (Son factor) using Equation 20 from Son (2007).
    
    The Son factor corrects for the additional hydraulic resistance in rectangular
    channels compared to circular ones.
    
    Formula:
        f*(x) = [ (1 + 1/x)^2 * (1 - (192 / pi^5 * x) * SUM) ]^-1
        where x is the aspect ratio (H/W, always <= 1.0).
        
    Args:
        width_um: Channel width in micrometers
        height_um: Channel height in micrometers
        
    Returns:
        Tuple of (calculated_fstar, min_valid, max_valid)
        
    References:
        - Y. Son, Polymer 48 (2007) 632-637, Eq. 20 and Table 1.
    """
    # 1. Determine aspect ratio 'x' as defined by Son (H/W where H <= W)
    #    Range is 0.0 (Infinite Slit) to 1.0 (Square)
    dim_min = min(width_um, height_um)
    dim_max = max(width_um, height_um)
    x = dim_min / dim_max  
    
    # 2. Compute the infinite sum term (converges very rapidly due to 1/i^5)
    #    Son Eq 20: Sum_{i=1,3,5...} [ tanh(pi*i*x/2) / i^5 ]
    sum_term = 0.0
    # 11 terms (up to i=21) provides precision far beyond float capabilities
    for n in range(1, 22, 2):  
        term = math.tanh((math.pi * n * x) / 2) / (n ** 5)
        sum_term += term
        
    # 3. Calculate f*
    #    Son Eq 20: f* = [ (1 + 1/x)^2 * (1 - (192 / pi^5 * x) * SUM) ]^-1
    pi_5 = math.pi ** 5
    bracket_1 = (1 + 1.0/x) ** 2
    bracket_2 = 1 - (192 / (pi_5 * x)) * sum_term
    
    fstar = 1.0 / (bracket_1 * bracket_2)
    
    # Define a generic validity range for warnings (e.g. +/- 5%)
    min_val = fstar * 0.95
    max_val = fstar * 1.05
    
    logger.debug(
        f"Son Factor Calculation: H/W={x:.3f} (x) -> f*={fstar:.4f}"
    )
    
    return fstar, min_val, max_val


# =============================================================================
# STRICT BASE MODEL
# =============================================================================
# Pydantic's default is extra='ignore': an unknown key in config.yaml is
# silently thrown away and the code falls back to its hard-coded default.
# That hid real problems (e.g. `enable_length_veto: False` had no effect).
# Every section therefore forbids unknown keys, so a typo or a setting the
# schema doesn't know about fails loudly at start-up.
#
# Keys that existing config files still carry but that the pipeline does not
# implement (or that were renamed) are listed in _IGNORED_KEYS. They are
# removed with a warning instead of failing validation, so old configs keep
# working while the user is told the setting does nothing.

class _StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')

    # section model name -> {key: reason it is ignored}
    _IGNORED_KEYS: ClassVar[Dict[str, str]] = {}

    @model_validator(mode='before')
    @classmethod
    def _drop_ignored_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not cls._IGNORED_KEYS:
            return data
        data = dict(data)
        for key, reason in cls._IGNORED_KEYS.items():
            if key in data:
                data.pop(key)
                logger.warning(f"Config key '{key}' is ignored: {reason}")
        return data


_NOT_IMPLEMENTED = "this check is not implemented in the pipeline; the setting has no effect."


# =============================================================================
# 1. USER-FACING SETTINGS
# =============================================================================

class PathsConfig(_StrictModel):
    """Configuration for input/output paths."""
    # 'tiff': a folder of exported .tif files (channels told apart by file name).
    # 'czi':  a Zeiss .czi file, or a folder holding exactly one (channels by number).
    image_format: Literal['tiff', 'czi'] = 'tiff'
    data_folder: Path
    experiment_id: str = Field(..., min_length=1)

    @field_validator('data_folder')
    @classmethod
    def folder_must_exist(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Data folder does not exist: {v}")
        return v

    @model_validator(mode='after')
    def data_matches_format(self) -> 'PathsConfig':
        folder = self.data_folder
        if self.image_format == 'tiff' and not folder.is_dir():
            raise ValueError(
                f"image_format is 'tiff', so data_folder must be a folder of .tif files, "
                f"not a file: {folder}")
        if self.image_format == 'czi' and folder.is_file() and folder.suffix.lower() != '.czi':
            raise ValueError(f"image_format is 'czi' but data_folder is not a .czi file: {folder}")
        return self

class ExperimentConfig(_StrictModel):
    """Core experimental parameters."""
    scale_factor: float = Field(gt=0.0, lt=10.0, description="μm/pixel")
    constant_pressure: float = Field(gt=0.0, lt=50000.0, description="Applied pressure in Pa")
    frame_interval: float = Field(gt=0.0, lt=10.0, description="Time between frames in seconds")
    max_traps: int = Field(gt=0, lt=100)

class ModelConfig(_StrictModel):
    """Parameters for viscoelastic model fitting."""
    perform_fitting: bool = True
    # -------------------------
    channel_width_um: float = Field(gt=0.0, lt=100.0)
    channel_height_um: float = Field(gt=0.0, lt=100.0)
    channel_length_um: float = Field(gt=0.0, lt=1000.0, description="Length of the narrow pipette channel")
    
    fluid_viscosity_pa_s: float = Field(default=0.001, gt=0.0, lt=1.0, description="Fluid viscosity (Pa.s)")
    
    fstar: Optional[Union[float, str]] = Field(
        default="auto",
        description="Son's shape factor (0.1-1.0) or 'auto' for automatic calculation based on aspect ratio"
    )
    
    @field_validator('fstar', mode='before')
    @classmethod
    def validate_and_set_fstar(cls, v, info):
        """
        Validate fstar and auto-calculate if set to 'auto'.
        Also warns if manual fstar is outside recommended range.
        """
        values = info.data
        # Get channel dimensions
        width = values.get('channel_width_um')
        height = values.get('channel_height_um')
        
        if width is None or height is None:
            # Can't calculate without dimensions
            if v == "auto" or v is None:
                raise ValueError("Cannot auto-calculate fstar: channel dimensions not provided")
            return v
        
        # Calculate recommended fstar using Son's equation
        recommended, min_rec, max_rec = calculate_recommended_fstar(width, height)
        aspect_ratio = max(width, height) / min(width, height)
        
        # Handle 'auto' mode
        if v == "auto" or v is None:
            logger.info(
                f"Auto-calculated f* (Son Factor) for aspect ratio {aspect_ratio:.2f}:1 → {recommended:.4f}"
            )
            return recommended
        
        # Manual fstar provided - validate it
        if not isinstance(v, (int, float)):
            raise ValueError(f"fstar must be a number or 'auto', got: {v}")
        
        fstar_float = float(v)
        
        # Check hard limits
        if not (0.1 <= fstar_float <= 1.0):
            raise ValueError(f"fstar must be between 0.1 and 1.0, got: {fstar_float}")
        
        # Check against recommended range and warn if outside
        if fstar_float < min_rec or fstar_float > max_rec:
            logger.warning(
                f"\n{'='*70}\n"
                f"Son factor (f*) WARNING:\n"
                f"  Your f* = {fstar_float:.2f} is outside the calculated range\n"
                f"  for aspect ratio {aspect_ratio:.2f}:1 based on Son (2007).\n"
                f"  \n"
                f"  Calculated (Eq. 20): f* = {recommended:.4f}\n"
                f"  \n"
                f"  Options:\n"
                f"  1. Use 'fstar: auto' to auto-calculate (recommended)\n"
                f"  2. Keep your value if based on specific calibration\n"
                f"{'='*70}\n"
            )
        
        return fstar_float
    
    @field_validator('channel_height_um')
    @classmethod
    def validate_aspect_ratio(cls, v: float, info) -> float:
        """Check if channel aspect ratio is within reasonable bounds."""
        values = info.data
        if 'channel_width_um' in values:
            width = values['channel_width_um']
            aspect_ratio = max(width, v) / min(width, v)
            if aspect_ratio > 10:
                logger.warning(
                    f"Unusual channel aspect ratio detected: {aspect_ratio:.1f}:1 "
                    f"(Width={width:.1f}µm, Height={v:.1f}µm). "
                    f"Verify your channel dimensions are correct."
                )
        return v

class RuptureDetectionConfig(_StrictModel):
    """Parameters for detecting membrane rupture and filtering data."""
    enable: bool = True
    intensity_threshold_std: float = 3.0
    rupture_offset_from_tip_px: int = 10
    rupture_window_width_px: int = 15
    
    entry_protrusion_threshold_um: float = Field(default=0.5, ge=0.0, description="Length (um) to mark cell entry")
    entry_max_prot_fraction: float = Field(default=0.9, gt=0.0, le=1.0, description="Protrusion above channel_length_um * this fraction is treated as clamped/invalid (debris filter)")
    entry_body_area_min_um2: float = Field(default=10.0, ge=0.0, description="Noise-floor body area (um2); only rejects image artefacts, not small cells")
    entry_confirmed_frames: int = Field(default=3, ge=1, description="Consecutive frames all entry conditions must hold before entry is confirmed; blocks transient contacts")
    exit_protrusion_threshold_um: float = Field(default=0.5, ge=0.0, description="Length drop (um) to mark cell exit")
    exit_drop_ratio: float = Field(default=0.2, ge=0.0, le=1.0, description="Fractional drop to mark cell exit")
    exit_sustained_frames: int = Field(default=3, ge=1, description="Consecutive frames the length must remain dropped to trigger exit")
    cell_change_drop_ratio: float = Field(default=0.5, ge=0.0, lt=1.0, description="A new cell: length falls below this fraction of its recent level (median of the 5 frames before) for exit_sustained_frames frames (0 = off)")
    exit_at_roi_edge_frames: int = Field(default=3, ge=0, description="Stop tracking when the protrusion tip stays at the left ROI edge for this many consecutive frames (0 = off)")
    exit_body_gone_frames: int = Field(default=5, ge=0, description="The cell left the trap: no body mask for this many consecutive frames (0 = off). Also decides whether a cell whose tip left the box was still in the trap at the pulse")
    spike_filter_window: int = Field(default=7, ge=0, le=31, description="Length spikes: each frame is compared with the median of this many frames centred on it (0 = off); runs of up to window//2 frames count as spikes, longer changes are kept")
    spike_filter_min_jump_um: float = Field(default=2.0, ge=0.0, description="A frame is a spike only if it is at least this far [um] from the local median (and spike_filter_n_mad x the local spread)")
    spike_filter_n_mad: float = Field(default=3.0, ge=0.0, description="Spike threshold in robust standard deviations (1.4826 x MAD) of the window")
    roi_edge_margin_px: float = Field(default=3.0, ge=0.0, le=20.0, description="Tip within this many pixels of the left ROI edge counts as 'at the edge'")

    doa_retention_ratio: float = Field(default=0.80, ge=0.0, le=10.0, description="Signal stays above 80% of empty trap")
    doa_solidity_threshold: float = Field(default=0.85, ge=0.0, le=1.0, description="Mask is fragmented")

    max_baseline_sigma: float = Field(default=1.0, gt=0.0, description="Cap on baseline variance to prevent blinding")
    min_cusum_baseline_frames: int = Field(default=5, ge=3, description="Min frames required to calculate CUSUM baseline")
    min_intensity_noise_floor: float = Field(default=0.2, gt=0.0, description="Minimum sigma to prevent CUSUM division by zero")
    min_drift_tolerance: float = Field(default=0.2, gt=0.0, description="Minimum drift K (intensity units)")
    min_cusum_threshold: float = Field(default=2.0, gt=0.0, description="Minimum threshold H (intensity units)")

    exclude_early_fraction: float = Field(ge=0.0, lt=0.2)
    
    enable_outlier_rejection: bool = True
    outlier_rejection_window: int = Field(gt=3, lt=51)
    outlier_rejection_std_dev: float = Field(gt=0.0, lt=10.0)
    enable_smoothing: bool = Field(default=True, description="Apply rolling median smoothing to raw length data")
    
    cusum_settling_buffer: int = Field(default=3, ge=0, description="Frames to skip after entry before monitoring rupture")
    cusum_baseline_lag: int = Field(default=0, ge=0, description="Frames to gap between baseline and test window")
    cusum_baseline_len: int = Field(default=5, ge=3, description="Number of frames to establish baseline noise")
    cusum_sensitivity_sigma: float = Field(default=0.7413, gt=0.0, description="Multiplier for IQR to determine noise sigma")
    
    cusum_drift_tolerance_factor: float = Field(default=0.5, gt=0.0, le=2.0, description="Drift tolerance as multiple of sigma (k parameter)")
    cusum_threshold_factor: float = Field(default=10.0, gt=1.0, le=50.0, description="Detection threshold as multiple of sigma (h parameter)")
    
    enable_spike_check: bool = Field(default=True)
    spike_sigma_threshold: float = Field(default=6.0, gt=0.0)
    enable_step_check: bool = Field(default=True)
    step_sigma_threshold: float = Field(default=6.0, gt=0.0)
    
    sudden_jump_threshold: float = Field(default=1.0, gt=0.0, description="Intensity difference to trigger acute rupture")
    
    # Pulse context detection
    pulse_context_pre_window: int = Field(default=5, ge=1)
    pulse_context_post_window: int = Field(default=5, ge=1)
    pulse_context_peak_window: int = Field(default=2, ge=1)
    pulse_context_fold_threshold: float = Field(default=1.3, gt=1.0)
    pulse_context_abs_threshold: float = Field(default=0.5, gt=0.0)
    
    # Exit guards
    pulse_exit_blanking_frames: int = Field(default=5, ge=0)
    
    # Anchored drift check
    anchored_baseline_frames: int = Field(
        default=5, ge=2,
        description="Fixed early frames used as baseline for anchored drift detector"
    )
    anchored_fold_threshold: float = Field(
        default=1.5, gt=1.0,
        description="Later window must be this multiple of anchored baseline to flag rupture"
    )
    anchored_abs_threshold: float = Field(
        default=1.0, gt=0.0,
        description="Minimum absolute intensity rise required alongside fold threshold"
    )
    anchored_scan_window: int = Field(
        default=5, ge=2,
        description="Size of sliding window used by anchored drift detector"
    )

    # Length-drop veto (read by LineDetectionMFA._generate_comprehensive_results)
    enable_length_veto: bool = Field(
        default=True,
        description="Remove rupture candidates whose protrusion length does not drop afterwards"
    )
    length_veto_window: int = Field(
        default=10, ge=1,
        description="Frames each side of a candidate averaged for the length-drop veto"
    )
    rupture_length_drop_ratio: float = Field(
        default=0.90, gt=0.0, le=1.0,
        description="post/pre length ratio below which a candidate counts as a real rupture"
    )
    veto_bypass_fold_threshold: float = Field(
        default=2.0, ge=1.0,
        description="Local haze fold rise that bypasses the length veto"
    )
    veto_bypass_abs_threshold: float = Field(
        default=5.0, ge=0.0,
        description="Local absolute haze rise that bypasses the length veto (with the fold threshold)"
    )
    veto_global_bypass_fold_threshold: float = Field(
        default=1.7, ge=1.0,
        description="Haze fold rise vs. early-entry baseline that bypasses the length veto"
    )
    veto_global_bypass_abs_threshold: float = Field(
        default=3.0, ge=0.0,
        description="Absolute haze rise vs. early-entry baseline that bypasses the length veto"
    )

    _IGNORED_KEYS: ClassVar[Dict[str, str]] = {
        'doa_elevated_entry_factor':    "DOA Pattern A (haze collapse) " + _NOT_IMPLEMENTED,
        'doa_haze_collapse_ratio':      "DOA Pattern A (haze collapse) " + _NOT_IMPLEMENTED,
        'doa_elevated_baseline_factor': "DOA pre-contaminated-channel " + _NOT_IMPLEMENTED,
        'doa_channel_drop_ratio':       "DOA pre-contaminated-channel " + _NOT_IMPLEMENTED,
        'doa_min_acute_delay_frames':   "DOA arbitration guard " + _NOT_IMPLEMENTED,
        'absolute_intensity_threshold': "absolute-intensity safety net " + _NOT_IMPLEMENTED,
    }

    @field_validator('outlier_rejection_window')
    @classmethod
    def window_must_be_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError(f"Outlier rejection window size must be odd, got {v}")
        return v

class GuvSettings(_StrictModel):
    """Settings that apply specifically to GUV (Giant Unilamellar Vesicle) experiments.

    Set enable=True to activate GUV mode. Segmentation uses edge-gradient
    (Canny) detection rather than intensity thresholding, which produces
    consistent masks across frames even when absolute pixel intensity drifts.
    """
    enable: bool = Field(default=False, description="Master switch for GUV mode.")

    selection_frame_index: int = Field(
        default=2,
        ge=0,
        description=(
            "Frame shown during the interactive threshold-selection GUI step. "
            "Use an early frame (e.g. 2) where the membrane is still intact "
            "and spherical."
        )
    )

    canny_sigma: float = Field(
        default=0.4,
        ge=0.05,
        le=1.0,
        description=(
            "Width of the auto-Canny band around the per-frame median intensity. "
            "low = (1 - sigma) * median, high = (1 + sigma) * median. "
            "Increase (0.5-0.6) for dim membranes; decrease (0.2-0.3) to suppress debris edges."
        )
    )

class WorkflowConfig(_StrictModel):
    """Settings that control the pipeline's execution flow."""
    verify_traps_interactively: bool = True
    create_kymographs: bool = True
    save_tracking_movies: bool = Field(default=True, description="Write Trap_XX_tracking.avi per trap (1_Protrusion_and_Shape/Movies)")
    tracking_movie_fps: int = Field(default=10, ge=1, le=60)
    tracking_movie_width_px: int = Field(default=900, ge=200, le=4000)
    export_trap_images: bool = Field(
        default=False,
        description="Developer export: write each trap's frames (rotated, cropped, original bit depth) "
                    "and its setup to Run_Info/Trap_images/Trap_XX_images.npz (see mfae/files/trap_export.py)")
    export_trap_images_traps: List[int] = Field(
        default_factory=list,
        description="Traps to export (numbers as in the movies); empty = every analysed trap")
    window_scale_factor: float = Field(default=1.0, gt=0.0, le=5.0, description="Scaling factor for interactive window size on high-DPI screens")
    max_cache_size: int = Field(gt=10, lt=500)
    trap_spacing_factor: float = Field(gt=1.0, lt=3.0)
    debug_mode: bool = False

    interactive_window_width: int = 1000
    interactive_window_height: int = 800
    default_roi_width_um: float = 60.0
    default_roi_height_um: float = 25.0

    n_workers: int = Field(ge=1, le=(os.cpu_count() or 1))
    selection_frame_fraction: float = Field(ge=0.0, le=1.0)
    

# =============================================================================
# 2. DEVELOPER-LEVEL ALGORITHM & PLOTTING SETTINGS
# =============================================================================

class ImageProcessingConstants(_StrictModel):
    """Advanced settings for image processing algorithms."""
    wall_clip_margin: float = Field(default=0.40, ge=0.0, lt=0.5)
    clahe_clip_limit: float = Field(default=2.0, ge=1.0, le=5.0)
    clahe_tile_grid_size: Tuple[int, int] = Field(default=(8, 8))
    gaussian_kernel_size: Tuple[int, int] = Field(default=(3, 3))
    min_area_threshold: int = Field(default=100, ge=1, description="Minimum blob area to track [pixels²]")
    small_object_threshold: int = Field(default=50, ge=1, description="Remove objects smaller than this [pixels²]")
    max_body_entrance_gap_px: int = Field(
        default=8,
        ge=1,
        le=30,
        description=(
            "Maximum left-edge gap (pixels) between a body blob and the pipette entrance "
            "for the blob to be considered the trapped cell. "
            "The trapped cell is always pressed flush against the entrance by aspiration "
            "pressure, so its left edge sits within a few pixels of pipette_x. "
            "A passing cell is separated by at least one full cell diameter. "
            "8 px (~2.5 µm at 20×, ~5 µm at 10×) works at any objective without tuning."
        )
    )
    membrane_enhancement: bool = Field(
        default=True,
        description=(
            "Build the membrane masks from a background-referenced SNR image "
            "((smoothed - background) / noise, re-estimated every frame) instead of "
            "the per-frame percentile stretch + CLAHE. Thresholds then mean the same "
            "number of noise units above background in every frame. Affects masks "
            "only; actin/dye intensities are always measured on raw pixels."
        )
    )
    membrane_denoise_sigma: float = Field(
        default=1.0, ge=0.0, le=5.0,
        description="Gaussian sigma [px] across the channel (y) applied before the SNR transform (0 = off)."
    )
    membrane_denoise_sigma_along: float = Field(
        default=1.0, ge=0.0, le=10.0,
        description=(
            "Gaussian sigma [px] along the channel axis (x). Larger values raise the SNR "
            "of faint, elongated protrusions without blurring their upper/lower edges. "
            "Normally chosen per trap during setup (auto from brightness, F key); this "
            "default only applies when no per-trap value exists."
        )
    )
    membrane_temporal_window: int = Field(
        default=3, ge=1, le=9,
        description=(
            "Masks are built from the pixel-wise median of this many consecutive membrane "
            "frames (centred on the current one; 1 = off). Removes frame-to-frame noise at the "
            "threshold (tip jitter, faint protrusions flickering in and out) and single-frame "
            "transients. Intensities are always read from the raw frame."
        )
    )
    membrane_snr_full_scale: float = Field(
        default=40.0, gt=0.0, le=200.0,
        description=(
            "SNR mapped to 255 on the enhanced image. A threshold T corresponds to "
            "T * membrane_snr_full_scale / 255 noise units above background."
        )
    )
    max_tip_refinement_px: float = Field(
        default=15.0, ge=0.0, le=30.0,
        description="Tip refinement (level crossing along the centre line) is used only if it lies at most this far beyond the mask edge [px]; otherwise the mask edge is used."
    )
    tip_tracking: Literal['kymograph', 'mask'] = Field(
        default='mask',
        description=(
            "'kymograph': the tip is tracked on the membrane profile along the channel centre "
            "line through time (the kymograph), linking frames so a wrong edge in single frames or "
            "short runs can't pull it away; robust for faint, flickering cells. 'mask': each frame's "
            "tip from its own protrusion mask (the earlier method). Areas and shape always come "
            "from the masks."
        )
    )
    tip_jump_cost: float = Field(
        default=3.0, ge=0.0, le=20.0,
        description="Kymograph tracking: penalty per pixel of tip movement between frames (up to 10 px), in noise units of edge strength. Higher = steadier, slower to follow faint fast changes; bright edges are followed regardless."
    )
    tip_level_fraction: float = Field(
        default=0.25, gt=0.0, lt=1.0,
        description=(
            "The tip is placed where the centre-line profile drops to background + this fraction "
            "of (protrusion - background). Lower values follow dimmer tips but are noisier."
        )
    )
    protrusion_leak_fraction: float = Field(
        default=0.4, ge=0.0, lt=1.0,
        description=(
            "When the protrusion mask runs on to the left edge of the box, cut it at the first "
            "stretch of 3+ columns whose signal stays below this fraction of the protrusion's own "
            "level (0 = off). Stops single frames from reading the full box length."
        )
    )
    membrane_fill_holes: bool = Field(
        default=True,
        description="Fill background regions fully enclosed by the thresholded membrane (ring-shaped stains)."
    )
    membrane_max_hole_fraction: float = Field(
        default=0.25, ge=0.0, le=1.0,
        description="Holes larger than this fraction of the ROI are not filled (0 = no limit)."
    )
    body_temporal_check: bool = Field(
        default=True,
        description=(
            "Compare each frame's body mask with the body in the frames around it; a frame "
            "more than 1.3x as large (medium near the threshold or a passing cell joined to "
            "the body) keeps only the part within 3 px of that body."
        )
    )
    membrane_relative_level: float = Field(
        default=0.3, ge=0.0, lt=1.0,
        description=(
            "Mask pixels must also reach this fraction of the brightest signal across the channel "
            "around them (above background). Removes the out-of-focus halo around bright cells "
            "so masks follow the cell outline (0 = off)."
        )
    )
    membrane_hysteresis: float = Field(
        default=0.35, ge=0.0, lt=1.0,
        description=(
            "Masks also grow from the thresholded cell (and the previous frame's cell) into "
            "touching pixels down to this fraction of the threshold, as long as they reach half "
            "the local cell signal. Keeps dim tips and cells that fade over time (0 = off)."
        )
    )
    membrane_hysteresis_min_snr: float = Field(
        default=4.0, ge=0.0,
        description="Pixels added by membrane_hysteresis must be at least this many noise units above background."
    )
    threshold_preview_clahe: bool = Field(
        default=True,
        description=(
            "Apply CLAHE to the threshold-selection histogram preview. "
            "When True, the histogram shown during manual threshold adjustment "
            "matches the CLAHE-enhanced image that _segment_mask actually processes, "
            "so the threshold you pick is calibrated against the correct signal. "
            "Set to False only for diagnostic comparison of raw vs enhanced histograms."
        )
    )

    _IGNORED_KEYS: ClassVar[Dict[str, str]] = {
        'max_body_centroid_dist_px': (
            "obsolete name. Passing-cell rejection now uses "
            "max_body_entrance_gap_px (left-edge gap, default 8 px), which "
            "measures something different, so the old value is not carried over."
        ),
    }

    @field_validator('clahe_tile_grid_size')
    @classmethod
    def grid_size_valid(cls, v) -> tuple:
        if not (2 <= v[0] <= 16 and 2 <= v[1] <= 16):
            raise ValueError(f"Grid size components must be between 2 and 16, got {v}")
        return v

class KymographConstants(_StrictModel):
    """Advanced settings for kymograph generation."""
    default_kymograph_width_px: int = Field(default=100)
    default_line_width_px: int = Field(default=10)

class PlottingConstants(_StrictModel):
    """Default settings for generating Matplotlib figures."""
    default_dpi: int = Field(default=300, gt=70)
    figure_size_large: Tuple[float, float] = Field(default=(18.0, 12.0))
    figure_size_medium: Tuple[float, float] = Field(default=(10.0, 7.0))
    save_individual_trap_plots: bool = Field(
        default=False,
        description=(
            "Also save one PDF per trap for each plot type. By default only the "
            "multipanel figures (all traps on one page per plot type) are saved."
        ),
    )
    multipanel_columns: int = Field(
        default=4, ge=1, le=8,
        description="Number of trap panels per row in the multipanel figures.",
    )

class FittingParameters(_StrictModel):
    """Advanced settings for the optimization."""
    use_global_optimization: bool = Field(default=False)
    
    jeffreys_maxfev: int = Field(default=50000)
    empirical_maxfev: int = Field(default=5000)
    default_initial_guess: Tuple[float, float, float] = Field(default=(3000.0, 5000.0, 15000.0))
    
    fitting_bounds: Dict[str, Tuple[float, float]] = Field(default={
        "E": (100.0, 100000.0),
        "eta1": (100.0, 500000.0),
        "eta2": (500.0, 1000000.0)
    })
    
    clipping_bounds_guess: Dict[str, Tuple[float, float]] = Field(default={
        "E": (500.0, 25000.0),
        "eta1": (1000.0, 50000.0),
        "eta2": (5000.0, 100000.0)
    })

class ValidationParameters(_StrictModel):
    """Physical plausibility ranges for validating fitted results."""
    plausible_ranges: Dict[str, Tuple[float, float]] = Field(default={
        "E": (100.0, 50000.0),
        "eta1": (500.0, 100000.0),
        "eta2": (1000.0, 200000.0)
    })

# =============================================================================
# 3. TOP-LEVEL CONFIGURATION MODEL
# =============================================================================

class DyeUptakeConfig(_StrictModel):
    """Configuration for electroporation dye uptake analysis."""
    enable: bool = False
    has_pulse: bool = Field(default=True, description="Set to False for control experiments without electroporation.")
    
    # Filename patterns to distinguish channels (e.g., "TRITC" vs "FITC")
    membrane_channel_pattern: str = Field(default="C1", description="Substring to identify membrane images")
    dye_channel_pattern: str = Field(default="C2", description="Substring to identify dye images")
    # CZI files: channels by number, counted from 1 as Fiji shows them.
    membrane_channel_number: Optional[int] = Field(default=None, ge=1, description="CZI channel of the membrane images")
    dye_channel_number: Optional[int] = Field(default=None, ge=1, description="CZI channel of the dye images")
    
    # Analysis parameters
    # pulse_frame is 1-based (matches the frame number shown in your imaging software).
    # To get the 0-based array index, use: max(0, int(pulse_frame) - 1)
    pulse_frame: float = Field(default=10.0, ge=0.1, le=1000.0, description="Frame number where pulse is applied (1-based index)")
    baseline_frames: int = Field(default=5, ge=1, description="Number of pre-pulse frames to average for baseline")

    # Uptake at the tip of the protrusion and its onset (tip and whole protrusion separately)
    tip_fraction: float = Field(default=0.10, gt=0.0, le=0.5, description="Tip mask: the deepest this fraction of the protrusion's pixels (0.10 = 10%; 0.05-0.15 is sensible)")
    pole_fraction: float = Field(default=0.10, gt=0.0, le=0.5, description="Body pole mask: the right-most this fraction of the body's pixels, the outer pole opposite the tip (0.10 = 10%)")
    onset_sigma: float = Field(default=3.0, gt=0.0, description="Onset: dye must rise above F0 by this many times the frame-to-frame noise before the pulse")
    onset_min_rise: float = Field(default=0.05, ge=0.0, description="Onset: and by at least this fraction of the region's F0 (0.05 = 5%)")
    onset_frames: int = Field(default=2, ge=1, description="Onset: for this many frames in a row")
    # Time to half rise: when a region reaches half of its own final rise
    t50_end_frames: int = Field(default=10, ge=3, description="Half rise: final rise = median of this many last frames (before rupture)")

    # Colour scale of the dye kymographs: categories, each step doubling the intensity
    kymograph_n_levels: int = Field(default=7, ge=1, le=12, description="Dye kymographs: number of doubling steps below the brightest level")
    kymograph_levels: Optional[List[float]] = Field(default=None, description="Dye kymographs: fixed category edges in a.u. (ascending) instead of the automatic doubling steps, e.g. to compare experiments")

class ActinConfig(_StrictModel):
    """Configuration for actin distribution analysis."""
    enable: bool = False
    channel_pattern: str = Field(default="C3", description="Substring to identify actin images")
    channel_number: Optional[int] = Field(default=None, ge=1, description="CZI channel of the actin images")
    cortex_thickness_px: int = Field(default=3, ge=1, description="Cortex shell depth in pixels (3px ≈ 1.9µm at 60x)")
    cortex_cv_threshold: float = Field(default=0.4, gt=0.0, lt=2.0, description="CV threshold: below = uniform cortex, above = patchy")
    pre_pulse_window_frames: int = Field(default=5, ge=1, description="Frames before pulse for remodelling score")
    post_pulse_window_frames: int = Field(default=10, ge=1, description="Frames after pulse for remodelling score")

class MFAConfig(BaseModel):
    """The master schema that combines all sub-configurations."""
    
    paths: PathsConfig
    experiment_parameters: ExperimentConfig
    guv_settings: GuvSettings = Field(default_factory=GuvSettings)
    model_parameters: ModelConfig
    rupture_detection: RuptureDetectionConfig
    workflow_settings: WorkflowConfig
    dye_uptake_parameters: DyeUptakeConfig = Field(default_factory=DyeUptakeConfig)
    actin_parameters: ActinConfig = Field(default_factory=ActinConfig)
    
    image_processing: ImageProcessingConstants = Field(default_factory=ImageProcessingConstants)
    kymograph_parameters: KymographConstants = Field(default_factory=KymographConstants)
    plotting_parameters: PlottingConstants = Field(default_factory=PlottingConstants)
    fitting_parameters: FittingParameters = Field(default_factory=FittingParameters)
    validation_parameters: ValidationParameters = Field(default_factory=ValidationParameters)

    model_config = ConfigDict(extra='forbid')

    @model_validator(mode='after')
    def czi_needs_channel_numbers(self) -> 'MFAConfig':
        if self.paths.image_format != 'czi':
            return self
        missing = []
        if self.dye_uptake_parameters.membrane_channel_number is None:
            missing.append('dye_uptake_parameters.membrane_channel_number')
        if self.dye_uptake_parameters.enable and self.dye_uptake_parameters.dye_channel_number is None:
            missing.append('dye_uptake_parameters.dye_channel_number')
        if self.actin_parameters.enable and self.actin_parameters.channel_number is None:
            missing.append('actin_parameters.channel_number')
        if missing:
            raise ValueError("image_format is 'czi', so these channel numbers are needed: "
                             + ", ".join(missing))
        return self
        
# =============================================================================
# 4. VALIDATION FUNCTION
# =============================================================================

def validate_config(config_dict: Dict[str, Any]) -> 'MFAConfig':
    """
    Validates the raw dictionary from config.yaml against the MFAConfig schema.

    Returns the validated MFAConfig object (not a plain dict), so field types,
    defaults, and constraints remain accessible throughout the pipeline.

    Workers cannot receive Pydantic objects directly across process boundaries,
    so MFAAnalysis.__init__ calls .model_dump() once and stores the plain dict
    as self.params for worker dispatch.  Everything upstream of that boundary
    should use the typed object.
    """
    if not isinstance(config_dict, dict):
        raise ValueError("The config file is empty or is not a YAML mapping of sections.")
    return MFAConfig(**config_dict)


def format_validation_error(error: ValidationError,
                            sources: Optional[Dict[str, str]] = None) -> str:
    """
    Turn a pydantic ValidationError into short, plain-language lines that
    point at the exact config entry, e.g.

        rupture_detection.enable_lenght_veto: unknown setting (typo, or not supported)
        experiment_parameters.scale_factor: Input should be greater than 0

    With `sources` (dotted key -> file label, from config_loader), each line
    also says which file the offending value came from.
    """
    sources = sources or {}
    lines = []
    for err in error.errors():
        location = ".".join(str(part) for part in err.get("loc", ())) or "(top level)"
        kind = err.get("type", "")
        if kind == "extra_forbidden":
            message = "unknown setting (typo, or not supported by this version)"
        elif kind == "missing":
            message = "required setting is missing"
        else:
            message = err.get("msg", "invalid value")
            if message.startswith("Value error, "):
                message = message[len("Value error, "):]
        value = err.get("input")
        shown = "" if kind in ("missing", "extra_forbidden") or isinstance(value, dict) else f"  (got: {value!r})"
        origin = sources.get(location)
        where = f"  [in {origin}]" if origin else ""
        lines.append(f"  - {location}: {message}{shown}{where}")
    return "\n".join(lines)