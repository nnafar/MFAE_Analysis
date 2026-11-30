# -*- coding: utf-8 -*-
"""
Pydantic models for configuration file validation.

ROLE IN PIPELINE:
This module enforces strict type checking on the 'config.yaml' file.
It ensures that the pipeline never starts with invalid parameters.
"""
import os
import math
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Union, Optional, Any
from pydantic import BaseModel, Field, ValidationError, ConfigDict
from pydantic import field_validator, model_validator, validator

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
# 1. USER-FACING SETTINGS
# =============================================================================

class PathsConfig(BaseModel):
    """Configuration for input/output paths."""
    data_folder: Path
    experiment_id: str = Field(..., min_length=1)
    
    @validator('data_folder')
    def folder_must_exist(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Data folder does not exist: {v}")
        if not v.is_dir():
            raise ValueError(f"Data folder path is not a directory: {v}")
        return v

class ExperimentConfig(BaseModel):
    """Core experimental parameters."""
    scale_factor: float = Field(gt=0.0, lt=10.0, description="μm/pixel")
    constant_pressure: float = Field(gt=0.0, lt=50000.0, description="Applied pressure in Pa")
    frame_interval: float = Field(gt=0.0, lt=10.0, description="Time between frames in seconds")
    max_traps: int = Field(gt=0, lt=100)

class ModelConfig(BaseModel):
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
    
    @validator('fstar', pre=True, always=True)
    def validate_and_set_fstar(cls, v: Union[float, str, None], values: Dict[str, Any]) -> float:
        """
        Validate fstar and auto-calculate if set to 'auto'.
        Also warns if manual fstar is outside recommended range.
        """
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
    
    @validator('channel_height_um')
    def validate_aspect_ratio(cls, v: float, values: Dict[str, Any]) -> float:
        """Check if channel aspect ratio is within reasonable bounds."""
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

class RuptureDetectionConfig(BaseModel):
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
    blank_before_entry: bool = Field(default=True, description="Set frames before the detected entry to NaN")
    blank_after_exit: bool = Field(default=False, description="Set frames after the detected exit to NaN (off: keep all data)")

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
    
    # DOA pattern A / pattern B variant
    doa_elevated_entry_factor: float = Field(default=6.0, gt=0.0, description="Entry haze must exceed noise_floor * this factor")
    doa_haze_collapse_ratio: float = Field(default=0.4, gt=0.0, le=1.0, description="Later haze must drop below this fraction of entry haze")
    doa_elevated_baseline_factor: float = Field(default=6.0, gt=0.0, description="Empty baseline must exceed noise_floor * this factor")
    doa_channel_drop_ratio: float = Field(default=0.6, gt=0.0, le=1.0, description="Entry signal must be below this fraction of the elevated baseline")
    doa_min_acute_delay_frames: int = Field(default=3, ge=0, description="Frames after entry before an acute event counts as evidence against DOA")

    # Length-drop veto and haze bypasses
    enable_length_veto: bool = Field(default=True)
    length_veto_window: int = Field(default=10, ge=1, description="Frames each side of candidate to average")
    rupture_length_drop_ratio: float = Field(default=0.90, gt=0.0, le=1.0, description="post/pre length ratio below which rupture is genuine")
    veto_bypass_fold_threshold: float = Field(default=2.0, gt=1.0)
    veto_bypass_abs_threshold: float = Field(default=5.0, gt=0.0)
    veto_global_bypass_fold_threshold: float = Field(default=1.7, gt=1.0)
    veto_global_bypass_abs_threshold: float = Field(default=3.0, gt=0.0)

    absolute_intensity_threshold: float = Field(default=8.0, gt=0.0, description="Catch cells already ruptured at entry")

    @field_validator('outlier_rejection_window')
    @classmethod
    def window_must_be_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError(f"Outlier rejection window size must be odd, got {v}")
        return v

class GuvSettings(BaseModel):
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

class WorkflowConfig(BaseModel):
    """Settings that control the pipeline's execution flow."""
    verify_traps_interactively: bool = True
    create_kymographs: bool = True
    max_cache_size: int = Field(gt=10, lt=500)
    trap_spacing_factor: float = Field(gt=1.0, lt=3.0)
    debug_mode: bool = False

    interactive_window_width: int = 1000
    interactive_window_height: int = 800
    default_roi_width_um: float = 60.0
    default_roi_height_um: float = 25.0

    window_scale_factor: float = Field(default=1.0, gt=0.0, le=5.0, description="High-DPI scaling for pop-up windows")

    n_workers: int = Field(ge=1, le=(os.cpu_count() or 1))
    selection_frame_fraction: float = Field(ge=0.0, le=1.0)
    

# =============================================================================
# 2. DEVELOPER-LEVEL ALGORITHM & PLOTTING SETTINGS
# =============================================================================

class ImageProcessingConstants(BaseModel):
    """Advanced settings for image processing algorithms."""
    wall_clip_margin: float = Field(default=0.40, ge=0.0, lt=0.5)
    clahe_clip_limit: float = Field(default=2.0, ge=1.0, le=5.0)
    clahe_tile_grid_size: Tuple[int, int] = Field(default=(8, 8))
    gaussian_kernel_size: Tuple[int, int] = Field(default=(3, 3))
    # Note: fill_membrane_holes has moved to guv_settings in config.yaml.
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

    @validator('clahe_tile_grid_size')
    def grid_size_valid(cls, v: Tuple[int, int]) -> Tuple[int, int]:
        if not (2 <= v[0] <= 16 and 2 <= v[1] <= 16):
            raise ValueError(f"Grid size components must be between 2 and 16, got {v}")
        return v

class KymographConstants(BaseModel):
    """Advanced settings for kymograph generation."""
    default_kymograph_width_px: int = Field(default=100)
    default_line_width_px: int = Field(default=10)

class PlottingConstants(BaseModel):
    """Default settings for generating Matplotlib figures."""
    default_dpi: int = Field(default=300, gt=70)
    figure_size_large: Tuple[float, float] = Field(default=(18.0, 12.0))
    figure_size_medium: Tuple[float, float] = Field(default=(10.0, 7.0))

class FittingParameters(BaseModel):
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

class ValidationParameters(BaseModel):
    """Physical plausibility ranges for validating fitted results."""
    plausible_ranges: Dict[str, Tuple[float, float]] = Field(default={
        "E": (100.0, 50000.0),
        "eta1": (500.0, 100000.0),
        "eta2": (1000.0, 200000.0)
    })

# =============================================================================
# 3. TOP-LEVEL CONFIGURATION MODEL
# =============================================================================

class DyeUptakeConfig(BaseModel):
    """Configuration for electroporation dye uptake analysis."""
    enable: bool = False
    has_pulse: bool = Field(default=True, description="Set to False for control experiments without electroporation.")
    
    # Filename patterns to distinguish channels (e.g., "TRITC" vs "FITC")
    membrane_channel_pattern: str = Field(default="C1", description="Substring to identify membrane images")
    dye_channel_pattern: str = Field(default="C2", description="Substring to identify dye images")
    
    # Analysis parameters
    # pulse_frame is 1-based (matches the frame number shown in your imaging software).
    # To get the 0-based array index, use: max(0, int(pulse_frame) - 1)
    pulse_frame: float = Field(default=10.0, ge=0.1, le=1000.0, description="Frame number where pulse is applied (1-based index)")
    baseline_frames: int = Field(default=5, ge=1, description="Number of pre-pulse frames to average for baseline")
    
    # 0-based array index of the pulse frame. Calculated automatically from
    # pulse_frame; do not set this in config.yaml.
    pulse_index: int = Field(default=0, ge=0, description="0-based pulse index (auto-calculated)")

    @model_validator(mode='after')
    def calculate_pulse_index(self) -> 'DyeUptakeConfig':
        self.pulse_index = max(0, int(self.pulse_frame) - 1)
        return self


class ActinConfig(BaseModel):
    """Configuration for actin distribution analysis."""
    enable: bool = False
    channel_pattern: str = Field(default="C3", description="Substring to identify actin images")
    cortex_thickness_px: int = Field(default=3, ge=1, description="Cortex shell depth [pixels]")
    cortex_cv_threshold: float = Field(default=0.4, gt=0.0, description="CV below this = cortex, above = patches")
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

    class Config:
        extra = 'forbid'
        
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
    try:
        return MFAConfig(**config_dict)
    except ValidationError as e:
        logger.error(f"Configuration Validation Failed!\n{e}")
        raise e