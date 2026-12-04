# -*- coding: utf-8 -*-
"""
Quantification of Dye Uptake for Electroporation Experiments.
"""

import logging
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from mfae import utils
from mfae.files import output_layout

logger = logging.getLogger(__name__)

# NumPy 2.0 moved RankWarning into np.exceptions; fall back for older versions.
try:
    _NP_RANK_WARNING = np.exceptions.RankWarning
except AttributeError:
    _NP_RANK_WARNING = np.RankWarning

# Regions with an uptake onset: the two poles of the cell along the field and
# the whole region each belongs to
REGION_NAMES = {'tip': 'protrusion tip', 'prot': 'protrusion', 'pole': 'body pole', 'body': 'body'}


class DyeUptakeAnalyzer:
    """
    Analyzes fluorescence intensity within the mechanically trapped cell.
    """
    def __init__(self, 
                 membrane_rois: List[np.ndarray], 
                 dye_rois: List[np.ndarray], 
                 pipette_x: int, 
                 threshold_prot: int,
                 threshold_body: int,
                 rupture_idx: Optional[int],
                 params: Dict[str, Any],
                 start_idx: int = 0,
                 frame_masks: List[Tuple] = None,
                 end_idx: Optional[int] = None):
        
        self.mem_imgs = membrane_rois
        self.dye_imgs = dye_rois
        self.pipette_x = pipette_x
        
        # Accept two distinct thresholds for segmentation
        self.threshold_prot = threshold_prot
        self.threshold_body = threshold_body if threshold_body is not None else threshold_prot
        
        self.rupture_idx = rupture_idx if rupture_idx is not None else len(membrane_rois)
        self.params = params
        self.start_idx = start_idx
        # Last frame of the analysed cell (None = end of recording); frames
        # after it belong to the next cell or an empty trap.
        self.end_idx = end_idx

        # Pre-computed per-frame masks from LineDetection — same source used by
        # protrusion length, kymograph, and actin quantification.
        self.frame_masks = frame_masks or [] 
        
        # Extract specific dye parameters from config
        dye_params = params.get('dye_uptake_parameters', {})
        # Pulse frame (0-based array index into the acquisition stack).
        # the pipeline (mfae/pipeline.py) resolves this once per experiment using the auto-
        # detected filename numbering scheme and stores the result under
        # dye_uptake_parameters -> pulse_frame_idx.  Prefer that resolved
        # value; fall back to the legacy "subtract one" rule with a warning.
        resolved_pf = dye_params.get('pulse_frame_idx', None)
        if resolved_pf is not None:
            self.pulse_frame = int(max(0, resolved_pf))
        else:
            self.pulse_frame = max(0, int(dye_params.get('pulse_frame', 10)) - 1)
            logger.warning(
                "DyeUptakeAnalyzer: pulse_frame_idx not provided; assuming "
                "filenames start at 1.  If the acquisition starts at t0000 "
                "the baseline window and pulse timing will be off by one frame."
            )
        self.baseline_len = dye_params.get('baseline_frames', 5)
        self.scale_factor = params.get('experiment_parameters', {}).get('scale_factor', 0.629)
        # Tip = the deepest tip_fraction of the protrusion's pixels (0.10 = 10%)
        self.tip_fraction = float(dye_params.get('tip_fraction', 0.10))
        # Pole = the right-most pole_fraction of the body's pixels (the outer
        # pole of the cell, opposite the tip along the field)
        self.pole_fraction = float(dye_params.get('pole_fraction', 0.10))
        self.onset_sigma = float(dye_params.get('onset_sigma', 3.0))
        self.onset_min_rise = float(dye_params.get('onset_min_rise', 0.05))
        self.onset_frames = int(dye_params.get('onset_frames', 2))
        self.t50_end_frames = int(dye_params.get('t50_end_frames', 10))
        self.onset_idx: Optional[int] = None
        self._pole_at_edge = 0
        
        # Initialize results dictionary
        self.results = {
            'time_s': [],

            # ----- Primary CSV outputs (raw absolute intensities) -----
            # Un-subtracted mean per-pixel dye intensity in each region and
            # the raw pixel count for that region's mask.  These plus the
            # scalar F0 stored on self are the only quantities exported to
            # Trap_XX_dye_uptake.csv.  All the other lists below are still
            # populated internally for the retained dashboard / debug plots.
            'raw_mean_body': [],
            'raw_mean_prot': [],
            'raw_mean_tip':  [],
            'raw_mean_pole': [],
            'mask_count_body': [],
            'mask_count_prot': [],
            'mask_count_tip':  [],
            'mask_count_pole': [],

            # Baseline-subtracted intensities used by the dashboard plot.
            # Kept in memory only; not exported to CSV.
            'uptake_protrusion': [],
            'uptake_cell_body': [],
            'uptake_total': [],
            'uptake_tip': [],
            
            # Standard Deviations (Spatial Heterogeneity)
            'uptake_protrusion_std': [],
            'uptake_cell_body_std': [],
            'uptake_total_std': [],
            'uptake_tip_std': [],
            
            # Pixel Counts (For SEM calculation)
            'count_protrusion': [],
            'count_cell_body': [],
            'count_total': [],
            'count_tip': [],

            # Size metrics — identical formulas to LineDetection._calculate_morphology
            # (sf = scale_factor in μm/px, n = countNonZero pixels)
            'area_protrusion_um2': [],      # n × sf²          [μm²]
            'area_cell_body_um2': [],       # n × sf²          [μm²]
            'area_total_um2': [],           # n × sf²          [μm²]
            'linear_size_prot_um': [],      # sqrt(n) × sf     [μm]
            'linear_size_body_um': [],      # sqrt(n) × sf     [μm]
            'linear_size_total_um': [],     # sqrt(n) × sf     [μm]
            'volume_prot_um3': [],          # (n × sf²)^1.5    [μm³]
            'volume_body_um3': [],          # (n × sf²)^1.5    [μm³]
            'volume_total_um3': [],         # (n × sf²)^1.5    [μm³]
            
            # Baseline Normalized (dF/F0)
            'uptake_protrusion_norm': [],  
            'uptake_cell_body_norm': [],
            'uptake_total_norm': [],
            'uptake_tip_norm': [],
            
            # Normalized StdDevs
            'uptake_protrusion_norm_std': [],
            'uptake_cell_body_norm_std': [],
            'uptake_total_norm_std': [],
            'uptake_tip_norm_std': [],
            
            # Min-Max Normalized (0 to 1)
            'uptake_protrusion_minmax': [],
            'uptake_cell_body_minmax': [],
            'uptake_total_minmax': [],
            'uptake_tip_minmax': [],

            # Min-Max Scaled StdDevs
            'uptake_protrusion_minmax_std': [],
            'uptake_cell_body_minmax_std': [],
            'uptake_total_minmax_std': [],
            'uptake_tip_minmax_std': [],

            # Volume-Normalized (a.u./μm³)
            # Formula: val / volume_um3  where volume_um3 = (area_px × sf²)^1.5
            # Removes the cell-size confound: a larger cell accumulates more raw
            # signal simply because it contains more volume, independent of how
            # permeable its membrane is.  Dividing by volume makes uptake
            # directly comparable across cells of different sizes.
            'uptake_protrusion_vol_norm': [],
            'uptake_cell_body_vol_norm': [],
            'uptake_total_vol_norm': [],
            'uptake_protrusion_vol_norm_std': [],
            'uptake_cell_body_vol_norm_std': [],
            'uptake_total_vol_norm_std': [],

            'spatial_profiles': [],
            # Pole kymograph: per frame, dye above F0 per column inside the
            # tip and body-pole masks only (NaN in every other column)
            'pole_profiles': [],
            'baseline_intensity': None,  
            'pipette_x_px': pipette_x,

            # Uptake onset, separately at the tip and over the whole
            # protrusion: frame index into the stack and its time (None if
            # not reached), the rise it had to pass (a.u.), the noise and F0
            'tip_onset_frame_idx': None,
            'tip_onset_time_s': None,
            'tip_onset_threshold': None,
            'tip_noise': None,
            'prot_onset_frame_idx': None,
            'prot_onset_time_s': None,
            'prot_onset_threshold': None,
            'prot_noise': None,
            'pole_onset_frame_idx': None,
            'pole_onset_time_s': None,
            'pole_onset_threshold': None,
            'pole_noise': None,
            'body_onset_frame_idx': None,
            'body_onset_time_s': None,
            'body_onset_threshold': None,
            'body_noise': None,
            # Time to half rise per region ('tip', 'prot', 'pole', 'body'):
            # {region}_t50_frame_idx / _t50_time_s, {region}_rise_end (final
            # rise, a.u.) and {region}_plateau (rise flat at the end)
            **{f'{r}_{k}': None for r in ('tip', 'prot', 'pole', 'body')
               for k in ('t50_frame_idx', 't50_time_s', 'rise_end', 'plateau')},
            'f0': {},
            'pulse_frame_idx': None,
            'start_idx': int(start_idx),     # stack index of the first row of every trace
        }
        
    def _get_masks(self, frame_idx: int, mem_img: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        (mask_prot, mask_body) of this frame exactly as LineDetection built them.

        Masks are never re-segmented here: every module (protrusion length,
        dye uptake, actin) works on the same LineDetection mask. A frame without
        one returns (None, None) and is skipped.
        """
        if self.frame_masks and frame_idx < len(self.frame_masks):
            mp, mb = self.frame_masks[frame_idx]
            if mp is not None and mb is not None:
                return mp, mb
        logger.debug(f"No LineDetection mask for frame {frame_idx}; frame skipped.")
        return None, None

    def run(self, time_data: List[float]) -> Dict[str, Any]:
        """
        Main execution loop with region-specific baseline correction and normalization.

        The analysis now processes every acquired frame regardless of whether
        a rupture was detected; the rupture frame is used only as a display
        annotation in the downstream plots.  Previously the frame loop was
        truncated at ``rupture_idx + 1``, which cut the kymograph and dye
        traces short and made post-rupture dye equilibration invisible.
        """

        # 1. Determine Processing Range
        # Cover the full acquisition (both channels).  rupture_idx is retained
        # on self so plots can still draw a red marker line.
        valid_frames = min(len(self.mem_imgs), len(self.dye_imgs))
        if self.end_idx is not None:
            valid_frames = min(valid_frames, int(self.end_idx) + 1)
        
        # 2. Calculate Baseline (Cell-Specific F0 for each region)
        dye_params = self.params.get('dye_uptake_parameters', {})
        has_pulse = dye_params.get('enable', False) and dye_params.get('has_pulse', True)
        
        # Baseline frames: just before the pulse (or the first frames without
        # one), always inside the tracked cell's own frames [start_idx, exit]
        baseline_start, baseline_end = utils.baseline_window(
            self.start_idx, valid_frames, self.pulse_frame, self.baseline_len, has_pulse)
        self.results['baseline_window'] = (int(baseline_start), int(baseline_end))   # stack indices
        
        base_vals_prot = []
        base_vals_body = []
        base_vals_total = []
        base_vals_tip = []
        base_vals_pole = []

        for k in range(baseline_start, baseline_end):
            mem_ref_img = self.mem_imgs[k]
            dye_ref_img = self.dye_imgs[k]

            # Safety check: skip missing frames in baseline
            if mem_ref_img is None or dye_ref_img is None:
                logger.warning(f"Baseline frame {k} is missing. Skipping.")
                continue

            # Define the masks for baseline
            mask_prot_ref, mask_body_ref = self._get_masks(k, mem_ref_img)
            if mask_prot_ref is None or mask_body_ref is None:
                continue

            # Define mask_total for the baseline period
            mask_total_ref = cv2.bitwise_or(mask_prot_ref, mask_body_ref)

            # Tip = deepest tip_fraction of the protrusion pixels
            mask_tip_ref = utils.build_tip_mask(mask_prot_ref, self.tip_fraction)

            # Collect mean intensities for region-specific F0
            base_vals_prot.append(cv2.mean(dye_ref_img, mask=mask_prot_ref)[0])
            base_vals_body.append(cv2.mean(dye_ref_img, mask=mask_body_ref)[0])
            base_vals_total.append(cv2.mean(dye_ref_img, mask=mask_total_ref)[0])
            if cv2.countNonZero(mask_tip_ref) > 0:
                base_vals_tip.append(cv2.mean(dye_ref_img, mask=mask_tip_ref)[0])
            mask_pole_ref = utils.build_pole_mask(mask_body_ref, self.pole_fraction)
            if cv2.countNonZero(mask_pole_ref) > 0:
                base_vals_pole.append(cv2.mean(dye_ref_img, mask=mask_pole_ref)[0])

        # --- Compute the F0 values ---
        bg_total = np.mean(base_vals_total) if base_vals_total else 0.0
        bg_body = np.mean(base_vals_body) if base_vals_body else bg_total
        bg_prot = np.mean(base_vals_prot) if base_vals_prot else bg_total
        bg_tip  = np.mean(base_vals_tip)  if base_vals_tip  else bg_prot
        bg_pole = np.mean(base_vals_pole) if base_vals_pole else bg_body

        if bg_total == 0.0:
            logger.warning("Complete baseline failure. Fallback to the mean of the baseline frames.")
            valid_imgs = [img for img in self.dye_imgs[baseline_start:baseline_end] if img is not None]
            fallback = np.mean([np.mean(img) for img in valid_imgs]) if valid_imgs else 0.0
            bg_total = bg_body = bg_prot = bg_tip = bg_pole = fallback

        # Persist F0 for downstream code (kept as a dict for parity with
        # the actin analysis (quantification/actin.py)).
        self.f0 = {
            'body':  float(bg_body),
            'prot':  float(bg_prot),
            'tip':   float(bg_tip),
            'pole':  float(bg_pole),
            'total': float(bg_total),
        }
        self.results['f0'] = dict(self.f0)
        # SD of the few baseline frames: fallback noise for the onset if the
        # cell has too few frames before the pulse for onset_noise()
        self._baseline_sd = {
            'tip':  float(np.std(base_vals_tip, ddof=1)) if len(base_vals_tip) >= 2 else 0.0,
            'prot': float(np.std(base_vals_prot, ddof=1)) if len(base_vals_prot) >= 2 else 0.0,
            'pole': float(np.std(base_vals_pole, ddof=1)) if len(base_vals_pole) >= 2 else 0.0,
            'body': float(np.std(base_vals_body, ddof=1)) if len(base_vals_body) >= 2 else 0.0,
        }

        # Store for export
        self.results['baseline_intensity'] = bg_total
        
        # Calculate timing for logging
        pulse_time = time_data[min(self.pulse_frame, len(time_data)-1)] if time_data else 0
        
        logger.info(
            f"Dye Uptake Analysis:\n"
            f"   Start Frame: {self.start_idx+1} (Cell Entry)\n"
            + (f"   Pulse Frame: {self.pulse_frame+1} (t={pulse_time:.1f}s)\n" if has_pulse else "   No pulse applied (control experiment)\n")
            + f"   Baseline Intensity (Total F0): {bg_total:.2f} a.u."
        )
        
        # 3. Process Frames (Loop starts from start_idx)
        for i in range(self.start_idx, valid_frames):
            current_mem = self.mem_imgs[i]
            current_dye = self.dye_imgs[i]
            
            # Safety check to prevent NoneType propagation
            if current_mem is None or current_dye is None:
                self._record_empty_frame()
                continue
            
            # Call centralized utility
            mask_prot, mask_body = self._get_masks(i, current_mem)
            if mask_prot is None or mask_body is None:
                self._record_empty_frame()
                continue
            mask_total = cv2.bitwise_or(mask_prot, mask_body)
                        
            # B. Quantify Pixel Counts (N) - Required for SEM calculation
            n_prot  = cv2.countNonZero(mask_prot)
            n_body  = cv2.countNonZero(mask_body)
            n_total = cv2.countNonZero(mask_total)

            self.results['count_protrusion'].append(n_prot)
            self.results['count_cell_body'].append(n_body)
            self.results['count_total'].append(n_total)

            # B2. Size metrics — same formulas as LineDetection._calculate_morphology
            # so values are directly comparable between the two modules.
            sf  = self.scale_factor       # μm/px
            sf2 = sf ** 2                 # (μm/px)²

            area_prot  = n_prot  * sf2          # μm²
            area_body  = n_body  * sf2          # μm²
            area_total = n_total * sf2          # μm²

            self.results['area_protrusion_um2'].append(area_prot)
            self.results['area_cell_body_um2'].append(area_body)
            self.results['area_total_um2'].append(area_total)

            self.results['linear_size_prot_um'].append(np.sqrt(n_prot)  * sf)
            self.results['linear_size_body_um'].append(np.sqrt(n_body)  * sf)
            self.results['linear_size_total_um'].append(np.sqrt(n_total) * sf)

            self.results['volume_prot_um3'].append(area_prot  ** 1.5)
            self.results['volume_body_um3'].append(area_body  ** 1.5)
            self.results['volume_total_um3'].append(area_total ** 1.5)
            
            # C. Quantify Dye Signal with Region-Specific Background Subtraction
            dye_float = current_dye.astype(float)

            # D. Raw and baseline-subtracted means.
            # The raw values feed the trimmed CSV; the baseline-subtracted
            # values feed the retained dashboard plot.
            raw_prot  = float(np.mean(dye_float[mask_prot  > 0])) if n_prot  > 0 else 0.0
            raw_body  = float(np.mean(dye_float[mask_body  > 0])) if n_body  > 0 else 0.0
            raw_total = float(np.mean(dye_float[mask_total > 0])) if n_total > 0 else 0.0

            val_prot  = raw_prot  - bg_prot  if n_prot  > 0 else 0.0
            val_body  = raw_body  - bg_body  if n_body  > 0 else 0.0
            val_total = raw_total - bg_total if n_total > 0 else 0.0

            std_prot  = float(np.std(dye_float[mask_prot  > 0])) if n_prot  > 0 else 0.0
            std_body  = float(np.std(dye_float[mask_body  > 0])) if n_body  > 0 else 0.0
            std_total = float(np.std(dye_float[mask_total > 0])) if n_total > 0 else 0.0

            # Store the raw versions -- these are the ones exported to CSV.
            self.results['raw_mean_body'].append(raw_body)
            self.results['raw_mean_prot'].append(raw_prot)
            self.results['mask_count_body'].append(int(n_body))
            self.results['mask_count_prot'].append(int(n_prot))
            
            # Tip = the deepest tip_fraction (10%) of the protrusion pixels:
            # where dye entering at the tip shows first, before it is diluted
            # over the protrusion.  Sized by area so it holds enough pixels
            # for a steady mean and grows with the protrusion.
            mask_tip = utils.build_tip_mask(mask_prot, self.tip_fraction)
            n_tip = cv2.countNonZero(mask_tip)
            if n_tip > 0:
                tip_pixels = dye_float[mask_tip > 0]
                raw_tip = float(np.mean(tip_pixels))
                val_tip = raw_tip - bg_tip
                std_tip = float(np.std(tip_pixels))
            else:
                raw_tip, val_tip, std_tip = 0.0, 0.0, 0.0

            self.results['raw_mean_tip'].append(raw_tip)
            self.results['mask_count_tip'].append(int(n_tip))

            # Pole = right-most pole_fraction (10%) of the body pixels: the
            # outer pole of the cell, the other site of highest membrane
            # voltage, not diluted by the rest of the body
            mask_pole = utils.build_pole_mask(mask_body, self.pole_fraction)
            n_pole = cv2.countNonZero(mask_pole)
            self.results['raw_mean_pole'].append(float(np.mean(dye_float[mask_pole > 0])) if n_pole > 0 else 0.0)
            self.results['mask_count_pole'].append(int(n_pole))
            if n_body > 0 and np.any(mask_body[:, -1]):
                self._pole_at_edge += 1
            
            # E. Store Absolute Values
            self.results['uptake_protrusion'].append(val_prot)
            self.results['uptake_cell_body'].append(val_body)
            self.results['uptake_total'].append(val_total)
            self.results['uptake_tip'].append(val_tip)
            
            self.results['uptake_protrusion_std'].append(std_prot)
            self.results['uptake_cell_body_std'].append(std_body)
            self.results['uptake_total_std'].append(std_total)
            self.results['uptake_tip_std'].append(std_tip)
            
            self.results['count_tip'].append(n_tip)
            
            # F. Volume-Normalized Values (a.u./μm³)
            # volume_um3 = (area_px × sf²)^1.5 — already computed above.
            # Guard against zero area (cell not yet in frame / mask failure).
            vol_prot_frame  = area_prot  ** 1.5   # same value appended to volume_prot_um3
            vol_body_frame  = area_body  ** 1.5
            vol_total_frame = area_total ** 1.5

            self.results['uptake_protrusion_vol_norm'].append(
                val_prot  / vol_prot_frame  if vol_prot_frame  > 0 else 0.0)
            self.results['uptake_cell_body_vol_norm'].append(
                val_body  / vol_body_frame  if vol_body_frame  > 0 else 0.0)
            self.results['uptake_total_vol_norm'].append(
                val_total / vol_total_frame if vol_total_frame > 0 else 0.0)

            self.results['uptake_protrusion_vol_norm_std'].append(
                std_prot  / vol_prot_frame  if vol_prot_frame  > 0 else 0.0)
            self.results['uptake_cell_body_vol_norm_std'].append(
                std_body  / vol_body_frame  if vol_body_frame  > 0 else 0.0)
            self.results['uptake_total_vol_norm_std'].append(
                std_total / vol_total_frame if vol_total_frame > 0 else 0.0)

            # G. Calculate dF/F₀ Normalized Values
            epsilon = 1e-6
            self.results['uptake_protrusion_norm'].append(val_prot / bg_prot if bg_prot > epsilon else 0.0)
            self.results['uptake_cell_body_norm'].append(val_body / bg_body if bg_body > epsilon else 0.0)
            self.results['uptake_total_norm'].append(val_total / bg_total if bg_total > epsilon else 0.0)
            self.results['uptake_tip_norm'].append(val_tip / bg_prot if bg_prot > epsilon else 0.0)
            
            self.results['uptake_protrusion_norm_std'].append(std_prot / bg_prot if bg_prot > epsilon else 0.0)
            self.results['uptake_cell_body_norm_std'].append(std_body / bg_body if bg_body > epsilon else 0.0)
            self.results['uptake_total_norm_std'].append(std_total / bg_total if bg_total > epsilon else 0.0)
            self.results['uptake_tip_norm_std'].append(std_tip / bg_prot if bg_prot > epsilon else 0.0)
            
            # H. Spatial Profile
            dye_corrected_total = np.maximum(dye_float - bg_total, 0)
            profile = utils.calculate_spatial_profile(dye_corrected_total, mask_total)
            self.results['spatial_profiles'].append(profile)  

            # I. Pole profile: each pole above its own F0, NaN outside the poles
            self.results['pole_profiles'].append(
                utils.pole_profile(dye_float, ((mask_tip, bg_tip), (mask_pole, bg_pole))))
       
        # 4. Sync Time Vector
        processed_count = len(self.results['uptake_total'])
        self.results['time_s'] = time_data[self.start_idx : self.start_idx + processed_count]

        if self._pole_at_edge:
            logger.warning(f"Body touches the right edge of the trap box in {self._pole_at_edge} frames: "
                           "the pole there is the box edge, not the cell's own pole.")

        # 4b. Uptake onset at the two poles of the cell (protrusion tip, body
        # pole) and over the whole protrusion and body, each separately (a
        # region that rises later than its pole = dye diluted from it): first
        # frame from the pulse on (or after the baseline, without a pulse)
        # where the region's dye rises above its F0 by more than onset_sigma x
        # its frame-to-frame noise and by onset_min_rise x F0, for
        # onset_frames frames in a row.
        self.results['pulse_frame_idx'] = int(self.pulse_frame) if has_pulse else None
        for region, f0 in (('tip', bg_tip), ('prot', bg_prot), ('pole', bg_pole), ('body', bg_body)):
            self._detect_onset(region, f0, baseline_end, has_pulse)
            self._half_rise(region, f0, baseline_end, has_pulse)
        
        # 5. Min-Max Normalization (Means AND Stds)
        def normalize_pair(mean_key: str, std_key: str, out_mean: str, out_std: str):
            raw_mean = np.array(self.results[mean_key])
            raw_std = np.array(self.results[std_key])
            if len(raw_mean) == 0: return

            d_min, d_max = np.min(raw_mean), np.max(raw_mean)
            rng = d_max - d_min
            
            if rng == 0:
                self.results[out_mean] = np.zeros_like(raw_mean).tolist()
                self.results[out_std] = np.zeros_like(raw_std).tolist()
            else:
                self.results[out_mean] = ((raw_mean - d_min) / rng).tolist()
                self.results[out_std] = (raw_std / rng).tolist()

        normalize_pair('uptake_total', 'uptake_total_std', 'uptake_total_minmax', 'uptake_total_minmax_std')
        normalize_pair('uptake_protrusion', 'uptake_protrusion_std', 'uptake_protrusion_minmax', 'uptake_protrusion_minmax_std')
        normalize_pair('uptake_cell_body', 'uptake_cell_body_std', 'uptake_cell_body_minmax', 'uptake_cell_body_minmax_std')
        normalize_pair('uptake_tip', 'uptake_tip_std', 'uptake_tip_minmax', 'uptake_tip_minmax_std')
        
        return self.results
    
    def _detect_onset(self, region: str, f0: float, baseline_end: int, has_pulse: bool) -> None:
        """
        Uptake onset of one region ('tip', 'prot', 'pole' or 'body'): see utils.detect_uptake_onset.

        Noise = frame-to-frame noise of the region's mean over every frame of
        the cell before the onset search starts (utils.onset_noise), which is
        steadier than the SD of the few baseline frames (5 frames give an SD
        that is easily off by a factor of 2, and a too-small SD lets the
        onset fire on noise).  Frames without the region's mask are NaN and
        break a run.
        """
        raw = np.asarray(self.results[f'raw_mean_{region}'], dtype=float).copy()
        if raw.size == 0:
            return
        counts = np.asarray(self.results[f'mask_count_{region}'], dtype=float)
        raw[counts[:raw.size] <= 0] = np.nan
        start_abs = self.pulse_frame if has_pulse else baseline_end
        start_local = max(0, start_abs - self.start_idx)
        noise = utils.onset_noise(raw[:start_local])
        if noise <= 0:
            noise = self._baseline_sd.get(region, 0.0)
        threshold = max(self.onset_sigma * noise, self.onset_min_rise * abs(f0))
        local = utils.detect_uptake_onset(raw - f0, start_local, threshold, self.onset_frames)
        self.results[f'{region}_onset_threshold'] = float(threshold)
        self.results[f'{region}_noise'] = float(noise)
        name = REGION_NAMES[region]
        if local is None:
            logger.info(f"Uptake onset ({name}): none (threshold +{threshold:.1f} a.u. over F0 {f0:.1f}, "
                        f"noise {noise:.1f})")
            return
        onset_idx = self.start_idx + local
        if region == 'tip':
            self.onset_idx = onset_idx
        times = self.results['time_s']
        self.results[f'{region}_onset_frame_idx'] = int(onset_idx)
        self.results[f'{region}_onset_time_s'] = float(times[local]) if local < len(times) else None
        logger.info(f"Uptake onset ({name}): frame {onset_idx + 1} "
                    f"(threshold +{threshold:.1f} a.u. over F0 {f0:.1f}, noise {noise:.1f})")

    def _half_rise(self, region: str, f0: float, baseline_end: int, has_pulse: bool) -> None:
        """
        Time to half rise of one region: when its rise above F0 (smoothed,
        5-frame running median) first reaches half of its final rise.

        Window: from the pulse (or the end of the baseline, without a pulse)
        to rupture or the cell's last frame, since after rupture dye floods
        in.  Final rise = median of the last t50_end_frames frames of that
        window.  No value if the final rise does not pass the region's onset
        threshold (no uptake).  Plateau = the final rise is within 10% of
        the median of the t50_end_frames frames before it; without a
        plateau the half-rise time depends on how long the recording ran.

        Unlike brightness, this does not depend on how thick the region is
        or how much dye it can bind (both scale the whole curve), so regions
        can be compared; a region with many binding sites (nucleic acids)
        still fills more slowly than one that saturates early.
        """
        raw = np.asarray(self.results[f'raw_mean_{region}'], dtype=float).copy()
        counts = np.asarray(self.results[f'mask_count_{region}'], dtype=float)
        if raw.size == 0:
            return
        raw[counts[:raw.size] <= 0] = np.nan
        start = max(0, (self.pulse_frame if has_pulse else baseline_end) - self.start_idx)
        stop = raw.size
        if self.rupture_idx is not None and self.rupture_idx < len(self.mem_imgs):
            stop = min(stop, max(0, int(self.rupture_idx) - self.start_idx))
        # smooth everything up to rupture, then cut the window: its first
        # frames still see the frames before the pulse (no look-ahead), and
        # nothing after rupture is seen
        smooth = pd.Series(raw[:stop] - f0).rolling(5, center=True, min_periods=3).median().to_numpy()
        rise = smooth[start:stop]
        m = self.t50_end_frames
        finite = np.isfinite(rise)
        if finite.sum() < 2 * m:
            return
        tail = rise[finite]
        end, before = float(np.median(tail[-m:])), float(np.median(tail[-2 * m:-m]))
        self.results[f'{region}_rise_end'] = end
        threshold = self.results.get(f'{region}_onset_threshold') or 0.0
        if not end > threshold:
            return
        self.results[f'{region}_plateau'] = bool(abs(end - before) <= 0.10 * abs(end))
        hit = np.nonzero(finite & (rise >= 0.5 * end))[0]
        if hit.size == 0:
            return
        local = start + int(hit[0])
        self.results[f'{region}_t50_frame_idx'] = self.start_idx + local
        times = self.results['time_s']
        self.results[f'{region}_t50_time_s'] = float(times[local]) if local < len(times) else None

    def _record_empty_frame(self):
        """Appends zero values for all metrics when a frame is missing or invalid."""
        keys_to_zero = [
            # New primary CSV outputs
            'raw_mean_body', 'raw_mean_prot', 'raw_mean_tip', 'raw_mean_pole',
            'mask_count_body', 'mask_count_prot', 'mask_count_tip', 'mask_count_pole',
            # Legacy internal metrics (still populated for the retained plots)
            'count_protrusion', 'count_cell_body', 'count_total', 'count_tip',
            'area_protrusion_um2', 'area_cell_body_um2', 'area_total_um2',
            'linear_size_prot_um', 'linear_size_body_um', 'linear_size_total_um',
            'volume_prot_um3', 'volume_body_um3', 'volume_total_um3',
            'uptake_protrusion', 'uptake_cell_body', 'uptake_total', 'uptake_tip',
            'uptake_protrusion_std', 'uptake_cell_body_std', 'uptake_total_std', 'uptake_tip_std',
            'uptake_protrusion_norm', 'uptake_cell_body_norm', 'uptake_total_norm', 'uptake_tip_norm',
            'uptake_protrusion_norm_std', 'uptake_cell_body_norm_std', 'uptake_total_norm_std', 'uptake_tip_norm_std',
            'uptake_protrusion_vol_norm', 'uptake_cell_body_vol_norm', 'uptake_total_vol_norm',
            'uptake_protrusion_vol_norm_std', 'uptake_cell_body_vol_norm_std', 'uptake_total_vol_norm_std',
        ]
        for key in keys_to_zero:
            self.results[key].append(0.0)
        self.results['spatial_profiles'].append(np.zeros(10))
        width = next((img.shape[1] for img in self.mem_imgs if img is not None), 10)
        self.results['pole_profiles'].append(np.full(width, np.nan))
    # =========================================================================
    # EXPORT DATA
    # =========================================================================
        
    def dff(self, region: str) -> np.ndarray:
        """(Intensity - F0) / F0 of 'tip', 'prot', 'pole' or 'body' per frame; NaN without the mask or F0."""
        return dff_trace(self.results, region)

    def save_debug_video(self, trap_idx: int, output_dir: Path):
        """
        Trap_XX_dye_masks.avi: the dye at one fixed contrast with the mask
        outlines, an uptake map (dF/F0 in the cell) and the region traces
        with a time cursor.  See quantification/dye_movie.py.
        """
        from mfae.quantification.dye_movie import write_dye_movie
        n = len(self.results.get('time_s', []))
        if n == 0 or not self.mem_imgs:
            return
        save_path = Path(output_dir) / output_layout.trap_file('dye_movie', trap_idx)
        frames, masks = [], []
        for i in range(n):
            k = self.start_idx + i
            dye = self.dye_imgs[k] if k < len(self.dye_imgs) else None
            mem = self.mem_imgs[k] if k < len(self.mem_imgs) else None
            frames.append(None if dye is None or mem is None else dye.astype(np.float32))
            masks.append(self._get_masks(k, mem) if mem is not None else (None, None))
        rupture = self.rupture_idx if self.rupture_idx is not None and self.rupture_idx < len(self.mem_imgs) else None
        if write_dye_movie(save_path, frames, masks, self.results, self.pipette_x,
                           self.tip_fraction, self.pole_fraction, rupture, len(self.mem_imgs)):
            logger.info(f"Saved dye uptake movie: {save_path.name}")

    def export_csv(self, trap_idx: int, output_dir: Path):
        """
        Save the trimmed uptake measurement to CSV.

        Columns
        -------
        Time_s
            Per-frame timestamp.
        Body_Intensity, Prot_Intensity, Tip_Intensity
            Raw un-subtracted mean dye intensity per pixel inside the
            corresponding mask (tip = the deepest tip_fraction, 10%, of the
            protrusion pixels; pole = the right-most pole_fraction, 10%, of
            the body pixels).  Un-subtracted so downstream code can
            decide whether to apply an F0 correction.
        Body_Mask_Count, Prot_Mask_Count, Tip_Mask_Count
            Number of pixels contributing to the mean for each region.
            Multiply by scale_factor^2 to recover the mask area in um^2.
        Tip_dF_F0, Prot_dF_F0, Pole_dF_F0, Body_dF_F0
            (Intensity - F0) / F0 of the tip, the whole protrusion, the body
            pole and the whole body, the signals the uptake onsets are found
            on; NaN without a mask.
        F0_Body, F0_Prot, F0_Tip
            Per-cell pre-pulse (or post-entry, for control experiments)
            baseline of the dye signal in each region.  Scalar per trap,
            broadcast across all rows.  Divide Intensity by F0 to get the
            dF/F0 signal; subtract F0 from Intensity to get dF.

        What was removed
        ----------------
        All area, linear-size, volume, volume-normalized, dF/F0, min-max,
        Total-region, and standard-deviation columns.  Volume normalization
        moves to bulk_file_handling, which now derives area from the mask
        counts and applies region-appropriate geometry there.
        """
        n = len(self.results.get('time_s', []))
        if n == 0:
            logger.warning(f"Trap {trap_idx}: no uptake frames to export.")
            return

        def _col(key: str) -> list:
            v = self.results.get(key, [])
            return list(v) + [np.nan] * max(0, n - len(v))

        def _scalar(key: str) -> list:
            val = float(getattr(self, 'f0', {}).get(key, np.nan))
            return [val] * n

        _REG = (('tip', 'Tip'), ('prot', 'Prot'), ('pole', 'Pole'), ('body', 'Body'))

        def _res(key: str) -> list:
            v = self.results.get(key)
            return [float(v) if v is not None else np.nan] * n

        def _dff(region: str) -> list:
            return list(self.dff(region)) + [np.nan] * max(0, n - len(self.results[f'raw_mean_{region}']))

        df = pd.DataFrame({
            'Time_s':          self.results['time_s'],

            # Raw absolute intensities (mean per pixel in each mask)
            'Body_Intensity':  _col('raw_mean_body'),
            'Prot_Intensity':  _col('raw_mean_prot'),
            'Tip_Intensity':   _col('raw_mean_tip'),
            'Pole_Intensity':  _col('raw_mean_pole'),

            # Rise over the baseline: each pole vs its whole region (dilution check)
            'Tip_dF_F0':       _dff('tip'),
            'Prot_dF_F0':      _dff('prot'),
            'Pole_dF_F0':      _dff('pole'),
            'Body_dF_F0':      _dff('body'),

            # Mask sizes (pixel counts) -- feed downstream area / volume math
            'Body_Mask_Count': _col('mask_count_body'),
            'Prot_Mask_Count': _col('mask_count_prot'),
            'Tip_Mask_Count':  _col('mask_count_tip'),
            'Pole_Mask_Count': _col('mask_count_pole'),

            # Per-region pre-pulse baseline (scalar broadcast to every row)
            'F0_Body':         _scalar('body'),
            'F0_Prot':         _scalar('prot'),
            'F0_Tip':          _scalar('tip'),
            'F0_Pole':         _scalar('pole'),

            # Onset rule per region (scalar broadcast): the rise above F0 it
            # had to pass (a.u.) and the frame-to-frame noise it came from;
            # threshold = max(onset_sigma x noise, onset_min_rise x F0)
            **{f'Onset_Threshold_{R}': _res(f'{r}_onset_threshold') for r, R in _REG},
            **{f'Noise_{R}': _res(f'{r}_noise') for r, R in _REG},
            # Half rise per region: final rise above F0 (a.u., median of the
            # last t50_end_frames before rupture) and whether it had levelled off
            **{f'Rise_End_{R}': _res(f'{r}_rise_end') for r, R in _REG},
            **{f'Plateau_{R}': [self.results.get(f'{r}_plateau')] * n for r, R in _REG},

            # Scale factor (um/px) is broadcast to every row so downstream
            # code can convert mask counts to area without loading the
            # experiment's config.  Constant per acquisition.
            'Scale_Factor_um_per_px': [float(self.scale_factor)] * n,
        })

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / output_layout.trap_file('dye_csv', trap_idx)
        df.to_csv(save_path, index=False)
        logger.info(f"Uptake data saved: {save_path.name}")

    def export_kymograph_csv(self, trap_idx: int, output_dir: Path) -> None:
        """
        Save the dye kymograph values in long format.

        Format
        ------
        Time_s, Position_um, Intensity

        Data source
        -----------
        results['spatial_profiles'] -- one 1D array per frame containing the
        mean dye intensity per pixel column, averaged within the total
        (body + protrusion) mask.  This is the same data underlying the
        Trap_XX_Uptake_Kymograph.png plot from plot_dye_uptake_dashboard,
        so the CSV and the image show the same signal.

        The Position axis is in micrometres relative to the pipette
        entrance, using the same sign convention as the actin and
        membrane kymograph CSVs: negative = inside the channel (deeper),
        positive = outside.  This keeps the three kymograph CSVs directly
        overlayable frame by frame.
        """
        profiles = self.results.get('spatial_profiles', [])
        times    = self.results.get('time_s', [])
        if not profiles or len(times) == 0:
            logger.debug("No dye spatial profiles to export as kymograph CSV.")
            return

        n_frames = min(len(profiles), len(times))
        # Frames omitted from the loop (e.g. baseline-only frames) still
        # produce an entry in spatial_profiles via _record_empty_frame(),
        # so the row count matches results['time_s'] one-to-one.
        max_w = max((len(p) for p in profiles[:n_frames]), default=0)
        if max_w == 0:
            return

        pip_x = float(self.pipette_x)
        col_indices = np.arange(max_w, dtype=float)
        position_um = (col_indices - pip_x) * self.scale_factor

        kymo = np.full((n_frames, max_w), np.nan, dtype=float)
        for i in range(n_frames):
            p = np.asarray(profiles[i], dtype=float)
            kymo[i, :len(p)] = p

        t_axis = np.asarray(times[:n_frames], dtype=float)
        time_col = np.repeat(t_axis, max_w)
        pos_col  = np.tile(position_um, n_frames)
        int_col  = kymo.reshape(-1)

        df = pd.DataFrame({
            'Time_s':      time_col,
            'Position_um': pos_col,
            'Intensity':   int_col,
        })

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / output_layout.trap_file('dye_kymo_csv', trap_idx)
        df.to_csv(save_path, index=False)
        logger.info(f"Uptake kymograph CSV saved: {save_path.name}")

    def export_pole_kymograph_csv(self, trap_idx: int, output_dir: Path) -> None:
        """
        Save the pole kymograph in long format: Time_s, Position_um, Region
        (tip / pole), Intensity (dye above that pole's F0, mean per column).
        Only columns inside the tip or body-pole mask have rows; Position_um
        as in the dye kymograph CSV (negative = into the channel).
        """
        profiles = self.results.get('pole_profiles', [])
        times = self.results.get('time_s', [])
        n_frames = min(len(profiles), len(times))
        if n_frames == 0:
            return
        pip_x = float(self.pipette_x)
        rows = []
        for i in range(n_frames):
            p = np.asarray(profiles[i], dtype=float)
            for c in np.nonzero(np.isfinite(p))[0]:
                rows.append((float(times[i]), (float(c) - pip_x) * self.scale_factor,
                             'tip' if c < pip_x else 'pole', float(p[c])))
        df = pd.DataFrame(rows, columns=['Time_s', 'Position_um', 'Region', 'Intensity'])
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / output_layout.trap_file('dye_pole_kymo_csv', trap_idx)
        df.to_csv(save_path, index=False)
        logger.info(f"Pole kymograph CSV saved: {save_path.name}")

    def compute_volume_correction(self):
        """
        Adds volume-corrected uptake to self.results.

        Uses 'volume_prot_um3' / 'volume_body_um3' computed in the frame loop:
            volume (μm³) = (count_px × sf²)^1.5

        Result is intensity per unit volume [a.u./μm³], removing the confound
        of cells with different sizes showing different raw uptake simply because
        they contain more volume.

        Call after run(). Adds keys:
            'uptake_protrusion_vol_corr'
            'uptake_cell_body_vol_corr'
        """
        vol_prot = np.array(self.results['volume_prot_um3'],   dtype=float)
        vol_body = np.array(self.results['volume_body_um3'],   dtype=float)
        upt_prot = np.array(self.results['uptake_protrusion'], dtype=float)
        upt_body = np.array(self.results['uptake_cell_body'],  dtype=float)

        corr_prot = np.where(vol_prot > 0, upt_prot / vol_prot, 0.0)
        corr_body = np.where(vol_body > 0, upt_body / vol_body, 0.0)

        self.results['uptake_protrusion_vol_corr'] = corr_prot.tolist()
        self.results['uptake_cell_body_vol_corr']  = corr_body.tolist()

        logger.info(
            "Volume correction applied.\n"
            f"   Protrusion: mean = {np.nanmean(corr_prot[corr_prot > 0]):.4e} a.u./\u03bcm\u00b3\n"
            f"   Cell body:  mean = {np.nanmean(corr_body[corr_body > 0]):.4e} a.u./\u03bcm\u00b3"
        )


def dff_trace(results: Dict[str, Any], region: str) -> np.ndarray:
    """
    (Intensity - F0) / F0 of 'tip', 'prot', 'pole' or 'body' from DyeUptakeAnalyzer results;
    NaN in frames without that region's mask, or if F0 is not positive.
    """
    raw = np.asarray(results.get(f'raw_mean_{region}', []), dtype=float)
    counts = np.asarray(results.get(f'mask_count_{region}', []), dtype=float)
    f0 = float((results.get('f0') or {}).get(region, np.nan))
    if raw.size == 0 or not np.isfinite(f0) or f0 <= 0:
        return np.full(raw.size, np.nan)
    out = (raw - f0) / f0
    out[counts[:raw.size] <= 0] = np.nan
    return out
