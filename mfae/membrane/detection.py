# -*- coding: utf-8 -*-
"""
Automated Detection of Membrane Protrusion in Micropipette Aspiration (MFA)

ROLE IN PIPELINE:
This module is the "eyes" of the analysis. It takes raw image frames and 
outputs the physical length of the cell protrusion over time.

KEY ALGORITHMS:
1.  Adaptive Preprocessing: Uses CLAHE to normalize lighting differences.
2.  Sub-pixel Edge Detection: Uses gradient analysis to measure lengths with 
    accuracy greater than the pixel grid.
3.  CUSUM Rupture Detection: Monitors "haze" intensity to find rupture events.
"""

import logging
import numpy as np
import cv2
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path
import pandas as pd

from mfae import utils

logger = logging.getLogger(__name__)

# =============================================================================
# DETECTION ALGORITHM
# =============================================================================

class LineDetectionMFA:
    """
    Main class for the protrusion detection pipeline.
    Maintains state across frames to track temporal events like rupture.
    """

    def __init__(self, roi_images: List[np.ndarray], pipette_coords: List[int], params: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize the detection object.
        """
        self.roi_images = roi_images
        self.pipette_coords = pipette_coords
        self.params = params or {}
        # Private copy of image_processing: the per-trap membrane smoothing
        # chosen during setup (F key) is written here and must not leak into
        # other traps that share the same params dict.
        self.params = {**self.params,
                       'image_processing': dict(self.params.get('image_processing', {}) or {})}

        # --- EXTRACT SUB-DICTIONARIES ---
        r_params = self.params.get('rupture_detection', {})
        wf_settings = self.params.get('workflow_settings', {})
        img_params = self.params.get('image_processing', {})

        # GUV mode: read fill_membrane_holes from guv_settings (master location).
        # Falls back to False so standard cell experiments are unaffected.
        guv_settings = self.params.get('guv_settings', {})
        self.fill_membrane_holes = (
            guv_settings.get('enable', False) and
            guv_settings.get('fill_membrane_holes', True)
        )

        # Interactive Window parameters (Updated to use workflow_settings)
        self.window_scale = wf_settings.get('window_scale_factor', 1.0)
        base_w = wf_settings.get('interactive_window_width', 1000)
        base_h = wf_settings.get('interactive_window_height', 800)
        self.window_width = int(base_w * self.window_scale)
        self.window_height = int(base_h * self.window_scale)
        
        # --- Rupture Parameters (Read from r_params) ---
        self.rupture_offset = r_params.get('rupture_offset_from_tip_px', 5)
        self.rupture_width = r_params.get('rupture_window_width_px', 5)       
        
        # 1. Spike (Transient Burst)
        self.enable_spike = r_params.get('enable_spike_check', True)
        self.spike_sigma = r_params.get('spike_sigma_threshold', 6.0)

        # 2. Step (Fast Leak)
        self.enable_step = r_params.get('enable_step_check', True)
        self.step_sigma = r_params.get('step_sigma_threshold', 6.0)

        # 3. CUSUM (Slow Drift)
        self.min_cusum_baseline = r_params.get('min_cusum_baseline_frames', 5)
        self.min_intensity_noise_floor = r_params.get('min_intensity_noise_floor', 1.0)
        
        self.cusum_drift_tol = r_params.get('cusum_drift_tolerance_factor', 0.5)
        self.cusum_thresh_fac = r_params.get('cusum_threshold_factor', 8.0)
        self.min_drift = r_params.get('min_drift_tolerance', 0.2)
        self.min_cusum_thresh = r_params.get('min_cusum_threshold', 2.0)
        
        # Processing Parameters
        self.min_area_threshold = img_params.get('min_area_threshold', 100)         
        self.small_object_threshold = img_params.get('small_object_threshold', 50) 
        self.wall_clip_margin = img_params.get('wall_clip_margin', 0.25)         

        # --- Results Container ---
        self.results: Dict[str, Any] = {
            # Pre-processing
            'signal': 'stop',               # Flow control signal (confirm/restart/stop)
            'protrusion_lengths_px': [],    # Raw length data in pixels
            'protrusion_lengths_um': [],    # Converted length in microns
            'protrusion_area_um2': [],      # Protrusion Area  (count_px × sf²)
            'body_area_um2': [],            # Body Area        (count_px × sf²)
            'total_area_um2': [],           # Total cell area  (count_px × sf²)
            'linear_size_prot_um': [],      # sqrt(count_px) × sf  [μm]
            'linear_size_body_um': [],      # sqrt(count_px) × sf  [μm]
            'linear_size_total_um': [],     # sqrt(count_px) × sf  [μm]
            'volume_prot_um3': [],          # (count_px × sf²)^1.5  [μm³]
            'volume_body_um3': [],          # (count_px × sf²)^1.5  [μm³]
            'volume_total_um3': [],         # (count_px × sf²)^1.5  [μm³]
            'body_solidity': [],            # Cell body solidity
            'entry_frame_index': None,      # Cell enters trap
            'entry_confirmed': True,        # False when protrusion never sustained a valid window
            'exit_frame_index': None,       # Cell Exit Handling (last tracked frame)
            'exit_reason': None,            # 'slip' | 'cell change' | 'left ROI' | None (tracked to the end)
            'cell_segments': [],            # (entry, exit, reason) for every cell seen in the trap
            'selected_cell': None,          # 1-based index of the analysed cell
            'cell_at_pulse': None,          # True/False for pulsed runs, None otherwise
            # Rupture Detection
            'downstream_intensities': [],   # Brightness values inside the pipette (for rupture)'
            'rupture_detected': False,      # Boolean flag for rupture event
            'rupture_frame_index': None,    # Frame index where rupture occurred
            'rupture_time': None,           # Time in seconds
            'debug_images': [],             # Visualizations with overlays
            'rupture_reason': None,
            # Protrusion Detection
            'pipette_start_x_used': None,   # The X-coordinate used as "Zero"
            'threshold_prot': None,         # Primary threshold (clipped)
            'threshold_body': None,         # Secondary threshold (full height)
            # Data
            'processing_metadata': {},      # Extra info
            'analysis_timestamp': datetime.now().isoformat(),
            'detection_confidence': [],     # Metric 0.0 or 1.0 indicating tracking success
            'r_eff': 0.0,                   # Placeholder for calculation results
            'time_seconds': [],
            'frame_masks': [],              # Per-frame (mask_prot, mask_body) tuples for downstream use
            'denoise_sigma_along': None,    # Per-trap membrane smoothing along the channel (enhanced mode)
        }
        
        # Expose debug frames for preview
        self.debug_frames = []
        
    def run(self) -> Dict[str, Any]:
        """
        Facade method that routes to either interactive or automatic detection
        based on the 'verify_traps_interactively' setting in params.
        """
        is_interactive = self.params.get('workflow_settings', {}).get('verify_traps_interactively', True)
        
        if is_interactive:
            return self.run_detection()
        else:
            return self.run_automatic()
        
    def run_automatic(self) -> Dict[str, Any]:
        """
        Runs detection without user intervention (Batch Mode).
        Automatically calculates thresholds using Otsu's method on the middle frame.
        In GUV mode, thresholds are not used; the early selection frame is used instead
        of the middle frame to ensure the membrane is still intact for pipette-x lookup.
        """
        if not self.roi_images or all(frame is None for frame in self.roi_images):
            self.results['signal'] = 'stop'
            return self.results

        # --- GUV mode: bypass Otsu entirely and use the configured early frame ---
        # The middle frame (used for cells) often shows a partially entered or
        # ruptured GUV, making it useless as a reference. Edge-based segmentation
        # in _segment_guv_* ignores thresholds, so we store 0 as neutral placeholders.
        guv_settings_cfg = self.params.get('guv_settings', {})
        is_guv = guv_settings_cfg.get('enable', False)

        if is_guv:
            sel_idx = int(guv_settings_cfg.get('selection_frame_index', 1))
            sel_idx = max(0, min(sel_idx, len(self.roi_images) - 1))
            ref_image = self.roi_images[sel_idx]
            if ref_image is None:
                ref_image = next((f for f in self.roi_images if f is not None), None)
            if ref_image is None:
                self.results['signal'] = 'stop'
                return self.results

            pipette_x = self.pipette_coords[0]
            pipette_x = max(1, min(ref_image.shape[1] - 1, pipette_x))

            # Neutral placeholder thresholds — not used by GUV segmentation paths.
            self.results['threshold_prot'] = 0
            self.results['threshold_body'] = 0
            logger.debug(f"GUV auto mode: using frame {sel_idx} as reference, thresholds bypassed.")
            return self.run_detection_with_parameters(pipette_x, 0, threshold_body=0)

        # 1. Select Reference Frame (Middle of sequence is usually best for cells)
        mid_idx = len(self.roi_images) // 2
        ref_image = self.roi_images[mid_idx] if self.roi_images[mid_idx] is not None else self.roi_images[0]
        
        if ref_image is None:
            self.results['signal'] = 'stop'
            return self.results

        # 2. Determine Pipette Start X
        pipette_x = self.pipette_coords[0]
        w = ref_image.shape[1]
        pipette_x = max(1, min(w - 1, pipette_x))
        
        # 3. Determine Threshold (Otsu) on the same prepared image the
        #    segmentation thresholds (enhanced membrane image or legacy CLAHE).
        img_8bit = utils.prepare_membrane_for_threshold(ref_image, self.params)
        h, w = img_8bit.shape[:2]
        margin = int(h * self.wall_clip_margin)
        
        # Protrusion threshold
        roi_stats = img_8bit[margin:h-margin, :pipette_x] if margin > 0 else img_8bit[:, :pipette_x]
        threshold_prot = int(cv2.threshold(roi_stats, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]) if roi_stats.size > 0 else 50
            
        # Body threshold (Ensure this always runs for morphology)
        roi_body = img_8bit[:, pipette_x:]
        threshold_body = int(cv2.threshold(roi_body, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]) if roi_body.size > 0 else 50
            
        logger.debug(f"Auto-calculated thresholds: Prot={threshold_prot}, Body={threshold_body}")
        
        return self.run_detection_with_parameters(pipette_x, threshold_prot, threshold_body=threshold_body)

    def run_detection(self, skip_pipette: bool = False,
                      initial_thresholds: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
        """
        Executes the full pipeline with USER INTERACTION.
        Used during the setup phase to let the user tune parameters.

        skip_pipette: keep the entrance in self.pipette_coords (e.g. the saved
        one) and open only the threshold windows (--thresholds).
        initial_thresholds: (protrusion, body) to start the threshold windows
        at (values chosen before, when the user comes back to this trap);
        otherwise they start at Otsu.

        Keys in every window: ENTER confirms, B goes back one window (from the
        first window of a trap: results['signal'] = 'back', the previous trap),
        R restarts from the first trap ('restart'), ESC stops ('stop').
        """
        if not self.roi_images or all(frame is None for frame in self.roi_images):
            logger.warning("No valid frames found for analysis.")
            self.results['signal'] = 'stop'
            return self.results

        logger.info("=" * 60)
        logger.info("MEMBRANE DETECTION PIPELINE")
        logger.info("=" * 60)
        
        # Pick a middle frame for setup (usually has the cell visible)
        mid_idx = len(self.roi_images) // 2
        test_image = self.roi_images[mid_idx] if self.roi_images[mid_idx] is not None else self.roi_images[0]
        
        if test_image is None:
            logger.error("CRITICAL: No valid images found in ROI sequence. All frames are None. Check image loading and ROI extraction.")
            self.results['signal'] = 'stop'
            return self.results
        
        guv_settings_cfg = self.params.get('guv_settings', {})
        is_guv = guv_settings_cfg.get('enable', False)

        # Windows of this trap, in order. B steps back through them; B in the
        # first one hands 'back' to the caller (the previous trap). Values
        # already confirmed are where a window opens again.
        steps = [] if (skip_pipette and self.pipette_coords) else ['pipette']
        steps += ['canny'] if is_guv else ['prot', 'body']
        chosen: Dict[str, Any] = {}
        if initial_thresholds is not None:
            chosen['prot'], chosen['body'] = (int(v) for v in initial_thresholds)
        pipette_start_x = int(self.pipette_coords[0]) if self.pipette_coords else 0

        k = 0
        while k < len(steps):
            step = steps[k]
            if step == 'pipette':
                # --- Step 1: User sets Pipette Entrance ---
                # This defines the "Zero" point for length calculations
                signal, value = self._interactive_pipette_positioning(test_image)
            elif step == 'canny':
                # GUV mode uses edge-gradient segmentation — a threshold slider is
                # meaningless. Instead, show a live Canny preview so the user can
                # verify sigma and confirm before batch processing begins.
                logger.info("Step 2: GUV Canny Preview (edge sensitivity)")
                signal, value = self._interactive_canny_preview(test_image, pipette_start_x)
            elif step == 'prot':
                logger.info("Step 2: Protrusion Threshold (Wall Clipping Active)")
                signal, value = self._interactive_threshold_selection(
                    test_image, pipette_start_x, clip_walls=True, initial=chosen.get('prot'))
            else:
                logger.info("Step 3: Cell Body Threshold (Full ROI Height)")
                signal, value = self._interactive_threshold_selection(
                    test_image, pipette_start_x, clip_walls=False, initial=chosen.get('body'))

            if signal == 'back':
                if k == 0:
                    self.results['signal'] = 'back'
                    return self.results
                k -= 1
                continue
            if signal in ('restart', 'stop'):
                self.results['signal'] = signal
                return self.results
            chosen[step] = value
            if step == 'pipette':
                pipette_start_x = int(value)
                self.pipette_coords = [pipette_start_x, 0]   # B comes back to it here
            k += 1

        self.results['pipette_start_x_used'] = pipette_start_x
        if is_guv:
            # Write the confirmed sigma back into params so _segment_guv_*
            # methods pick it up for every frame during batch processing.
            self.params.setdefault('guv_settings', {})['canny_sigma'] = chosen['canny']
            # Threshold values are not used in GUV mode; set neutral placeholders
            # so downstream code that reads these keys does not crash.
            self.results['threshold_prot'] = 0
            self.results['threshold_body'] = 0
            thr_prot = 0
        else:
            thr_prot = chosen['prot']
            self.results['threshold_prot'] = thr_prot
            self.results['threshold_body'] = chosen['body']

        if utils.membrane_enhancement_enabled(self.params):
            self.results['denoise_sigma_along'] = float(
                self.params['image_processing'].get('membrane_denoise_sigma_along', 1.0))
            self.results['snr_full_scale'] = float(
                self.params['image_processing'].get('membrane_snr_full_scale', 40.0))

        # --- Step 4: Automated Processing (Protrusion Detection) ---
        # We only process length using the protrusion threshold here
        self._process_all_frames(pipette_start_x, thr_prot)
        self._generate_comprehensive_results()

        self.results['signal'] = 'confirm'
        # Alias debug_images to debug_frames for consistency with Plotting/Preview
        self.debug_frames = self.results['debug_images']
        
        return self.results

    def run_detection_with_parameters(self, pipette_start_x: int, threshold_prot: int, threshold_body: Optional[int] = None) -> Dict[str, Any]:
        """
        Batch Mode. Runs processing without UI using provided params.

        Parameters
        ----------
        pipette_start_x : int
            X-coordinate of the pipette entrance (zero-point for length calculations).
        threshold_prot : int
            Intensity threshold for the protrusion region (left of pipette entrance).
        threshold_body : int, optional
            Intensity threshold for the cell body region (right of pipette entrance).
            When None, falls back to threshold_prot so batch processing matches
            what the interactive two-step setup would have produced.
            Always 0 in GUV mode (edge-based segmentation ignores this value).
        """
        self.results['pipette_start_x_used'] = pipette_start_x
        self.results['threshold_prot'] = threshold_prot
        if utils.membrane_enhancement_enabled(self.params):
            self.results['denoise_sigma_along'] = float(
                self.params['image_processing'].get('membrane_denoise_sigma_along', 1.0))
            self.results['snr_full_scale'] = float(
                self.params['image_processing'].get('membrane_snr_full_scale', 40.0))
        # Store the body threshold explicitly so _process_all_frames can read it
        # via self.results['threshold_body'].  Using 'or' here would misfire when
        # the caller legitimately passes 0 (GUV mode), so we check for None directly.
        self.results['threshold_body'] = threshold_body if threshold_body is not None else threshold_prot
        
        self._process_all_frames(pipette_start_x, threshold_prot)
        self._generate_comprehensive_results()
        self.results['signal'] = 'confirm'
        self.debug_frames = self.results['debug_images']
        
        return self.results
    
    # =========================================================================
    #                       UI / INTERACTION METHODS
    # =========================================================================

    def _interactive_pipette_positioning(self, test_image: np.ndarray) -> Tuple[str, Optional[int]]:
        """
        Opens a GUI window. User moves a vertical line (Cyan) to mark the pipette entrance.
        """
        current_pipette_start_x = self.pipette_coords[0]
        image_width = test_image.shape[1]
        # Safety check for coordinates
        if not (0 <= current_pipette_start_x < image_width): current_pipette_start_x = image_width // 2

        window_name = 'Pipette Entrance Positioning'
        utils.create_centered_window(window_name, self.window_width, self.window_height)

        while True:
            display_image = utils.prepare_display_image(test_image, self.window_width, self.window_height)
            h, w = display_image.shape[:2]
            original_h, original_w = test_image.shape[:2]
            
            # Scale logic to ensure overlay matches mouse/drawing coordinates
            if original_h > 0 and original_w > 0:
                 display_scale = min(self.window_width / original_w, self.window_height / original_h) * 0.9
            else:
                 display_scale = 1.0
                 
            # Calculate display offset (centering)
            # The prepare_display_image function centers the image on a black canvas
            new_w = int(original_w * display_scale) if original_w > 0 else 100
            x_offset = (self.window_width - new_w) // 2
            
            display_pipette_x = x_offset + int(current_pipette_start_x * display_scale)
            
            # Use Pipette Color (Dark Blue)
            pip_color = utils.get_ui_color('pipette')
            cv2.line(display_image, (display_pipette_x, 0), (display_pipette_x, h), pip_color, 3)
            
            utils.add_text_overlay(display_image, [
                "Pipette Entrance: {} px".format(current_pipette_start_x), 
                "A/D : +/- 1 px",
                "W/S : +/- 10 px",
                "ENTER: Confirm | B: Back | R: Restart (trap 1) | ESC: Stop"
            ])
            cv2.imshow(window_name, display_image)

            key = cv2.waitKey(30) & 0xFF
            if key == 13: 
                cv2.destroyAllWindows(); return 'confirm', current_pipette_start_x
            if key == 27: 
                cv2.destroyAllWindows(); return 'stop', None
            if key in (ord('r'), ord('R')): 
                cv2.destroyAllWindows(); return 'restart', None
            if key in (ord('b'), ord('B'), 8):   # B or Backspace: previous trap
                cv2.destroyAllWindows(); return 'back', None
            
            # Fine Adjustment (1 px)
            elif key in (ord('a'), ord('A')): current_pipette_start_x = max(1, current_pipette_start_x - 1)
            elif key in (ord('d'), ord('D')): current_pipette_start_x = min(test_image.shape[1] - 1, current_pipette_start_x + 1)
            
            # Coarse Adjustment (10 px)
            elif key in (ord('s'), ord('S')): current_pipette_start_x = max(1, current_pipette_start_x - 10)
            elif key in (ord('w'), ord('W')): current_pipette_start_x = min(test_image.shape[1] - 1, current_pipette_start_x + 10)
        
        cv2.destroyAllWindows()
        return 'stop', None

    def _interactive_canny_preview(self, test_image: np.ndarray, pipette_start_x: int) -> Tuple[str, float]:
        """
        GUV-only interactive step: shows a live preview of the edge-based mask
        so the user can tune canny_sigma before batch processing.

        Layout (same two-panel structure as threshold selection):
          Left panel  — image with the combined GUV mask (protrusion + body)
                        overlaid in cyan, plus the pipette line in white.
          Right panel — a sigma scale bar (0.05 → 1.0) with a draggable marker,
                        plus the computed low/high Canny values derived from the
                        current frame's median intensity.

        Controls:
          Mouse drag on right panel  — adjust sigma continuously
          W / S                      — +/- 0.05
          D / A                      — +/- 0.01
          ENTER                      — confirm and return sigma
          R                          — restart (re-run pipette positioning)
          ESC                        — stop
        """
        window_name = "GUV Edge Preview (Canny Sigma)"
        utils.create_centered_window(window_name, self.window_width, self.window_height)

        img_panel_w  = int(self.window_width * 0.55)
        ctrl_panel_w = int(self.window_width - img_panel_w)

        # Compute the per-image median once so the displayed low/high values
        # are accurate representations of what the detector will use.
        img_8bit = utils.normalize_to_8bit(test_image)
        gray = img_8bit if len(img_8bit.shape) == 2 else cv2.cvtColor(img_8bit, cv2.COLOR_BGR2GRAY)
        blurred_prev = cv2.GaussianBlur(gray, (5, 5), 1.0)
        h_img, w_img = blurred_prev.shape
        margin = int(h_img * self.wall_clip_margin)

        # Use the body region (right of pipette) for median since that is where
        # most of the GUV signal sits.
        body_crop = blurred_prev[:, pipette_start_x:]
        roi_px    = body_crop[margin:h_img - margin, :]
        valid_px  = roi_px[roi_px > 0]
        median_val = float(np.median(valid_px)) if valid_px.size > 0 else 64.0

        # Starting sigma: read from config if available, else 0.4
        initial_sigma = float(self.params.get('guv_settings', {}).get('canny_sigma', 0.4))
        initial_sigma = max(0.05, min(1.0, initial_sigma))

        SIGMA_MIN = 0.05
        SIGMA_MAX = 1.0

        state = {'sigma': initial_sigma, 'dragging': False}

        def sigma_mouse_callback(event, x, y, flags, param):
            bar_x_start = img_panel_w
            bar_w = ctrl_panel_w

            def update_sigma_from_mouse(mouse_x):
                rel_x = max(0, mouse_x - bar_x_start)
                frac  = rel_x / bar_w
                raw   = SIGMA_MIN + frac * (SIGMA_MAX - SIGMA_MIN)
                # Snap to nearest 0.01
                param['sigma'] = round(max(SIGMA_MIN, min(SIGMA_MAX, raw)), 2)

            if event == cv2.EVENT_LBUTTONDOWN:
                if x >= bar_x_start:
                    param['dragging'] = True
                    update_sigma_from_mouse(x)
            elif event == cv2.EVENT_MOUSEMOVE:
                if param['dragging']:
                    update_sigma_from_mouse(x)
            elif event == cv2.EVENT_LBUTTONUP:
                param['dragging'] = False

        cv2.setMouseCallback(window_name, sigma_mouse_callback, state)

        while True:
            sigma = state['sigma']

            # ── Generate live mask ────────────────────────────────────────
            # Temporarily override the sigma in params so the edge methods
            # use exactly what is shown on screen.
            self.params.setdefault('guv_settings', {})['canny_sigma'] = sigma
            mask_body = self._segment_guv_body_by_edges(test_image, pipette_start_x)
            mask_prot = self._segment_guv_protrusion_by_edges(test_image, pipette_start_x)
            combined_mask = cv2.bitwise_or(mask_prot, mask_body)

            # ── Left panel: image + mask overlay ─────────────────────────
            display_img = self._create_overlay_panel(
                test_image, combined_mask, pipette_start_x,
                clip_walls=False,           # show full frame
                width=img_panel_w, height=self.window_height
            )

            # ── Right panel: sigma scale bar ──────────────────────────────
            ctrl = np.zeros((self.window_height, ctrl_panel_w, 3), dtype=np.uint8)

            guide_color = utils.get_ui_color('guide')
            mask_color  = utils.get_ui_color('mask')

            # Scale bar geometry
            bar_top    = int(self.window_height * 0.15)
            bar_bottom = int(self.window_height * 0.85)
            bar_left   = int(ctrl_panel_w * 0.1)
            bar_right  = int(ctrl_panel_w * 0.9)
            bar_h      = bar_bottom - bar_top

            # Background track
            cv2.rectangle(ctrl, (bar_left, bar_top), (bar_right, bar_bottom), (60, 60, 60), -1)

            # Filled region up to current sigma
            frac   = (sigma - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN)
            fill_x = bar_left + int(frac * (bar_right - bar_left))
            cv2.rectangle(ctrl, (bar_left, bar_top), (fill_x, bar_bottom), (50, 100, 50), -1)

            # Marker line
            cv2.line(ctrl, (fill_x, bar_top - 10), (fill_x, bar_bottom + 10), guide_color, 3)

            # Tick marks at 0.2 intervals
            for tick_val in [0.2, 0.4, 0.6, 0.8, 1.0]:
                tick_frac = (tick_val - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN)
                tick_x = bar_left + int(tick_frac * (bar_right - bar_left))
                cv2.line(ctrl, (tick_x, bar_bottom), (tick_x, bar_bottom + 8), (150, 150, 150), 1)
                cv2.putText(ctrl, f"{tick_val:.1f}", (tick_x - 10, bar_bottom + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

            # Labels
            cv2.putText(ctrl, "Canny Sigma", (bar_left, bar_top - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            # Current sigma value (large)
            utils.draw_ui_text(ctrl, f"sigma = {sigma:.2f}", (bar_left, bar_top - 50),
                                scale=0.7, color=guide_color)

            # Derived low/high thresholds
            canny_low  = max(5,   int((1.0 - sigma) * median_val))
            canny_high = min(255, int((1.0 + sigma) * median_val))
            cv2.putText(ctrl, f"low={canny_low}  high={canny_high}  (median={int(median_val)})",
                        (bar_left, bar_bottom + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)

            # ── Combine and display ───────────────────────────────────────
            combined_display = np.hstack((display_img, ctrl))

            utils.add_text_overlay(combined_display, [
                f"Canny sigma: {sigma:.2f}",
                "Mouse: Drag bar to adjust",
                "W/S +/-0.05 | A/D +/-0.01",
                "ENTER ok | B back | R restart | ESC stop"
            ], max_width=display_img.shape[1], max_scale=0.65)
            cv2.imshow(window_name, combined_display)

            key = cv2.waitKey(30) & 0xFF
            if key == 13:    # ENTER
                cv2.destroyAllWindows()
                return 'confirm', sigma
            if key == 27:    # ESC
                cv2.destroyAllWindows()
                return 'stop', sigma
            if key in (ord('r'), ord('R')):
                cv2.destroyAllWindows()
                return 'restart', sigma
            if key in (ord('b'), ord('B'), 8):
                cv2.destroyAllWindows()
                return 'back', sigma
            if key in (ord('w'), ord('W')):
                state['sigma'] = round(min(SIGMA_MAX, sigma + 0.05), 2)
            elif key in (ord('s'), ord('S')):
                state['sigma'] = round(max(SIGMA_MIN, sigma - 0.05), 2)
            elif key in (ord('d'), ord('D')):
                state['sigma'] = round(min(SIGMA_MAX, sigma + 0.01), 2)
            elif key in (ord('a'), ord('A')):
                state['sigma'] = round(max(SIGMA_MIN, sigma - 0.01), 2)

    def _interactive_threshold_selection(self, test_image: np.ndarray, pipette_start_x: int, clip_walls: bool,
                                         initial: Optional[int] = None) -> Tuple[str, Optional[int]]:
        """
        Opens a GUI window. User adjusts a threshold to separate Cell from Background.
        Can operate in Protrusion Mode (clip_walls=True) or Body Mode (clip_walls=False).
        Includes mouse interaction for dragging the threshold line.
        """
        # --- Align preview with pipeline processing ---
        # The histogram and the overlay are built from exactly the image the
        # pipeline thresholds (utils.prepare_membrane_for_threshold): the
        # background-referenced SNR image when membrane_enhancement is on,
        # otherwise the legacy percentile-stretch + CLAHE image.
        image_params = self.params['image_processing']
        enhanced_mode = utils.membrane_enhancement_enabled(self.params)

        # Faint-cell smoothing (enhanced mode): smoothing along the channel is
        # chosen per trap. The first threshold window picks a starting level
        # from the cell's SNR; F cycles through the levels. The body window
        # inherits whatever was chosen in the protrusion window.
        # The 8-bit full scale is then fitted to this trap's brightness (and
        # refitted when F changes the smoothing, which changes the noise), so
        # a bright cell and the medium around it do not both clip to 255.
        if enhanced_mode and clip_walls and not getattr(self, '_smoothing_chosen', False):
            image_params['membrane_denoise_sigma_along'] = utils.suggest_membrane_smoothing(
                test_image, pipette_start_x, self.params)
            self._configured_full_scale = float(image_params.get('membrane_snr_full_scale', 40.0))
            self._fit_full_scale(test_image)
            self._smoothing_chosen = True

        def _prepare():
            if enhanced_mode or image_params.get('threshold_preview_clahe', True):
                img8 = utils.prepare_membrane_for_threshold(test_image, self.params)
            else:
                img8 = utils.normalize_to_8bit(test_image)
            hh = img8.shape[0]
            mg = int(hh * self.wall_clip_margin) if clip_walls else 0
            if clip_walls:
                # PROTRUSION: Left of pipette, clipped walls
                stats = img8[mg:hh-mg, :pipette_start_x] if mg > 0 else img8[:, :pipette_start_x]
            else:
                # BODY: Right of pipette, full height
                stats = img8[:, pipette_start_x:]
            return img8, stats

        test_image_8bit, roi_for_stats = _prepare()
        h, w = test_image_8bit.shape[:2]

        # 2. Initial Threshold: the value chosen before (coming back with B /
        #    R), else a guess (Otsu)
        if initial is not None:
            initial_threshold = int(initial)
        elif roi_for_stats.size > 0:
            otsu_val, _ = cv2.threshold(roi_for_stats, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            initial_threshold = int(otsu_val)
        else:
            initial_threshold = 50
            
        window_name = f"Threshold Selection ({'Protrusion' if clip_walls else 'Cell Body'})"
        utils.create_centered_window(window_name, self.window_width, self.window_height)
        
        # Define panel widths here to ensure sync between Drawing and Mouse Logic
        img_panel_w = int(self.window_width * 0.45)
        hist_panel_w = int(self.window_width * 0.55)

        # Shared state for mouse callback
        state = {
            'threshold': initial_threshold,
            'dragging': False,
            'offset_x': img_panel_w,   # X-coordinate where histogram starts
            'width': hist_panel_w      # Width of the histogram panel
        }

        # --- Mouse Callback Function ---
        def threshold_mouse_callback(event, x, y, flags, param):
            hist_x_start = param['offset_x']
            hist_w = param['width']
            
            # Helper: Map mouse X position to Threshold (0-255)
            def update_threshold_from_mouse(mouse_x):
                rel_x = mouse_x - hist_x_start
                val = int((rel_x / hist_w) * 255)
                param['threshold'] = max(0, min(255, val))

            # 1. Click to jump
            if event == cv2.EVENT_LBUTTONDOWN:
                if x >= hist_x_start: # Check if click is inside histogram
                    param['dragging'] = True
                    update_threshold_from_mouse(x)
            
            # 2. Drag to slide
            elif event == cv2.EVENT_MOUSEMOVE:
                if param['dragging']:
                    # Update even if mouse strays slightly outside panel while dragging
                    update_threshold_from_mouse(x)
            
            # 3. Release to stop
            elif event == cv2.EVENT_LBUTTONUP:
                param['dragging'] = False

        cv2.setMouseCallback(window_name, threshold_mouse_callback, state)
        
        while True:
            current_threshold = state['threshold'] # Read latest value from state

            # 3. Generate Mask
            # Same calls as _process_all_frames, so the preview shows exactly
            # the mask that batch processing will produce for this threshold.
            if clip_walls:
                # PROTRUSION: Clip everything to the RIGHT (keep left)
                binary_mask = self._segment_mask(test_image, current_threshold, clip_walls=True, limit_x_max=pipette_start_x)
                binary_mask = self._keep_closest_blob(binary_mask, pipette_start_x, is_protrusion=True)
            else:
                # BODY: right of the entrance, full height
                _, binary_mask = utils.generate_dual_masks(
                    test_image, pipette_start_x, current_threshold, current_threshold, self.params)
                binary_mask = self._keep_closest_blob(binary_mask, pipette_start_x, is_protrusion=False)
            
            # 4. Create Panels
            panel_height = self.window_height
            
            # Left: Image Overlay
            # In enhanced mode show the enhanced image, so the user judges the
            # mask against the signal that is actually thresholded.
            display_img = self._create_overlay_panel(
                test_image_8bit if enhanced_mode else test_image,
                binary_mask, pipette_start_x, clip_walls,
                width=img_panel_w, height=panel_height
            )
            
            # Right: Histogram
            hist_img = self._draw_histogram(
                roi_for_stats, current_threshold, 
                width=hist_panel_w, height=panel_height
            )
            
            # 5. Combine and Display
            combined_display = np.hstack((display_img, hist_img))
            
            # Short lines, drawn in the image panel only (below the image), so
            # the histogram stays clear.
            thr_label = f"Threshold {current_threshold}"
            if enhanced_mode:
                thr_label += f"  (~{utils.threshold_to_snr(current_threshold, self.params):.0f} sigma above bg)"
            overlay_lines = [thr_label]
            if enhanced_mode:
                fs = float(image_params.get('membrane_snr_full_scale', 40.0))
                cfg_fs = float(getattr(self, '_configured_full_scale', fs))
                overlay_lines.append(f"Scale: 255 = {fs:g} sigma" + (" (fitted)" if fs > cfg_fs else ""))
            overlay_lines.append("Drag the line | W/S +/-10 | A/D +/-1")
            if enhanced_mode:
                overlay_lines.append(
                    f"F: faint-cell smoothing ({image_params.get('membrane_denoise_sigma_along', 1.0):g} px)")
            overlay_lines.append("ENTER ok | B back | R restart | ESC stop")
            utils.add_text_overlay(combined_display, overlay_lines, max_width=img_panel_w, max_scale=0.65)
            cv2.imshow(window_name, combined_display)
            
            key = cv2.waitKey(30) & 0xFF
            if key == 13: cv2.destroyAllWindows(); return 'confirm', current_threshold
            if key == 27: cv2.destroyAllWindows(); return 'stop', None
            if key in (ord('r'), ord('R')): cv2.destroyAllWindows(); return 'restart', None
            if key in (ord('b'), ord('B'), 8): cv2.destroyAllWindows(); return 'back', None
            
            # Keyboard controls update the shared state
            if key in (ord('w'), ord('W')): state['threshold'] = min(255, current_threshold + 10)
            elif key in (ord('s'), ord('S')): state['threshold'] = max(0, current_threshold - 10)
            elif key in (ord('d'), ord('D')): state['threshold'] = min(255, current_threshold + 1)
            elif key in (ord('a'), ord('A')): state['threshold'] = max(0, current_threshold - 1)
            elif enhanced_mode and key in (ord('f'), ord('F')):
                levels = utils.MEMBRANE_SMOOTHING_LEVELS
                cur = float(image_params.get('membrane_denoise_sigma_along', levels[0]))
                nxt = next((l for l in levels if l > cur + 1e-6), levels[0])
                image_params['membrane_denoise_sigma_along'] = nxt
                if clip_walls:
                    self._fit_full_scale(test_image)
                test_image_8bit, roi_for_stats = _prepare()

    def _fit_full_scale(self, test_image: np.ndarray) -> None:
        """Set membrane_snr_full_scale for this trap from its brightness (never below the config value)."""
        image_params = self.params['image_processing']
        image_params['membrane_snr_full_scale'] = self._configured_full_scale
        image_params['membrane_snr_full_scale'] = utils.suggest_membrane_full_scale(test_image, self.params)
        logger.info("Membrane threshold scale: 255 = %g sigma (config %g)",
                    image_params['membrane_snr_full_scale'], self._configured_full_scale)

    # Visualization Helper Methods

    def _create_overlay_panel(self, image: np.ndarray, binary_mask: np.ndarray, pipette_start_x: int, clip_walls: bool, width: int, height: int) -> np.ndarray:
        """
        Helper to draw the cyan overlay for threshold selection.
        Returns an image formatted for the display window.
        """
        image_8u = utils.normalize_to_8bit(image)
        display_base = cv2.cvtColor(image_8u, cv2.COLOR_GRAY2BGR)
        
        # 1. Draw Threshold Mask (Dark Red)
        # This corresponds to 'ui_mask' in the palette
        mask_color = utils.get_ui_color('mask')
        overlay = np.zeros_like(display_base, dtype=np.uint8)
        overlay[binary_mask == 255] = mask_color
        blended = cv2.addWeighted(display_base, 0.7, overlay, 0.3, 0)
        
        # 2. Draw Pipette Line (Dark Blue)
        pip_color = utils.get_ui_color('pipette')
        safe_x = max(0, min(image.shape[1], int(pipette_start_x)))
        cv2.line(blended, (safe_x, 0), (safe_x, blended.shape[0]), pip_color, 2)
        
        # 3. Draw Wall Clip Lines (Medium Blue - Same as ROI/Guides)
        if clip_walls:
            guide_color = utils.get_ui_color('guide')
            h = blended.shape[0]
            margin = int(h * self.wall_clip_margin)
            if margin > 0:
                cv2.line(blended, (0, margin), (blended.shape[1], margin), guide_color, 1)
                cv2.line(blended, (0, h-margin), (blended.shape[1], h-margin), guide_color, 1)

        return utils.prepare_display_image(blended, width, height)

    def _draw_histogram(self, image: np.ndarray, threshold_line: int, width: int = 400, height: int = 500) -> np.ndarray:
        """
        Helper to draw an intensity histogram with a yellow line marking the current threshold.
        """
        hist_img = np.zeros((height, width, 3), dtype=np.uint8)
        
        if image is None or image.size == 0:
            cv2.putText(hist_img, "No Data", (10, height//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 1)
            return hist_img
            
        # Calculate histogram
        hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
        # Normalize to fit in the window height, leaving space for labels.
        # Bins 0 and 255 are excluded from the scaling: on the enhanced
        # membrane image all background is clipped to 0 (and bright cell to
        # 255), and those two spikes would otherwise flatten everything else.
        inner_max = float(hist[1:255].max()) if hist[1:255].size else 0.0
        scale = (height - 80) / inner_max if inner_max > 0 else 0.0
        hist = np.minimum(hist * scale, height - 80)
        
        # Draw gray histogram bars
        bin_w = width / 256
        for i in range(1, 256):
            pt1 = (int((i-1) * bin_w), height - 40 - int(hist[i-1]))
            pt2 = (int(i * bin_w), height - 40 - int(hist[i]))
            cv2.line(hist_img, pt1, pt2, (200, 200, 200), 2)
        
        # Draw threshold line 
        guide_color = utils.get_ui_color('guide')
        x_thresh = int(threshold_line * width / 255)
        cv2.line(hist_img, (x_thresh, 0), (x_thresh, height - 40), guide_color, 2)
        
        # label below the "Frequency" title, on the side of the line with room
        label = f"T={threshold_line}"
        lw_px = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
        lx = x_thresh + 6 if x_thresh + 6 + lw_px < width else x_thresh - 6 - lw_px
        utils.draw_ui_text(hist_img, label, (lx, 50), scale=0.6, color=guide_color)
        
        # Axis labels
        cv2.putText(hist_img, "Intensity (0-255)", (width//3, height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)
        cv2.putText(hist_img, "Frequency", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)
        
        return hist_img
    
    # =========================================================================
    #                       IMAGE PROCESSING LOGIC
    # =========================================================================

    def _segment_mask(self, image: np.ndarray, threshold: int, clip_walls: bool = True, limit_x_max: Optional[int] = None,
                      seed: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Creates a binary mask using the user-defined threshold.
        Applies specific cleaning logic based on GUV vs Cell mode.

        In GUV mode, thresholding is not used. The method branches early and
        calls the edge-based segmentation methods instead. The 'threshold'
        argument is accepted but ignored in that path.
        """
        guv_settings = self.params.get('guv_settings', {})
        is_guv = guv_settings.get('enable', False)

        # --- GUV EARLY EXIT ---
        # Threshold-based segmentation cannot reliably fill the hollow GUV
        # lumen, so we bypass the entire threshold path and delegate to the
        # edge-gradient methods. pip_x is taken from limit_x_max when
        # provided (protrusion mode), or from stored results (body mode).
        if is_guv:
            if limit_x_max is not None:
                pip_x = int(limit_x_max)
            elif hasattr(self, 'results') and 'pipette_start_x_used' in self.results:
                pip_x = int(self.results['pipette_start_x_used'])
            elif self.pipette_coords:
                pip_x = int(self.pipette_coords[0])
            else:
                h_img, w_img = utils.normalize_to_8bit(image).shape[:2]
                pip_x = w_img // 2
            if clip_walls:
                return self._segment_guv_protrusion_by_edges(image, pip_x)
            else:
                return self._segment_guv_body_by_edges(image, pip_x)

        # 1-2. Pre-processing + thresholding (user controlled).
        # Shared with utils.generate_dual_masks and the interactive preview so
        # all three see identical signal. With membrane_enhancement on this is
        # the background-referenced SNR image plus hole filling.
        binary = utils.threshold_membrane(image, threshold, self.params, seed)
        
        # 3. Geometric Constraints
        h, w = binary.shape
        if clip_walls:
            margin = int(h * self.wall_clip_margin) 
            if margin > 0:
                binary[:margin, :] = 0
                binary[h-margin:, :] = 0
        
        if limit_x_max is not None:
            safe_limit = max(0, min(w, limit_x_max))
            binary[:, safe_limit:] = 0
            
        # 4. Protrusion mode: strip thin vertical structures (channel-end
        #    edge, wall fragments). The protrusion is elongated horizontally,
        #    so an opening with a 1x5 horizontal kernel keeps it intact while
        #    removing lines narrower than 5 px that would otherwise merge with
        #    the protrusion tip.
        if clip_walls and utils.membrane_enhancement_enabled(self.params):
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))

        # 5. Mode-Specific Cleaning (Cell mode only — GUV is handled above)
        return self._clean_binary_mask(binary, pipette_x=limit_x_max if clip_walls else None)
        
    def _segment_guv_body_by_edges(self, image: np.ndarray, pip_x: int) -> np.ndarray:
        """
        Edge-gradient-based mask for the GUV body (region right of the pipette entrance).

        Why edges instead of threshold
        --------------------------------
        GUVs have a bright membrane ring with a hollow dark interior.
        A threshold captures only the ring pixels, and morphological closing
        can only bridge gaps up to the kernel radius — far too small for a
        GUV lumen that is typically 15–40 px across. Canny edge detection
        instead captures the membrane boundary as a stable gradient signal.
        That gradient is consistent frame-to-frame even when absolute pixel
        intensity drifts, which is the main source of mask inconsistency.

        After detecting edges, we:
          1. Close small ring gaps with a moderate kernel.
          2. Identify the best contour: largest area, good solidity, near the
             pipette entrance.
          3. Fill the convex hull of that contour → a smooth, solid GUV mask.

        The convex hull step is intentional: for a roughly spherical GUV,
        the hull equals the true boundary. For a slightly deformed one, the
        hull gives a clean mask that avoids jagged edge artefacts.

        Returns a full-frame binary mask (uint8, 0/255) with the GUV body
        region filled.
        """
        img_8bit = utils.normalize_to_8bit(image)
        gray = img_8bit if len(img_8bit.shape) == 2 else cv2.cvtColor(img_8bit, cv2.COLOR_BGR2GRAY)

        # Mild Gaussian blur to suppress pixel-level noise while preserving
        # the strong membrane gradient. We do NOT apply CLAHE here because
        # CLAHE locally brightens the dark hollow lumen, which can create
        # false edges inside the GUV interior.
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)

        h, w = blurred.shape
        margin = int(h * self.wall_clip_margin)

        # Crop to the body region (right of pipette entrance)
        body_crop = blurred[:, pip_x:].copy()
        body_h, body_w = body_crop.shape

        # ── Auto-Canny ──────────────────────────────────────────────────────
        # The "sigma trick": derive low and high thresholds from the median
        # pixel intensity in the body region. This adapts automatically to
        # varying illumination across experiments, removing the need for
        # manual threshold tuning.
        # sigma is read from guv_settings.canny_sigma in config/pipeline/defaults.yaml.
        roi_pixels = body_crop[margin:body_h - margin, :]
        valid_pixels = roi_pixels[roi_pixels > 0]
        median_val = float(np.median(valid_pixels)) if valid_pixels.size > 0 else 64.0
        sigma = float(self.params.get('guv_settings', {}).get('canny_sigma', 0.4))
        canny_low  = max(5,   int((1.0 - sigma) * median_val))
        canny_high = min(255, int((1.0 + sigma) * median_val))
        edges = cv2.Canny(body_crop, canny_low, canny_high)

        # Remove edges touching the top/bottom channel walls
        if margin > 0:
            edges[:margin, :]         = 0
            edges[body_h - margin:, :] = 0

        # ── Close ring gaps ──────────────────────────────────────────────────
        # A GUV membrane can have small discontinuities at the imaging limit.
        # An elliptical closing kernel bridges these without grossly expanding
        # the overall ring shape.
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_close)

        # ── Pick the best contour ────────────────────────────────────────────
        contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        body_mask = np.zeros((body_h, body_w), dtype=np.uint8)

        if contours:
            best_contour = None
            best_score   = -1.0

            for c in contours:
                area = cv2.contourArea(c)
                if area < self.min_area_threshold:
                    continue

                # Solidity tells us how round the contour is.
                # GUVs are round; debris and cell aggregates are jagged.
                hull      = cv2.convexHull(c)
                hull_area = cv2.contourArea(hull)
                solidity  = float(area) / hull_area if hull_area > 0 else 0.0

                # Centroid location
                M = cv2.moments(c)
                if M['m00'] == 0:
                    continue
                cx = M['m10'] / M['m00']   # x in body-crop coordinates
                cy = M['m01'] / M['m00']

                # Score: favour large area, high roundness, proximity to the
                # pipette entrance (small cx), and vertical centring.
                dist_penalty = cx + abs(cy - h / 2.0)
                score = (area * (solidity ** 2)) / (dist_penalty + 10.0)

                if score > best_score:
                    best_score   = score
                    best_contour = c

            if best_contour is not None:
                # Fill the convex hull of the winning contour.
                # The outer boundary of the closed edge-ring encloses
                # the entire GUV (ring + hollow interior), so filling it
                # produces a solid disk matching the GUV outer diameter.
                hull = cv2.convexHull(best_contour)
                cv2.drawContours(body_mask, [hull], -1, 255, cv2.FILLED)

        # ── Rebuild full-frame mask ──────────────────────────────────────────
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[:, pip_x:] = body_mask
        return full_mask

    def _segment_guv_protrusion_by_edges(self, image: np.ndarray, pip_x: int) -> np.ndarray:
        """
        Edge-gradient-based mask for the GUV protrusion (region left of the
        pipette entrance, i.e. the membrane tongue inside the aspiration channel).

        The protrusion region is spatially constrained by the channel walls, so
        the problem is simpler than the body. The membrane forms a curved cap
        that opens to the right at the pipette entrance. We:
          1. Detect edges via auto-Canny.
          2. Apply a horizontally-biased closing kernel (channel is wide, not tall).
          3. Seal the right edge to close the open "C" shape into a "D".
          4. Fill the largest enclosed contour.

        Returns a full-frame binary mask (uint8, 0/255) with the protrusion
        region filled.
        """
        img_8bit = utils.normalize_to_8bit(image)
        gray = img_8bit if len(img_8bit.shape) == 2 else cv2.cvtColor(img_8bit, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)

        h, w = blurred.shape
        margin = int(h * self.wall_clip_margin)

        # Crop to the protrusion region (left of pipette entrance)
        prot_crop = blurred[:, :pip_x].copy()
        prot_h, prot_w = prot_crop.shape

        # ── Auto-Canny (same adaptive logic as the body method) ──────────────
        roi_pixels  = prot_crop[margin:prot_h - margin, :]
        valid_pixels = roi_pixels[roi_pixels > 0]
        median_val  = float(np.median(valid_pixels)) if valid_pixels.size > 0 else 64.0
        sigma = float(self.params.get('guv_settings', {}).get('canny_sigma', 0.4))
        canny_low  = max(5,   int((1.0 - sigma) * median_val))
        canny_high = min(255, int((1.0 + sigma) * median_val))
        edges = cv2.Canny(prot_crop, canny_low, canny_high)

        # Remove wall-touching edges
        if margin > 0:
            edges[:margin, :]          = 0
            edges[prot_h - margin:, :] = 0

        # ── Close with a horizontally-biased kernel ──────────────────────────
        # The membrane inside the channel runs primarily left-right, so a
        # wider-than-tall rectangle bridges horizontal gaps better.
        kernel_prot = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_prot)

        # ── Seal the pipette entrance edge ───────────────────────────────────
        # The protrusion opens to the right at x = pip_x.
        # Drawing a vertical line at the right edge of this crop closes the
        # "C" shape into a "D", allowing contour fill to work correctly.
        cv2.line(closed, (prot_w - 1, 0), (prot_w - 1, prot_h - 1), 255, 2)

        # ── Fill the largest enclosed contour ────────────────────────────────
        prot_mask = self._keep_largest_contour(closed, min_area=30, fill=True)

        # ── Rebuild full-frame mask ──────────────────────────────────────────
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[:, :pip_x] = prot_mask
        return full_mask


    def _keep_largest_contour(self, mask: np.ndarray, min_area: int, fill: bool) -> np.ndarray:
        """Helper to keep only the largest valid object and optionally fill it."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(mask)
        
        if not contours:
            return out
            
        # Find largest contour
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < min_area:
            return out
            
        # Draw (Fill or Outline)
        if fill:
            cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)
        else:
            cv2.drawContours(out, [c], -1, 255, thickness=1)
            
        return out
    
    def _clean_binary_mask(self, binary_mask: np.ndarray, pipette_x: Optional[int] = None) -> np.ndarray:
        """
        Standard morphological cleaning for non-GUV cells.
        pipette_x (protrusion mode) protects blobs that span from the left
        border to the pipette entrance from the left-border removal.
        """
        # --- Step 1: Remove tiny specks (noise) ---
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
        filtered = np.zeros_like(binary_mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= self.min_area_threshold:
                filtered[labels == i] = 255

        # --- Step 2: Morphological close (bridges small gaps) ---
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        filled = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, kernel_close)

        # --- Step 3: Remove any blob touching the left image border ---
        # ...unless it also reaches the pipette entrance: that is a protrusion
        # long enough to fill the channel (or touching the faint vertical
        # structure at the channel end), not a wall artefact.
        cleaned = self._remove_left_border_objects(filled, keep_if_reaches_x=pipette_x)

        # --- Step 4: Final gentle cleanup ---
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)

        return opened

    def _keep_largest_blob(self, binary_mask: np.ndarray) -> np.ndarray:
        """Return a mask containing only the single largest white blob.

        After the large morphological close in GUV mode, the image may still contain
        multiple white blobs: the fused GUV ring (large) and background fluorescence
        remnants (small). This function finds the blob with the most pixels and
        returns a mask with only that blob — everything else is zeroed out.

        If the input mask is completely empty (no white pixels at all), the function
        returns a zero mask rather than crashing, so the pipeline handles missing GUVs
        gracefully.
        """
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)

        if num_labels <= 1:
            # num_labels == 1 means only the background label exists — mask is empty.
            return np.zeros_like(binary_mask)

        # stats has one row per label. Column CC_STAT_AREA holds pixel count.
        # We skip label 0 (background) by starting the search from index 1.
        # np.argmax finds the index of the largest value; +1 shifts back to label space.
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

        output = np.zeros_like(binary_mask)
        output[labels == largest_label] = 255
        return output

    def _keep_closest_blob(self, binary_mask: np.ndarray, pipette_x: int, is_protrusion: bool) -> np.ndarray:
        """Retains only the blob that belongs to the cell being tracked.

        For the protrusion (left of pipette):
            Keeps the blob whose right edge is closest to pipette_x.
            No further guard needed — debris is already removed by min_area_threshold.

        For the body (right of pipette):
            Uses a two-pass entrance-proximity strategy.

            Physical basis:
                generate_dual_masks zeros every pixel left of pipette_x, so every
                blob in the body mask starts at x >= pipette_x.  The trapped cell is
                held against the pipette entrance by aspiration pressure, so its left
                edge is always within a few pixels of pipette_x (0–3 px typically, up
                to ~5 px after morphological processing).  A passing cell behind it
                is spatially separated by at least one full cell diameter — at 20×
                that is ≥ 30 px, at 10× ≥ 16 px.

            Pass 1 (preferred):
                Keep the largest-area blob whose left-edge bounding box is within
                max_body_entrance_gap_px of pipette_x.  Because the gap threshold
                represents a physical distance in the microfluidic device geometry —
                not a cell-size property — the same value works regardless of
                objective.  8 px (~2.5 µm at 20×, ~5 µm at 10×) is always much
                smaller than one cell diameter, yet always larger than the maximum
                morphological erosion at the left edge.

            Pass 2 (fallback):
                If no blob passes Pass 1 (e.g. cell not yet fully seated at entry),
                fall back to the nearest-left-edge blob so the mask is never empty.

            Why this is better than the centroid-distance approach:
                Centroid distance is proportional to cell size.  Any threshold in
                pixels needs manual re-tuning when the objective changes (cell appears
                larger → centroid further from entrance → needs a bigger threshold).
                max_body_entrance_gap_px is a device constant and never needs changing.
        """
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
        out = np.zeros_like(binary_mask)

        if num_labels <= 1:
            return out

        # The entrance gap tolerance is a device-geometry constant, not a cell-size
        # parameter.  Default 8 px survives morphological erosion at the left edge
        # and is always far smaller than a passing cell's separation distance.
        max_entrance_gap = self.params.get('image_processing', {}).get(
            'max_body_entrance_gap_px', 8
        )

        if is_protrusion:
            # ── Protrusion: right edge closest to pipette_x ───────────────────
            min_dist   = float('inf')
            best_label = -1
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] < self.min_area_threshold:
                    continue
                edge_x = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]
                dist = abs(pipette_x - edge_x)
                if dist < min_dist:
                    min_dist   = dist
                    best_label = i

        else:
            # ── Body pass 1: largest blob touching the entrance ───────────────
            best_label = -1
            best_area  = -1
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] < self.min_area_threshold:
                    continue
                edge_x = stats[i, cv2.CC_STAT_LEFT]
                if abs(edge_x - pipette_x) > max_entrance_gap:
                    continue          # not at the entrance → passing cell or debris
                area = stats[i, cv2.CC_STAT_AREA]
                if area > best_area:
                    best_area  = area
                    best_label = i

            # ── Body pass 2: fallback when nothing touches the entrance ───────
            if best_label == -1:
                min_dist = float('inf')
                for i in range(1, num_labels):
                    if stats[i, cv2.CC_STAT_AREA] < self.min_area_threshold:
                        continue
                    edge_x = stats[i, cv2.CC_STAT_LEFT]
                    dist = abs(pipette_x - edge_x)
                    if dist < min_dist:
                        min_dist   = dist
                        best_label = i

        if best_label != -1:
            out[labels == best_label] = 255

        return out

    def _cut_protrusion_leak(self, mask: np.ndarray, snr: np.ndarray, pipette_x: int) -> np.ndarray:
        """
        Cut a protrusion mask that leaks along the channel to the edge of the box.

        Faint signal in the channel ahead of the protrusion (out-of-focus light,
        debris) can sit at the threshold; in frames where it crosses it, the
        mask runs on to the left edge of the box and the length jumps to the box
        length. Only then (mask within roi_edge_margin_px + 2 of the left edge)
        the mask is profiled along the channel from the entrance (mean
        signal-to-noise of the masked pixels per column) and cut at the first
        stretch of >= 3 columns below protrusion_leak_fraction x the protrusion's
        level (median of the profile over the half of the mask nearest the
        entrance). A protrusion that really reaches the edge stays bright all
        the way and is not cut (the 'left ROI' exit then applies); masks that
        end inside the box, including thin dim tips, are never touched.

        `snr` must be the unclipped image (utils.membrane_snr_image): on the
        8-bit enhanced image a bright protrusion saturates at 255 while every
        masked pixel is >= the threshold, so the ratio could never drop below
        threshold/255 and high thresholds disabled the cut.
        """
        frac = float(self.params.get('image_processing', {}).get('protrusion_leak_fraction', 0.4))
        pip = int(pipette_x)
        if frac <= 0 or pip <= 4 or not mask[:, :pip].any():
            return mask
        edge_px = int(round(float(self.params.get('rupture_detection', {}).get('roi_edge_margin_px', 3)))) + 2
        if not mask[:, :edge_px + 1].any():
            return mask                     # ends inside the box: no leak to cut
        m = mask[:, :pip] > 0
        cols = np.where(m.any(axis=0))[0]
        left, right = int(cols.min()), int(cols.max())
        counts = m.sum(axis=0)
        sig = np.asarray(snr, dtype=float)[:, :pip]
        prof = np.zeros(pip, dtype=float)
        has = counts > 0
        prof[has] = (sig * m).sum(axis=0)[has] / counts[has]
        half = left + (right - left) // 2
        near = prof[half:right + 1][counts[half:right + 1] > 0]
        if near.size < 3:
            return mask
        level = float(np.median(near))
        if level <= 0:
            return mask
        low = prof < frac * level
        run = 0
        for x in range(right, left - 1, -1):
            if low[x]:
                run += 1
                if run >= 3:
                    cut = x + run          # first column after the low stretch, towards the entrance
                    out = mask.copy()
                    out[:, :cut] = 0
                    # keep only what is still connected to the entrance side
                    return self._keep_closest_blob(out, pip, is_protrusion=True) if out.any() else out
            else:
                run = 0
        return mask

    def _fill_convex_hulls(self, binary_mask: np.ndarray) -> np.ndarray:
        """Replace each white blob with its convex hull, painted solid.

        A convex hull is the smallest convex polygon that contains all pixels of a blob.
        Visually: imagine stretching a rubber band around all the white pixels — the shape
        it forms is the convex hull.

        Why convex hull instead of contour fill?
        When a GUV membrane ring is only partially detected (broken arcs), each arc is a
        separate blob. 'findContours' traces around each arc individually, so filling by
        contour only fills each tiny arc-shaped region. The convex hull of the same arc,
        however, spans from one end to the other, which — when the arcs together form
        most of a circle — produces a filled disc.

        Steps:
            1. Find every connected white blob using connectedComponentsWithStats.
            2. Collect the pixel coordinates of each blob.
            3. Compute the convex hull of those coordinates.
            4. Draw the hull as a solid filled polygon onto a blank output canvas.
        """
        output = np.zeros_like(binary_mask)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)

        for i in range(1, num_labels):  # skip label 0 (background)
            # Get the (x, y) pixel coordinates of all pixels belonging to this blob.
            # np.column_stack combines two 1-D arrays into an Nx2 array of [x, y] pairs.
            # cv2.convexHull expects points in this shape.
            ys, xs = np.where(labels == i)
            if len(xs) < 3:
                # A convex hull needs at least 3 points to form a polygon.
                # Fewer points means a dot or a line — just keep it as-is.
                output[ys, xs] = 255
                continue

            points = np.column_stack((xs, ys))     # shape: (N, 2)
            hull = cv2.convexHull(points)          # shape: (M, 1, 2)

            # Draw the convex hull polygon as a solid filled shape.
            cv2.fillConvexPoly(output, hull, color=255)

        return output

    def _remove_left_border_objects(self, binary_image: np.ndarray,
                                    keep_if_reaches_x: Optional[int] = None) -> np.ndarray:
        """
        Removes blobs touching the left edge of the image (wall/border artifacts).

        The trick: OpenCV's floodFill needs a seed pixel that is already foreground (255)
        to spread and paint things background (0). Rather than iterating the actual
        image border (which might be background), we *pad* a 1-pixel-wide foreground
        column onto the left edge. This guarantees every left-border pixel is 255,
        so floodFill can reach and erase any blob that touches the true edge.
        The padding column is then stripped before returning.

        Why not just zero-out the left column directly? That would only delete the
        border pixel itself, not the entire connected blob attached to it.
        """
        if keep_if_reaches_x is not None:
            # Keep border-touching blobs whose right edge reaches the pipette
            # entrance: that is the protrusion itself, filling the channel.
            n, labels, stats, _ = cv2.connectedComponentsWithStats(binary_image)
            out = binary_image.copy()
            gap = int(self.params.get('image_processing', {}).get('max_body_entrance_gap_px', 8))
            for i in range(1, n):
                x, _, bw, _, _ = stats[i]
                if x == 0 and x + bw < keep_if_reaches_x - gap:
                    out[labels == i] = 0
            return out

        padded = np.pad(binary_image, ((0, 0), (1, 0)), mode='constant', constant_values=255)
        h, w = padded.shape
        mask = np.zeros((h + 2, w + 2), np.uint8)
        for y in range(h):
            if padded[y, 0] == 255:
                cv2.floodFill(padded, mask, (0, y), 0)
        return padded[:, 1:]

    def _refine_edge_subpixel(self, image: np.ndarray, int_edge_x: int, stat_entry: np.ndarray, search_window: int = 10) -> float:
        """
        Place the protrusion tip on the centre-line intensity profile.

        The intensity profile is taken along a narrow strip through the centre of
        the protrusion. Two levels are measured on it:
          * background: median of the channel ahead of the mask edge
            (edge-30 .. edge-3), with its noise sigma estimated from the
            pixel-to-pixel differences (so the channel-end edge or a wall
            fragment in that window does not inflate it);
          * protrusion: median of the first ~10 px inside the mask (edge+2 ..
            edge+12), i.e. past the dim margin that sits right at the threshold.
        The tip is where the profile drops to background + tip_level_fraction x
        (protrusion - background) (default 0.25, so the dim end of a tapering
        tip is still counted; at least 3 sigma above background), found by
        walking from inside the protrusion towards the channel and stopping at
        the first column below that level, then interpolating linearly.

        Why not the minimum of the window and the last 5 mask columns (the
        previous version)? On a dim tip in a faintly lit channel the minimum is
        the darkest pixel at the box edge and the last mask columns are at the
        threshold, so the half level fell inside the background noise; the
        rightmost sub-level pixel then sat anywhere up to 15 px ahead of the
        mask and the tip jumped between near-identical frames (Trap 1 after
        the pulse, Trap 3).

        The mask edge is returned unchanged when the contrast is too low, when
        there is too little channel ahead to measure the background (mask at the
        box edge), or when the crossing lies more than max_tip_refinement_px
        beyond the mask edge.
        """
        h, w = image.shape
        y_top = stat_entry[cv2.CC_STAT_TOP]
        y_height = stat_entry[cv2.CC_STAT_HEIGHT]
        center_y = y_top + y_height / 2.0

        # Narrow horizontal strip through the centre of the protrusion
        keep_height = max(1, int(y_height * 0.30))
        y_start = max(0, int(center_y - keep_height // 2))
        y_end = min(h, int(center_y + keep_height // 2 + 1))
        profile = np.mean(np.asarray(image[y_start:y_end, :], dtype=np.float64), axis=0)
        if profile.size == 0:
            return float(int_edge_x)

        edge = int(int_edge_x)
        # Background: the channel ahead of the mask
        a0, a1 = max(0, edge - 30), edge - 3
        if a1 - a0 < 5:
            return float(edge)
        ahead = profile[a0:a1]
        bg = float(np.median(ahead))
        dd = np.diff(ahead)
        sigma = 1.4826 * float(np.median(np.abs(dd - np.median(dd)))) / np.sqrt(2.0)
        # Protrusion level: just inside the mask, past its dim margin
        i0, i1 = edge + 2, min(w, edge + 12)
        if i1 - i0 < 3:
            return float(edge)
        obj = float(np.median(profile[i0:i1]))
        if obj - bg < max(3.0, 4.0 * sigma):
            return float(edge)   # contrast too low to place a crossing
        ip = self.params.get('image_processing', {})
        level_frac = float(ip.get('tip_level_fraction', 0.25))
        level = max(bg + level_frac * (obj - bg), bg + 3.0 * sigma)

        # Start inside the protrusion (above the level), walk towards the channel
        s = i0
        while s < i1 and profile[s] < level:
            s += 1
        if s >= i1:
            return float(edge)
        max_out = float(ip.get('max_tip_refinement_px', 15.0))
        lim = max(0, int(np.floor(edge - max_out)))
        x = s
        while x - 1 >= lim and profile[x - 1] >= level:
            x -= 1
        if x - 1 < lim:
            # still above the level max_out px beyond the mask: signal in the
            # channel ahead, not the tip -> keep the mask edge
            return float(edge)
        v0, v1 = profile[x - 1], profile[x]
        frac = (level - v0) / (v1 - v0) if v1 != v0 else 0.5
        return float(min(max(x - 1 + frac, 0.0), float(w)))

    def _old_protrusion_still_present(self, i: int, ref_len_px: float, new_len_px: float,
                                      pipette_x: int) -> bool:
        """
        Is the earlier, longer protrusion still visible in frame i beyond the new mask edge?

        A length drop to under half its recent level is read as a cell change
        (the cell passed through, a new one arrived). The same drop happens when
        the far end of the protrusion dims below the threshold (bleaching, or
        after the pulse) while the cell stays put (Trap 7). The two differ in
        the channel where the old protrusion was: after a real cell change it
        is background, after dimming it still carries membrane signal.

        Compares, on the centre-line SNR profile, the stretch between the new
        and the old tip ("gap") with the channel just ahead of the old tip.
        Returns True when the gap is at least 3 noise units and 20 % of the
        protrusion's own contrast above that background. Returns False (accept
        the cell change) whenever it cannot be judged: no image or masks, or no
        room ahead of the old tip.
        """
        if not (0 <= i < len(self.roi_images)) or self.roi_images[i] is None:
            return False
        fm = self.results.get('frame_masks', [])
        # protrusion rows from the last frame before the drop that has a mask
        rows = None
        for j in range(i - 1, max(-1, i - 8), -1):
            if j < len(fm) and fm[j][0] is not None and fm[j][0].any():
                ys = np.where(fm[j][0].any(axis=1))[0]
                rows = (int(ys.min()), int(ys.max()) + 1)
                break
        if rows is None:
            return False
        t_win = int(self.params.get('image_processing', {}).get('membrane_temporal_window', 3))
        img = (utils.temporal_median_frame(self.roi_images, i, t_win)
               if utils.membrane_enhancement_enabled(self.params) and t_win > 1
               else self.roi_images[i])
        snr = (utils.membrane_snr_image(img, self.params)
               if utils.membrane_enhancement_enabled(self.params)
               else np.asarray(utils.prepare_membrane_for_threshold(img, self.params), np.float32))
        y0, y1 = rows
        cy, half = (y0 + y1) / 2.0, max(1.0, 0.15 * (y1 - y0))
        band = snr[max(0, int(cy - half)):int(np.ceil(cy + half)) + 1, :]
        if band.size == 0:
            return False
        profile = np.median(band, axis=0)
        old_tip = int(round(pipette_x - ref_len_px))
        new_tip = int(round(pipette_x - new_len_px))
        a0, a1 = old_tip - 16, old_tip - 4          # channel ahead of the old tip
        g0 = old_tip + int(0.2 * (new_tip - old_tip)) + 2
        g1 = new_tip - int(0.2 * (new_tip - old_tip)) - 1   # inner part of the gap
        p0, p1 = new_tip + 2, min(int(pipette_x), new_tip + 12)   # remaining protrusion
        if a0 < 0 or g1 - g0 < 3 or p1 - p0 < 2:
            return False
        bg = float(np.median(profile[a0:a1]))
        gap = float(np.median(profile[g0:g1]))
        obj = float(np.median(profile[p0:p1]))
        if utils.membrane_enhancement_enabled(self.params):
            noise = 1.0
        else:
            ahead = profile[a0:a1]
            noise = max(1.0, 1.4826 * float(np.median(np.abs(np.diff(ahead)))) / np.sqrt(2.0))
        return (gap - bg) >= max(3.0 * noise, 0.2 * (obj - bg))

    def _process_all_frames(self, pipette_start_x: int, threshold: int) -> None:
        """
        Loops through frames to calculate Protrusion Length (Membrane Channel).
        """
        # Updated to extract scale factor using proper nesting
        scale_factor = self.params.get('experiment_parameters', {}).get('scale_factor', 0.629)
        protrusion_px_list = []
        downstream_int_list = []

        # Small causal buffer used to compute a running median of protrusion length
        # specifically for positioning the haze monitoring window.
        #
        # Why do this at all?
        # tip_x = pipette_start_x - protrusion_len_px.  When smoothing is off,
        # the raw per-frame length can jump ±1–2 px from noise alone (visible as
        # the zig-zag in the length trace).  Because the haze window is anchored
        # to tip_x, those jumps physically move the sampling region each frame,
        # creating artificial intensity spikes that corrupt rupture detection.
        # A 3-frame causal running median damps that jitter without introducing
        # a lag that would matter for detection (rupture events are at least
        # 2–3 frames wide).  The stored protrusion_lengths_px is still the raw
        # unsmoothed value — this buffer only affects where the haze box sits.
        _tip_buf: List[float] = []
        _TIP_BUF_N = 3

        # Temporal median of the membrane frames, used ONLY to build the masks
        # (and the tip's sub-pixel refinement). Segmenting each frame on its own
        # lets noise at the threshold make the tip jitter and lets single-frame
        # transients count; a 3-frame median removes both. Intensity readouts
        # (rupture haze here, dye/actin downstream) still use the raw frame.
        # Per frame: does the protrusion mask reach the left ROI edge? (used for
        # the "tip left the ROI" exit; the sub-pixel length is not reliable at
        # the border, so the mask itself is checked)
        edge_margin_px = int(round(float(self.params.get('rupture_detection', {}).get('roi_edge_margin_px', 3))))
        tip_at_edge: List[bool] = []

        t_win = int(self.params.get('image_processing', {}).get('membrane_temporal_window', 3))
        use_temporal = utils.membrane_enhancement_enabled(self.params) and t_win > 1

        # Kymograph tip tracking (see mfae/membrane/kymo_tip.py): per frame the
        # channel lumen rows of the signal image left of the entrance, and where
        # the protrusion mask sits in them; the tip is tracked after the loop.
        ip_cfg = self.params.get('image_processing', {})
        use_kymo_tip = (ip_cfg.get('tip_tracking', 'mask') == 'kymograph'
                        and not self.params.get('guv_settings', {}).get('enable', False))
        kymo_bands: List[Optional[np.ndarray]] = []
        kymo_rows: List[Tuple[float, float]] = []      # (centre row, height) of the mask
        kymo_m = 0

        prev_mask = None
        for i, image in enumerate(self.roi_images):
            if image is None:
                prev_mask = None
                protrusion_px_list.append(0); downstream_int_list.append(0)
                self.results['protrusion_area_um2'].append(0.0)
                self.results['body_area_um2'].append(0.0)
                self.results['total_area_um2'].append(0.0)
                self.results['linear_size_prot_um'].append(0.0)
                self.results['linear_size_body_um'].append(0.0)
                self.results['linear_size_total_um'].append(0.0)
                self.results['volume_prot_um3'].append(0.0)
                self.results['volume_body_um3'].append(0.0)
                self.results['volume_total_um3'].append(0.0)
                self.results['body_solidity'].append(0.0)     
                self.results['debug_images'].append(None)
                self.results['detection_confidence'].append(0.0)
                self.results['frame_masks'].append((None, None))
                tip_at_edge.append(False)
                if use_kymo_tip:
                    kymo_bands.append(None)
                continue

            image_8bit = utils.normalize_to_8bit(image)
            gray_image = image_8bit if len(image_8bit.shape) == 2 else cv2.cvtColor(image_8bit, cv2.COLOR_BGR2GRAY)
            raw_image = image
            if use_temporal:
                image = utils.temporal_median_frame(self.roi_images, i, t_win)
                mask_gray = utils.normalize_to_8bit(image)
            else:
                mask_gray = gray_image
            
            # 1. GENERATE MASKS & PROTRUSION DETECTION
            thr_prot = self.results.get('threshold_prot', threshold)
            # Use None-safe fallback: dict.get() does not trigger the default when the
            # key exists but holds None, so we check explicitly instead of using 'or'.
            _stored_body = self.results.get('threshold_body')
            thr_body = _stored_body if _stored_body is not None else threshold

            guv_settings = self.params.get('guv_settings', {})
            is_guv = guv_settings.get('enable', False)

            # A) Generate masks for cell body, protrusion, and total cell.
            if is_guv:
                mask_body_standard = self._segment_guv_body_by_edges(image, pipette_start_x)
                mask_prot          = self._segment_guv_protrusion_by_edges(image, pipette_start_x)
            else:
                # previous frame's cell seeds this one, so a fading cell is followed
                _, mask_body_standard = utils.generate_dual_masks(image, pipette_start_x, thr_prot, thr_body,
                                                                  self.params, seed=prev_mask)
                mask_prot = self._segment_mask(image, thr_prot, clip_walls=True, limit_x_max=pipette_start_x,
                                               seed=prev_mask)

            # Filter out debris by strictly keeping the blob nearest the entrance
            mask_prot = self._keep_closest_blob(mask_prot, pipette_start_x, is_protrusion=True)
            snr_img = None
            if not is_guv and utils.membrane_enhancement_enabled(self.params):
                snr_img = utils.membrane_snr_image(image, self.params)
                mask_prot = self._cut_protrusion_leak(mask_prot, snr_img, pipette_start_x)
            if use_kymo_tip:
                sig_img = snr_img if snr_img is not None else np.asarray(mask_gray, dtype=np.float32)
                hh = sig_img.shape[0]
                kymo_m = int(hh * self.wall_clip_margin)
                pip_c = max(1, min(sig_img.shape[1], int(pipette_start_x)))
                kymo_bands.append(np.asarray(sig_img[kymo_m:hh - kymo_m, :pip_c], dtype=np.float32))
                ys = np.where(mask_prot[kymo_m:hh - kymo_m, :pip_c].any(axis=1))[0]
                if ys.size:
                    kymo_rows.append(((ys.min() + ys.max()) / 2.0, float(ys.max() - ys.min() + 1)))
            mask_body_standard = self._keep_closest_blob(mask_body_standard, pipette_start_x, is_protrusion=False)

            mask_total = cv2.bitwise_or(mask_prot, mask_body_standard)
            prev_mask = mask_total
            
            # Measure length and area
            protrusion_len_px, _ = self._measure_protrusion_from_mask(mask_prot, pipette_start_x, mask_gray)
            protrusion_px_list.append(protrusion_len_px)
            tip_at_edge.append(bool(mask_prot[:, :edge_margin_px + 1].any()))
            
            # Measure Morphology (Total Area & Body Solidity) using the un-erased body mask
            (a_prot, a_body, a_tot,
             ls_prot, ls_body, ls_tot,
             vol_prot, vol_body, vol_tot,
             solidity) = self._calculate_morphology(mask_prot, mask_body_standard, mask_total)
            self.results['protrusion_area_um2'].append(a_prot)
            self.results['body_area_um2'].append(a_body)
            self.results['total_area_um2'].append(a_tot)
            self.results['linear_size_prot_um'].append(ls_prot)
            self.results['linear_size_body_um'].append(ls_body)
            self.results['linear_size_total_um'].append(ls_tot)
            self.results['volume_prot_um3'].append(vol_prot)
            self.results['volume_body_um3'].append(vol_body)
            self.results['volume_total_um3'].append(vol_tot)
            self.results['body_solidity'].append(solidity)
            
            # Measure Rupture Intensity
            # Use a 3-frame running median of protrusion length to position the
            # haze window, instead of the raw (noisy) per-frame value.
            # See the _tip_buf initialisation above for a full explanation.
            _tip_buf.append(protrusion_len_px)
            if len(_tip_buf) > _TIP_BUF_N:
                _tip_buf.pop(0)
            tip_x = pipette_start_x - float(np.median(_tip_buf))
            downstream_int_list.append(self._measure_downstream_intensity(gray_image, tip_x, pipette_start_x))
            
            # 3. DEBUG VISUALIZATION
            debug_image = self._create_debug_visualization(raw_image, mask_prot, pipette_start_x, protrusion_len_px)
            self.results['debug_images'].append(debug_image)
            self.results['detection_confidence'].append(1.0 if protrusion_len_px > 0 else 0.0)
            self.results['frame_masks'].append((mask_prot, mask_body_standard))

        if ip_cfg.get('body_temporal_check', True) and not self.params.get('guv_settings', {}).get('enable', False):
            self._trim_merged_body_masks()

        # Mask-based lengths decide WHEN a cell is there (entry, exit, cell
        # changes, below). With tip_tracking: kymograph the tip position inside
        # the analysed cell is replaced afterwards, see the end of this method.
        self.results['protrusion_lengths_mask_px'] = list(protrusion_px_list)

        # Post-Processing: spikes, then (optional) smoothing
        r_cfg_spk = self.params.get('rupture_detection', {})
        self.results['protrusion_lengths_raw_px'] = list(protrusion_px_list)
        protrusion_px_list, spikes = self._remove_length_spikes(
            protrusion_px_list,
            window=int(r_cfg_spk.get('spike_filter_window', 7)),
            min_jump_px=float(r_cfg_spk.get('spike_filter_min_jump_um', 2.0)) / max(scale_factor, 1e-9),
            n_mad=float(r_cfg_spk.get('spike_filter_n_mad', 3.0)))
        self.results['spike_removed'] = spikes
        for i, s in enumerate(spikes):
            if s and i < len(tip_at_edge):
                tip_at_edge[i] = False      # a one-off leak to the box edge, not the tip leaving
        if any(spikes):
            logger.debug("%s: %d length spike(s) replaced by the local median.",
                         getattr(self, 'trap_label', 'trap'), int(sum(spikes)))
        if self.params.get('rupture_detection', {}).get('enable_smoothing', True):
            self.results['protrusion_lengths_px'] = self._simple_smoothing_filter(protrusion_px_list)
        else:
            self.results['protrusion_lengths_px'] = protrusion_px_list
        
        # --- CONVERT TO MICRONS BEFORE ENTRY/EXIT DETECTION ---
        self.results['protrusion_lengths_um'] = [p * scale_factor for p in self.results['protrusion_lengths_px']]
        
        # --- ENTRY AND EXIT SYNCHRONIZATION ---
        protrusions = self.results['protrusion_lengths_um']
        _r_params_entry = self.params.get('rupture_detection', {})
        entry_thresh = _r_params_entry.get('entry_protrusion_threshold_um', 0.5)
        exit_thresh  = _r_params_entry.get('exit_protrusion_threshold_um', 0.5)
        exit_ratio   = _r_params_entry.get('exit_drop_ratio', 0.2)

        # -----------------------------------------------------------------
        # Entry guard: two conditions that are BOTH cell-size-independent.
        #
        # CONDITION 1 — protrusion is NOT clamped at the ROI boundary.
        #   When the protrusion tip is at or beyond the far end of the
        #   protrusion ROI, the measurement simply reports "ROI width" as
        #   the length.  Debris that occupies the full channel (seen in
        #   traps #5, #6, #10, #11 as a flat line at 40 µm) produces this
        #   clamped reading continuously, whereas a real protrusion is
        #   always well inside the ROI (5–15 µm for typical cells).
        #   The ceiling is derived from the configured channel length so
        #   that it adapts automatically if you change the device geometry.
        channel_len_um = self.params.get('model_parameters', {}).get('channel_length_um', 40.0)
        # A safety margin of 10 % gives tolerance for sub-pixel rounding.
        # Any protrusion ≥ this value is treated as "tracking failed / clamped".
        max_valid_prot_um = channel_len_um * _r_params_entry.get('entry_max_prot_fraction', 0.9)

        # CONDITION 2 — a cell body is present at the entrance.
        #   This gates out the minority case where short debris or a cell
        #   fragment happens to produce a non-clamped protrusion reading
        #   without an actual cell sitting at the entrance.
        #   The threshold here is intentionally LOW — it is NOT a cell-size
        #   discriminator.  It is only a noise floor: a segmented object
        #   occupying fewer than ~10 µm² is likely an image artefact, not
        #   a cell body (even the smallest mammalian cells exceed 30 µm²).
        #   Cell size variation is irrelevant because any real body, large
        #   or small, vastly exceeds this floor.
        entry_body_noise_floor_um2 = _r_params_entry.get('entry_body_area_min_um2', 10.0)
        body_areas = self.results.get('body_area_um2', [])

        # CONDITION 3 — entry must be SUSTAINED for N consecutive frames.
        #
        #   A cell briefly touching the entrance (transient contact, pre-entry
        #   debris, passing cell) can pass conditions 1 and 2 for 1–2 frames
        #   before the protrusion collapses back to 0.  A cell that genuinely
        #   seats itself takes several frames to decelerate and stabilise.
        #   Requiring N consecutive valid frames filters these brief contacts
        #   without imposing any cell-size dependency.
        entry_sustained_n = _r_params_entry.get('entry_confirmed_frames', 3)

        # 1-3. Cells: a trap can hold several cells during a recording (one
        #      passes through the channel, the next arrives). Each cell is a
        #      segment entry..exit; the one in the trap at the pulse (or, without
        #      a pulse, the longest-tracked one) is analysed.
        p_idx = self._resolve_pulse_frame_idx()
        r_cfg = self.params.get('rupture_detection', {})
        pulse_blanking = r_cfg.get('pulse_exit_blanking_frames', 5)
        blanked_frames = (set(range(max(0, p_idx - 1), p_idx + pulse_blanking + 1))
                          if p_idx is not None else set())
        exit_sustained_frames = int(r_cfg.get('exit_sustained_frames', 3))
        edge_frames = int(r_cfg.get('exit_at_roi_edge_frames', 3))
        change_ratio = float(r_cfg.get('cell_change_drop_ratio', 0.5))
        body_gone_frames = int(r_cfg.get('exit_body_gone_frames', 5))
        n_frames = len(protrusions)
        label = getattr(self, 'trap_label', 'This trap')
        dimmed_logged: set = set()   # frames where a length drop was dimming, not a new cell

        def frame_valid(i: int) -> bool:
            """Entry conditions for one frame (all cell-size independent)."""
            p = protrusions[i]
            if not np.isfinite(p) or p <= entry_thresh or p >= max_valid_prot_um:
                return False   # too short, or clamped (debris / channel-filling object)
            if i < len(tip_at_edge) and tip_at_edge[i]:
                return False   # tip at the box edge: true length unknown
            body_a = body_areas[i] if i < len(body_areas) else 0.0
            if isinstance(body_a, float) and np.isnan(body_a):
                body_a = 0.0
            return body_a >= entry_body_noise_floor_um2   # a body at the entrance

        def find_entry(start: int) -> Optional[int]:
            """First run of entry_sustained_n valid frames from `start`; one frame before it."""
            run, first = 0, None
            for i in range(start, n_frames):
                if frame_valid(i):
                    if run == 0:
                        first = i
                    run += 1
                    if run >= entry_sustained_n:
                        # Step back one frame so the last empty-channel frame stays
                        # in the pre-entry haze baseline (never into the previous cell).
                        return max(start, first - 1)
                else:
                    run, first = 0, None
            return None

        def body_present(i: int) -> bool:
            a = body_areas[i] if i < len(body_areas) else 0.0
            return isinstance(a, (int, float)) and np.isfinite(a) and a >= entry_body_noise_floor_um2

        def body_gone_from(start: int, stop: int) -> Optional[int]:
            """First frame of the first run of body_gone_frames frames without a body in [start, stop)."""
            run, first = 0, None
            for i in range(start, min(stop, n_frames)):
                if i in blanked_frames:
                    continue                   # the pulse can blank the masks for a frame or two
                if not body_present(i):
                    if run == 0:
                        first = i
                    run += 1
                    if run >= body_gone_frames:
                        return first
                else:
                    run, first = 0, None
            return None

        def find_exit(entry: int, body_rule: bool = True) -> Tuple[int, Optional[str]]:
            """Last frame of the cell that entered at `entry`, and why it ended."""
            candidates = []
            # a) Slip: protrusion collapses (below exit threshold or to a small
            #    fraction of the previous frame) for exit_sustained_frames frames.
            run, cand = 0, None
            for i in range(entry + 5, n_frames):
                if i in blanked_frames:
                    run, cand = 0, None
                    continue
                p, p_prev = protrusions[i], protrusions[i - 1]
                if p < exit_thresh or (p_prev > 3.0 and p < exit_ratio * p_prev):
                    if run == 0:
                        cand = i
                    run += 1
                    if run >= exit_sustained_frames:
                        candidates.append((cand, 'slip'))
                        break
                else:
                    run, cand = 0, None
            # b) Cell change: length falls below change_ratio x its recent level
            #    (median of the 5 frames before) and stays there - the cell passed
            #    through and a new, shorter protrusion is being measured.
            if change_ratio > 0:
                run, cand, ref = 0, None, None
                for i in range(entry + entry_sustained_n + 1, n_frames):
                    if i in blanked_frames:
                        run, cand = 0, None
                        continue
                    if run == 0:
                        # recent level: the last 5 frames before i outside the pulse
                        # window, so a cell leaving right at the pulse is still seen
                        prev = [protrusions[j] for j in range(i - 1, entry - 1, -1)
                                if j not in blanked_frames and np.isfinite(protrusions[j])][:5]
                        ref = float(np.median(prev)) if prev else None
                    p = protrusions[i]
                    if ref and ref > 2 * exit_thresh and np.isfinite(p) and p < change_ratio * ref:
                        if self._old_protrusion_still_present(i, ref / scale_factor,
                                                              p / scale_factor, pipette_start_x):
                            # the mask lost the dim end of the same protrusion
                            # (bleaching / dimming), the cell is still there
                            dimmed_logged.add(i)
                            run, cand = 0, None
                            continue
                        if run == 0:
                            cand = i
                        run += 1
                        if run >= exit_sustained_frames:
                            # step back over frames already below the drop level
                            # (e.g. inside the pulse window, which is not scanned)
                            j = cand
                            while j - 1 > entry and np.isfinite(protrusions[j - 1]) \
                                    and protrusions[j - 1] < change_ratio * ref:
                                j -= 1
                            last = j - 1
                            # frames with the tip at the box edge just before the
                            # drop belong to the cell leaving, not to the cell
                            while last > entry and last < len(tip_at_edge) and tip_at_edge[last]:
                                last -= 1
                            candidates.append((last, 'cell change'))
                            break
                    else:
                        run, cand = 0, None
            # c) Tip left the ROI: at the box edge for edge_frames frames.
            if edge_frames > 0:
                run, start_run = 0, None
                for i in range(entry, min(n_frames, len(tip_at_edge))):
                    if tip_at_edge[i]:
                        if run == 0:
                            start_run = i
                        run += 1
                        if run >= edge_frames:
                            candidates.append((max(entry, start_run - 1), 'left ROI'))
                            break
                    else:
                        run = 0
            # d) The cell left the trap: no body for body_gone_frames frames
            #    (whatever the channel still shows: a faint haze measured as a
            #    'protrusion' of about half the length kept a cell alive; Exp 2 trap 11).
            if body_rule and body_gone_frames > 0:
                gone = body_gone_from(entry + 1, n_frames)
                if gone is not None:
                    candidates.append((max(entry, gone - 1), 'cell left'))
            if not candidates:
                return n_frames - 1, None
            # earliest wins; on a tie the more specific reason is reported
            priority = {'left ROI': 0, 'slip': 1, 'cell change': 2, 'cell left': 3}
            return min(candidates, key=lambda c: (c[0], priority[c[1]]))

        segments: List[Tuple[int, int, Optional[str]]] = []
        start = 0
        while start < n_frames:
            e = find_entry(start)
            if e is None:
                break
            x, why = find_exit(e)
            segments.append((e, x, why))
            if why is None or x >= n_frames - 1:
                break
            start = x + 1

        if dimmed_logged:
            logger.info(
                "%s: the protrusion mask shortened by more than half in frame(s) %s, but the "
                "protrusion is still visible beyond the mask edge, so this is dimming of the same "
                "cell, not a new cell; tracking continues. If the length looks too short there, "
                "choose a lower protrusion threshold for this trap.",
                label, ", ".join(str(i + 1) for i in sorted(dimmed_logged)))
        self.results['dimmed_frames'] = sorted(dimmed_logged)

        # Until when each cell was physically in the trap. Its tip leaving the
        # box ('left ROI') ends the length measurement, not the cell: it is in
        # the trap while its body is (Exp 2 trap 12 was pulsed while leaving).
        present_until: List[int] = []
        for k, (e, x, why) in enumerate(segments):
            until = x
            if why == 'left ROI':
                stop = segments[k + 1][0] if k + 1 < len(segments) else n_frames
                gone = body_gone_from(x + 1, stop)
                until = (gone - 1) if gone is not None else stop - 1
            present_until.append(until)

        cell_at_pulse: Optional[bool] = None
        if segments:
            entry_confirmed = True
            if p_idx is not None:
                at_pulse = [k for k, (e, x, _) in enumerate(segments) if e <= p_idx <= present_until[k]]
                if at_pulse:
                    sel, cell_at_pulse = at_pulse[0], True
                    e_s, x_s, why_s = segments[sel]
                    if p_idx > x_s:
                        logger.info(
                            "%s: the tip of cell %d left the box at frame %d, but the cell was still in "
                            "the trap at the pulse (frame %d; gone after frame %d): it is the pulsed cell. "
                            "Its length is unknown from frame %d.",
                            label, sel + 1, x_s, p_idx, present_until[sel], x_s)
                else:
                    before = [k for k, (e, _, _) in enumerate(segments) if e <= p_idx]
                    sel = before[-1] if before else 0
                    cell_at_pulse = False
                    logger.warning(
                        "%s: no cell was in the trap at the pulse (frame %d); keeping cell %d "
                        "(frames %d-%d), which did NOT receive the pulse.",
                        label, p_idx, sel + 1, segments[sel][0], segments[sel][1])
            else:
                sel = max(range(len(segments)), key=lambda k: segments[k][1] - segments[k][0])
            entry_idx, exit_idx, exit_reason = segments[sel]
            if len(segments) > 1:
                desc = "; ".join(f"cell {k + 1}: frames {e}-{x}" + (f" ({w})" if w else "")
                                 for k, (e, x, w) in enumerate(segments))
                why_sel = ("in the trap at the pulse" if cell_at_pulse
                           else "longest tracked" if p_idx is None else "last before the pulse")
                logger.info("%s held %d cells (%s). Analysing cell %d (%s).",
                            label, len(segments), desc, sel + 1, why_sel)
            elif exit_reason == 'left ROI':
                logger.info("%s: protrusion tip left the ROI; tracking stops after frame %d.",
                            label, exit_idx)
        else:
            # --- No entry found ---
            #   The protrusion was clamped at the ROI boundary for the whole
            #   recording (e.g. debris filling the channel), or never sustained
            #   a valid window. Flag the trap so downstream code can exclude it;
            #   entry 0 is only a placeholder.
            entry_confirmed = False
            sel = None
            entry_idx = 0
            exit_idx, exit_reason = find_exit(0, body_rule=False)   # no cell, so no body to lose
            # The interactive setup runs detection on a single frame, where a
            # sustained entry of N frames can never be confirmed; only warn
            # when there were enough frames for the check to mean something.
            _log_entry = logger.warning if n_frames >= entry_sustained_n else logger.debug
            _log_entry(
                "%s: entry not confirmed: the protrusion was either always clamped at the "
                "ROI boundary or never sustained a valid tracking window for %d consecutive "
                "frames. Rupture detection is disabled and the trap is flagged as indeterminate.",
                label, entry_sustained_n)
            self.results['rupture_detected']    = False
            self.results['rupture_frame_index'] = None
            self.results['rupture_reason']      = 'Entry indeterminate: no sustained valid protrusion found'

        self.results['entry_frame_index'] = entry_idx
        self.results['entry_confirmed']   = entry_confirmed
        self.results['exit_frame_index'] = exit_idx
        self.results['exit_reason'] = exit_reason
        self.results['cell_segments'] = segments
        self.results['selected_cell'] = (sel + 1) if sel is not None else None
        self.results['cell_at_pulse'] = cell_at_pulse
        self.results['cell_present_until'] = present_until
        self.results['present_until_frame_index'] = present_until[sel] if (segments and sel is not None) else None

        # Masks exist only for the tracked cell: frames of other cells in the
        # same trap (or an empty trap) get none, so dye, actin and the movies,
        # which all use these masks, only ever see this cell.
        fm = self.results.get('frame_masks', [])
        for i in range(len(fm)):
            if i < entry_idx or i > exit_idx:
                fm[i] = (None, None)

        # Nullify out-of-bounds data physically isolated to the active period
        for i in range(len(protrusions)):
            if i < entry_idx or i > exit_idx:
                self.results['protrusion_lengths_px'][i] = np.nan
                self.results['protrusion_lengths_um'][i] = np.nan
                self.results['protrusion_area_um2'][i] = np.nan
                self.results['body_area_um2'][i] = np.nan
                self.results['total_area_um2'][i] = np.nan
                self.results['body_solidity'][i] = np.nan
                for key in ('linear_size_prot_um', 'linear_size_body_um', 'linear_size_total_um',
                            'volume_prot_um3', 'volume_body_um3', 'volume_total_um3'):
                    self.results[key][i] = np.nan

        # Kymograph tip: WHERE the tip is, inside the analysed cell only. The
        # cell's frames were found from the mask lengths above (entry, exit and
        # cell changes work as in mask mode); the path is tracked over those
        # frames alone, so it never carries a tip from one cell to the next.
        if use_kymo_tip and kymo_bands and entry_confirmed:
            self._apply_kymograph_tip(kymo_bands, kymo_rows, entry_idx, exit_idx,
                                      pipette_start_x, scale_factor)
        
        self.results['downstream_intensities'] = downstream_int_list

    def _trim_merged_body_masks(self, half_window: int = 7, grow_ratio: float = 1.3,
                                margin_px: int = 3) -> List[int]:
        """
        Remove what a passing cell or near-threshold medium adds to the body mask.

        With a faint cell the medium in the main channel next to the trap sits
        near the body threshold; in single frames a stretch of it (or a cell
        passing by) crosses it, touches the body, and the body mask balloons
        to two or three times its size (Exp 2 trap 5: about a quarter of the
        frames). The trapped body changes slowly, so each frame is compared
        with the majority body mask of the frames around it (half_window on
        either side, leaving out neighbours that are inflated themselves): if
        it is more than grow_ratio times as large, only the
        part within margin_px of that majority shape is kept. Frames that are
        not clearly too large are left exactly as they are, and so is a frame
        whose neighbours have no body yet (a new cell arriving). The body
        measurements of changed frames are recomputed. Returns their indices.
        """
        fm = self.results.get('frame_masks', [])
        n = len(fm)
        bodies = [(m[1] > 0) if (m is not None and m[1] is not None) else None for m in fm]
        areas = np.array([int(b.sum()) if b is not None else 0 for b in bodies])
        min_area = int(self.min_area_threshold)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1,) * 2)
        changed = []
        new_masks = {}
        for i in range(n):
            if areas[i] < min_area:
                continue
            js = [j for j in range(max(0, i - half_window), min(n, i + half_window + 1))
                  if j != i and areas[j] >= min_area and bodies[j].shape == bodies[i].shape]
            if len(js) < half_window:
                continue
            # neighbours that are not themselves inflated (in runs of merged
            # frames those can be the majority): within grow_ratio of the
            # lower quartile of the neighbours' areas
            q = float(np.percentile(areas[js], 25))
            nb = [bodies[j] for j in js if areas[j] <= grow_ratio * q]
            if len(nb) < 3:
                continue
            ref = np.mean(nb, axis=0) >= 0.5
            ref_area = int(ref.sum())
            if ref_area < min_area or areas[i] <= grow_ratio * ref_area or areas[i] - ref_area < min_area:
                continue
            allowed = cv2.dilate(ref.astype(np.uint8), k) > 0
            trimmed = (bodies[i] & allowed).astype(np.uint8)
            num, lab, st, _ = cv2.connectedComponentsWithStats(trimmed)
            if num <= 1:
                continue
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            new_masks[i] = np.where(lab == big, 255, 0).astype(fm[i][1].dtype)
        for i, mb in new_masks.items():
            mp = fm[i][0]
            fm[i] = (mp, mb)
            mt = cv2.bitwise_or(mp, mb) if mp is not None else mb
            vals = self._calculate_morphology(mp if mp is not None else np.zeros_like(mb), mb, mt)
            for key, v in zip(('protrusion_area_um2', 'body_area_um2', 'total_area_um2',
                               'linear_size_prot_um', 'linear_size_body_um', 'linear_size_total_um',
                               'volume_prot_um3', 'volume_body_um3', 'volume_total_um3',
                               'body_solidity'), vals):
                if i < len(self.results.get(key, [])):
                    self.results[key][i] = v
            changed.append(i)
        if changed:
            logger.info(f"Body mask: trimmed medium/passing cell from {len(changed)} frame(s)")
        self.results['body_trimmed_frames'] = changed
        return changed

    def _apply_kymograph_tip(self, bands, rows, entry_idx: int, exit_idx: int,
                             pipette_x: int, scale_factor: float) -> None:
        """Replace the lengths of frames entry_idx..exit_idx by the kymograph-tracked tip."""
        n = len(self.results['protrusion_lengths_px'])
        mask_px = self.results.get('protrusion_lengths_mask_px') or []
        seg = [float(mask_px[i] or 0) if entry_idx <= i <= exit_idx and i < len(mask_px) else 0.0
               for i in range(n)]
        tracked, _, _ = self._track_tip_on_kymograph(bands, rows, seg, [False] * n, pipette_x, 0)
        idx = [i for i in range(entry_idx, min(exit_idx, n - 1) + 1)
               if tracked[i] is not None and np.isfinite(tracked[i]) and seg[i] > 0]
        if not idx:
            return
        r = self.params.get('rupture_detection', {})
        vals, spikes = self._remove_length_spikes(
            [tracked[i] for i in idx],
            window=int(r.get('spike_filter_window', 7)),
            min_jump_px=float(r.get('spike_filter_min_jump_um', 2.0)) / max(scale_factor, 1e-9),
            n_mad=float(r.get('spike_filter_n_mad', 3.0)))
        if r.get('enable_smoothing', True):
            vals = self._simple_smoothing_filter(vals)
        raw = self.results.setdefault('protrusion_lengths_raw_px', list(mask_px))
        flags = self.results.setdefault('spike_removed', [False] * n)
        for k, i in enumerate(idx):
            raw[i] = tracked[i]
            flags[i] = bool(spikes[k])
            self.results['protrusion_lengths_px'][i] = vals[k]
            self.results['protrusion_lengths_um'][i] = vals[k] * scale_factor

    def _track_tip_on_kymograph(self, bands: List[Optional[np.ndarray]],
                                rows: List[Tuple[float, float]], lengths_px: List[float],
                                tip_at_edge: List[bool], pipette_x: int, edge_margin_px: int
                                ) -> Tuple[List[float], List[bool], List[bool]]:
        """
        Track the tip on the kymograph built from `bands` (one lumen-row block
        per frame) and return (lengths_px, tip_at_edge, clear_edge) with the
        tracked frames replaced. Frames are tracked where the mask found a
        protrusion, including gaps of up to 3 frames inside such a run (a faint
        protrusion whose mask briefly vanished). See mfae/membrane/kymo_tip.py.
        """
        from mfae.membrane import kymo_tip
        n = len(lengths_px)
        valid = [b for b in bands if b is not None]
        if not valid:
            return lengths_px, tip_at_edge, [True] * n
        lumen_h = valid[0].shape[0]
        width = min(b.shape[1] for b in valid)
        centre = float(np.median([r[0] for r in rows])) if rows else (lumen_h - 1) / 2.0
        half = max(1.0, 0.15 * float(np.median([r[1] for r in rows]))) if rows else 2.0
        K = np.full((n, width), np.nan)
        for i, b in enumerate(bands[:n]):
            if b is not None:
                K[i] = kymo_tip.centre_band_profile(b[:, :width], centre, half)
        present = np.array([float(v or 0) > 0 for v in lengths_px])
        active = present.copy()
        idx = np.where(present)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= 4:                # fill gaps of up to 3 frames
                active[a:b] = True
        ip = self.params.get('image_processing', {})
        # The bands are the SNR image (membrane enhancement on): the mask
        # threshold in the same units, so the tip agrees with the mask edge
        # wherever the mask sees the tip.
        floor = None
        thr = self.results.get('threshold_prot')
        if utils.membrane_enhancement_enabled(self.params) and thr:
            floor = utils.threshold_to_snr(float(thr), self.params)
        tip_x, clear = kymo_tip.track_tip(
            K, width, active,
            level_fraction=float(ip.get('tip_level_fraction', 0.25)),
            jump_cost=float(ip.get('tip_jump_cost', 3.0)),
            level_floor=floor)
        out, edge, clear_out = list(lengths_px), list(tip_at_edge), [True] * n
        for i in range(n):
            if np.isfinite(tip_x[i]):
                # band column x is ROI column x; the entrance is at pipette_x
                out[i] = float(pipette_x) - float(tip_x[i])
                if i < len(edge):
                    # "tip at the box edge" ends tracking ('left ROI'), so it
                    # needs both: the mask reaches the edge AND the tracked tip
                    # is there. Either alone is a leak or a false edge on haze
                    # (Exp 2 trap 5 lost its whole cell to the latter).
                    edge[i] = bool(edge[i]) and bool(tip_x[i] <= edge_margin_px)
                clear_out[i] = bool(clear[i])
            elif active[i] and present[i]:
                clear_out[i] = False          # protrusion mask but no usable kymograph edge
        return out, edge, clear_out

    @staticmethod
    def _remove_length_spikes(values: List[float], window: int = 7, min_jump_px: float = 6.0,
                              n_mad: float = 3.0) -> Tuple[List[float], List[bool]]:
        """
        Hampel filter on the length trace: a frame is a spike when it differs
        from the median of the `window` frames centred on it by more than
        max(n_mad x robust SD of that window, min_jump_px); it is replaced by
        that median. Runs of up to window//2 frames are caught; longer changes
        (slip, a new cell, real growth or retraction) move the median with them
        and are kept, and a step keeps its exact position. Frames without a
        length (NaN) are left alone. Returns (filtered values, spike flags).
        """
        v = np.asarray(values, dtype=np.float64)
        n = len(v)
        out, flags = v.copy(), [False] * n
        if window < 3 or n < 3:
            return list(out), flags
        h = window // 2
        for i in range(n):
            if not np.isfinite(v[i]):
                continue
            w = v[max(0, i - h):min(n, i + h + 1)]
            w = w[np.isfinite(w)]
            if len(w) < 3:
                continue
            med = float(np.median(w))
            spread = 1.4826 * float(np.median(np.abs(w - med)))
            if abs(v[i] - med) > max(n_mad * spread, min_jump_px):
                out[i], flags[i] = med, True
        return list(out), flags

    def _raw_length_um_column(self, num_frames: int, key: str = 'protrusion_lengths_raw_px') -> List[float]:
        """A per-frame length [um] (default: before spike filter and smoothing); NaN where the tracked length is NaN."""
        sf = self.params.get('experiment_parameters', {}).get('scale_factor', 0.629)
        raw = list(self.results.get(key) or [])
        tracked = list(self.results.get('protrusion_lengths_um') or [])
        out = []
        for i in range(num_frames):
            r = raw[i] * sf if i < len(raw) and raw[i] is not None else np.nan
            if i < len(tracked) and not np.isfinite(tracked[i]):
                r = np.nan
            out.append(r)
        return out

    def _simple_smoothing_filter(self, values: List[float], window_size: int = 3) -> List[float]:
        """Applies a small Rolling Median filter to smooth out jitter in frame-by-frame data."""
        if len(values) < window_size: return values
        return pd.Series(values).rolling(window=window_size, center=True, min_periods=1).median().tolist()

    def _measure_protrusion_from_mask(self, binary_mask: np.ndarray, pipette_start_x: int, gray_image: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """Finds the left-most edge of the largest object in the mask and calculates distance from pipette entrance."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
        if num_labels <= 1: return 0.0, 0.0
        
        # Assumes largest blob is the cell
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        edge_x = stats[largest_label, cv2.CC_STAT_LEFT]
        area = float(stats[largest_label, cv2.CC_STAT_AREA])
        
        # Use sub-pixel refinement if original image is provided
        if gray_image is not None:
             return float(pipette_start_x - self._refine_edge_subpixel(gray_image, edge_x, stats[largest_label])), area
        return float(pipette_start_x - edge_x), area

    def _create_debug_visualization(self, image: np.ndarray, binary_mask: np.ndarray, pipette_x: int, protrusion_len: float) -> np.ndarray:
        """
        Creates the 'Debug Image' seen in results.
        Includes transparent wall lines and high-contrast tip tracking.
        """
        image_8bit = utils.normalize_to_8bit(image)
        debug_img = cv2.cvtColor(image_8bit, cv2.COLOR_GRAY2BGR)
        
        # 1. Overlay (Light Blue - Tertiary)
        mask_color = utils.get_bgr_color('tertiary')
        overlay = np.zeros_like(debug_img)
        overlay[binary_mask == 255] = mask_color
        debug_img = cv2.addWeighted(debug_img, 0.7, overlay, 0.3, 0)
        
        # 2. Draw Wall Limit Lines (TRANSPARENT/DIM)
        h, w = debug_img.shape[:2]
        margin = int(h * self.wall_clip_margin)
        if margin > 0:
            # Create a separate layer for lines
            line_overlay = debug_img.copy()
            white = (255, 255, 255)
            cv2.line(line_overlay, (0, margin), (w, margin), white, 1, cv2.LINE_AA)
            cv2.line(line_overlay, (0, h - margin), (w, h - margin), white, 1, cv2.LINE_AA)
            
            # Blend lines to make them transparent (0.4 alpha)
            debug_img = cv2.addWeighted(debug_img, 0.6, line_overlay, 0.4, 0)
        
        # 3. Pipette Line (Dark Blue - Pipette)
        c_pip = utils.get_ui_color('pipette')
        cv2.line(debug_img, (pipette_x, 0), (pipette_x, debug_img.shape[0]), c_pip, 1)
        
        # 4. Detected Tip (Medium Red - Secondary)
        c_tip = utils.get_ui_color('secondary')
        tip_x = int(pipette_x - protrusion_len)
        cv2.line(debug_img, (tip_x, 0), (tip_x, debug_img.shape[0]), c_tip, 1)

        # 5. Rupture Monitoring Box (Dark Red - Mask)
        c_rupture = utils.get_ui_color('mask')
                
        x_end = int(tip_x - self.rupture_offset)
        x_start = max(0, x_end - self.rupture_width)
        y_start, y_end = margin, h - margin
        
        if x_end > x_start:
            # Draw semi-transparent fill
            box_overlay = debug_img.copy()
            cv2.rectangle(box_overlay, (x_start, y_start), (x_end, y_end), c_rupture, -1)
            debug_img = cv2.addWeighted(debug_img, 0.7, box_overlay, 0.3, 0)
            
            # Draw solid border
            cv2.rectangle(debug_img, (x_start, y_start), (x_end, y_end), c_rupture, 1)
        
        return debug_img
    
    def _abort(self, signal: str) -> Dict[str, Any]:
        self.results['signal'] = signal
        return self.results    
    
    def _calculate_morphology(self, mask_prot: np.ndarray, mask_body: np.ndarray, mask_total: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float, float, float]:
        """
        Calculates per-frame morphological measurements and body solidity.

        All size metrics derive from the same pixel count (countNonZero) so that
        the dye uptake analysis (quantification/dye_uptake.py) — which receives the same masks via frame_masks — can
        reproduce identical values by applying the same formulas to its own counts.

        Formulas (sf = scale_factor in μm/px):
            area       (μm²) = count_px × sf²
            linear_size (μm) = sqrt(count_px) × sf   [= sqrt(area)]
            volume     (μm³) = (count_px × sf²)^1.5  [= area^1.5]
        """
        scale_factor = self.params.get('experiment_parameters', {}).get('scale_factor', 0.629)
        sf2 = scale_factor ** 2

        # --- Pixel counts ---
        n_prot  = cv2.countNonZero(mask_prot)
        n_body  = cv2.countNonZero(mask_body)
        n_total = cv2.countNonZero(mask_total)

        # --- Area (μm²): count_px × sf² ---
        prot_area  = n_prot  * sf2
        body_area  = n_body  * sf2
        total_area = n_total * sf2

        # --- Linear size (μm): sqrt(count_px) × sf ---
        linear_prot  = np.sqrt(n_prot)  * scale_factor
        linear_body  = np.sqrt(n_body)  * scale_factor
        linear_total = np.sqrt(n_total) * scale_factor

        # --- Volume proxy (μm³): (count_px × sf²)^1.5 = area^1.5 ---
        vol_prot  = prot_area  ** 1.5
        vol_body  = body_area  ** 1.5
        vol_total = total_area ** 1.5

        # --- Body solidity ---
        # Computed on the cell body only to avoid artifacts from the protrusion cutout.
        mask_body_u8 = mask_body.astype(np.uint8)
        contours, _ = cv2.findContours(mask_body_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        solidity = 0.0
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area_px = cv2.contourArea(cnt)
            if area_px == 0:
                area_px = cv2.countNonZero(mask_body_u8)

            if len(cnt) >= 3:
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                if hull_area > 0:
                    solidity = float(area_px) / hull_area

        return (prot_area, body_area, total_area,
                linear_prot, linear_body, linear_total,
                vol_prot, vol_body, vol_total,
                solidity)

    # =========================================================================
    #                       RUPTURE DETECTION LOGIC
    # =========================================================================
    
    def _generate_comprehensive_results(self) -> None:
        """Runs multiple detectors strictly inside the validated cell-presence bounds."""
        intensities = self.results['downstream_intensities']
        r_params    = self.params.get('rupture_detection', {})

        # Skip all rupture analysis if entry was never confirmed.
        # The flag is set by _process_all_frames when the sustained-entry loop
        # exhausted without finding a valid run (e.g. protrusion always clamped).
        # Running detectors from frame 0 in this situation produces near-certain
        # false positives and corrupts downstream statistics.
        if not self.results.get('entry_confirmed', True):
            return

        # Master switch: with rupture detection disabled, never report a rupture
        # (entry/exit detection and all measurements are unaffected).
        if not r_params.get('enable', True):
            self.results['rupture_detected'] = False
            self.results['rupture_frame_index'] = None
            self.results['rupture_reason'] = None
            return

        entry_idx = self.results.get('entry_frame_index', 0)
        exit_idx  = self.results.get('exit_frame_index', len(intensities))
        
        # Expand the window slightly past the physical exit
        analysis_end = min(len(intensities), exit_idx + 3)
        valid_intensities = intensities[entry_idx:analysis_end]
        
        candidates = []
        
        # --- 1. DYNAMIC DOA VERIFICATION ---
        if entry_idx > 0 and entry_idx < len(intensities):
            # 1. Establish Empty Trap Baseline
            empty_trap_vals = intensities[:entry_idx]
            baseline_empty = float(np.median(empty_trap_vals))
            
            # 2. Measure Post-Entry Signal
            entry_scan_end = min(len(intensities), entry_idx + 3)
            entry_vals = intensities[entry_idx:entry_scan_end]
            entry_signal = float(np.median(entry_vals)) if len(entry_vals) > 0 else 0.0
            
            # 3. Measure Structural Solidity at Entry
            # Fallback to 1.0 if the index is out of bounds to prevent false positives
            solidity_list = self.results.get('body_solidity', [])
            entry_solidity = solidity_list[entry_idx] if entry_idx < len(solidity_list) else 1.0
            
            # Parameters
            retention_threshold = r_params.get('doa_retention_ratio', 0.80) 
            solidity_threshold = r_params.get('doa_solidity_threshold', 0.85) 
            
            # 4. Verify DOA
            # Clamp the baseline to the established noise floor to prevent noise amplification
            valid_baseline = max(baseline_empty, self.min_intensity_noise_floor)
            
            failed_to_displace = entry_signal >= (valid_baseline * retention_threshold)
            structurally_compromised = entry_solidity < solidity_threshold
            
            # Strict enforcement: Requires both poor fluid displacement and fragmented morphology
            if failed_to_displace and structurally_compromised:
                candidates.append((entry_idx, 'DOA: Failed Displacement & Low Solidity'))
        
        # --- 2. Run temporal event detectors ---
        
        # A. Spike (Transient Burst)
        if self.enable_spike:
            is_spike, spike_idx = self._detect_intensity_anomaly(valid_intensities, mode='spike')
            if is_spike: candidates.append((entry_idx + spike_idx, 'Intensity Spike'))
        
        # B. Step (Fast Leak)
        if self.enable_step:
            is_step, step_idx = self._detect_intensity_anomaly(valid_intensities, mode='step')
            if is_step: candidates.append((entry_idx + step_idx, 'Intensity Step'))

        # C. Direct Difference (Catches acute haze jumps smoothed out by CUSUM buffer logic)
        jump_thresh = r_params.get('sudden_jump_threshold', 1.0)
        jump_settling = r_params.get('cusum_settling_buffer', 3) 

        if len(valid_intensities) > 1 + jump_settling:
            scan_region = valid_intensities[jump_settling:]
            diffs = np.diff(scan_region)
            max_diff_idx = np.argmax(diffs)
            
            if diffs[max_diff_idx] > max(jump_thresh, self.min_drift):
                adjusted_idx = max_diff_idx + jump_settling + 1
                candidates.append((entry_idx + adjusted_idx, 'Sudden Haze Jump'))

        # D. CUSUM (Slow Drift)
        is_cusum, cusum_idx = self._detect_cusum_drift(valid_intensities)
        if is_cusum: candidates.append((entry_idx + cusum_idx, 'Haze Drift'))
        
        # E. Anchored Drift Check (catches slow monotonic leaks)
        anchored_len  = r_params.get('anchored_baseline_frames', 5)
        anchored_fold = r_params.get('anchored_fold_threshold', 1.5)
        anchored_abs  = r_params.get('anchored_abs_threshold', 1.0)
        scan_window   = r_params.get('anchored_scan_window', 5)
        
        if len(valid_intensities) > anchored_len + scan_window:
            fixed_baseline = float(np.median(valid_intensities[:anchored_len]))
            
            if fixed_baseline >= self.min_intensity_noise_floor:
                for j in range(anchored_len, len(valid_intensities) - scan_window + 1):
                    window_median = float(np.median(valid_intensities[j : j + scan_window]))
                    fold_rise = window_median / fixed_baseline
                    abs_rise  = window_median - fixed_baseline
                    
                    if fold_rise >= anchored_fold and abs_rise >= anchored_abs:
                        candidates.append((entry_idx + j, 'Anchored Haze Rise'))
                        break 
        
        # F. Pulse Context (Pulse-Induced Rupture)
        # Only runs when the experiment actually has a pulse (see
        # _resolve_pulse_frame_idx); never for has_pulse: False controls.
        pulse_frame_idx = self._resolve_pulse_frame_idx()
        if pulse_frame_idx is not None:
            is_pulse_rupture, pulse_rupt_idx = self._detect_pulse_context_rupture(
                intensities,      
                entry_idx,
                pulse_frame_idx
            )
            if is_pulse_rupture:
                candidates.append((pulse_rupt_idx, 'Pulse-Induced Rupture'))

        # --- 2.5 LENGTH-DROP VETO ---
        # A true membrane rupture causes volume loss, so protrusion length must DROP at or
        # after the candidate frame. Gradual dye uptake (successful electroporation) keeps
        # the cell intact, so length stays flat or grows — those candidates are removed here.
        #
        # DOA candidates are always exempt: their classification is structural, not based
        # on acute length change.
        #
        # Exception — haze bypass: if the haze jump itself is large enough to be
        # unambiguous (e.g. Trap 7, where aspiration pressure prevents retraction even
        # after genuine rupture), the veto is skipped for that candidate regardless of
        # what the length does. Both a fold threshold and an absolute threshold must be
        # met to bypass, so small noisy jumps cannot exploit this path.

        use_length_veto    = r_params.get('enable_length_veto', True)
        veto_window        = r_params.get('length_veto_window', 10)
        veto_drop_ratio    = r_params.get('rupture_length_drop_ratio', 0.90)
        bypass_fold        = r_params.get('veto_bypass_fold_threshold', 2.0)
        bypass_abs         = r_params.get('veto_bypass_abs_threshold', 5.0)
        global_bypass_fold = r_params.get('veto_global_bypass_fold_threshold', 1.7)
        global_bypass_abs  = r_params.get('veto_global_bypass_abs_threshold', 3.0)

        if use_length_veto and candidates:
            lengths_px = self.results.get('protrusion_lengths_px', [])

            # Fixed early-entry haze baseline for the global bypass check.
            # Using the first 5 frames of valid_intensities (post-entry) avoids
            # contamination from the empty-trap period before the cell arrived.
            _bn = min(5, len(valid_intensities))
            global_baseline_haze = float(np.median(valid_intensities[:_bn])) if _bn > 0 else 0.0

            vetted = []

            for (c_idx, c_reason) in candidates:

                # --- Unconditional bypasses ---

                # DOA candidates are structural classifications — no length check.
                if 'DOA' in c_reason:
                    vetted.append((c_idx, c_reason))
                    continue

                # Pulse-Induced candidates fire at a KNOWN event time (the pulse
                # frame).  A haze increase right after a pulse is reliable evidence
                # of membrane disruption regardless of what length does.  EP events
                # show a haze rise with STABLE or RISING length — the veto would
                # incorrectly remove all of them.
                if 'Pulse-Induced' in c_reason:
                    vetted.append((c_idx, c_reason))
                    logger.debug(
                        f"Length-veto bypassed for Pulse-Induced candidate at frame {c_idx}"
                    )
                    continue

                # --- Haze-based bypasses ---
                haze_pre_slice  = intensities[max(0, c_idx - 5) : c_idx]
                haze_post_slice = intensities[c_idx : min(len(intensities), c_idx + 5)]

                if len(haze_pre_slice) >= 2 and len(haze_post_slice) >= 2:
                    h_pre  = float(np.median(haze_pre_slice))
                    h_post = float(np.median(haze_post_slice))

                    # Local bypass: large SUDDEN haze jump (fold and abs both high
                    # relative to the frames immediately surrounding this candidate).
                    # Handles cases where aspiration pressure keeps length extended
                    # despite genuine rupture.
                    if (h_pre > 0 and
                            h_post / h_pre >= bypass_fold and
                            h_post - h_pre >= bypass_abs):
                        vetted.append((c_idx, c_reason))
                        logger.debug(
                            f"Length-veto bypass (local): '{c_reason}' at frame {c_idx} "
                            f"(haze fold={h_post/h_pre:.2f}, abs rise={h_post-h_pre:.1f})"
                        )
                        continue

                    # Global bypass: large TOTAL haze rise relative to the fixed
                    # early-entry baseline.  Catches slow EP-type rises where the
                    # local fold is small even when the cumulative change is large
                    # (e.g. Trap 7: haze doubles over 30 s but any 10-frame window
                    # shows only a modest slope).
                    if (global_baseline_haze > 0 and
                            h_post / global_baseline_haze >= global_bypass_fold and
                            h_post - global_baseline_haze >= global_bypass_abs):
                        vetted.append((c_idx, c_reason))
                        logger.debug(
                            f"Length-veto bypass (global): '{c_reason}' at frame {c_idx} "
                            f"(haze vs baseline fold={h_post/global_baseline_haze:.2f}, "
                            f"abs rise={h_post-global_baseline_haze:.1f})"
                        )
                        continue

                # ── Length check ─────────────────────────────────────────────
                # Average the protrusion length in a window before and after the
                # candidate, skipping NaN values (which mark out-of-bounds frames).
                pre_slice  = lengths_px[max(0, c_idx - veto_window) : c_idx]
                post_slice = lengths_px[c_idx : min(len(lengths_px), c_idx + veto_window)]

                pre_vals  = [v for v in pre_slice
                             if v is not None and not (isinstance(v, float) and np.isnan(v))]
                post_vals = [v for v in post_slice
                             if v is not None and not (isinstance(v, float) and np.isnan(v))]

                # Not enough data to judge — let the candidate through.
                if len(pre_vals) < 3 or len(post_vals) < 3:
                    vetted.append((c_idx, c_reason))
                    continue

                pre_mean  = float(np.mean(pre_vals))
                post_mean = float(np.mean(post_vals))

                # "Dropping" = post is at least (1 - veto_drop_ratio) shorter than pre.
                length_is_dropping = (pre_mean > 0) and (post_mean / pre_mean < veto_drop_ratio)

                if length_is_dropping:
                    vetted.append((c_idx, c_reason))
                else:
                    logger.debug(
                        f"Length-veto removed '{c_reason}' at frame {c_idx} "
                        f"(pre={pre_mean:.1f}px, post={post_mean:.1f}px, "
                        f"ratio={post_mean/pre_mean:.2f}, threshold={veto_drop_ratio})"
                    )

            candidates = vetted

        # --- 3. Arbitrate ---
        # Pick the earliest detected event among valid candidates
        if candidates:
            candidates.sort(key=lambda x: x[0])
            best_idx, reason = candidates[0]
            
            # Align the detected haze anomaly with the physical disappearance.
            final_rupture_idx = min(best_idx, max(0, exit_idx - 1))
            
            self.results['rupture_detected'] = True
            self.results['rupture_frame_index'] = final_rupture_idx
            self.results['rupture_reason'] = reason
        else:
            self.results['rupture_detected'] = False
            self.results['rupture_frame_index'] = None
            self.results['rupture_reason'] = None
        
    def _resolve_pulse_frame_idx(self) -> Optional[int]:
        """
        0-based array index of the electroporation pulse, or None when the
        experiment has no pulse.

        A pulse exists only when dye_uptake_parameters.has_pulse is True (set
        from the experiment name: 0 V = no pulse), independent of whether the
        dye channel is analysed. Aspiration-only controls may keep a
        pulse_frame value, so pulse_frame alone is never treated as a pulse.

        Primary source: rupture_detection.pulse_frame_idx, injected by the MFA
        worker after converting the filename-based pulse_frame with the
        detected first-frame number.
        Fallback (standalone use): pulse_frame - 1, i.e. assume filenames
        start at t0001, matching the dye uptake and actin analyses (mfae/quantification/).
        """
        dup = self.params.get('dye_uptake_parameters', {})
        if not dup.get('has_pulse', True):
            return None
        idx = self.params.get('rupture_detection', {}).get('pulse_frame_idx')
        if idx is not None:
            return int(idx)
        pulse_frame = dup.get('pulse_frame')
        if pulse_frame is None:
            return None
        return max(0, int(pulse_frame) - 1)

    def _detect_intensity_anomaly(self, trace: List[float], mode: str = 'spike') -> Tuple[bool, Optional[int]]:
        """
        Unified detector for Spikes (transient) and Steps (sustained).
        """
        r_params = self.params.get('rupture_detection', {})
        
        settling = r_params.get('cusum_settling_buffer', 3)
        baseline_len = r_params.get('min_cusum_baseline_frames', 5)
        lag = r_params.get('cusum_baseline_lag', 0)
        
        min_len = settling + baseline_len + lag + 1
        if len(trace) < min_len: return False, None
        
        threshold_sigma = self.spike_sigma if mode == 'spike' else self.step_sigma
        
        for i in range(settling + baseline_len + lag, len(trace)):
            b_end = i - lag
            b_start = b_end - baseline_len
            
            baseline = trace[b_start : b_end]
            median = np.median(baseline)
            
            q75, q25 = np.percentile(baseline, [75, 25])
            iqr = q75 - q25
            
            raw_sigma = iqr * 0.7413
            max_sigma = r_params.get('max_baseline_sigma', 1.0)
            capped_sigma = min(raw_sigma, max_sigma)
            sigma = max(capped_sigma, self.min_intensity_noise_floor)
            
            current_val = trace[i]
            deviation = current_val - median
            
            if deviation > (threshold_sigma * sigma):
                return True, i
                
        return False, None

    def _detect_cusum_drift(self, trace: List[float]) -> Tuple[bool, Optional[int]]:
        """
        Dynamic CUSUM Control Chart.
        Uses a rolling baseline to prevent initial entry vibration from permanently inflating 
        the detection threshold.
        """
        r_params = self.params.get('rupture_detection', {})
        settling = r_params.get('cusum_settling_buffer', 3)
        baseline_len = r_params.get('min_cusum_baseline_frames', 5)
        lag = r_params.get('cusum_baseline_lag', 0)
        
        min_len = settling + baseline_len + lag + 1
        S_pos = 0.0
        
        # Fallback mechanism for very short traces
        if len(trace) < min_len: 
            if len(trace) < 3:
                return False, None
            
            baseline = trace[:3]
            mu = np.median(baseline)
            q75, q25 = np.percentile(baseline, [75, 25])
            iqr = q75 - q25
            raw_sigma = iqr * 0.7413
            capped_sigma = min(raw_sigma, r_params.get('max_baseline_sigma', 1.0))
            sigma = max(capped_sigma, self.min_intensity_noise_floor)
            
            k = max(self.min_drift, self.cusum_drift_tol * sigma)
            h = max(self.min_cusum_thresh, self.cusum_thresh_fac * sigma)
            
            for i in range(3, len(trace)):
                deviation = trace[i] - mu - k
                if deviation > 0:
                    S_pos += deviation
                else:
                    S_pos = 0.0
                if S_pos > h:
                    return True, i
            return False, None

        # Standard dynamic processing
        for i in range(settling + baseline_len + lag, len(trace)):
            # 1. Establish Rolling Baseline
            b_end = i - lag
            b_start = b_end - baseline_len
            baseline = trace[b_start : b_end]
            
            # 2. Calculate Local Statistics
            mu = np.median(baseline)
            q75, q25 = np.percentile(baseline, [75, 25])
            iqr = q75 - q25
            
            # Prevent Sigma Inflation
            raw_sigma = iqr * 0.7413
            max_sigma = r_params.get('max_baseline_sigma', 1.0)
            capped_sigma = min(raw_sigma, max_sigma)
            sigma = max(capped_sigma, self.min_intensity_noise_floor)
            
            # 3. Dynamic Thresholds
            k = max(self.min_drift, self.cusum_drift_tol * sigma)
            h = max(self.min_cusum_thresh, self.cusum_thresh_fac * sigma)
            
            # 4. Accumulate Deviation
            deviation = trace[i] - mu - k
            if deviation > 0:
                S_pos += deviation
            else:
                S_pos = 0.0 # Reset accumulation if signal drops back to noise floor
            
            if S_pos > h:
                return True, i
                
        return False, None

    def _detect_pulse_context_rupture(
        self,
        intensities: List[float],
        entry_idx: int,
        pulse_frame_idx: int
    ) -> Tuple[bool, Optional[int]]:
        """
        Detects membrane rupture caused by an electric pulse.
        """
        r_params = self.params.get('rupture_detection', {})

        # How many frames before and after the pulse to sample.
        pre_window  = r_params.get('pulse_context_pre_window',  5)
        post_window = r_params.get('pulse_context_post_window', 5)

        # How many frames immediately after the pulse to use for the peak check.
        # Kept small (1-2) so we only catch the burst itself, not later noise.
        peak_window = r_params.get('pulse_context_peak_window', 2)

        # Shared thresholds for both checks:
        # - fold_thresh: post signal must be at least this multiple of pre signal.
        # - abs_thresh:  post signal must also exceed pre signal by this absolute amount.
        fold_thresh = r_params.get('pulse_context_fold_threshold', 1.3)
        abs_thresh  = r_params.get('pulse_context_abs_threshold', 0.5)

        n = len(intensities)

        # Safety: pulse must sit inside the trace with room for both windows.
        if pulse_frame_idx <= entry_idx:
            return False, None
        if pulse_frame_idx - pre_window < entry_idx:
            return False, None
        if pulse_frame_idx + post_window >= n:
            return False, None

        # --- Shared baseline (used by both checks) ---
        pre_vals   = intensities[pulse_frame_idx - pre_window : pulse_frame_idx]
        pre_median = float(np.median(pre_vals))

        # Guard against near-zero baselines (very dark images)
        if pre_median < 0.1:
            return False, None

        # --- CHECK 1: Sustained leak (median of full post-window) ---
        post_vals   = intensities[pulse_frame_idx + 1 : pulse_frame_idx + 1 + post_window]
        post_median = float(np.median(post_vals))

        if (post_median / pre_median >= fold_thresh and
                post_median - pre_median >= abs_thresh):
            return True, pulse_frame_idx

        # --- CHECK 2: Transient burst (peak of first few frames after pulse) ---
        peak_end  = min(n, pulse_frame_idx + 1 + peak_window)
        peak_vals = intensities[pulse_frame_idx + 1 : peak_end]

        if len(peak_vals) == 0:
            return False, None

        post_peak = float(np.max(peak_vals))

        if (post_peak / pre_median >= fold_thresh and
                post_peak - pre_median >= abs_thresh):
            return True, pulse_frame_idx

        return False, None

    def _measure_downstream_intensity(self, image: np.ndarray, tip_x: float, pipette_x: int) -> float:
        """
        Measures the mean brightness in a small window *ahead* of the cell tip.
        Uses the settings loaded in __init__.
        """        
        x_end = int(tip_x - self.rupture_offset)
        x_start = max(0, x_end - self.rupture_width)
        
        if x_end <= x_start: return 0.0
        
        h, w = image.shape[:2]
        margin = int(h * self.wall_clip_margin)
        roi = image[max(0, margin):min(h, h-margin), max(0, x_start):min(w, x_end)]
        return np.mean(roi) if roi.size > 0 else 0.0
    
    def export_results_to_csv(self, output_dir: Union[str, Path], experiment_id: str = "experiment", 
                              dir_full: Optional[Path] = None, dir_filtered: Optional[Path] = None,
                              time_points: Optional[List[float]] = None,
                              full_name: Optional[str] = None) -> List[Path]:
        """
        Saves `..._detection_full.csv` (or `full_name`) with every frame of data.

        Only when `dir_filtered` is given, also saves `..._detection_filtered.csv`,
        which is the same table cut off at the detected rupture frame. The
        pipeline no longer requests it: rupture/DOA detection is not reliable
        enough to truncate data on, and the bulk analysis reads only the
        full CSV.

        Time_s is taken from `time_points` when supplied (these are the
        per-frame timestamps extracted from image metadata upstream). If
        `time_points` is missing or the length does not match the number of
        detection frames, we fall back to reconstructing Time_s from the
        config's `frame_interval`, which is only correct when acquisition
        is uniform at that interval. The fallback is logged so silent
        drift between real acquisition times and the config value cannot
        go unnoticed.
        """
        num_frames = len(self.results['protrusion_lengths_px'])

        if time_points is not None and len(time_points) == num_frames:
            time_col = list(time_points)
        else:
            frame_interval = self.params.get('experiment_parameters', {}).get('frame_interval', 0.2)
            time_col = [i * frame_interval for i in range(num_frames)]
            if time_points is None:
                logger.warning(
                    f"export_results_to_csv ({experiment_id}): no time_points supplied; "
                    f"Time_s reconstructed from config frame_interval={frame_interval}s. "
                    f"This will be wrong for non-uniform or non-{frame_interval}s acquisition."
                )
            else:
                logger.warning(
                    f"export_results_to_csv ({experiment_id}): time_points length "
                    f"({len(time_points)}) != num_frames ({num_frames}); falling back to "
                    f"frame_interval={frame_interval}s. Time_s will be wrong for this trap."
                )

        df = pd.DataFrame({
            'Frame': list(range(num_frames)),
            'Time_s': time_col,
            'Protrusion_Length_px': self.results['protrusion_lengths_px'],
            'Protrusion_Length_um': self.results['protrusion_lengths_um'],
            # before the spike filter / smoothing, and which frames it replaced
            'Protrusion_Length_raw_um': self._raw_length_um_column(num_frames),
            'Protrusion_Length_mask_um': self._raw_length_um_column(num_frames, 'protrusion_lengths_mask_px'),
            'Spike_Removed': (list(self.results.get('spike_removed') or []) + [False] * num_frames)[:num_frames],
            'Protrusion_Area_um2': self.results['protrusion_area_um2'],
            'Body_Area_um2': self.results['body_area_um2'],
            'Total_Area_um2': self.results['total_area_um2'],
            'Linear_Size_Prot_um': self.results['linear_size_prot_um'],
            'Linear_Size_Body_um': self.results['linear_size_body_um'],
            'Linear_Size_Total_um': self.results['linear_size_total_um'],
            'Volume_Prot_um3': self.results['volume_prot_um3'],
            'Volume_Body_um3': self.results['volume_body_um3'],
            'Volume_Total_um3': self.results['volume_total_um3'],
            'Body_Solidity': self.results['body_solidity'],
            'Downstream_Intensity': self.results['downstream_intensities'],
            'Detection_Confidence': self.results['detection_confidence'],
            # Frames the cell was tracked (entry..exit); exit reason on the exit frame.
            'Tracked': [bool(e <= i <= x) for i, e, x in (
                (i, self.results.get('entry_frame_index') or 0,
                 self.results.get('exit_frame_index') if self.results.get('exit_frame_index') is not None else num_frames)
                for i in range(num_frames))],
            'Exit_Reason': [(self.results.get('exit_reason') or '') if i == self.results.get('exit_frame_index') else ''
                            for i in range(num_frames)],
            # Which cell (1, 2, ...) was in the trap in each frame; 0 = none tracked.
            # Only the selected cell (Tracked = True) has measurements.
            'Cell': [next((k + 1 for k, (e, x, _) in enumerate(self.results.get('cell_segments') or [])
                           if e <= i <= x), 0) for i in range(num_frames)],
        })

        created_files = []
        
        # --- 1. Export Full Data ---
        path_full = dir_full if dir_full else Path(output_dir)
        path_full.mkdir(parents=True, exist_ok=True)  
        
        filename_full = full_name or f"{experiment_id}_detection_full.csv" 
        full_path = path_full / filename_full
        df.to_csv(full_path, index=False)
        created_files.append(full_path)

        # --- 2. Optional: data truncated at the detected rupture ---
        if dir_filtered is None:
            return created_files
        path_filtered = Path(dir_filtered)
        path_filtered.mkdir(parents=True, exist_ok=True) 
        
        filename_filtered = f"{experiment_id}_detection_filtered.csv" 
        filtered_path = path_filtered / filename_filtered
        
        if self.results.get('rupture_detected') and self.results.get('rupture_frame_index') is not None:
            rup_idx = self.results['rupture_frame_index']
            df.iloc[:rup_idx+1].to_csv(filtered_path, index=False)
        else:
            df.to_csv(filtered_path, index=False)
        created_files.append(filtered_path)
        
        return created_files