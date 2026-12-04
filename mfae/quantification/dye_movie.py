# -*- coding: utf-8 -*-
"""
Dye uptake movie: Trap_XX_dye_masks.avi.

Each frame, from top to bottom:
    header   time, time from the pulse, frame number, which regions are past
             their uptake onset, RUPTURED after rupture
    panel 1  the dye image at ONE fixed contrast for the whole movie (a cell
             that takes up dye gets brighter), with the mask outlines:
             protrusion magenta, body cyan, tip and body pole yellow
    panel 2  uptake map: dF/F0 of every pixel inside the cell, against that
             pixel's own pre-pulse value (so a part of the cell that was
             already bright, e.g. thicker, does not look like uptake), on a
             fixed colour scale with a colour bar; outside the cell the dye
             image, dimmed
    traces   dF/F0 of tip, protrusion, body pole and body over the whole
             recording, the pulse, each onset (dot) and a cursor at this frame

The trap image is small (often ~130 x 50 px), so the panels are enlarged
SCALE times; outlines and text are drawn at the enlarged size so they stay
thin and never cover the cell.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from mfae import utils

logger = logging.getLogger(__name__)

SCALE = 3                      # enlargement of the trap image
HEADER_H = 40                  # px, two lines
TRACE_H = 130                  # px
CBAR_W = 64                    # px, colour bar + labels right of the uptake map
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (24, 24, 24)
TEXT = (235, 235, 235)
POLE_BGR = (0, 230, 255)       # yellow: tip and body pole outlines
RUPTURE_BGR = (40, 40, 230)
PULSE_BGR = (76, 95, 215)      # same red as the pulse lines in the figures
# region colours as in the figures, body lightened to show on the dark strip
REGION_BGR = {'tip': utils.hex_to_bgr('#F0A800'), 'prot': utils.hex_to_bgr('#1BA8B0'),
              'pole': utils.hex_to_bgr('#D6409F'), 'body': (200, 175, 150)}
REGION_TEXT = {'tip': 'tip', 'prot': 'protrusion', 'pole': 'body pole', 'body': 'body'}


def _fixed_contrast(dye_frames: Sequence[np.ndarray], cell_masks: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Display range for the whole movie: 1st percentile of every pixel to the 99.7th of the cell."""
    every = max(1, len(dye_frames) // 60)
    allpx, cellpx = [], []
    for img, m in zip(dye_frames[::every], cell_masks[::every]):
        if img is None:
            continue
        allpx.append(img.ravel()[::7])
        if m is not None and np.any(m):
            cellpx.append(img[m > 0])
    if not allpx:
        return 0.0, 1.0
    lo = float(np.percentile(np.concatenate(allpx), 1))
    hi = float(np.percentile(np.concatenate(cellpx), 99.7)) if cellpx else float(np.percentile(np.concatenate(allpx), 99.7))
    return lo, (hi if hi > lo else lo + 1.0)


def _uptake_vmax(dff_maps: Sequence[np.ndarray]) -> float:
    """Top of the uptake colour scale: 99th percentile of dF/F0 in the cell, at least 0.05."""
    vals = [d[np.isfinite(d)] for d in dff_maps if d is not None]
    vals = np.concatenate(vals) if vals else np.array([])
    vals = vals[vals > 0]
    return max(0.05, float(np.percentile(vals, 99))) if vals.size else 0.05


def _enlarge(img: np.ndarray, interp=cv2.INTER_CUBIC) -> np.ndarray:
    return cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=interp)


def _outline(canvas: np.ndarray, mask: Optional[np.ndarray], colour, thickness: int = 1) -> None:
    if mask is None or not np.any(mask):
        return
    big = _enlarge((mask > 0).astype(np.uint8), cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, contours, -1, colour, thickness, cv2.LINE_AA)


def _colourbar(height: int, vmax: float) -> np.ndarray:
    bar = np.full((height, CBAR_W, 3), BG, np.uint8)
    top, bottom = 16, height - 8
    ramp = np.linspace(255, 0, bottom - top).astype(np.uint8)[:, None].repeat(12, axis=1)
    bar[top:bottom, 6:18] = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)
    for frac in (0.0, 0.5, 1.0):
        y = int(bottom - frac * (bottom - top))
        cv2.line(bar, (18, y), (22, y), TEXT, 1)
        cv2.putText(bar, f"{frac * vmax:.2g}" + ("+" if frac == 1.0 else ""), (24, y + 4),
                    FONT, 0.35, TEXT, 1, cv2.LINE_AA)
    cv2.putText(bar, "dF/F0", (4, 11), FONT, 0.36, TEXT, 1, cv2.LINE_AA)
    return bar


class _TraceStrip:
    """The dF/F0 traces, drawn once; each frame adds the cursor."""

    def __init__(self, width: int, times: np.ndarray, traces: Dict[str, np.ndarray],
                 onsets: Dict[str, Optional[float]], pulse_time: Optional[float],
                 rupture_time: Optional[float]):
        self.w, self.h = width, TRACE_H
        self.left, self.right, self.top, self.bottom = 44, width - 8, 34, TRACE_H - 16
        self.t = np.asarray(times, dtype=float)
        finite = np.concatenate([v[np.isfinite(v)] for v in traces.values()] + [np.array([0.0])])
        lo, hi = float(min(0.0, np.percentile(finite, 0.5))), float(np.percentile(finite, 99.5))
        if hi - lo < 0.05:
            hi = lo + 0.05
        self.lo, self.hi = lo, hi
        self.t0, self.t1 = float(self.t[0]), float(self.t[-1]) if self.t[-1] > self.t[0] else float(self.t[0]) + 1
        img = np.full((self.h, self.w, 3), BG, np.uint8)
        cv2.rectangle(img, (self.left, self.top), (self.right, self.bottom), (70, 70, 70), 1)
        y0 = self.y(0.0)
        cv2.line(img, (self.left, y0), (self.right, y0), (90, 90, 90), 1)
        for v in sorted({0.0, round(hi, 2)}):
            cv2.putText(img, f"{v:.2f}", (4, self.y(v) + 4), FONT, 0.33, TEXT, 1, cv2.LINE_AA)
        txt = "dF/F0 per region"
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.33, 1)
        cv2.putText(img, txt, ((self.left + self.right - tw) // 2, self.h - 3), FONT, 0.33, TEXT, 1, cv2.LINE_AA)
        if pulse_time is not None:
            x = self.x(pulse_time)
            cv2.line(img, (x, self.top), (x, self.bottom), PULSE_BGR, 1)
        if rupture_time is not None:
            x = self.x(rupture_time)
            cv2.line(img, (x, self.top), (x, self.bottom), RUPTURE_BGR, 2)
        for region, y in traces.items():
            run: List[Tuple[int, int]] = []
            for tt, v in zip(self.t, y):
                if np.isfinite(v):                          # a frame without the mask breaks the line
                    run.append((self.x(tt), self.y(v)))
                elif run:
                    self._poly(img, run, REGION_BGR[region])
                    run = []
            if run:
                self._poly(img, run, REGION_BGR[region])
            on = onsets.get(region)
            if on is not None and np.any(np.isfinite(y)):
                k = int(np.argmin(np.abs(self.t - on)))
                if np.isfinite(y[k]):
                    cv2.circle(img, (self.x(on), self.y(y[k])), 3, REGION_BGR[region], -1, cv2.LINE_AA)
        # legend above the plot, wrapped onto a second row if needed
        items = [(REGION_TEXT[r], REGION_BGR[r]) for r in traces]
        if pulse_time is not None:
            items.append(("pulse", PULSE_BGR))
        x, row = self.left, 0
        for label, colour in items:
            (tw, _), _ = cv2.getTextSize(label, FONT, 0.36, 1)
            if x + 20 + tw > self.right and x > self.left:
                x, row = self.left, row + 1
            yy = 10 + 13 * row
            cv2.line(img, (x, yy - 4), (x + 14, yy - 4), colour, 2)
            cv2.putText(img, label, (x + 18, yy), FONT, 0.36, TEXT, 1, cv2.LINE_AA)
            x += 30 + tw
        cv2.putText(img, f"{self.t0:.0f} s", (self.left, self.h - 3), FONT, 0.33, TEXT, 1, cv2.LINE_AA)
        txt = f"{self.t1:.0f} s"
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.33, 1)
        cv2.putText(img, txt, (self.right - tw, self.h - 3), FONT, 0.33, TEXT, 1, cv2.LINE_AA)
        self.base = img

    @staticmethod
    def _poly(img, pts, colour):
        if len(pts) == 1:
            cv2.circle(img, pts[0], 1, colour, -1)
        else:
            cv2.polylines(img, [np.array(pts, np.int32)], False, colour, 1, cv2.LINE_AA)

    def x(self, t: float) -> int:
        return int(round(self.left + (t - self.t0) / (self.t1 - self.t0) * (self.right - self.left)))

    def y(self, v: float) -> int:
        v = min(max(float(v), self.lo), self.hi)
        return int(round(self.bottom - (v - self.lo) / (self.hi - self.lo) * (self.bottom - self.top)))

    def at(self, t: float) -> np.ndarray:
        img = self.base.copy()
        x = self.x(t)
        cv2.line(img, (x, self.top), (x, self.bottom), (255, 255, 255), 1)
        return img


def baseline_map(dye_frames, cell_masks, results: Dict[str, Any], pipette_x: float,
                 width: int) -> Optional[np.ndarray]:
    """
    F0 of every pixel: its median over the baseline frames in which it was
    inside the cell (smoothed 3x3 like the frames).  A pixel the cell only
    covers later (the tip moving on) gets the F0 of its region instead: the
    protrusion's in the channel, the body's outside.  None without F0.
    """
    f0 = results.get('f0') or {}
    start = int(results.get('start_idx') or 0)
    b0, b1 = results.get('baseline_window') or (start, start)
    stack, inside = [], []
    for k in range(max(0, b0 - start), min(len(dye_frames), b1 - start)):
        img, m = dye_frames[k], cell_masks[k]
        if img is None or m is None:
            continue
        stack.append(cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0))
        inside.append(m > 0)
    shape = next((f.shape[:2] for f in dye_frames if f is not None), (1, width))
    fallback = np.broadcast_to(np.where(np.arange(width)[None, :] < pipette_x,
                                        float(f0.get('prot', np.nan)), float(f0.get('body', np.nan))),
                               shape)
    if stack:
        vals = np.where(np.array(inside), np.array(stack), np.nan)
        counts = np.sum(np.isfinite(vals), axis=0)
        out = np.sort(vals, axis=0)                       # NaN last: median of the finite values
        idx = np.clip((counts - 1) // 2, 0, None)
        out = np.take_along_axis(out, idx[None], axis=0)[0]
        out = np.where(counts > 0, out, fallback)
    else:
        out = fallback
    out = np.asarray(out, dtype=np.float32).copy()
    if not np.any(np.isfinite(out) & (out > 0)):
        return None
    out[~np.isfinite(out) | (out <= 0)] = np.nan
    return out


def write_dye_movie(save_path: Path, dye_frames: List[Optional[np.ndarray]],
                    masks: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]],
                    results: Dict[str, Any], pipette_x: float, tip_fraction: float,
                    pole_fraction: float, rupture_idx: Optional[int], n_total: int,
                    fps: int = 10) -> bool:
    """
    Write the movie for the frames of one cell.

    dye_frames / masks: one entry per row of results['time_s'] (the cell's
    frames from its entry on); masks are (mask_prot, mask_body), None where
    there is no mask.  rupture_idx and the onset indices in results are
    stack indices; results['start_idx'] is the stack index of row 0.
    Returns False if there was nothing to write.
    """
    from mfae.quantification.dye_uptake import dff_trace

    times = np.asarray(results.get('time_s', []), dtype=float)
    n = min(len(times), len(dye_frames), len(masks))
    if n == 0 or all(f is None for f in dye_frames[:n]):
        return False
    start = int(results.get('start_idx') or 0)
    h, w = next(f.shape[:2] for f in dye_frames[:n] if f is not None)

    cell = [None if mp is None or mb is None else cv2.bitwise_or(mp, mb) for mp, mb in masks[:n]]
    lo, hi = _fixed_contrast(dye_frames[:n], cell)
    f0_map = baseline_map(dye_frames[:n], cell, results, pipette_x, w)
    have_f0 = f0_map is not None

    def dff_map(i):
        img, m = dye_frames[i], cell[i]
        if not have_f0 or img is None or m is None or not np.any(m):
            return None
        sm = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)    # display only: less pixel noise
        d = (sm - f0_map) / f0_map
        d[m == 0] = np.nan
        return d

    every = max(1, n // 80)
    vmax = _uptake_vmax([dff_map(i) for i in range(0, n, every)])

    pulse_idx = results.get('pulse_frame_idx')
    pulse_time = (float(times[pulse_idx - start]) if pulse_idx is not None
                  and 0 <= pulse_idx - start < n else None)
    rupture_local = (rupture_idx - start) if rupture_idx is not None and rupture_idx < n_total else None
    rupture_time = float(times[rupture_local]) if rupture_local is not None and 0 <= rupture_local < n else None
    regions = ('tip', 'prot', 'pole', 'body')
    traces = {r: dff_trace(results, r)[:n] for r in regions}
    traces = {r: v for r, v in traces.items() if v.size and np.any(np.isfinite(v))}
    onsets = {r: results.get(f'{r}_onset_time_s') for r in regions}
    onset_idx = {r: results.get(f'{r}_onset_frame_idx') for r in regions}

    pw, ph = w * SCALE, h * SCALE
    width = pw + CBAR_W
    strip = _TraceStrip(width, times[:n], traces, onsets, pulse_time, rupture_time) if traces else None
    height = HEADER_H + 2 * ph + 4 + (TRACE_H if strip else 0)
    cbar = _colourbar(ph, vmax)

    writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (width, height), isColor=True)
    if not writer.isOpened():
        logger.warning(f"Could not open {save_path.name} for writing.")
        return False
    try:
        for i in range(n):
            img = dye_frames[i]
            if img is None:
                continue
            mp, mb = masks[i]
            actual = start + i
            frame = np.full((height, width, 3), BG, np.uint8)

            # --- header -----------------------------------------------------
            head = f"t = {times[i]:.1f} s"
            if pulse_time is not None:
                head += f"  (pulse {times[i] - pulse_time:+.0f} s)"
            head += f"   frame {actual + 1}/{n_total}"
            cv2.putText(frame, head, (6, 16), FONT, 0.45, TEXT, 1, cv2.LINE_AA)
            past = [REGION_TEXT[r] for r in regions if onset_idx.get(r) is not None and actual >= onset_idx[r]]
            tag = ("onset: " + ", ".join(past)) if past else ""
            if rupture_local is not None and i >= rupture_local:
                tag = ("RUPTURED  " + tag).strip()
            if tag:
                cv2.putText(frame, tag, (6, 34), FONT, 0.4,
                            RUPTURE_BGR if tag.startswith("RUPTURED") else POLE_BGR, 1, cv2.LINE_AA)

            # --- panel 1: dye at fixed contrast + outlines ------------------
            grey = np.clip((img.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
            p1 = cv2.cvtColor(_enlarge(grey), cv2.COLOR_GRAY2BGR)
            p2_bg = (p1.astype(np.float32) * 0.45).astype(np.uint8)
            x_pip = int(round((pipette_x + 0.5) * SCALE))
            for p in (p1,):
                cv2.line(p, (x_pip, 0), (x_pip, ph), (200, 200, 200), 1)
                _outline(p, mb, utils.MASK_OUTLINE_BODY)
                _outline(p, mp, utils.MASK_OUTLINE_PROT)
                if mp is not None:
                    _outline(p, utils.build_tip_mask(mp, tip_fraction), POLE_BGR)
                if mb is not None:
                    _outline(p, utils.build_pole_mask(mb, pole_fraction), POLE_BGR)
            cv2.putText(p1, "dye (fixed contrast)", (4, ph - 5), FONT, 0.38, TEXT, 1, cv2.LINE_AA)

            # --- panel 2: uptake map ----------------------------------------
            p2 = p2_bg
            d = dff_map(i)
            if d is not None:
                inside = np.isfinite(d)
                lvl = np.zeros(d.shape, np.uint8)
                lvl[inside] = np.clip(d[inside] / vmax * 255, 0, 255).astype(np.uint8)
                col = cv2.applyColorMap(_enlarge(lvl), cv2.COLORMAP_INFERNO)
                big_in = _enlarge(inside.astype(np.uint8), cv2.INTER_NEAREST) > 0
                p2[big_in] = col[big_in]
                _outline(p2, cell[i], (160, 160, 160))
                if mp is not None:
                    _outline(p2, utils.build_tip_mask(mp, tip_fraction), POLE_BGR)
                if mb is not None:
                    _outline(p2, utils.build_pole_mask(mb, pole_fraction), POLE_BGR)
            cv2.line(p2, (x_pip, 0), (x_pip, ph), (120, 120, 120), 1)
            cv2.putText(p2, "uptake: dF/F0 in the cell", (4, ph - 5), FONT, 0.38, TEXT, 1, cv2.LINE_AA)

            y = HEADER_H
            frame[y:y + ph, :pw] = p1
            frame[y + ph + 4:y + 2 * ph + 4, :pw] = p2
            frame[y + ph + 4:y + 2 * ph + 4, pw:pw + CBAR_W] = cbar
            if rupture_local is not None and i >= rupture_local:
                frame[y:y + 2 * ph + 4, :4] = RUPTURE_BGR
            if strip is not None:
                frame[height - TRACE_H:, :] = strip.at(float(times[i]))
            writer.write(frame)
    finally:
        writer.release()
    return True
