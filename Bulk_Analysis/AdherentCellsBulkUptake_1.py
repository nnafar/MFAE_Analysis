#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PI Uptake — single-cell TIFF pipeline  [Step 1 of 2]
=====================================================
Segments every cell from the EGFP channel, then follows each cell through
the time series and measures its PI uptake and morphology frame by frame.

How cells are defined
---------------------
1. Reference segmentation on the EGFP frame at GFP_MASK_FRAME (pre-pulse):
   contrast enhancement (CONTRAST_METHOD) + threshold, then each cell is
   outlined at its own brightness (EDGE_FRACTION of its peak), and touching
   cells are split with a watershed.
   Each cell gets a Cell_ID. Every object is analysed; optional filters
   (edge, size, faint) are off by default. Tune with SegmentationPreview.py.
2. Each cell owns a "territory" = its outline grown by TERRITORY_UM. Adherent
   cells move very little, so no tracking is needed: in every frame the EGFP
   pixels inside a cell's territory belong to that cell.
3. Per frame and per cell:
     PI      mean PI inside the cell's reference outline (PI_MASK_MODE="fixed")
             or inside that frame's EGFP outline (PI_MASK_MODE="per_frame")
     Bkg     median PI of pixels > BACKGROUND_GAP_PX away from any cell
     Area    EGFP-positive area inside the territory (captures swelling)
     Solidity of that area

Outputs (in OUTPUT_DIR)
-----------------------
PI_uptake_per_cell.csv                 all cells, all experiments (used by Step 2)
cells_Exp-01_50V.png                   reference outlines with Cell_IDs — CHECK THESE
segmentation/Exp-01_50V.npz            the cell outlines (used by Step 2 per-cell plots)
MFAE_format/Exp-01_50V/cell_001_detection_full_MASK.csv
                                       one file per cell, same columns as the MFAE
                                       device output (+ extra columns at the end)

MFAE column mapping
-------------------
Body_Area_um2 = cell area            Linear_Size_* = sqrt(area)   Volume_* = Linear_Size³
Total_* = Body_* (no protrusions)    Body_Solidity = solidity
Downstream_Intensity = background-subtracted PI      Detection_Confidence = 1 if cell visible
Protrusion_*, Auto_* = empty
"""

import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage import exposure, feature, filters, measure, morphology, segmentation
from skimage.transform import resize

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  –  edit these before running
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(r"D:\Sophie_Data\2026\MFAE\Bulk_40X_PI_Uptake_120V_140V_160V_240V_0V\B_rawdatatiff")
OUTPUT_DIR = Path(r"D:\Sophie_Data\2026\MFAE\Bulk_40X_PI_Uptake_120V_140V_160V_240V_0V\C_Analysis")

# µm per pixel. None = read from TIFF metadata (stops with a message if it can't).
PIXEL_SIZE_UM: Optional[float] = 0.256     # 40X oil objective

# Channel names as they appear in the filename after "_tNNN_"
GFP_TAG = "EGFP_ORG"
PI_TAG  = None          # None = auto-detect the one other "*_ORG" channel, or e.g. "PI_ORG"

# ── Segmentation ─────────────────────────────────────────────────────────────
GFP_MASK_FRAME       = 0        # 0-based EGFP frame used to define the cells (pre-pulse)

# Segmentation = contrast enhancement → threshold → (optional) per-cell outline.
# Use SegmentationPreview.py to compare settings quickly before a full run.
SMOOTH_SIGMA_PX      = 1.5      # light smoothing before thresholding (0 = off)

# Contrast enhancement applied before the threshold:
#   "none"   linear (bright cells dominate the threshold)
#   "log"    compresses bright values → dim cells stand out
#   "gamma"  like log, strength set by CONTRAST_GAMMA (0.3 strong … 1.0 none)
#   "clahe"  local contrast equalisation: each region gets its own contrast,
#            good when brightness varies a lot across the field
CONTRAST_METHOD      = "log"
CONTRAST_GAMMA       = 0.5
CLAHE_TILE_UM        = 60.0     # region size for "clahe" (≈ 3–4 cell diameters)
CLAHE_CLIP           = 0.02     # "clahe" strength (higher = more contrast, more noise)

THRESHOLD_METHOD     = "otsu"   # "otsu" | "li" (lower, bigger outlines) | "triangle"
                                # (lowest, for dim cells) | "manual"
MANUAL_THRESHOLD     = 0.2      # for "manual": 0–1 on the contrast-enhanced image

# Per-cell outline: after finding a cell, re-draw its edge at EDGE_FRACTION of
# that cell's own peak brightness, so bright cells don't include their glow.
# None = keep the outline from the threshold above.
EDGE_FRACTION: Optional[float] = 0.3
DILATION_RADIUS      = 0        # px added around each outline

SPLIT_TOUCHING_CELLS = True     # watershed to separate touching cells
SPLIT_MIN_DISTANCE_UM = 8.0     # min distance between cell centres. Raise if cells are
                                # cut in pieces, lower if neighbours stay merged.

# Optional filters — all OFF by default, every detected object is analysed.
MIN_CELL_AREA_UM2    = 20.0     # only removes specks of noise; set 0 to keep everything
MAX_CELL_AREA_UM2: Optional[float] = None    # e.g. 3000 to drop unsplit clumps
MIN_REL_BRIGHTNESS: Optional[float] = None   # e.g. 0.2 to drop very faint blobs
EXCLUDE_BORDER_CELLS = False    # True = drop cells cut off by the image edge

TERRITORY_UM         = 5.0      # how far a cell may grow/move and still count as itself
BACKGROUND_GAP_PX    = 10       # background = pixels at least this far from any cell

PI_MASK_MODE         = "fixed"  # "fixed" (reference outline) | "per_frame"
COMPUTE_SOLIDITY     = True     # per-cell solidity every frame (slower)

FRAME_INTERVAL_S     = 3.124
CHUNK_SIZE           = 50       # frames per channel in RAM at once
WRITE_MFAE_FILES     = True     # one MFAE-format CSV per cell

# ── Pulse frame ──────────────────────────────────────────────────────────────
# Parsed from "pulseat15thframe" in the folder name. "15th" counted from 1
# (like Fiji) → Python index 14. Set to False if you counted from 0.
PULSE_NAME_IS_1_BASED = True
PULSE_FRAMES: dict = {}         # optional overrides, 0-based, e.g. {"3": 16}

# ─────────────────────────────────────────────────────────────────────────────
MFAE_COLUMNS = [
    "Frame", "Time_s",
    "Protrusion_Length_px", "Protrusion_Length_um", "Protrusion_Area_um2",
    "Body_Area_um2", "Total_Area_um2",
    "Linear_Size_Prot_um", "Linear_Size_Body_um", "Linear_Size_Total_um",
    "Volume_Prot_um3", "Volume_Body_um3", "Volume_Total_um3",
    "Body_Solidity", "Downstream_Intensity", "Detection_Confidence",
    "Auto_Entry_Frame", "Auto_Exit_Frame", "Auto_Rupture_Frame",
]
EXTRA_COLUMNS = ["Time_From_Pulse_s", "Pulse_Frame", "PI_Raw", "PI_Background",
                 "PI_Norm", "Cell_ID", "Centroid_X_px", "Centroid_Y_px",
                 "Voltage", "Experiment"]

FOLDER_RE = re.compile(r"Experiment-(\d+)_(\d+V)_", re.IGNORECASE)
FRAME_RE  = re.compile(r"_t(\d+)_(.+)$", re.IGNORECASE)

# ─────────────────────────────────────────────────────────────────────────────
# FILE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def find_voltage_folders(base: Path) -> dict:
    groups: dict = {}
    for item in sorted(base.iterdir()):
        m = FOLDER_RE.match(item.name)
        if m and item.is_dir():
            groups.setdefault(m.group(2).upper(), []).append(item)
    return groups


def frames_by_channel(folder: Path) -> dict:
    chans = defaultdict(list)
    for f in folder.glob("*.tif"):
        m = FRAME_RE.search(f.stem)
        if m:
            chans[m.group(2)].append((int(m.group(1)), f))
    return {tag: [p for _, p in sorted(lst)] for tag, lst in chans.items()}


def pick_pi_tag(chans: dict) -> Optional[str]:
    if PI_TAG is not None:
        return PI_TAG if PI_TAG in chans else None
    others = [t for t in chans if t != GFP_TAG and t.upper().endswith("ORG")]
    return others[0] if len(others) == 1 else None


def find_pulse_frame(folder: Path, exp_num: str) -> Optional[int]:
    if exp_num in PULSE_FRAMES:
        return PULSE_FRAMES[exp_num]
    m = re.search(r"pulseat(\d+)", folder.name, re.IGNORECASE)
    if m:
        n = int(m.group(1))
        return n - 1 if PULSE_NAME_IS_1_BASED else n
    return None


def read_pixel_size_um(path: Path) -> Optional[float]:
    """OME PhysicalSizeX, else ImageJ/TIFF resolution tags. µm/px or None."""
    try:
        with tifffile.TiffFile(str(path)) as tf:
            if tf.ome_metadata:
                m = re.search(r'PhysicalSizeX="([\d.eE+-]+)"', tf.ome_metadata)
                if m:
                    return float(m.group(1))
            tags = tf.pages[0].tags
            xr = tags.get("XResolution")
            if xr is None:
                return None
            num, den = xr.value
            if not num:
                return None
            size = den / num
            unit = str((tf.imagej_metadata or {}).get("unit", "")).lower()
            if unit in ("micron", "microns", "um", "µm", "\\u00b5m"):
                return size
            ru = tags.get("ResolutionUnit")
            if ru is not None and int(ru.value) == 3:          # centimetre
                return size * 1e4
    except Exception:
        pass
    return None


def load_single_frame(path: Path) -> np.ndarray:
    img = tifffile.imread(str(path)).astype(np.float32)
    while img.ndim > 2:
        img = img[0] if img.shape[0] <= img.shape[-1] else img[..., 0]
    return img


def _read_chunk(paths: list) -> np.ndarray:
    chunk = tifffile.imread([str(p) for p in paths])
    if chunk.ndim == 2:
        chunk = chunk[np.newaxis]
    elif chunk.ndim == 4:
        chunk = chunk[:, 0, :, :]
    return chunk.astype(np.float32)


def resize_labels(lab: np.ndarray, shape: tuple) -> np.ndarray:
    if lab.shape == shape:
        return lab
    return resize(lab, shape, order=0, preserve_range=True,
                  anti_aliasing=False).astype(lab.dtype)

# ─────────────────────────────────────────────────────────────────────────────
# SEGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def smooth(img: np.ndarray) -> np.ndarray:
    return filters.gaussian(img, SMOOTH_SIGMA_PX, preserve_range=True) if SMOOTH_SIGMA_PX else img


def enhance_contrast(s: np.ndarray, px_um: float, method: Optional[str] = None) -> np.ndarray:
    """Scale to 0–1 (0.5–99.9 percentile) and apply the chosen contrast curve."""
    method = method or CONTRAST_METHOD
    lo, hi = np.percentile(s, [0.5, 99.9])
    x = np.clip((s - lo) / ((hi - lo) or 1.0), 0, 1)
    if method == "log":
        return np.log1p(x * 100) / np.log1p(100)
    if method == "gamma":
        return x ** CONTRAST_GAMMA
    if method == "clahe":
        tile = max(8, int(round(CLAHE_TILE_UM / px_um)))
        return exposure.equalize_adapthist(x, kernel_size=tile, clip_limit=CLAHE_CLIP)
    return x


def threshold_value(e: np.ndarray, method: Optional[str] = None) -> float:
    method = method or THRESHOLD_METHOD
    if method == "li":
        return filters.threshold_li(e)
    if method == "triangle":
        return filters.threshold_triangle(e)
    if method == "manual":
        return MANUAL_THRESHOLD
    return filters.threshold_otsu(e)


def outline_by_object(s: np.ndarray, regions: np.ndarray, ids: np.ndarray, bg: float) -> np.ndarray:
    """Within each labelled region keep pixels above bg + EDGE_FRACTION × (peak − bg)."""
    if len(ids) == 0:
        return np.zeros(s.shape, bool)
    if EDGE_FRACTION is None:
        cell = regions > 0
    else:
        peak = ndi.maximum(s, regions, ids)
        lut = np.full(int(regions.max()) + 1, np.inf)
        lut[ids] = bg + EDGE_FRACTION * (np.asarray(peak) - bg)
        cell = (s > lut[regions]) & (regions > 0)
    cell = ndi.binary_fill_holes(cell)
    if DILATION_RADIUS > 0:
        cell = morphology.binary_dilation(cell, morphology.disk(DILATION_RADIUS)) & (regions > 0)
    return cell


def detect_cells(gfp: np.ndarray, min_px: int, px_um: float):
    """Contrast-enhance + threshold. Returns smoothed image, detection labels, background."""
    s = smooth(gfp)
    e = enhance_contrast(s, px_um)
    det = ndi.binary_fill_holes(e > threshold_value(e))
    if min_px > 0:
        det = morphology.remove_small_objects(det, min_px)
    outside = ~morphology.binary_dilation(det, morphology.disk(5))
    bg = float(np.median(s[outside])) if outside.any() else float(np.median(s))
    return s, measure.label(det), bg


def segment_cells(gfp: np.ndarray, px_um: float):
    """
    Returns
      all_labels : every object (incl. dropped ones), used for background + territories
      keep_ids   : label values of the cells that are analysed
      dropped    : {reason: count}
    """
    min_px = int(MIN_CELL_AREA_UM2 / px_um ** 2) if MIN_CELL_AREA_UM2 else 0
    s, det_labels, bg = detect_cells(gfp, min_px, px_um)
    mask = outline_by_object(s, det_labels, np.arange(1, det_labels.max() + 1), bg)
    if min_px > 0:
        mask = morphology.remove_small_objects(mask, min_px)
    if SPLIT_TOUCHING_CELLS:
        dist = ndi.distance_transform_edt(mask)
        dist = filters.gaussian(dist, sigma=2)
        min_d = max(1, int(round(SPLIT_MIN_DISTANCE_UM / px_um)))
        coords = feature.peak_local_max(dist, min_distance=min_d,
                                        labels=measure.label(mask), exclude_border=False)
        markers = np.zeros(mask.shape, dtype=np.int32)
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        labels = segmentation.watershed(-dist, markers, mask=mask)
    else:
        labels = measure.label(mask)
    labels, _, _ = segmentation.relabel_sequential(labels)

    px_area = px_um ** 2
    border = set(np.unique(np.concatenate([labels[0], labels[-1],
                                           labels[:, 0], labels[:, -1]]))) - {0}
    ids = np.arange(1, labels.max() + 1)
    contrast = np.asarray(ndi.maximum(s, labels, ids)) - bg if len(ids) else np.array([])
    faint_cut = (MIN_REL_BRIGHTNESS * np.median(contrast)
                 if MIN_REL_BRIGHTNESS and len(ids) else -np.inf)
    keep, dropped = [], {"edge": 0, "size": 0, "faint": 0}
    for p in measure.regionprops(labels):
        a = p.area * px_area
        if EXCLUDE_BORDER_CELLS and p.label in border:
            dropped["edge"] += 1
        elif (MIN_CELL_AREA_UM2 and a < MIN_CELL_AREA_UM2) or \
             (MAX_CELL_AREA_UM2 and a > MAX_CELL_AREA_UM2):
            dropped["size"] += 1
        elif contrast[p.label - 1] < faint_cut:
            dropped["faint"] += 1
        else:
            keep.append(p.label)
    return labels.astype(np.int32), np.array(keep, dtype=np.int32), dropped


def frame_cell_mask(gfp: np.ndarray, territory_all: np.ndarray, all_ids: np.ndarray,
                    outside: np.ndarray) -> np.ndarray:
    """Per-frame outline: same per-cell threshold rule, inside each cell's territory."""
    s = smooth(gfp)
    bg = float(np.median(s[outside])) if outside.any() else float(np.median(s))
    return outline_by_object(s, territory_all, all_ids, bg)


def background_mask(any_cell: np.ndarray) -> np.ndarray:
    grown = (morphology.binary_dilation(any_cell, morphology.disk(BACKGROUND_GAP_PX))
             if BACKGROUND_GAP_PX > 0 else any_cell)
    return ~grown


def save_cell_overlay(gfp, pi, all_labels, keep_ids, dropped, out: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kept = np.isin(all_labels, keep_ids)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, img, name in zip(axes, [gfp, pi], ["EGFP (segmentation source)", "PI (first frame)"]):
        lo, hi = np.percentile(img, [1, 99.5])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        ax.contour(kept, levels=[0.5], colors="#00b894", linewidths=0.7)
        ax.contour((all_labels > 0) & ~kept, levels=[0.5], colors="#f47230", linewidths=0.5)
        ax.set_title(name); ax.axis("off")
    bounds = segmentation.find_boundaries(np.where(kept, all_labels, 0), mode="inner")
    axes[0].contour(bounds, levels=[0.5], colors="#00b894", linewidths=0.4)
    for cid, p in enumerate((p for p in measure.regionprops(all_labels) if p.label in set(keep_ids)), 1):
        y, x = p.centroid
        axes[0].text(x, y, str(cid), color="white", fontsize=7, ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.1", fc="black", ec="none", alpha=0.5))
    why = ", ".join(f"{n} {k}" for k, n in dropped.items() if n) or "none"
    fig.suptitle(f"{title}  —  green = analysed ({len(keep_ids)} cells), "
                 f"orange = dropped ({why})", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(out, dpi=150); plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# PER-FRAME MEASUREMENT
# ─────────────────────────────────────────────────────────────────────────────

def measure_experiment(gfp_files, pi_files, all_labels, keep_ids, px_um):
    """Returns dict of arrays, shape (n_frames, n_cells)."""
    n_t, n_c = min(len(gfp_files), len(pi_files)), len(keep_ids)
    res = {k: np.full((n_t, n_c), np.nan) for k in ("pi", "area", "solidity")}
    res["bg"] = np.full(n_t, np.nan)

    # Territories: grow ALL objects so dropped cells keep their own pixels,
    # then keep only the analysed ones.
    grow_px = max(1, int(round(TERRITORY_UM / px_um)))
    territory_all = segmentation.expand_labels(all_labels, distance=grow_px)
    all_ids = np.unique(all_labels[all_labels > 0])
    outside = ~morphology.binary_dilation(territory_all > 0, morphology.disk(5))
    territory = np.where(np.isin(territory_all, keep_ids), territory_all, 0)
    ref_kept  = np.where(np.isin(all_labels, keep_ids), all_labels, 0)
    fixed_bg  = background_mask(all_labels > 0)
    px_area   = px_um ** 2
    id_to_col = {lab: j for j, lab in enumerate(keep_ids)}

    for i in range(0, n_t, CHUNK_SIZE):
        pi_chunk  = _read_chunk(pi_files[i: i + CHUNK_SIZE])
        gfp_chunk = _read_chunk(gfp_files[i: i + CHUNK_SIZE])
        if pi_chunk.shape[1:] != all_labels.shape:          # PI camera size differs
            ref_pi = resize_labels(ref_kept, pi_chunk.shape[1:])
            bg_pi  = resize_labels(fixed_bg.astype(np.uint8), pi_chunk.shape[1:]).astype(bool)
            terr_pi = resize_labels(territory, pi_chunk.shape[1:])
        else:
            ref_pi, bg_pi, terr_pi = ref_kept, fixed_bg, territory

        for k in range(pi_chunk.shape[0]):
            t = i + k
            frame_mask = frame_cell_mask(gfp_chunk[k], territory_all, all_ids, outside)
            cells_now  = np.where(frame_mask, territory, 0)    # this frame's outline per cell

            # morphology
            res["area"][t] = ndi.sum(frame_mask, territory, keep_ids) * px_area
            if COMPUTE_SOLIDITY:
                for p in measure.regionprops(cells_now):
                    res["solidity"][t, id_to_col[p.label]] = p.solidity

            # PI
            pi = pi_chunk[k]
            if PI_MASK_MODE == "fixed":
                lab, bgm = ref_pi, bg_pi
            else:
                lab = np.where(resize_labels(frame_mask.astype(np.uint8), pi.shape).astype(bool),
                               terr_pi, 0)
                bgm = background_mask(lab > 0)
            res["pi"][t] = ndi.mean(pi, lab, keep_ids)
            bgv = pi[bgm]
            res["bg"][t] = float(np.median(bgv)) if bgv.size else np.nan

        del pi_chunk, gfp_chunk
        print(f"    frames {i+1}–{min(i+CHUNK_SIZE, n_t)} / {n_t}", flush=True)

    res["area"][res["area"] == 0] = np.nan                  # cell not visible
    return res

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    v_groups = find_voltage_folders(BASE_DIR)
    if not v_groups:
        print(f"No experiment folders found in {BASE_DIR}.")
        return
    print(f"Found voltage groups: {sorted(v_groups, key=lambda v: int(v[:-1]))}")

    csv_path = OUTPUT_DIR / "PI_uptake_per_cell.csv"
    if csv_path.exists():
        done_df = pd.read_csv(csv_path, dtype={"experiment": str})
        already_done = set(done_df["folder"].unique())
        frames = [done_df]
        print(f"Resuming: {len(already_done)} folders already in {csv_path.name}. "
              f"Delete the CSV to reprocess everything.")
    else:
        already_done, frames = set(), []

    px_um = PIXEL_SIZE_UM

    for voltage, folders in sorted(v_groups.items(), key=lambda kv: int(kv[0][:-1])):
        print(f"\n{'─'*60}\n  Voltage: {voltage}  ({len(folders)} replicate(s))")

        for folder in folders:
            exp_num = FOLDER_RE.match(folder.name).group(1)
            tag = f"Exp-{int(exp_num):02d}_{voltage}"
            if folder.name in already_done:
                print(f"  Skipping {tag} (already done)")
                continue

            chans = frames_by_channel(folder)
            counts = {t: len(v) for t, v in chans.items()}
            gfp_files, pi_tag = chans.get(GFP_TAG, []), pick_pi_tag(chans)
            if not gfp_files:
                print(f"  WARNING {tag}: no '{GFP_TAG}' frames. Found {counts} — skipping.")
                continue
            if pi_tag is None:
                print(f"  WARNING {tag}: could not identify the PI channel. Found {counts}. "
                      f"Set PI_TAG in the config — skipping.")
                continue
            pi_files = chans[pi_tag]

            if px_um is None:
                px_um = read_pixel_size_um(gfp_files[0])
                if px_um is None or not (0.01 < px_um < 10):
                    print("\n  ERROR: could not read the pixel size from the TIFF metadata.\n"
                          "  Set PIXEL_SIZE_UM at the top of the script (µm per pixel) and run again.")
                    return
                print(f"  Pixel size from metadata: {px_um:.4f} µm/px")

            pulse_frame = find_pulse_frame(folder, exp_num)
            if pulse_frame is None:
                print(f"  WARNING {tag}: no pulse frame in name or PULSE_FRAMES — skipping.")
                continue
            if GFP_MASK_FRAME >= pulse_frame:
                print(f"  WARNING {tag}: GFP_MASK_FRAME is not before the pulse.")

            # ── Define cells ─────────────────────────────────────────
            gfp0 = load_single_frame(gfp_files[min(GFP_MASK_FRAME, len(gfp_files) - 1)])
            all_labels, keep_ids, dropped = segment_cells(gfp0, px_um)
            save_cell_overlay(gfp0, load_single_frame(pi_files[0]), all_labels, keep_ids,
                              dropped, OUTPUT_DIR / f"cells_{tag}.png", tag)
            seg_dir = OUTPUT_DIR / "segmentation"            # used by Step 2 per-cell plots
            seg_dir.mkdir(exist_ok=True)
            np.savez_compressed(seg_dir / f"{tag}.npz", labels=all_labels, keep_ids=keep_ids,
                                px_um=px_um, gfp_frame=GFP_MASK_FRAME)
            if len(keep_ids) == 0:
                print(f"  WARNING {tag}: no cells passed the filters — see cells_{tag}.png.")
                continue
            print(f"  {tag}: {len(keep_ids)} cells "
                  f"({all_labels.max() - len(keep_ids)} dropped), "
                  f"{len(pi_files)} {pi_tag} frames", flush=True)

            # ── Measure ──────────────────────────────────────────────
            r = measure_experiment(gfp_files, pi_files, all_labels, keep_ids, px_um)
            n_t, n_c = r["pi"].shape
            bgsub = r["pi"] - r["bg"][:, None]
            pre = slice(max(0, pulse_frame - 5), pulse_frame) if pulse_frame > 0 else slice(0, 1)
            f0 = np.nanmean(r["pi"][pre], axis=0)                 # per cell
            norm = (r["pi"] - f0) / f0

            props = {p.label: p.centroid for p in measure.regionprops(all_labels)}
            frame_idx = np.arange(n_t)
            t_rel = np.round((frame_idx - pulse_frame) * FRAME_INTERVAL_S, 4)

            exp_df = pd.DataFrame({
                "voltage": voltage, "experiment": exp_num, "folder": folder.name,
                "cell_id": np.tile(np.arange(1, n_c + 1), n_t),
                "frame": np.repeat(frame_idx, n_c),
                "pulse_frame": pulse_frame,
                "timepoint_s": np.repeat(t_rel, n_c),
                "mean_pi": r["pi"].ravel(),
                "pi_background": np.repeat(r["bg"], n_c),
                "mean_pi_bgsub": bgsub.ravel(),
                "f0": np.tile(f0, n_t),
                "mean_pi_norm": norm.ravel(),
                "area_um2": r["area"].ravel(),
                "solidity": r["solidity"].ravel(),
            })
            frames.append(exp_df)
            pd.concat(frames, ignore_index=True).to_csv(csv_path, index=False)

            # ── MFAE-format, one file per cell ───────────────────────
            if WRITE_MFAE_FILES:
                cell_dir = OUTPUT_DIR / "MFAE_format" / tag
                cell_dir.mkdir(parents=True, exist_ok=True)
                for j, lab in enumerate(keep_ids):
                    area = r["area"][:, j]
                    lin = np.sqrt(area)
                    cy, cx = props[lab]
                    d = pd.DataFrame({
                        "Frame": frame_idx, "Time_s": frame_idx * FRAME_INTERVAL_S,
                        "Body_Area_um2": area, "Total_Area_um2": area,
                        "Linear_Size_Body_um": lin, "Linear_Size_Total_um": lin,
                        "Volume_Body_um3": lin ** 3, "Volume_Total_um3": lin ** 3,
                        "Body_Solidity": r["solidity"][:, j],
                        "Downstream_Intensity": bgsub[:, j],
                        "Detection_Confidence": np.isfinite(area).astype(float),
                        "Time_From_Pulse_s": t_rel, "Pulse_Frame": pulse_frame,
                        "PI_Raw": r["pi"][:, j], "PI_Background": r["bg"],
                        "PI_Norm": norm[:, j], "Cell_ID": j + 1,
                        "Centroid_X_px": round(cx, 1), "Centroid_Y_px": round(cy, 1),
                        "Voltage": voltage, "Experiment": exp_num,
                    }).reindex(columns=MFAE_COLUMNS + EXTRA_COLUMNS)
                    d.to_csv(cell_dir / f"cell_{j+1:03d}_detection_full_MASK.csv", index=False)

            print(f"  ✓ {tag}: {n_c} cells | pulse @ index {pulse_frame} | "
                  f"median F0 = {np.nanmedian(f0):.1f}")

    print(f"\nDone! Per-cell CSV → {csv_path}")
    print("Check the cells_*.png images, then run AdherentCellsBulkUptake_2.py for the plots.")


if __name__ == "__main__":
    main()