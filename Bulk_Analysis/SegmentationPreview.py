# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 10:33:05 2026

@author: sophiedeboer
"""

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Segmentation preview — tune the EGFP thresholding before the full run
=====================================================================
Runs ONLY the cell segmentation from AdherentCellsBulkUptake_1.py on the
reference EGFP frame of each experiment, for several contrast / threshold
settings side by side. Takes seconds instead of minutes.

For each experiment it saves  OUTPUT_DIR/segmentation_preview/Exp-01_50V.png
  top row    : contrast-enhanced EGFP image with the cell outlines + cell count
  bottom row : histogram of that image with the threshold marked

Pick the column that looks best, copy its settings into the CONFIGURATION of
AdherentCellsBulkUptake_1.py, then run that script.

Uses BASE_DIR, OUTPUT_DIR, PIXEL_SIZE_UM and all other settings from Step 1,
so keep this file in the same folder as AdherentCellsBulkUptake_1.py.
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
# Settings to compare: (contrast method, threshold method).
# contrast:  "none" | "log" | "gamma" | "clahe"
# threshold: "otsu" | "li" | "triangle" | "manual"
COMPARE = [
    ("none",  "otsu"),
    ("log",   "otsu"),
    ("gamma", "otsu"),
    ("clahe", "otsu"),
    ("log",   "li"),
]

# Also compare the per-cell edge refinement? Applied to every column.
# Leave as None to use EDGE_FRACTION from Step 1.
EDGE_FRACTION_OVERRIDE = None     # e.g. 0.2, or False to switch refinement off

EXPERIMENTS = None                # None = all, or e.g. ["1", "6"]

# ─────────────────────────────────────────────────────────────────────────────
import importlib.util
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import segmentation

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("step1", HERE / "AdherentCellsBulkUptake_1.py")
step1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step1)

OUTLINE = "#00b894"


def main():
    out_dir = step1.OUTPUT_DIR / "segmentation_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    if EDGE_FRACTION_OVERRIDE is not None:
        step1.EDGE_FRACTION = None if EDGE_FRACTION_OVERRIDE is False else EDGE_FRACTION_OVERRIDE

    px_um = step1.PIXEL_SIZE_UM
    summary = []

    for voltage, folders in sorted(step1.find_voltage_folders(step1.BASE_DIR).items(),
                                   key=lambda kv: int(kv[0][:-1])):
        for folder in folders:
            exp = step1.FOLDER_RE.match(folder.name).group(1)
            if EXPERIMENTS and exp not in EXPERIMENTS:
                continue
            tag = f"Exp-{int(exp):02d}_{voltage}"
            gfp_files = step1.frames_by_channel(folder).get(step1.GFP_TAG, [])
            if not gfp_files:
                print(f"  {tag}: no {step1.GFP_TAG} frames — skipped")
                continue
            if px_um is None:
                px_um = step1.read_pixel_size_um(gfp_files[0])
                if px_um is None:
                    print("Could not read the pixel size — set PIXEL_SIZE_UM in Step 1.")
                    return
                print(f"Pixel size: {px_um:.4f} µm/px")

            gfp = step1.load_single_frame(
                gfp_files[min(step1.GFP_MASK_FRAME, len(gfp_files) - 1)])
            s = step1.smooth(gfp)

            n = len(COMPARE)
            fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7.2),
                                     gridspec_kw={"height_ratios": [3, 1]})
            axes = np.atleast_2d(axes).reshape(2, n)
            counts = []
            for c, (contrast, thresh) in enumerate(COMPARE):
                step1.CONTRAST_METHOD, step1.THRESHOLD_METHOD = contrast, thresh
                labels, keep, _ = step1.segment_cells(gfp, px_um)
                e = step1.enhance_contrast(s, px_um)
                thr = step1.threshold_value(e)
                counts.append(len(keep))

                ax = axes[0, c]
                ax.imshow(e, cmap="gray", vmin=0, vmax=1)
                kept = np.where(np.isin(labels, keep), labels, 0)
                ax.contour(segmentation.find_boundaries(kept, mode="inner"),
                           levels=[0.5], colors=OUTLINE, linewidths=0.6)
                ax.set_title(f"{contrast} + {thresh}\n{len(keep)} cells", fontsize=10)
                ax.axis("off")

                h = axes[1, c]
                h.hist(e.ravel(), bins=200, range=(0, 1), color="#8a8a8a", log=True)
                h.axvline(thr, color="#f47230", lw=1.5)
                h.set_xlabel("enhanced intensity (0–1)", fontsize=8)
                h.set_yticks([])
                h.tick_params(labelsize=7)
                h.spines[["top", "right", "left"]].set_visible(False)

            fig.suptitle(f"{tag} — EGFP frame {step1.GFP_MASK_FRAME}  "
                         f"(orange line = threshold)", fontsize=12, y=0.995)
            fig.tight_layout()
            fig.savefig(out_dir / f"{tag}.png", dpi=150)
            plt.close(fig)
            summary.append((tag, counts))
            print(f"  ✓ {tag}: " + ", ".join(f"{a}+{b}={k}" for (a, b), k in zip(COMPARE, counts)))

    if summary:
        print(f"\nPreviews saved in {out_dir}")
        print("\nCells found per setting:")
        header = "".join(f"{a + '+' + b:>16}" for a, b in COMPARE)
        print(f"{'':14}{header}")
        for tag, counts in summary:
            print(f"{tag:14}" + "".join(f"{k:>16}" for k in counts))


if __name__ == "__main__":
    main()