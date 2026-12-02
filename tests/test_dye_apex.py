# -*- coding: utf-8 -*-
"""
Dye uptake at the very tip of the protrusion (apex mask, uptake onset) and the
categorical colour scale of the dye kymographs.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")
from mfae import utils  # noqa: E402

H, W, PIP = 30, 80, 40          # protrusion: columns 10..39 (tip at column 10), body: 40..69


def _masks():
    mp = np.zeros((H, W), np.uint8)
    mp[12:18, 10:PIP] = 255
    mb = np.zeros((H, W), np.uint8)
    mb[5:25, PIP:70] = 255
    return mp, mb


def test_apex_mask_is_the_deepest_part_of_the_protrusion():
    mp, _ = _masks()
    apex = utils.build_apex_mask(mp, 3)
    cols = np.where(apex.any(axis=0))[0]
    assert list(cols) == [10, 11, 12]                       # 3 px from the deepest column
    assert np.all(mp[apex > 0] > 0)                         # inside the protrusion
    assert cv2.countNonZero(apex) < cv2.countNonZero(utils.build_tip_mask(mp))
    assert not utils.build_apex_mask(np.zeros_like(mp), 3).any()


def test_onset_needs_consecutive_frames_above_threshold():
    d = np.array([0, 0, 5, 0, 0, 4, 6, 7, 8], dtype=float)
    assert utils.detect_uptake_onset(d, 0, 3.0, 2) == 5      # the single spike at 2 is ignored
    assert utils.detect_uptake_onset(d, 0, 3.0, 1) == 2
    assert utils.detect_uptake_onset(d, 6, 3.0, 2) == 6      # search starts at the pulse
    assert utils.detect_uptake_onset(d, 0, 10.0, 2) is None
    gap = np.array([0, 5, np.nan, 5, 5], dtype=float)       # no mask breaks a run
    assert utils.detect_uptake_onset(gap, 0, 3.0, 2) == 3


def test_kymograph_levels_double_and_keep_faint_uptake_visible():
    edges = utils.uptake_level_edges(1600.0, 7)
    assert np.allclose(edges, [12.5, 25, 50, 100, 200, 400, 800, 1600])
    cmap, norm = utils.uptake_level_cmap(edges)
    assert cmap.N == len(edges)                              # black + one colour per step
    idx = norm(np.array([0.0, 5.0, 15.0, 30.0, 700.0, 5000.0]))
    assert list(idx) == [0, 0, 1, 2, 6, len(edges) - 1]      # 1% of the top already has its own colour
    assert tuple(cmap(0)[:3]) == (0.0, 0.0, 0.0)             # below the lowest level: black
    assert np.allclose(utils.uptake_level_edges(1.0, 7, levels=[100, 25, 50]), [25, 50, 100])


def test_apex_onset_is_found_where_dye_enters_the_tip(tmp_path):
    from mfae.quantification.dye_uptake import DyeUptakeAnalyzer
    mp, mb = _masks()
    n, pulse = 20, 8
    rng = np.random.default_rng(0)
    mem = [np.zeros((H, W), np.uint8)] * n
    dye = []
    for k in range(n):
        img = 100 + rng.normal(0, 1, (H, W))
        if k >= 12:                                         # dye enters at the tip 4 frames after the pulse
            img[:, 10:13] += 30
        dye.append(img.astype(np.float32))
    params = {'experiment_parameters': {'scale_factor': 1.0},
              'dye_uptake_parameters': {'enable': True, 'has_pulse': True, 'pulse_frame_idx': pulse,
                                        'baseline_frames': 5, 'apex_depth_um': 3.0}}
    a = DyeUptakeAnalyzer(mem, dye, PIP, 100, 100, None, params,
                          frame_masks=[(mp, mb)] * n, start_idx=0)
    res = a.run([2.0 * k for k in range(n)])
    assert res['apex_onset_frame_idx'] == 12
    assert res['apex_onset_time_s'] == 24.0
    # over the whole tip half the same rise is diluted ~5x, over the protrusion ~10x
    rise_apex = res['raw_mean_apex'][15] - a.f0['apex']
    rise_tip = res['raw_mean_tip'][15] - a.f0['tip']
    assert rise_apex > 4 * rise_tip

    a.export_csv(1, tmp_path)
    df = pd.read_csv(next(tmp_path.glob("*.csv")))
    for col in ('Apex_Intensity', 'Apex_Mask_Count', 'F0_Apex'):
        assert col in df.columns
    assert (df['Apex_Mask_Count'] == 3 * 6).all()


def test_no_onset_without_uptake():
    from mfae.quantification.dye_uptake import DyeUptakeAnalyzer
    mp, mb = _masks()
    n = 15
    rng = np.random.default_rng(1)
    dye = [(100 + rng.normal(0, 1, (H, W))).astype(np.float32) for _ in range(n)]
    params = {'experiment_parameters': {'scale_factor': 1.0},
              'dye_uptake_parameters': {'enable': True, 'has_pulse': True, 'pulse_frame_idx': 6}}
    a = DyeUptakeAnalyzer([np.zeros((H, W), np.uint8)] * n, dye, PIP, 100, 100, None, params,
                          frame_masks=[(mp, mb)] * n)
    res = a.run([float(k) for k in range(n)])
    assert res['apex_onset_frame_idx'] is None and res['apex_onset_time_s'] is None


def test_lowest_category_stays_above_the_noise():
    rng = np.random.default_rng(2)
    m = np.abs(rng.normal(0, 2.0, (100, 60)))              # noise only, SD 2
    m[60:, 20:40] += 40                                    # faint uptake
    noise = utils.kymograph_noise([m])
    assert 0.5 < noise < 3.0
    edges = utils.uptake_level_edges(np.percentile(m, 99.5), 7, floor=3 * noise)
    assert edges[0] >= 3 * noise and edges.size >= 2
    from mfae.plotting import figures
    edges_fig = figures.uptake_edges([list(m)])
    assert np.isclose(edges_fig[0], edges[0])
    _, norm = utils.uptake_level_cmap(edges_fig)
    assert np.mean(norm(m[:60]) == 0) > 0.95                # background before uptake stays black
    assert np.all(norm(m[70:, 25:35]) > 0)                  # the faint uptake does not
