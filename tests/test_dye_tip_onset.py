# -*- coding: utf-8 -*-
"""
Dye uptake at the tip of the protrusion (deepest tip_fraction of its pixels),
the uptake onset at the tip and over the whole protrusion, and the categorical
colour scale of the dye kymographs.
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


def test_tip_mask_is_the_deepest_fraction_of_the_protrusion():
    mp, _ = _masks()                                        # 30 columns x 6 rows = 180 px
    tip = utils.build_tip_mask(mp, 0.10)
    cols = np.where(tip.any(axis=0))[0]
    assert list(cols) == [10, 11, 12]                       # 3 of 30 columns = 10% of the pixels
    assert np.all(mp[tip > 0] > 0)                          # inside the protrusion
    assert cv2.countNonZero(utils.build_tip_mask(mp, 0.05)) == 2 * 6   # rounds up to whole columns
    assert not utils.build_tip_mask(np.zeros_like(mp), 0.1).any()


def test_tip_mask_holds_its_share_of_pixels_on_a_tapered_tip():
    # protrusion tapering to a point: by area the tip reaches further back than
    # a fixed depth would, so it never shrinks to a few pixels
    mp = np.zeros((H, W), np.uint8)
    for c in range(10, PIP):
        half = 1 + (c - 10) // 6
        mp[15 - half:15 + half, c] = 255
    total = cv2.countNonZero(mp)
    for frac in (0.05, 0.10, 0.15):
        n = cv2.countNonZero(utils.build_tip_mask(mp, frac))
        assert frac * total <= n < frac * total + 2 * 10      # at most one column too many
    assert np.where(utils.build_tip_mask(mp, 0.10).any(axis=0))[0][0] == 10


def test_pole_mask_is_the_right_most_fraction_of_the_body():
    _, mb = _masks()                                        # body: columns 40..69, 20 rows
    pole = utils.build_pole_mask(mb, 0.10)
    assert list(np.where(pole.any(axis=0))[0]) == [67, 68, 69]
    assert np.all(mb[pole > 0] > 0)
    assert not utils.build_pole_mask(np.zeros_like(mb), 0.1).any()
    # round body: the cap reaches far enough in to hold 10% of the pixels
    disc = np.zeros((H, W), np.uint8)
    cv2.circle(disc, (55, 15), 12, 255, -1)
    n = cv2.countNonZero(utils.build_pole_mask(disc, 0.10))
    assert 0.10 * cv2.countNonZero(disc) <= n < 0.10 * cv2.countNonZero(disc) + 25


def test_onset_noise_ignores_drift_and_single_spikes():
    rng = np.random.default_rng(3)
    v = 100 + np.linspace(0, 50, 300) + rng.normal(0, 2.0, 300)   # strong drift, noise SD 2
    v[150] += 80                                                     # one bad frame
    assert 1.5 < utils.onset_noise(v) < 2.6
    assert utils.onset_noise([1.0, 2.0]) == 0.0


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


def _run(dye, n, pulse, mp, mb, **dye_params):
    from mfae.quantification.dye_uptake import DyeUptakeAnalyzer
    params = {'experiment_parameters': {'scale_factor': 1.0},
              'dye_uptake_parameters': {'enable': True, 'has_pulse': True, 'pulse_frame_idx': pulse,
                                        'baseline_frames': 5, **dye_params}}
    a = DyeUptakeAnalyzer([np.zeros((H, W), np.uint8)] * n, dye, PIP, 100, 100, None, params,
                          frame_masks=[(mp, mb)] * n, start_idx=0)
    return a, a.run([2.0 * k for k in range(n)])


def test_tip_onset_comes_before_the_protrusion_onset_when_dye_spreads_from_the_tip(tmp_path):
    mp, mb = _masks()
    n, pulse = 40, 15
    rng = np.random.default_rng(0)
    dye = []
    for k in range(n):
        img = 100 + rng.normal(0, 1, (H, W))
        if k >= 18:                                         # dye enters at the tip 3 frames after the pulse
            reach = min(PIP, 13 + 2 * (k - 18))             # and spreads 2 columns a frame
            img[:, 10:reach] += 30
        dye.append(img.astype(np.float32))
    a, res = _run(dye, n, pulse, mp, mb, tip_fraction=0.10)
    assert res['tip_onset_frame_idx'] == 18
    assert res['tip_onset_time_s'] == 36.0
    # over the whole protrusion it takes longer to pass 5% of F0: diluted
    assert res['prot_onset_frame_idx'] is not None
    assert res['prot_onset_frame_idx'] > res['tip_onset_frame_idx']
    tip, prot = a.dff('tip'), a.dff('prot')
    assert tip[20] > 3 * prot[20]
    assert res['tip_noise'] < 0.5                          # mean of 18 px with SD 1

    a.export_csv(1, tmp_path)
    df = pd.read_csv(next(tmp_path.glob("*.csv")))
    for col in ('Tip_Intensity', 'Tip_Mask_Count', 'F0_Tip', 'Tip_dF_F0', 'Prot_dF_F0'):
        assert col in df.columns
    assert not any(c.startswith('Apex') for c in df.columns)
    assert (df['Tip_Mask_Count'] == 3 * 6).all()
    assert np.allclose(df['Tip_dF_F0'], tip, equal_nan=True)
    for r in ('Tip', 'Prot', 'Pole', 'Body'):
        assert df[f'Onset_Threshold_{r}'].nunique() == 1
    # the tip threshold: 5% of F0 (100) beats 3x its small noise
    assert np.isclose(df['Onset_Threshold_Tip'][0], 0.05 * a.f0['tip'])
    assert df['Noise_Tip'][0] < 0.5


def test_pole_onset_comes_before_the_body_onset_when_dye_enters_at_the_pole(tmp_path):
    mp, mb = _masks()
    n, pulse = 40, 15
    rng = np.random.default_rng(4)
    dye = []
    for k in range(n):
        img = 100 + rng.normal(0, 1, (H, W))
        if k >= 17:                                         # dye enters at the outer pole of the body
            reach = max(PIP, 67 - 2 * (k - 17))             # and spreads towards the channel
            img[:, reach:70] += 30
        dye.append(img.astype(np.float32))
    a, res = _run(dye, n, pulse, mp, mb)
    assert res['pole_onset_frame_idx'] == 17
    assert res['body_onset_frame_idx'] > res['pole_onset_frame_idx']
    assert res['tip_onset_frame_idx'] is None or res['tip_onset_frame_idx'] > 17
    assert a.dff('pole')[19] > 3 * a.dff('body')[19]
    a.export_csv(1, tmp_path)
    df = pd.read_csv(next(tmp_path.glob("*.csv")))
    for col in ('Pole_Intensity', 'Pole_Mask_Count', 'F0_Pole', 'Pole_dF_F0', 'Body_dF_F0'):
        assert col in df.columns
    assert (df['Pole_Mask_Count'] == 3 * 20).all()


def test_pole_kymograph_shows_only_the_poles(tmp_path):
    mp, mb = _masks()
    n, pulse = 30, 10
    rng = np.random.default_rng(6)
    dye = []
    for k in range(n):
        img = 100 + rng.normal(0, 1, (H, W))
        if k >= 14:
            img[:, 10:13] += 30                             # dye at the tip
            img[:, 67:70] += 50                             # and at the body pole
        dye.append(img.astype(np.float32))
    a, res = _run(dye, n, pulse, mp, mb)
    pp = np.array(res['pole_profiles'])
    assert pp.shape == (n, W)
    shown = np.where(np.isfinite(pp).all(axis=0))[0]
    assert list(shown) == [10, 11, 12, 67, 68, 69]          # tip and pole columns only
    assert np.isnan(pp[:, 13:67]).all()
    assert np.allclose(pp[20, 10:13], 30, atol=2) and np.allclose(pp[20, 67:70], 50, atol=2)
    assert np.all(pp[:pulse, shown] < 1)                    # before uptake: 0 above F0, no noise offset

    a.export_pole_kymograph_csv(1, tmp_path)
    df = pd.read_csv(tmp_path / "Trap_01_dye_pole_kymograph.csv")
    assert list(df.columns) == ['Time_s', 'Position_um', 'Region', 'Intensity']
    assert len(df) == n * 6
    assert set(df.loc[df['Position_um'] < 0, 'Region']) == {'tip'}
    assert set(df.loc[df['Position_um'] > 0, 'Region']) == {'pole'}


def test_onset_threshold_uses_the_noise_of_all_frames_before_the_pulse():
    # 5 baseline frames that happen to be very quiet must not make the
    # threshold so low that ordinary noise after the pulse counts as uptake
    mp, mb = _masks()
    n, pulse = 60, 40
    rng = np.random.default_rng(5)
    level = 100 + rng.normal(0, 4.0, n)                     # frame-to-frame noise of the whole cell
    level[pulse - 5:pulse] = 100.0                          # quiet baseline frames
    dye = [np.full((H, W), lv, np.float32) for lv in level]
    _, res = _run(dye, n, pulse, mp, mb, onset_min_rise=0.0, onset_frames=2)
    assert res['tip_noise'] > 2.5
    for r in ('tip', 'prot', 'pole', 'body'):
        assert res[f'{r}_onset_frame_idx'] is None


def test_no_onset_without_uptake():
    mp, mb = _masks()
    n = 15
    rng = np.random.default_rng(1)
    dye = [(100 + rng.normal(0, 1, (H, W))).astype(np.float32) for _ in range(n)]
    _, res = _run(dye, n, 6, mp, mb)
    assert res['tip_onset_frame_idx'] is None and res['tip_onset_time_s'] is None
    assert res['prot_onset_frame_idx'] is None


def test_trap_summary_has_every_onset():
    from mfae.pipeline import trap_summary_row
    det = {'entry_frame_index': 0, 'exit_frame_index': 39, 'protrusion_lengths_um': [1.0] * 40}
    row = trap_summary_row(0, det, [2.0 * k for k in range(40)], 15, 'analysed', dye_done=True,
                           dye_onsets={'tip': 18, 'prot': 22, 'pole': 20, 'body': None})
    assert row['Tip_onset_frame'] == 19 and row['Prot_onset_frame'] == 23
    assert row['Tip_onset_after_pulse_s'] == 6.0 and row['Prot_onset_after_pulse_s'] == 14.0
    assert row['Prot_minus_tip_onset_s'] == 8.0
    assert row['Pole_onset_frame'] == 21 and row['Pole_minus_tip_onset_s'] == 4.0
    assert row['Body_onset_frame'] is None and row['Body_minus_pole_onset_s'] is None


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


def test_kymograph_axes_use_the_csv_sign_convention():
    # figures and CSVs: position = (column - entrance) x scale, < 0 = in the channel
    import matplotlib.pyplot as plt
    from mfae.plotting import figures
    profiles = [np.arange(W, dtype=float)] * 5                # column index as the value
    fig, ax = plt.subplots()
    figures.draw_uptake_kymograph(ax, profiles, np.arange(5.0), PIP, 0.5)
    left, right = ax.get_images()[0].get_extent()[:2]
    assert (left, right) == (-PIP * 0.5, (W - PIP) * 0.5)    # column 0 (deepest) on the left, negative
    assert ax.get_xlim()[0] < ax.get_xlim()[1]                # not inverted
    fig2, ax2 = plt.subplots()
    figures.draw_membrane_kymograph(ax2, np.zeros((5, W), np.uint8), PIP, [10.0] * 5,
                                    list(np.arange(5.0)), 0.5)
    assert np.allclose(ax2.lines[0].get_xdata(), -5.0)       # 10 px protrusion: tip at -5 µm
    plt.close('all')


def test_dye_movie_shows_uptake_at_a_fixed_contrast(tmp_path):
    from mfae.quantification import dye_movie
    mp, mb = _masks()
    n, pulse = 30, 10
    rng = np.random.default_rng(7)
    dye = []
    for k in range(n):
        img = 300 + rng.normal(0, 2, (H, W))
        if k >= 15:
            img[mb > 0] += 60                               # the body fills with dye
        dye.append(img.astype(np.float32))
    a, res = _run(dye, n, pulse, mp, mb)
    a.save_debug_video(1, tmp_path)
    cap = cv2.VideoCapture(str(tmp_path / "Trap_01_dye_masks.avi"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f.astype(float))
    assert len(frames) == n
    S, top = dye_movie.SCALE, dye_movie.HEADER_H
    assert frames[0].shape[1] == W * S + dye_movie.CBAR_W
    # inside the body, away from the outlines: panel 1 (fixed contrast) and
    # panel 2 (uptake map) are both brighter after uptake than before
    ys, xs = slice((8 * S), (20 * S)), slice(50 * S, 62 * S)
    p1 = lambda f: f[top:top + H * S][ys, xs].mean()
    p2 = lambda f: f[top + H * S + 4:top + 2 * H * S + 4][ys, xs].mean()
    assert p1(frames[25]) > p1(frames[5]) + 60
    assert p2(frames[25]) > p2(frames[5]) + 60


def test_uptake_map_uses_each_pixels_own_baseline():
    # a part of the cell that is brighter from the start (thicker, or a
    # bright structure) must not look like uptake before the pulse
    from mfae.quantification import dye_movie
    mp, mb = _masks()
    n, pulse = 20, 10
    dye = []
    for k in range(n):
        img = np.full((H, W), 100.0, np.float32)
        img[8:14, 45:55] = 160                                # bright from the start
        if k >= 15:
            img[mp > 0] += 20                                 # real uptake in the protrusion
        dye.append(img)
    a, res = _run(dye, n, pulse, mp, mb)
    cell = [cv2.bitwise_or(mp, mb)] * n
    f0 = dye_movie.baseline_map(dye, cell, res, PIP, W)
    d_before = (cv2.GaussianBlur(dye[5], (3, 3), 0) - f0) / f0
    assert np.nanmax(np.abs(d_before[cell[0] > 0])) < 1e-3   # no "uptake" before the pulse
    d_after = (cv2.GaussianBlur(dye[18], (3, 3), 0) - f0) / f0
    assert np.isclose(d_after[15, 20], 0.2, atol=0.01)        # protrusion: +20 on 100
    assert abs(d_after[10, 50]) < 1e-3                        # bright spot: no change, no uptake


def test_half_rise_time_per_region(tmp_path):
    # tip: saturates quickly at +20; body: keeps filling for longer to +80;
    # protrusion apart from the tip and the pole: no uptake
    mp, mb = _masks()
    n, pulse = 80, 20
    rng = np.random.default_rng(8)
    dye = []
    for k in range(n):
        img = 100 + rng.normal(0, 0.5, (H, W))
        s = k - pulse
        if s > 0:
            img[:, 10:13] += 20 * (1 - np.exp(-s / 3.0))       # half at ~2 frames
            img[mb > 0] += 80 * min(1.0, s / 40.0)             # half at 20 frames, flat after 40
        dye.append(img.astype(np.float32))
    a, res = _run(dye, n, pulse, mp, mb)
    t = res['time_s']
    assert abs((res['tip_t50_frame_idx'] - pulse) - 2) <= 1
    assert abs((res['body_t50_frame_idx'] - pulse) - 20) <= 1
    assert res['tip_t50_time_s'] == t[res['tip_t50_frame_idx']]
    assert res['tip_plateau'] and res['body_plateau']
    assert np.isclose(res['body_rise_end'], 80, atol=2)
    # brightness: body rises 4x more than the tip, yet the tip is half-full first
    assert res['body_rise_end'] > 3 * res['tip_rise_end']

    a.export_csv(1, tmp_path)
    df = pd.read_csv(next(tmp_path.glob("*.csv")))
    assert np.isclose(df['Rise_End_Body'][0], res['body_rise_end'])
    assert bool(df['Plateau_Tip'][0])


def test_half_rise_stops_at_rupture_and_needs_uptake():
    mp, mb = _masks()
    n, pulse, rupture = 80, 20, 50
    rng = np.random.default_rng(9)
    dye = []
    for k in range(n):
        img = 100 + rng.normal(0, 0.5, (H, W))
        if k > pulse:
            img[mb > 0] += 30                                  # step uptake in the body
        if k >= rupture:
            img[mb > 0] += 500                                 # dye floods in after rupture
        dye.append(img.astype(np.float32))
    from mfae.quantification.dye_uptake import DyeUptakeAnalyzer
    params = {'experiment_parameters': {'scale_factor': 1.0},
              'dye_uptake_parameters': {'enable': True, 'pulse_frame_idx': pulse}}
    a = DyeUptakeAnalyzer([np.zeros((H, W), np.uint8)] * n, dye, PIP, 100, 100, rupture, params,
                          frame_masks=[(mp, mb)] * n)
    res = a.run([float(k) for k in range(n)])
    assert np.isclose(res['body_rise_end'], 30, atol=2)       # the flood after rupture is left out
    assert res['body_t50_frame_idx'] == pulse + 1
    assert res['tip_t50_frame_idx'] is None                    # no uptake at the tip


def test_trap_summary_has_half_rise_times():
    from mfae.pipeline import trap_summary_row
    det = {'entry_frame_index': 0, 'exit_frame_index': 39, 'protrusion_lengths_um': [1.0] * 40}
    row = trap_summary_row(0, det, [2.0 * k for k in range(40)], 15, 'analysed', dye_done=True,
                           dye_onsets={}, dye_t50={'tip': 17, 'body': 30, 'prot': None})
    assert row['Tip_t50_after_pulse_s'] == 4.0 and row['Body_t50_after_pulse_s'] == 30.0
    assert row['Prot_t50_after_pulse_s'] is None and row['Pole_t50_after_pulse_s'] is None
