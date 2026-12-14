# -*- coding: utf-8 -*-
"""Bulk analysis: per-region dye timing read from trap_summary.csv and pooled."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, str(Path(__file__).parent.parent))

from mfae.bulk import loader  # noqa: E402
from mfae.bulk.loader import (DYE_SUMMARY_COLUMNS, ExperimentMetadata, TrapData,  # noqa: E402
                              extract_all_scalars, read_dye_summary)
from mfae.bulk.plots import dye_regions as dr  # noqa: E402


def _meta(tmp_path, name='exp1', ctype='EP', duration=5.0, label='5ms'):
    return ExperimentMetadata(date='250101', cell_type='HL60', treatment='WT', chip='1',
                              experiment_number='1', pressure=100, voltage=100, duration=duration,
                              duration_label=label, pulse_frame=10, condition_type=ctype,
                              full_path=tmp_path / name)


def _trap(meta, tid, onset_tip, fate='intact', rise=1.0):
    t = np.arange(60) * 2.0
    up = {'Time_s': t}
    for i, R in enumerate(dr.DYE_REGIONS):
        y = np.clip((t - t[10] - 4 * i) / 40.0, 0, 1) * rise
        up[f'{R}_dF_F0'] = y
    up['F0_Tip'] = np.full(t.size, 7.0)
    up['Tip_Intensity'] = 7.0 + up['Tip_dF_F0'] * 7.0
    summary = {c: np.nan for c in DYE_SUMMARY_COLUMNS}
    summary.update({'Tip_onset_after_pulse_s': onset_tip, 'Prot_onset_after_pulse_s': onset_tip + 6,
                    'Pole_onset_after_pulse_s': onset_tip + 2, 'Body_onset_after_pulse_s': onset_tip + 10,
                    'Prot_minus_tip_onset_s': 6.0, 'Pole_minus_tip_onset_s': 2.0,
                    'Body_minus_pole_onset_s': 8.0, 'Tip_t50_after_pulse_s': 20.0,
                    'Prot_t50_after_pulse_s': 24.0, 'Pole_t50_after_pulse_s': 28.0,
                    'Body_t50_after_pulse_s': 32.0})
    return TrapData(trap_id=tid, metadata=meta, protrusion_data={}, uptake_data=up,
                    fate_status=fate, dye_summary=summary)


def _grouped(tmp_path):
    m = _meta(tmp_path)
    traps = [_trap(m, i + 1, 2.0 + i) for i in range(6)] + [_trap(m, 7, 1.0, fate='ruptured_post')]
    asp = _meta(tmp_path, 'asp', ctype='ASP', duration=0.0, label='ASP')
    return {('HL60', 'WT', 100, 100, 5.0): traps,
            ('HL60', 'WT', 100, 0, 0.0): [_trap(asp, 1, 3.0)]}


def test_read_dye_summary_takes_the_dye_timing_columns_by_trap(tmp_path):
    ov = tmp_path / 'exp1' / '0_Overview'
    ov.mkdir(parents=True)
    pd.DataFrame({'Trap': [1, 2, 3], 'Status': ['ok'] * 3, 'Dye_analysed': [True, True, False],
                  'Tip_onset_after_pulse_s': [4.0, None, 9.0],
                  'Prot_minus_tip_onset_s': [3.0, 1.0, 2.0],
                  'Body_t50_after_pulse_s': [50.0, 60.0, 70.0]}).to_csv(ov / 'trap_summary.csv', index=False)
    got = read_dye_summary(tmp_path / 'exp1')
    assert set(got) == {1, 2}                                  # trap 3 had no dye analysis
    assert got[1] == {'Tip_onset_after_pulse_s': 4.0, 'Prot_minus_tip_onset_s': 3.0,
                      'Body_t50_after_pulse_s': 50.0}
    assert np.isnan(got[2]['Tip_onset_after_pulse_s'])
    assert read_dye_summary(tmp_path / 'missing') == {}


def test_scalars_keep_per_trap_dye_values_and_timing(tmp_path):
    df = extract_all_scalars(_grouped(tmp_path))
    ep = df[df['Condition_Type'] == 'EP']
    assert (ep['Uptake_F0_Tip'] == 7.0).all()                  # the value, not a max
    assert (ep['Uptake_Tip_dF_F0'] == 1.0).all()               # traces still reduced by max
    assert ep['Dye_Prot_minus_tip_onset_s'].eq(6.0).all()
    assert 'Dye_Body_t50_after_pulse_s' in df.columns


def test_region_table_and_summary(tmp_path):
    table = dr.dye_region_table(_grouped(tmp_path))
    assert len(table) == 7                                     # aspiration-only trap left out
    assert set(table['Fate']) == {'Intact', 'Ruptured'}
    assert set(table['Pulse']) == {'100V_5ms'}
    summ = dr.summarise_dye_regions(table)
    row = summ[(summ['Fate'] == 'Intact') & (summ['Quantity'] == 'Tip_onset_after_pulse_s')].iloc[0]
    assert row['N_values'] == 6 and row['Median_s'] == 4.5
    d = summ[(summ['Fate'] == 'Intact') & (summ['Quantity'] == 'Prot_minus_tip_onset_s')].iloc[0]
    assert d['Fraction_above_0'] == 1.0


def test_mean_traces_are_aligned_to_the_pulse(tmp_path):
    tr = dr.mean_region_traces(_grouped(tmp_path), 'WT', '100V_5ms')
    t, med, iqr, n = tr['Tip']
    assert n.max() == 6                                        # intact only
    assert np.isclose(med[np.argmin(np.abs(t))], 0.0)          # flat until the pulse
    assert np.isclose(med[np.argmin(np.abs(t - 20.0))], 0.5)
    assert iqr.shape == (2, t.size)                            # median - q25, q75 - median
    assert np.allclose(iqr[np.isfinite(iqr)], 0.0)             # identical cells: no spread
    assert t[0] < 0 < t[-1]


def test_run_writes_tables_and_figures(tmp_path):
    out = tmp_path / 'out'
    dr.run_dye_region_analysis(_grouped(tmp_path), out, ('WT',))
    for name in ('Dye_region_timing_per_trap.csv', 'Dye_region_timing_summary.csv',
                 'Dye_region_onset_t50_WT.pdf', 'Dye_region_delays_WT.pdf',
                 'Dye_region_mean_traces_WT.pdf'):
        assert (out / name).exists(), name


def test_old_results_without_timing_still_give_mean_traces(tmp_path):
    g = _grouped(tmp_path)
    for traps in g.values():
        for t in traps:
            t.dye_summary = {}
    out = tmp_path / 'out'
    dr.run_dye_region_analysis(g, out, ('WT',))
    assert (out / 'Dye_region_mean_traces_WT.pdf').exists()
    assert not (out / 'Dye_region_onset_t50_WT.pdf').exists()
    assert loader.DYE_REGIONS == ('Tip', 'Prot', 'Pole', 'Body')


def test_cell_size_and_solidity_figures_and_tables(tmp_path):
    from mfae.bulk.plots import cell_shape
    rng = np.random.default_rng(0)
    rows = []
    for ctype, v, d, lab in (('EP', 100, 5.0, '5ms'), ('ASP', 0, 0.0, 'ASP'), ('EP', 50, 1.0, '1ms'),
                             ('EP', 100, 1.0, '1ms')):
        for e in (1, 2):
            for i in range(4):
                rows.append({'Experiment_Folder': f'26010{e}_MDA_WT_Chip{e}_Experiment{e}', 'Date': 260100 + e,
                             'Trap_ID': i + 1, 'Treatment': 'WT', 'Condition_Type': ctype, 'Voltage_V': v,
                             'Duration_ms': d, 'Duration_label': lab, 'Fate_Status': 'intact',
                             'Cell_Body_Area_um2': rng.uniform(80, 120), 'Cell_Prot_Area_um2': rng.uniform(5, 20),
                             'Cell_Body_Solidity': rng.uniform(0.85, 0.98)})
    df = pd.DataFrame(rows)
    table = cell_shape.cell_shape_table(df)
    assert list(dict.fromkeys(table['Category'])) == ['No pulse', '50 V, 1 ms (Intact)',
                                                      '100 V, 1 ms (Intact)', '100 V, 5 ms (Intact)']
    written = cell_shape.plot_cell_size_and_solidity(df, tmp_path)
    names = sorted(p.name for p in written)
    assert names == sorted(['Cell_size_and_solidity_per_trap.csv', 'Cell_size_and_solidity_summary.csv',
                            'Cell_size_and_solidity_summary.tex', 'Cell_body_area_by_condition.pdf',
                            'Cell_protrusion_area_by_condition.pdf', 'Cell_body_solidity_by_condition.pdf'])
    assert all(p.exists() for p in written)
    summ = pd.read_csv(tmp_path / 'Cell_size_and_solidity_summary.csv')
    assert set(summ['N_experiments']) == {2} and set(summ['N_cells']) == {8}
    tex = (tmp_path / 'Cell_size_and_solidity_summary.tex').read_text()
    assert r'\begin{tabular}' in tex and '50 V, 1 ms (Intact) & 8 (2)' in tex
    assert cell_shape.plot_cell_size_and_solidity(df.drop(columns=['Cell_Body_Area_um2', 'Cell_Prot_Area_um2',
                                                                   'Cell_Body_Solidity']), tmp_path / 'x') == []


def test_prepulse_viscoelastic_fit_panels(tmp_path):
    from mfae.bulk import mechanics as bm
    from mfae.bulk.plots import visco_panels
    r_eff, p = 3.135, 1100
    t = np.arange(120) * 3.0
    l_kv = bm._kelvin_voigt(t, r_eff, p, bm.HALFSPACE_C, 300.0, 3000.0)
    traps = []
    for i in range(3):
        m = _meta(tmp_path, f'exp{i}', duration=1.0, label='1ms')
        m.pulse_frame = 100
        L = l_kv + np.random.default_rng(i).normal(0, 0.05, t.size)
        traps.append(TrapData(trap_id=i + 1, metadata=m, protrusion_data={'Time_s': t, 'Protrusion_Length_um': L},
                              uptake_data={}))
    out_map = {'1ms': tmp_path / '100V_1ms'}
    written = visco_panels.plot_prepulse_visco_fit_panels({'g': traps}, tmp_path / 'all', out_map, r_eff, None)
    assert [w.name for w in written] == ['Viscoelastic_fit_per_cell_before_pulse_WT_100V_1ms.pdf']
    assert written[0].parent == tmp_path / '100V_1ms'
    tw, lw = bm.prepulse_visco_window(t, traps[0].protrusion_data['Protrusion_Length_um'], traps[0].metadata, None)
    assert tw.size == 100 and tw[-1] < t[100]
    short = _meta(tmp_path, 'short')
    short.pulse_frame = 10                                    # too few frames before the pulse
    assert bm.prepulse_visco_window(t, l_kv, short, None) == (None, None)


def test_t50_is_read_inside_the_common_window(tmp_path, monkeypatch):
    from mfae.bulk import utils
    g = _grouped(tmp_path)
    monkeypatch.setattr(utils, 'UPTAKE_WINDOW_S', None)
    assert (dr.dye_region_table(g)['Tip_t50_after_pulse_s'] == 20.0).all()   # per-experiment value
    # Tip ramps linearly from the pulse to 1 at 40 s: cut at 40 s, the final
    # rise is the mean of the last frames (~0.78), so half is reached before 20 s
    monkeypatch.setattr(utils, 'UPTAKE_WINDOW_S', 40.0)
    table = dr.dye_region_table(g)
    t50 = table['Tip_t50_after_pulse_s']
    assert t50.between(14.0, 18.0).all() and (table['T50_Window_s'] == 40.0).all()
    # cut late (ramp already flat), the half rise is the true one, 20 s
    monkeypatch.setattr(utils, 'UPTAKE_WINDOW_S', 90.0)
    assert np.allclose(dr.dye_region_table(g)['Tip_t50_after_pulse_s'], 20.0, atol=2.0)
    trap = g[('HL60', 'WT', 100, 100, 5.0)][0]
    trap.dye_summary['Tip_onset_after_pulse_s'] = np.nan                     # no onset: no t50
    assert np.isnan(dr.t50_in_window(trap, 'Tip', 40.0))
