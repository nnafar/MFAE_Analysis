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
    t, mean, sem, n = tr['Tip']
    assert n.max() == 6                                        # intact only
    assert np.isclose(mean[np.argmin(np.abs(t))], 0.0)         # flat until the pulse
    assert np.isclose(mean[np.argmin(np.abs(t - 20.0))], 0.5)
    assert np.allclose(sem[np.isfinite(sem)], 0.0)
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


def test_cell_size_and_solidity_figure(tmp_path):
    from mfae.bulk.plots import cell_shape
    rng = np.random.default_rng(0)
    rows = []
    for ctype, v, d, lab in (('ASP', 0, 0.0, 'ASP'), ('EP', 100, 5.0, '5ms'), ('EP', 100, 0.1, '100us')):
        for i in range(5):
            rows.append({'Experiment_Folder': 'e', 'Trap_ID': i + 1, 'Treatment': 'WT',
                         'Condition_Type': ctype, 'Voltage_V': v, 'Duration_ms': d,
                         'Duration_label': lab, 'Fate_Status': 'intact',
                         'Cell_Body_Area_um2': rng.uniform(80, 120), 'Cell_Prot_Area_um2': rng.uniform(5, 20),
                         'Cell_Body_Solidity': rng.uniform(0.85, 0.98)})
    df = pd.DataFrame(rows)
    table = cell_shape.cell_shape_table(df)
    assert list(dict.fromkeys(table['Cohort'])) == ['WT\naspiration', 'WT\n100V 100us', 'WT\n100V 5ms']
    out = cell_shape.plot_cell_size_and_solidity(df, tmp_path)
    assert out.exists() and (tmp_path / 'Cell_size_and_solidity_by_condition.csv').exists()
    assert cell_shape.plot_cell_size_and_solidity(df.drop(columns=['Cell_Body_Area_um2', 'Cell_Prot_Area_um2',
                                                                   'Cell_Body_Solidity']), tmp_path / 'x') is None
