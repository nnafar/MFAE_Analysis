# -*- coding: utf-8 -*-
"""Common pre- and post-pulse windows, uptake read at the common time, actin windows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, str(Path(__file__).parent.parent))

from mfae.bulk import efield, mechanics as bm, utils  # noqa: E402
from mfae.bulk.loader import ExperimentMetadata, TrapData  # noqa: E402
from mfae.bulk.plots import dye_regions as dr, questions as q  # noqa: E402


@pytest.fixture(autouse=True)
def _no_windows():
    utils.set_common_windows(None, None)
    yield
    utils.set_common_windows(None, None)


def _meta(tmp_path, name, ctype='EP', pulse_frame=0, voltage=100, label='5ms'):
    return ExperimentMetadata(date='250101', cell_type='HL60', treatment='WT', chip='1',
                              experiment_number='1', pressure=100,
                              voltage=voltage if ctype == 'EP' else 0,
                              duration=5.0 if ctype == 'EP' else 0.0,
                              duration_label=label if ctype == 'EP' else 'ASP',
                              pulse_frame=pulse_frame, condition_type=ctype,
                              full_path=tmp_path / name)


def _trap(meta, tid, pre_s, post_s, dt=2.0, rise=1.0, fate='intact'):
    """A cell with pre_s seconds before the pulse and post_s after it (aspiration only:
    pre_s + post_s of recording); dye dF/F0 rises linearly after the pulse."""
    n_pre, n_post = int(round(pre_s / dt)), int(round(post_s / dt))
    t = np.arange(n_pre + n_post + 1) * dt
    if meta.condition_type == 'EP':
        meta.pulse_frame = n_pre
    tp = t - t[n_pre]
    up = {'Time_s': t}
    for R in dr.DYE_REGIONS:
        up[f'{R}_dF_F0'] = np.clip(tp, 0, None) * 0.01 * rise
    prot = {'Time_s': t, 'Protrusion_Length_um': 1 + 0.01 * t}
    actin = {'Time_s': t, 'Actin_Body_Mean': np.where(tp < 0, 100.0, 150.0),
             'Actin_Prot_Mean': np.where(tp < 0, 50.0, 25.0),
             'F0_Body': np.full(t.size, 100.0), 'F0_Prot': np.full(t.size, 50.0)}
    return TrapData(trap_id=tid, metadata=meta, protrusion_data=prot, uptake_data=up,
                    actin_data=actin, fate_status=fate)


def _grouped(tmp_path):
    ep = [_trap(_meta(tmp_path, f'ep{i}'), i + 1, pre, post)
          for i, (pre, post) in enumerate([(300, 150), (250, 200), (220, 120), (150, 300), (400, 60)])]
    asp = [_trap(_meta(tmp_path, f'asp{i}', ctype='ASP'), i + 1, 500, 0) for i in range(2)]
    return {('HL60', 'WT', 100, 100, 5.0): ep, ('HL60', 'WT', 100, 0, 0.0): asp}


def test_prepulse_window_is_shortest_cell_above_the_threshold(tmp_path):
    g = _grouped(tmp_path)
    window, kept, out = bm.common_prepulse_duration(g, min_s=200)
    assert window == pytest.approx(220)          # 220x6=1320 beats 250x5, 300x4, ...; 150 s cell below floor
    assert (kept, out) == (6, 1)
    short = g[('HL60', 'WT', 100, 100, 5.0)][3]
    assert not bm.covers_prepulse_window(short, window)
    t, L = short.protrusion_data['Time_s'], short.protrusion_data['Protrusion_Length_um']
    assert bm.prepulse_visco_window(t, L, short.metadata, window) == (None, None)
    ok = g[('HL60', 'WT', 100, 100, 5.0)][0]
    tw, _ = bm.prepulse_visco_window(ok.protrusion_data['Time_s'],
                                     ok.protrusion_data['Protrusion_Length_um'], ok.metadata, window)
    assert tw[-1] - tw[0] <= window + 1e-9


def test_prepulse_window_keeps_most_cells_not_longest(tmp_path):
    # One short cell (120 s) and four long ones (500 s). The window is the
    # shortest above the floor (120 s), keeping all 5 -- a few long recordings
    # must not stretch the window and drop the short cell.
    g = {('HL60', 'WT', 100, 0, 0.0):
         [_trap(_meta(tmp_path, f'a{i}', ctype='ASP'), i + 1, d, 0)
          for i, d in enumerate([120, 500, 500, 500, 500])]}
    window, kept, out = bm.common_prepulse_duration(g, min_s=100)
    assert window == pytest.approx(120)
    assert (kept, out) == (5, 0)


def test_postpulse_window_and_reading_at_the_common_time(tmp_path):
    g = _grouped(tmp_path)
    window, kept, out = bm.common_postpulse_duration(g, min_s=100)
    assert window == pytest.approx(120)          # the 60 s cell is left out
    assert out >= 1
    rows = [dict(Experiment_Folder=t.metadata.full_path.name, Trap_ID=t.trap_id)
            for traps in g.values() for t in traps]
    df = bm.attach_uptake_at_common_time(g, pd.DataFrame(rows), window)
    got = df.set_index('Experiment_Folder')['Uptake_Tip_dFF0_at_T']
    assert got['ep0'] == pytest.approx(1.2)      # 0.01 / s * 120 s, read off the trace
    assert np.isnan(got['ep4'])                  # record ends at 60 s: never extrapolated
    assert (df['Uptake_Read_Time_s'] == window).all()


def test_postpulse_window_is_set_by_included_cells_only(tmp_path):
    g = _grouped(tmp_path)
    ep = g[('HL60', 'WT', 100, 100, 5.0)]
    ep[2] = _trap(ep[2].metadata, 3, 220, 120, rise=-1.0)   # shortest cell loses dye: efflux
    window, kept, out = bm.common_postpulse_duration(g, min_s=100)
    assert window == pytest.approx(150)          # next shortest included cell sets it
    assert (kept, out) == (5, 2)


def test_mean_traces_use_the_common_window(tmp_path):
    g = _grouped(tmp_path)
    utils.set_common_windows(220, 120)
    d = dr.mean_region_traces(g, 'WT', '100V_5ms')
    t, m, se, n = d['Tip']
    assert t[0] >= -utils.UPTAKE_PRE_S - 1e-9 and t[-1] == pytest.approx(120)
    assert n.max() == 4                          # the 60 s cell is left out


def test_actin_windows_are_equal_before_and_after(tmp_path):
    g = _grouped(tmp_path)
    rows = [dict(Experiment_Folder=t.metadata.full_path.name, Trap_ID=t.trap_id)
            for t in g[('HL60', 'WT', 100, 100, 5.0)]]
    df = bm.attach_actin_pulse_windows(g, pd.DataFrame(rows), 100).set_index('Experiment_Folder')
    assert df.loc['ep0', 'Actin_Body_BeforeWindow_F0Norm'] == pytest.approx(1.0)
    assert df.loc['ep0', 'Actin_Body_AfterWindow_F0Norm'] == pytest.approx(1.5)
    assert df.loc['ep0', 'Actin_Prot_AfterWindow_F0Norm'] == pytest.approx(0.5)
    assert np.isnan(df.loc['ep4', 'Actin_Body_AfterWindow_F0Norm'])   # 60 s after: not covered


def test_efield_file_has_every_trap():
    f = efield.load_efield()
    assert list(f.index) == list(range(1, 19))
    assert len(efield.shown_series(f)) == 2


def _uptake_df(n_per_trap=3, seed=0):
    rng = np.random.default_rng(seed)
    field = efield.load_efield()[efield.shown_series(efield.load_efield())[1]]
    rows = []
    for arm_v in (50, 100):
        for tid in range(1, 19):
            for k in range(n_per_trap):
                u = field[tid] / 1000 * arm_v / 50 + rng.normal(0, 0.02)
                rows.append(dict(Experiment_Folder=f'e{arm_v}_{k}', Trap_ID=tid, Treatment='WT',
                                 Condition_Type='EP', Fate_Status='intact', Voltage_V=arm_v,
                                 Duration_label='5ms', Pressure_Pa=100,
                                 Max_Prot_length_PrePulse_um=rng.normal(10, 1),
                                 Uptake_Tip_dFF0_at_T=u, Uptake_Prot_dFF0_at_T=u,
                                 Uptake_Pole_dFF0_at_T=u / 2, Uptake_Body_dFF0_at_T=u / 2,
                                 Uptake_Read_Time_s=120.0))
    for k in range(8):
        rows.append(dict(Experiment_Folder=f'a{k}', Trap_ID=k + 1, Treatment='WT', Condition_Type='ASP',
                         Fate_Status='intact', Voltage_V=0, Duration_label='ASP', Pressure_Pa=100,
                         Max_Prot_length_PrePulse_um=rng.normal(10, 1),
                         **{f'Uptake_{R}_dFF0_at_T': rng.normal(0, 0.01) for R in q.UPTAKE_REGIONS},
                         Uptake_Read_Time_s=120.0))
    df = pd.DataFrame(rows)
    df['PrePulse_Visco_R2_Flag'] = True
    df['Uptake_Included'] = True
    return df


def test_matrices_use_only_cells_passing_both_filters():
    df = _uptake_df()
    df.loc[df.index[:6], 'PrePulse_Visco_R2_Flag'] = False      # pre-pulse fit failed
    df.loc[df.index[6:9], 'Uptake_Included'] = False            # efflux / short dye trace
    assert int(bm.passes_prepulse_and_uptake(df).sum()) == len(df) - 9
    tab = q.uptake_correlation_table(df)
    full = q.uptake_correlation_table(_uptake_df())
    assert tab['n'].sum() < full['n'].sum()


def test_uptake_figures_and_matrix(tmp_path):
    utils.set_pulse_conditions([(50, '5ms', 100), (100, '5ms', 100)])
    df = _uptake_df()
    assert q.plot_uptake_at_common_time(df, tmp_path, 'WT').exists()
    out = q.plot_uptake_vs_trap(df, tmp_path, 'WT')
    assert out.exists()
    per = pd.read_csv(out.with_suffix('.csv'))
    summary = per[per['Trap_ID'].isna() & (per['Region'] == 'Tip')]
    col = [c for c in per.columns if c.startswith('rho_field[') and ', x' in c][0]
    assert (summary[col] > 0.8).all()           # uptake planted to follow the field
    tab = q.uptake_correlation_table(df)
    assert {'Trap number', 'Max. protrusion length'} <= set(tab['Predictor_label'])
    assert any(lbl.startswith('E field') for lbl in tab['Predictor_label'])
    assert q.plot_parameter_correlation_matrix(df, tmp_path).exists()
    assert (tmp_path / 'Parameter_correlation_matrix_uptake.csv').exists()


def test_actin_over_time_uses_the_common_window(tmp_path):
    from mfae.bulk.plots import figures as tp
    g = _grouped(tmp_path)
    utils.set_treatments(['WT'])
    utils.set_pulse_conditions([(100, '5ms', 100)])
    rows = [dict(Experiment_Folder=t.metadata.full_path.name, Trap_ID=t.trap_id,
                 Condition_Type=t.metadata.condition_type, Fate_Status='intact')
            for traps in g.values() for t in traps]
    window, _, _ = bm.common_prepulse_duration(g, min_s=200)
    tp.plot_thesis_asp_actin_trace_by_condition(g, pd.DataFrame(rows), tmp_path, window)
    assert (tmp_path / "Thesis_ASP_Actin_Trace_by_Condition.pdf").exists()


def test_prepulse_duration_counts_from_cell_entry(tmp_path):
    # recording of 870 s before the pulse, but the cell enters only 100 s before it
    trap = _trap(_meta(tmp_path, 'late'), 1, 870, 100)
    t = trap.protrusion_data['Time_s']
    trap.protrusion_data['Protrusion_Length_um'] = np.where(t < 770, 0.0, 5 + 0.01 * t)
    assert bm.prepulse_duration(trap) == pytest.approx(100)
    window, kept, out = bm.common_prepulse_duration({'g': [trap]}, min_s=200)
    assert window is None and out == 1
    assert bm.prepulse_visco_window(t, trap.protrusion_data['Protrusion_Length_um'],
                                    trap.metadata, 200) == (None, None)


def test_efflux_cells_are_left_out_but_controls_kept(tmp_path):
    g = _grouped(tmp_path)
    eff = g[('HL60', 'WT', 100, 100, 5.0)][0]
    tp = eff.uptake_data['Time_s'] - eff.uptake_data['Time_s'][eff.metadata.pulse_frame]
    eff.uptake_data['Body_dF_F0'] = np.where(tp > 0, -0.1, 0.0)        # loses 10 % of baseline
    asp = g[('HL60', 'WT', 100, 0, 0.0)][0]
    for R in dr.DYE_REGIONS:
        asp.uptake_data[f'{R}_dF_F0'] = np.full(asp.uptake_data['Time_s'].size, -0.1)
    rows = [dict(Experiment_Folder=t.metadata.full_path.name, Trap_ID=t.trap_id,
                 Condition_Type=t.metadata.condition_type)
            for traps in g.values() for t in traps]
    df = bm.attach_uptake_at_common_time(g, pd.DataFrame(rows), 120).set_index('Experiment_Folder')
    assert df.loc['ep0', 'Uptake_Efflux'] and not df.loc['ep0', 'Uptake_Included']
    assert df.loc['ep0', 'Uptake_Efflux_Regions'] == 'Body'
    assert df.loc['ep1', 'Uptake_Included']
    assert df.loc['asp0', 'Uptake_Included']                           # control kept
    utils.set_common_windows(220, 120)
    n = dr.mean_region_traces(g, 'WT', '100V_5ms')['Tip'][3].max()
    assert n == 3                                                      # 60 s cell and efflux cell out


# --- Cell entry: the recording starts before the cell is in the trap ---------

def _late_entry_trap(meta, tid=1, dead_s=60.0, pre_s=240.0, post_s=120.0, dt=2.0):
    """Protrusion has every frame (L = 0 for dead_s before entry); the dye and
    actin CSVs start at entry, like the single-experiment quantification writes them."""
    n_dead, n_pre, n_post = int(dead_s / dt), int(pre_s / dt), int(post_s / dt)
    t = np.arange(n_dead + n_pre + n_post + 1) * dt
    L = np.where(np.arange(t.size) < n_dead, 0.0, 1.0 + 0.01 * (t - dead_s))
    if meta.condition_type == 'EP':
        meta.pulse_frame = n_dead + n_pre             # frame of the full recording
    t_pulse = dead_s + pre_s
    te = t[n_dead:]                                   # entry onwards
    up = {'Time_s': te}
    for R in dr.DYE_REGIONS:
        up[f'{R}_dF_F0'] = np.clip(te - t_pulse, 0, None) * 0.01
    actin = {'Time_s': te, 'Actin_Body_Mean': np.where(te < t_pulse, 100.0, 150.0),
             'Actin_Prot_Mean': np.where(te < t_pulse, 50.0, 25.0),
             'F0_Body': np.full(te.size, 100.0), 'F0_Prot': np.full(te.size, 50.0)}
    return TrapData(trap_id=tid, metadata=meta,
                    protrusion_data={'Time_s': t, 'Protrusion_Length_um': L},
                    uptake_data=up, actin_data=actin, fate_status='intact')


def test_entry_and_pulse_times_are_absolute(tmp_path):
    tr = _late_entry_trap(_meta(tmp_path, 'ep'))
    assert bm.entry_time(tr) == pytest.approx(60.0)
    assert bm.pulse_time(tr) == pytest.approx(300.0)
    assert bm.prepulse_duration(tr) == pytest.approx(240.0)
    assert bm.duration_from_entry(tr) == pytest.approx(360.0)
    g = {('k',): [tr]}
    assert bm.typical_pulse_time(g) == pytest.approx(240.0)     # entry -> pulse, not start -> pulse


def test_dye_and_actin_starting_at_entry_are_aligned_to_the_pulse(tmp_path):
    tr = _late_entry_trap(_meta(tmp_path, 'ep'))
    t = bm.uptake_time_from_pulse(tr)
    # zero exactly where the dye starts to rise (the pulse), not dead_s later
    tip = tr.uptake_data['Tip_dF_F0']
    assert t[np.argmax(tip > 0) - 1] == pytest.approx(0.0)
    row = {}
    bm._apply_actin_summaries(row, tr.actin_data, tr.metadata, None,
                              bm.pulse_time(tr), bm.entry_time(tr))
    assert row['Actin_Body_PrePulse_F0Norm'] == pytest.approx(1.0)
    assert row['Actin_Body_PostPulse_F0Norm'] == pytest.approx(1.5)
    d = dr.mean_region_traces({('k',): [tr] * 3}, 'WT', '100V_5ms')
    tt, med, _band, _n = d['Tip']
    assert med[np.argmin(np.abs(tt - 20.0))] == pytest.approx(0.2)


def test_prepulse_window_starts_at_cell_entry(tmp_path):
    tr = _late_entry_trap(_meta(tmp_path, 'ep'))
    p = tr.protrusion_data
    tw, lw = bm.prepulse_visco_window(p['Time_s'], p['Protrusion_Length_um'], tr.metadata, 200.0)
    assert tw[0] == pytest.approx(60.0)                # entry, not pulse - 200 s
    assert tw[-1] <= 260.0 + 1e-9
    asp = _late_entry_trap(_meta(tmp_path, 'asp', ctype='ASP'))
    p = asp.protrusion_data
    tw, _ = bm.prepulse_visco_window(p['Time_s'], p['Protrusion_Length_um'], asp.metadata, 200.0)
    assert tw[0] == pytest.approx(60.0) and tw[-1] <= 260.0 + 1e-9
    # aspiration-only control aligned to the typical pulse time after entry
    ta = bm.align_to_pulse(asp, asp.uptake_data['Time_s'], control_t=240.0)
    assert ta[0] == pytest.approx(-240.0)


def test_median_iqr_band():
    M = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 10.0], [np.nan, 3.0]])
    med, band = utils.median_iqr(M)
    assert med == pytest.approx([1.0, 2.5])
    assert band.shape == (2, 2)
    assert band[0, 0] == pytest.approx(0.5) and band[1, 0] == pytest.approx(0.5)


def test_burgers_unless_trace_starts_from_zero():
    r, dp, C = bm.DEFAULT_R_EFF, 100.0, bm.HALFSPACE_C
    t = np.linspace(0, 200, 120)
    jeff = bm._jeffreys(t, r, dp, C, 300.0, 2000.0, 50000.0)          # L(0) = 0
    f = bm.fit_viscoelastic(t, np.clip(jeff, 0, None) + 1e-3, r, dp, C)
    assert f['L0_um'] <= bm.VISCO_L0_ZERO_UM
    assert f['best_model'] in ('Jeffreys', None) and list(f['all_models']) == ['Jeffreys']
    burg = bm._burgers(t, r, dp, C, 40.0, 50000.0, 300.0, 2000.0)     # instantaneous step
    f = bm.fit_viscoelastic(t, burg, r, dp, C)
    assert f['L0_um'] > bm.VISCO_L0_ZERO_UM
    assert list(f['all_models']) == ['Burgers']
    assert bm.visco_model_for(0.4) == 'Jeffreys' and bm.visco_model_for(5.0) == 'Burgers'


def test_creep_rejects_jumps_and_scatter_but_keeps_flat_clean_lines():
    t = np.arange(-80, 80, 1.0)
    rng = np.random.default_rng(3)
    flat = 25 + rng.normal(0, 0.1, t.size)                  # no creep, clean: R² ~ 0
    r = bm.creep_rates(t, flat)
    assert r['Creep_R2_Pre'] < bm.CREEP_R2_FLOOR and r['Creep_Fit_OK']
    jump = flat.copy(); jump[(t > 20) & (t < 30)] -= 12      # detection drop after the pulse
    r = bm.creep_rates(t, jump)
    assert not r['Creep_Fit_OK'] and 'after' in r['Creep_Fit_Reason']
    noisy = 25 + rng.normal(0, 1.5, t.size)
    assert not bm.creep_rates(t, noisy)['Creep_Fit_OK']


def test_whole_trace_window_runs_from_entry_to_common_time_after_pulse(tmp_path):
    # two pulsed cells (post-pulse protrusion 120 s and 160 s), one with too
    # little after the pulse, and an aspiration-only control
    ep1 = _late_entry_trap(_meta(tmp_path, 'ep1'), tid=1, dead_s=60, pre_s=240, post_s=120)
    ep2 = _late_entry_trap(_meta(tmp_path, 'ep2'), tid=2, dead_s=20, pre_s=200, post_s=160)
    short = _late_entry_trap(_meta(tmp_path, 'ep3'), tid=3, dead_s=20, pre_s=200, post_s=40)
    asp = _late_entry_trap(_meta(tmp_path, 'asp', ctype='ASP'), tid=4, dead_s=10, pre_s=500, post_s=0)
    g = {('ep',): [ep1, ep2, short], ('asp',): [asp]}
    T, kept, out = bm.common_whole_post_duration(g)
    assert T == pytest.approx(120.0) and kept == 3 and out == 1   # short cell left out

    t, L, off = bm.whole_trace_window(ep2, post_s=T)
    assert t[0] == pytest.approx(0.0)                    # from cell entry
    assert off == pytest.approx(200.0)                   # its own pulse
    assert t[-1] == pytest.approx(200.0 + 120.0)         # pulse + T, not end of recording
    assert bm.whole_trace_window(short, post_s=T) is None

    ct = bm.typical_pulse_time(g)                        # median entry->pulse: 200 s
    t, L, off = bm.whole_trace_window(asp, control_t=ct, post_s=T)
    assert off == pytest.approx(ct) and t[-1] == pytest.approx(ct + T)


def test_whole_trace_is_power_law_only_with_controls(tmp_path):
    ep = _late_entry_trap(_meta(tmp_path, 'ep'), tid=1, dead_s=20, pre_s=200, post_s=160)
    asp = _late_entry_trap(_meta(tmp_path, 'asp', ctype='ASP'), tid=2, dead_s=10, pre_s=500, post_s=0)
    for tr in (ep, asp):                                 # a power-law creep
        t, L = tr.protrusion_data['Time_s'], tr.protrusion_data['Protrusion_Length_um']
        te = bm.entry_time(tr)
        tr.protrusion_data['Protrusion_Length_um'] = np.where(L > 0, 1.0 + 0.8 * np.clip(t - te, 0, None) ** 0.4, 0.0)
    g = {('ep',): [ep], ('asp',): [asp]}
    utils.set_whole_window(100.0)
    try:
        df = bm.run_all_mechanics({('asp',): [asp]}, control_data=g)   # one group, control from the run
    finally:
        utils.set_whole_window(None)
    r = df.iloc[0]
    assert not any(c.startswith('MI_Whole_Linear') for c in df.columns)
    assert r['MI_Whole_Best_Model'] == 'Power-Law'
    assert r['MI_Whole_PL_b'] == pytest.approx(0.4, abs=0.02)
    assert r['MI_Whole_Pulse_Time_s'] == pytest.approx(200.0)   # typical pulse time of the pulsed cells
    assert r['MI_Whole_Window_Duration_s'] == pytest.approx(300.0)
    assert bool(r['MI_Whole_R2_Flag'])
    assert asp.control_pulse_time_s == pytest.approx(200.0)


def test_plateau_keeps_fit_with_flow_viscosity_censored():
    r, dp = bm.DEFAULT_R_EFF, 1900.0
    t = np.arange(0, 217, 1.75)
    plateau = 7.5 + 22 * (1 - np.exp(-t / 45))                         # no steady flow
    f = bm.fit_viscoelastic(t, plateau, r, dp)
    assert f['best_model'] == 'Burgers' and f['flow_censored']
    assert f['best_r2'] > 0.99
    creep = bm._burgers(t, r, dp, bm.HALFSPACE_C, 560.0, 14000.0, 1400.0, 300.0)
    assert not bm.fit_viscoelastic(t, creep, r, dp)['flow_censored']   # flowing cell: measured
