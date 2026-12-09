"""Central-question figures and the numbers behind them."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mfae.bulk import mechanics as bm, parts, layout
from mfae.bulk.plots import questions as q


def test_creep_rates_equal_windows_skip_jump():
    t = np.arange(-100, 100, 1.0)
    y = np.where(t < 0, 10 + 0.01 * t, 15 + 0.05 * t)   # jump of 5 at the pulse
    r = bm.creep_rates(t, y)
    assert r['Creep_Window_s'] == pytest.approx(min(bm.CREEP_WINDOW_MAX_S, 100 - 1 - bm.CREEP_SKIP_S))
    assert r['Creep_Rate_Pre_um_s'] == pytest.approx(0.01, abs=1e-9)
    assert r['Creep_Rate_Post_um_s'] == pytest.approx(0.05, abs=1e-9)


def test_creep_rates_short_record_gives_nothing():
    t = np.arange(-3, 3, 0.5)
    assert bm.creep_rates(t, 10 + t) == {}


def test_bh_adjust_matches_definition():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    adj = q.bh_adjust(p)
    assert np.isnan(adj[3])
    assert adj[:3] == pytest.approx([0.03, 0.04, 0.04])


def test_correlation_table_finds_planted_relation():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'Trap_ID': np.arange(40) % 10,
                       'PrePulse_E_Pa': rng.lognormal(5, .3, 40)})
    df['Max_Prot_length_PrePulse_um'] = 50 - 0.1 * df['PrePulse_E_Pa'] + rng.normal(0, .5, 40)
    tab = q.correlation_table(df)
    hit = tab[(tab['Var_A'] == 'Max_Prot_length_PrePulse_um') & (tab['Var_B'] == 'PrePulse_E_Pa')]
    assert hit['rho'].iloc[0] < -0.8 and hit['p_BH'].iloc[0] < 0.05


def test_new_figures_are_core():
    for name in ("Creep_rate_before_vs_after_pulse.pdf", "Power_law_parameters_whole_recording.pdf",
                 "Parameter_correlation_matrix.pdf", "Uptake_over_time_by_region_WT.pdf",
                 "Uptake_at_common_time_by_condition_WT.pdf", "Uptake_at_common_time_vs_trap_WT.pdf", "Uptake_over_time_tip_and_pole_WT.pdf"):
        assert layout.is_core(name), name
    assert not layout.is_core("Trap_position_heatmap_WT.pdf")
    # overlaps with the other uptake-over-time figures: extras only
    assert not layout.is_core("Uptake_over_time_by_condition_WT.pdf")


def test_extras_gate_only_in_bulk_run(tmp_path):
    import matplotlib.pyplot as plt
    from mfae.bulk.plots import paper  # noqa: F401  (installs the hook)
    fig = plt.figure()
    parts.set_skip_extras(False)
    fig.savefig(tmp_path / "Trap_position_heatmap_WT.pdf")
    assert (tmp_path / "Trap_position_heatmap_WT.pdf").exists()
    parts.set_skip_extras(True)
    try:
        fig.savefig(tmp_path / "Trend_along_the_trap_row_WT.pdf")
        fig.savefig(tmp_path / "Creep_rate_before_vs_after_pulse.pdf")
    finally:
        parts.set_skip_extras(False)
        plt.close(fig)
    assert not (tmp_path / "Trend_along_the_trap_row_WT.pdf").exists()
    assert (tmp_path / "Creep_rate_before_vs_after_pulse.pdf").exists()


def test_creep_fits_give_the_lines_behind_the_rates():
    t = np.arange(-100, 100, 1.0)
    y = np.where(t < 0, 10 + 0.01 * t, 15 + 0.05 * t)
    f = bm.creep_fits(t, y)
    assert f['pre'] == pytest.approx((0.01, 10.0), abs=1e-9)
    assert f['post'] == pytest.approx((0.05, 15.0), abs=1e-9)
    assert bm.creep_rates(t, y)['Creep_Rate_Post_um_s'] == pytest.approx(f['post'][0])


@pytest.mark.parametrize("name, sub", [
    ("Creep_rate_fits_per_cell_50V_1ms_intact.pdf", "Creep_rate_fits_per_cell"),
    ("Creep_rate_fits_per_cell_aspiration.pdf", "Creep_rate_fits_per_cell"),
    ("Parameter_correlation_scatter.pdf", "Parameter_correlations"),
    ("Uptake_vs_mechanics_scatter_Uptake_at_common_time_WT.pdf", "Uptake_vs_mechanics_correlations"),
])
def test_supplementary_figures_get_their_own_subfolder(name, sub):
    dest = layout.destination(("_staging", "4_Whole_Trace", "All_conditions", name))
    assert dest[1:4] == ("Figures", "Supplementary", sub) and dest[-1] == name
    assert layout.is_core(name)


def test_creep_fit_r2_gate():
    t = np.arange(-100, 100, 1.0)
    clean = bm.creep_rates(t, np.where(t < 0, 10 + 0.01 * t, 15 + 0.05 * t))
    assert clean['Creep_R2_Pre'] == pytest.approx(1.0) and clean['Creep_Fit_OK']
    rng = np.random.default_rng(0)
    noisy = np.where(t < 0, 10 + 0.01 * t, 15 + rng.normal(0, 1.0, t.size))   # no line after
    r = bm.creep_rates(t, noisy)
    assert r['Creep_R2_Post'] < bm.CREEP_R2_FLOOR and not r['Creep_Fit_OK']
    df = pd.DataFrame([dict(Condition_Type='EP', Treatment='WT', Fate_Status='intact',
                            Duration_label='1ms', Voltage_V=50, Pressure_Pa=1100, **clean),
                       dict(Condition_Type='EP', Treatment='WT', Fate_Status='intact',
                            Duration_label='1ms', Voltage_V=50, Pressure_Pa=1100, **r)])
    assert len(q._creep_cohort(df)) == 1
    assert len(q._creep_cohort(df, gate=False)) == 2
