"""Beeswarm SuperPlot dots, uptake correlation matrix, cell attrition flow."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

from mfae.bulk import utils


def test_beeswarm_offsets_do_not_overlap():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 60)
    d = 0.1
    x = utils.beeswarm_offsets(y, y_diam=d, x_diam=d, max_half=10.0)
    pts = np.c_[x / d, y / d]
    dist = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    assert dist.min() >= 0.99
    # spread out values need no offset
    assert np.allclose(utils.beeswarm_offsets([0, 1, 2], 0.1, 0.1, 1.0), 0)


def test_beeswarm_offsets_squeezed_to_max_half():
    x = utils.beeswarm_offsets(np.zeros(40), y_diam=1.0, x_diam=0.1, max_half=0.3)
    assert np.abs(x).max() <= 0.3 + 1e-9


def _sweep(metric):
    rows = []
    for pred, region, arms in [('Body volume', 'Body', ['pooled']),
                               ('Whole-trace slope m', 'Body', ['100us', '5ms']),
                               ('Pre-pulse E', 'Body', ['100us', '5ms'])]:
        for i, a in enumerate(arms):
            rows.append(dict(Predictor=pred, Region=region, Duration_label=a,
                             rho=0.6 - 0.5 * i, p=0.01 if i == 0 else 0.4, n=12,
                             Uptake_Metric=metric))
    return pd.DataFrame(rows)


def test_correlation_matrix_written(tmp_path):
    from mfae.bulk.plots import uptake as up
    utils.set_durations(['5ms', '100us'])
    out = up.plot_uptake_correlation_matrix({'A': _sweep('A'), 'Uref': _sweep('Uref')},
                                            tmp_path, treatment='WT')
    assert out is not None and out.exists()
    assert out.name == "Uptake_vs_mechanics_correlation_matrix_WT.pdf"


def test_correlation_matrix_skipped_without_values(tmp_path):
    from mfae.bulk.plots import uptake as up
    t = _sweep('A').assign(rho=np.nan)
    assert up.plot_uptake_correlation_matrix({'A': t}, tmp_path, 'WT') is None


def _attrition_inputs():
    att = pd.DataFrame([
        dict(Treatment='WT', Condition_Type='ASP', Voltage_V=0, Duration_ms=0, Pressure_Pa=1100,
             analysed_intact=3, analysed_ruptured=0, ruptured_pre_pulse=0, not_viable=1,
             post_pulse_arrival=0, detection_failure=2),
        dict(Treatment='WT', Condition_Type='EP', Voltage_V=100, Duration_ms=5, Pressure_Pa=1100,
             analysed_intact=2, analysed_ruptured=1, ruptured_pre_pulse=1, not_viable=0,
             post_pulse_arrival=0, detection_failure=0),
    ])
    mech = pd.DataFrame([
        dict(Treatment='WT', Condition_Type='ASP', Voltage_V=0, Duration_ms=0, Pressure_Pa=1100,
             Fate_Status='intact', Best_Model='Burgers', Visco_R2_Flag=True),
        dict(Treatment='WT', Condition_Type='ASP', Voltage_V=0, Duration_ms=0, Pressure_Pa=1100,
             Fate_Status='intact', Best_Model='Burgers', Visco_R2_Flag=False),
        dict(Treatment='WT', Condition_Type='ASP', Voltage_V=0, Duration_ms=0, Pressure_Pa=1100,
             Fate_Status='intact', Best_Model=None, Visco_R2_Flag=None),
        dict(Treatment='WT', Condition_Type='EP', Voltage_V=100, Duration_ms=5, Pressure_Pa=1100,
             Fate_Status='intact', PrePulse_Best_Model='Jeffreys', PrePulse_Visco_R2_Flag=True),
        dict(Treatment='WT', Condition_Type='EP', Voltage_V=100, Duration_ms=5, Pressure_Pa=1100,
             Fate_Status='intact', PrePulse_Best_Model='Jeffreys', PrePulse_Visco_R2_Flag=True),
        dict(Treatment='WT', Condition_Type='EP', Voltage_V=100, Duration_ms=5, Pressure_Pa=1100,
             Fate_Status='ruptured_post', PrePulse_Best_Model=None, PrePulse_Visco_R2_Flag=None),
    ])
    return att, mech


def test_attrition_cell_table_counts():
    from mfae.bulk.plots import attrition_flow as af
    utils.set_treatments(['WT'])
    t = af.cell_table(*_attrition_inputs())
    by = t.groupby(['Condition', 'Outcome'])['n'].sum().to_dict()
    assert by[('No pulse', 'intact')] == 3
    assert by[('No pulse', 'detection_failure')] == 2
    assert by[('100 V, 5 ms', 'ruptured')] == 1
    assert by[('100 V, 5 ms', 'ruptured_pre_pulse')] == 1
    fits = t[t['Outcome'].isin(af.ANALYSED)].groupby('Fit')['n'].sum().to_dict()
    assert fits == {'pass': 3, 'fail': 1, 'none': 2}


def test_attrition_flow_written(tmp_path):
    from mfae.bulk.plots import attrition_flow as af
    utils.set_treatments(['WT'])
    out = af.plot_attrition_flow(*_attrition_inputs(), tmp_path / "flow.pdf")
    assert out.exists()


def test_attrition_stack_keeps_small_nodes_readable():
    from mfae.bulk.plots import attrition_flow as af
    pos, _ = af._stack({'a': 200, 'b': 1, 'c': 50}, ['a', 'b', 'c'], 1.0, 0.03)
    heights = {k: b - a for k, (a, b) in pos.items()}
    assert heights['b'] >= af.MIN_NODE_H - 1e-9
    assert heights['a'] > heights['c'] > heights['b']
    assert abs(sum(heights.values()) + 2 * 0.03 - 1.0) < 1e-9


def test_pulse_conditions_get_own_shade_and_marker():
    utils.set_treatments(['LifeAct'])
    utils.set_durations(['1ms'])
    utils.set_pulse_conditions([(50, '1ms', 1900), (100, '1ms', 1900), (150, '1ms', 1900)])
    assert not utils.SPLIT_BY_PRESSURE
    keys = ['50V_1ms', '100V_1ms', '150V_1ms']
    assert utils.PULSE_CONDITIONS == ['150V_1ms', '100V_1ms', '50V_1ms']   # strongest first
    colours = {utils.get_style_color('LifeAct', k) for k in keys}
    markers = {utils.protocol_marker(k) for k in keys}
    assert len(colours) == 3 and len(markers) == 3
    assert utils.protocol_marker('ASP') not in markers


def test_pulse_conditions_split_by_pressure_when_several():
    from mfae.bulk.plots import figures, common
    utils.set_pulse_conditions([(50, '1ms', 1100), (50, '1ms', 1900)])
    try:
        assert utils.SPLIT_BY_PRESSURE
        assert utils.condition_key(50, '1ms', 1100) == '50V_1ms_1100Pa'
        assert figures._pulse_tag(50, '1ms', 1100) == '50V 1ms 1100Pa'
        assert figures._parse_bucket_to_style('EP-pre 50V 1ms 1900Pa (intact)') == ('50V_1ms_1900Pa', 'intact')
        assert figures._bucket_display('EP-pre 50V 1ms 1100Pa (ruptured)') == '50 V, 1 ms, 1100 Pa (Ruptured)'
        label = common._prepulse_new_category_label(pd.Series(dict(
            Condition_Type='EP', Treatment='LifeAct', Voltage_V=50, Duration_label='1ms',
            Pressure_Pa=1100, Fate_Status='intact')))
        assert label == '50 V, 1 ms, 1100 Pa (Intact)'
        assert utils.get_style_color('LifeAct', '50V_1ms_1100Pa') != utils.get_style_color('LifeAct', '50V_1ms_1900Pa')
    finally:
        utils.set_pulse_conditions([])


def test_bucket_order_by_voltage_not_text():
    from mfae.bulk.plots import figures
    b = ['EP-pre 150V 1ms (intact)', 'EP-pre 50V 1ms (intact)', 'ASP', 'EP-pre 100V 1ms (intact)']
    assert sorted(b, key=figures._bucket_sort_key) == [
        'ASP', 'EP-pre 50V 1ms (intact)', 'EP-pre 100V 1ms (intact)', 'EP-pre 150V 1ms (intact)']
