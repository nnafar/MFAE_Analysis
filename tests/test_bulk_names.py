# -*- coding: utf-8 -*-
"""Bulk analysis: name fields matched case-insensitively, any treatment, several cell types."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from mfae.bulk import loader, utils  # noqa: E402


def _meta(name):
    m = loader.BulkDataLoader._parse_folder_name(loader.BulkDataLoader, name, Path(name))
    assert m is not None, name
    return m


@pytest.fixture(autouse=True)
def _reset_treatments():
    yield
    utils.set_treatments(['WT', 'CytD'])


def test_name_fields_differing_only_in_case_are_one():
    metas = [_meta("260110_MDAMB231_WT_Chip1_Experiment1-1100Pa-100V-5ms-frame10"),
             _meta("260111_MDAMB231_WT_Chip1_Experiment2-1100Pa-100V-5ms-frame10"),
             _meta("260112_mdamb231_wt_chip1_experiment3-1100Pa-100V-5ms-frame10"),
             _meta("260113_MDAMB231_lifeact_CHIP2_Experiment4-1100Pa-100V-5ms-frame10"),
             _meta("260114_MDAMB231_LifeAct_Chip2_Experiment5-1100Pa-100V-5ms-frame10"),
             _meta("260115_MDAMB231_LIFEACT_Chip2_Experiment6-1100Pa-100V-5ms-frame10")]
    loader.unify_names(metas)
    assert {m.cell_type for m in metas} == {"MDAMB231"}          # most common spelling
    assert [m.treatment for m in metas] == ["WT"] * 3 + ["LIFEACT"] * 3 or \
        [m.treatment for m in metas] == ["WT"] * 3 + ["LifeAct"] * 3
    assert {m.chip for m in metas} == {"Chip1", "Chip2"}
    assert metas[2].experiment_number == "experiment3"            # only one spelling: kept
    assert all(m.treatment_name == m.treatment for m in metas)    # one cell type: no prefix


def test_number_style_and_treatment_aliases_are_one():
    metas = [_meta("260110_MDAMB231_WT_Chip1_Experiment1-1100Pa-100V-5ms-frame10"),
             _meta("260111_MDAMB231_Wildtype_Chip01_Experiment01-1100Pa-100V-5ms-frame10"),
             _meta("260112_MDAMB231_wild type_CHIP 1_Experiment2-1100Pa-100V-5ms-frame10"),
             _meta("260113_MDAMB231_CytochalasinD_Chip002_Experiment3-1100Pa-0V-0ms-frame0"),
             _meta("260114_MDAMB231_Blebb_Chip2_Experiment4-1100Pa-0V-0ms-frame0")]
    loader.unify_names(metas)
    assert [m.treatment for m in metas] == ["WT", "WT", "WT", "CytD", "Blebb"]
    assert [m.chip for m in metas] == ["Chip1", "Chip1", "Chip1", "Chip2", "Chip2"]
    assert metas[0].experiment_number == metas[1].experiment_number
    assert loader.name_key("Chip01") == loader.name_key("chip 1") == "chip1"
    assert loader.name_key("Chip10") != loader.name_key("Chip1")


def test_ties_take_the_first_spelling_alphabetically():
    metas = [_meta("260110_MDAMB231_LifeAct_Chip1_Experiment1-1100Pa-100V-5ms-frame10"),
             _meta("260111_MDAMB231_lifeact_Chip1_Experiment2-1100Pa-100V-5ms-frame10")]
    loader.unify_names(metas)
    assert {m.treatment for m in metas} == {"LifeAct"}


def test_several_cell_types_are_kept_apart():
    metas = [_meta("260110_MDAMB231_WT_Chip1_Experiment1-1100Pa-100V-5ms-frame10"),
             _meta("260111_HeLa_WT_Chip1_Experiment2-1100Pa-100V-5ms-frame10"),
             _meta("260112_hela_Blebb_Chip1_Experiment3-1100Pa-0V-0ms-frame0")]
    loader.unify_names(metas)
    assert [m.treatment for m in metas] == ["MDAMB231 WT", "HeLa WT", "HeLa Blebb"]
    assert [m.treatment_name for m in metas] == ["WT", "WT", "Blebb"]
    assert loader.condition_prefix("HeLa", "HeLa WT") == "HeLa_WT"
    utils.set_treatments([m.treatment for m in metas])
    assert utils.treatment_from_condition("HeLa_WT_1100Pa_ASP") == "HeLa WT"
    assert utils.treatment_base("HeLa Blebb") == "Blebb" and utils.cell_of("HeLa Blebb") == "HeLa"
    assert utils.reference_for("HeLa Blebb", [m.treatment for m in metas]) == "HeLa WT"
    assert utils.tick_label("HeLa WT") == "WT\nHeLa"


def test_any_treatment_gets_its_own_colour_marker_and_place():
    treats = ["LifeAct", "Blebb", "CytD", "WT"]
    utils.set_treatments(treats)
    assert utils.order_treatments(treats) == ["WT", "CytD", "Blebb", "LifeAct"]
    assert utils.TREATMENT_ORDER == ["WT", "CytD", "Blebb", "LifeAct"]
    assert utils.reference_treatment(treats) == "WT"
    assert utils.reference_treatment(["LifeAct", "Blebb"]) == "Blebb"    # no WT: first in order
    colours = {t: utils.treatment_color(t) for t in treats}
    assert colours["WT"] == "#1065AB" and colours["CytD"] == "#B31529"
    assert len(set(colours.values())) == 4
    markers = {utils.get_style_marker(t) for t in treats}
    assert len(markers) == 4 and "x" not in markers
    utils.set_durations(["5ms", "100us"])
    assert utils.get_style_color("WT", "5ms") == "#1065AB"            # the blue-to-red scheme
    assert utils.get_style_color("WT", "100us") == "#3A93C3"
    assert utils.get_style_color("CytD", "5ms") == "#B31529"
    shades = [utils.get_style_color("Blebb", p) for p in ("ASP", "5ms", "1ms", "100us")]
    assert len(set(shades)) == 4 and "#808080" not in shades
    assert len(set(utils.treatment_ramp("Blebb", 8))) == 8
    assert utils.treatment_from_condition("MDAMB231_Blebb_1100Pa_100V_5ms") == "Blebb"


def test_main_treatment_without_wt():
    from mfae.bulk.plots import common
    df = pd.DataFrame({'Treatment': ['LifeAct'] * 3 + ['Blebb'] * 3,
                       'Condition_Type': ['EP', 'EP', 'ASP', 'EP', 'EP', 'ASP']})
    assert common.base_treatment(df) == 'Blebb'                       # tie: first in order
    assert common.treatments_with_pulse(df) == ('Blebb', 'LifeAct')
    assert common.asp_baseline_treatment(df) == 'Blebb'


def _mechanics(treats):
    rng = np.random.default_rng(0)
    rows = []
    for t in treats:
        for ct, dur, volt in [('ASP', '0ms', 0), ('EP', '5ms', 100), ('EP', '1ms', 50)]:
            for i in range(9):
                rows.append(dict(
                    Treatment=t, Cell_Type='X', Condition_Type=ct, Duration_label=dur,
                    Duration_ms=float(dur[:-2]), Voltage_V=volt, Pressure_Pa=1100,
                    Fate_Status='intact' if i % 3 else 'ruptured_post',
                    Experiment_Folder=f"exp_{t}_{i % 3}", Date=260110 + i % 3, Trap_ID=i,
                    Chip_ID=f"Chip{1 + i % 2}",
                    PrePulse_Best_Model='Burgers', PrePulse_Visco_R2_Flag=True,
                    **{f"PrePulse_{k}": rng.lognormal(4, .3)
                       for k in ('E_Pa', 'E1_Pa', 'eta1_Pa_s', 'eta2_Pa_s', 'Tau_s')},
                    Best_Model='Burgers', Visco_R2_Flag=True, E_Pa=rng.lognormal(5, .3),
                    F0_Body=rng.lognormal(6, .2), F0_Prot=rng.lognormal(6, .2),
                    MI_Best_Model='Linear', Linear_Slope=rng.normal(.1, .02), Linear_R2=0.95,
                    PL_a=np.nan, PL_b=np.nan, PL_R2=np.nan))
    return pd.DataFrame(rows)


def test_figures_draw_any_treatments(tmp_path, caplog):
    from mfae.bulk.plots import common as bp, figures as tp
    treats = ['WT', 'CytD', 'LifeAct', 'HeLa Blebb']
    df = _mechanics(treats)
    utils.set_treatments(treats)
    bp.plot_prepulse_visco_parameter_boxplots(df, tmp_path, include_cytd=True)
    tp.plot_thesis_asp_actin_f0_boxplot(df, tmp_path)
    tp.plot_thesis_ep_fate_mi_boxplots(df, tmp_path)
    names = {p.name for p in tmp_path.glob("*.pdf")}
    assert {"Thesis_PrePulse_Visco_Parameter_Boxplots.pdf", "Thesis_ASP_Actin_F0_Boxplot.pdf",
            "Thesis_EP_Fate_MI_Boxplots.pdf"} <= names
    assert "unknown" not in caplog.text.lower()


# --------------------------------------------------------------------- #
# Any pulse duration; a marker for every condition.
# --------------------------------------------------------------------- #

@pytest.fixture
def restore_durations():
    saved = list(utils.DURATION_ORDER)
    saved_conditions = list(utils.PULSE_CONDITIONS)
    utils.PULSE_CONDITIONS[:] = []
    yield
    utils.DURATION_ORDER[:] = saved
    utils.PULSE_CONDITIONS[:] = saved_conditions


def test_durations_are_ordered_longest_first(restore_durations):
    utils.set_durations(['100us', '5ms', '1ms', '1ms'])
    assert utils.DURATION_ORDER == ['5ms', '1ms', '100us']
    assert utils.pulses_shortest_first() == ['100us', '1ms', '5ms']


def test_every_condition_has_its_own_marker_and_shade(restore_durations):
    utils.set_durations(['5ms', '1ms', '100us', '10us', '20ms', '2ms'])
    conds = ['ASP'] + list(utils.DURATION_ORDER)
    markers = [utils.protocol_marker(c) for c in conds]
    assert markers[0] == 'o' and len(set(markers)) == len(markers)
    colours = [utils.get_style_color('WT', c) for c in conds]
    assert len(set(colours)) == len(colours)
    # A duration nobody registered takes its place in the order, and the
    # markers stay distinct.
    utils.protocol_marker('7ms')
    conds = ['ASP'] + list(utils.DURATION_ORDER)
    assert '7ms' in conds
    assert len({utils.protocol_marker(c) for c in conds}) == len(conds)


def test_region_and_model_markers():
    assert utils.region_marker('Body') != utils.region_marker('Protrusion')
    assert utils.model_marker('Linear') != utils.model_marker('Power-Law')
    assert utils.model_linestyle('Linear') != utils.model_linestyle('Power-Law')


def _uptake_df(durations):
    rng = np.random.default_rng(1)
    rows = []
    for dur in durations:
        for i in range(10):
            r = dict(Treatment='WT', Condition_Type='EP', Duration_label=dur,
                     Fate_Status='intact', Trap_ID=i)
            for reg in ('Body', 'Prot'):
                p = f'Uptake_{reg}_VolNorm'
                r.update({f'{p}_A': rng.lognormal(1, .3), f'{p}_tau': rng.lognormal(3, .3),
                          f'{p}_R2': .95, f'{p}_R2_Flag': True})
            rows.append(r)
    return pd.DataFrame(rows)


def test_uptake_table_takes_any_number_of_pulses(restore_durations):
    from mfae.bulk.plots import uptake as up
    durations = ['5ms', '1ms', '100us']
    utils.set_durations(durations)
    table = up.build_uptake_kinetics_table(_uptake_df(durations))
    for arm in durations:
        assert (table[f'{arm}_n'] == 10).all()
    # Each longer pulse against the shortest; the old columns keep the first pair.
    assert {'p_100us_vs_1ms', 'p_100us_vs_5ms', 'delta_100us_vs_5ms'} <= set(table.columns)
    assert (table['p_MannWhitney'] == table['p_100us_vs_1ms']).all()
    latex = up.format_uptake_kinetics_latex(table)
    assert r'\SI{1}{\milli\second}' in latex and r'\multicolumn{8}' in latex

    utils.set_durations(['5ms', '100us'])
    latex = up.format_uptake_kinetics_latex(
        up.build_uptake_kinetics_table(_uptake_df(['5ms', '100us'])))
    assert r'\begin{tabular}{lcccc}' in latex
    assert r'\SI{100}{\micro\second} versus \SI{5}{\milli\second}' in latex


def test_uptake_labels_for_any_duration(restore_durations):
    from mfae.bulk.plots import uptake as up
    utils.set_durations(['20ms', '250us'])
    assert list(up.CONDITION_ORDER) == ['ASP', '20ms', '250us']
    assert list(up.PULSE_ORDER) == ['250us', '20ms']
    assert up.CONDITION_LABEL['250us'] == 'EP 250 µs'
    assert up.PULSE_LATEX['20ms'] == r'\SI{20}{\milli\second}'
    assert up._condition_key({'Condition_Type': 'EP', 'Duration_label': '20ms'}) == '20ms'


def test_combined_whole_trace_draws_any_pulses(tmp_path, restore_durations):
    from mfae.bulk.plots import figures as tp
    utils.set_durations(['5ms', '1ms', '100us'])
    rng = np.random.default_rng(2)
    t = np.arange(60) * 1.0
    grouped, rows = {}, []
    for ct, dur, volt in [('ASP', 'ASP', 0), ('EP', '5ms', 100), ('EP', '1ms', 50), ('EP', '100us', 300)]:
        traps = []
        for i in range(8):
            name = f"exp_{dur}_{i}"
            meta = loader.ExperimentMetadata(
                date='260110', cell_type='X', treatment='WT', chip='1', experiment_number=str(i),
                pressure=1100, voltage=volt, duration=0.0, duration_label=dur, pulse_frame=20,
                condition_type=ct, full_path=tmp_path / name)
            fate = 'intact' if i % 4 else 'ruptured_post'
            L = 0.1 * t + rng.normal(0, 0.05, t.size)
            traps.append(loader.TrapData(trap_id=1, metadata=meta, uptake_data={},
                                         protrusion_data={'Time_s': t, 'Protrusion_Length_um': L},
                                         fate_status=fate))
            rows.append(dict(Treatment='WT', Condition_Type=ct, Voltage_V=volt, Duration_label=dur,
                             Fate_Status=fate, Experiment_Folder=name, Trap_ID=1,
                             MI_Whole_R2_Flag=True))
        grouped[('X', 'WT', 1100, volt, dur)] = traps
    tp.plot_thesis_combined_wholetrace_trace_by_fate(grouped, pd.DataFrame(rows), tmp_path)
    assert (tmp_path / "Thesis_Combined_WholeTrace_Trace_by_Fate.pdf").exists()


def test_correlation_rows_for_every_pulse_present(restore_durations):
    from mfae.bulk.plots import uptake as up
    utils.set_durations(['5ms', '1ms', '100us'])
    df = _uptake_df(['5ms', '100us'])                 # 1 ms registered, but no cells
    df['PrePulse_Visco_R2_Flag'] = True
    df['PrePulse_E_Pa'] = np.arange(len(df), dtype=float)
    df['MI_Whole_R2_Flag'] = True
    df['MI_Whole_Linear_Slope'] = 0.1
    df['Cell_Body_Volume_PrePulse_um3'] = 1000.0 + df.index
    df['Max_Prot_length_PrePulse_um'] = 5.0 + df.index
    df['Prot_Volume_PrePulse_um3'] = 50.0 + df.index
    df['MI_Whole_PL_b'] = 0.5 + 0.01 * df.index
    df['MI_Whole_PL_a'] = 1.0 + df.index
    df['MI_Whole_PL_R2'] = 0.95
    sweep = up.build_uptake_correlation_sweep_table(df)
    for predictor in ('Trap ID', 'Pre-pulse E'):
        arms = set(sweep.loc[sweep['Predictor'] == predictor, 'Duration_label'])
        assert arms == {'5ms', '100us'}
    # the whole recording enters as the power law, not the slope m
    preds = set(sweep['Predictor'])
    assert {'Power-law exponent b', 'Power-law prefactor a'} <= preds
    assert 'Whole-trace slope m' not in preds
    # the volume is matched to the region
    regions = sweep.groupby('Predictor')['Region'].agg(set)
    assert regions['Protrusion volume'] == {'Protrusion'}
    assert regions['Body volume'] == {'Body'}


def test_uptake_groups_by_voltage_as_well(restore_durations):
    """50, 100 and 150 V at 1 ms are three groups, not one '1 ms' group."""
    from mfae.bulk.plots import uptake as up
    df = pd.concat([_uptake_df(['1ms']).assign(Voltage_V=v, Pressure_Pa=1100)
                    for v in (50, 100, 150)], ignore_index=True)
    table = up.build_uptake_kinetics_table(df)
    for v in (50, 100, 150):
        assert (table[f'{v}V_1ms_n'] == 10).all()
    assert list(up.PULSE_ORDER) == ['50V_1ms', '100V_1ms', '150V_1ms']
    assert up.CONDITION_LABEL['150V_1ms'] == '150 V, 1 ms'
    assert up.PULSE_LATEX['50V_1ms'] == r'\SI{50}{\volt}, \SI{1}{\milli\second}'


def test_symbols_are_large_enough():
    assert utils.SYMBOL_SIZE >= 7
    assert utils.get_line_kwargs('WT', '5ms', size=3)['markersize'] >= utils.SYMBOL_SIZE
    assert utils.get_scatter_kwargs('WT', '5ms', size=10)['s'] >= utils.SYMBOL_AREA
