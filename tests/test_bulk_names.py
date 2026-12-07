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
    assert utils.get_style_color("WT", "5ms") == utils.MFA_STYLE_COLOR[("WT", "5ms")]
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
