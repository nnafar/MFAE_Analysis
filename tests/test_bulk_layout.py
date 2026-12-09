# -*- coding: utf-8 -*-
"""Bulk results: one Bulk_Analysis_results/ folder with a sub-folder per setup, plain file names."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from mfae.bulk import layout as bl  # noqa: E402


def _names_in_the_code():
    """Every literal output name the bulk code can save (f-string fields filled with a cohort)."""
    names = set()
    rx = re.compile(r"f?[\"']((?:Thesis_|MI_|ASP_|spatial_|spearman)[^\"'\n]*\.(?:pdf|png|csv|tex))[\"']")
    for py in (ROOT / "mfae" / "bulk").rglob("*.py"):
        for m in rx.finditer(py.read_text(encoding="utf-8")):
            n = re.sub(r"\{[^}]*\}", "LifeAct", m.group(1))
            names.add(n)
    return sorted(names)


@pytest.mark.parametrize("old", _names_in_the_code())
def test_every_output_gets_a_plain_name(old):
    new = bl.plain_name(old)
    assert not new.startswith(("Thesis_", "MI_", "ASP_")), (old, new)
    assert "(" not in new and "EP-pre" not in new and Path(new).suffix == Path(old).suffix
    assert bl._note(new), f"no README description for {new} (from {old})"


@pytest.mark.parametrize("old", ["Thesis_MI_Boxplot_EP-pre_100V_1ms_(intact).pdf",
                                 "Thesis_Fate_Pie_LifeAct_EP-whole_1ms.pdf",
                                 "spatial_heatmap_EP-pre_50V_1ms_(ruptured)_Body.png"])
def test_cohort_part_is_cleaned(old):
    new = bl.plain_name(old)
    assert "EP-" not in new and "(" not in new and "__" not in new, new


def test_examples_read_as_what_they_show():
    assert bl.plain_name("Thesis_PrePulse_Visco_Parameter_Boxplots.pdf") == \
        "Viscoelastic_parameters_before_pulse_by_condition.pdf"
    assert bl.plain_name("Thesis_Fate_PrePulse_Visco_Boxplots.pdf") == "Viscoelastic_parameters_before_pulse_by_fate.pdf"
    assert bl.plain_name("Thesis_Combined_Protrusion_Dynamics_MI.pdf") == "Protrusion_length_before_pulse_by_condition.pdf"
    assert bl.plain_name("Thesis_Combined_PrePulse_Trace_by_Fate.pdf") == "Protrusion_length_before_pulse_by_fate.pdf"
    assert bl.plain_name("Thesis_MI_Boxplot_EP-pre_100V_1ms_(intact).pdf") == "Max_protrusion_length_per_trap_100V_1ms_intact.pdf"
    assert bl.plain_name("Thesis_MI_Boxplot_ASP.pdf") == "Max_protrusion_length_per_trap_aspiration.pdf"
    assert bl.plain_name("Thesis_Uptake_vs_ProtLength_WT_Uref.pdf") == "Uptake_at_common_time_vs_protrusion_length_WT.pdf"
    assert bl.plain_name("README.txt") == "README.txt" and bl.plain_name("mechanics_results_all_traps.csv") == \
        "mechanics_results_all_traps.csv"


def test_rename_outputs_keeps_both_files_when_two_names_meet(tmp_path):
    d = tmp_path / "1_Aspiration_Mechanics" / "All_treatments"
    d.mkdir(parents=True)
    (d / "Thesis_ASP_Actin_F0_Boxplots.pdf").write_text("a")
    (d / "Thesis_ASP_Actin_F0_Boxplot.pdf").write_text("b")
    (tmp_path / "0_Tables" / "Figure_Data").mkdir(parents=True)
    (tmp_path / "0_Tables" / "Figure_Data" / "Mechanics.csv").write_text("x")
    done = bl.rename_outputs(tmp_path)
    assert sorted(p.name for p in d.iterdir()) == ["Actin_baseline_by_condition.pdf", "Actin_baseline_by_condition_2.pdf"]
    assert len(done) == 2 and (tmp_path / "0_Tables" / "Figure_Data" / "Mechanics.csv").exists()


def test_bulk_results_go_to_one_folder_with_a_folder_per_setup(tmp_path, monkeypatch):
    from mfae.bulk import run as bulk_run
    out = tmp_path / "Output"
    exp = "261119_MDAMB231_LifeAct_Chip1_Experiment2-1100Pa-100V-1ms-frame304"
    (out / "Symmetric_Efield" / exp).mkdir(parents=True)
    (out / "Asymmetric_Efield" / "260114_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-5ms-frame10").mkdir(parents=True)
    made = []

    def fake_run(setup_dir, results_dir, cache_root, controls):
        made.append(results_dir)
        d = results_dir / "_staging" / "2_Before_Pulse" / "All_conditions"
        d.mkdir(parents=True)
        (d / "Thesis_Combined_Protrusion_Dynamics_MI.pdf").write_text("x")
    monkeypatch.setattr(bulk_run, "_run", fake_run)
    monkeypatch.setattr(bulk_run, "_configure_logging", lambda: None)
    assert bulk_run.main(["--output-root", str(out)]) == 0
    rel = sorted(p.relative_to(out).parts[:2] for p in made)
    assert rel == [("Bulk_Analysis_results", "Asymmetric_Efield"), ("Bulk_Analysis_results", "Symmetric_Efield")]
    for r in made:
        assert (r / "1_Mechanics" / "Figures" / "Conditions_compared"
                / "Protrusion_length_before_pulse_by_condition.pdf").exists()
        assert not (r / "_staging").exists()
        assert "Protrusion_length_before_pulse_by_condition.pdf" in (r / "README.txt").read_text()
    # a second run does not treat Bulk_Analysis_results as a setup
    assert [d.name for d in bulk_run.find_setups(out)] == ["Asymmetric_Efield", "Symmetric_Efield"]


def test_figure_data_of_older_runs_still_loads(tmp_path):
    import pandas as pd
    from mfae.bulk import figure_data as fd
    pd.DataFrame({'a': [1]}).to_csv(tmp_path / "Ch3_Data_Mechanics.csv", index=False)
    pd.DataFrame({'b': [2]}).to_csv(tmp_path / "Traces_Protrusion.csv", index=False)
    data = fd.load_all(tmp_path)
    assert list(data['mechanics'].columns) == ['a'] and list(data['protrusion'].columns) == ['b']


def test_the_main_treatment_is_that_of_the_pulsed_cells():
    """Symmetric setup: LifeAct cells are pulsed; figures for 'the' treatment were fixed to WT
    (empty, and named _WT), also when the shared aspiration controls are WT."""
    import pandas as pd
    from mfae.bulk.plots import common
    sym = pd.DataFrame({'Treatment': ['LifeAct'] * 5 + ['WT'] * 8,
                        'Condition_Type': ['EP'] * 5 + ['ASP'] * 8})
    assert common.base_treatment(sym) == 'LifeAct'
    assert common.treatments_with_pulse(sym) == ('LifeAct',)
    asym = pd.DataFrame({'Treatment': ['WT'] * 4 + ['CytD'] * 4, 'Condition_Type': ['EP'] * 6 + ['ASP'] * 2})
    assert common.base_treatment(asym) == 'WT' and common.treatments_with_pulse(asym) == ('WT', 'CytD')
    asp_only = pd.DataFrame({'Treatment': ['CytD', 'WT'], 'Condition_Type': ['ASP', 'ASP']})
    assert common.base_treatment(asp_only) == 'WT'
    assert bl.plain_name("Thesis_LifeAct_MeanUptakeTrace.pdf") == "Uptake_over_time_by_condition_LifeAct.pdf"


@pytest.mark.parametrize("old", _names_in_the_code())
def test_every_output_has_a_category(old):
    assert bl.category_of(old) in bl.CATEGORIES


@pytest.mark.parametrize("name, cat", [
    ("Thesis_ASP_Visco_Parameter_Boxplots.pdf", "mechanics"),
    ("Thesis_MI_Boxplot_EP-pre_100V_1ms_(intact).pdf", "mechanics"),
    ("Cell_body_area_by_condition.pdf", "mechanics"),
    ("Cell_size_and_solidity_summary.tex", "mechanics"),
    ("Viscoelastic_fit_per_cell_before_pulse_WT_100V_1ms.pdf", "mechanics"),
    ("Thesis_Fate_Pie_WT_5ms.pdf", "electroporation"),
    ("Thesis_Uptake_Mean_Trace_BodyProt_WT.pdf", "electroporation"),
    ("Dye_region_onset_t50_WT.pdf", "electroporation"),
    ("Thesis_EP_Actin_Around_Pulse_5ms.pdf", "actin"),
    ("Thesis_ASP_Actin_Baselines.pdf", "actin"),
    ("Thesis_MI_Parameter_Boxplots.pdf", "combined"),
    ("Thesis_Fate_PrePulse_Visco_Boxplots.pdf", "mechanics"),
    ("Thesis_ASP_Actin_vs_E.pdf", "combined"),
    ("Thesis_Uptake_vs_ProtLength_WT_Uref.pdf", "combined"),
    ("spatial_heatmap_EP-pre_50V_1ms_(ruptured)_Body.png", "combined"),
])
def test_categories(name, cat):
    assert bl.category_of(name) == cat


def test_sort_into_categories_splits_tables_and_figures(tmp_path):
    out = bl.build(tmp_path, treatments=["WT", "CytD"], pulses=[(100, "5ms"), (100, "100us")])
    assert out['tables'] == tmp_path / "0_Tables" and "_staging" in out['asp'].parts
    F, S, C, T = "Figures", "Figures/Single_condition", "Figures/Conditions_compared", "Tables"
    files = {
        out['asp_by_treatment']['WT'] / "Thesis_ASP_BestFit_Panel_WT.pdf":
            f"1_Mechanics/{S}/Aspiration_WT/Viscoelastic_fit_per_cell_WT.pdf",
        out['asp_all'] / "Thesis_ASP_Visco_Parameter_Boxplots.pdf":
            f"1_Mechanics/{C}/Viscoelastic_parameters_by_treatment.pdf",
        out['asp_all'] / "Thesis_ASP_Actin_Baselines.pdf": f"3_Actin/{C}/Actin_over_time_aspiration_only.pdf",
        out['pre_by_pulse']['ASP'] / "Thesis_MI_Boxplot_ASP.pdf":
            f"1_Mechanics/{S}/Aspiration_pooled/Max_protrusion_length_per_trap_aspiration.pdf",
        out['at_by_pulse']['5ms'] / "Thesis_Fate_Pie_WT_5ms.pdf": f"2_Electroporation/{S}/100V_5ms/Fate_pie_WT_5ms.pdf",
        # single-condition figures the plot code puts in All_conditions: cohort from the name
        out['whole_all'] / "Thesis_Uptake_BestFit_Panel_WT_5ms.pdf":
            f"2_Electroporation/{S}/100V_5ms/Uptake_fit_per_cell_WT_5ms.pdf",
        out['whole_all'] / "MI_WholeTrace_Fits_Panel_EP-whole_100V_100us_(intact).png":
            f"4_Combined/{S}/100V_100us/Model-free_fit_per_cell_whole_recording_100V_100us_intact.png",
        out['whole_all'] / "Thesis_MI_WholeTrace_Parameter_Boxplots.pdf":
            f"4_Combined/{C}/Model-free_parameters_whole_recording_by_condition.pdf",
        out['at_all'] / "Dye_region_timing_summary.csv": f"2_Electroporation/{T}/Dye_region_timing_summary.csv",
        out['whole_all'] / "Thesis_Uptake_Kinetics_WT_tau_only_intact.tex":
            f"2_Electroporation/{T}/Uptake_kinetics_table_WT_intact.tex",
        out['at_by_pulse']['5ms'] / "Counts.csv": f"4_Combined/{T}/Counts_100V_5ms.csv",
    }
    for f in files:
        f.write_text("x")
    (out['tables'] / "mechanics_results_all_traps.csv").write_text("x")
    bl.rename_outputs(tmp_path)
    moved = bl.sort_into_categories(tmp_path)
    assert sorted(moved.values()) == sorted(files.values())
    assert (out['tables'] / "mechanics_results_all_traps.csv").exists()
    assert not (tmp_path / "_staging").exists()
    readme = bl.write_readme(tmp_path).read_text()
    assert "Conditions_compared" in readme and "Single_condition" in readme
    for name in ("1_Mechanics", "2_Electroporation", "3_Actin", "4_Combined"):
        assert f"{name}/" in readme


def test_pulses_of_one_duration_get_their_own_folder():
    """The plot code shares one staging folder between 50 V and 100 V, 1 ms; a file naming its
    exact pulse goes to that pulse's folder, one that does not keeps the shared folder."""
    known = {'50V_100V_1ms'}
    d = bl.destination(('_staging', '2_Before_Pulse', '50V_100V_1ms',
                        'Max_protrusion_length_per_trap_50V_1ms_intact.pdf'), known)
    assert d == ('1_Mechanics', 'Figures', 'Single_condition', '50V_1ms', d[-1])
    d = bl.destination(('_staging', '3_At_Pulse', '50V_100V_1ms', 'Fate_pie_LifeAct_1ms.pdf'), known)
    assert d[3] == '50V_100V_1ms'
