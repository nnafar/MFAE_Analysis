"""Running only some parts of the bulk analysis (--parts)."""
import pytest

from mfae.bulk import parts


@pytest.fixture(autouse=True)
def all_parts_afterwards():
    yield
    parts.select(None)


def test_part_names_any_spelling_and_order():
    assert parts.parse(None) == list(parts.PARTS)
    assert parts.parse(["Actin", "pre-pulse"]) == ["prepulse", "actin"]
    assert parts.parse(["uptake,whole-trace"]) == ["wholetrace", "uptake"]
    assert parts.parse(["all"]) == list(parts.PARTS)
    with pytest.raises(ValueError, match="Unknown part"):
        parts.parse(["stiffness"])


def test_select_switches_parts_on_and_off():
    parts.select(["uptake"])
    assert parts.enabled("uptake") and not parts.enabled("actin")
    assert not parts.all_selected()
    parts.select(None)
    assert parts.all_selected()


def test_partial_run_gets_its_own_folder_and_only_its_figures(tmp_path, monkeypatch):
    from mfae.bulk import run as bulk_run
    out = tmp_path / "Output"
    exp = "261119_MDAMB231_WT_Chip1_Experiment2-1100Pa-100V-1ms-frame304"
    (out / "Symmetric_Efield" / exp).mkdir(parents=True)
    seen = []

    def fake_run(setup_dir, results_dir, cache_root, controls):
        seen.append((results_dir.name, parts.selected()))
    monkeypatch.setattr(bulk_run, "_run", fake_run)
    monkeypatch.setattr(bulk_run, "_configure_logging", lambda: None)

    assert bulk_run.main(["--output-root", str(out)]) == 0
    full = seen[-1][0]
    assert len(full) == 6 and seen[-1][1] == list(parts.PARTS)
    assert bulk_run.main(["--output-root", str(out), "--parts", "actin", "Uptake"]) == 0
    assert seen[-1] == (f"{full}_uptake_actin", ["uptake", "actin"])
    # the full run of the day is still there
    setup_dir = out / "Bulk_Analysis_results" / "Symmetric_Efield"
    assert sorted(p.name for p in setup_dir.iterdir()) == [full, f"{full}_uptake_actin"]
    assert bulk_run.main(["--output-root", str(out), "--parts", "nonsense"]) == 1


def test_runner_makes_only_the_selected_parts(tmp_path, monkeypatch):
    from mfae.bulk.plots import figures as tp
    called = []
    for name in ("plot_thesis_mean_uptake_trace_wt", "plot_thesis_actin_prepulse_vs_postpulse_paired",
                 "plot_thesis_actin_around_pulse_trace", "plot_thesis_protrusion_around_pulse",
                 "register_by_fate_actin_plots"):
        monkeypatch.setattr(tp, name, lambda *a, _n=name, **k: called.append(_n))
    parts.select(["uptake"])
    tp.run_thesis_claim2_uptake_actin_plots({}, None, tmp_path)
    assert called == ["plot_thesis_mean_uptake_trace_wt"]
    called.clear()
    parts.select(["actin"])
    tp.run_thesis_claim2_uptake_actin_plots({}, None, tmp_path)
    assert "plot_thesis_mean_uptake_trace_wt" not in called and len(called) == 3
