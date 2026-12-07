"""Setup comparison on matched conditions, and the MDAMV231 typo alias."""
from pathlib import Path

import numpy as np
import pandas as pd

from mfae.bulk import setup_compare as sc, loader


def _cells(setup, volt, dur, n, rupt_every, a_scale, rng):
    rows = []
    for i in range(n):
        rows.append(dict(Setup=setup, Condition_Type='EP', Cell_Type='MDAMB231', Treatment='WT',
                         Pressure_Pa=1100, Voltage_V=volt, Duration_label=dur,
                         Fate_Status='ruptured_post' if i % rupt_every == 0 else 'intact',
                         PrePulse_E_Pa=rng.lognormal(5, .2), PrePulse_Visco_R2_Flag=True,
                         Creep_Rate_Pre_um_s=0.01, Creep_Rate_Post_um_s=0.01 + rng.normal(.02, .005),
                         Uptake_Tip_dFF0_A=a_scale * rng.lognormal(0, .2), Uptake_Tip_dFF0_R2=0.95))
    return rows


def _write(run_dir: Path, rows):
    t = run_dir / "0_Tables"
    t.mkdir(parents=True)
    pd.DataFrame(rows).drop(columns='Setup').to_csv(t / sc.RESULTS_TABLE, index=False)


def test_no_matched_condition_writes_only_the_list(tmp_path):
    rng = np.random.default_rng(0)
    _write(tmp_path / "Sym/261201", _cells('Sym', 100, '5ms', 8, 3, 1, rng))
    _write(tmp_path / "Asym/261201", _cells('Asym', 50, '1ms', 8, 3, 1, rng))
    out = sc.run({'Sym': tmp_path / "Sym/261201", 'Asym': tmp_path / "Asym/261201"}, tmp_path)
    tab = pd.read_csv(out / "Setup_conditions.csv")
    assert not tab['Matched'].any() and len(tab) == 2
    assert not (out / "Setup_comparison.pdf").exists()


def test_matched_condition_is_compared(tmp_path):
    rng = np.random.default_rng(1)
    _write(tmp_path / "Sym/261201", _cells('Sym', 100, '5ms', 20, 2, 1, rng)
           + _cells('Sym', 50, '1ms', 6, 3, 1, rng))
    _write(tmp_path / "Asym/261201", _cells('Asym', 100, '5ms', 20, 10, 3, rng))
    out = sc.run({'Sym': tmp_path / "Sym/261201", 'Asym': tmp_path / "Asym/261201"}, tmp_path)
    tab = pd.read_csv(out / "Setup_conditions.csv")
    assert tab['Matched'].sum() == 1          # 50 V, 1 ms is in one setup only
    st = pd.read_csv(out / "Setup_comparison_stats.csv")
    assert set(st['Condition']) == {'MDAMB231 WT, 100 V, 5ms, 1100 Pa'}
    tip = st[st['Quantity'] == 'Uptake_Tip_dFF0_A'].iloc[0]
    assert tip['p'] < 0.001 and tip['median_Asym'] > tip['median_Sym']
    assert (out / "Setup_comparison.pdf").exists()


def test_latest_full_run_ignores_partial_runs(tmp_path):
    for name in ("261101", "261205", "261206_uptake"):
        (tmp_path / name).mkdir()
    assert sc.latest_full_run(tmp_path).name == "261205"


def test_mdamv231_is_mdamb231():
    def meta(cell):
        return loader.ExperimentMetadata(date='261114', cell_type=cell, treatment='WT', chip='1',
                                         experiment_number='1', pressure=1100, voltage=0,
                                         duration=0.0, duration_label='0ms', pulse_frame=0,
                                         condition_type='ASP', full_path=Path('/x'))
    metas = [meta('MDAMV231'), meta('MDAMB231'), meta('MDAMV231')]
    loader.unify_names(metas)
    assert {m.cell_type for m in metas} == {'MDAMB231'}
    assert all(m.treatment == 'WT' for m in metas)   # one cell type: no prefix
