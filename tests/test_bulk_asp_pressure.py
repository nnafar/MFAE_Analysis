"""Aspiration-only controls split by aspiration pressure."""
import pandas as pd
import pytest

from mfae.bulk import utils
from mfae.bulk.plots import common as bp
from mfae.bulk.plots import uptake


@pytest.fixture(autouse=True)
def reset_registries():
    saved = (list(utils.ASP_PRESSURES), utils.ASP_SPLIT_BY_PRESSURE,
             list(utils.PULSE_CONDITIONS), list(utils.PULSE_PRESSURES), utils.SPLIT_BY_PRESSURE)
    yield
    utils.ASP_PRESSURES[:] = saved[0]
    utils.ASP_SPLIT_BY_PRESSURE = saved[1]
    utils.PULSE_CONDITIONS[:] = saved[2]
    utils.PULSE_PRESSURES[:] = saved[3]
    utils.SPLIT_BY_PRESSURE = saved[4]


def test_one_pressure_keeps_a_single_control():
    utils.set_pulse_conditions([(50, '1ms', 1900)])
    utils.set_asp_pressures([1900], [1900])
    assert not utils.ASP_SPLIT_BY_PRESSURE
    assert utils.asp_key(1900) == 'ASP'
    assert utils.control_key('50V_1ms') == 'ASP'
    assert bp.format_condition_label(condition_type='ASP', pressure_pa=1900) == 'No pulse'


def test_several_pressures_split_the_controls():
    utils.set_pulse_conditions([(50, '1ms', 1100), (50, '1ms', 1900)])
    utils.set_asp_pressures([1900, 1100], [1100, 1900])
    assert utils.ASP_SPLIT_BY_PRESSURE
    assert utils.ASP_PRESSURES == [1100, 1900]
    assert utils.asp_key(1100) == 'ASP_1100Pa'
    assert utils.is_asp_key('ASP_1100Pa') and not utils.is_asp_key('50V_1ms_1100Pa')
    assert utils.asp_pressure('ASP_1900Pa') == 1900
    assert utils.asp_rank('ASP_1900Pa') == 1
    assert utils.asp_label('ASP_1900Pa') == 'No pulse, 1900 Pa'
    # each pulse is matched with the control at its own pressure
    assert utils.control_key('50V_1ms_1100Pa') == 'ASP_1100Pa'
    assert utils.control_key('50V_1ms_1900Pa') == 'ASP_1900Pa'
    # one marker and one shade per control
    assert utils.protocol_marker('ASP_1100Pa') != utils.protocol_marker('ASP_1900Pa')
    assert utils.get_style_color('WT', 'ASP_1100Pa') != utils.get_style_color('WT', 'ASP_1900Pa')


def test_pulses_at_one_pressure_still_find_their_control():
    # controls at two pressures, pulses only at 1900 Pa: the pulse keys carry
    # no pressure, but the control is the one at 1900 Pa
    utils.set_pulse_conditions([(50, '1ms', 1900)])
    utils.set_asp_pressures([1100, 1900], [1900])
    assert utils.condition_key(50, '1ms', 1900) == '50V_1ms'
    assert utils.control_key('50V_1ms') == 'ASP_1900Pa'


def test_category_labels_and_order():
    utils.set_pulse_conditions([(50, '1ms', 1100), (50, '1ms', 1900)])
    utils.set_asp_pressures([1100, 1900], [1100, 1900])
    df = pd.DataFrame({
        'Condition_Type': ['EP', 'ASP', 'ASP', 'EP', 'ASP'],
        'Treatment': ['WT', 'WT', 'WT', 'WT', 'CytD'],
        'Pressure_Pa': [1900, 1900, 1100, 1100, 1100],
        'Voltage_V': [50, None, None, 50, None],
        'Duration_label': ['1ms', None, None, '1ms', None],
        'Duration_ms': [1, None, None, 1, None],
        'Fate_Status': ['intact', 'intact', 'intact', 'intact', 'intact'],
    })
    df['Category'] = df.apply(bp._prepulse_new_category_label, axis=1, baseline='WT')
    assert df['Category'][1] == 'No pulse, 1900 Pa'
    assert df['Category'][4] == 'No pulse, 1100 Pa (CytD)'
    order = bp._prepulse_category_order(df)
    assert order[:3] == ['No pulse, 1100 Pa', 'No pulse, 1900 Pa', 'No pulse, 1100 Pa (CytD)']
    assert order[3].startswith('50 V, 1 ms, 1100 Pa')


def test_uptake_groups_controls_by_pressure():
    utils.set_pulse_conditions([(50, '1ms', 1100), (50, '1ms', 1900)])
    utils.set_asp_pressures([1100, 1900], [1100, 1900])
    row = pd.Series({'Condition_Type': 'ASP', 'Pressure_Pa': 1900})
    assert uptake._condition_key(row) == 'ASP_1900Pa'
    order = list(uptake.CONDITION_ORDER)
    assert order[:2] == ['ASP_1100Pa', 'ASP_1900Pa']
    assert uptake.CONDITION_LABEL['ASP_1900Pa'] == 'ASP, 1900 Pa'


def test_disk_backed_dict_works_like_a_dict(tmp_path):
    from mfae.bulk.run import DiskBackedDict
    d = DiskBackedDict(tmp_path / 'cache')
    d.update({('A', 1): [1, 2], ('B', 2): [3]})
    assert sorted(map(len, d.values())) == [1, 2]
    assert len(d) == 2 and ('A', 1) in d and d.get(('C', 3)) is None
    assert sorted(d) == [('A', 1), ('B', 2)]


def test_flag_mask_treats_missing_as_false():
    s = pd.Series([True, None, False, 'True', float('nan')], dtype=object)
    assert utils.flag_mask(s).tolist() == [True, False, False, True, False]
