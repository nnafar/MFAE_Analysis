# -*- coding: utf-8 -*-
"""
Simulated electric field per trap (pocket), read from config/efield_per_trap.csv.

The file has one row per trap (Trap_ID 1-18) and one column per simulated
series (V/cm); the column header is the legend text. Lines starting with '#'
are notes. Series whose header starts with an entry of SHOWN_SERIES are the
ones drawn on the uptake-per-trap figure.
"""
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from mfae.paths import CONFIG_DIR

EFIELD_FILE = CONFIG_DIR / "efield_per_trap.csv"
SHOWN_SERIES = ("All pockets filled",)


def load_efield(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Field per trap: index Trap_ID, one numeric column per series. Empty when missing."""
    path = Path(path) if path is not None else EFIELD_FILE
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path, comment='#')
    if 'Trap_ID' not in df.columns:
        return pd.DataFrame()
    df['Trap_ID'] = pd.to_numeric(df['Trap_ID'], errors='coerce')
    df = df.dropna(subset=['Trap_ID']).astype({'Trap_ID': int}).set_index('Trap_ID')
    return df.apply(pd.to_numeric, errors='coerce')


def shown_series(df: pd.DataFrame) -> list:
    """Columns of `df` to draw (header starts with an entry of SHOWN_SERIES)."""
    return [c for c in df.columns if str(c).startswith(SHOWN_SERIES)]
