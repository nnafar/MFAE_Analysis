"""
Parts of the bulk analysis that can be run on their own
(``python run_bulk_analysis.py --parts uptake actin``).

Loading the experiments and fitting every cell always runs, so the tables
(mechanics_results_all_traps.csv, attrition, Figure_Data) are complete and
figures that use fit results from another part still have them. The parts
choose which figures and figure tables are made.
"""
from typing import Dict, Iterable, List, Optional, Set

# name -> what it makes (shown by --help and in the README)
PARTS: Dict[str, str] = {
    "aspiration": "aspiration-only mechanics: viscoelastic fits per cell and their SuperPlots, "
                  "protrusion length, trap-position and cell-size controls",
    "prepulse":   "mechanics before the pulse: viscoelastic fits per cell, SuperPlots, "
                  "protrusion length by fate",
    "wholetrace": "mechanics over the whole recording: model-free fits (linear, power law), "
                  "protrusion length by fate and around the pulse",
    "fate":       "fate (intact / ruptured) per pulse and per trap",
    "uptake":     "dye uptake: mean traces over the common window, uptake at the common time per "
                  "condition and per trap (vs E field), uptake vs mechanics, dye timing per region",
    "actin":      "actin: baseline, over time, around the pulse, before vs after, actin vs mechanics",
    "shape":      "cell size and solidity",
}

# other spellings people type
_ALIASES: Dict[str, str] = {
    "asp": "aspiration", "aspiration-only": "aspiration",
    "pre-pulse": "prepulse", "pre_pulse": "prepulse", "pre": "prepulse",
    "whole-trace": "wholetrace", "whole_trace": "wholetrace", "whole": "wholetrace",
    "model-free": "wholetrace", "mi": "wholetrace",
    "rupture": "fate", "fates": "fate",
    "dye": "uptake",
    "size": "shape", "solidity": "shape",
}

_selected: Set[str] = set(PARTS)

# Figures outside the central questions (layout.CORE_FIGURES) are left out of a
# bulk run unless --extras is given; the tables are always written. Only a
# bulk run turns this on (run_setup), so other figures (single experiments,
# tests, interactive use) are never affected.
SKIP_EXTRAS = False


def set_skip_extras(on: bool) -> None:
    global SKIP_EXTRAS
    SKIP_EXTRAS = bool(on)


def parse(names: Optional[Iterable[str]]) -> List[str]:
    """
    Part names from the command line ("uptake actin", "uptake,actin",
    "Pre-pulse", ...), in PARTS order. None or empty = every part.
    Raises ValueError for a name that is not a part.
    """
    if not names:
        return list(PARTS)
    found, unknown = set(), []
    for item in names:
        for name in str(item).replace(",", " ").split():
            key = name.strip().lower()
            key = _ALIASES.get(key, key)
            if key == "all":
                found |= set(PARTS)
            elif key in PARTS:
                found.add(key)
            else:
                unknown.append(name)
    if unknown:
        raise ValueError(f"Unknown part(s): {', '.join(unknown)}. "
                         f"Parts: {', '.join(PARTS)} (or all).")
    return [p for p in PARTS if p in found]


def select(names: Optional[Iterable[str]]) -> List[str]:
    """Run only these parts (None = all); returns them in PARTS order."""
    chosen = parse(names)
    _selected.clear()
    _selected.update(chosen)
    return chosen


def enabled(part: str) -> bool:
    """True when `part` is to be made in this run."""
    assert part in PARTS, part
    return part in _selected


def all_selected() -> bool:
    return _selected == set(PARTS)


def selected() -> List[str]:
    return [p for p in PARTS if p in _selected]
