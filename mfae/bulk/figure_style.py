# -*- coding: utf-8 -*-
"""
House style applied to every bulk figure just before it is saved.

The bulk plot functions were written over time with their own titles and
font sizes; some figures came out with 4-pt text. Instead of editing each
one, mfae/bulk/run.py saves all figures through tidy_figure():

* no figure titles: the suptitle, and the title of a single-panel figure,
  are removed (the file name and README.txt say what the figure shows).
  Panel labels of multi-panel figures (e.g. "Trap 3", a parameter name)
  stay, since they identify the panels.
* readable text: tick labels, axis labels, legends and panel labels are
  raised to a minimum size (larger figures get larger minimums, so text
  keeps its size relative to the figure).
* x tick labels that would overlap (long condition names) are slanted.
"""

import contextlib
import logging
import warnings

import matplotlib.figure as mfig
from matplotlib.layout_engine import ConstrainedLayoutEngine

logger = logging.getLogger(__name__)

MIN_TICK, MIN_LABEL, MIN_PANEL, MIN_LEGEND = 12.0, 13.0, 13.0, 11.0
REFERENCE_WIDTH_IN = 9.0          # figures wider than this get proportionally larger minimums


def _data_axes(fig):
    """The axes that hold a plot (not colourbars, not empty legend-only axes)."""
    out = []
    for ax in fig.axes:
        if not ax.get_visible() or not ax.axison and not ax.has_data():
            continue
        if getattr(ax, '_colorbar', None) is not None or ax.get_label() == '<colorbar>':
            continue
        if not ax.has_data() and not ax.lines and not ax.collections and not ax.patches and not ax.images:
            continue
        out.append(ax)
    return out


def _raise(text_obj, minimum: float) -> bool:
    try:
        if text_obj is not None and text_obj.get_text() and text_obj.get_fontsize() < minimum:
            text_obj.set_fontsize(minimum)
            return True
    except Exception:
        pass
    return False


def _slant_overlapping_xticks(fig, angle: float = 35.0) -> bool:
    """Slant the x tick labels of every axes whose labels overlap each other."""
    try:
        renderer = fig.canvas.get_renderer()
    except Exception:
        return False
    changed = False
    for ax in fig.axes:
        labels = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
        if len(labels) < 2:
            continue
        try:
            boxes = sorted((t.get_window_extent(renderer) for t in labels), key=lambda b: b.x0)
        except Exception:
            continue
        if any(a.x1 > b.x0 + 1 for a, b in zip(boxes, boxes[1:])):
            for t in labels:
                t.set_rotation(angle)
                t.set_horizontalalignment('right')
                t.set_rotation_mode('anchor')
            changed = True
    return changed


def tidy_figure(fig) -> None:
    """Remove titles and enforce minimum font sizes on one figure (in place)."""
    sup = getattr(fig, '_suptitle', None)
    if sup is not None:
        sup.set_text('')
    axes = _data_axes(fig)
    if len(axes) <= 1:
        for ax in fig.axes:
            for loc in ('center', 'left', 'right'):
                ax.set_title('', loc=loc)
    scale = max(1.0, fig.get_size_inches()[0] / REFERENCE_WIDTH_IN) ** 0.5   # gentle: 16 in -> x1.33
    changed = False
    for ax in fig.axes:
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            changed |= _raise(lab, MIN_TICK * scale)
        ax.tick_params(axis='both', which='major', labelsize=max(MIN_TICK * scale, 0))
        changed |= _raise(ax.xaxis.label, MIN_LABEL * scale)
        changed |= _raise(ax.yaxis.label, MIN_LABEL * scale)
        changed |= _raise(ax.xaxis.get_offset_text(), MIN_TICK * scale)
        changed |= _raise(ax.yaxis.get_offset_text(), MIN_TICK * scale)
        for title in (ax.title, getattr(ax, '_left_title', None), getattr(ax, '_right_title', None)):
            changed |= _raise(title, MIN_PANEL * scale)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                changed |= _raise(t, MIN_LEGEND * scale)
            changed |= _raise(leg.get_title(), MIN_LEGEND * scale)
    for leg in getattr(fig, 'legends', []):
        for t in leg.get_texts():
            changed |= _raise(t, MIN_LEGEND * scale)
        changed |= _raise(leg.get_title(), MIN_LEGEND * scale)
    for ax in fig.axes:                       # text inside the plot: pie labels, annotations, n = ...
        for t in ax.texts:
            changed |= _raise(t, MIN_LEGEND * scale)
    changed |= _slant_overlapping_xticks(fig)
    engine = fig.get_layout_engine()
    if changed and not isinstance(engine, ConstrainedLayoutEngine):   # constrained layout adapts itself
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fig.tight_layout()
            except Exception:
                pass


@contextlib.contextmanager
def house_style():
    """Within this block every Figure.savefig (and plt.savefig) tidies the figure first."""
    original = mfig.Figure.savefig

    def savefig(self, *args, **kwargs):
        try:
            tidy_figure(self)
        except Exception as e:                  # never lose a figure over styling
            logger.debug(f"figure style not applied: {e}")
        return original(self, *args, **kwargs)

    mfig.Figure.savefig = savefig
    try:
        yield
    finally:
        mfig.Figure.savefig = original
