"""
Paper standard for every saved bulk-analysis figure.

Applied when a figure is saved (Figure.savefig is wrapped once, on import of
mfae.bulk.plots), so every figure gets it however it was drawn:

* No plot title. The figure title (suptitle) is removed, and so is the axes
  title of a figure with a single plot; that information belongs in the
  caption. In figures with several panels the panel titles stay, as panel
  labels ("Body", "Protrusion", "100 V, 5 ms", ...), in normal weight.
* Readable on A4. For a plain grid of a few plots (is_simple), the figure is
  assumed to be shrunk to the A4 text width (16 cm: 21 cm minus 2.5 cm
  margins) when placed in a document, and text is enlarged so that, at that
  printed size, tick labels, legends and notes are at least 8 pt and axis
  labels and panel labels at least 9 pt; the figure is then laid out again.
  Larger sizes set by a plot are kept. Figures laid out by hand and check
  sheets (one panel per cell) keep their own layout and font sizes, which
  are set in their plot functions.

Set ENABLED = False to save figures exactly as drawn.
"""
import logging
import warnings

import matplotlib
import matplotlib.figure as mfig
from matplotlib.text import Text

logger = logging.getLogger(__name__)

ENABLED = True
A4_TEXT_WIDTH_IN = 16.0 / 2.54        # 21 cm page - 2 x 2.5 cm margins
MIN_TEXT_PT = 8.0                     # ticks, legends, annotations (printed)
MIN_LABEL_PT = 9.0                    # axis labels, panel labels (printed)
# A very wide figure (e.g. one panel per cell, 20 in wide) is a check sheet,
# not a figure for the page; its text is enlarged at most this much, so it
# does not swamp the panels.
MAX_SCALE = 2.0
# Smallest height of a plot at printed size, in inches (about 3.8 cm).
MIN_AXES_HEIGHT_IN = 1.5


def _plot_axes(fig):
    """The axes holding data (no colour bars, no hidden axes)."""
    return [ax for ax in fig.get_axes()
            if ax.get_visible() and ax.axison
            and ax.get_label() != '<colorbar>'
            and not hasattr(ax, '_colorbar')]


def _rows(axes) -> int:
    """Number of rows of plots (distinct vertical positions)."""
    return max(1, len({round(ax.get_position().y0, 2) for ax in axes}))


def remove_titles(fig) -> None:
    """Drop the figure title, and the axes title of a single-plot figure."""
    if getattr(fig, '_suptitle', None) is not None:
        fig._suptitle.set_text('')
        fig._suptitle.set_visible(False)
    axes = _plot_axes(fig)
    if len(axes) == 1:
        for loc in ('center', 'left', 'right'):
            axes[0].set_title('', loc=loc)
    else:
        for ax in axes:
            for loc in ('center', 'left', 'right'):
                t = ax._left_title if loc == 'left' else (
                    ax._right_title if loc == 'right' else ax.title)
                if t.get_text():
                    t.set_fontweight('normal')


def print_scale(fig) -> float:
    """How much the figure shrinks when placed at the A4 text width (>= 1)."""
    width_in = float(fig.get_size_inches()[0])
    return min(max(1.0, width_in / A4_TEXT_WIDTH_IN), MAX_SCALE)


def enlarge_text(fig) -> None:
    """Make every text at least MIN_TEXT_PT / MIN_LABEL_PT at printed size."""
    scale = print_scale(fig)
    labels = set()
    for ax in fig.get_axes():
        labels.update((ax.xaxis.label, ax.yaxis.label, ax.title,
                       ax._left_title, ax._right_title))
        if hasattr(ax, 'zaxis'):
            labels.add(ax.zaxis.label)
    # Tick labels are rebuilt from the tick settings when drawn, so they
    # are enlarged through the axis, not label by label.
    ticks = set()
    for ax in fig.get_axes():
        axes_list = [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, 'zaxis') else [])
        for axis in axes_list:
            for which in ('major', 'minor'):
                tick_labels = axis.get_ticklabels(minor=(which == 'minor'))
                ticks.update(tick_labels)
                sizes = [t.get_fontsize() for t in tick_labels if t.get_text().strip()]
                size = min(sizes) if sizes else None
                if size is None:
                    try:
                        size = axis._major_tick_kw.get('labelsize') or matplotlib.rcParams['xtick.labelsize']
                        size = float(size)
                    except Exception:
                        continue
                if size < MIN_TEXT_PT * scale:
                    axis.set_tick_params(which=which, labelsize=MIN_TEXT_PT * scale)
    for t in fig.findobj(Text):
        if t in ticks:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        floor = (MIN_LABEL_PT if t in labels else MIN_TEXT_PT) * scale
        if t.get_fontsize() < floor:
            t.set_fontsize(floor)


def wrap_long_labels(fig) -> None:
    """Break an axis label over lines when it is longer than its axis."""
    import textwrap
    w_in, h_in = fig.get_size_inches()
    for ax in _plot_axes(fig):
        pos = ax.get_position()
        for label, length_in in ((ax.xaxis.label, pos.width * w_in),
                                 (ax.yaxis.label, pos.height * h_in)):
            text = label.get_text()
            if not text or '\n' in text or '$' in text.replace('$', '', 0) and text.count('$') % 2:
                continue
            char_in = 0.55 * label.get_fontsize() / 72.0      # rough glyph width
            if len(text) * char_in <= length_in * 1.05:
                continue
            width = max(12, int(length_in / char_in))
            # never break inside $...$ mathtext
            parts, out, inside = text.split(' '), [], False
            for word in parts:
                if out and inside:
                    out[-1] += ' ' + word
                else:
                    out.append(word)
                if word.count('$') % 2:
                    inside = not inside
            lines, line = [], ''
            for word in out:
                if line and len(line) + 1 + len(word.replace('$', '')) > width:
                    lines.append(line)
                    line = word
                else:
                    line = f"{line} {word}" if line else word
            lines.append(line)
            label.set_text('\n'.join(lines))


def _overlaps(boxes) -> bool:
    boxes = sorted(boxes, key=lambda b: b.x0)
    return any(a.overlaps(b) for a, b in zip(boxes, boxes[1:]))


def thin_tick_labels(fig) -> None:
    """
    Drop minor tick labels (e.g. 3x10^1, 4x10^1 on a log axis) where the
    larger text makes them run into each other; the major labels stay.
    """
    from matplotlib.ticker import NullFormatter
    try:
        renderer = fig.canvas.get_renderer()
    except Exception:
        return
    for ax in _plot_axes(fig):
        for axis in (ax.xaxis, ax.yaxis):
            labels = [t for t in axis.get_ticklabels(minor=True)
                      if t.get_visible() and t.get_text().strip()]
            if not labels:
                continue
            majors = [t for t in axis.get_ticklabels()
                      if t.get_visible() and t.get_text().strip()]
            boxes = [t.get_window_extent(renderer) for t in labels + majors]
            if axis is ax.yaxis:              # compare along y for the y axis
                boxes = [type(b).from_extents(b.y0, b.x0, b.y1, b.x1) for b in boxes]
            if _overlaps(boxes):
                axis.set_minor_formatter(NullFormatter())


def _move_figure_legends(fig) -> None:
    """Put each figure legend just outside the plots: below, or above if it was at the top."""
    for leg in fig.legends:
        code = leg._loc if isinstance(leg._loc, int) else 0
        at_top = code in (1, 2, 9)            # upper right / left / center
        bbox = leg.get_bbox_to_anchor()
        try:
            y_anchor = bbox.transformed(fig.transFigure.inverted()).y0
            at_top = at_top or y_anchor > 0.5
        except Exception:
            pass
        if at_top:
            leg.set_bbox_to_anchor((0.5, 1.0), transform=fig.transFigure)
            leg._loc = 8                      # lower center
        else:
            leg.set_bbox_to_anchor((0.5, 0.0), transform=fig.transFigure)
            leg._loc = 9                      # upper center


def align_angled_ticks(fig) -> None:
    """Angled x tick labels end at their tick (right-aligned), not centred on it."""
    for ax in _plot_axes(fig):
        for t in ax.get_xticklabels():
            r = t.get_rotation() % 360
            if 0 < r < 90 and t.get_ha() == 'center':
                t.set_ha('right')
                t.set_rotation_mode('anchor')


def relayout(fig) -> None:
    """Make room for the larger text where the figure leaves it to matplotlib."""
    from matplotlib.layout_engine import ConstrainedLayoutEngine, TightLayoutEngine
    if isinstance(fig.get_layout_engine(), (ConstrainedLayoutEngine, TightLayoutEngine)):
        return                      # this layout runs again at save
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            fig.tight_layout()
            # The larger text can leave the plots too flat to read: make the
            # figure taller until every plot is MIN_AXES_HEIGHT_IN high at
            # printed size (a few rounds, since the text keeps its size).
            for _ in range(3):
                axes = _plot_axes(fig)
                if not axes:
                    break
                w_in, h_in = fig.get_size_inches()
                lowest = min(ax.get_position().height for ax in axes) * h_in
                need = MIN_AXES_HEIGHT_IN * print_scale(fig)
                if lowest >= need * 0.98:
                    break
                fig.set_size_inches(w_in, h_in + (need - lowest) * _rows(axes))
                fig.tight_layout()
        except Exception:
            pass
    # tight_layout ignores figure legends: move them clear of the plots
    # (the figure is saved with bbox_inches='tight', so they are kept).
    if fig.legends:
        _move_figure_legends(fig)


MAX_SIMPLE_AXES = 6


def is_simple(fig) -> bool:
    """
    A plain grid of at most MAX_SIMPLE_AXES plots: every axes is a plot from
    one subplot grid with equal cells, and there is nothing placed by hand
    (figure legends, figure texts, shared axis labels, legend-only panels).
    """
    own = {getattr(fig, a, None) for a in ('_suptitle', '_supxlabel', '_supylabel')}
    if fig.legends or [t for t in fig.texts if t not in own and t.get_text().strip()]:
        return False
    if any(getattr(fig, a, None) is not None and getattr(fig, a).get_text()
           for a in ('_supxlabel', '_supylabel')):
        return False
    axes = fig.get_axes()
    plots = _plot_axes(fig)
    if not plots or len(plots) > MAX_SIMPLE_AXES:
        return False
    for ax in axes:
        if ax in plots:
            continue
        # an empty leftover grid cell is fine; a legend or drawing panel is not
        if ax.get_legend() is not None or ax.lines or ax.collections or ax.patches or ax.texts:
            return False
    grids = set()
    for ax in axes:
        spec = ax.get_subplotspec() if hasattr(ax, 'get_subplotspec') else None
        if spec is None:
            return False                      # placed with add_axes
        gs = spec.get_gridspec()
        if gs.get_width_ratios() and len(set(gs.get_width_ratios())) > 1:
            return False
        if gs.get_height_ratios() and len(set(gs.get_height_ratios())) > 1:
            return False
        grids.add(id(gs))
    return len(grids) == 1


# The y-axis of every plot starts at zero (a little below, so points at
# zero are not cut in half), unless it already does or the data go below zero.
# A log axis cannot reach zero and is left as it is, as are category axes
# (labels instead of numbers), heatmaps and pies.
Y_FROM_ZERO = True
ZERO_MARGIN = 0.03          # fraction of the top of the axis drawn below zero


def _y_is_numeric(ax) -> bool:
    from matplotlib.ticker import FixedFormatter
    if ax.yaxis.get_scale() != 'linear' or ax.yaxis.units is not None:
        return False
    if isinstance(ax.yaxis.get_major_formatter(), FixedFormatter):
        return False                          # labels set by hand: categories
    return True


def start_y_at_zero(fig) -> None:
    from matplotlib.collections import QuadMesh
    for ax in _plot_axes(fig):
        if not (ax.get_visible() and ax.axison) or ax.name != 'rectilinear':
            continue
        if ax.images or any(isinstance(c, QuadMesh) for c in ax.collections):
            continue                          # heatmap
        if ax.get_aspect() == 1.0 or not ax.has_data():
            continue                          # pie / empty
        if not _y_is_numeric(ax):
            continue
        lo, hi = ax.get_ylim()
        if lo <= 0 or hi <= lo:
            continue                          # already at zero, or inverted
        ax.set_ylim(-ZERO_MARGIN * hi, hi)


def apply(fig) -> None:
    """Paper standard for one figure: no title, A4-readable text."""
    if not ENABLED or getattr(fig, '_mfae_paper_done', False):
        return
    try:
        remove_titles(fig)
        align_angled_ticks(fig)
        if Y_FROM_ZERO:
            start_y_at_zero(fig)
        # Text is enlarged and the figure laid out again only where that is
        # safe: a plain grid of a few plots. A figure laid out by hand (side
        # legends, headers, panels of unequal size) or a check sheet with
        # one panel per cell keeps the layout and sizes its function chose;
        # re-laying those out squeezes the panels and runs text together.
        if is_simple(fig):
            enlarge_text(fig)
            wrap_long_labels(fig)
            relayout(fig)
            thin_tick_labels(fig)
    except Exception as e:                  # never lose a figure over styling
        logger.debug(f"Paper style not applied: {e}")
    fig._mfae_paper_done = True


# Matplotlib's own savefig, kept on the Figure class so it survives module
# reloads (Spyder reloads mfae before each run; a module-level copy would then
# capture the previous wrapper and the wrapper would call itself forever).
if not hasattr(mfig.Figure, '_mfae_original_savefig'):
    _orig = mfig.Figure.savefig
    while getattr(_orig, '_mfae_wrapper', False):     # wrapped by an older copy
        _orig = _orig.__wrapped__
    mfig.Figure._mfae_original_savefig = _orig


SKIPPED_EXTRAS: list = []        # figures not written in this run (not core, no --extras)


def _is_skipped_extra(target) -> bool:
    """A figure outside the central questions, in a run without --extras."""
    if not isinstance(target, (str, bytes)) and not hasattr(target, '__fspath__'):
        return False                              # a buffer (e.g. the inline display)
    from pathlib import Path
    from mfae.bulk import layout as bl, parts as bparts
    name = Path(str(target)).name
    if not bparts.SKIP_EXTRAS or Path(name).suffix.lower() not in bl.FIGURE_SUFFIXES:
        return False
    return not bl.is_core(name)


def _savefig(self, *args, **kwargs):
    target = args[0] if args else kwargs.get('fname')
    if target is not None and _is_skipped_extra(target):
        SKIPPED_EXTRAS.append(str(target))
        return None
    apply(self)
    if ENABLED:
        # larger text must not be cut off at the edge of the canvas
        kwargs.setdefault('bbox_inches', 'tight')
    return mfig.Figure._mfae_original_savefig(self, *args, **kwargs)


_savefig._mfae_wrapper = True
_savefig.__wrapped__ = mfig.Figure._mfae_original_savefig


def install() -> None:
    """Apply the paper standard to every figure saved from now on."""
    mfig.Figure.savefig = _savefig
