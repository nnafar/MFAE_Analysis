# -*- coding: utf-8 -*-
"""
Review the tracking movies and tag each trap's cell (run_experiment.py --review).

Plays 1_Protrusion_and_Shape/Movies/Trap_XX_tracking.avi of every trap, one
after another (from just before the analysed cell arrives, looping), with the
trap's dye-uptake kymograph (2_Dye_Uptake/Data/Kymographs) beside it: a white
line on the kymograph follows the movie frame, so dead-on-arrival (dye already
in when the cell arrives) and PI-positive cells can be judged together with the
membrane masks. It writes the tag you press into Run_Info/cell_annotations.csv
(see mfae/files/annotations.py) right away. It needs only the results folder,
not the config or the raw data.

Keys (shown in the window). Tag keys follow the words and combine; each
change is saved at once, Enter moves on:
    R  ruptured (after the pulse)        B  ruptured before the pulse (R0)
    D  dead on arrival (DOA)             R + D -> R_DOA,  B + D -> R0_DOA
    P  PI positive                       L  late: arrived after the pulse
    M / S / I  detection failed (mask / shape / irregular)
    Press a key again to remove that part; C or Delete clears the tag.
    Enter  accept and go to the next trap (no tag yet: tagged OK)
    N or ->  next trap without tagging   Backspace or <-  previous trap
    Space  pause / play     , .  one frame back / forward     [ ]  slower / faster
    K  show / hide the dye kymograph
    Q / Esc  quit (every tag is already saved)
"""

import csv
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from mfae.files import annotations, output_layout

logger = logging.getLogger(__name__)

# Tag keys. Rupture (R after, B before the pulse) and dead-on-arrival (D) combine
# (R_DOA, R0_DOA); the others stand alone and replace whatever was set.
RUPTURE_KEYS = {'r': 'R', 'b': 'R0'}
ALONE_KEYS = {'p': 'PI', 'l': 'after', 'm': 'MASK', 's': 'SHAPE', 'i': 'IRREGULAR'}
HELP = ("Tag: R ruptured  B ruptured before pulse  D dead on arrival (R+D, B+D combine)  P PI+  L late  "
        "M mask  S shape  I irregular  C clear",
        "Enter accept + next (untagged = OK)   N or -> skip   Backspace or <- back   Space pause   "
        ", . frame   [ ] speed   K kymograph   Q quit")
# Special keys as cv2.waitKeyEx reports them. The code depends on how OpenCV
# draws its windows: Windows (win32), Qt (e.g. Anaconda's OpenCV), Linux/GTK
# (which may add modifier bits, handled by masking), macOS. Unknown codes are
# shown in the window, so a new one can be added here.
KEYS_RIGHT = {2555904, 16777236, 65363, 63235}
KEYS_LEFT = {2424832, 16777234, 65361, 63234}
KEYS_DELETE = {3014656, 16777223, 65535, 63272}
KEYS_BACKSPACE = {8, 127, 16777219}


def _is(key: int, codes) -> bool:
    return key in codes or (key & 0xFFFFFF) in codes or (key & 0xFFFF) in codes


def compose(current: str, key: str) -> str:
    """The tag after pressing a tag key on a trap tagged `current` ('' = none)."""
    cur = annotations.normalise_tag(current) or ''
    rupture = {'R': 'R', 'R0': 'R0', 'R_DOA': 'R', 'R0_DOA': 'R0'}.get(cur, '')
    doa = cur in ('DOA', 'R_DOA', 'R0_DOA')
    alone = cur if cur in ALONE_KEYS.values() else ''
    if key in RUPTURE_KEYS:
        rupture = '' if rupture == RUPTURE_KEYS[key] else RUPTURE_KEYS[key]
        alone = ''
    elif key == 'd':
        doa, alone = not doa, ''
    elif key in ALONE_KEYS:
        alone = '' if alone == ALONE_KEYS[key] else ALONE_KEYS[key]
        rupture, doa = '', False
    if alone:
        return alone
    if rupture and doa:
        return rupture + '_DOA'
    return rupture or ('DOA' if doa else '')
WINDOW = "MFAE review"
HELP_HEIGHT = 42
_FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------
# Finding what to review
# --------------------------------------------------------------------------
def find_experiments(output_root: Path, only: Optional[str] = None) -> List[Path]:
    """Analysed experiments (results folders with tracking movies) under output_root, by name."""
    output_root = Path(output_root)
    found = set()
    for movie in output_root.glob(f"**/{output_layout.PROTRUSION_TOP}/{output_layout.MOVIES}/Trap_*_tracking.avi"):
        exp = movie.parent.parent.parent
        if "Bulk_Analysis_results" in exp.parts:
            continue
        if only and only.lower() not in exp.name.lower():
            continue
        found.add(exp)
    return sorted(found)


def trap_movies(results_dir: Path) -> Dict[int, Path]:
    movies = output_layout.complete(output_layout.build(results_dir))['movies']
    out = {}
    for p in sorted(Path(movies).glob("Trap_*_tracking.avi")):
        try:
            out[int(p.name.split("_")[1])] = p
        except (IndexError, ValueError):
            continue
    return out


def _summary_rows(results_dir: Path) -> Dict[int, Dict[str, str]]:
    summary = output_layout.experiment_file(output_layout.build(results_dir), 'trap_summary')
    out: Dict[int, Dict[str, str]] = {}
    if summary.exists():
        with open(summary, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                t = annotations._int(r.get('Trap'))
                if t:
                    out[t] = r
    return out


def has_dye_kymographs(results_dir: Path) -> bool:
    folder = output_layout.complete(output_layout.build(results_dir))['dye_kymo']
    return any(Path(folder).glob("Trap_*_dye_kymograph.csv"))


@dataclass
class DyeKymograph:
    """Dye intensity, rows = frames (as in the movie), columns = position, channel (inside) on the left."""
    matrix: np.ndarray
    position_um: np.ndarray
    time_s: np.ndarray
    pulse_row: Optional[int] = None


def load_dye_kymograph(results_dir: Path, trap: int) -> Optional[DyeKymograph]:
    """Read Trap_XX_dye_kymograph.csv (long format: Time_s, Position_um, Intensity); None if missing."""
    folder = output_layout.complete(output_layout.build(results_dir))['dye_kymo']
    path = Path(folder) / output_layout.trap_file('dye_kymo_csv', trap)
    if not path.exists():
        return None
    try:
        data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig")
        t, x, v = (np.atleast_1d(data[k]) for k in ('Time_s', 'Position_um', 'Intensity'))
    except (ValueError, KeyError, OSError):
        logger.warning(f"Could not read {path}", exc_info=True)
        return None
    if t.size == 0:
        return None
    # rows are written frame by frame in time order, so keep the order of first appearance
    # (two frames may share a time stamp)
    pos = np.unique(x[np.isfinite(x)])
    if pos.size == 0:
        return None
    n_cols = pos.size
    n_rows = t.size // n_cols
    if n_rows * n_cols != t.size:
        return None
    m = v[:n_rows * n_cols].reshape(n_rows, n_cols)
    order = np.argsort(x[:n_cols])              # negative (inside the channel) left, as in the movie
    m = m[:, order]
    times = t[::n_cols][:n_rows]
    pulse = annotations._int(_summary_rows(results_dir).get(trap, {}).get('Pulse_frame'))
    return DyeKymograph(m, x[:n_cols][order], times, pulse - 1 if pulse else None)


def _kymo_colours(m: np.ndarray) -> np.ndarray:
    """
    BGR image of the kymograph in the categories of the kymograph figures: black
    below the lowest level, then one colour per doubling of the intensity
    (levels from this trap's own range), so minimal uptake stays visible.
    """
    finite = m[np.isfinite(m) & (m > 0)]
    vmax = float(np.percentile(finite, 99.5)) if finite.size else 1.0
    try:
        from mfae import utils
        edges = utils.uptake_level_edges(vmax, floor=3.0 * utils.kymograph_noise([m]))
        cmap, _ = utils.uptake_level_cmap(edges)
        lut = (np.asarray(cmap.colors)[:, :3][:, ::-1] * 255).round().astype(np.uint8)
    except Exception:                                    # pragma: no cover
        edges = vmax / 2.0 ** np.arange(7, -1, -1)
        lut = cv2.applyColorMap(np.linspace(0, 255, edges.size + 1).astype(np.uint8).reshape(-1, 1),
                                cv2.COLORMAP_INFERNO).reshape(-1, 3)
    idx = np.searchsorted(edges, np.nan_to_num(m, nan=0.0), side='right')
    return lut[np.clip(idx, 0, len(lut) - 1)]


def kymograph_base(k: DyeKymograph, height: int, width: int) -> np.ndarray:
    """The coloured kymograph scaled to height x width (fixed categories for the whole trap)."""
    m = k.matrix
    img = _kymo_colours(m)
    img[~np.isfinite(m)] = (45, 45, 45)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)
    # entrance (position 0)
    if k.position_um.size > 1 and k.position_um[0] < 0 < k.position_um[-1]:
        x0 = int(round(np.interp(0.0, k.position_um, np.arange(k.position_um.size)) + 0.5)
                 * width / k.position_um.size)
        for y in range(0, height, 8):
            cv2.line(img, (x0, y), (x0, min(y + 4, height - 1)), (60, 200, 255), 1)
    return img


KYMO_TOP, KYMO_BOTTOM = 22, 34


def kymograph_panel(base: Optional[np.ndarray], k: Optional[DyeKymograph], frame_idx: int,
                    n_frames: int, height: int, width: int,
                    first_frame: Optional[int] = None, last_frame: Optional[int] = None) -> np.ndarray:
    """The side panel: title, kymograph with the pulse, the analysed cell's frames and the current frame."""
    panel = np.full((height, width, 3), 25, np.uint8)
    cv2.putText(panel, "Dye uptake kymograph", (8, 16), _FONT, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    if base is None or k is None:
        cv2.putText(panel, "no dye kymograph", (8, height // 2), _FONT, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(panel, "for this trap", (8, height // 2 + 18), _FONT, 0.45, (170, 170, 170), 1,
                    cv2.LINE_AA)
        return panel
    kh = base.shape[0]
    panel[KYMO_TOP:KYMO_TOP + kh, :base.shape[1]] = base
    rows = k.matrix.shape[0]

    def y_of(frame0: int) -> int:                       # 0-based movie frame -> panel y
        row = frame0 if rows == n_frames else frame0 * rows / max(n_frames, 1)
        return KYMO_TOP + int(min(max(row + 0.5, 0), rows) * kh / rows)

    if first_frame and last_frame:                      # analysed cell: bar on the left edge
        cv2.rectangle(panel, (0, y_of(first_frame - 1)), (3, y_of(last_frame) - 1), (120, 220, 120), -1)
    if k.pulse_row is not None and 0 <= k.pulse_row < rows:
        y = y_of(k.pulse_row)
        for x in range(0, width, 10):
            cv2.line(panel, (x, y), (min(x + 6, width - 1), y), (255, 200, 60), 1)
    y = min(y_of(frame_idx), KYMO_TOP + kh - 1)
    cv2.line(panel, (0, y), (width - 1, y), (0, 0, 0), 3)            # dark edge: visible on white too
    cv2.line(panel, (0, y), (width - 1, y), (255, 255, 255), 1)
    cv2.drawMarker(panel, (width - 6, y), (255, 255, 255), cv2.MARKER_TRIANGLE_DOWN, 8, 1)
    row = frame_idx if rows == n_frames else int(frame_idx * rows / max(n_frames, 1))
    row = min(max(row, 0), rows - 1)
    t = f"t={k.time_s[row]:.1f}s" if row < k.time_s.size and np.isfinite(k.time_s[row]) else ""
    yb = KYMO_TOP + kh + 14
    cv2.putText(panel, f"channel  {k.position_um[0]:.0f}", (4, yb), _FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
    right = f"{k.position_um[-1]:.0f} um  out"
    (tw, _), _ = cv2.getTextSize(right, _FONT, 0.38, 1)
    cv2.putText(panel, right, (width - tw - 4, yb), _FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
    x = 4
    for text, color in (("-- pulse", (255, 200, 60)), ("| cell", (120, 220, 120)), (t, (235, 235, 235))):
        cv2.putText(panel, text, (x, yb + 16), _FONT, 0.38, color, 1, cv2.LINE_AA)
        x += cv2.getTextSize(text + "  ", _FONT, 0.38, 1)[0][0]
    return panel


def ensure_table(results_dir: Path) -> None:
    """Results analysed before the table existed: build it from trap_summary.csv (and file-name tags)."""
    if annotations.path_for(results_dir).exists():
        return
    summary = output_layout.experiment_file(output_layout.build(results_dir), 'trap_summary')
    rows = []
    if summary.exists():
        with open(summary, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                r = {k: v for k, v in r.items()}
                for k in ('Rupture_detected', 'Cell_present_at_pulse'):
                    if k in r:
                        r[k] = {'true': True, 'false': False}.get(str(r[k]).strip().lower(), r[k] or None)
                rows.append(r)
    else:
        rows = [{'Trap': t} for t in trap_movies(results_dir)]
    annotations.update_from_summary(results_dir, rows)


# --------------------------------------------------------------------------
# The review state (no window code, so it can be tested)
# --------------------------------------------------------------------------
@dataclass
class Item:
    results_dir: Path
    trap: int
    movie: Path


@dataclass
class Review:
    items: List[Item]
    pos: int = 0
    done: bool = False
    message: str = ""
    message_until: float = 0.0
    saved: List[Tuple[str, int, str]] = field(default_factory=list)

    @property
    def item(self) -> Item:
        return self.items[self.pos]

    def row(self) -> Dict[str, str]:
        return annotations.tags(self.item.results_dir).get(self.item.trap, {})

    def say(self, text: str, seconds: float = 1.5) -> None:
        self.message, self.message_until = text, time.monotonic() + seconds

    def move(self, step: int) -> bool:
        """Go to another trap; returns True when the trap changed. Past the last one: done."""
        new = self.pos + step
        if new >= len(self.items):
            self.done = True
            return False
        if new < 0:
            self.say("This is the first trap.")
            return False
        self.pos = new
        return True

    def tag(self, tag: str, advance: bool = False) -> bool:
        """Save a tag ('' clears) for the current trap; optionally go to the next one."""
        it = self.item
        try:
            annotations.set_tag(it.results_dir, it.trap, tag)
        except PermissionError:
            self.say(f"Could not save: close {annotations.FILE_NAME} (open in Excel?), then press the key again.", 6)
            return False
        self.saved.append((it.results_dir.name, it.trap, tag))
        self.say(f"Saved: Trap {it.trap:02d} = {tag or '(cleared)'}")
        if advance:
            self.move(+1)
        return True

    def handle_key(self, key: int) -> str:
        """
        Apply one key press (as cv2.waitKeyEx reports it). Returns what the
        player has to do: 'next' (load the new trap's movie), 'pause',
        'back1' / 'fwd1' (one frame), 'slower', 'faster', 'kymo' (show/hide
        the dye kymograph), 'quit' or '' (nothing).
        """
        if key < 0:
            return ''
        low = key & 0xFFFF
        k = chr(low).lower() if 0 < low < 128 and not _is(key, KEYS_BACKSPACE | KEYS_DELETE) else ''
        if _is(key, KEYS_RIGHT) or k == 'n':
            moved = self.move(+1)
            return 'quit' if self.done else ('next' if moved else '')
        if _is(key, KEYS_LEFT) or _is(key, KEYS_BACKSPACE):
            return 'next' if self.move(-1) else ''
        if _is(key, KEYS_DELETE):
            self.tag('')
            return ''
        if low == 27 or k == 'q':
            self.done = True
            return 'quit'
        if k in RUPTURE_KEYS or k in ALONE_KEYS or k == 'd':
            self.tag(compose(self.row().get('Tag', ''), k))
            return ''
        if k == 'c':
            self.tag('')
            return ''
        if low in (13, 10):                       # Enter: accept (untagged -> OK) and go on
            if not self.row().get('Tag') or self.row().get('Check'):
                if not self.tag(self.row().get('Tag') or 'OK'):
                    return ''
            moved = self.move(+1)
            return 'quit' if self.done else ('next' if moved else '')
        if k == ' ':
            return 'pause'
        if k == ',':
            return 'back1'
        if k == '.':
            return 'fwd1'
        if k == '[':
            return 'slower'
        if k == ']':
            return 'faster'
        if k == 'k':
            return 'kymo'
        self.say(f"Key code {key} does nothing here. If that was an arrow key, use N / Backspace "
                 "and tell the developers this number.", 5)
        return ''


def build_items(experiments: Sequence[Path], traps: Optional[Sequence[int]] = None) -> List[Item]:
    items = []
    for exp in experiments:
        ensure_table(exp)
        for t, movie in trap_movies(exp).items():
            if traps and t not in traps:
                continue
            items.append(Item(exp, t, movie))
    return items


def first_untagged(items: List[Item]) -> int:
    cache: Dict[Path, Dict[int, Dict[str, str]]] = {}
    for i, it in enumerate(items):
        rows = cache.setdefault(it.results_dir, annotations.tags(it.results_dir))
        r = rows.get(it.trap, {})
        if not r.get('Tag') or r.get('Check'):
            return i
    return 0


# --------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------
def _banner(rv: Review, width: int, paused: bool, speed: float) -> np.ndarray:
    it, r = rv.item, rv.row()
    strip = np.full((70, width, 3), 30, np.uint8)
    cell = (f"cell {r.get('Analysed_cell')}: frames {r.get('First_frame')}-{r.get('Last_frame')}"
            if r.get('First_frame') else "no analysed cell")
    tag = r.get('Tag') or '-'
    line1 = f"{it.results_dir.name[:46]} | Trap {it.trap:02d} ({rv.pos + 1}/{len(rv.items)}) | {cell}"
    cv2.putText(strip, line1, (8, 20), _FONT, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    meaning = annotations.TAGS.get(annotations.normalise_tag(r.get('Tag')) or '', '')
    cv2.putText(strip, f"Tag: {tag}" + (f"  ({meaning})" if meaning else ""), (8, 44), _FONT, 0.55,
                (90, 220, 90) if r.get('Tag') else (170, 170, 170), 2, cv2.LINE_AA)
    info = []
    if r.get('Pipeline_hint'):
        info.append(f"hint: {r['Pipeline_hint']}")
    if r.get('Check'):
        info.append(r['Check'])
    if paused:
        info.append("PAUSED")
    if abs(speed - 1.0) > 1e-6:
        info.append(f"speed x{speed:g}")
    if rv.message and time.monotonic() < rv.message_until:       # a message uses the whole line
        cv2.putText(strip, rv.message[:118], (8, 64), _FONT, 0.45, (120, 220, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(strip, " | ".join(info)[:118], (8, 64), _FONT, 0.45,
                    (80, 200, 255) if r.get('Check') else (200, 200, 200), 1, cv2.LINE_AA)
    return strip


def _help(width: int) -> np.ndarray:
    strip = np.full((HELP_HEIGHT, width, 3), 20, np.uint8)
    for k, line in enumerate(HELP):
        cv2.putText(strip, line, (8, 16 + 18 * k), _FONT, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return strip


def run(experiments: Sequence[Path], traps: Optional[Sequence[int]] = None) -> int:
    """Review the given results folders. Returns 0 when done or quit, 1 when nothing to review."""
    items = build_items(experiments, traps)
    if not items:
        logger.error("No tracking movies to review (1_Protrusion_and_Shape/Movies/Trap_XX_tracking.avi). "
                     "Analyse the experiment first (workflow_settings.save_tracking_movies must be on).")
        return 1
    rv = Review(items, pos=0 if traps else first_untagged(items))
    logger.info(f"Reviewing {len(items)} trap(s) in {len(experiments)} experiment(s); starting at "
                f"{rv.item.results_dir.name} trap {rv.item.trap}. Tags go to Run_Info/{annotations.FILE_NAME}.")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cap, n_frames, fps, frame_i, frame = None, 0, 10.0, 0, None
    paused, speed, load = False, 1.0, True
    kymo, kymo_base, kymo_key, show_kymo = None, None, None, True
    dye_exps = {exp: has_dye_kymographs(exp) for exp in dict.fromkeys(it.results_dir for it in items)}
    try:
        while not rv.done:
            if load:
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(str(rv.item.movie))
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
                frame_i, frame, load, paused = 0, None, False, False
                kymo = (load_dye_kymograph(rv.item.results_dir, rv.item.trap)
                        if dye_exps.get(rv.item.results_dir) else None)
                kymo_base, kymo_key = None, None
                # start just before the analysed cell arrives (frames count from 1)
                first = annotations._int(rv.row().get('First_frame'))
                if first and first > 11:
                    frame_i = min(first - 11, n_frames - 1)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_i)
            if frame is None or not paused:
                ok, img = cap.read()
                if not ok:                                   # end of the movie: loop
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_i = 0
                    ok, img = cap.read()
                if ok:
                    frame, frame_i = img, frame_i + 1
            if frame is None:
                rv.say(f"Could not read {rv.item.movie.name}", 3)
                frame = np.zeros((200, 600, 3), np.uint8)
            view = frame
            if show_kymo and dye_exps.get(rv.item.results_dir):
                fh = frame.shape[0]
                kw = max(220, min(420, fh // 2))
                kh = max(10, fh - KYMO_TOP - KYMO_BOTTOM)
                if kymo is not None and kymo_key != (kh, kw):
                    kymo_base, kymo_key = kymograph_base(kymo, kh, kw), (kh, kw)
                r = rv.row()
                side = kymograph_panel(kymo_base, kymo, max(frame_i - 1, 0), n_frames, fh, kw,
                                       annotations._int(r.get('First_frame')),
                                       annotations._int(r.get('Last_frame')))
                view = np.hstack([frame, np.full((fh, 4, 3), 60, np.uint8), side])
            w = view.shape[1]
            cv2.imshow(WINDOW, np.vstack([_banner(rv, w, paused, speed), view, _help(w)]))
            key = cv2.waitKeyEx(max(1, int(1000 / (fps * speed))))
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break                                    # window closed
            except cv2.error:
                break
            action = rv.handle_key(key)
            if action == 'next':
                load = True
            elif action == 'pause':
                paused = not paused
            elif action in ('back1', 'fwd1'):
                paused = True
                target = max(0, frame_i - 2) if action == 'back1' else frame_i
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(target, n_frames - 1))
                frame_i = min(target, n_frames - 1)
                ok, img = cap.read()
                if ok:
                    frame, frame_i = img, frame_i + 1
            elif action == 'slower':
                speed = max(0.25, speed / 2)
            elif action == 'faster':
                speed = min(8.0, speed * 2)
            elif action == 'kymo':
                show_kymo = not show_kymo
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    n = len(rv.saved)
    logger.info(f"Review finished: {n} tag(s) saved." + ("" if n else " Nothing changed."))
    for exp in dict.fromkeys(it.results_dir for it in items):
        tagged = sum(1 for r in annotations.read(exp) if r.get('Tag'))
        logger.info(f"  {exp.name}: {tagged} trap(s) tagged -> {annotations.path_for(exp)}")
    return 0
