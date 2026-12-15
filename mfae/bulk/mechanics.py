# -*- coding: utf-8 -*-
"""
Mechanics fitting module for bulk MFAE analysis.
"""

import math
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

from mfae.bulk import loader as bfh
from mfae.bulk import utils

logger = logging.getLogger(__name__)

CHANNEL_WIDTH_UM  = 6.7   
CHANNEL_HEIGHT_UM = 5.0   
HALFSPACE_C       = 1.0   

EP_BEHAVIOR_SLOPE_THRESHOLD: float = 0.02

# Creep rate before vs after the pulse (question 3). A straight line is fitted
# to the protrusion length in two windows of equal length: one ending at the
# pulse and one starting CREEP_SKIP_S after it, so the jump at the pulse is
# left out. The window is CREEP_WINDOW_MAX_S long, or shorter when the
# recording does not allow it on both sides, but never under CREEP_WINDOW_MIN_S.
# Aspirated cells get the same windows around their nominal pulse frame, as a
# control for the creep slowing down with time on its own.
CREEP_WINDOW_MAX_S: float = 60.0
# Dye regions fitted in dF/F0 (columns <Region>_dF_F0 of each trap's dye CSV).
REGION_FIT_COLUMNS = ('Tip', 'Prot', 'Pole', 'Body')
CREEP_WINDOW_MIN_S: float = 5.0
CREEP_SKIP_S: float = 2.0
# A creep rate enters the creep figure only if the straight line describes
# both windows (before and after the pulse). Per window:
#   - at least CREEP_MIN_COVERAGE of the window's frames have a length;
#   - no frame-to-frame jump above CREEP_MAX_JUMP_UM (segmentation errors;
#     real creep moves well under 1 um per frame);
#   - R² >= CREEP_R2_FLOOR, or residual RMSE <= CREEP_MAX_RMSE_UM. R² alone
#     would reject every cell that barely creeps: on a flat window the line
#     has no trend to explain, so R² is near 0 even when the line goes
#     through the data. The RMSE (scatter around the line, um) accepts those.
CREEP_R2_FLOOR: float = 0.85
CREEP_MAX_RMSE_UM: float = 0.5
CREEP_MAX_JUMP_UM: float = 2.0
CREEP_MIN_COVERAGE: float = 0.80
# Power law L = a t^b + c over the whole recording: used (figure, uptake
# correlations) only where the fit has R² >= POWER_LAW_R2_FLOOR.
POWER_LAW_R2_FLOOR: float = 0.80
BOUND_PROXIMITY_FRAC: float = 0.02
IDENTIFIABILITY_NOISE_UM: float = 0.3    
IDENTIFIABILITY_LATE_FRAC: float = 0.33  
IDENTIFIABILITY_FLOW_SNR: float = 1.5    
IDENTIFIABILITY_PLATEAU_RATIO: float = 0.5  

# Fixed seed for the multi-start optimiser used by fit_viscoelastic. Any
# integer works; the point is that it never changes, so two runs on the same
# data produce the same fits. See _multi_start_fit for why this matters.
MULTISTART_SEED: int = 20250807

# Viscoelastic models. Kelvin-Voigt (no flow) is not used. Burgers (Maxwell
# + Kelvin-Voigt in series) is the primary model; its Maxwell spring gives an
# instantaneous elastic step, L(0) = r_eff*dP/(C*E1) > 0. Where the trace
# starts from zero (L(0) = 0: no step) that spring is not identifiable (E1
# runs to its bound), and the cell is fitted with Jeffreys (spring || dashpot,
# in series with a flow dashpot), which has L(0) = 0. The model is chosen by
# this rule, not by AICc. L(0) is the first length of the fitted trace (the
# cell's entry); it counts as 0 when it is at most VISCO_L0_ZERO_UM.
VISCO_MODELS: Tuple[str, ...] = ('Jeffreys', 'Burgers')
VISCO_L0_ZERO_UM: float = 1.0          # ~1.6 px at 0.63 um/px


# Flow dashpot of each model (the steady-flow term), by fit parameter name.
FLOW_PARAM: Dict[str, str] = {'Jeffreys': 'eta2', 'Burgers': 'eta1'}


def visco_model_for(l0_um: float) -> str:
    """'Jeffreys' when the trace starts from zero (L(0) <= VISCO_L0_ZERO_UM), else 'Burgers'."""
    return 'Jeffreys' if (np.isfinite(l0_um) and l0_um <= VISCO_L0_ZERO_UM) else 'Burgers'

def creep_fit(t_aligned, length) -> dict:
    """Creep-rate fit with everything needed to draw it.

    Returns {} when the recording is too short on either side, else
    window (s), pre_window / post_window ((start, end), s from the pulse)
    and pre_fit / post_fit (slope um/s, intercept um at t = 0).
    """
    t = np.asarray(t_aligned, dtype=float)
    y = np.asarray(length, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y) & (y > 0)
    t, y = t[ok], y[ok]
    if t.size < 10:
        return {}
    pre_avail = -t.min() if t.min() < 0 else 0.0
    post_avail = t.max() - CREEP_SKIP_S
    win = min(CREEP_WINDOW_MAX_S, pre_avail, post_avail)
    if win < CREEP_WINDOW_MIN_S:
        return {}
    pre = (t >= -win) & (t < 0)
    post = (t >= CREEP_SKIP_S) & (t <= CREEP_SKIP_S + win)
    if pre.sum() < 5 or post.sum() < 5:
        return {}
    return {
        'window': float(win),
        'pre_window': (-float(win), 0.0),
        'post_window': (CREEP_SKIP_S, CREEP_SKIP_S + float(win)),
        'pre_fit': tuple(float(v) for v in np.polyfit(t[pre], y[pre], 1)),
        'post_fit': tuple(float(v) for v in np.polyfit(t[post], y[post], 1)),
    }


def creep_fits(t_aligned, length) -> dict:
    """Straight-line fits of the protrusion length in equal windows before and after the pulse.

    t_aligned is time relative to the pulse (s). Returns slope and intercept
    of both windows ('pre', 'post': (slope, intercept)) and the window
    length 'window' (s), or an empty dict when the recording is too short
    on either side.
    """
    t = np.asarray(t_aligned, dtype=float)
    y = np.asarray(length, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y) & (y > 0)
    t, y = t[ok], y[ok]
    if t.size < 10:
        return {}
    pre_avail = -t.min() if t.min() < 0 else 0.0
    post_avail = t.max() - CREEP_SKIP_S
    win = min(CREEP_WINDOW_MAX_S, pre_avail, post_avail)
    if win < CREEP_WINDOW_MIN_S:
        return {}
    pre = (t >= -win) & (t < 0)
    post = (t >= CREEP_SKIP_S) & (t <= CREEP_SKIP_S + win)
    if pre.sum() < 5 or post.sum() < 5:
        return {}
    fit_pre = np.polyfit(t[pre], y[pre], 1)
    fit_post = np.polyfit(t[post], y[post], 1)
    dt = float(np.median(np.diff(np.sort(t)))) if t.size > 1 else np.nan
    q_pre = creep_line_quality(t[pre], y[pre], fit_pre, win, dt)
    q_post = creep_line_quality(t[post], y[post], fit_post, win, dt)
    return {'pre': tuple(fit_pre),
            'post': tuple(fit_post),
            'pre_r2': q_pre['r2'],
            'post_r2': q_post['r2'],
            'pre_q': q_pre,
            'post_q': q_post,
            'window': float(win)}


def creep_line_quality(t, y, fit, window_s: float, dt: float) -> dict:
    """How well a straight line describes one creep window (see CREEP_* above).

    Returns r2, rmse (um), max_jump (um, largest change between consecutive
    frames), coverage (frames with a length / frames in the window), ok and
    reason ('' when ok, else what failed)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    pred = np.polyval(fit, t)
    r2 = _r_squared(y, pred)
    rmse = float(np.sqrt(np.mean((y - pred) ** 2))) if y.size else np.nan
    order = np.argsort(t)
    jump = float(np.max(np.abs(np.diff(y[order])))) if y.size > 1 else 0.0
    expected = window_s / dt + 1 if np.isfinite(dt) and dt > 0 else y.size
    coverage = float(min(1.0, y.size / expected)) if expected > 0 else 0.0
    reasons = []
    if coverage < CREEP_MIN_COVERAGE:
        reasons.append('gaps')
    if jump > CREEP_MAX_JUMP_UM:
        reasons.append('jump')
    if not (r2 >= CREEP_R2_FLOOR or rmse <= CREEP_MAX_RMSE_UM):
        reasons.append('scatter')
    return {'r2': float(r2), 'rmse': rmse, 'max_jump': jump, 'coverage': coverage,
            'ok': not reasons, 'reason': ', '.join(reasons)}


def creep_rates(t_aligned, length) -> dict:
    """Linear creep rate (um/s) in equal windows before and after the pulse (see creep_fits).

    Returns Creep_Rate_Pre_um_s, Creep_Rate_Post_um_s, Creep_Window_s, the
    quality of both line fits (Creep_R2_*, Creep_RMSE_*_um, Creep_MaxJump_*_um,
    Creep_Coverage_*) and Creep_Fit_OK (both windows pass creep_line_quality;
    Creep_Fit_Reason says what failed), or an empty dict when the recording
    is too short on either side.
    """
    f = creep_fits(t_aligned, length)
    if not f:
        return {}
    out = {'Creep_Rate_Pre_um_s': float(f['pre'][0]),
           'Creep_Rate_Post_um_s': float(f['post'][0]),
           'Creep_Window_s': f['window']}
    for side, key in (('Pre', 'pre_q'), ('Post', 'post_q')):
        q = f[key]
        out[f'Creep_R2_{side}'] = q['r2']
        out[f'Creep_RMSE_{side}_um'] = q['rmse']
        out[f'Creep_MaxJump_{side}_um'] = q['max_jump']
        out[f'Creep_Coverage_{side}'] = q['coverage']
    out['Creep_Fit_OK'] = bool(f['pre_q']['ok'] and f['post_q']['ok'])
    out['Creep_Fit_Reason'] = '; '.join(f"{side}: {f[k]['reason']}" for side, k in
                                        (('before', 'pre_q'), ('after', 'post_q'))
                                        if f[k]['reason'])
    return out


def _fstar(width: float, height: float) -> float:
    dim_min = min(width, height)
    dim_max = max(width, height)
    x = dim_min / dim_max          
    sum_term = sum(
        math.tanh(math.pi * n * x / 2) / n**5
        for n in range(1, 22, 2)
    )
    return 1.0 / ((1 + 1.0 / x)**2 * (1 - (192 / (math.pi**5 * x)) * sum_term))

def compute_reff(width: float = CHANNEL_WIDTH_UM,
                 height: float = CHANNEL_HEIGHT_UM) -> float:
    fs  = _fstar(width, height)
    h_s = min(width, height)
    w_l = max(width, height)
    numerator   = (2.0 / (3.0 * math.pi)) * w_l * (h_s ** 3)
    denominator = (1 + h_s / w_l) ** 2 * fs
    return (numerator / denominator) ** 0.25

DEFAULT_R_EFF: float = compute_reff()

def _kelvin_voigt(t, r_eff, dp, C, E, eta):
    tau = (3 * math.pi * eta) / (C * E)
    return (r_eff * dp) / (C * E) * (1 - np.exp(-t / tau))

def _jeffreys(t, r_eff, dp, C, E, eta1, eta2):
    tau     = (3 * math.pi * eta1) / (C * E)
    elastic = (r_eff * dp) / (C * E) * (1 - np.exp(-t / tau))
    viscous = (r_eff * dp) / (3 * math.pi * eta2) * t
    return elastic + viscous

def _burgers(t, r_eff, dp, C, E1, eta1, E2, eta2):
    maxwell = (r_eff * dp / C) * (1 / E1 + t / (3 * math.pi * eta1))
    tau_kv  = (3 * math.pi * eta2) / (C * E2)
    kv      = (r_eff * dp / (C * E2)) * (1 - np.exp(-t / tau_kv))
    return maxwell + kv

def _linear(t, m, b):
    return m * t + b

def _power_law(t, a, b, c):
    # Added c to the model as requested
    return a * (t) ** b + c

def _exp_uptake(t, A, tau):
    return A * (1 - np.exp(-t / tau))

def _biexp_uptake(t, A1, tau1, A2, tau2):
    """
    Sum of two saturating exponentials, each rising toward its own
    asymptote.  Total plateau = A1 + A2.

    We do NOT enforce tau1 < tau2 through the bounds — curve_fit does
    not support ordered-parameter constraints cleanly.  Instead the
    caller sorts (A, tau) pairs so that tau1 refers to the fast phase
    and tau2 to the slow phase.  Downstream identifiability guard
    lives in the caller as well.
    """
    return A1 * (1 - np.exp(-t / tau1)) + A2 * (1 - np.exp(-t / tau2))

def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

def _durbin_watson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    residuals = y_true - y_pred
    if len(residuals) < 2:
        return np.nan
    diff = np.diff(residuals)
    ss_res = float(np.sum(residuals ** 2))
    if ss_res < 1e-15:
        return np.nan
    return float(np.sum(diff ** 2) / ss_res)

def _aicc(y_true: np.ndarray, y_pred: np.ndarray, n_params: int) -> float:
    n = len(y_true)
    if n == 0: return np.inf
    rss = max(float(np.sum((y_true - y_pred) ** 2)), 1e-12)
    
    dw = _durbin_watson(y_true, y_pred)
    rho = 0.0 if np.isnan(dw) else 1.0 - (dw / 2.0)
    
    n_eff = n * ((1.0 - rho) / (1.0 + rho)) if rho != -1.0 else float(n)
    n_eff = max(float(n_params + 2), min(float(n), n_eff))
    
    penalty = (2.0 * n_params * (n_params + 1)) / (n_eff - n_params - 1)
    return n * math.log(rss / n) + 2.0 * n_params + penalty

def _clean_trace(time: np.ndarray, length: np.ndarray,
                 window: int = 11, n_sigma: float = 2.5,
                 noise_floor_um: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    if window % 2 == 0:
        window += 1

    mask = np.isfinite(time) & np.isfinite(length) & (length > 0)
    t, l = time[mask], length[mask]

    if len(t) < window:
        return t, l

    rolling_med = median_filter(l, size=window, mode='nearest')
    dev         = np.abs(l - rolling_med)
    local_mad   = median_filter(dev, size=window, mode='nearest')
    local_std   = np.maximum(local_mad * 1.4826, noise_floor_um)

    inliers = dev <= n_sigma * local_std
    return t[inliers], l[inliers]

def _estimate_params(t: np.ndarray, l: np.ndarray,
                     r_eff: float, dp: float,
                     C: float) -> Tuple[float, float, float]:
    max_l = max(float(np.max(l)), 1e-9)
    E_guess = (r_eff * dp) / (C * max_l)

    n_late = max(5, len(t) // 3)
    late_t, late_l = t[-n_late:], l[-n_late:]
    if len(late_t) > 2 and np.ptp(late_t) > 0:
        slope      = np.polyfit(late_t, late_l, 1)[0]
        eta2_guess = (r_eff * dp) / (3 * math.pi * slope) if slope > 0.01 else 15000.0
    else:
        eta2_guess = 15000.0

    target     = 0.63 * max_l
    idx        = int(np.argmin(np.abs(l - target)))
    t_63       = float(t[idx])
    eta1_guess = t_63 * C * E_guess / (3 * math.pi) if t_63 > 0 else 5000.0

    E_guess    = float(np.clip(E_guess,    1.0,   100_000.0))
    eta1_guess = float(np.clip(eta1_guess, 1.0,   500_000.0))
    eta2_guess = float(np.clip(eta2_guess, 500.0, 1_000_000.0))

    if eta2_guess < eta1_guess:
        eta2_guess = eta1_guess * 2.0

    return E_guess, eta1_guess, eta2_guess

def _multi_start_fit(func, t: np.ndarray, l: np.ndarray,
                     bounds: Tuple, p0, n_starts: int = 24,
                     seed: int = MULTISTART_SEED):
    """
    Multi-start curve fitting with a reproducible set of starting guesses.

    `curve_fit` is a local optimiser: it walks downhill from wherever you
    start it and stops at the first minimum it reaches. When the error
    surface has more than one minimum, the answer depends on the starting
    point. Trying many starts and keeping the best result is the standard
    way round this.

    Two properties matter for reproducibility:

    1. The guesses come from a private generator created inside this
       function with a fixed seed, rather than from numpy's global random
       state. Nothing else in the program can advance it, so the same cell
       receives the same guesses on every run.
    2. The heuristic guess `p0` is tried first, so the physically motivated
       starting point is always among the candidates.

    Parameters
    ----------
    func : callable
        Model function, called as func(t, *params).
    t, l : np.ndarray
        Time and protrusion length of the trace being fitted.
    bounds : tuple
        (lower, upper) sequences passed straight through to curve_fit.
    p0 : sequence
        Heuristic starting guess, tried first.
    n_starts : int
        Number of random starts in addition to p0. Raise this if the
        seed-sweep audit shows cells changing their selected model.
    seed : int
        Seed for the private random generator.

    Returns
    -------
    (best_params, best_r2), or (None, -inf) if every start failed.
    """
    best_r2, best_p = -np.inf, None
    lower = np.array(bounds[0], dtype=float)
    upper = np.array(bounds[1], dtype=float)
    safe_lo = np.clip(lower, 1e-9, 1e6)
    safe_hi = np.clip(upper, 1e-9, 1e6)
    use_log = bool(np.all(lower > 0))

    # default_rng builds a generator that belongs to this call alone. Seeding
    # it here means the sequence of guesses is identical every run, whatever
    # else ran beforehand.
    rng = np.random.default_rng(seed)

    # Build the whole candidate list up front, heuristic guess first.
    starting_guesses = [np.asarray(p0, dtype=float)]
    for _ in range(n_starts):
        if use_log:
            # Log-uniform sampling gives each decade equal weight, which
            # suits parameters spanning several orders of magnitude such as
            # eta1 over [1, 500000] Pa s.
            starting_guesses.append(
                np.exp(rng.uniform(np.log(safe_lo), np.log(safe_hi)))
            )
        else:
            # Plain uniform sampling, needed when a bound reaches zero or
            # below and the logarithm is undefined.
            starting_guesses.append(rng.uniform(safe_lo, safe_hi))

    for guess in starting_guesses:
        try:
            popt, _ = curve_fit(func, t, l, p0=guess,
                                bounds=bounds, maxfev=10_000)
            r2 = _r_squared(l, func(t, *popt))
            if r2 > best_r2:
                best_r2, best_p = r2, popt
        except Exception:
            # A start that lands somewhere curve_fit cannot recover from is
            # expected and harmless; move on to the next one.
            continue

    if best_p is None:
        try:
            popt, _ = curve_fit(func, t, l, p0=p0,
                                bounds=bounds, maxfev=50_000)
            best_p  = popt
            best_r2 = _r_squared(l, func(t, *popt))
        except Exception:
            pass

    return best_p, best_r2

def _is_bound_hitting(popt, lower, upper,
                      frac: float = BOUND_PROXIMITY_FRAC) -> List[int]:
    popt  = np.asarray(popt,  dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    pinned: List[int] = []
    for i, (p, lo, hi) in enumerate(zip(popt, lower, upper)):
        if not np.isfinite(p):
            pinned.append(i)
            continue
        if lo > 0 and hi > 0:
            log_range = math.log(hi) - math.log(lo)
            near_lo = (math.log(p) - math.log(lo)) < frac * log_range
            near_hi = (math.log(hi) - math.log(p)) < frac * log_range
        else:
            lin_range = hi - lo
            near_lo = (p - lo) < frac * lin_range
            near_hi = (hi - p) < frac * lin_range
        if near_lo or near_hi:
            pinned.append(i)
    return pinned

def _check_identifiability(t: np.ndarray, l: np.ndarray,
                           late_frac: float = IDENTIFIABILITY_LATE_FRAC,
                           noise_um: float = IDENTIFIABILITY_NOISE_UM,
                           snr: float = IDENTIFIABILITY_FLOW_SNR,
                           plateau_ratio: float = IDENTIFIABILITY_PLATEAU_RATIO
                           ) -> Dict[str, bool]:
    n = len(t)
    if n < 5:
        return {'flow_ok': False, 'plateau_ok': False}

    duration = float(t[-1] - t[0])
    if duration <= 0:
        return {'flow_ok': False, 'plateau_ok': False}

    n_side = max(5, int(round(late_frac * n)))

    t_late, l_late = t[-n_side:], l[-n_side:]
    try:
        late_slope = float(np.polyfit(t_late, l_late, 1)[0])
    except Exception:
        late_slope = 0.0

    t_early, l_early = t[:n_side], l[:n_side]
    try:
        early_slope = float(np.polyfit(t_early, l_early, 1)[0])
    except Exception:
        early_slope = 0.0

    flow_ok = abs(late_slope) * duration > snr * noise_um

    if abs(early_slope) < 1e-9:
        plateau_ok = False
    else:
        plateau_ok = (abs(late_slope) / abs(early_slope)) < plateau_ratio

    return {'flow_ok': flow_ok, 'plateau_ok': plateau_ok}

def prepulse_visco_window(time_raw: np.ndarray, length_raw: np.ndarray, meta,
                          global_pre_dur: Optional[float]):
    """
    (time, length) of the pre-pulse viscoelastic fit (PrePulse_* columns), or
    (None, None) with fewer than 15 points. Every cell starts at its entry
    (first frame with a protrusion), not at the first frame of the recording:
    aspiration-only cells from entry to entry + global_pre_dur; pulsed cells
    the same, which always ends before the pulse (no window: entry to the
    pulse). A cell with less than
    global_pre_dur seconds from cell entry to the pulse (aspiration-only: to
    the end of the recording) is left out, so every cell is fitted over the
    same window.
    """
    time_raw = np.asarray(time_raw, dtype=float)
    length_raw = np.asarray(length_raw, dtype=float)
    if len(time_raw) < 15 or len(length_raw) != len(time_raw):
        return None, None
    if global_pre_dur is not None:
        # Counted from cell entry: the recording starts before the cell is in
        # the trap, so time since the first frame overstates the record.
        span = _span_from_entry(time_raw, length_raw, meta)
        if span is None or span < global_pre_dur - _WINDOW_TOL_S:
            return None, None
    k = entry_index(length_raw)
    if k is None:
        return None, None
    t0 = time_raw - time_raw[k]
    if meta.condition_type == "ASP":
        mask = t0 >= 0
    elif meta.condition_type == "EP" and k < meta.pulse_frame < len(time_raw):
        t_al = time_raw - time_raw[meta.pulse_frame]
        with np.errstate(invalid='ignore'):
            mask = (t0 >= 0) & (t_al < 0) & (length_raw > 0)
    else:
        return None, None
    if global_pre_dur is not None:
        mask &= t0 <= global_pre_dur + _WINDOW_TOL_S
    if mask.sum() < 15:
        return None, None
    return time_raw[mask], length_raw[mask]


def visco_curve(model: str, params: Dict, t: np.ndarray, r_eff: float, delta_p: float,
                C: float = HALFSPACE_C) -> Optional[np.ndarray]:
    """Length predicted by a fitted viscoelastic model (best_model / best_params of fit_viscoelastic)."""
    if model == 'Kelvin-Voigt':
        return _kelvin_voigt(t, r_eff, delta_p, C, params['E'], params['eta'])
    if model == 'Jeffreys':
        return _jeffreys(t, r_eff, delta_p, C, params['E'], params['eta1'], params['eta2'])
    if model == 'Burgers':
        return _burgers(t, r_eff, delta_p, C, params['E1'], params['eta1'], params['E2'], params['eta2'])
    return None


def fit_viscoelastic(time: np.ndarray, length: np.ndarray,
                     r_eff: float, delta_p: float,
                     C: float = HALFSPACE_C,
                     n_starts: int = 24,
                     min_points: int = 15) -> Dict:
    """
    Viscoelastic fit of one trace: Burgers, or Jeffreys when the trace starts
    from zero (see VISCO_MODELS / visco_model_for). One model per cell, chosen
    by L(0), not by AICc. A fit with a parameter pinned to its bound is
    reported as failed (best_model None; the parameters are in all_models),
    except the flow dashpot at its upper bound alone: the trace plateaus, no
    flow is detectable in the window, and the fit is kept with
    flow_censored True (flow viscosity above the bound, not a value).
    Returns best_model, best_params, best_r2, best_aicc, best_dw, all_models,
    n_fit_points and L0_um (first length of the fitted trace).
    """
    FAIL = {
        'best_model': None, 'best_params': None,
        'best_r2': None, 'best_aicc': None, 'best_dw': None,
        'all_models': {}, 'n_fit_points': 0, 'L0_um': None, 'flow_censored': False,
    }

    t, l = _clean_trace(time, length)
    if len(t) < min_points:
        logger.debug(f"  Viscoelastic fit skipped: {len(t)} clean points (need {min_points}).")
        return FAIL

    t = t - t[0]
    l0 = float(l[0])
    E0, eta1_0, eta2_0 = _estimate_params(t, l, r_eff, delta_p, C)

    E_lo,    E_hi    =   1.0,   100_000.0
    eta1_lo, eta1_hi =   1.0,   500_000.0
    eta2_lo, eta2_hi =   500.0, 1_000_000.0

    models = {
        "Jeffreys": {
            "func"  : lambda t, E, eta1, eta2: _jeffreys(t, r_eff, delta_p, C, E, eta1, eta2),
            "p0"    : [E0, eta1_0, eta2_0],
            "bounds": ([E_lo, eta1_lo, eta2_lo], [E_hi, eta1_hi, eta2_hi]),
            "names" : ["E", "eta1", "eta2"],
            "k"     : 3
        },
        "Burgers": {
            "func"  : lambda t, E1, eta1, E2, eta2: _burgers(t, r_eff, delta_p, C, E1, eta1, E2, eta2),
            "p0"    : [E0, eta2_0, E0, eta1_0],
            "bounds": ([E_lo, eta2_lo, E_lo, eta1_lo],
                       [E_hi, eta2_hi, E_hi, eta1_hi]),
            "names" : ["E1", "eta1", "E2", "eta2"],
            "k"     : 4
        },
    }
    name = visco_model_for(l0)
    cfg = models[name]
    fail = dict(FAIL, n_fit_points=len(t), L0_um=l0)

    popt, _ = _multi_start_fit(cfg["func"], t, l, cfg["bounds"], cfg["p0"], n_starts=n_starts)
    if popt is None:
        fail['all_models'] = {name: {"params": None, "r2": None, "aicc": np.inf,
                                     "dw": None, "bound_hit": None}}
        return fail

    l_pred = cfg["func"](t, *popt)
    r2     = _r_squared(l, l_pred)
    aicc   = _aicc(l, l_pred, cfg["k"])
    dw     = _durbin_watson(l, l_pred)
    pinned_names = [cfg["names"][i] for i in _is_bound_hitting(popt, cfg["bounds"][0], cfg["bounds"][1])]
    all_results = {name: {"params": dict(zip(cfg["names"], popt.tolist())), "r2": r2,
                          "aicc": aicc, "dw": dw, "bound_hit": pinned_names}}
    flow = FLOW_PARAM[name]
    flow_censored = (pinned_names == [flow]
                     and popt[cfg["names"].index(flow)] > cfg["bounds"][1][cfg["names"].index(flow)] / 2)
    if pinned_names and not flow_censored:
        logger.debug(f"  {name}: parameter(s) {pinned_names} pinned to bound; no fit for this cell.")
        fail['all_models'] = all_results
        return fail

    return {
        "best_model"   : name,
        "best_params"  : all_results[name]["params"],
        "best_r2"      : r2,
        "best_aicc"    : aicc,
        "best_dw"      : dw,
        "all_models"   : all_results,
        "n_fit_points" : len(t),
        "L0_um"        : l0,
        "flow_censored": flow_censored,
    }

def _fit_power_law_clean(t: np.ndarray, l: np.ndarray) -> Optional[Dict]:
    """L(t) = a t^b + c on an already cleaned trace (a >= 0, 0 <= b <= 2)."""
    try:
        popt, _ = curve_fit(_power_law, t, l,
                            p0=[float(l[0]), 0.5, 0.0],
                            bounds=([0, 0, -np.inf], [np.inf, 2, np.inf]),
                            maxfev=10000)
    except Exception:
        return None
    l_pred = _power_law(t, *popt)
    return {
        'params': {'a': float(popt[0]), 'exponent_b': float(popt[1]), 'c': float(popt[2])},
        'r2'    : _r_squared(l, l_pred),
        'aicc'  : _aicc(l, l_pred, n_params=3),
    }


def fit_power_law(time: np.ndarray, length: np.ndarray,
                  min_points: int = 15) -> Optional[Dict]:
    """Power law L(t) = a t^b + c over the whole-trace window (time from cell
    entry). The whole trace has no linear fit: a straight line is fitted only
    for the creep rates. Returns None below `min_points` clean points or when
    the fit fails; otherwise the fit plus window_duration_s and n_fit_points."""
    t, l = _clean_trace(np.asarray(time, dtype=float), np.asarray(length, dtype=float))
    if len(t) < min_points:
        return None
    res = _fit_power_law_clean(t, l)
    if res is not None:
        res['window_duration_s'] = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        res['n_fit_points'] = int(len(t))
    return res


def fit_model_independent(time: np.ndarray, length: np.ndarray,
                           min_points: int = 15) -> Dict:
    FAIL = {'linear': None, 'power_law': None, 'best_model': None,
            'window_duration_s': None, 'n_fit_points': 0}
    t, l = _clean_trace(time, length)
    if len(t) < min_points:
        return FAIL

    window_dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    result: Dict = {'window_duration_s': window_dur, 'n_fit_points': len(t)}

    try:
        slope_guess = (l[-1] - l[0]) / max(t[-1] - t[0], 1e-9)
        popt, _ = curve_fit(_linear, t, l,
                            p0=[slope_guess, float(l[0])],
                            bounds=([-np.inf, -np.inf], [np.inf, np.inf]),
                            maxfev=5000)
        l_pred = _linear(t, *popt)
        result['linear'] = {
            'params': {'slope': float(popt[0]), 'intercept': float(popt[1])},
            'r2'    : _r_squared(l, l_pred),
            'aicc'   : _aicc(l, l_pred, n_params=2),
        }
    except Exception:
        result['linear'] = None

    result['power_law'] = _fit_power_law_clean(t, l)

    lin_aicc = result['linear']['aicc'] if result['linear'] else np.inf
    pl_aicc  = result['power_law']['aicc'] if result['power_law'] else np.inf

    if lin_aicc <= pl_aicc and result['linear']:
        result['best_model'] = 'Linear'
    elif result['power_law']:
        result['best_model'] = 'Power-Law'
    else:
        result['best_model'] = None

    return result

# Identifiability threshold for the bi-exponential uptake fit.  The two
# time constants must differ by at least this factor (tau2 / tau1 >= 3)
# for the split into fast + slow components to be treated as real.
# Fits that pass numerically but collapse below this ratio are excluded
# from AICc model selection and mono-exp wins by default.  Mirrors the
# philosophy of IDENTIFIABILITY_FLOW_SNR in the viscoelastic fit.
UPTAKE_TAU_RATIO_MIN: float = 3.0

# R2 floor for the uptake_R2_Flag column.  Mirrors the visco/MI R2
# convention (0.85) used elsewhere in Chapter 3.
UPTAKE_R2_FLAG_FLOOR: float = 0.85


def fit_exponential_uptake(time: np.ndarray, uptake: np.ndarray,
                            pulse_time_s: float = 0.0,
                            min_points: int = 15) -> Dict:
    """
    Fit dye-uptake time series with AICc model selection between a
    mono-exponential and a bi-exponential saturating rise.

    Returns a dictionary with a 'best_model' key ('Mono' or 'Bi') and
    parameters for BOTH models when they fit successfully, so a
    downstream sensitivity check (e.g. BIC comparison, agreement rate)
    can be run without re-fitting.

    Model selection rules
    ---------------------
    1. Both models are fitted; each contributes an AICc.
    2. Bi-exp is EXCLUDED from AICc selection when tau2 / tau1 <
       UPTAKE_TAU_RATIO_MIN (degenerate fast/slow split) or when either
       amplitude is <5% of the total, which indicates a collapsed
       component that is effectively mono.
    3. The R2 field on the return dict is the R2 of the SELECTED model.
    4. The `flag` field on the return dict is best_R2 >= 0.85, mirroring
       the visco R2 flag convention.

    Returned tau
    ------------
    For a mono winner:  tau = tau_mono.
    For a bi winner:    tau = amplitude-weighted mean of tau1 and tau2
                        (i.e. (A1*tau1 + A2*tau2) / (A1 + A2)).  This
                        keeps the existing `Uptake_*_VolNorm_tau` column
                        interpretable as a characteristic timescale and
                        lets legacy plots (e.g. `plot_uptake_tau_boxplot`)
                        keep working unchanged.
    """
    FAIL = {
        'best_model': None,
        'A': None, 'tau': None, 'r2': None, 'flag': False,
        'A1': None, 'tau1': None, 'A2': None, 'tau2': None,
        'mono_A': None, 'mono_tau': None, 'mono_r2': None, 'mono_aicc': None,
        'bi_A1': None, 'bi_tau1': None, 'bi_A2': None, 'bi_tau2': None,
        'bi_r2': None, 'bi_aicc': None,
        'baseline': None,
    }

    if len(time) < min_points:
        return FAIL

    # ---- Baseline: median of frames at or before the pulse time -----
    t_zero = time - pulse_time_s
    pre_mask = (t_zero <= 0) & np.isfinite(uptake)
    if np.sum(pre_mask) >= 2:
        baseline = float(np.nanmedian(uptake[pre_mask]))
    else:
        valid_mask = np.isfinite(uptake)
        if np.sum(valid_mask) >= 3:
            baseline = float(np.nanmedian(uptake[valid_mask][:3]))
        elif np.sum(valid_mask) > 0:
            baseline = float(uptake[valid_mask][0])
        else:
            baseline = 0.0

    uptake_corrected = uptake - baseline
    mask = (t_zero > 0) & np.isfinite(uptake_corrected) & (uptake_corrected >= 0)
    t_fit, y_fit = t_zero[mask], uptake_corrected[mask]

    if len(t_fit) < min_points:
        return FAIL

    A0   = float(np.nanmax(y_fit))
    T    = float(t_fit[-1] - t_fit[0])
    tau0 = T / 2.0 if T > 0 else 1.0

    # ---- Mono-exponential fit ---------------------------------------
    mono = {'A': None, 'tau': None, 'r2': None, 'aicc': np.inf}
    try:
        popt, _ = curve_fit(_exp_uptake, t_fit, y_fit,
                            p0=[A0, tau0],
                            bounds=([0, 0], [np.inf, np.inf]),
                            maxfev=5000)
        y_pred = _exp_uptake(t_fit, *popt)
        mono['A']    = float(popt[0])
        mono['tau']  = float(popt[1])
        mono['r2']   = _r_squared(y_fit, y_pred)
        mono['aicc'] = _aicc(y_fit, y_pred, n_params=2)
    except Exception:
        pass

    # ---- Bi-exponential fit -----------------------------------------
    # p0 uses a fast/slow split around T/10 and T/2, with amplitudes
    # each half of the observed max — a generic starting point that
    # avoids seeding the two components identically (which would
    # trigger a degenerate optimisation).
    bi = {'A1': None, 'tau1': None, 'A2': None, 'tau2': None,
          'r2': None, 'aicc': np.inf}
    try:
        p0_bi = [A0 / 2.0, max(tau0 / 5.0, 1e-3),
                 A0 / 2.0, max(tau0,       1e-3)]
        popt, _ = curve_fit(_biexp_uptake, t_fit, y_fit,
                            p0=p0_bi,
                            bounds=([0, 0, 0, 0],
                                    [np.inf, np.inf, np.inf, np.inf]),
                            maxfev=10000)
        A1, tau1_raw, A2, tau2_raw = (float(v) for v in popt)

        # Enforce tau1 < tau2 by sorting (tau, A) pairs so that
        # tau1 always refers to the FAST component.
        if tau1_raw > tau2_raw:
            A1, A2 = A2, A1
            tau1_raw, tau2_raw = tau2_raw, tau1_raw

        y_pred = _biexp_uptake(t_fit, A1, tau1_raw, A2, tau2_raw)
        bi['A1']   = A1
        bi['tau1'] = tau1_raw
        bi['A2']   = A2
        bi['tau2'] = tau2_raw
        bi['r2']   = _r_squared(y_fit, y_pred)
        bi['aicc'] = _aicc(y_fit, y_pred, n_params=4)
    except Exception:
        pass

    # ---- Identifiability guard on bi-exp -----------------------------
    # Exclude bi from selection when the split is degenerate.  The
    # numerical fit can still succeed on a near-mono trace, so we check
    # the tau ratio and the relative amplitudes explicitly.
    bi_identifiable = False
    if bi['tau1'] is not None and bi['tau2'] is not None:
        total_A = (bi['A1'] or 0.0) + (bi['A2'] or 0.0)
        if bi['tau1'] > 1e-9 and total_A > 1e-9:
            tau_ratio    = bi['tau2'] / bi['tau1']
            amp_min_frac = min(bi['A1'], bi['A2']) / total_A
            if tau_ratio >= UPTAKE_TAU_RATIO_MIN and amp_min_frac >= 0.05:
                bi_identifiable = True

    # ---- AICc selection ---------------------------------------------
    mono_aicc_eff = mono['aicc'] if mono['A'] is not None else np.inf
    bi_aicc_eff   = bi['aicc']   if bi_identifiable         else np.inf

    if mono_aicc_eff == np.inf and bi_aicc_eff == np.inf:
        return FAIL

    if bi_aicc_eff < mono_aicc_eff:
        best_model = 'Bi'
        best_A     = (bi['A1'] or 0.0) + (bi['A2'] or 0.0)
        best_tau   = (bi['A1'] * bi['tau1'] + bi['A2'] * bi['tau2']) / best_A \
                     if best_A > 1e-9 else np.nan
        best_r2    = bi['r2']
    else:
        best_model = 'Mono'
        best_A     = mono['A']
        best_tau   = mono['tau']
        best_r2    = mono['r2']

    return {
        'best_model': best_model,
        'A'   : best_A,
        'tau' : best_tau,
        'r2'  : best_r2,
        'flag': bool(best_r2 is not None and best_r2 >= UPTAKE_R2_FLAG_FLOOR),
        # Selected-model expanded fields (NaN when the other model won).
        'A1'  : bi['A1']   if best_model == 'Bi' else None,
        'tau1': bi['tau1'] if best_model == 'Bi' else None,
        'A2'  : bi['A2']   if best_model == 'Bi' else None,
        'tau2': bi['tau2'] if best_model == 'Bi' else None,
        # Full per-model records (populated whenever the fit converged),
        # kept so a supplementary BIC-agreement check can be run
        # post hoc without re-fitting.
        'mono_A'   : mono['A'],
        'mono_tau' : mono['tau'],
        'mono_r2'  : mono['r2'],
        'mono_aicc': mono['aicc'] if mono['aicc'] != np.inf else None,
        'bi_A1'   : bi['A1'],
        'bi_tau1' : bi['tau1'],
        'bi_A2'   : bi['A2'],
        'bi_tau2' : bi['tau2'],
        'bi_r2'   : bi['r2'],
        'bi_aicc' : bi['aicc'] if bi['aicc'] != np.inf else None,
        'baseline': baseline,
    }

def compute_common_duration(traps: List[bfh.TrapData],
                            min_duration_fraction: float = 0.50) -> Optional[float]:
    durations = []
    for trap in traps:
        t = trap.protrusion_data.get('Time_s', np.array([]))
        if len(t) > 1:
            durations.append(float(t[-1] - t[0]))

    if len(durations) < 2:
        return None

    mean_dur   = float(np.mean(durations))
    threshold  = min_duration_fraction * mean_dur
    surviving_durations = [d for d in durations if d >= threshold]

    if len(surviving_durations) < 2:
        return None

    common = float(min(surviving_durations))
    logger.info(
        f"  Common duration: {common:.1f} s "
        f"(mean={mean_dur:.1f}, {len(durations) - len(surviving_durations)} excluded)"
    )
    return common

def compute_common_ep_pre_duration(traps: List[bfh.TrapData],
                                   min_duration_fraction: float = 0.20) -> Optional[float]:
    pre_durations = []
    for trap in traps:
        if trap.metadata.condition_type != "EP":
            continue
        t  = trap.protrusion_data.get('Time_s', np.array([]))
        pf = trap.metadata.pulse_frame
        if len(t) < 10 or not (10 <= pf < len(t)):
            continue
        k = entry_index(trap.protrusion_data.get('Protrusion_Length_um', [])) or 0
        if k >= pf:
            continue
        pre_dur = float(t[pf] - t[k])
        if pre_dur > 0:
            pre_durations.append(pre_dur)

    if len(pre_durations) < 2:
        return None

    mean_dur            = float(np.mean(pre_durations))
    threshold           = min_duration_fraction * mean_dur
    surviving_durations = [d for d in pre_durations if d >= threshold]

    if len(surviving_durations) < 2:
        return None

    common = float(min(surviving_durations))
    return common

def compute_common_ep_post_duration(traps: List[bfh.TrapData],
                                    max_window_s: float = 5.0) -> Optional[float]:
    post_durations = []
    for trap in traps:
        if trap.metadata.condition_type != "EP":
            continue
        t  = trap.protrusion_data.get('Time_s', np.array([]))
        pf = trap.metadata.pulse_frame
        if len(t) < 5 or not (0 < pf < len(t)):
            continue
        post_dur = float(t[-1] - t[pf])
        if post_dur > 0:
            post_durations.append(post_dur)

    if len(post_durations) < 2:
        return None

    common = float(min(min(post_durations), max_window_s))
    return common

# ---------------------------------------------------------------------------
# Common windows: one pre-pulse and one post-pulse duration for every cell,
# treatment and condition of a run.
# ---------------------------------------------------------------------------
MIN_PREPULSE_S: float = 120.0    # shortest pre-pulse recording a cell may have
MIN_POSTPULSE_S: float = 100.0   # shortest post-pulse (uptake) recording a cell may have
_WINDOW_TOL_S = 1e-6


def entry_index(length) -> Optional[int]:
    """Frame at which the cell enters the trap: the first frame with a protrusion
    (L > 0). The recording starts before that, with L = 0 or NaN."""
    L = np.asarray(length, dtype=float)
    with np.errstate(invalid='ignore'):
        pos = L > 0
    return int(np.argmax(pos)) if pos.any() else None


def _span_from_entry(time_raw, length_raw, meta) -> Optional[float]:
    """Seconds from cell entry to the pulse (pulsed cells) or to the end of the
    recording (aspiration-only cells)."""
    t = np.asarray(time_raw, dtype=float)
    k = entry_index(length_raw)
    if k is None or t.size == 0:
        return None
    if meta.condition_type == 'EP':
        pf = meta.pulse_frame
        if not (0 < pf < t.size) or k >= pf:
            return None
        return float(t[pf] - t[k])
    if meta.condition_type == 'ASP':
        return float(t[-1] - t[k])
    return None


def _protrusion_tl(trap):
    pdat = getattr(trap, 'protrusion_data', None) or {}
    t = np.asarray(pdat.get('Time_s', []), dtype=float)
    L = np.asarray(pdat.get('Protrusion_Length_um', []), dtype=float)
    return t, L


def entry_time(trap) -> Optional[float]:
    """Absolute time (s, on the recording's clock) at which the cell enters the
    trap: the protrusion time of the first frame with L > 0. The dye and actin
    CSVs share this clock, so it zeroes any stream at entry. Falls back to the
    first protrusion frame when the cell never shows a protrusion."""
    t, L = _protrusion_tl(trap)
    if t.size == 0:
        return None
    k = entry_index(L[:t.size]) if L.size else None
    return float(t[k]) if k is not None else float(t[0])


def pulse_time(trap) -> Optional[float]:
    """Absolute time (s) of the pulse, read from the protrusion trace, which has
    every frame of the recording. The dye and actin CSVs start at cell entry,
    so `pulse_frame` (a frame of the full recording) must not index them."""
    t, _ = _protrusion_tl(trap)
    pf = getattr(trap.metadata, 'pulse_frame', None)
    if pf is not None and 0 < int(pf) < t.size:
        return float(t[int(pf)])
    return None


def align_to_pulse(trap, t, control_t: Optional[float] = None) -> Optional[np.ndarray]:
    """Time of any per-frame stream (protrusion, dye or actin) from the pulse.

    Pulsed cells: t - pulse time (absolute, so streams that start at entry are
    not shifted). Aspiration-only cells: from `control_t` s after cell entry,
    the typical entry-to-pulse time of the pulsed cells. Pulsed cells that
    entered after the pulse (pulse frame 0): from their first frame.
    Without protrusion times (old data) the stream's own index is used.
    """
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        return None
    meta = trap.metadata
    pf = getattr(meta, 'pulse_frame', None)
    tp = pulse_time(trap)
    if tp is not None:
        return t - tp
    has_clock = _protrusion_tl(trap)[0].size > 0
    if not has_clock and pf is not None and 0 < int(pf) < t.size:
        return t - t[int(pf)]
    if meta.condition_type == 'ASP' and control_t:
        te = entry_time(trap)
        return t - (te if te is not None else t[0]) - control_t
    if meta.condition_type == 'EP' and pf is not None and int(pf) == 0:
        return t - t[0]
    return None


def duration_from_entry(trap) -> Optional[float]:
    """Seconds of protrusion recording from cell entry to the last frame;
    None below 15 points."""
    t, L = _protrusion_tl(trap)
    if t.size < 15:
        return None
    te = entry_time(trap)
    return float(t[-1] - te) if te is not None else None


def prepulse_duration(trap) -> Optional[float]:
    """Seconds of protrusion before the pulse (pulsed cells) or of aspiration
    (aspiration-only cells), counted from cell entry, not from the start of the
    recording (which runs before the cell arrives); None below 15 points."""
    t = np.asarray(trap.protrusion_data.get('Time_s', []), dtype=float)
    L = np.asarray(trap.protrusion_data.get('Protrusion_Length_um', []), dtype=float)
    if t.size < 15 or L.size != t.size:
        return None
    return _span_from_entry(t, L, trap.metadata)


def prepulse_durations(grouped_data: Dict) -> List[float]:
    """Every cell's pre-pulse recording length (s), sorted ascending. The
    window is the shortest of these above the floor, and `n` cells with a
    length at or above any cutoff would be kept, so this is the whole
    cutoff-vs-cells tradeoff in one list."""
    return sorted(d for traps in grouped_data.values() for trap in traps or []
                  if (d := prepulse_duration(trap)) is not None)


def common_prepulse_duration(grouped_data: Dict, min_s: Optional[float] = None
                             ) -> Tuple[Optional[float], int, int]:
    """
    Pre-pulse window shared by every cell, treatment and condition.

    Chosen from the data to keep the most cells: the window is the shortest
    recording at least `min_s` (default MIN_PREPULSE_S, the floor so each fit
    keeps enough points), so every cell above the floor covers it in full and
    as few as possible are left out. A cell shorter than the window is left
    out. Returns (window in s or None, cells kept, cells left out).
    """
    min_s = MIN_PREPULSE_S if min_s is None else float(min_s)
    durs = [d for traps in grouped_data.values() for trap in traps or []
            if (d := prepulse_duration(trap)) is not None]
    kept = [d for d in durs if d >= min_s]
    return (float(min(kept)) if kept else None), len(kept), len(durs) - len(kept)


def covers_prepulse_window(trap, window_s: Optional[float] = None) -> bool:
    """True when the cell has at least the common pre-pulse window of recording
    (always True while no window is set)."""
    window_s = utils.PREPULSE_WINDOW_S if window_s is None else window_s
    if window_s is None:
        return True
    d = prepulse_duration(trap)
    return d is not None and d >= window_s - _WINDOW_TOL_S


def uptake_time_from_pulse(trap, control_t: Optional[float] = None) -> Optional[np.ndarray]:
    """Time of the dye trace from the pulse (s); see `align_to_pulse`.
    Aspiration-only cells: from `control_t` s after cell entry."""
    ud = getattr(trap, 'uptake_data', None) or {}
    if 'Time_s' not in ud:
        return None
    return align_to_pulse(trap, ud['Time_s'], control_t)


def common_postpulse_duration(grouped_data: Dict, min_s: Optional[float] = None
                              ) -> Tuple[Optional[float], int, int]:
    """
    Post-pulse window of the uptake curves, shared by every cell, treatment
    and condition (pulsed cells of either fate and the aspiration-only
    controls, aligned to the typical pulse time at their pressure).

    Cells with less than `min_s` (default MIN_POSTPULSE_S) of dye recording
    after the pulse are left out; the window is the shortest post-pulse
    recording among the rest that would be in the uptake cohort at that
    window (uptake_included: no gaps; pulsed cells without efflux), so a cell
    left out later never sets it. Returns (window or None, cells reaching it,
    cells with a shorter record).
    """
    min_s = MIN_POSTPULSE_S if min_s is None else float(min_s)
    control = {}
    durs = []
    for traps in grouped_data.values():
        for trap in traps or []:
            meta = trap.metadata
            ct = None
            if meta.condition_type == 'ASP':
                k = utils.asp_key(getattr(meta, 'pressure', None))
                if k not in control:
                    control[k] = typical_pulse_time(grouped_data, getattr(meta, 'pressure', None))
                ct = control[k]
            t = uptake_time_from_pulse(trap, ct)
            if t is None or not np.isfinite(t).any():
                continue
            end = float(np.nanmax(t))
            if end > 0:
                durs.append((end, trap, ct))
    window = next((end for end, trap, ct in sorted(durs, key=lambda d: d[0])
                   if end >= min_s and uptake_included(trap, end, ct)), None)
    if window is None:
        return None, 0, len(durs)
    kept = sum(end >= window - _WINDOW_TOL_S for end, _, _ in durs)
    return window, kept, len(durs) - kept


def _last_protrusion_time(trap) -> Optional[float]:
    """Absolute time of the last frame with a measured protrusion length."""
    t, L = _protrusion_tl(trap)
    n = min(t.size, L.size)
    ok = np.isfinite(t[:n]) & np.isfinite(L[:n])
    return float(t[:n][ok][-1]) if ok.any() else None


def whole_trace_pulse_offset(trap, control_t: Optional[float] = None) -> Optional[float]:
    """Seconds from cell entry to the pulse. Pulsed cells: their own pulse
    (None when the cell entered after it). Aspiration-only cells: `control_t`,
    the typical entry-to-pulse time of the pulsed cells (falls back to the
    value the mechanics run stored on the trap)."""
    te = entry_time(trap)
    if te is None:
        return None
    meta = trap.metadata
    if meta.condition_type == 'EP':
        tp = pulse_time(trap)
        return float(tp - te) if tp is not None and tp > te else None
    if meta.condition_type == 'ASP':
        ct = control_t if control_t else getattr(trap, 'control_pulse_time_s', None)
        return float(ct) if ct else None
    return None


def whole_trace_postpulse_duration(trap, control_t: Optional[float] = None) -> Optional[float]:
    """Seconds of protrusion recording after the pulse (aspiration-only cells:
    after the typical pulse time)."""
    off = whole_trace_pulse_offset(trap, control_t)
    end, te = _last_protrusion_time(trap), entry_time(trap)
    if off is None or end is None or te is None:
        return None
    return float(end - te - off)


def common_whole_post_duration(grouped_data: Dict, min_s: Optional[float] = None
                               ) -> Tuple[Optional[float], int, int]:
    """
    Post-pulse part of the whole-trace window, shared by every cell, treatment
    and condition. The whole-trace power law is fitted from cell entry to this
    many seconds after the pulse (aspiration-only cells: after the typical
    pulse time at their pressure), so pulsed cells and the aspiration-only
    controls are compared over the same stretch.

    Cells with less than `min_s` (default MIN_POSTPULSE_S) of protrusion
    recording after the pulse are left out; the window is the shortest
    post-pulse recording among the rest. Returns (window or None, kept, left out).
    """
    min_s = MIN_POSTPULSE_S if min_s is None else float(min_s)
    control = {}
    durs = []
    for traps in grouped_data.values():
        for trap in traps or []:
            meta = trap.metadata
            ct = None
            if meta.condition_type == 'ASP':
                k = utils.asp_key(getattr(meta, 'pressure', None))
                if k not in control:
                    control[k] = typical_pulse_time(grouped_data, getattr(meta, 'pressure', None))
                ct = control[k]
            d = whole_trace_postpulse_duration(trap, ct)
            if d is not None and d > 0:
                durs.append(d)
    kept = [d for d in durs if d >= min_s]
    return (float(min(kept)) if kept else None), len(kept), len(durs) - len(kept)


def whole_trace_window(trap, control_t: Optional[float] = None,
                       post_s: Optional[float] = None, min_points: int = 15):
    """
    The whole-trace window of one cell: from cell entry to `post_s` (default
    utils.WHOLE_POST_S) seconds after the pulse. Aspiration-only cells: to
    the typical pulse time plus `post_s`. Returns (time from entry, length,
    pulse time from entry), or None when the cell does not cover the window
    (it entered after the pulse, or its recording ends earlier). Without a
    common window (old callers) the window runs to the end of the recording.
    """
    post_s = utils.WHOLE_POST_S if post_s is None else post_s
    te = entry_time(trap)
    off = whole_trace_pulse_offset(trap, control_t)
    if te is None or off is None:
        return None
    t, L = _protrusion_tl(trap)
    n = min(t.size, L.size)
    t0, L = t[:n] - te, L[:n]
    ok = np.isfinite(t0) & np.isfinite(L) & (t0 >= 0)
    if not ok.any():
        return None
    if post_s is not None:
        end = off + float(post_s)
        if float(t0[ok].max()) < end - _WINDOW_TOL_S:
            return None
        ok &= t0 <= end + _WINDOW_TOL_S
    if int(ok.sum()) < min_points:
        return None
    return t0[ok], L[ok], float(off)


EFFLUX_LIMIT: float = 0.05          # dF/F0 below -0.05 (5 % under the baseline) = efflux
EFFLUX_TAIL_FRACTION: float = 0.20  # judged on the median of the last 20 % of the window
MIN_TRACE_COVERAGE: float = 0.80    # share of frames in the window that must have a value


def uptake_quality(t_from_pulse: np.ndarray, ud: Dict, window: Optional[float]) -> Dict[str, object]:
    """
    Quality of one cell's dye trace over the common post-pulse window [0, window]:

      reaches    the record reaches the end of the window;
      complete   every region present has a value in at least MIN_TRACE_COVERAGE
                 of the frames inside the window (gaps from failed segmentation
                 otherwise put spikes into the mean curve);
      efflux     in at least one region the median dF/F0 over the last
                 EFFLUX_TAIL_FRACTION of the window is below -EFFLUX_LIMIT, i.e.
                 the cell lost dye relative to its baseline. The experiment looks
                 for influx, so such pulsed cells are left out (the median keeps
                 a single noisy frame from deciding);
      efflux_regions  the regions that showed it.
    """
    out = {'reaches': False, 'complete': False, 'efflux': False, 'efflux_regions': []}
    if t_from_pulse is None or not window:
        return out
    t = np.asarray(t_from_pulse, dtype=float)
    fin = np.isfinite(t)
    if not fin.any() or np.nanmax(t) < window - _WINDOW_TOL_S:
        return out
    out['reaches'] = True
    inside = fin & (t >= 0) & (t <= window + _WINDOW_TOL_S)
    tail = fin & (t >= (1 - EFFLUX_TAIL_FRACTION) * window) & (t <= window + _WINDOW_TOL_S)
    complete = inside.sum() > 0
    for R in REGION_FIT_COLUMNS:
        col = f'{R}_dF_F0'
        if col not in ud:
            continue
        y = np.full(t.size, np.nan)
        yy = np.asarray(ud[col], dtype=float)[:t.size]
        y[:yy.size] = yy
        if inside.sum() and np.isfinite(y[inside]).mean() < MIN_TRACE_COVERAGE:
            complete = False
        v = y[tail]
        v = v[np.isfinite(v)]
        if v.size and np.median(v) < -EFFLUX_LIMIT:
            out['efflux_regions'].append(R)
    out['complete'] = bool(complete)
    out['efflux'] = bool(out['efflux_regions'])
    return out


def uptake_included(trap, window: Optional[float], control_t: Optional[float] = None) -> bool:
    """True when a cell enters the uptake curves and readings: its record reaches
    the common window and its trace is complete; pulsed cells must also show no
    efflux (the aspiration-only control is kept whatever its sign)."""
    t = uptake_time_from_pulse(trap, control_t)
    q = uptake_quality(t, getattr(trap, 'uptake_data', None) or {}, window)
    if not (q['reaches'] and q['complete']):
        return False
    return trap.metadata.condition_type == 'ASP' or not q['efflux']


def attach_uptake_at_common_time(grouped_data: Dict, mechanics_df: pd.DataFrame,
                                 t_ref: Optional[float] = None) -> pd.DataFrame:
    """
    Add Uptake_<region>_dFF0_at_T (region: Tip, Prot, Pole, Body) and
    Uptake_Read_Time_s to a copy of mechanics_df: each cell's dye dF/F0
    read off its own trace (linear interpolation, never extrapolated) at
    t_ref s after the pulse (default: the common post-pulse window). No fit
    is involved. Cells whose record ends before t_ref stay NaN.
    """
    t_ref = utils.UPTAKE_WINDOW_S if t_ref is None else t_ref
    df = mechanics_df.copy()
    cols = {R: f'Uptake_{R}_dFF0_at_T' for R in REGION_FIT_COLUMNS}
    for c in cols.values():
        df[c] = np.nan
    df['Uptake_Read_Time_s'] = t_ref if t_ref is not None else np.nan
    df['Uptake_Efflux'] = False
    df['Uptake_Efflux_Regions'] = ''
    df['Uptake_Trace_Complete'] = False
    df['Uptake_Included'] = False
    if t_ref is None or df.empty or grouped_data is None:
        return df
    control, found, quality = {}, {}, {}
    for traps in grouped_data.values():
        for trap in traps or []:
            meta = trap.metadata
            ct = None
            if meta.condition_type == 'ASP':
                k = utils.asp_key(getattr(meta, 'pressure', None))
                if k not in control:
                    control[k] = typical_pulse_time(grouped_data, getattr(meta, 'pressure', None))
                ct = control[k]
            t = uptake_time_from_pulse(trap, ct)
            if t is None:
                continue
            ud = trap.uptake_data
            qk = uptake_quality(t, ud, t_ref)
            qk['included'] = bool(qk['reaches'] and qk['complete']
                                  and (meta.condition_type == 'ASP' or not qk['efflux']))
            quality[(meta.full_path.name, int(trap.trap_id))] = qk
            vals = {}
            for R in REGION_FIT_COLUMNS:
                col = f'{R}_dF_F0'
                if col not in ud:
                    continue
                y = np.asarray(ud[col], dtype=float)[:t.size]
                tt = t[:y.size]
                ok = np.isfinite(tt) & np.isfinite(y)
                if ok.sum() < 3:
                    continue
                tt, y = tt[ok], y[ok]
                order = np.argsort(tt)
                tt, y = tt[order], y[order]
                if tt[0] <= t_ref <= tt[-1] + _WINDOW_TOL_S:
                    vals[R] = float(np.interp(t_ref, tt, y))
            if vals:
                found[(meta.full_path.name, int(trap.trap_id))] = vals
    keys = list(zip(df['Experiment_Folder'], pd.to_numeric(df['Trap_ID'], errors='coerce')))
    keys = [(f, int(i)) if np.isfinite(i) else None for f, i in keys]
    for R, c in cols.items():
        df[c] = [found.get(k, {}).get(R, np.nan) for k in keys]
    qs = [quality.get(k, {}) for k in keys]
    df['Uptake_Efflux'] = [bool(q.get('efflux', False)) for q in qs]
    df['Uptake_Efflux_Regions'] = [','.join(q.get('efflux_regions', [])) for q in qs]
    df['Uptake_Trace_Complete'] = [bool(q.get('complete', False)) for q in qs]
    df['Uptake_Included'] = [bool(q.get('included', False)) for q in qs]
    return df


def passes_prepulse_and_uptake(df: pd.DataFrame) -> pd.Series:
    """
    Cells that pass both filters, the cohort of the correlation matrices:
    the pre-pulse filter (a viscoelastic fit over the common pre-pulse window
    from entry that passed its R² floor, PrePulse_Visco_R2_Flag) and the
    uptake filter (complete dye trace over the common window, no efflux,
    Uptake_Included). A missing column counts as failed.
    """
    def flag(col):
        if col not in df.columns:
            return pd.Series(False, index=df.index)
        return df[col].map(lambda v: str(v).strip().lower() in ('true', '1', '1.0')).astype(bool)
    return flag('PrePulse_Visco_R2_Flag') & flag('Uptake_Included')


def attach_actin_pulse_windows(grouped_data: Dict, mechanics_df: pd.DataFrame,
                               window_s: Optional[float]) -> pd.DataFrame:
    """
    Add Actin_<Body|Prot>_<Before|After>Window_F0Norm and Actin_Window_s to a
    copy of mechanics_df: the mean actin I/F0 in equal windows of `window_s`
    seconds just before and just after the pulse (aspiration-only cells:
    around the typical pulse time at their pressure). A cell whose record
    does not cover both windows in full stays NaN, so every cell is compared
    over the same span.
    """
    df = mechanics_df.copy()
    cols = [f'Actin_{R}_{w}Window_F0Norm' for R in ('Body', 'Prot') for w in ('Before', 'After')]
    for c in cols:
        df[c] = np.nan
    df['Actin_Window_s'] = window_s if window_s else np.nan
    if not window_s or df.empty or grouped_data is None:
        return df
    control, found = {}, {}
    for traps in grouped_data.values():
        for trap in traps or []:
            meta = trap.metadata
            ad = getattr(trap, 'actin_data', None) or {}
            t = np.asarray(ad.get('Time_s', []), dtype=float)
            if t.size < 3:
                continue
            ct = None
            if meta.condition_type == 'ASP':
                k = utils.asp_key(getattr(meta, 'pressure', None))
                if k not in control:
                    control[k] = typical_pulse_time(grouped_data, getattr(meta, 'pressure', None))
                ct = control[k]
            ta = align_to_pulse(trap, t, ct)
            if ta is None or (meta.condition_type == 'EP' and pulse_time(trap) is None
                              and not (0 < meta.pulse_frame < t.size)):
                continue
            if ta[0] > -window_s + _WINDOW_TOL_S or ta[-1] < window_s - _WINDOW_TOL_S:
                continue
            vals = {}
            for R in ('Body', 'Prot'):
                y = ad.get(f'Actin_{R}_Mean')
                f0 = next((float(v) for v in (ad.get(f'F0_{R}') if ad.get(f'F0_{R}') is not None else [])
                           if np.isfinite(v) and v > 0), None)
                if y is None or f0 is None:
                    continue
                y = np.asarray(y, dtype=float)[:ta.size]
                for w, m in (('Before', (ta[:y.size] >= -window_s) & (ta[:y.size] < 0)),
                             ('After', (ta[:y.size] >= 0) & (ta[:y.size] <= window_s))):
                    v = y[m]
                    v = v[np.isfinite(v) & (v > 0)]   # 0 = empty mask, not a measurement
                    if v.size:
                        vals[f'Actin_{R}_{w}Window_F0Norm'] = float(np.mean(v)) / f0
            if vals:
                found[(meta.full_path.name, int(trap.trap_id))] = vals
    keys = list(zip(df['Experiment_Folder'], pd.to_numeric(df['Trap_ID'], errors='coerce')))
    for c in cols:
        df[c] = [found.get((f, int(i)) if np.isfinite(i) else None, {}).get(c, np.nan)
                 for f, i in keys]
    return df


def _make_condition_label(meta: bfh.ExperimentMetadata) -> str:
    if meta.condition_type == "ASP":
        return f"{bfh.condition_prefix(meta.cell_type, meta.treatment)}_{meta.pressure}Pa_ASP"
    return (f"{bfh.condition_prefix(meta.cell_type, meta.treatment)}_{meta.pressure}Pa_"
            f"{meta.voltage}V_{meta.duration_label}")

def _run_trap_mechanics(trap: bfh.TrapData, r_eff: float, C: float,
                        r2_floor: float = 0.0,
                        mi_r2_floor_asp: float = 0.85,
                        mi_r2_floor_ep: float = 0.80,
                        global_asp_dur: Optional[float] = None,
                        global_pre_dur: Optional[float] = None,
                        global_whole_dur: Optional[float] = None,
                        control_pulse_time_s: Optional[float] = None) -> Dict:
    meta    = trap.metadata
    pd_data = trap.protrusion_data
    ud_data = trap.uptake_data

    row = {
        'Date'              : meta.date,
        'Cell_Type'         : meta.cell_type,
        'Treatment'         : meta.treatment,
        'Experiment_Number' : meta.experiment_number,
        'Pressure_Pa'       : meta.pressure,
        'Voltage_V'         : meta.voltage,
        'Duration_ms'       : meta.duration,
        'Duration_label'    : meta.duration_label,
        'Condition_Type'    : meta.condition_type,
        'Fate_Status'       : getattr(trap, 'fate_status', 'intact'),
        'Condition'         : _make_condition_label(meta),
        'Trap_ID'           : trap.trap_id,
        'Experiment_Folder' : meta.full_path.name,
        'Son_Factor_fstar'  : meta.fstar,
        'Best_Model'        : None,
        'Visco_L0_um'       : None,
        'E_Pa'              : None,
        'E1_Pa'             : None,
        'eta1_Pa_s'         : None,
        'eta2_Pa_s'         : None,
        'Tau_s'             : None,
        'Visco_R2'          : None,
        'Visco_AICc'        : None,
        'Visco_DW'          : None,
        'Visco_R2_Flag'     : None,
        'Flow_Viscosity_Censored': None,   # True: trace plateaus, flow viscosity above the fit bound (eta2 empty)
        # Pre-pulse-matched-window viscoelastic fits. For ASP cells the
        # window is truncated from cell entry to `global_pre_dur`
        # (matching the horizon available to EP-pre cells). For EP cells
        # the window is the pre-pulse segment up to `global_pre_dur`
        # before the pulse. Both cohorts therefore enter the pre-pulse
        # three-way comparison (ASP vs EP-intact vs EP-ruptured) with
        # matched fit horizons. The long-window ASP fits above remain
        # untouched and continue to serve the aspiration-only subsection.
        'PrePulse_Best_Model'  : None,
        'PrePulse_L0_um'       : None,
        'PrePulse_E_Pa'        : None,
        'PrePulse_E1_Pa'       : None,
        'PrePulse_eta1_Pa_s'   : None,
        'PrePulse_eta2_Pa_s'   : None,
        'PrePulse_Tau_s'       : None,
        'PrePulse_Visco_R2'    : None,
        'PrePulse_Visco_AICc'  : None,
        'PrePulse_Visco_DW'    : None,
        'PrePulse_Visco_R2_Flag': None,
        'PrePulse_Flow_Viscosity_Censored': None,
        'PrePulse_Visco_Window_Duration_s': None,
        'PrePulse_Visco_N_Points': None,
        'MI_Whole_R2_Flag'  : None,
        'MI_Whole_Best_Model'         : None,
        'MI_Whole_PL_a'               : None,
        'MI_Whole_PL_b'               : None,
        'MI_Whole_PL_R2'              : None,
        'MI_Whole_PL_AICc'            : None,
        'MI_Whole_Window_Duration_s'  : None,
        'MI_Whole_Pulse_Time_s'       : None,
        'MI_Whole_N_Points'           : None,
        'Pre_Pulse_Slope'       : None,
        'Creep_Rate_Pre_um_s'   : None,
        'Creep_Rate_Post_um_s'  : None,
        'Creep_Window_s'        : None,
        'Creep_R2_Pre'          : None,
        'Creep_R2_Post'         : None,
        'Creep_Fit_OK'          : None,
        'Creep_Fit_Reason'      : None,
        'Post_Pulse_Slope'      : None,
        'EP_Post_Pulse_Behavior': None,
        # Uptake fit columns.  Naming convention (per region):
        #   *_A         plateau of the selected model
        #                (mono: A; bi-exp: A1 + A2)
        #   *_tau       characteristic timescale of the selected model
        #                (mono: tau; bi-exp: amplitude-weighted mean)
        #   *_R2        R2 of the selected model
        #   *_R2_Flag   True iff R2 >= UPTAKE_R2_FLAG_FLOOR (0.85)
        #   *_Best_Model 'Mono' or 'Bi'
        #   *_A1, *_tau1, *_A2, *_tau2   populated when bi wins
        #   *_Mono_AICc, *_Bi_AICc       both AICcs (whenever fit converged)
        'Uptake_Body_VolNorm_Best_Model' : None,
        'Uptake_Body_VolNorm_A'          : None,
        'Uptake_Body_VolNorm_tau'        : None,
        'Uptake_Body_VolNorm_R2'         : None,
        'Uptake_Body_VolNorm_R2_Flag'    : False,
        'Uptake_Body_VolNorm_A1'         : None,
        'Uptake_Body_VolNorm_tau1'       : None,
        'Uptake_Body_VolNorm_A2'         : None,
        'Uptake_Body_VolNorm_tau2'       : None,
        'Uptake_Body_VolNorm_Mono_AICc'  : None,
        'Uptake_Body_VolNorm_Bi_AICc'    : None,

        'Uptake_Prot_VolNorm_Best_Model' : None,
        'Uptake_Prot_VolNorm_A'          : None,
        'Uptake_Prot_VolNorm_tau'        : None,
        'Uptake_Prot_VolNorm_R2'         : None,
        'Uptake_Prot_VolNorm_R2_Flag'    : False,
        'Uptake_Prot_VolNorm_A1'         : None,
        'Uptake_Prot_VolNorm_tau1'       : None,
        'Uptake_Prot_VolNorm_A2'         : None,
        'Uptake_Prot_VolNorm_tau2'       : None,
        'Uptake_Prot_VolNorm_Mono_AICc'  : None,
        'Uptake_Prot_VolNorm_Bi_AICc'    : None,

        'Uptake_Total_VolNorm_Best_Model': None,
        'Uptake_Total_VolNorm_A'         : None,
        'Uptake_Total_VolNorm_tau'       : None,
        'Uptake_Total_VolNorm_R2'        : None,
        'Uptake_Total_VolNorm_R2_Flag'   : False,
        'Uptake_Total_VolNorm_A1'        : None,
        'Uptake_Total_VolNorm_tau1'      : None,
        'Uptake_Total_VolNorm_A2'        : None,
        'Uptake_Total_VolNorm_tau2'      : None,
        'Uptake_Total_VolNorm_Mono_AICc' : None,
        'Uptake_Total_VolNorm_Bi_AICc'   : None,
        # Actin summary columns.  Values are per-region means over the
        # pre/post-pulse window, F0-normalised (each cell uses its own
        # F0_Body / F0_Prot as the reference).  For ASP cells the pre-pulse
        # column holds the whole-trace mean and the post-pulse column is
        # NaN.  For EP cells the split is at meta.pulse_frame (known
        # off-by-one; see comment in _apply_actin_summaries).
        'Actin_Body_PrePulse_F0Norm'  : None, 'Actin_Body_PostPulse_F0Norm' : None,
        'Actin_Prot_PrePulse_F0Norm'  : None, 'Actin_Prot_PostPulse_F0Norm' : None,
        # Raw F0 values (per-cell pre-aspiration baselines), passed
        # through from the actin CSV.  Enable between-condition raw-actin
        # comparisons that F0-normalisation collapses.
        'F0_Body': None, 'F0_Prot': None,
        'Cell_Body_Area_um2': None,
        'Cell_Prot_Area_um2': None,
        'Cell_Body_Area_PrePulse_um2': None,
        'Cell_Body_Solidity': None,
        'Cell_Body_Volume_PrePulse_um3': None,
        'Prot_Volume_PrePulse_um3': None,
        'Max_Prot_length_PrePulse_um': None,
    }

    time_raw   = pd_data.get('Time_s',               np.array([]))
    length_raw = pd_data.get('Protrusion_Length_um', np.array([]))

    if len(time_raw) < 15 or len(length_raw) < 15:
        return row

    is_asp = (meta.condition_type == "ASP")
    # Post-pulse-entry cells are now excluded at load time (bulk_file_handling),
    # so is_asp_like collapses to is_asp and is_ep_standard collapses to
    # 'EP'.  The variables are kept under their old names to minimise churn
    # in the rest of this function.
    is_asp_like = is_asp
    is_ep_standard = (meta.condition_type == "EP")

    pf = meta.pulse_frame
    pf_valid = (0 < pf < len(time_raw))
    pulse_time_s = float(time_raw[pf]) if pf_valid else 0.0

    if meta.condition_type == "EP" and not pf_valid:
        logger.warning(
            f"  Trap {trap.trap_id} ({meta.experiment_number}): "
            f"pulse_frame={pf} is out of range. Skipping pulse-aligned analyses."
        )

    if pf_valid:
        area_end   = pf
        area_start = max(0, area_end - 10)
    else:
        area_end   = None
        area_start = -10

    body_area_arr = pd_data.get('Body_Area_um2', np.array([]))
    if len(body_area_arr) > 0:
        window = body_area_arr[area_start:area_end]
        if np.isfinite(np.asarray(window, dtype=float)).any():
            row['Cell_Body_Area_um2'] = float(np.nanmedian(window))

    prot_area_arr = pd_data.get('Protrusion_Area_um2', np.array([]))
    if len(prot_area_arr) > 0:
        window = prot_area_arr[area_start:area_end]
        if np.isfinite(np.asarray(window, dtype=float)).any():
            row['Cell_Prot_Area_um2'] = float(np.nanmedian(window))

    # Body solidity (area / convex hull area) over the same window as the areas.
    solidity_arr = np.asarray(pd_data.get('Body_Solidity', np.array([])), dtype=float)
    if solidity_arr.size > 0:
        window = solidity_arr[area_start:area_end]
        if window.size > 0 and np.isfinite(window).any():
            row['Cell_Body_Solidity'] = float(np.nanmedian(window))

    ud_body_area = np.asarray(ud_data.get('Body_Area_um2', []), dtype=float)
    ud_time      = np.asarray(ud_data.get('Time_s',         []), dtype=float)

    if len(ud_body_area) > 0 and len(ud_body_area) == len(ud_time):
        if pf_valid:
            pre_mask   = ud_time < pulse_time_s
            pre_area   = ud_body_area[pre_mask]
            if len(pre_area) > 10:
                pre_area = pre_area[-10:]
        else:
            pre_area = ud_body_area[-10:]

        if len(pre_area) > 0:
            median_area = float(np.nanmedian(pre_area))
            row['Cell_Body_Area_PrePulse_um2'] = median_area
            # Sphere-equivalent volume from segmented area, matching the
            # convention used in bulk_file_handling._recompute_volumes_and_norms
            # for the body region.  V = (4/(3*sqrt(pi))) * A^(3/2)
            if np.isfinite(median_area) and median_area > 0:
                row['Cell_Body_Volume_PrePulse_um3'] = (
                    (4.0 / (3.0 * math.sqrt(math.pi))) * (median_area ** 1.5)
                )

    # Protrusion volume before the pulse, the same frames as the body volume:
    # cylinder of the channel's effective radius over the protrusion length
    # plus the hemispherical cap (Volume_Prot_um3, loader).
    ud_prot_vol = np.asarray(ud_data.get('Volume_Prot_um3', []), dtype=float)
    if len(ud_prot_vol) > 0 and len(ud_prot_vol) == len(ud_time):
        pre_vol = ud_prot_vol[ud_time < pulse_time_s] if pf_valid else ud_prot_vol
        pre_vol = pre_vol[-10:]
        pre_vol = pre_vol[np.isfinite(pre_vol) & (pre_vol > 0)]
        if pre_vol.size:
            row['Prot_Volume_PrePulse_um3'] = float(np.median(pre_vol))

    if pf_valid:
        pre_pulse_lengths = length_raw[:pf]
    else:
        pre_pulse_lengths = length_raw
    if global_pre_dur is not None:
        # Over the common pre-pulse window only, the same window as the
        # pre-pulse viscoelastic fit: a longer recording must not give a
        # larger maximum. Cells shorter than the window get none.
        _t_w, l_w = prepulse_visco_window(time_raw, length_raw, meta, global_pre_dur)
        pre_pulse_lengths = l_w if l_w is not None else np.array([])

    valid_lengths = pre_pulse_lengths[np.isfinite(pre_pulse_lengths) & (pre_pulse_lengths > 0)]
    if len(valid_lengths) > 0:
        row['Max_Prot_length_PrePulse_um'] = float(np.max(valid_lengths))

    # Aspiration-only and whole-trace windows run from cell entry, not from
    # the first frame of the recording (which starts before the cell arrives).
    _k_entry = entry_index(length_raw)
    t_entry = float(time_raw[_k_entry]) if _k_entry is not None else float(time_raw[0])
    if is_asp:
        t_asp = time_raw - t_entry
        if global_asp_dur is not None:
            win_mask = (t_asp >= 0) & (t_asp <= global_asp_dur)
        else:
            win_mask = t_asp >= 0
            
        t_visco = time_raw[win_mask]
        l_visco = length_raw[win_mask]
        
        if len(t_visco) >= 15:
            visco = fit_viscoelastic(t_visco - t_visco[0], l_visco, r_eff, meta.pressure, C)
            row['Visco_L0_um'] = visco.get('L0_um')

            if visco['best_model']:
                row['Best_Model'] = visco['best_model']
                row['Visco_R2']   = visco['best_r2']
                row['Visco_AICc'] = visco['best_aicc']
                row['Visco_DW']   = visco['best_dw']
                row['Visco_R2_Flag'] = (
                    visco['best_r2'] >= r2_floor
                    if visco['best_r2'] is not None else False
                )
                best_p = visco['best_params']

                if visco['best_model'] == 'Kelvin-Voigt':
                    E   = best_p['E']
                    eta = best_p['eta']
                    row.update({
                        'E_Pa'     : E,
                        'eta1_Pa_s': eta,
                        'Tau_s'    : (3 * math.pi * eta) / (C * E) if E else None,
                    })
                elif visco['best_model'] == 'Jeffreys':
                    E    = best_p['E']
                    eta1 = best_p['eta1']
                    eta2 = best_p['eta2']
                    row.update({
                        'E_Pa'     : E,
                        'eta1_Pa_s': eta1,
                        'eta2_Pa_s': eta2,
                        'Tau_s'    : (3 * math.pi * eta1) / (C * E) if E else None,
                    })
                elif visco['best_model'] == 'Burgers':
                    E1_mw    = best_p.get('E1')
                    E2_val   = best_p.get('E2')
                    eta2_kv  = best_p.get('eta2')
                    eta1_mw  = best_p.get('eta1')
                    tau_val = (3 * math.pi * eta2_kv) / (C * E2_val) if E2_val and eta2_kv else None

                    row.update({
                        'E_Pa'     : E2_val,
                        'E1_Pa'    : E1_mw,
                        'eta1_Pa_s': eta2_kv,
                        'eta2_Pa_s': eta1_mw,
                        'Tau_s'    : tau_val,
                    })

                row['Flow_Viscosity_Censored'] = bool(visco['flow_censored'])
                if visco['flow_censored']:
                    row['eta2_Pa_s'] = None

    # -------------------------------------------------------------------
    # Pre-pulse-matched viscoelastic fits.
    # ASP cells are re-fit on the shorter `global_pre_dur` window so the
    # ASP viscoelastic parameters can be placed alongside EP-pre fits on
    # a matched horizon in the paired mechanical-electroporation
    # subsection. EP-pre cells are fit on the aspiration segment that
    # precedes the pulse (also capped at `global_pre_dur`). Results are
    # written to PrePulse_* columns and do not overwrite the long-window
    # ASP fits above.
    # -------------------------------------------------------------------
    t_pp_visco, l_pp_visco = prepulse_visco_window(time_raw, length_raw, meta, global_pre_dur)

    if t_pp_visco is not None and len(t_pp_visco) >= 15:
        t_pp_zero = t_pp_visco - t_pp_visco[0]
        pp_visco = fit_viscoelastic(t_pp_zero, l_pp_visco, r_eff, meta.pressure, C)
        row['PrePulse_L0_um'] = pp_visco.get('L0_um')

        if pp_visco['best_model']:
            row['PrePulse_Best_Model'] = pp_visco['best_model']
            row['PrePulse_Visco_R2']   = pp_visco['best_r2']
            row['PrePulse_Visco_AICc'] = pp_visco['best_aicc']
            row['PrePulse_Visco_DW']   = pp_visco['best_dw']
            row['PrePulse_Visco_R2_Flag'] = (
                pp_visco['best_r2'] >= r2_floor
                if pp_visco['best_r2'] is not None else False
            )
            row['PrePulse_Visco_Window_Duration_s'] = float(t_pp_zero[-1] - t_pp_zero[0])
            row['PrePulse_Visco_N_Points'] = int(len(t_pp_zero))

            pp_best_p = pp_visco['best_params']
            if pp_visco['best_model'] == 'Kelvin-Voigt':
                E_pp   = pp_best_p['E']
                eta_pp = pp_best_p['eta']
                row['PrePulse_E_Pa']      = E_pp
                row['PrePulse_eta1_Pa_s'] = eta_pp
                row['PrePulse_Tau_s']     = (
                    (3 * math.pi * eta_pp) / (C * E_pp) if E_pp else None
                )
            elif pp_visco['best_model'] == 'Jeffreys':
                E_pp    = pp_best_p['E']
                eta1_pp = pp_best_p['eta1']
                eta2_pp = pp_best_p['eta2']
                row['PrePulse_E_Pa']      = E_pp
                row['PrePulse_eta1_Pa_s'] = eta1_pp
                row['PrePulse_eta2_Pa_s'] = eta2_pp
                row['PrePulse_Tau_s']     = (
                    (3 * math.pi * eta1_pp) / (C * E_pp) if E_pp else None
                )
            elif pp_visco['best_model'] == 'Burgers':
                E1_mw_pp   = pp_best_p.get('E1')
                E2_val_pp  = pp_best_p.get('E2')
                eta2_kv_pp = pp_best_p.get('eta2')
                eta1_mw_pp = pp_best_p.get('eta1')
                tau_val_pp = (
                    (3 * math.pi * eta2_kv_pp) / (C * E2_val_pp)
                    if E2_val_pp and eta2_kv_pp else None
                )
                row['PrePulse_E_Pa']      = E2_val_pp
                row['PrePulse_E1_Pa']     = E1_mw_pp
                row['PrePulse_eta1_Pa_s'] = eta2_kv_pp
                row['PrePulse_eta2_Pa_s'] = eta1_mw_pp
                row['PrePulse_Tau_s']     = tau_val_pp
            row['PrePulse_Flow_Viscosity_Censored'] = bool(pp_visco['flow_censored'])
            if pp_visco['flow_censored']:
                row['PrePulse_eta2_Pa_s'] = None

    # Whole trace: power law only, from cell entry to the common time after the
    # pulse (utils.WHOLE_POST_S); aspiration-only cells to the typical pulse
    # time plus the same, so they are the control for the pulsed cells.
    whole = whole_trace_window(trap, control_pulse_time_s)
    if whole is not None:
        t_w, l_w, off_w = whole
        row['MI_Whole_Pulse_Time_s'] = off_w
        pl = fit_power_law(t_w, l_w)
        if pl is not None:
            row['MI_Whole_Best_Model'] = 'Power-Law'
            row['MI_Whole_PL_a']    = pl['params']['a']
            row['MI_Whole_PL_b']    = pl['params']['exponent_b']
            row['MI_Whole_PL_c']    = pl['params']['c']
            row['MI_Whole_PL_R2']   = pl['r2']
            row['MI_Whole_PL_AICc'] = pl['aicc']
            row['MI_Whole_Window_Duration_s'] = float(t_w[-1])
            row['MI_Whole_N_Points']          = pl['n_fit_points']

    if pf_valid:
        row.update(creep_rates(time_raw - time_raw[pf], length_raw))
    elif is_asp and control_pulse_time_s:
        # No pulse frame: use the typical pulse time of the pulsed cells.
        row.update(creep_rates(time_raw - t_entry - control_pulse_time_s, length_raw))

    if is_ep_standard and pf_valid:
        t_aligned = time_raw - time_raw[pf]
        pre_mask  = (t_aligned >= -5.0) & (t_aligned < 0) & (length_raw > 0)
        post_mask = (t_aligned >= 0) & (t_aligned <= 2.0) & (length_raw > 0)

        if np.sum(pre_mask) > 2:
            row['Pre_Pulse_Slope'] = float(
                np.polyfit(t_aligned[pre_mask], length_raw[pre_mask], 1)[0])
        if np.sum(post_mask) > 2:
            post_slope = float(
                np.polyfit(t_aligned[post_mask], length_raw[post_mask], 1)[0])
            row['Post_Pulse_Slope'] = post_slope

            thr = EP_BEHAVIOR_SLOPE_THRESHOLD
            if post_slope > thr:
                row['EP_Post_Pulse_Behavior'] = 'Extends'
            elif post_slope < -thr:
                row['EP_Post_Pulse_Behavior'] = 'Retracts'
            else:
                row['EP_Post_Pulse_Behavior'] = 'Stable'
                
    # Whole-trace flag: the power law fits (R2 >= POWER_LAW_R2_FLOOR).
    pl_r2 = row.get('MI_Whole_PL_R2')
    row['MI_Whole_R2_Flag'] = bool(pl_r2 is not None and np.isfinite(pl_r2)
                                   and pl_r2 >= POWER_LAW_R2_FLOOR)

    if ud_data and 'Time_s' in ud_data:
        t_up = ud_data['Time_s']

        for col_base, region in [
            ('Uptake_Body_VolNorm',  'Body_VolNorm'),
            ('Uptake_Prot_VolNorm',  'Protrusion_VolNorm'),
            ('Uptake_Total_VolNorm', 'Total_VolNorm'),
        ]:
            if region in ud_data:
                fit = fit_exponential_uptake(t_up, ud_data[region],
                                             pulse_time_s=pulse_time_s)
                # Selected-model summary (drives all downstream plots).
                row[f'{col_base}_Best_Model'] = fit['best_model']
                row[f'{col_base}_A']          = fit['A']
                row[f'{col_base}_tau']        = fit['tau']
                row[f'{col_base}_R2']         = fit['r2']
                row[f'{col_base}_R2_Flag']    = fit['flag']
                # Bi-exp expanded fields (NaN when mono wins).
                row[f'{col_base}_A1']         = fit['A1']
                row[f'{col_base}_tau1']       = fit['tau1']
                row[f'{col_base}_A2']         = fit['A2']
                row[f'{col_base}_tau2']       = fit['tau2']
                # Both AICcs, for the supplementary sensitivity check.
                row[f'{col_base}_Mono_AICc']  = fit['mono_aicc']
                row[f'{col_base}_Bi_AICc']    = fit['bi_aicc']

        # dF/F0 of the four dye regions (tip, protrusion, body pole, body),
        # all in the same unit so the regions compare directly. Aspirated
        # cells are fitted from the typical pulse time as a control.
        t_from = pulse_time_s
        if not pf_valid and is_asp and control_pulse_time_s and len(t_up):
            t_from = float(t_up[0]) + control_pulse_time_s
        for region in REGION_FIT_COLUMNS:
            col = f'{region}_dF_F0'
            if col not in ud_data:
                continue
            n = min(len(t_up), len(ud_data[col]))
            fit = fit_exponential_uptake(np.asarray(t_up[:n], float),
                                         np.asarray(ud_data[col][:n], float),
                                         pulse_time_s=t_from)
            base = f'Uptake_{region}_dFF0'
            for key, name in (('best_model', 'Best_Model'), ('A', 'A'), ('tau', 'tau'),
                              ('r2', 'R2'), ('flag', 'R2_Flag'), ('A1', 'A1'), ('tau1', 'tau1'),
                              ('A2', 'A2'), ('tau2', 'tau2')):
                row[f'{base}_{name}'] = fit.get(key)

    # ---------- Actin pre/post-pulse means ----------------------------
    # For ASP cells: pre = whole-trace mean, post = NaN.
    # For EP cells:  split at pulse_frame.  Known limitation: pulse_frame
    # indexing is off-by-one relative to the actual pulse timing
    # (Zeiss ZEN single-frame TIFFs strip per-frame timestamps, and the
    # index is reconstructed from the config frame interval).  One frame
    # of actin data straddles the boundary.  The paired within-cell
    # numbers should not be quoted in the thesis until this is resolved;
    # unpaired between-condition means are unaffected.
    _apply_actin_summaries(row, getattr(trap, 'actin_data', {}), meta, control_pulse_time_s,
                           pulse_time(trap), entry_time(trap))

    return row


def actin_control_split(actin_data, meta, control_pulse_time_s, n,
                        pulse_t: Optional[float] = None,
                        entry_t: Optional[float] = None) -> Optional[int]:
    """Row splitting an actin trace into 'before' and 'after' the pulse.

    The actin CSV starts at cell entry, so the split is found by time: the
    pulse time for pulsed cells, `control_pulse_time_s` after entry for
    aspiration-only cells. Without times, the pulse frame is used as is."""
    t = np.asarray(actin_data.get('Time_s', []), dtype=float)
    have_t = t.size == n and n > 0
    if pulse_t is not None and have_t:
        idx = int(np.searchsorted(t, pulse_t))
        return idx if 0 < idx < n else None
    if not have_t:
        return int(meta.pulse_frame) if 0 < meta.pulse_frame < n else None
    if meta.condition_type != 'ASP' and 0 < meta.pulse_frame < n:
        return int(meta.pulse_frame)
    if not control_pulse_time_s:
        return None
    t0 = entry_t if entry_t is not None else t[0]
    idx = int(np.searchsorted(t - t0, control_pulse_time_s))
    return idx if 0 < idx < n else None


def _apply_actin_summaries(row: dict,
                           actin_data: Dict[str, np.ndarray],
                           meta: 'bfh.ExperimentMetadata',
                           control_pulse_time_s: Optional[float] = None,
                           pulse_t: Optional[float] = None,
                           entry_t: Optional[float] = None) -> None:
    """
    Populate Actin_{Body,Prot}_{Pre,Post}Pulse_F0Norm on `row` in place.

    Each region's mean intensity over the window is divided by that
    region's F0 (pre-aspiration baseline stored per-cell in the actin
    CSV as F0_Body / F0_Prot).  F0-normalisation makes traces comparable
    across cells and conditions when imaging settings are matched.

    ASP cells: pre = full-trace mean, post columns left as None.
    EP  cells: split at the pulse, found by time (the actin CSV starts at
               cell entry, so the pre-pulse mean covers entry to pulse).

    Silent no-op if actin_data is missing or lacks the expected columns.
    """
    if not actin_data:
        return

    body = actin_data.get('Actin_Body_Mean')
    prot = actin_data.get('Actin_Prot_Mean')
    if body is None and prot is None:
        return

    # F0 columns hold a per-cell scalar broadcast across all rows.  Pick
    # the first finite value; treat non-positive / non-finite as missing.
    def _scalar_f0(key: str) -> Optional[float]:
        arr = actin_data.get(key)
        if arr is None or len(arr) == 0:
            return None
        for v in arr:
            if np.isfinite(v) and v > 0:
                return float(v)
        return None

    f0_body = _scalar_f0('F0_Body')
    f0_prot = _scalar_f0('F0_Prot')

    # Pass through raw F0 baselines so downstream plots have access to
    # between-condition baseline differences that F0-normalisation collapses.
    row['F0_Body'] = f0_body
    row['F0_Prot'] = f0_prot

    def _mean_norm(arr, sl, f0):
        if arr is None or f0 is None:
            return None
        window = arr[sl]
        if len(window) == 0:
            return None
        # Zero values are segmentation failures (empty mask), not real
        # zero-intensity measurements; drop them before averaging.
        valid = np.isfinite(window) & (window > 0)
        if valid.sum() == 0:
            return None
        val = float(np.mean(window[valid]))
        return val / f0

    n = len(body) if body is not None else len(prot)

    if meta.condition_type == 'ASP':
        row['Actin_Body_PrePulse_F0Norm']  = _mean_norm(body, slice(0, n), f0_body)
        row['Actin_Prot_PrePulse_F0Norm']  = _mean_norm(prot, slice(0, n), f0_prot)
        # Control for the pulse: the same before/after split at the pulse
        # frame (if the folder gives one) or at the typical pulse time.
        split = actin_control_split(actin_data, meta, control_pulse_time_s, n,
                                    None, entry_t)
        if split is not None:
            row['Actin_Body_ControlBefore_F0Norm'] = _mean_norm(body, slice(0, split), f0_body)
            row['Actin_Body_ControlAfter_F0Norm']  = _mean_norm(body, slice(split, n), f0_body)
            row['Actin_Prot_ControlBefore_F0Norm'] = _mean_norm(prot, slice(0, split), f0_prot)
            row['Actin_Prot_ControlAfter_F0Norm']  = _mean_norm(prot, slice(split, n), f0_prot)
        return

    # EP: split at the pulse (by time).  Guard against out-of-range values.
    pf = actin_control_split(actin_data, meta, None, n, pulse_t, entry_t)
    if pf is None:
        row['Actin_Body_PrePulse_F0Norm'] = _mean_norm(body, slice(0, n), f0_body)
        row['Actin_Prot_PrePulse_F0Norm'] = _mean_norm(prot, slice(0, n), f0_prot)
        return

    row['Actin_Body_PrePulse_F0Norm']  = _mean_norm(body, slice(0, pf),  f0_body)
    row['Actin_Body_PostPulse_F0Norm'] = _mean_norm(body, slice(pf, n),  f0_body)
    row['Actin_Prot_PrePulse_F0Norm']  = _mean_norm(prot, slice(0, pf),  f0_prot)
    row['Actin_Prot_PostPulse_F0Norm'] = _mean_norm(prot, slice(pf, n),  f0_prot)

def typical_pulse_time(grouped_data: Dict, pressure: Any = None) -> Optional[float]:
    """Median time from cell entry to the pulse, over pulsed cells.

    Aspirated cells without a pulse frame get their creep-rate windows around
    this time, so they serve as a control for the pulse. With a pressure, and
    the aspiration-only controls split by pressure, only the pulsed cells at
    that pressure count (all of them if none was pulsed at it).
    """
    want = utils._num(pressure) if utils.ASP_SPLIT_BY_PRESSURE else None
    times, here = [], []
    for traps in grouped_data.values():
        for trap in traps:
            meta = trap.metadata
            if meta.condition_type != 'EP':
                continue
            tp, te = pulse_time(trap), entry_time(trap)
            if tp is not None and te is not None and tp > te:
                times.append(float(tp - te))
                if want is not None and utils._num(getattr(meta, 'pressure', None)) == want:
                    here.append(times[-1])
    if here:
        return float(np.median(here))
    return float(np.median(times)) if times else None


def run_all_mechanics(grouped_data: Dict,
                      r_eff: float = DEFAULT_R_EFF,
                      C: float = HALFSPACE_C,
                      r2_floor: float = 0.0,
                      mi_r2_floor_asp: float = 0.85,
                      mi_r2_floor_ep: float = 0.80,
                      global_asp_dur: Optional[float] = None,
                      global_pre_dur: Optional[float] = None,
                      global_whole_dur: Optional[float] = None,
                      control_data: Optional[Dict] = None) -> pd.DataFrame:
    """Per-cell mechanics. `control_data` (default `grouped_data`) is the data
    the typical pulse time of the aspiration-only controls is taken from:
    pass the whole run when `grouped_data` is one group, otherwise a group of
    aspiration-only cells has no pulsed cells to take it from.
    `global_whole_dur` is no longer used: the whole-trace window is entry to
    utils.WHOLE_POST_S after the pulse (see whole_trace_window)."""
    control_data = grouped_data if control_data is None else control_data
    rows  = []
    total = sum(len(v) for v in grouped_data.values())
    logger.info(
        f"Running mechanics fitting on {total} traps "
        f"(r_eff = {r_eff:.3f} um, C = {C}, R² floor = {r2_floor}) ..."
    )

    control_times: Dict = {}

    def _control_time(meta):
        """The typical pulse time at this cell's pressure (aspiration-only cells)."""
        p = getattr(meta, 'pressure', None) if meta.condition_type == 'ASP' else None
        k = utils.asp_key(p)
        if k not in control_times:
            control_times[k] = typical_pulse_time(control_data, p)
        return control_times[k]

    for key, traps in grouped_data.items():
        for trap in traps:
            control_pulse_time_s = _control_time(trap.metadata)
            if trap.metadata.condition_type == 'ASP':
                trap.control_pulse_time_s = control_pulse_time_s
            try:
                row = _run_trap_mechanics(
                    trap, r_eff, C, r2_floor=r2_floor,
                    mi_r2_floor_asp=mi_r2_floor_asp,
                    mi_r2_floor_ep=mi_r2_floor_ep,
                    global_asp_dur=global_asp_dur,
                    global_pre_dur=global_pre_dur,
                    global_whole_dur=global_whole_dur,
                    control_pulse_time_s=control_pulse_time_s,
                )
                rows.append(row)
            except Exception as e:
                logger.warning(
                    f"  Trap {trap.trap_id} "
                    f"({trap.metadata.experiment_number}): {e}"
                )

    df = pd.DataFrame(rows)

    if 'Visco_R2_Flag' in df.columns:
        asp_mask = df['Condition_Type'] == 'ASP'
        n_asp = asp_mask.sum()
        n_pass = (df.loc[asp_mask, 'Visco_R2_Flag'] == True).sum()
        n_fitted = df.loc[asp_mask, 'Best_Model'].notna().sum()
        logger.info(
            f"Mechanics fitting complete -- {len(df)} rows total, "
            f"{n_fitted}/{n_asp} ASP traps fitted, "
            f"{n_pass}/{n_fitted} passed R² >= {r2_floor} threshold."
        )
    else:
        logger.info(f"Mechanics fitting complete -- {len(df)} rows.")

    return df