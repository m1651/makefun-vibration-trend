#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR (default /output)
with the same stem. Python 3.13 standard library only; deterministic.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (dex = log10 units) -------------------------------------------
GAP_FLOOR = 0.15        # smallest log-gap that can split off a floor cluster
FLOOR_MAX = 0.30        # floor cluster values are at most this (linear)
FLOOR_MED = 0.20        # floor cluster median is at most this (linear)
INTERNAL_GAP = 0.50     # gap inside a low cluster that marks floor vs baseline
VETO_MED = 0.12         # floor median above this may be a low pre-step regime
GLITCH_DEV = 0.45       # log deviation from both neighbours that marks a glitch
WIN = 5                 # rolling-median window (readings)
EDGE_FRAC = 0.15        # fraction of the active span used for early/late levels
SPIKE_MIN_N = 4         # a genuine spike needs at least this many readings
SPIKE_MIN_SPAN = 2.0    # ... spanning at least this many days


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _largest_gap(vals):
    """Largest gap between consecutive sorted values; (gap, split index).

    Split index k means vals[:k+1] is below the gap, vals[k+1:] above it.
    """
    best = 0.0
    best_k = -1
    for k in range(len(vals) - 1):
        g = vals[k + 1] - vals[k]
        if g > best:
            best = g
            best_k = k
    return best, best_k


def _floor_indices(ys):
    """Indices of inactive floor readings, or an empty set.

    Floor readings sit far below the operating level in log space.  Split the
    sorted log values at the largest gap; the low side is the floor when it is
    low in absolute terms.  A low side that itself splits with a large gap is
    a floor cluster plus a low operating regime: only the lowest part is floor.
    A low side that is one contiguous block at the very start, with a median
    above VETO_MED and long spans on both sides, is a pre-step regime, not a
    floor (a genuine step with no floor readings at all).
    """
    n = len(ys)
    if n < 2:
        return set()
    order = sorted(range(n), key=lambda i: ys[i])
    # lowest cluster under test, kept sorted by value
    cur = order
    floor = set()
    while len(cur) >= 2:
        vals = [ys[i] for i in cur]
        g, k = _largest_gap(vals)
        if g < GAP_FLOOR:
            break
        lo = cur[: k + 1]
        lo_vals = [10.0 ** ys[i] for i in lo]
        if max(lo_vals) <= FLOOR_MAX and _median(lo_vals) <= FLOOR_MED:
            g2, k2 = _largest_gap([ys[i] for i in lo])
            if g2 >= INTERNAL_GAP:
                lo = lo[: k2 + 1]
            floor = set(lo)
            break
        # low side is not floor-like: descend into it (floor may hide below
        # a low operating regime) and try again.
        cur = lo
    return floor


def _glitch_flags(t, y):
    """Isolated readings far from the local level on both sides.

    A genuine step or ramp deviates from one side only; a glitch deviates
    from both.  Only used to clean the shape analysis; glitches still count
    as active readings for the insufficient-data rules.
    """
    n = len(y)
    flag = [False] * n
    for i in range(n):
        left = y[max(0, i - 3): i]
        right = y[i + 1: i + 4]
        if not left or not right:
            continue
        dl = y[i] - _median(left)
        dr = y[i] - _median(right)
        if dl * dr > 0 and abs(dl) > GLITCH_DEV and abs(dr) > GLITCH_DEV:
            flag[i] = True
    return flag


def _rolling_median(y, w=WIN):
    n = len(y)
    h = w // 2
    out = []
    for i in range(n):
        a = i - h
        if a < 0:
            a = 0
        b = i + h + 1
        if b > n:
            b = n
        out.append(_median(y[a:b]))
    return out


def _edge_level(t, y, first):
    """Median log level (and count) over the first/last EDGE_FRAC of the span."""
    if not t:
        return 0.0, 0
    span = t[-1] - t[0]
    if span <= 0:
        return _median(y), len(y)
    cut = t[0] + EDGE_FRAC * span if first else t[-1] - EDGE_FRAC * span
    if first:
        vals = [v for tt, v in zip(t, y) if tt <= cut]
    else:
        vals = [v for tt, v in zip(t, y) if tt >= cut]
    if len(vals) < 3:
        k = max(3, len(y) // 5)
        vals = y[:k] if first else y[-k:]
    return _median(vals), len(vals)


def _find_onset(t, s, base, toward, sigma, spike=False, margin=0.03):
    """Locate where the smoothed series leaves the pre-change band.

    The threshold sits just above the highest smoothed value the series
    reached in its first fifth (before any change can have started): that
    clears the baseline's own wander and slow drift, which a noise-based
    threshold cannot, because point-to-point noise is far smaller than the
    wander.  For a lasting change (step/rise) the onset is the last dip at
    or below the threshold before the final departure -- the series never
    returns below it afterwards.  For a spike (which recovers, so the series
    does return) the onset is the first sustained crossing instead.
    """
    if not t:
        return None
    delta = toward - base
    if delta == 0:
        return None
    sign = 1.0 if delta > 0 else -1.0
    span = t[-1] - t[0]
    cut = t[0] + 0.20 * span
    pre = [sv for tt, sv in zip(t, s) if tt <= cut]
    if len(pre) < 3:
        pre = s[: max(3, len(s) // 5)]
    thr = max(pre) + margin
    if sign * (toward - thr) <= 0.0:
        # change too small to sit above the pre-change band: fall back to
        # a noise-based threshold
        thr = base + sign * max(2.0 * sigma, 0.10 * abs(delta))
    n = len(s)
    if spike:
        for j in range(n):
            if sign * (s[j] - thr) <= 0:
                continue
            if all(k < n and sign * (s[k] - thr) > 0 for k in (j + 1, j + 2)):
                return t[0] if j == 0 else 0.5 * (t[j - 1] + t[j])
        return None
    last_below = -1
    for j in range(n):
        if sign * (s[j] - thr) <= 0:
            last_below = j
    if 0 <= last_below < n - 1:
        return 0.5 * (t[last_below] + t[last_below + 1])
    for j in range(n):
        if sign * (s[j] - thr) > 0:
            return t[0] if j == 0 else 0.5 * (t[j - 1] + t[j])
    return None


def _confirmed(t_act, onset):
    """Change-confirmation counts on the active (floor-free) readings."""
    pre = [tt for tt in t_act if tt < onset]
    post = [tt for tt in t_act if tt >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    return True


def _spike_region(t, s, base, peak):
    """Contiguous stretch of the smoothed series elevated toward the peak.

    Returns (count of readings, time span) of the stretch around the peak
    index whose smoothed values stay above base + half the peak height.
    """
    if not t:
        return 0, 0.0
    pk = max(range(len(s)), key=lambda i: s[i])
    half = base + 0.5 * (peak - base)
    a = pk
    while a > 0 and s[a - 1] > half:
        a -= 1
    b = pk
    while b + 1 < len(s) and s[b + 1] > half:
        b += 1
    return b - a + 1, t[b] - t[a]


def _best_split_onset(t, s):
    """Onset from the split that maximises the level difference (means).

    Used only as a fallback when the threshold departure cannot be placed:
    a small step in noisy data has no threshold separating the two levels,
    but the split that best separates their means still lands on the step.
    O(n) via prefix sums on the smoothed series.
    """
    n = len(s)
    if n < 13:
        return None
    pref = [0.0] * (n + 1)
    for i, v in enumerate(s):
        pref[i + 1] = pref[i] + v
    total = pref[n]
    best_k = -1
    best_d = -1.0
    for k in range(6, n - 6):
        d = abs((total - pref[k]) / (n - k) - pref[k] / k)
        if d > best_d:
            best_d = d
            best_k = k
    if best_k < 0:
        return None
    return 0.5 * (t[best_k - 1] + t[best_k])


def _post_shape(t_c, s_c, onset, b0, sigma):
    """Rise or step, from the post-onset smoothed series.

    Compares the first and last thirds of the post-onset segment: a rise
    keeps climbing, a step settles.  Returns "sustained_rise" or
    "step_stable".
    """
    post = [sv for tt, sv in zip(t_c, s_c) if tt >= onset]
    if len(post) < 3:
        return "step_stable"
    third = max(1, len(post) // 3)
    first_level = _median(post[:third])
    last_level = _median(post[-third:])
    if last_level - first_level > max(0.05, 3.0 * sigma):
        return "sustained_rise"
    return "step_stable"


def _rule_c(t_act, t_c, y_c, s_c, thresh):
    """Rule C: a clear upward departure only at the very end, 2-5 readings.

    t_act: active timestamps (floor removed, glitches kept).
    t_c/y_c: cleaned active series; s_c its smoothed log values.
    """
    if len(y_c) < 3:
        return False
    # baseline from the first 80% (the tail departure lives at the end)
    m = max(3, (4 * len(y_c)) // 5)
    base = _median(y_c[:m])
    run = 0
    for v in reversed(y_c):
        if v > base + thresh:
            run += 1
        else:
            break
    if run < 2 or run > 5:
        return False
    tail = y_c[len(y_c) - run:]
    # re-baseline without the tail and re-check the departure is clean
    base = _median(y_c[: len(y_c) - run])
    if any(v <= base + thresh for v in tail):
        return False
    if len(y_c) > run and y_c[len(y_c) - run - 1] > base + thresh:
        return False
    # not a return to an earlier high regime: the tail must beat everything
    # the series showed before it
    pre_max = max(s_c[: len(s_c) - run]) if len(s_c) > run else base
    if _median(tail) <= pre_max + 0.5 * thresh:
        return False
    # time condition, on active timestamps before glitch removal
    t_first = t_c[len(t_c) - run]
    t_last = t_act[-1]
    earlier = [tt for tt in t_act if tt < t_first]
    if not earlier:
        return False
    t_pre = earlier[-1]
    return (t_last - 0.5 * (t_pre + t_first)) < 7.0


def classify(ts, vs):
    dbg = os.environ.get("MAKEFUN_DEBUG")
    ys = [math.log10(v) for v in vs]

    floor = _floor_indices(ys)
    # veto: a low block that is really a pre-step regime, not a floor
    if floor:
        fvals = [vs[i] for i in sorted(floor)]
        if _median(fvals) > VETO_MED:
            ft = [ts[i] for i in sorted(floor)]
            rest = [ts[i] for i in range(len(ts)) if i not in floor]
            if rest and ft and max(ft) < min(rest):
                if (len(ft) >= 6 and ft[-1] - ft[0] >= 10.0
                        and len(rest) >= 7 and rest[-1] - rest[0] >= 14.0):
                    floor = set()
    act = [i for i in range(len(ts)) if i not in floor]
    t_a = [ts[i] for i in act]
    y_a = [ys[i] for i in act]

    # rules A / B (glitches count as active readings)
    if len(t_a) < 15:
        return "insufficient_data", None
    if t_a[-1] - t_a[0] < 14.0:
        return "insufficient_data", None

    glitch = _glitch_flags(t_a, y_a)
    ci = [i for i in range(len(t_a)) if not glitch[i]]
    t_c = [t_a[i] for i in ci]
    y_c = [y_a[i] for i in ci]
    if len(y_c) < 8:  # degenerate: too few clean readings to judge shape
        return "no_change", None
    s_c = _rolling_median(y_c)
    resid = [abs(v - sv) for v, sv in zip(y_c, s_c)]
    sigma = max(0.005, 1.4826 * _median(resid))
    b0, n_e = _edge_level(t_c, y_c, True)
    l0, n_l = _edge_level(t_c, y_c, False)
    delta = l0 - b0
    # A real level change must clear both an absolute floor (so ordinary
    # drift stays no_change) and the standard error of the two medians, so
    # a small step stays visible even when point noise is large.
    se = 1.253 * sigma * math.sqrt(1.0 / max(1, n_e) + 1.0 / max(1, n_l))
    thresh = max(0.055, 3.0 * se)
    if dbg:
        print(f"dbg n={len(ts)} n_act={len(t_a)} n_clean={len(y_c)} "
              f"floor={len(floor)} sigma={sigma:.4f} thresh={thresh:.4f} "
              f"b0={b0:.4f} l0={l0:.4f} delta={delta:.4f}", file=sys.stderr)

    # --- end-change branch: step / rise / partial-recovery spike ----------
    if delta >= thresh:
        peak = max(s_c)
        # A spike that only partly recovers also lifts the late level, so
        # test the spike hypothesis first, on the whole series: a peak well
        # above the end level, with the end most of the way back to base.
        if peak - l0 > thresh and (l0 - b0) < 0.5 * (peak - b0):
            cnt, spn = _spike_region(t_c, s_c, b0, peak)
            if cnt >= SPIKE_MIN_N and spn >= SPIKE_MIN_SPAN:
                onset = _find_onset(t_c, s_c, b0, peak, sigma, spike=True)
                if onset is not None and _confirmed(t_a, onset):
                    return "spike_recovery", onset
        onset = _find_onset(t_c, s_c, b0, l0, sigma)
        if onset is not None and _confirmed(t_a, onset):
            label = _post_shape(t_c, s_c, onset, b0, sigma)
            if label == "sustained_rise":
                # A gradual rise starts slowly, so a lower threshold places
                # its onset earlier; accept only a modest move back, so a
                # pre-onset upward drift cannot drag the onset far early.
                onset2 = _find_onset(t_c, s_c, b0, l0, sigma, margin=0.005)
                if (onset2 is not None and 0.0 <= onset - onset2 <= 7.0
                        and _confirmed(t_a, onset2)):
                    onset = onset2
            return label, onset
        # No clean departure (a small step in noisy data has no separating
        # threshold): fall back to the best level split.
        onset = _best_split_onset(t_c, s_c)
        if onset is not None and _confirmed(t_a, onset):
            return _post_shape(t_c, s_c, onset, b0, sigma), onset
        # unconfirmed end change: it may still be a rule-C tail
        if _rule_c(t_a, t_c, y_c, s_c, thresh):
            return "insufficient_data", None
        return "no_change", None

    # --- no end change: spike with full recovery, rule C, or nothing ------
    peak = max(s_c)
    ref = max(b0, l0)
    if peak - ref > thresh:
        cnt, spn = _spike_region(t_c, s_c, ref, peak)
        if cnt >= SPIKE_MIN_N and spn >= SPIKE_MIN_SPAN:
            onset = _find_onset(t_c, s_c, b0, peak, sigma, spike=True)
            if onset is not None and _confirmed(t_a, onset):
                return "spike_recovery", onset
    if _rule_c(t_a, t_c, y_c, s_c, thresh):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": None if onset is None else round(onset, 4)}
        text = json.dumps(out, separators=(",", ":")) + "\n"
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
