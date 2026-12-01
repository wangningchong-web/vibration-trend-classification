"""Vibration Trend Classification and Onset Estimation.

Reads JSON inputs {"timestamps": [...], "values": [...]} from .in files in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Approach: separate low inactive floor readings from active ones, apply the
insufficient_data rules, then compare robust (median) log-levels of the early
baseline, the late segment, and the peak rolling level to decide between
sustained_rise / step_stable / spike_recovery / no_change. Onset is the first
sustained departure of the baseline.
"""

import json
import math
import os


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    mid = m // 2
    if m % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def floor_mask(v):
    """True where a reading looks like a low inactive floor reading."""
    n = len(v)
    mask = [False] * n
    if n < 8:
        return mask
    sv = sorted(v)
    # Largest multiplicative gap between consecutive sorted values.
    best_gap = 1.0
    best_i = -1
    limit = int(0.85 * n)
    for i in range(min(limit, n - 1)):
        if sv[i] > 0:
            g = sv[i + 1] / sv[i]
            if g > best_gap:
                best_gap = g
                best_i = i
    if best_i >= 0 and best_gap >= 2.0:
        low = sv[: best_i + 1]
        high = sv[best_i + 1 :]
        if high and median(low) <= 0.2 * median(high):
            thr = sv[best_i]
            return [x <= thr for x in v]
    # Fallback: Otsu threshold on log values.
    lv = [math.log(x) for x in v]
    lo, hi = min(lv), max(lv)
    if hi - lo < 1e-9:
        return mask
    nb = 40
    hist = [0] * nb
    for x in lv:
        hist[min(nb - 1, int((x - lo) / (hi - lo) * nb))] += 1
    total = n
    sum_all = sum(i * hist[i] for i in range(nb))
    best_var = -1.0
    best_b = -1
    w0 = 0
    s0 = 0
    for b in range(nb - 1):
        w0 += hist[b]
        s0 += b * hist[b]
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        m0 = s0 / w0
        m1 = (sum_all - s0) / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > best_var:
            best_var = var
            best_b = b
    if best_b < 0:
        return mask
    thr_log = lo + (best_b + 1) / nb * (hi - lo)
    low = [x for x in lv if x <= thr_log]
    high = [x for x in lv if x > thr_log]
    if not low or not high:
        return mask
    frac = len(low) / n
    if 0.03 <= frac <= 0.85 and median(high) - median(low) >= math.log(2.2) and min(high) - max(low) >= math.log(1.3):
        thr = math.exp(thr_log)
        return [x <= thr for x in v]
    return mask


def rolling_median(xs, w):
    out = []
    half = w // 2
    n = len(xs)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out.append(median(xs[a:b]))
    return out


def segment_level(lv, t, from_start):
    """Robust level of an end segment: at least 6 readings spanning >=10 days
    (extended up to 15 readings). Returns (level, count)."""
    n = len(lv)
    if from_start:
        idx = list(range(n))
    else:
        idx = list(range(n - 1, -1, -1))
    take = []
    for i in idx:
        take.append(i)
        if len(take) >= 6 and abs(t[take[-1]] - t[take[0]]) >= 10.0:
            break
        if len(take) >= 15:
            break
    return median([lv[i] for i in take]), len(take)


def first_departure(lv, hi_log, start):
    """First index >= start where the median of the next 3 readings exceeds
    hi_log and the median of the next 5 stays above it. None if never."""
    n = len(lv)
    for i in range(start, n):
        w3 = lv[i : i + 3]
        if len(w3) < 2:
            break
        if median(w3) > hi_log:
            w5 = lv[i : i + 5]
            if median(w5) > hi_log:
                return i
    return None


def sustained_crossing(roll, base, target, start):
    """First index >= start where the smoothed level crosses
    base + 0.15*(target-base) after the last dip to base + 0.07*(target-base)."""
    hi = base + 0.15 * (target - base)
    lo = base + 0.07 * (target - base)
    last_below = start - 1
    for i in range(start, len(roll)):
        if roll[i] <= lo:
            last_below = i
    for i in range(max(start, last_below + 1), len(roll)):
        if roll[i] > hi:
            return i
    return min(last_below + 1, len(roll) - 1)


def kink_split(series, ct, lo_i, hi_i):
    """Best discontinuous linear+linear split of the smoothed series.
    Returns the split index, or None."""
    y = rolling_median(series, 3)
    n = len(y)
    if hi_i < lo_i:
        return None
    px = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    pxy = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        px[i + 1] = px[i] + ct[i]
        py[i + 1] = py[i] + y[i]
        pxx[i + 1] = pxx[i] + ct[i] * ct[i]
        pxy[i + 1] = pxy[i] + ct[i] * y[i]
        pyy[i + 1] = pyy[i] + y[i] * y[i]

    def sse(a, b):
        c = b - a
        if c < 3:
            return 0.0
        sx = px[b] - px[a]
        sy = py[b] - py[a]
        sxx = pxx[b] - pxx[a]
        sxy = pxy[b] - pxy[a]
        syy = pyy[b] - pyy[a]
        den = c * sxx - sx * sx
        if den <= 0:
            return syy - sy * sy / c
        sl = (c * sxy - sx * sy) / den
        ic = (sy - sl * sx) / c
        return syy - 2 * ic * sy - 2 * sl * sxy + c * ic * ic + 2 * ic * sl * sx + sl * sl * sxx

    best = None
    for s in range(lo_i, hi_i + 1):
        tot = sse(0, s) + sse(s, n)
        if best is None or tot < best[0]:
            best = (tot, s)
    return best[1]


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    fm = floor_mask(v)
    # A tiny floor group (<=3 readings) is isolated low glitches during active
    # periods: they count as active for rules A/B but not for level statistics.
    active = [not f for f in fm]
    glitch = [False] * n
    if 0 < sum(fm) <= 3:
        for k in range(n):
            if fm[k]:
                glitch[k] = True
                active[k] = True
    act_t = [t[k] for k in range(n) if active[k]]
    # Rule A
    if len(act_t) < 15:
        return "insufficient_data", None
    # Rule B
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None
    # Clean active series for shape analysis.
    ct = [t[k] for k in range(n) if active[k] and not glitch[k]]
    cv = [v[k] for k in range(n) if active[k] and not glitch[k]]
    if len(ct) < 8:
        ct = [t[k] for k in range(n) if active[k]]
        cv = [v[k] for k in range(n) if active[k]]
    lv = [math.log(x) for x in cv]
    m = len(lv)

    base, nbase = segment_level(lv, ct, True)
    end, _ = segment_level(lv, ct, False)
    # Noise scale from successive log differences in the baseline segment.
    diffs = [abs(lv[k + 1] - lv[k]) for k in range(min(nbase, m - 1))]
    sigma = (median(diffs) / 0.954) if diffs else 0.05
    hi_log = base + min(max(3.0 * sigma, math.log(1.10)), math.log(1.25))

    roll = rolling_median(lv, 5)
    peak = max(rolling_median(lv, 7))
    peak_i = roll.index(max(roll))

    def confirm(onset_i):
        pre_n = onset_i
        pre_span = (ct[onset_i - 1] - ct[0]) if onset_i >= 1 else 0.0
        post_n = m - onset_i
        post_span = ct[-1] - ct[onset_i]
        return pre_n >= 6 and pre_span >= 10.0 and post_n >= 7 and post_span >= 14.0

    def onset_time(oi):
        # A departure across a long sampling gap: onset may fall in the gap.
        if oi > 0 and ct[oi] - ct[oi - 1] > 5.0:
            return 0.5 * (ct[oi - 1] + ct[oi])
        return ct[oi]

    # Rule C: a clear upward departure only at the very end, with 2-5
    # elevated clean readings, inside a <7 day window.
    if lv[-1] > hi_log:
        j = m - 1
        while j >= 0 and lv[j] > hi_log:
            j -= 1
        tail_n = m - 1 - j
        if 2 <= tail_n <= 5 and j >= 5 and median(lv[max(0, j - 4) : j + 1]) <= hi_log and median(lv[j + 1 :]) - base >= math.log(1.20):
            first_elev_t = ct[j + 1]
            last_pre = None
            for tt in act_t:
                if tt < first_elev_t:
                    last_pre = tt
            if last_pre is not None and act_t[-1] - 0.5 * (last_pre + first_elev_t) < 7.0:
                return "insufficient_data", None

    # Spike: clear mid elevation, end well below peak, mostly recovered.
    if peak - base >= math.log(1.35) and peak - end >= math.log(1.28) and end - base <= 0.5 * (peak - base):
        oi = first_departure(lv, hi_log, max(1, nbase // 2))
        if oi is not None and oi <= peak_i:
            # Elevated run: readings above hi_log from oi until recovery.
            run = [k for k in range(oi, m) if lv[k] > hi_log]
            if run and len(run) >= 4 and ct[run[-1]] - ct[run[0]] >= 2.0 and confirm(oi):
                return "spike_recovery", onset_time(oi)

    # Persistent elevation at the end.
    if end - base >= math.log(1.15):
        oi = sustained_crossing(roll, base, end, 1)
        onset = onset_time(oi)
        # A kink (slope change) earlier than the level crossing wins: slow
        # rises depart long before they cross a level threshold. Extrapolate
        # the post-kink line back to the baseline level for the onset.
        lo_i = max(6, nbase)
        cands = [k for k in (kink_split(lv, ct, lo_i, m - 7), kink_split(cv, ct, lo_i, m - 7)) if k is not None]
        if cands:
            ki = min(cands, key=lambda k: ct[k])
            if ct[ki] < ct[oi]:
                post_span = ct[-1] - ct[ki]
                early = [lv[k] for k in range(ki, m) if ct[k] <= ct[ki] + 0.25 * post_span]
                frac = (median(early) - base) / (end - base) if early and end > base else 1.0
                if frac < 0.55:
                    # Gradual departure: extrapolate the early post-kink line
                    # back to the baseline level.
                    seg = [k for k in range(ki, m) if ct[k] <= ct[ki] + 0.35 * post_span]
                    if len(seg) < 5:
                        seg = list(range(ki, min(m, ki + 5)))
                    pt = [ct[k] for k in seg]
                    pv = [lv[k] for k in seg]
                    mt = sum(pt) / len(pt)
                    mv = sum(pv) / len(pv)
                    den = sum((x - mt) ** 2 for x in pt)
                    slope = sum((pt[k] - mt) * (pv[k] - mv) for k in range(len(pt))) / den if den > 0 else 0.0
                    if slope > 0:
                        t_cross = mt + (base - mv) / slope
                        t_cross = min(max(t_cross, ct[ki] - 8.0), ct[oi])
                        # Blend toward the level crossing as the early rise
                        # looks more step-like (frac near 1) than gradual.
                        onset = t_cross + frac * (ct[oi] - t_cross)
                    else:
                        onset = ct[ki]
                    oi = ki
        # Rise vs step: compare post-onset windows (skip any initial ramp),
        # plus the slope of the second half.
        t0 = ct[oi]
        span = ct[-1] - t0
        early_vals = [lv[k] for k in range(oi, m) if t0 + 0.10 * span <= ct[k] <= t0 + 0.30 * span]
        mid_vals = [lv[k] for k in range(oi, m) if t0 + 0.25 * span <= ct[k] <= t0 + 0.55 * span]
        late_vals = [lv[k] for k in range(oi, m) if ct[k] >= t0 + 0.75 * span]
        early_med = median(early_vals) if early_vals else lv[oi]
        mid_med = median(mid_vals) if mid_vals else lv[oi]
        late_med = median(late_vals) if late_vals else lv[-1]
        half_i = oi + (m - oi) // 2
        pt = ct[half_i:]
        pv = lv[half_i:]
        mt = sum(pt) / len(pt)
        mv = sum(pv) / len(pv)
        den = sum((x - mt) ** 2 for x in pt)
        slope = sum((pt[k] - mt) * (pv[k] - mv) for k in range(len(pt))) / den if den > 0 else 0.0
        rise_amt = slope * (pt[-1] - pt[0])
        if late_med - early_med >= math.log(1.25) or late_med - mid_med >= math.log(1.22) or rise_amt >= math.log(1.30):
            return "sustained_rise", min(max(onset, t[0]), t[-1])
        return "step_stable", min(max(onset, t[0]), t[-1])

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        if onset is not None:
            onset = round(float(onset), 4)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
