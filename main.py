#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads a JSON line {"timestamps": [...], "values": [...]} from
$MAKEFUN_INPUT_DIR/<id>.in, writes {"label": ..., "onset_time": ...}
to $MAKEFUN_OUTPUT_DIR/<id>.out.  Python 3.13 standard library only.
"""
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# ---------------------------------------------------------------- utilities

def median(xs):
    return statistics.median(xs)


def winsorize(xs, lo, hi):
    return [lo if x < lo else (hi if x > hi else x) for x in xs]


# ---------------------------------------------------------------- floor split

def _blocks(labels):
    """Run-length blocks of a boolean label list (time sorted)."""
    out = []
    cur = labels[0]
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            out.append((cur, start, i - 1))
            cur = labels[i]
            start = i
    out.append((cur, start, len(labels) - 1))
    return out


def find_floor(t, v):
    """Return threshold separating low inactive (floor) readings, or None.

    The floor is the lowest cluster, split off at the largest log-gap.
    The split is accepted only if the time structure fits inactivity
    (interleaved with active readings, or a block the active level
    returns from / ends at / starts after with too short a span).
    A time-separated split that looks like a genuine step is rejected
    and the search continues at smaller gaps.
    """
    n = len(v)
    if n < 4:
        return None
    sv = sorted(v)
    # candidate gaps: (ratio, k); need >=2 readings below and >=10% above
    cands = []
    for k in range(n - 1):
        if sv[k] <= 0:
            continue
        if k + 1 < 2 or (n - k - 1) < max(5, n // 10):
            continue
        r = sv[k + 1] / sv[k]
        if r >= 1.5:
            cands.append((r, k))
    cands.sort(key=lambda c: -c[0])
    # median sampling gap
    diffs = sorted(t[i + 1] - t[i] for i in range(n - 1))
    g = diffs[len(diffs) // 2] if diffs else 1.0
    for ratio, k in cands:
        thr = math.sqrt(sv[k] * sv[k + 1])
        low = [i for i in range(n) if v[i] < thr]
        high = [i for i in range(n) if v[i] >= thr]
        if len(low) < 2 or len(high) < 5:
            continue
        lv = sorted(v[i] for i in low)
        if len(lv) >= 4 and lv[-1] / lv[0] > 6.0:
            continue  # low cluster is a mixture, not one floor level
        lt = [t[i] for i in low]
        ht = [t[i] for i in high]
        # median distance from a low reading to the nearest high reading
        ds = []
        hi_sorted = sorted(ht)
        import bisect
        for x in lt:
            j = bisect.bisect_left(hi_sorted, x)
            best = 1e18
            if j < len(hi_sorted):
                best = min(best, hi_sorted[j] - x)
            if j > 0:
                best = min(best, x - hi_sorted[j - 1])
            ds.append(best)
        d_med = median(ds)
        if d_med <= max(4.0, 3.0 * g):
            return thr  # interleaved: floor readings among active ones
        # block structure
        order = sorted(range(n), key=lambda i: t[i])
        labs = [v[i] < thr for i in order]
        blks = _blocks(labs)
        h_blks = [b for b in blks if not b[0]]
        l_blks = [b for b in blks if b[0]]
        t_sorted = [t[i] for i in order]
        v_sorted = [v[i] for i in order]
        if len(l_blks) == 1 and len(h_blks) == 1:
            lb = l_blks[0]
            if lb[2] < h_blks[0][1]:
                # low block strictly before the high block
                hspan = t_sorted[h_blks[0][2]] - t_sorted[h_blks[0][1]]
                lspan = t_sorted[lb[2]] - t_sorted[lb[1]]
                if hspan < 14 or len(low) < 6 or lspan < 10 or ratio >= 6.0:
                    return thr
                continue  # looks like a step: keep looking for a floor
            return thr  # low block at the end: sensor went inactive
        if len(l_blks) == 1 and len(h_blks) == 2:
            return thr  # inactive stretch between active stretches
        if len(h_blks) == 1 and len(l_blks) == 2:
            # spike (baseline before and after one elevation) vs floor
            # before and after one short active stretch
            hlev = median([v_sorted[i] for i in range(h_blks[0][1], h_blks[0][2] + 1)])
            llev = median([v_sorted[i] for i in range(n) if labs[i]])
            if hlev / llev >= 5.0:
                return thr
            if hlev / llev <= 3.0:
                continue  # spike pattern, not a floor
            return thr if llev < 0.2 else None
        if len(h_blks) >= 2:
            return thr  # active data in >=2 stretches: low blocks are inactive
        return thr
    return None


# ---------------------------------------------------------------- glitches

def find_glitches(t, v, active):
    """Isolated high readings among the active set -> set of indices.

    O(n*w) with a sliding +-5 day window (w = readings in the window),
    so dense inputs stay fast.  A reading is a glitch when it exceeds
    3x the local median and both immediate neighbours in the active
    list are normal: a real spike is a contiguous block, so a spike
    reading always has an elevated immediate neighbour.
    """
    import bisect
    out = set()
    act = sorted(active)
    m = len(act)
    if m < 5:
        return out
    # sliding window of values within +-5 days, kept sorted
    win = []
    lo_i = 0
    hi_i = 0
    for pos, i in enumerate(act):
        tt, vv = t[i], v[i]
        while hi_i < m and t[act[hi_i]] <= tt + 5.0:
            bisect.insort(win, v[act[hi_i]])
            hi_i += 1
        while lo_i < m and t[act[lo_i]] < tt - 5.0:
            j = bisect.bisect_left(win, v[act[lo_i]])
            if j < len(win) and win[j] == v[act[lo_i]]:
                win.pop(j)
            lo_i += 1
        # window holds readings in [tt-5, tt+5]; drop self for the median
        k = bisect.bisect_left(win, vv)
        if k < len(win) and win[k] == vv:
            win.pop(k)
        if len(win) < 3:
            bisect.insort(win, vv)
            continue
        med = median(win)
        bisect.insort(win, vv)
        if vv > 3.0 * med:
            prev_v = v[act[pos - 1]] if pos > 0 else None
            next_v = v[act[pos + 1]] if pos < m - 1 else None
            if (prev_v is not None and prev_v > 2.0 * med) or \
                    (next_v is not None and next_v > 2.0 * med):
                continue
            out.add(i)
    return out


# ---------------------------------------------------------------- trajectory

def binned_levels(t, v, idx, span):
    """Median log level per time bin; returns (centers, levels)."""
    if not idx:
        return [], []
    w = span / 30.0
    if w < 2.0:
        w = 2.0
    elif w > 10.0:
        w = 10.0
    t0 = t[idx[0]]
    bins = {}
    for i in idx:
        b = int((t[i] - t0) // w)
        bins.setdefault(b, []).append(math.log(v[i]))
    centers = []
    levels = []
    for b in sorted(bins):
        xs = bins[b]
        if len(xs) >= 3:
            centers.append(t0 + (b + 0.5) * w)
            levels.append(median(xs))
        elif len(xs) == 2:
            # glitches only go up: the min is the safe estimate
            centers.append(t0 + (b + 0.5) * w)
            levels.append(min(xs))
    return centers, levels


def lin_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


# ------------------------------------------------------- onset refinement
# Prefix sums over winsorized log values let every candidate model be
# scored in O(1).  Models: step (flat-ramp-flat), rise (flat then
# linear), spike (flat-bump-flat).

class Prefix:
    def __init__(self, t, x):
        self.t = t
        self.n = len(t)
        self.sx = [0.0]
        self.sxx = [0.0]
        self.st = [0.0]
        self.stt = [0.0]
        self.sxt = [0.0]
        for ti, xi in zip(t, x):
            self.sx.append(self.sx[-1] + xi)
            self.sxx.append(self.sxx[-1] + xi * xi)
            self.st.append(self.st[-1] + ti)
            self.stt.append(self.stt[-1] + ti * ti)
            self.sxt.append(self.sxt[-1] + xi * ti)

    def _seg(self, a, b):
        """Sums over indices [a, b)."""
        return (self.sx[b] - self.sx[a], self.sxx[b] - self.sxx[a],
                self.st[b] - self.st[a], self.stt[b] - self.stt[a],
                self.sxt[b] - self.sxt[a], b - a)

    def sse_const(self, a, b, mu=None):
        sx, sxx, _, _, _, cnt = self._seg(a, b)
        if cnt == 0:
            return 0.0
        if mu is None:
            mu = sx / cnt
        return sxx - 2 * mu * sx + cnt * mu * mu

    def sse_line_through(self, a, b, t0, y0):
        """SSE of y = y0 + s*(t-t0) with best s, over [a, b)."""
        sx, sxx, st, stt, sxt, cnt = self._seg(a, b)
        if cnt == 0:
            return 0.0
        # u = t - t0
        su = st - cnt * t0
        suu = stt - 2 * t0 * st + cnt * t0 * t0
        syu = sxt - t0 * sx
        # residual r = (x - y0) - s*u ; s = sum((x-y0)*u)/sum(u^2)
        sxy = syu - y0 * su
        syy = sxx - 2 * y0 * sx + cnt * y0 * y0
        if suu <= 0:
            return syy
        s = sxy / suu
        return syy - s * sxy

    def sse_ramp(self, a, b, tau, dur, y0, y1):
        """SSE of a linear ramp from y0 at tau to y1 at tau+dur."""
        if dur <= 0:
            return self.sse_const(a, b, (y0 + y1) / 2.0)
        sx, sxx, st, stt, sxt, cnt = self._seg(a, b)
        if cnt == 0:
            return 0.0
        # value = y0 + (y1-y0)*(t-tau)/dur = A + B*t
        B = (y1 - y0) / dur
        A = y0 - B * tau
        return (sxx - 2 * A * sx - 2 * B * sxt + cnt * A * A
                + 2 * A * B * st + B * B * stt)


def _cand_times(ts, lo, hi, max_n=200):
    cand = [x for x in ts if lo <= x <= hi]
    if len(cand) > max_n:
        step = len(cand) / float(max_n)
        cand = [cand[int(k * step)] for k in range(max_n)]
    return cand


def _huber_sse(t, x, pred, delta=0.3):
    tot = 0.0
    for ti, xi in zip(t, x):
        r = xi - pred(ti)
        a = abs(r)
        tot += (0.5 * r * r if a <= delta else delta * (a - 0.5 * delta))
    return tot


def refine_step(t, x, lo, hi):
    """Flat -> ramp -> flat. Returns (tau, huber)."""
    import bisect
    n = len(t)
    pre = Prefix(t, x)
    scored = []
    for tau in _cand_times(t, lo, hi):
        a = bisect.bisect_left(t, tau)
        l0 = pre.sx[a] / a if a else x[0]
        for dur in (0.0, 1.0, 2.0, 4.0, 7.0, 12.0, 20.0):
            b = bisect.bisect_left(t, tau + dur)
            l1 = (pre.sx[n] - pre.sx[b]) / (n - b) if n > b else x[-1]
            sse = pre.sse_const(0, a, l0)
            sse += pre.sse_ramp(a, b, tau, dur, l0, l1)
            sse += pre.sse_const(b, n, l1)
            scored.append((sse, tau, dur, l0, l1))
    scored.sort(key=lambda z: z[0])
    best = None
    for _, tau, dur, l0, l1 in scored[:5]:
        def pred(ti, tau=tau, dur=dur, l0=l0, l1=l1):
            if ti < tau:
                return l0
            if dur <= 0 or ti >= tau + dur:
                return l1
            return l0 + (l1 - l0) * (ti - tau) / dur
        h = _huber_sse(t, x, pred)
        if best is None or h < best[1]:
            best = (tau, h)
    return best


def refine_rise(t, x, lo, hi):
    """Flat -> linear (log space). Returns (tau, huber)."""
    import bisect
    n = len(t)
    pre = Prefix(t, x)
    scored = []
    for tau in _cand_times(t, lo, hi):
        a = bisect.bisect_left(t, tau)
        l0 = pre.sx[a] / a if a else x[0]
        sse = pre.sse_const(0, a, l0)
        sse += pre.sse_line_through(a, n, tau, l0)
        scored.append((sse, tau, l0))
    scored.sort(key=lambda z: z[0])
    return scored[0][1], scored[0][0]


def refine_rise2(t, x, lo, hi):
    """Flat -> linear in VALUE (log of a linear ramp). Returns (tau, huber).
    The rise may be linear in value, which is concave in log space; the
    log-linear model then misplaces the onset.  Score in log space so
    multiplicative noise is handled the same way."""
    import bisect
    n = len(t)
    pre = Prefix(t, x)
    # values in the original (value) space: exp(x) since x is log
    scored = []
    for tau in _cand_times(t, lo, hi):
        a = bisect.bisect_left(t, tau)
        l0 = pre.sx[a] / a if a else x[0]
        # fit slope s in value space: v = B0 + s*(t-tau), B0 = exp(l0)
        B0 = math.exp(l0)
        num = 0.0
        den = 0.0
        for ti, xi in zip(t, x):
            if ti >= tau:
                u = ti - tau
                num += (math.exp(xi) - B0) * u
                den += u * u
        s = num / den if den > 0 else 0.0
        if s < 0:
            s = 0.0
        def pred(ti, tau=tau, B0=B0, s=s):
            if ti < tau:
                return math.log(B0)
            return math.log(B0 + s * (ti - tau))
        h = _huber_sse(t, x, pred)
        scored.append((h, tau))
    scored.sort(key=lambda z: z[0])
    return scored[0][1], scored[0][0]


def refine_spike(t, x, lo, hi):
    """Flat, bump, flat. Returns (tau, huber)."""
    import bisect
    n = len(t)
    pre = Prefix(t, x)
    scored = []
    for tau in _cand_times(t, lo, hi):
        a = bisect.bisect_left(t, tau)
        for dur in (2.0, 4.0, 7.0, 12.0, 20.0, 30.0):
            b = bisect.bisect_left(t, tau + dur)
            if b - a < 2 or n - b < 3:
                continue
            l0 = (pre.sx[a] + (pre.sx[n] - pre.sx[b])) / (a + (n - b))
            l1 = (pre.sx[b] - pre.sx[a]) / (b - a)
            sse = pre.sse_const(0, a, l0)
            sse += pre.sse_const(a, b, l1)
            sse += pre.sse_const(b, n, l0)
            scored.append((sse, tau, dur, l0, l1))
    scored.sort(key=lambda z: z[0])
    best = None
    for _, tau, dur, l0, l1 in scored[:5]:
        def pred(ti, tau=tau, dur=dur, l0=l0, l1=l1):
            return l1 if tau <= ti < tau + dur else l0
        h = _huber_sse(t, x, pred)
        if best is None or h < best[1]:
            best = (tau, h)
    return best


# ------------------------------------------------------------------- solve

def solve(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    # pre-check: a very tight low cluster (floor) plus only a few
    # consistent high readings -> too few active readings (rule A).
    # The low cluster must be tight like a floor level, so a real
    # baseline (which wanders) plus a spike does not trigger this.
    sv = sorted(v)
    best_gap = (0.0, -1)
    for k in range(n - 1):
        if sv[k] <= 0:
            continue
        r = sv[k + 1] / sv[k]
        if r > best_gap[0]:
            best_gap = (r, k)
    if best_gap[1] >= 0:
        r, k = best_gap
        n_hi = n - k - 1
        if r >= 3.0 and 2 <= n_hi < 15 and k + 1 >= n // 2:
            lo = sv[:k + 1]
            hi = sv[k + 1:]
            if lo[-1] / lo[0] <= 1.8 and hi[-1] / hi[0] <= 2.5:
                return "insufficient_data", None
    thr = find_floor(t, v)
    if thr is None:
        active = list(range(n))
    else:
        active = [i for i in range(n) if v[i] >= thr]
    glitch = find_glitches(t, v, active)
    clean = [i for i in active if i not in glitch]
    if len(active) < 15:
        return "insufficient_data", None
    t_first = t[active[0]]
    t_last = t[active[-1]]
    if t_last - t_first < 14.0:
        return "insufficient_data", None
    if len(clean) < 8:
        clean = active
    span = t_last - t_first
    centers, levels = binned_levels(t, v, clean, span)
    nb = len(levels)
    if nb < 4:
        return "no_change", None
    diffs = [abs(levels[i + 1] - levels[i]) for i in range(nb - 1)]
    sig = median(diffs) / 0.6745 if diffs else 0.1
    if sig < 0.03:
        sig = 0.03
    thresh = max(0.15, 2.5 * sig)
    # raw log values of clean active readings, for significance tests
    cx_all = [math.log(v[i]) for i in clean]
    ct_all = [t[i] for i in clean]
    raw_sig = median([abs(cx_all[i + 1] - cx_all[i])
                      for i in range(len(cx_all) - 1)]) / 0.6745 \
        if len(cx_all) > 1 else 0.1
    if raw_sig < 0.03:
        raw_sig = 0.03
    # --- rule C first: a clear upward departure only at the very end -----
    # Baseline from bins in the first 70% of the span; scan the tail.
    # baseline from the bins just before the tail (drift-aware), not
    # the whole first 70%: a drifted baseline must not count as elevated
    base_c = median([lv for c, lv in zip(centers, levels)
                     if c < t_first + 0.7 * span]) if nb >= 4 else None
    if base_c is not None:
        tail_start = t_first + 0.8 * span
        tail_idx = [i for i in clean if t[i] >= tail_start]
        if tail_idx:
            e_thr = base_c + max(0.2, thresh)
            elev_c = [i for i in tail_idx if math.log(v[i]) > e_thr]
            if 2 <= len(elev_c) <= 5:
                after = [i for i in clean if t[i] >= t[elev_c[0]]]
                n_e = len([i for i in after if math.log(v[i]) > e_thr])
                pre_c = [i for i in clean if t[i] < t[elev_c[0]]]
                if n_e == len(after) and pre_c:
                    early = median(levels[:3])
                    if abs(median([math.log(v[i]) for i in elev_c]) - early) > 0.2:
                        dur_c = t_last - 0.5 * (t[pre_c[-1]] + t[elev_c[0]])
                        if dur_c < 7.0:
                            return "insufficient_data", None
    # --- spike check first: a peak that returns toward baseline ----------
    pk = max(range(nb), key=lambda i: levels[i])
    if 0 < pk < nb - 1:
        outside = levels[:max(0, pk - 1)] + levels[pk + 2:]
        if len(outside) >= 3:
            base = median(outside)
            peak = levels[pk]
            final = median(levels[-2:])
            pk_thr = min(0.4, max(0.25, 2.5 * sig))
            if peak - base > pk_thr \
                    and final - base < 0.5 * (peak - base):
                # sustained elevation? >=3 raw readings above base+thresh
                # spanning >=2 days, near the peak
                elev = [i for i in clean
                        if math.log(v[i]) > base + thresh
                        and abs(t[i] - centers[pk]) <= 15.0]
                if len(elev) >= 3:
                    tt = [t[i] for i in elev]
                    # a restart transient follows a long gap with no
                    # readings at all; a real spike is preceded by
                    # active baseline readings
                    first_e = min(tt)
                    prev_all = [tj for tj in t if tj < first_e]
                    gap_before = first_e - prev_all[-1] if prev_all else 0.0
                    if gap_before > 10.0:
                        pass
                    elif max(tt) - min(tt) >= 1.0:
                        lo = max(t_first, centers[pk] - 20.0)
                        hi = min(t_last, centers[pk] + 20.0)
                        tau, _ = refine_spike(ct_all, _wins(cx_all), lo, hi)
                        return "spike_recovery", min(max(tau, t_first), t_last)
    # --- best single split on bins, significance tested on raw values -----
    best = None
    for s in range(2, nb - 1):
        pre = median(levels[:s])
        post = median(levels[s:])
        d = abs(post - pre)
        if best is None or d > best[0]:
            best = (d, s, pre, post)
    if best is None:
        return "no_change", None
    d, s, pre, post = best
    tau_bin = centers[s]
    # raw significance: median log before vs after tau_bin
    pre_raw = [cx_all[i] for i in range(len(ct_all)) if ct_all[i] < tau_bin]
    post_raw = [cx_all[i] for i in range(len(ct_all)) if ct_all[i] >= tau_bin]
    if len(pre_raw) < 5 or len(post_raw) < 3:
        return "no_change", None
    draw = median(post_raw) - median(pre_raw)
    neff_pre = max(3.0, len(pre_raw) / 3.0)
    neff_post = max(3.0, len(post_raw) / 3.0)
    se = 1.25 * raw_sig * math.sqrt(1.0 / neff_pre + 1.0 / neff_post)
    if draw <= max(0.12, 2.5 * se) or draw <= 0:
        return "no_change", None
    base = median(pre_raw)
    # --- departure bin ------------------------------------------------------
    dep = None
    for i in range(nb):
        if levels[i] - base > thresh:
            nxt = levels[i:i + 3]
            if len(nxt) >= 2 and median(nxt) - base > thresh * 0.8:
                dep = i
                break
    if dep is None:
        dep = s
    dep_t = centers[dep]
    # --- rule C: departure only at the very end ------------------------------
    elev_thr = base + max(0.2, thresh)
    tail = [i for i in active if t[i] >= dep_t]
    pre_act = [i for i in active if t[i] < dep_t]
    if pre_act and tail:
        elev = [i for i in tail if math.log(v[i]) > elev_thr]
        after_first = [i for i in tail if elev and t[i] >= t[elev[0]]]
        n_elev_after = len([i for i in after_first
                            if math.log(v[i]) > elev_thr])
        if 2 <= len(elev) <= 5 and n_elev_after == len(after_first) \
                and len(after_first) <= 6:
            t_pre = t[pre_act[-1]]
            dur = t_last - 0.5 * (t_pre + t[elev[0]])
            if dur < 7.0:
                return "insufficient_data", None
    # --- step vs rise: slope of the post-departure tail --------------------
    # A step is flat after its ramp; a rise keeps climbing.  Fit a line
    # to the bins in the last part of the post-departure segment (past
    # any ramp) and test the slope against the largest plausible drift.
    post_c = centers[dep:]
    post_l = levels[dep:]
    cut = dep_t + max(7.0, 0.25 * (t_last - dep_t))
    tc = [c for c, l in zip(post_c, post_l) if c >= cut]
    tl = [l for c, l in zip(post_c, post_l) if c >= cut]
    if len(tc) < 3:
        tc, tl = post_c, post_l
    slope_tail = lin_slope(tc, tl) if len(tc) >= 2 else 0.0
    # a long value-linear rise has a tiny log tail slope (rate/value),
    # so also test the total post-departure gain: a step is flat after
    # its ramp, a rise keeps gaining from its first to its last bin
    _first = median(post_l[:3]) if len(post_l) >= 3 else post_l[0]
    _last = median(post_l[-3:]) if len(post_l) >= 3 else post_l[-1]
    post_gain = _last - _first
    # the gain test only matters on long spans, where a value-linear
    # rise has a tiny log tail slope; on short spans it misfires on
    # steps whose post level wanders
    gain_rise = span > 200.0 and post_gain > max(0.35, 3.0 * sig)
    shape = "sustained_rise" if (slope_tail > 0.010 or gain_rise) \
        else "step_stable"
    # --- onset refinement ------------------------------------------------------
    # wide window: a gradual rise may start well before the first bin
    # that clearly exceeds the departure threshold
    lo = max(t_first, dep_t - 25.0)
    hi = min(t_last, dep_t + 10.0)
    cxw = _wins(cx_all)
    # cap the refine workload for dense inputs (the onset grid is
    # capped at 200 candidates anyway; 2000 points resolve it)
    if len(ct_all) > 2000:
        step = len(ct_all) / 2000.0
        keep = [int(k * step) for k in range(2000)]
        ct_all = [ct_all[j] for j in keep]
        cxw = [cxw[j] for j in keep]
    if shape == "step_stable":
        tau, _ = refine_step(ct_all, cxw, lo, hi)
    else:
        tau1, h1 = refine_rise(ct_all, cxw, lo, hi)
        tau2, h2 = refine_rise2(ct_all, cxw, lo, hi)
        tau = tau1 if h1 <= h2 else tau2
    if tau < t_first:
        tau = t_first
    if tau > t_last:
        tau = t_last
    return shape, tau


def _wins(cx):
    med_all = median(cx)
    mad = median([abs(x - med_all) for x in cx]) or 0.1
    return winsorize(cx, med_all - 6 * mad, med_all + 6 * mad)


# --------------------------------------------------------------------- main

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    for fname in files:
        stem = fname[:-3]
        with open(os.path.join(in_dir, fname), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        t = data["timestamps"]
        v = data["values"]
        label, onset = solve(t, v)
        out = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
