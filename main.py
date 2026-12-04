#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games under 25k visits likeliest to pass 100k in 30 days.

Method (fitted on the kit's 12 public practice snapshots, validated leave-one-snapshot-out):
  * Platform drift = median robust log-slope of games older than 90 days. It cleanly separates
    the four week kinds (none ~ -0.022, quiet ~ -0.008, normal ~ +0.002, viral ~ +0.027);
    a "none" week is answered with an empty list.
  * Each eligible game gets 56 features: robust log-linear level/slope of daily visits
    (spike days trimmed), recent slope, decline from peak, launch age, favorites rate and
    session length (staying-power proxies), distance to the 100k bar, and drift interactions.
  * Two linear models over those features are blended by within-snapshot rank percentile:
    a logistic breakout model (45%) and a ridge model of log visits added in 30 days (55%).
  * List length maximises the expected DCG score under independent Bernoulli breakout
    probabilities from the logistic model, clipped to the week kind's plausible range.
Reads /input/<id>.in, writes /output/<id>.out (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override).
"""
import json
import math
import os
import statistics
import sys

LOG_COEF = [-2.83041, 0.17381, 0.57518, -0.07544, 0.33302, 0.33028, -1.49914, -0.47348,
            0.33251, -0.76188, 0.1076, -0.17548, 0.19988, 0.20229, -0.26775, -0.39592,
            0.55272, -1.6052, 0.03407, 0.62412, 1.97438, -0.2123, -0.11412, 0.85216,
            0.75009, 0.1136, 1.784, 0.04351, -0.00562, -0.29331, 0.38475, 0.03412,
            -0.19375, -0.37556, -0.03473, 0.63937, 4.69326, 0.0226, -1.18864, -4.49113,
            0.09877, -0.21096, -0.02982, 0.22784, 0.00097, 0.60383, 0.29577, 1.30012,
            0.31975, 0.48391, 0.23456, 1.10526, 0.42947, 1.11931, 0.12984, -0.02671]
REG_COEF = [10.5903, 0.25171, 0.18212, -0.07307, 0.15979, -0.45339, 0.12271, 0.11526,
            0.04972, -0.03085, -0.04537, -0.20422, 0.18673, 0.15796, -0.25661, -0.09276,
            0.30367, -0.28268, -0.07441, 0.07591, 1.88671, 0.04623, 0.01856, -0.13064,
            0.22742, -0.01585, -0.8125, -0.00078, -0.004, -0.10225, 0.06892, 0.28372,
            -0.24586, -0.07304, 0.0284, 0.6484, 1.06363, 0.02445, 0.19071, 0.83661,
            -0.0409, -0.09538, -0.007, 0.22549, 0.01156, 0.0588, 0.07066, 0.42435,
            0.68369, 0.14635, 0.07764, -0.03233, 0.05844, 0.14608, 0.01444, -0.00494]


def robust_fit(daily):
    """Robust log-linear fit of daily visits: (slope/day, level at last day, residual sd)."""
    pts = [(j, math.log(x)) for j, x in enumerate(daily) if x > 0]
    if len(pts) < 3:
        return 0.0, float(daily[-1]) if daily else 0.0, 0.0
    cur = pts
    slope = level = resid = 0.0
    for _ in range(4):
        mx = sum(p[0] for p in cur) / len(cur)
        my = sum(p[1] for p in cur) / len(cur)
        den = sum((x - mx) ** 2 for x, y in cur)
        slope = sum((x - mx) * (y - my) for x, y in cur) / den if den else 0.0
        keep = [p for p in cur if abs(p[1] - (my + slope * (p[0] - mx))) < 0.55]
        if 3 <= len(keep) < len(cur):
            cur = keep
            continue
        level = math.exp(my + slope * (len(daily) - 1 - mx))
        resid = statistics.pstdev([y - (my + slope * (x - mx)) for x, y in cur]) if len(cur) > 2 else 0.0
        break
    return slope, level, resid


def slope_of(pts):
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(math.log(p[1]) for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (math.log(p[1]) - my) for p in pts) / den if den else 0.0


def features(game, drift, slope, level, resid):
    daily = game["daily_visits"]
    visits = game["visits"]
    age = game["days_since_release"]
    fav = game["favorites"] / max(1, visits)
    sess = game["avg_session_min"]
    lvl = max(level, 1.0)
    q = ((math.log(fav + 0.002) - math.log(0.05)) / 0.65
         + (math.log(sess) - math.log(13)) / 0.65) / 2
    need_day = (100000 - visits) / 30

    def proj(tau):
        s = max(min(slope, 0.22), -0.15)
        return lvl * sum(math.exp(s * tau * (1 - math.exp(-t / tau))) for t in range(1, 31))

    jump = 1.0
    for j, x in enumerate(daily):
        neigh = [daily[k] for k in (j - 1, j + 1) if 0 <= k < len(daily) and daily[k] > 0]
        if neigh and x > 0:
            jump = max(jump, x / max(neigh))
    nz = [(j, x) for j, x in enumerate(daily) if x > 0]
    slope5 = slope_of(nz[-5:])
    peak = max(daily) if daily else 0
    peak_day = max(range(len(daily)), key=lambda j: daily[j]) if daily else 0
    last3med = statistics.median(daily[-3:]) if len(daily) >= 3 else (daily[-1] if daily else 0)
    decline = math.log(max(last3med, 1) / max(peak, 1))
    mono = (sum(1 for a, b in zip(nz, nz[1:]) if b[1] >= a[1]) / max(1, len(nz) - 1)) if nz else 0.0
    young = 1 if age <= 6 else 0
    return [
        1, math.log(lvl / 300), max(0, math.log(lvl / 600)),
        slope * 10, max(0, slope - 0.03) * 10, max(0, slope - 0.09) * 10,
        max(0, slope - 0.15) * 10, min(slope, 0) * 10,
        q, max(0, q - 0.5), min(q, 0),
        math.log(need_day / lvl), math.log(proj(12) / (100000 - visits)),
        math.log(proj(25) / (100000 - visits)),
        1 if age <= 2 else 0, young, 1 if age > 40 else 0, 1 if age > 60 else 0,
        math.log(age),
        drift * 40, drift * 40 * max(0, slope - 0.06) * 10 / 4,
        drift * 40 * math.log(lvl / 300) / 2,
        math.log(jump), resid * 2,
        young * q, young * math.log(lvl / 600),
        max(0, 0.03 - abs(slope)) * 10 * max(0, math.log(lvl / 500)),
        math.log(visits / 5000),
        slope5 * 10, max(0, slope5 - 0.05) * 10, min(slope5, 0) * 10,
        decline, max(0, -decline - 0.3),
        (len(daily) - 1 - peak_day) / 7,
        math.log(max(last3med, 1) / 300),
        math.log(lvl / max(last3med, 1)),
        -max(0, math.log(lvl / 1400)) * 2,
        -(math.log(lvl / 900) ** 2),
        max(0, math.log(peak / lvl) - 0.5),
        (1 if age <= 3 else 0) * max(0, math.log(lvl / 1400)),
        (1 if age <= 3 else 0) * math.log(lvl / 900),
        (slope - drift) * 10, (slope5 - drift) * 10,
        q * max(0, slope - 0.05) * 10, q * math.log(lvl / 600),
        math.log(fav + 0.002), math.log(sess),
        mono, math.log(max(daily[-1], 1) / lvl) if daily else 0.0,
        1 if 14 <= age <= 40 else 0, 1 if age > 50 else 0,
        max(0, slope - 0.05) * 10 * math.log(lvl / 300),
        drift * 40 * q, drift * 40 * young,
        slope5 * 10 * math.log(lvl / 300),
        math.log(max(last3med, 1) / max(1.0, need_day)),
    ]


def rank_percentiles(scores):
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    out = [0.0] * len(scores)
    for rank, i in enumerate(order):
        out[i] = rank / max(1, len(scores) - 1)
    return out


def best_k(probs_ranked, lo, hi):
    """k in [lo, hi] maximising expected DCG score, breakouts ~ independent Bernoulli(probs)."""
    weights = [1 / math.log2(i + 2) for i in range(10)]
    denom = {(k, t): sum(weights[:max(k, min(t, 10))]) for k in range(11) for t in range(21)}
    hi = min(hi, len(probs_ranked))
    lo = min(lo, hi)
    # Distribution of breakouts below the top 10, lumped at 10 (more never changes the score).
    rest = [1.0] + [0.0] * 10
    for p in probs_ranked[10:]:
        nxt = [0.0] * 11
        for t, prob in enumerate(rest):
            nxt[t] += prob * (1 - p)
            nxt[min(t + 1, 10)] += prob * p
        rest = nxt
    best, best_value = lo, -1.0
    for k in range(lo, hi + 1):
        value = 0.0
        for mask in range(1 << k):
            prob, gain, hits = 1.0, 0.0, 0
            for i in range(k):
                if mask >> i & 1:
                    prob *= probs_ranked[i]
                    gain += weights[i]
                    hits += 1
                else:
                    prob *= 1 - probs_ranked[i]
            if prob == 0.0 or gain == 0.0:
                continue
            for extra, p_rest in enumerate(rest):
                total = hits + extra
                if total == 0 or p_rest == 0.0:
                    continue
                value += prob * p_rest * gain / denom[(k, total)]
        if value > best_value:
            best, best_value = k, value
    return best


def rank_snapshot(snapshot):
    games = snapshot["games"]
    fits = {g["id"]: robust_fit(g["daily_visits"]) for g in games}
    old_slopes = [fits[g["id"]][0] for g in games if g["days_since_release"] > 90]
    drift = statistics.median(old_slopes) if old_slopes else 0.0
    if drift < -0.0155:
        return []  # a week where nothing breaks out: only the empty list scores
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    log_scores, reg_scores = [], []
    for g in eligible:
        slope, level, resid = fits[g["id"]]
        feats = features(g, drift, slope, level, resid)
        log_scores.append(sum(c * x for c, x in zip(LOG_COEF, feats)))
        reg_scores.append(sum(c * x for c, x in zip(REG_COEF, feats)))
    log_rank = rank_percentiles(log_scores)
    reg_rank = rank_percentiles(reg_scores)
    order = sorted(range(len(eligible)),
                   key=lambda i: -(0.45 * log_rank[i] + 0.55 * reg_rank[i]))
    probs = [1 / (1 + math.exp(-max(-30.0, min(30.0, log_scores[i])))) for i in order]
    if drift > 0.015:
        lo, hi = 8, 10
    elif drift > -0.002:
        lo, hi = 3, 8
    else:
        lo, hi = 2, 5
    k = best_k(probs, lo, hi)
    return [eligible[i]["id"] for i in order[:k]]


def main():
    if len(sys.argv) >= 3:
        pairs = [(sys.argv[1], sys.argv[2])]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        pairs = [(os.path.join(in_dir, name),
                  os.path.join(out_dir, name[:-3] + ".out"))
                 for name in sorted(os.listdir(in_dir)) if name.endswith(".in")]
    for in_path, out_path in pairs:
        with open(in_path, encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        answer = {"ranked": rank_snapshot(snapshot)}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
