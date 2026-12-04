# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/janzen-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/janzen-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Offline Python program for the make.fun bounty above. It reads one snapshot of Roblox game
records from `/input/<id>.in` and writes a ranked shortlist of at most 10 game ids under
25,000 visits to `/output/<id>.out`: the games likeliest to pass 100,000 visits within
30 days, likeliest first.

## How it works

- **Week kind from platform drift.** The median robust log-slope of games older than
  90 days separates the simulated week kinds (none ≈ −0.022/day, quiet ≈ −0.008,
  normal ≈ +0.002, viral ≈ +0.027). A week where nothing breaks out is answered
  with an empty list, the only answer that scores there.
- **Per-game features.** A spike-trimmed log-linear fit of the 14 daily counts gives
  level and growth slope; recent slope, decline from peak, launch age, favorites rate
  and session length (staying-power proxies), distance to the 100,000 bar, and drift
  interactions complete 56 features. One-day spikes and fading launches are discounted;
  steady growers and strong new launches are favoured.
- **Two blended models.** A logistic breakout model and a ridge model of log visits
  added over 30 days, both fitted on the kit's 12 public practice snapshots, are
  blended by within-snapshot rank percentile (45/55).
- **List length.** Chosen to maximise the expected DCG score under the logistic
  model's breakout probabilities, clipped to the week kind's plausible range
  (quiet 2–5, normal 3–8, viral 8–10).

Leave-one-snapshot-out on the practice snapshots: mean score ≈ 0.65 on breakout weeks,
empty lists on all three no-breakout weeks. Local dev grade: 11 of 13 examples passed.

## Run

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.in out.out
```

No network, no dependencies beyond the Python 3.13 standard library, deterministic.
