# vibration-trend-classification

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/wangningchong-web/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/wangningchong-web/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classifies a vibration amplitude time series into `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and
estimates the onset time of a change when one is present.

Approach (Python 3 standard library only, deterministic):

- Separate low inactive floor readings from active ones by the largest
  multiplicative gap in the sorted values, with an Otsu threshold on log
  values as fallback; a floor group of at most 3 readings is treated as
  isolated glitches (counted active, excluded from level statistics).
- Apply the insufficient_data rules first: fewer than 15 active readings,
  active span under 14 days, or a clear upward departure confined to the
  last 2–5 readings within a 7-day window.
- On the clean active series (log scale), compare robust median levels of
  the baseline segment, the final segment, and the peak rolling median to
  detect spikes (with recovery) and persistent elevations.
- Onset is the first sustained crossing of a level threshold after the last
  baseline dip, refined for slow rises by a linear+linear kink fit whose
  early post-kink line is extrapolated back to the baseline level; a
  departure across a long sampling gap places the onset mid-gap.
- Rise vs. step is decided by comparing early/middle/late post-onset
  window medians and the second-half slope.

## Run it

```sh
python3 main.py
```

Reads `.in` files from `MAKEFUN_INPUT_DIR` (default `/input`) and writes the
matching `.out` files to `MAKEFUN_OUTPUT_DIR` (default `/output`).
