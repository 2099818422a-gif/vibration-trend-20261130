# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20 USDC, winner-take-all).

`main.py` (Python 3.13, standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from
`$MAKEFUN_INPUT_DIR/<id>.in` and writes
`{"label": ..., "onset_time": ...}` to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`.

Approach: split off low inactive (floor) readings at the largest
log-gap with time-structure validation; remove isolated glitches
(immediate neighbours normal); enforce rules A/B/C
(insufficient data); detect a spike (peak returning toward baseline,
sustained, not a restart transient after a data gap); otherwise test
the best single split on binned log-levels for significance on raw
values, then discriminate step vs rise by the slope of the
post-departure tail (plus a total-gain test on long spans). Onsets are
refined by prefix-sum grid search over flat-ramp-flat (step),
flat-then-linear in log and in value (rise), and flat-bump-flat
(spike) models, with winsorized log values.
