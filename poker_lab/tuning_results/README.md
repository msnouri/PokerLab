# Automatic tuning runs

> **Historical results before v1.1.** T07 retains these original parameters. Its training used the earlier river calculation.
> See the [corrected evaluation](../library_results/v1.1/README.md). Use commit `bb0c46c` for the original code.

`pokerlab/tuning.py` searches fourteen numeric parameters of a heuristic
strategy (opening range, value threshold, bet size, bluff and continuation-bet
frequencies and so on, with bounds set by `SPACE` in the module). The paired
benchmark is the fitness function. Every candidate plays the same deals as the
starting strategy, from every seat, against the same opponents, so a score is a
paired difference in big blinds per 100 hands.

```bash
cd poker_lab
python -m pokerlab.tuning --base S55 --field mixed --workers 8            # S55_mixed_6max_100bb.json
python -m pokerlab.tuning --base S55 --ranges --field mixed --workers 8   # S55r_mixed_6max_100bb.json
```

## The search

Successive halving with local mutation. Round one scores the start and fifteen
mutated copies on 120 deals. Each later round keeps the best few (four, then
two), refills with smaller mutations of them and scores everyone on new deals:
12 candidates on 240 deals, 8 on 480, then 4 on 960. A deal is played once
from each of the six seats.

The best of many noisy scores is biased upward, so the winner is measured once
more on 2,000 held-out deals (12,000 hands for each side) that no round used,
and then on 1,000 deals against two other fields it never saw. Only those
numbers say whether tuning helped.

## Results (six-max, 100 bb, tuned against the mixed baseline field)

| Run | Held out, mixed field | Tight field | Aggressive field | Minutes |
|---|---|---|---|---|
| S55 | +16.9 ± 28.8 | −16.9 ± 35.8 | −18.4 ± 37.0 | 2.3 |
| S55 with range equity (T05) | **+30.9 ± 20.4** | +12.3 ± 25.3 | +0.6 ± 24.7 | 4.1 |

Big blinds per 100 hands against the starting strategy, with 95 % intervals.

The plain S55 search found nothing that held up. Its winner's held-out gain is
inside the noise and it scored below S55 against both unseen fields, which is
what an overfitted winner looks like.

The range-aware search did better. Its winner beat T05 by 30.9 ± 20.4 bb/100
on deals it had not seen, against the field it was tuned for, and did not
score worse against the other two fields. It is registered as **T07** with the
parameters copied from [`S55r_mixed_6max_100bb.json`](S55r_mixed_6max_100bb.json)
(`tests/test_tuning.py` checks they match). Compared with S55 it opens far
wider (the opening range sits at the top of its allowed range, 50 %), bets
about 1.26 times the pot instead of 0.69, bluffs less and bets for value with
less equity (0.63 instead of 0.74). Bigger value bets and fewer bluffs are the
usual answer to opponents who call too often, which suggests the mixed field
does. The library benchmark in
[`library_results/`](../library_results/README.md) shows how T07 does in the
other formats it was never tuned for.

## Tuning from the Agent Lab

**Edit ✎** in the lab opens the strategy editor. **Auto-tune** there runs a
shorter schedule (8 candidates on 40 deals, 6 on 80, 4 on 160, then 300
held-out deals) against the opponents at your current table, loads the winner
into the sliders and reports its held-out score. Small runs are noisy, which
the editor says when the score is not separable from zero.

## Scope

Simulated chips against named in-repository opponents. A tuned strategy is
fitted to its field. Nothing here is evidence about other opponents, people or
real-money games.
