# Part 3: Formation and Tempo

We checked whether teams give away a run or pass before the snap. We trained on past seasons and tested one season at a time from 2019–2025, starting with 2016–2018 as training data. That gave us 242,547 test plays. As in Parts 1 and 2, sacks and scrambles count as pass calls.

Our first logistic regression used down, distance, field position, time left in the game and half, score, timeouts, offense, home field, and playoff status. Adding **shotgun** and **no huddle** raised average AUC from **0.758 to 0.796**. Higher is better, and every test season improved. [AUC by season](auc_core_by_season.csv)

We then added formation, personnel, and defenders in the box. Complete data were available for 341,072 of 342,486 cleaned plays from 2016–2025. On the same 241,963 test plays, AUC rose from **0.796 to 0.815**. [AUC by season](auc_participation_by_season.csv) · [Data coverage](coverage_participation.csv)

## Biggest tells

These are the biggest pass-rate differences for plays on the same down and in the same season. [Full ranking with play counts](ranked_tells.csv)

| Tell | Pass rate change |
|---|---:|
| Shotgun formation | +48.3 percentage points |
| Shotgun flag in play-by-play | +44.6 points |
| Under center | −38.2 points |
| Six or fewer defenders in the box | +29.0 points |
| Pistol formation | −27.3 points |

No huddle had an **11.9-point pass-rate difference**. On first down, 64.9% of shotgun plays were passes versus 32.8% without shotgun. On third down, it was 87.8% versus 22.1%. [Shotgun by down](shotgun_pass_share_by_down.csv) · [No huddle by down](no_huddle_pass_share_by_down.csv)

## EPA when teams break the pattern

We used the formation data to compare shotgun runs with shotgun passes and under-center passes with under-center runs. We adjusted for down, distance, field position, score, quarter, offense, and season, as in Part 2. The combined row also adjusts for play type and formation; in the first two rows, play type is what we are comparing. The ranges are 95% confidence intervals grouped by game.

| Comparison | Plays that broke the pattern | EPA: pattern breaker | EPA: usual call | Adjusted EPA difference (95% interval) |
|---|---:|---:|---:|---:|
| Shotgun run vs. shotgun pass | 33,584 | +0.004 | +0.024 | **−0.056** (−0.068 to −0.045) |
| Under-center pass vs. under-center run | 24,595 | +0.121 | −0.016 | **+0.146** (+0.129 to +0.163) |
| Both looks together | 58,179 | +0.054 | +0.012 | **+0.044** (+0.034 to +0.055) |

Shotgun runs had lower EPA than shotgun passes, while under-center passes had higher EPA than under-center runs. The combined number hides this difference. This does not prove the play call caused the EPA change. [Full EPA results](tendency_breaker_epa.csv)

Data: [nflverse play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp) and [participation](https://github.com/nflverse/nflverse-data/releases/tag/pbp_participation). [Participation field descriptions](https://nflreadr.nflverse.com/articles/dictionary_participation.html). Participation data start in 2016; the source changed from NFL NextGenStats to FTN Data via nflverse in 2023 ([source notes](https://github.com/nflverse/nflreadr/blob/main/R/load_participation.R)).
