# CS445-Final-Project---NFL-
Final project for CS445. Does predictable NFL play calling hurt offensive EPA?

## Data
From nflverse (https://github.com/nflverse/nflverse-data/releases)
- Play-by-play, 1999-2025: 27 parquet files, 1,279,628 plays, 372 columns
- Participation, 2016-2025: 10 parquet files, 478,989 plays (formation, personnel, defenders in box)

## Running
Run these from the repo folder on namenode (atlanta for these examples)  with the cluster up.

```
bash scripts/get_data.sh
unset PYTHONPATH
spark-submit --master spark://atlanta.cs.colostate.edu:30136 src/clean_pbp.py /nfl/pbp /nfl/clean 2>/dev/null
spark-submit --master spark://atlanta.cs.colostate.edu:30136 src/join_participation.py /nfl/clean /nfl/participation /nfl/clean_part 2>/dev/null
spark-submit --master spark://atlanta.cs.colostate.edu:30136 --driver-memory 4g --executor-memory 2g src/train_model.py /nfl/clean /nfl/p_pass_model 2>/dev/null
```

`clean_pbp.py` keeps run and pass plays and drops penalties that wiped out the play, special teams, kneels, spikes,
two point tries, aborted snaps, plays missing down/distance/yardline/EPA, and duplicates. Output is /nfl/clean
(903,663 plays, split by season).

`is_pass` is the called play, so it's 1 for any QB dropback. That includes sacks and scrambles, even though the data
lists scrambles as play_type run. `is_scramble` is there if we want to rerun things without scrambles.

`join_participation.py` adds formation, number of RB/TE/WR, defenders in the box, and number of DBs to the 2016-2025
plays. Formation names changed in 2023 so they're grouped into shotgun, under_center, pistol, and other. Only pre-snap
columns are used (no pass rushers, pressure, routes, or coverage). Output is /nfl/clean_part (342,498 plays).

`train_model.py` is part 1. For each season from 2005 to 2025 it trains on every earlier season and predicts that
season, so every p_pass comes from a model that never saw the play. It tunes logistic regression and random forest on
1999-2004 only, compares them to two simple baselines (league pass rate, and pass rate by down and distance) and to
nflverse's xpass, and uses whichever model has the lower log loss for p_pass. Shotgun and no_huddle are not features
here since part 3 tests those.

Outputs:
- /nfl/p_pass_model: every 2005-2025 play with p_pass, p_actual (chance of the call that was made), surprise
  (1 - p_actual), surprising (1 if p_actual < 0.5), EPA, and the situation columns. Split by season.
- /nfl/p_pass_model_metrics: log loss, Brier score and AUC per season for both models (csv)
- /nfl/p_pass_model_calibration: predicted vs actual pass rate in 10 bins (csv)

To get a csv out of HDFS: `hadoop fs -getmerge /nfl/p_pass_model_metrics metrics.csv`

For the 2016-2025 version (train 2016-2018 first, predict 2019-2025) add `2016 2019` to the end of the command and
use a different output folder, like /nfl/p_pass_model_2016.

## Part 2: surprise and EPA
Run the Part 2 analysis on the out-of-sample Part 1 predictions:

```
spark-submit --master spark://atlanta.cs.colostate.edu:30136 src/analyze_surprise.py \
  /nfl/p_pass_model_2016 /nfl/surprise_epa
```

This analyzes the held-out 2019-2025 seasons in `/nfl/p_pass_model_2016`. It compares raw EPA means and play counts for surprising and predictable
calls at pass-probability cutoffs 0.4, 0.5, and 0.6; reports game-clustered adjusted OLS effects for all plays,
passes, and runs, with and without scrambles; and estimates the continuous surprise effect (`1 - p_actual`).
The adjusted models control for down, yards to go, field position, play type (except within pass/run-only analyses),
score differential, quarter, offense, and season. Results are written to `headline_results/` as CSV and
`raw_vs_adjusted.svg` as the primary 0.5-cutoff raw-versus-adjusted plot.


TO PULL RESULTS FROM HDFS USE THIS 
 hdfs dfs -getmerge /nfl/surprise_epa/headline_results headline_results.csv 

 RESULTS BREIFLY 
 Using the 0.5 surprise cutoff, surprising plays had a raw mean EPA of 0.037 versus 0.010 for predictable plays, a difference of +0.027 EPA/play. After adjustment for down, distance, field position, play type, score differential, quarter, offense, and season, surprising plays were associated with +0.018 EPA/play (95% game-clustered CI: +0.009 to +0.028; 242,547 plays across 1,960 games).

 reminder EPA is expected points added. There's around a average of 60 plays per game per team. That means if around half of your plays were a surprise youre expected to score .6 more points than if it wasnt, holding everything else constant. 

 The pooled estimate hides a run/pass difference. At 0.5, the adjusted run estimate is +0.024 (CI +0.009 to +0.039), while the pass estimate is -0.004 (CI -0.023 to +0.015). The pass interval includes zero, so there’s no clear adjusted pass association in that row.

## Part 3: formation and tempo

This part checks whether shotgun, no huddle, formation, and personnel help predict a run or pass. It trains a logistic regression on past seasons and tests each season from 2019–2025. It also compares EPA for shotgun runs and under-center passes, using the same situation controls as Part 2. The full results and data sources are in [results/part3/RESULTS.md](results/part3/RESULTS.md).

Run this after the cleaning and participation scripts:

```
spark-submit --master spark://atlanta.cs.colostate.edu:30136 --driver-memory 4g --executor-memory 2g \
  src/analyze_tells.py /nfl/clean /nfl/clean_part /nfl/formation_tempo
```

