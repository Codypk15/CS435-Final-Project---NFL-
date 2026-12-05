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

______________________________________________________________________________________________________________________________

## Part 4: team and play-caller predictability

Parts 1-3 look at single plays. Part 4 looks at whole teams and coaches. It uses the out-of-sample 2019-2025
predictions from Part 1 (`/nfl/p_pass_model_2016`) and has three scripts:

| Script | Question |
|---|---|
| `analyze_teams.py` | Which team-seasons and head coaches were most predictable, and do predictable offenses have lower EPA? |
| `predictability_advisor.py` | At a given moment of a game, is a surprising or a predictable call expected to gain more EPA, and did teams that followed that advice do better in 2024-2025? |
| `predictability_epa_model.py` | Do predictable teams lose more EPA as the game goes on? Compares linear, ridge, and logistic regression. |

### Terms
- **Predictability**: the average of `|p_pass - 0.5|` over a team's plays. 0 means every call was a coin flip for the
  model and 0.5 means the model was sure every time. Higher means easier to predict.
- **Match share**: share of plays where the call went the way the model leaned (`1 - surprising`).
- **Head coach**: the `posteam_coach` with the most plays in that team-season, so an interim coach only counts if they
  ran most of the season.
- **Desperation of play (`dop`)**: `1 - wp`, the offense's chance of losing before the snap.
- Relocated teams are relabeled (OAK to LV, SD to LAC, STL to LA) so each franchise stays one team across seasons.

### Requirements
Part 4 scripts (`analyze_teams.py`, `predictability_advisor.py`, `predictability_epa_model.py`) use:

| Package | Used for |
|---|---|
| `pyspark` (incl. `pyspark.ml`) | Spark DataFrames and ML models. Comes with the cluster's Spark install; do not pip install it |
| `numpy` | Needed by `pyspark.ml`; also used for the regression line and chart arrays |
| `pandas` | `toPandas()` and writing the CSV results |
| `matplotlib` | Charts saved as PNG |
| `os`, `sys` | Python standard library, nothing to install |

matplotlib also needs these packages: `python-dateutil`, `cycler`, `kiwisolver`, `fonttools`, `contourpy`, `pyparsing`, `packaging`, `pillow`.

Install them with the same Python that Spark uses:

```bash
PY=/usr/local/python/3.13.5/bin/python
$PY -m pip install --user numpy pandas matplotlib python-dateutil cycler kiwisolver fonttools contourpy pyparsing packaging pillow
$PY -m pip check
```

### Running
Run Part 1 with the `2016 2019` option first so `/nfl/p_pass_model_2016` exists. Run `analyze_teams.py` before
`predictability_epa_model.py`, because the EPA model reads the team-season table it writes. The output folders below
are examples; any HDFS path works.

```bash
PY=/usr/local/python/3.13.5/bin/python
MASTER=spark://atlanta.cs.colostate.edu:30136
unset PYTHONPATH

spark-submit --master $MASTER --conf spark.pyspark.python=$PY \
  src/analyze_teams.py /nfl/p_pass_model_2016 /nfl/clean /nfl/team_predictability 2>/dev/null

spark-submit --master $MASTER --conf spark.pyspark.python=$PY \
  src/predictability_advisor.py /nfl/p_pass_model_2016 /nfl/predictability_advisor 2>/dev/null

spark-submit --master $MASTER --conf spark.pyspark.python=$PY \
  src/predictability_epa_model.py /nfl/p_pass_model_2016 /nfl/team_predictability/team_season \
  /nfl/predictability_epa_model 2>/dev/null
```

| Script | Arguments, in order |
|---|---|
| `analyze_teams.py` | Part 1 predictions, cleaned plays (for prior-season EPA), HDFS output folder |
| `predictability_advisor.py` | Part 1 predictions, HDFS output folder |
| `predictability_epa_model.py` | Part 1 predictions, `team_season` table from `analyze_teams.py`, HDFS output folder |

The scripts read these columns from the Part 1 output: `season`, `posteam`, `posteam_coach`, `qtr`, `down`,
`ydstogo`, `yardline_100`, `game_seconds_remaining`, `score_differential`, `wp`, `is_pass`, `p_pass`, `surprising`,
`epa`.

### Where the results go
The CSVs and charts are written straight into the repo on the machine where you run `spark-submit`, so there is no
`getmerge` step. Only the team-season table and the trained models go to HDFS.

```
results/part4/
├── team_predictability/        analyze_teams.py
├── predictability_advisor/     predictability_advisor.py
└── predictability_epa_model/   predictability_epa_model.py
```

### `analyze_teams.py`: team and coach predictability
Builds one row per team-season with its predictability, match share, EPA per play, head coach, and the previous
season's EPA per play. It then checks how predictability relates to EPA, what happens to predictability after a
coaching change, which coaches are the most and least predictable, and whether teams get more predictable after
halftime.

HDFS: `<output>/team_season` (parquet, used by `predictability_epa_model.py`)

`results/part4/team_predictability/`:

| File | Contents |
|---|---|
| `team_season.csv` | Every team-season: plays, predictability, match_share, epa_per_play, coach, prior_epa |
| `predictability_vs_epa.csv` | For predictability and match share: raw correlation with EPA/play, then a regression of EPA/play on the score plus prior-season EPA (coefficient, standard error, p-value, prior-EPA coefficient, R², number of team-seasons) |
| `coach_change_summary.csv`, `coach_change.png` | Season-to-season change in predictability for teams that kept their head coach vs. teams with a new one (mean change and mean absolute change) |
| `coaching_case_studies.csv` | Every head-coach change: old and new coach, predictability and EPA/play before and after, sorted by the biggest rise in predictability |
| `leaderboard.csv`, `leaderboard.png` | Every head coach with 1,000+ plays: seasons, teams, predictability, match share, EPA/play. The chart shows the 10 most and 10 least predictable |
| `halves.csv`, `halves_summary.csv` | Predictability in the first vs. second half for each team-season, and the share of team-seasons that got more predictable after halftime (overtime counts as second half) |
| `team_season_scatter.png` | Predictability vs. EPA/play for every team-season, with a fitted line and the correlation in the title |

### `predictability_advisor.py`: when to be surprising
Trains two random forests that predict EPA from quarter, time remaining, desperation, down, distance, and field
position: one on predictable calls only and one on surprising calls only (50 trees, depth 6, at least 200 plays per
leaf). Both are trained on 2019-2023 and applied to 2024-2025. For each test play:

- `gain_if_surprising` = `epa_if_surprising - epa_if_predictable`
- the advice is a surprising call if the gain is above 0, otherwise a predictable one
- the play `followed` the advice if the call actually made matched it

HDFS: `<output>/model_predictable`, `<output>/model_surprising`

`results/part4/predictability_advisor/`:

| File | Contents |
|---|---|
| `followed_vs_not.csv`, `followed_vs_not.png` | Play count and mean EPA for each combination of advice and whether it was followed |
| `advice_by_quarter_dop.csv` | By quarter (5 = overtime) and desperation bucket (width 0.2): plays, share of plays where the advice was a surprising call, average expected gain |
| `advice_heatmap.png` | Average expected gain from a surprising call by quarter and desperation. Blue favors a surprising call, red a predictable one |

### `predictability_epa_model.py`: does predictability cost more late in games?
Joins every regulation play (quarters 1-4) to its team-season predictability (`team_pred`) and adds how much of the
game has been played (`elapsed = 1 - game_seconds_remaining / 3600`) and the interaction `team_pred × elapsed`.
A negative interaction coefficient means EPA falls faster over the game for more predictable teams. Controls are down
(one-hot), yards to go, field position, score differential, and pass vs. run.

Three models are trained on 2019-2023 and tested on 2024-2025:

| Model | Target |
|---|---|
| Linear regression | EPA |
| Ridge regression (`regParam=0.1`) | EPA |
| Logistic regression | Success (EPA > 0) |

All three are compared by test AUC for predicting success (linear and ridge use their predicted EPA as the score).
RMSE on EPA is reported for linear and ridge. The model with the highest AUC is saved to `<output>/best_model`.
The logistic coefficients are on the log-odds scale, so they can't be compared directly with the linear and ridge ones.

`results/part4/predictability_epa_model/`:

| File | Contents |
|---|---|
| `model_comparison.csv` | Test AUC, test RMSE, and the coefficients on `team_pred`, `elapsed`, and `team_pred × elapsed` for each model, best first |
| `epa_by_quarter_and_predictability.csv`, `epa_by_quarter.png` | Mean EPA per play in each quarter for the least, middle, and most predictable thirds of team-seasons |

### Limitations
- `posteam_coach` is the head coach, who isn't always the one calling plays, so the leaderboard ranks head coaches,
  not play-callers.
- The advisor compares what surprising and predictable calls averaged in similar situations. Teams choose when to be
  surprising, so it describes what happened and is not a causal estimate.
- `team_pred` for 2024 and 2025 is computed from those seasons' own plays, so that feature isn't fully out of sample
  in the EPA model's test set.
