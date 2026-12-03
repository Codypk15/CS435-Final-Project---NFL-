# Step 1: load nflverse play-by-play (1999-2025) and build the cleaned run/pass table
# usage: spark-submit src/clean_pbp.py <input_dir> <output_dir> [first_season last_season]
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

if len(sys.argv) < 3:
    print("usage: clean_pbp.py <input_dir> <output_dir> [first_season last_season]")
    sys.exit(1)

IN = sys.argv[1]
OUT = sys.argv[2]
FIRST_SEASON = int(sys.argv[3]) if len(sys.argv) > 3 else 1999
LAST_SEASON = int(sys.argv[4]) if len(sys.argv) > 4 else 2025
SEASONS = list(range(FIRST_SEASON, LAST_SEASON + 1))
if not SEASONS:
    raise ValueError("first_season must be no later than last_season")

spark = SparkSession.builder.appName("NFL_clean_pbp").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

STRING_COLS = ["game_id", "season_type", "posteam", "defteam", "home_team", "play_type", "home_coach", "away_coach"]
NUM_COLS = ["play_id", "season", "week", "drive", "qtr", "down", "ydstogo", "yardline_100", "goal_to_go",
            "quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining",
            "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
            "shotgun", "no_huddle", "wp", "xpass",
            "qb_dropback", "qb_scramble", "qb_kneel", "qb_spike", "two_point_attempt", "aborted_play",
            "epa"]

print("\nLoading seasons")
# read one season at a time since some columns (goal_to_go) change type between seasons
seasons = []
for y in SEASONS:
    df = spark.read.parquet(f"{IN}/play_by_play_{y}.parquet")
    if y == SEASONS[0]:
        print("columns per season file:", len(df.columns))
    df = df.select([F.col(c).cast("string") for c in STRING_COLS] +
                   [F.col(c).cast("double") for c in NUM_COLS])
    df = df.withColumn("season", F.col("season").cast("int"))
    seasons.append(df)

raw = seasons[0]
for df in seasons[1:]:
    raw = raw.union(df)
raw = raw.cache()
n_raw = raw.count()
print("total plays:", n_raw)

print("\nPlays left after each cleaning step")
steps = []
df = raw.filter(F.col("play_type").isin("run", "pass"))
steps.append(("run or pass play_type", df))
df = df.filter((F.col("qb_kneel") != 1) & (F.col("qb_spike") != 1))
steps.append(("no kneels or spikes", df))
df = df.filter(F.coalesce(F.col("two_point_attempt"), F.lit(0.0)) != 1)
steps.append(("no two point tries", df))
df = df.filter(F.coalesce(F.col("aborted_play"), F.lit(0.0)) != 1)
steps.append(("no aborted snaps", df))
df = df.filter(F.col("down").isNotNull() & F.col("ydstogo").isNotNull() &
               F.col("yardline_100").isNotNull() & F.col("epa").isNotNull() &
               F.col("qb_dropback").isNotNull())
steps.append(("has down/distance/yardline/epa", df))
df = df.dropDuplicates(["game_id", "play_id"])
steps.append(("no duplicates", df))

for name, d in steps:
    print(name.ljust(34), d.count())

# is_pass is the called play, so scrambles count as passes (play_type says run for those)
clean = (df
         .withColumn("is_pass", F.col("qb_dropback").cast("int"))
         .withColumn("is_scramble", F.coalesce(F.col("qb_scramble"), F.lit(0.0)).cast("int"))
         .withColumn("is_playoff", (F.col("season_type") == "POST").cast("int"))
         .withColumn("is_home", (F.col("posteam") == F.col("home_team")).cast("int"))
         .withColumn("posteam_coach", F.when(F.col("is_home") == 1, F.col("home_coach")).otherwise(F.col("away_coach")))
         .drop("qb_dropback", "qb_scramble", "qb_kneel", "qb_spike", "two_point_attempt", "aborted_play")
         .cache())
n_clean = clean.count()
print("\ncleaned plays:", n_clean, "(%.1f%% of all plays)" % (100.0 * n_clean / n_raw))

print("\nPer season")
per_season = (raw.groupBy("season").agg(F.count("*").alias("all_plays"))
              .join(clean.groupBy("season").agg(
                  F.count("*").alias("clean_plays"),
                  F.round(F.avg("is_pass"), 3).alias("pass_rate"),
                  F.sum("is_scramble").alias("scrambles"),
                  F.sum("is_playoff").alias("playoff_plays"),
                  F.round(F.avg("epa"), 3).alias("mean_epa")), "season")
              .orderBy("season"))
per_season.show(30, truncate=False)

clean.groupBy("is_pass").agg(F.count("*").alias("plays"), F.round(F.avg("epa"), 3).alias("mean_epa")).orderBy("is_pass").show()
print("scrambles (counted as passes):", clean.filter(F.col("is_scramble") == 1).count())

print("\nMissing values in cleaned table")
check_cols = [c for c in clean.columns if c not in ("game_id", "play_id", "season")]
miss = clean.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in check_cols]).first()
for c in check_cols:
    if miss[c] > 0:
        print(" ", c, miss[c], "(%.2f%%)" % (100.0 * miss[c] / n_clean))
print("  all other columns: 0")

clean.write.mode("overwrite").partitionBy("season").parquet(OUT)
print("\nsaved to", OUT, "with", len(clean.columns), "columns")
print(clean.columns)

spark.stop()
