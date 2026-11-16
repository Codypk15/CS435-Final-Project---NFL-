# Step 2: add pre-snap personnel and formation (2016-2025) to the cleaned plays
# usage: spark-submit src/join_participation.py <clean_dir> <participation_dir> <output_dir>
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

if len(sys.argv) < 4:
    print("usage: join_participation.py <clean_dir> <participation_dir> <output_dir>")
    sys.exit(1)

CLEAN = sys.argv[1]
PART = sys.argv[2]
OUT = sys.argv[3]
SEASONS = list(range(2016, 2026))

spark = SparkSession.builder.appName("NFL_join_participation").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


def count_of(col, positions):
    # personnel looks like "1 RB, 1 TE, 3 WR" (2016-2022) or "1 C, 2 G, 1 QB, 1 RB, 2 T, 1 TE, 3 WR" (2023+)
    total = F.lit(0)
    for p in positions:
        n = F.regexp_extract(col, r"(\d+) " + p + r"\b", 1)
        total = total + F.when(n == "", 0).otherwise(n.cast("int"))
    return F.when(col.isNull(), None).otherwise(total)


# only pre-snap columns. things like pass rushers, pressure, routes, coverage happen after the snap
parts = []
for y in SEASONS:
    p = spark.read.parquet(f"{PART}/pbp_participation_{y}.parquet")
    p = p.select(F.col("nflverse_game_id").alias("game_id"),
                 F.col("play_id").cast("int").alias("play_id"),
                 "offense_formation", "offense_personnel", "defense_personnel",
                 F.col("defenders_in_box").cast("int").alias("defenders_in_box"))
    parts.append(p)

part = parts[0]
for p in parts[1:]:
    part = part.union(p)

# formation names changed in 2023 (only SHOTGUN / UNDER CENTER / PISTOL after that), so group them
form = F.upper(F.col("offense_formation"))
part = (part
        .withColumn("formation",
                    F.when(form.isin("SHOTGUN", "EMPTY"), "shotgun")
                    .when(form == "PISTOL", "pistol")
                    .when(form.isin("SINGLEBACK", "I_FORM", "JUMBO", "UNDER CENTER"), "under_center")
                    .when(form.isNotNull(), "other"))
        .withColumn("n_rb", count_of(F.col("offense_personnel"), ["RB", "FB"]))
        .withColumn("n_te", count_of(F.col("offense_personnel"), ["TE"]))
        .withColumn("n_wr", count_of(F.col("offense_personnel"), ["WR"]))
        .withColumn("n_db", count_of(F.col("defense_personnel"), ["DB", "CB", "FS", "SS", "S"]))
        .drop("offense_formation", "offense_personnel", "defense_personnel")
        .dropDuplicates(["game_id", "play_id"]))

# the clean data is partitioned by season, so this filter only reads the 2016+ folders
plays = (spark.read.parquet(CLEAN)
         .filter(F.col("season") >= 2016)
         .withColumn("play_id", F.col("play_id").cast("int")))

joined = plays.join(part, ["game_id", "play_id"], "left").cache()
n = joined.count()
print("\nplays 2016-2025:", n)

print("\nMatch rate and missing values by season")
(joined.groupBy("season")
 .agg(F.count("*").alias("plays"),
      F.round(F.avg(F.col("n_wr").isNotNull().cast("int")), 3).alias("personnel_found"),
      F.round(F.avg(F.col("formation").isNotNull().cast("int")), 3).alias("formation_found"),
      F.round(F.avg(F.col("defenders_in_box").isNotNull().cast("int")), 3).alias("box_found"))
 .orderBy("season").show(20, truncate=False))

print("Pass rate by formation")
(joined.groupBy("formation")
 .agg(F.count("*").alias("plays"), F.round(F.avg("is_pass"), 3).alias("pass_rate"))
 .orderBy(F.desc("plays")).show(truncate=False))

print("Averages for runs (0) and passes (1)")
(joined.groupBy("is_pass")
 .agg(F.round(F.avg("n_wr"), 2).alias("avg_wr"), F.round(F.avg("n_te"), 2).alias("avg_te"),
      F.round(F.avg("n_rb"), 2).alias("avg_rb"), F.round(F.avg("defenders_in_box"), 2).alias("avg_box"),
      F.round(F.avg("n_db"), 2).alias("avg_db"))
 .orderBy("is_pass").show())

joined.write.mode("overwrite").partitionBy("season").parquet(OUT)
print("saved to", OUT, "with", len(joined.columns), "columns")

spark.stop()
