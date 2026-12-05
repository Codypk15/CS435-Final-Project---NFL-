# Part 4: team and play-caller predictability
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression

P_PASS, CLEAN, OUT = sys.argv[1:4]
MOVES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
RESULTS = "/s/parsons/g/under/willache/SparkPi/src/main/java/org/example/CS445-Final-Project---NFL--main/CS445-Final-Project---NFL--main/results/part4/team_predictability"
os.makedirs(RESULTS, exist_ok=True)

spark = SparkSession.builder.appName("NFL_team_tendencies").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


def save(df, name):
    df.toPandas().to_csv(os.path.join(RESULTS, name + ".csv"), index=False)


def style(ax, fig, name):
    ax.grid(color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, name + ".png"), dpi=150)
    plt.close(fig)


# Team-season predictability score
plays = (spark.read.parquet(P_PASS).replace(MOVES, subset=["posteam"])
         .withColumn("margin", F.abs(F.col("p_pass") - 0.5))
         .withColumn("matched", 1 - F.col("surprising"))
         .cache())

top_coach = Window.partitionBy("season", "posteam").orderBy(F.desc("n"))
coaches = (plays.groupBy("season", "posteam", "posteam_coach").agg(F.count("*").alias("n"))
           .withColumn("r", F.row_number().over(top_coach)).filter("r = 1")
           .select("season", "posteam", F.col("posteam_coach").alias("coach")))

prior = (spark.read.parquet(CLEAN).replace(MOVES, subset=["posteam"])
         .groupBy("season", "posteam").agg(F.avg("epa").alias("prior_epa"))
         .withColumn("season", F.col("season") + 1))

team = (plays.groupBy("season", "posteam")
        .agg(F.count("*").alias("plays"), F.avg("margin").alias("predictability"),
             F.avg("matched").alias("match_share"), F.avg("epa").alias("epa_per_play"))
        .join(coaches, ["season", "posteam"])
        .join(prior, ["season", "posteam"], "left")
        .orderBy("season", "posteam")
        .cache())
team.write.mode("overwrite").parquet(OUT + "/team_season")
save(team, "team_season")

# Predictability vs offensive EPA, controlling for prior-season EPA
rows = []
with_prior = team.dropna(subset=["prior_epa"])
for x in ["predictability", "match_share"]:
    data = VectorAssembler(inputCols=[x, "prior_epa"], outputCol="features").transform(with_prior)
    fit = LinearRegression(labelCol="epa_per_play", solver="normal").fit(data)
    s = fit.summary
    rows.append((x, team.stat.corr(x, "epa_per_play"), float(fit.coefficients[0]),
                 float(s.coefficientStandardErrors[0]), float(s.pValues[0]),
                 float(fit.coefficients[1]), float(s.r2), int(s.numInstances)))
corr = spark.createDataFrame(rows, "score string, raw_corr double, coef_controlled double, se double, "
                                   "p_value double, prior_epa_coef double, r2 double, team_seasons long")
corr.show(truncate=False)
save(corr, "predictability_vs_epa")

# Coaching changes
by_team = Window.partitionBy("posteam").orderBy("season")
changes = (team.withColumn("prev_coach", F.lag("coach").over(by_team))
           .withColumn("prev_predictability", F.lag("predictability").over(by_team))
           .withColumn("prev_epa", F.lag("epa_per_play").over(by_team))
           .filter(F.col("prev_coach").isNotNull())
           .withColumn("new_coach", (F.col("coach") != F.col("prev_coach")).cast("int"))
           .withColumn("change", F.col("predictability") - F.col("prev_predictability"))
           .withColumn("epa_change", F.col("epa_per_play") - F.col("prev_epa"))
           .cache())
change_summary = (changes.groupBy("new_coach")
                  .agg(F.count("*").alias("team_seasons"), F.avg("change").alias("avg_change"),
                       F.avg(F.abs("change")).alias("avg_abs_change")))
change_summary.show()
save(change_summary, "coach_change_summary")

cs = changes.select("new_coach", "change").toPandas()
fig, ax = plt.subplots(figsize=(6, 5))
ax.boxplot([cs.loc[cs["new_coach"] == 0, "change"], cs.loc[cs["new_coach"] == 1, "change"]])
ax.set_xticks([1, 2], ["Same head coach", "New head coach"])
ax.axhline(0, color="#444444", linewidth=1)
ax.set_ylabel("Change in predictability from prior season")
ax.set_title("Predictability change after a coaching change")
style(ax, fig, "coach_change")

cases = (changes.filter("new_coach = 1")
         .select("posteam", "season", "prev_coach", "coach", "prev_predictability", "predictability",
                 "change", "prev_epa", "epa_per_play", "epa_change")
         .orderBy(F.desc("change")))
cases.show(50, truncate=False)
save(cases, "coaching_case_studies")

# Play-caller leaderboard, 2019-2025
leaderboard = (plays.groupBy("posteam_coach")
               .agg(F.count("*").alias("plays"), F.countDistinct("season").alias("seasons"),
                    F.concat_ws(" ", F.collect_set("posteam")).alias("teams"),
                    F.avg("margin").alias("predictability"), F.avg("matched").alias("match_share"),
                    F.avg("epa").alias("epa_per_play"))
               .filter("plays >= 1000")
               .orderBy(F.desc("predictability")))
print("Most predictable")
leaderboard.show(10, truncate=False)
print("Least predictable")
leaderboard.orderBy("predictability").show(10, truncate=False)
save(leaderboard, "leaderboard")

lb = leaderboard.toPandas()
ends = pd.concat([lb.head(10), lb.tail(10)]).drop_duplicates("posteam_coach").sort_values("predictability")
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(ends["predictability"], ends["posteam_coach"], s=40,
           color=np.where(ends["predictability"] >= lb["predictability"].median(), "#c0504d", "#2a78b5"))
ax.set_xlabel("Predictability: average |p_pass - 0.5|")
ax.set_title("Most and least predictable head coaches, 2019-2025 (1000+ plays)")
style(ax, fig, "leaderboard")

# First half vs second half
halves = (plays.withColumn("half", F.when(F.col("qtr") <= 2, "first_half").otherwise("second_half"))
          .groupBy("season", "posteam").pivot("half", ["first_half", "second_half"]).agg(F.avg("margin"))
          .withColumn("diff", F.col("second_half") - F.col("first_half")))
halves_summary = halves.agg(F.avg("first_half").alias("first_half"), F.avg("second_half").alias("second_half"),
                            F.avg("diff").alias("diff"),
                            F.avg((F.col("diff") > 0).cast("int")).alias("share_more_predictable_2nd_half"))
halves_summary.show()
save(halves, "halves")
save(halves_summary, "halves_summary")

# Team-season scatterplot
pdf = team.toPandas()
slope, intercept = np.polyfit(pdf["predictability"], pdf["epa_per_play"], 1)
xs = np.linspace(pdf["predictability"].min(), pdf["predictability"].max(), 50)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(pdf["predictability"], pdf["epa_per_play"], s=22, color="#2a78b5", alpha=0.8, edgecolors="white")
ax.plot(xs, slope * xs + intercept, color="#444444", linewidth=2)
ax.set_xlabel("Predictability: average |p_pass - 0.5|")
ax.set_ylabel("Offensive EPA per play")
ax.set_title("Team-seasons 2019-2025 (r = %.2f)" % np.corrcoef(pdf["predictability"], pdf["epa_per_play"])[0, 1])
style(ax, fig, "team_season_scatter")
print("saved results to", os.path.abspath(RESULTS))

spark.stop()