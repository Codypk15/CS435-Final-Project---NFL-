# Part 4: should the play call be predictable at this moment of the game?
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor

P_PASS, OUT = sys.argv[1:3]
RESULTS = "/s/parsons/g/under/willache/SparkPi/src/main/java/org/example/CS445-Final-Project---NFL--main/CS445-Final-Project---NFL--main/results/part4/predictability_advisor"
os.makedirs(RESULTS, exist_ok=True)

spark = SparkSession.builder.appName("NFL_predictability_advisor").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


def save(df, name):
    df.toPandas().to_csv(os.path.join(RESULTS, name + ".csv"), index=False)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, name + ".png"), dpi=150)
    plt.close(fig)


# Moment-of-game features with desperation of play (1 - win probability)
data = (spark.read.parquet(P_PASS)
        .filter(F.col("wp").isNotNull())
        .withColumn("dop", 1 - F.col("wp"))
        .cache())
FEATURES = ["qtr", "game_seconds_remaining", "dop", "down", "ydstogo", "yardline_100"]
train = data.filter(F.col("season") <= 2023)
test = data.filter(F.col("season") >= 2024)


def epa_model(df, name):
    rf = RandomForestRegressor(labelCol="epa", predictionCol=name, numTrees=50, maxDepth=6,
                               minInstancesPerNode=200, seed=42)
    return Pipeline(stages=[VectorAssembler(inputCols=FEATURES, outputCol="features"), rf]).fit(df)


# One EPA model for predictable calls and one for surprising calls
predictable = epa_model(train.filter("surprising = 0"), "epa_if_predictable")
surprising = epa_model(train.filter("surprising = 1"), "epa_if_surprising")
predictable.write().overwrite().save(OUT + "/model_predictable")
surprising.write().overwrite().save(OUT + "/model_surprising")

# Recommendation for each 2024-2025 play and whether following it paid off
scored = (surprising.transform(predictable.transform(test).drop("features")).drop("features")
          .withColumn("gain_if_surprising", F.col("epa_if_surprising") - F.col("epa_if_predictable"))
          .withColumn("recommend_surprising", (F.col("gain_if_surprising") > 0).cast("int"))
          .withColumn("followed", (F.col("recommend_surprising") == F.col("surprising")).cast("int"))
          .cache())
check = (scored.groupBy("recommend_surprising", "followed")
         .agg(F.count("*").alias("plays"), F.avg("epa").alias("mean_epa"))
         .orderBy("recommend_surprising", "followed"))
check.show()
save(check, "followed_vs_not")

ck = check.toPandas()
fig, ax = plt.subplots(figsize=(7, 5))
w = 0.38
for i, (f, label, color) in enumerate([(1, "Followed advice", "#2a78b5"), (0, "Did not follow", "#c0504d")]):
    sub = ck[ck["followed"] == f].set_index("recommend_surprising").reindex([0, 1])
    ax.bar(np.arange(2) + (i - 0.5) * w, sub["mean_epa"], w, label=label, color=color)
ax.set_xticks([0, 1], ["Advice: predictable call", "Advice: surprising call"])
ax.axhline(0, color="#444444", linewidth=1)
ax.set_ylabel("Mean EPA per play")
ax.set_title("Did following the advice pay off? 2024-2025")
ax.legend(frameon=False)
ax.grid(axis="y", color="#e5e5e5")
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, "followed_vs_not")

# Advice table by quarter and desperation
advice = (scored.withColumn("dop_bucket", F.floor(F.col("dop") * 5) / 5)
          .groupBy("qtr", "dop_bucket")
          .agg(F.count("*").alias("plays"), F.avg("recommend_surprising").alias("share_recommend_surprising"),
               F.avg("gain_if_surprising").alias("avg_gain_if_surprising"))
          .orderBy("qtr", "dop_bucket"))
advice.show(40)
save(advice, "advice_by_quarter_dop")

grid = advice.toPandas().pivot(index="qtr", columns="dop_bucket", values="avg_gain_if_surprising")
lim = np.nanmax(np.abs(grid.values))
fig, ax = plt.subplots(figsize=(8, 4.5))
im = ax.imshow(grid.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
for (r, c), v in np.ndenumerate(grid.values):
    if not np.isnan(v):
        ax.text(c, r, "%.3f" % v, ha="center", va="center", fontsize=8)
ax.set_xticks(range(len(grid.columns)), ["%.1f" % c for c in grid.columns])
ax.set_yticks(range(len(grid.index)), [str(q) for q in grid.index])
ax.set_xlabel("Desperation of play (1 - win probability)")
ax.set_ylabel("Quarter")
ax.set_title("Expected EPA gain from a surprising call, 2024-2025")
fig.colorbar(im, ax=ax, label="EPA if surprising - EPA if predictable")
save_fig(fig, "advice_heatmap")
print("saved results to", os.path.abspath(RESULTS))

spark.stop()