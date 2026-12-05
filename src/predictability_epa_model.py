# Part 4: does EPA drop as the game goes on for predictable teams? Linear vs ridge vs logistic
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, RegressionEvaluator
from pyspark.ml.functions import vector_to_array

P_PASS, TEAM, OUT = sys.argv[1:4]
MOVES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "part4", "predictability_epa_model")
os.makedirs(RESULTS, exist_ok=True)

spark = SparkSession.builder.appName("NFL_predictability_epa_model").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


def save(df, name):
    df.toPandas().to_csv(os.path.join(RESULTS, name + ".csv"), index=False)


# Play data with team-season predictability and game progress
team = spark.read.parquet(TEAM).select("season", "posteam", F.col("predictability").alias("team_pred"))
data = (spark.read.parquet(P_PASS).replace(MOVES, subset=["posteam"])
        .filter(F.col("qtr") <= 4)
        .join(team, ["season", "posteam"])
        .withColumn("elapsed", 1 - F.col("game_seconds_remaining") / 3600.0)
        .withColumn("pred_x_elapsed", F.col("team_pred") * F.col("elapsed"))
        .withColumn("success", (F.col("epa") > 0).cast("double"))
        .cache())

TERMS = ["team_pred", "elapsed", "pred_x_elapsed"]
features = [OneHotEncoder(inputCol="down", outputCol="down_vec"),
            VectorAssembler(inputCols=TERMS + ["ydstogo", "yardline_100", "score_differential", "is_pass",
                                               "down_vec"], outputCol="features")]
train = data.filter(F.col("season") <= 2023)
test = data.filter(F.col("season") >= 2024)

# Fit and compare the three models on 2024-2025
models = {"linear": LinearRegression(labelCol="epa"),
          "ridge": LinearRegression(labelCol="epa", regParam=0.1, elasticNetParam=0.0),
          "logistic": LogisticRegression(labelCol="success")}
auc = BinaryClassificationEvaluator(labelCol="success", rawPredictionCol="score")
rmse = RegressionEvaluator(labelCol="epa", predictionCol="prediction", metricName="rmse")
rows, fits = [], {}
for name, model in models.items():
    fit = Pipeline(stages=features + [model]).fit(train)
    pred = fit.transform(test)
    score = vector_to_array("probability")[1] if name == "logistic" else F.col("prediction")
    pred = pred.withColumn("score", score)
    coefs = fit.stages[-1].coefficients
    rows.append((name, auc.evaluate(pred), None if name == "logistic" else rmse.evaluate(pred),
                 float(coefs[0]), float(coefs[1]), float(coefs[2])))
    fits[name] = fit
results = spark.createDataFrame(rows, "model string, test_auc_success double, test_rmse_epa double, "
                                      "coef_team_pred double, coef_elapsed double, coef_pred_x_elapsed double")
results.orderBy(F.desc("test_auc_success")).show(truncate=False)
save(results.orderBy(F.desc("test_auc_success")), "model_comparison")
best = results.orderBy(F.desc("test_auc_success")).first()["model"]
print("best model:", best)
fits[best].write().overwrite().save(OUT + "/best_model")

# EPA by quarter for the most and least predictable team-seasons
thirds = team.withColumn("pred_group", F.ntile(3).over(Window.orderBy("team_pred"))).drop("team_pred")
by_qtr = (data.join(thirds, ["season", "posteam"])
          .groupBy("pred_group").pivot("qtr", [1, 2, 3, 4]).agg(F.avg("epa"))
          .orderBy("pred_group"))
by_qtr.show()
save(by_qtr, "epa_by_quarter_and_predictability")

bq = by_qtr.toPandas().set_index("pred_group")
fig, ax = plt.subplots(figsize=(8, 5))
for g, label, color in [(1, "Least predictable third", "#2a78b5"), (2, "Middle third", "#999999"),
                        (3, "Most predictable third", "#c0504d")]:
    ax.plot([1, 2, 3, 4], bq.loc[g, ["1", "2", "3", "4"]], marker="o", linewidth=2, label=label, color=color)
ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
ax.axhline(0, color="#444444", linewidth=1)
ax.set_ylabel("Offensive EPA per play")
ax.set_title("EPA by quarter for team-seasons grouped by predictability")
ax.legend(frameon=False)
ax.grid(color="#e5e5e5")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "epa_by_quarter.png"), dpi=150)
print("saved results to", RESULTS)

spark.stop()