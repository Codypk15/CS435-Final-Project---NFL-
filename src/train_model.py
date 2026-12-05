# Step 3 (part 1): pass probability model
# For each test season, train on every earlier season in the window and predict that season, so no play
# is scored by a model that saw it. Compares logistic regression and random forest, checks against
# nflverse's xpass, and saves p_pass plus surprise labels for the other parts.
# usage: spark-submit src/train_model.py <clean_dir> <output_dir> [train_start first_test]
#   defaults: train_start 1999, first_test 2005. For the recent-only check use 2016 2019
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

if len(sys.argv) < 3:
    print("usage: train_model.py <clean_dir> <output_dir> [train_start first_test]")
    sys.exit(1)

CLEAN = sys.argv[1]
OUT = sys.argv[2]
TRAIN_START = int(sys.argv[3]) if len(sys.argv) > 3 else 1999
FIRST_TEST = int(sys.argv[4]) if len(sys.argv) > 4 else 2005
LAST_TEST = 2025

spark = SparkSession.builder.appName("NFL_pass_model").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

plays = spark.read.parquet(CLEAN).filter(F.col("season") >= TRAIN_START)

# features known before the snap (shotgun/no_huddle left out on purpose, part 3 tests those)
data = (plays
        .withColumn("log_ydstogo", F.log(F.col("ydstogo")))
        .withColumn("third_dist", (F.col("down") == 3).cast("double") * F.log(F.col("ydstogo")))
        .withColumn("fourth_dist", (F.col("down") == 4).cast("double") * F.log(F.col("ydstogo")))
        .withColumn("two_min", (F.col("half_seconds_remaining") <= 120).cast("double"))
        .withColumn("score_diff", F.greatest(F.lit(-28.0), F.least(F.lit(28.0), F.col("score_differential"))))
        .withColumn("score_x_time", F.col("score_diff") * (1 - F.col("game_seconds_remaining") / 3600.0))
        .withColumn("goal_to_go", F.coalesce(F.col("goal_to_go"), F.lit(0.0)))
        .withColumn("down_str", F.col("down").cast("int").cast("string"))
        .withColumn("label", F.col("is_pass").cast("double"))
        .repartition(40, "game_id", "play_id")
        .sortWithinPartitions("game_id", "play_id")
        .cache())
print("\nseasons %d-%d, plays: %d" % (TRAIN_START, LAST_TEST, data.count()))

NUM_FEATURES = ["ydstogo", "log_ydstogo", "third_dist", "fourth_dist", "yardline_100", "goal_to_go",
                "half_seconds_remaining", "game_seconds_remaining", "two_min", "score_diff", "score_x_time",
                "posteam_timeouts_remaining", "defteam_timeouts_remaining", "is_home", "is_playoff"]


def feature_stages():
    return [
        StringIndexer(inputCol="down_str", outputCol="down_idx", handleInvalid="keep"),
        StringIndexer(inputCol="posteam", outputCol="team_idx", handleInvalid="keep"),
        OneHotEncoder(inputCols=["down_idx", "team_idx"], outputCols=["down_vec", "team_vec"]),
        VectorAssembler(inputCols=NUM_FEATURES + ["down_vec", "team_vec"], outputCol="features"),
    ]


def make_lr(reg):
    return LogisticRegression(featuresCol="features", labelCol="label", regParam=reg, maxIter=100)


def make_rf(depth):
    return RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=depth,
                                  minInstancesPerNode=50, seed=42)


def add_p(pred, name):
    p = F.least(F.greatest(vector_to_array("probability")[1], F.lit(1e-6)), F.lit(1 - 1e-6))
    return pred.withColumn(name, p)


def metrics(df, p):
    m = df.agg(
        F.avg(-(F.col("label") * F.log(F.col(p)) + (1 - F.col("label")) * F.log(1 - F.col(p)))).alias("log_loss"),
        F.avg((F.col(p) - F.col("label")) ** 2).alias("brier"),
        F.avg(((F.col(p) >= 0.5).cast("double") == F.col("label")).cast("double")).alias("accuracy")).first()
    return m["log_loss"], m["brier"], m["accuracy"]


def auc(df, p):
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol=p).evaluate(df)


# tune on the seasons before the first test season, so test seasons are never used to pick settings
tune_train = data.filter(F.col("season") <= FIRST_TEST - 3)
tune_val = data.filter(F.col("season").between(FIRST_TEST - 2, FIRST_TEST - 1))
print("\nTuning: train %d-%d, check on %d-%d" % (TRAIN_START, FIRST_TEST - 3, FIRST_TEST - 2, FIRST_TEST - 1))
candidates = [("lr", r) for r in [0.0, 0.001, 0.01]] + [("rf", d) for d in [8, 12, 16]]
best = {}
for kind, setting in candidates:
    model = make_lr(setting) if kind == "lr" else make_rf(setting)
    fitted = Pipeline(stages=feature_stages() + [model]).fit(tune_train)
    pred = add_p(fitted.transform(tune_val), "p")
    ll, br, acc = metrics(pred, "p")
    print(kind, setting, "-> log loss %.4f | brier %.4f | accuracy %.4f" % (ll, br, acc))
    if kind not in best or ll < best[kind][1]:
        best[kind] = (setting, ll)
print("chosen: logistic regression regParam =", best["lr"][0], "| random forest maxDepth =", best["rf"][0])

print("\nRolling forward: train on all earlier seasons, predict the next one")
season_preds = []
for s in range(FIRST_TEST, LAST_TEST + 1):
    train = data.filter(F.col("season") < s)
    test = data.filter(F.col("season") == s)

    start = time.time()
    lr_model = Pipeline(stages=feature_stages() + [make_lr(best["lr"][0])]).fit(train)
    lr_secs = time.time() - start
    start = time.time()
    rf_model = Pipeline(stages=feature_stages() + [make_rf(best["rf"][0])]).fit(train)
    rf_secs = time.time() - start

    lr_pred = add_p(lr_model.transform(test), "p_lr")
    rf_pred = add_p(rf_model.transform(test), "p_rf").select("game_id", "play_id", "p_rf")
    both = (lr_pred.join(rf_pred, ["game_id", "play_id"])
            .drop("features", "probability", "rawPrediction", "prediction",
                  "down_idx", "team_idx", "down_vec", "team_vec")
            .withColumn("rf_secs", F.lit(rf_secs))
            .cache())
    lr_m, rf_m = metrics(both, "p_lr"), metrics(both, "p_rf")
    print(s, "| LR log loss %.4f (%.0fs) | RF log loss %.4f (%.0fs)" % (lr_m[0], lr_secs, rf_m[0], rf_secs))
    season_preds.append(both)

preds = season_preds[0]
for d in season_preds[1:]:
    preds = preds.union(d)

# baselines, done the same rolling way: league pass rate, and pass rate by down + distance bucket
dist_bucket = (F.when(F.col("ydstogo") <= 2, "1-2").when(F.col("ydstogo") <= 5, "3-5")
               .when(F.col("ydstogo") <= 10, "6-10").otherwise("11+"))
data_b = data.withColumn("dist_bucket", dist_bucket)
base_parts = []
for s in range(FIRST_TEST, LAST_TEST + 1):
    past = data_b.filter(F.col("season") < s)
    league = past.agg(F.avg("label")).first()[0]
    lookup = past.groupBy("down", "dist_bucket").agg(F.avg("label").alias("p_lookup"))
    base_parts.append(data_b.filter(F.col("season") == s)
                      .join(F.broadcast(lookup), ["down", "dist_bucket"], "left")
                      .withColumn("p_league", F.lit(league))
                      .select("game_id", "play_id", "p_lookup", "p_league"))
base = base_parts[0]
for b in base_parts[1:]:
    base = base.union(b)
preds = (preds.join(base, ["game_id", "play_id"])
         .withColumn("xpass", F.when(F.col("xpass").isNotNull(),
                                     F.least(F.greatest(F.col("xpass"), F.lit(1e-6)), F.lit(1 - 1e-6))))
         .cache())
n_pred = preds.count()

names = [("always league pass rate", "p_league"), ("down + distance lookup", "p_lookup"),
         ("logistic regression", "p_lr"), ("random forest", "p_rf")]
print("\nAll test seasons %d-%d together, %d plays" % (FIRST_TEST, LAST_TEST, n_pred))
print("model".ljust(26), "log loss  brier   accuracy  auc")
results = {}
for name, col in names:
    ll, br, acc = metrics(preds, col)
    results[col] = ll
    print(name.ljust(26), "%.4f    %.4f  %.4f    %.4f" % (ll, br, acc, auc(preds, col)))

withx = preds.filter(F.col("xpass").isNotNull()).cache()
print("\nOnly plays that have nflverse xpass (%d plays). xpass may have been fit on these seasons" % withx.count())
for name, col in names[2:] + [("nflverse xpass", "xpass")]:
    ll, br, acc = metrics(withx, col)
    print(name.ljust(26), "%.4f    %.4f  %.4f    %.4f" % (ll, br, acc, auc(withx, col)))

chosen = "p_lr" if results["p_lr"] <= results["p_rf"] else "p_rf"
print("\nmodel used for p_pass:", "logistic regression" if chosen == "p_lr" else "random forest")

print("\nPer season (for slides)")
per = []
for s in range(FIRST_TEST, LAST_TEST + 1):
    d = preds.filter(F.col("season") == s)
    row = [s, d.count()]
    for col in ["p_lr", "p_rf"]:
        ll, br, acc = metrics(d, col)
        row += [round(ll, 4), round(br, 4), round(auc(d, col), 4)]
    dx = d.filter(F.col("xpass").isNotNull())
    row += [round(metrics(dx, "xpass")[0], 4) if dx.count() > 0 else None]
    row += [round(d.first()["rf_secs"], 1)]
    per.append(row)
per_df = spark.createDataFrame(per, "season int, plays long, lr_log_loss double, lr_brier double, lr_auc double, "
                                    "rf_log_loss double, rf_brier double, rf_auc double, xpass_log_loss double, "
                                    "rf_fit_secs double")
per_df.show(30, truncate=False)
per_df.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT + "_metrics")

out = (preds
       .withColumn("p_pass", F.col(chosen))
       .withColumn("p_actual", F.when(F.col("is_pass") == 1, F.col("p_pass")).otherwise(1 - F.col("p_pass")))
       .withColumn("surprise", 1 - F.col("p_actual"))
       .withColumn("surprising", (F.col("p_actual") < 0.5).cast("int")))

print("Calibration (predicted vs actual pass rate)")
calib = (out.withColumn("bin", F.floor(F.col("p_pass") * 10) / 10)
         .groupBy("bin").agg(F.count("*").alias("plays"), F.round(F.avg("p_pass"), 3).alias("predicted"),
                             F.round(F.avg("is_pass"), 3).alias("actual"))
         .orderBy("bin"))
calib.show(truncate=False)
calib.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT + "_calibration")

print("Predictable vs surprising calls (raw averages, no adjustment yet)")
(out.groupBy("surprising", "is_pass")
 .agg(F.count("*").alias("plays"), F.round(F.avg("epa"), 3).alias("mean_epa"))
 .orderBy("surprising", "is_pass").show())

keep = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "posteam_coach", "drive",
        "qtr", "down", "ydstogo", "yardline_100", "goal_to_go", "half_seconds_remaining", "game_seconds_remaining",
        "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "shotgun", "no_huddle",
        "wp", "is_home", "is_playoff", "is_pass", "is_scramble", "play_type", "epa",
        "xpass", "p_lr", "p_rf", "p_lookup", "p_pass", "p_actual", "surprise", "surprising"]
out.select(keep).write.mode("overwrite").partitionBy("season").parquet(OUT)
print("saved", n_pred, "plays to", OUT)

spark.stop()
