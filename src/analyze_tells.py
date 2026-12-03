"""Part 3: rolling pass-call AUC, pre-snap tells, and tendency-breaker EPA.

Usage: spark-submit src/analyze_tells.py <clean_dir> <clean_part_dir> <output_dir>
       [first_test_season last_test_season [--epa-only]]

The core comparison uses every complete play with shotgun/no_huddle. The
participation comparison uses the same complete matched rows for both models.
All AUCs are on season-forward, out-of-sample predictions.
"""

import sys

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

if len(sys.argv) < 4:
    raise SystemExit("usage: analyze_tells.py <clean_dir> <clean_part_dir> <output_dir> "
                     "[first_test_season last_test_season]")

CLEAN, CLEAN_PART, OUT = sys.argv[1:4]
FIRST_TEST = int(sys.argv[4]) if len(sys.argv) > 4 else 2019
LAST_TEST = int(sys.argv[5]) if len(sys.argv) > 5 else 2025
TRAIN_START = 2016
EPA_ONLY = "--epa-only" in sys.argv[6:]
if FIRST_TEST < 2018 or LAST_TEST < FIRST_TEST:
    raise ValueError("Need at least two training seasons and a valid test range")

spark = SparkSession.builder.appName("NFL_formation_tempo_tells").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
spark.conf.set("spark.sql.shuffle.partitions", "32")

NUM_BASE = ["ydstogo", "log_ydstogo", "third_dist", "fourth_dist",
            "yardline_100", "goal_to_go", "half_seconds_remaining",
            "game_seconds_remaining", "two_min", "score_diff", "score_x_time",
            "posteam_timeouts_remaining", "defteam_timeouts_remaining",
            "is_home", "is_playoff"]
NUM_PART = ["n_rb", "n_te", "n_wr", "defenders_in_box"]
REQUIRED = ["game_id", "play_id", "season", "posteam", "qtr", "down",
            "ydstogo", "yardline_100", "half_seconds_remaining",
            "game_seconds_remaining", "score_differential",
            "posteam_timeouts_remaining", "defteam_timeouts_remaining",
            "goal_to_go", "is_home", "is_playoff", "is_pass", "is_scramble",
            "shotgun", "no_huddle", "epa"]


def check_columns(df, names, source):
    missing = sorted(set(names) - set(df.columns))
    if missing:
        raise ValueError(source + " is missing: " + ", ".join(missing))


def prepare(df, participation=False):
    check_columns(df, REQUIRED, "play table")
    if participation:
        check_columns(df, ["formation"] + NUM_PART, "participation table")
    needed = ["game_id", "play_id", "posteam", "qtr", "down", "ydstogo",
              "yardline_100", "half_seconds_remaining", "game_seconds_remaining",
              "score_differential", "posteam_timeouts_remaining",
              "defteam_timeouts_remaining", "is_home", "is_playoff",
              "is_pass", "shotgun", "no_huddle", "epa"]
    if participation:
        needed += ["formation"] + NUM_PART
    valid = df.filter(F.col("season").between(TRAIN_START, LAST_TEST))
    for name in needed:
        valid = valid.filter(F.col(name).isNotNull())
    valid = valid.filter((F.col("ydstogo") > 0) &
                         F.col("is_pass").isin(0, 1) &
                         F.col("shotgun").isin(0, 1) &
                         F.col("no_huddle").isin(0, 1))
    return (valid
            .withColumn("log_ydstogo", F.log(F.col("ydstogo")))
            .withColumn("third_dist", (F.col("down") == 3).cast("double") *
                        F.log(F.col("ydstogo")))
            .withColumn("fourth_dist", (F.col("down") == 4).cast("double") *
                        F.log(F.col("ydstogo")))
            .withColumn("two_min", (F.col("half_seconds_remaining") <= 120).cast("double"))
            .withColumn("score_diff", F.greatest(F.lit(-28.0),
                        F.least(F.lit(28.0), F.col("score_differential"))))
            .withColumn("score_x_time", F.col("score_diff") *
                        (1 - F.col("game_seconds_remaining") / 3600.0))
            .withColumn("goal_to_go", F.coalesce(F.col("goal_to_go"), F.lit(0.0)))
            .withColumn("down_str", F.col("down").cast("int").cast("string"))
            .withColumn("label", F.col("is_pass").cast("double")))


def pipeline(kind):
    stages = [
        StringIndexer(inputCol="down_str", outputCol="down_idx", handleInvalid="keep"),
        StringIndexer(inputCol="posteam", outputCol="team_idx", handleInvalid="keep"),
    ]
    num = list(NUM_BASE)
    vectors = ["down_vec", "team_vec"]
    index_inputs = ["down_idx", "team_idx"]
    if kind == "core_plus":
        num += ["shotgun", "no_huddle"]
    if kind in ("part_base", "part_plus"):
        num += ["shotgun", "no_huddle"]
    if kind == "part_plus":
        stages.append(StringIndexer(inputCol="formation", outputCol="formation_idx",
                                    handleInvalid="keep"))
        index_inputs.append("formation_idx")
        vectors.append("formation_vec")
        num += NUM_PART
    stages.append(OneHotEncoder(inputCols=index_inputs, outputCols=vectors))
    stages.append(VectorAssembler(inputCols=num + vectors, outputCol="features"))
    stages.append(LogisticRegression(featuresCol="features", labelCol="label",
                                     regParam=0.01, maxIter=100))
    return Pipeline(stages=stages)


def auc(pred):
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p",
                                         metricName="areaUnderROC").evaluate(pred)


def predict(model, test):
    return (model.transform(test)
            .withColumn("p", vector_to_array("probability")[1])
            .select("game_id", "play_id", "season", "label", "p"))


def rolling_auc(df, base_kind, plus_kind, name):
    rows = []
    for season in range(FIRST_TEST, LAST_TEST + 1):
        train = df.filter(F.col("season") < season)
        test = df.filter(F.col("season") == season).cache()
        n = test.count()
        if n == 0:
            raise ValueError("No " + name + " test plays in " + str(season))
        base_pred = predict(pipeline(base_kind).fit(train), test).cache()
        plus_pred = predict(pipeline(plus_kind).fit(train), test).cache()
        base_auc, plus_auc = auc(base_pred), auc(plus_pred)
        rows.append((name, season, n, base_auc, plus_auc, plus_auc - base_auc))
        print(name, season, "n", n, "base AUC", round(base_auc, 4),
              "plus AUC", round(plus_auc, 4), "delta", round(plus_auc - base_auc, 4))
        base_pred.unpersist()
        plus_pred.unpersist()
        test.unpersist()
    schema = "sample string, season int, n_plays long, base_auc double, plus_auc double, delta_auc double"
    return spark.createDataFrame(rows, schema)


def save_csv(df, name):
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT + "/" + name)


def coverage(raw, name, fields):
    cols = [F.count("*").alias("all_clean_plays")]
    for field in fields:
        cols.append(F.sum(F.col(field).isNotNull().cast("int")).alias(field + "_present"))
    result = raw.filter(F.col("season").between(TRAIN_START, LAST_TEST)).groupBy("season").agg(*cols)
    result = result.withColumn("sample", F.lit(name)).orderBy("season")
    save_csv(result, "coverage_" + name)
    result.show(20, truncate=False)


def pass_share_by_down(df, signal, name):
    summary = (df.filter(F.col("season") >= FIRST_TEST)
               .groupBy("down", signal)
               .agg(F.count("*").alias("n_plays"), F.avg("is_pass").alias("pass_share"))
               .orderBy("down", signal))
    save_csv(summary, name)
    summary.show(30, truncate=False)


def tell_row(df, signal, label, source):
    """Pass share difference, standardized within season/down strata."""
    sample = df.filter(F.col("season") >= FIRST_TEST).withColumn("_tell", signal.cast("int"))
    counts = {int(r["_tell"]): r for r in sample.groupBy("_tell").agg(
        F.count("*").alias("n"), F.avg("is_pass").alias("pass_share")).collect()}
    if 0 not in counts or 1 not in counts or counts[1]["n"] < 500:
        return None
    by_stratum = (sample.groupBy("season", "down", "_tell")
                  .agg(F.count("*").alias("n"), F.avg("is_pass").alias("rate")))
    on = by_stratum.filter(F.col("_tell") == 1).drop("_tell").select(
        "season", "down", F.col("n").alias("n_on"), F.col("rate").alias("rate_on"))
    off = by_stratum.filter(F.col("_tell") == 0).drop("_tell").select(
        "season", "down", F.col("n").alias("n_off"), F.col("rate").alias("rate_off"))
    matched = on.join(off, ["season", "down"])
    standardized = matched.agg(
        (F.sum(F.col("n_on") * (F.col("rate_on") - F.col("rate_off"))) /
         F.sum("n_on")).alias("lift"), F.sum("n_on").alias("matched_n")).first()
    if standardized["lift"] is None:
        return None
    return (source, label, int(counts[1]["n"]), float(counts[1]["pass_share"]),
            int(counts[0]["n"]), float(counts[0]["pass_share"]),
            int(standardized["matched_n"]), float(100 * standardized["lift"]))


def ranked_tells(core, part):
    choices = [(core, F.col("shotgun") == 1, "Shotgun", "core"),
               (core, F.col("no_huddle") == 1, "No huddle", "core")]
    if part is not None:
        choices += [(part, F.col("formation") == "shotgun", "Formation: shotgun", "participation"),
                    (part, F.col("formation") == "under_center", "Formation: under center", "participation"),
                    (part, F.col("formation") == "pistol", "Formation: pistol", "participation"),
                    (part, F.col("n_wr") >= 3, "At least 3 wide receivers", "participation"),
                    (part, F.col("n_rb") == 0, "No running back", "participation"),
                    (part, F.col("n_te") >= 2, "At least 2 tight ends", "participation"),
                    (part, F.col("defenders_in_box") <= 6, "At most 6 defenders in box", "participation")]
    rows = [tell_row(*choice) for choice in choices]
    rows = [r for r in rows if r is not None]
    rows.sort(key=lambda r: abs(r[-1]), reverse=True)
    schema = ("source string, tell string, n_with_tell long, pass_share_with_tell double, "
              "n_without_tell long, pass_share_without_tell double, "
              "n_standardized long, pass_share_lift_pp double")
    result = spark.createDataFrame(rows, schema)
    save_csv(result, "ranked_tells")
    result.show(30, truncate=False)


def design(df, treatment, include_play_type, include_look):
    """Exactly the Part 2 situation/team/season controls, plus look if pooled."""
    categories = {}
    for col in ("down", "qtr", "posteam", "season"):
        categories[col] = [r[0] for r in df.select(col).distinct().orderBy(col).collect()]
    terms = ["ydstogo", "yardline_100", "score_differential"]
    if include_play_type:
        terms.append("is_pass")
    if include_look:
        terms.append("look_shotgun")
    terms.append(treatment)
    treatment_index = 1 + len(terms) - 1
    df = df.withColumn("_x0", F.lit(1.0))
    fields = ["_x0"]
    for col in ("down", "qtr", "posteam", "season"):
        for i, value in enumerate(categories[col][1:], start=1):
            name = "_%s_%d" % (col, i)
            df = df.withColumn(name, (F.col(col) == F.lit(value)).cast("double"))
            terms.append(name)
    for i, term in enumerate(terms, start=1):
        name = "_x%d" % i
        df = df.withColumn(name, F.col(term).cast("double"))
        fields.append(name)
    return df, fields, treatment_index


def clustered_ols(df, treatment, include_play_type=False, include_look=False):
    model_df, fields, ti = design(df, treatment, include_play_type, include_look)
    k = len(fields)
    x = [F.col(c) for c in fields]
    stats = [F.sum(x[i] * x[j]).alias("xx_%d_%d" % (i, j))
             for i in range(k) for j in range(i, k)]
    stats += [F.sum(x[i] * F.col("epa")).alias("xy_%d" % i) for i in range(k)]
    sums = model_df.agg(*stats).first()
    xtx = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            xtx[i, j] = xtx[j, i] = sums["xx_%d_%d" % (i, j)]
    xty = np.array([sums["xy_%d" % i] for i in range(k)])
    if np.linalg.matrix_rank(xtx) < k:
        raise ValueError("EPA design is rank deficient for " + treatment)
    beta = np.linalg.solve(xtx, xty)
    bread = np.linalg.inv(xtx)
    residual = F.col("epa")
    for i, coef in enumerate(beta):
        residual = residual - F.lit(float(coef)) * x[i]
    scores = (model_df.withColumn("_resid", residual).groupBy("game_id")
              .agg(*[F.sum(x[i] * F.col("_resid")).alias("_u%d" % i)
                     for i in range(k)]).cache())
    games = scores.count()
    n = model_df.count()
    if games < 2 or n <= k:
        raise ValueError("Too few plays or games for clustered inference")
    meat_sums = scores.agg(*[F.sum(F.col("_u%d" % i) * F.col("_u%d" % j))
                            .alias("m_%d_%d" % (i, j))
                            for i in range(k) for j in range(i, k)]).first()
    meat = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            meat[i, j] = meat[j, i] = meat_sums["m_%d_%d" % (i, j)]
    correction = games / (games - 1.0) * (n - 1.0) / (n - k)
    variance = correction * bread.dot(meat).dot(bread)
    scores.unpersist()
    return float(beta[ti]), float(np.sqrt(max(variance[ti, ti], 0))), n, games


def epa_row(df, name, treatment, include_play_type=False, include_look=False):
    sample = df.filter(F.col("season") >= FIRST_TEST).cache()
    groups = {int(r[treatment]): r for r in sample.groupBy(treatment).agg(
        F.count("*").alias("n"), F.avg("epa").alias("mean_epa")).collect()}
    if 0 not in groups or 1 not in groups:
        raise ValueError("Missing comparison group for " + name)
    effect, se, n, games = clustered_ols(sample, treatment, include_play_type, include_look)
    row = (name, n, games, int(groups[1]["n"]), float(groups[1]["mean_epa"]),
           int(groups[0]["n"]), float(groups[0]["mean_epa"]),
           float(groups[1]["mean_epa"] - groups[0]["mean_epa"]),
           effect, se, effect - 1.96 * se, effect + 1.96 * se)
    sample.unpersist()
    return row


core_raw = spark.read.parquet(CLEAN)
coverage(core_raw, "core", ["shotgun", "no_huddle"])
core = prepare(core_raw).cache()
print("Core complete plays:", core.count())

part_raw = spark.read.parquet(CLEAN_PART)
coverage(part_raw, "participation", ["formation"] + NUM_PART)
part = prepare(part_raw, participation=True).cache()
print("Participation complete plays:", part.count())

if not EPA_ONLY:
    save_csv(rolling_auc(core, "core_base", "core_plus", "shotgun_no_huddle"), "auc_core_by_season")
    save_csv(rolling_auc(part, "part_base", "part_plus", "formation_personnel"),
             "auc_participation_by_season")
    pass_share_by_down(core, "shotgun", "shotgun_pass_share_by_down")
    pass_share_by_down(core, "no_huddle", "no_huddle_pass_share_by_down")
    ranked_tells(core, part)

epa = []
shotgun = part.filter(F.col("formation") == "shotgun").withColumn(
    "breaker", (F.col("is_pass") == 0).cast("int"))
epa.append(epa_row(shotgun, "shotgun_run_vs_pass", "breaker"))

under_center = part.filter(F.col("formation") == "under_center").withColumn(
    "breaker", (F.col("is_pass") == 1).cast("int"))
epa.append(epa_row(under_center, "under_center_pass_vs_run", "breaker"))

two_looks = (part.filter(F.col("formation").isin("shotgun", "under_center"))
             .withColumn("look_shotgun", (F.col("formation") == "shotgun").cast("int"))
             .withColumn("breaker", F.when(F.col("look_shotgun") == 1,
                                           F.col("is_pass") == 0)
                         .otherwise(F.col("is_pass") == 1).cast("int")))
epa.append(epa_row(two_looks, "pooled_breaker_vs_expected", "breaker",
                   include_play_type=True, include_look=True))

epa_schema = ("comparison string, n_plays long, n_games long, n_breaker long, "
              "mean_epa_breaker double, n_expected long, mean_epa_expected double, "
              "raw_difference double, adjusted_effect double, cluster_se double, "
              "ci_low double, ci_high double")
epa_results = spark.createDataFrame(epa, epa_schema)
save_csv(epa_results, "tendency_breaker_epa")
epa_results.show(truncate=False)
core.unpersist()
part.unpersist()
spark.stop()
