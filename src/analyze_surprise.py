# Part 2: estimate the relationship between play-call surprise and EPA
# usage: spark-submit src/analyze_surprise.py <p_pass_model_dir> <output_dir> [first_season last_season]
# The adjusted OLS intervals use a game-clustered sandwich covariance estimator.
import sys

import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

if len(sys.argv) < 3:
    print("usage: analyze_surprise.py <p_pass_model_dir> <output_dir> [first_season last_season]")
    sys.exit(1)

INPUT = sys.argv[1]
OUT = sys.argv[2]
FIRST_SEASON = int(sys.argv[3]) if len(sys.argv) > 3 else 2016
LAST_SEASON = int(sys.argv[4]) if len(sys.argv) > 4 else 2025

spark = SparkSession.builder.appName("NFL_surprise_epa").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

plays = spark.read.parquet(INPUT)
required = ["game_id", "play_id", "season", "posteam", "qtr", "down", "ydstogo",
            "yardline_100", "score_differential", "is_pass", "is_scramble", "epa", "p_pass"]
missing = sorted(set(required) - set(plays.columns))
if missing:
    raise ValueError("Input is missing required columns: " + ", ".join(missing))

plays = (plays
         .filter(F.col("season").between(FIRST_SEASON, LAST_SEASON))
         .withColumn("p_pass", F.col("p_pass").cast("double"))
         .withColumn("p_actual", F.when(F.col("is_pass") == 1, F.col("p_pass"))
                     .otherwise(1 - F.col("p_pass")))
         .withColumn("surprise", 1 - F.col("p_actual"))
         .filter(F.col("game_id").isNotNull() & F.col("posteam").isNotNull() &
                 F.col("qtr").isNotNull() & F.col("down").isNotNull() &
                 F.col("ydstogo").isNotNull() & F.col("yardline_100").isNotNull() &
                 F.col("score_differential").isNotNull() & F.col("epa").isNotNull() &
                 F.col("is_pass").isin(0, 1) & F.col("p_pass").between(0, 1))
         .cache())

if plays.limit(1).count() == 0:
    raise ValueError("No complete plays found for seasons %d-%d" % (FIRST_SEASON, LAST_SEASON))


def matrix_columns(df, treatment, include_play_type):
    """Build an OLS design with reference-coded situation/team/season effects."""
    categories = {}
    for col in ("down", "qtr", "posteam", "season"):
        categories[col] = [row[0] for row in df.select(col).distinct().orderBy(col).collect()]

    fields = ["ydstogo", "yardline_100", "score_differential"]
    if include_play_type:
        fields.append("is_pass")
    fields.append(treatment)
    df = df.withColumn("_x0", F.lit(1.0))
    fields = ["_x0"] + fields
    for col in ("down", "qtr", "posteam", "season"):
        for i, value in enumerate(categories[col][1:], start=1):
            name = "_%s_%d" % (col, i)
            df = df.withColumn(name, (F.col(col) == F.lit(value)).cast("double"))
            fields.append(name)
    for i, name in enumerate(fields[1:], start=1):
        df = df.withColumn("_x%d" % i, F.coalesce(F.col(name).cast("double"), F.lit(0.0)))
        fields[i] = "_x%d" % i
    return df, fields


def fit_clustered_ols(df, treatment, include_play_type):
    """Return treatment coefficient, game-clustered SE, play count, and game count."""
    model_df, xcols = matrix_columns(df, treatment, include_play_type)
    k = len(xcols)
    x = [F.col(c) for c in xcols]

    sums = []
    for i in range(k):
        for j in range(i, k):
            sums.append(F.sum(x[i] * x[j]).alias("xx_%d_%d" % (i, j)))
    sums.extend(F.sum(x[i] * F.col("epa")).alias("xy_%d" % i) for i in range(k))
    aggregate = model_df.agg(*sums).first()

    xtx = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(i, k):
            xtx[i, j] = aggregate["xx_%d_%d" % (i, j)]
            xtx[j, i] = xtx[i, j]
    xty = np.array([aggregate["xy_%d" % i] for i in range(k)], dtype=float)
    beta = np.linalg.solve(xtx, xty)
    bread = np.linalg.inv(xtx)

    residual = F.col("epa")
    for i, coefficient in enumerate(beta):
        residual = residual - F.lit(float(coefficient)) * x[i]

    cluster_scores = (model_df.withColumn("_resid", residual)
                      .groupBy("game_id")
                      .agg(*[F.sum(x[i] * F.col("_resid")).alias("_u%d" % i)
                             for i in range(k)])
                      .cache())
    game_count = cluster_scores.count()
    n = model_df.count()
    if game_count < 2 or n <= k:
        raise ValueError("Insufficient plays or games for clustered inference")

    meat_exprs = [F.sum(F.col("_u%d" % i) * F.col("_u%d" % j)).alias("m_%d_%d" % (i, j))
                  for i in range(k) for j in range(i, k)]
    meat_row = cluster_scores.agg(*meat_exprs).first()
    meat = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(i, k):
            meat[i, j] = meat_row["m_%d_%d" % (i, j)]
            meat[j, i] = meat[i, j]
    correction = (game_count / (game_count - 1.0)) * ((n - 1.0) / (n - k))
    covariance = correction * bread.dot(meat).dot(bread)

    treatment_index = xcols.index("_x%d" % (1 + 3 + int(include_play_type)))
    effect = float(beta[treatment_index])
    se = float(np.sqrt(max(covariance[treatment_index, treatment_index], 0.0)))
    cluster_scores.unpersist()
    return effect, se, n, game_count


def raw_summary(df):
    rows = {int(row["surprising"]): row.asDict() for row in (
        df.groupBy("surprising")
        .agg(F.count("*").alias("n"), F.avg("epa").alias("mean_epa"))
        .collect()
    )}
    surprise = rows.get(1, {})
    predictable = rows.get(0, {})
    return (int(surprise.get("n", 0)), surprise.get("mean_epa"),
            int(predictable.get("n", 0)), predictable.get("mean_epa"))


results = []
plot_values = None

# These are exactly the requested calls against expectation: pass below the cutoff,
# or run at/above it. This preserves the specified tie rule at p_pass == 0.5.
for cutoff in (0.4, 0.5, 0.6):
    for scope in ("all", "pass", "run"):
        for exclude_scrambles in (False, True):
            subset = plays
            if scope == "pass":
                subset = subset.filter(F.col("is_pass") == 1)
            elif scope == "run":
                subset = subset.filter(F.col("is_pass") == 0)
            if exclude_scrambles:
                subset = subset.filter(F.coalesce(F.col("is_scramble"), F.lit(0)) == 0)
            subset = subset.withColumn(
                "surprising",
                F.when(F.col("is_pass") == 1, F.col("p_pass") < cutoff)
                .otherwise(F.col("p_pass") >= cutoff).cast("int")
            ).cache()

            n_surprising, mean_surprising, n_predictable, mean_predictable = raw_summary(subset)
            if n_surprising == 0 or n_predictable == 0:
                raise ValueError("Cutoff %.1f (%s, exclude_scrambles=%s) produced an empty group"
                                 % (cutoff, scope, exclude_scrambles))
            raw_diff = float(mean_surprising - mean_predictable)
            include_play_type = scope == "all"
            effect, se, n, games = fit_clustered_ols(subset, "surprising", include_play_type)
            row = {
                "analysis": "binary", "cutoff": cutoff, "scope": scope,
                "exclude_scrambles": exclude_scrambles, "n_plays": n, "n_games": games,
                "n_surprising": n_surprising, "mean_epa_surprising": float(mean_surprising),
                "n_predictable": n_predictable, "mean_epa_predictable": float(mean_predictable),
                "raw_difference": raw_diff, "adjusted_effect": effect, "cluster_se": se,
                "ci_low": effect - 1.96 * se, "ci_high": effect + 1.96 * se,
            }
            results.append(row)
            if cutoff == 0.5 and scope == "all" and not exclude_scrambles:
                plot_values = (raw_diff, effect, se)
            subset.unpersist()

# Continuous surprise is 1 - P(the observed call); its adjusted coefficient is
# the EPA change associated with a one-unit increase in surprise.
for scope in ("all", "pass", "run"):
    for exclude_scrambles in (False, True):
        subset = plays
        if scope == "pass":
            subset = subset.filter(F.col("is_pass") == 1)
        elif scope == "run":
            subset = subset.filter(F.col("is_pass") == 0)
        if exclude_scrambles:
            subset = subset.filter(F.coalesce(F.col("is_scramble"), F.lit(0)) == 0)
        effect, se, n, games = fit_clustered_ols(subset, "surprise", scope == "all")
        results.append({
            "analysis": "continuous", "cutoff": None, "scope": scope,
            "exclude_scrambles": exclude_scrambles, "n_plays": n, "n_games": games,
            "n_surprising": None, "mean_epa_surprising": None, "n_predictable": None,
            "mean_epa_predictable": None, "raw_difference": None, "adjusted_effect": effect,
            "cluster_se": se, "ci_low": effect - 1.96 * se, "ci_high": effect + 1.96 * se,
        })

schema = ("analysis string, cutoff double, scope string, exclude_scrambles boolean, "
          "n_plays long, n_games long, n_surprising long, mean_epa_surprising double, "
          "n_predictable long, mean_epa_predictable double, raw_difference double, "
          "adjusted_effect double, cluster_se double, ci_low double, ci_high double")
result_df = spark.createDataFrame(results, schema)
result_df.orderBy("analysis", "cutoff", "scope", "exclude_scrambles").show(100, truncate=False)
result_df.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT + "/headline_results")

if plot_values is not None:
    raw_diff, effect, se = plot_values
    low, high = min(raw_diff, effect - 1.96 * se), max(raw_diff, effect + 1.96 * se)
    span = max(high - low, 0.1)
    low -= span * 0.12
    high += span * 0.12

    def xpos(value):
        return 110 + (value - low) / (high - low) * 620

    zero = xpos(0)
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="800" height="230" viewBox="0 0 800 230">
<style>text{font:14px sans-serif}.axis{stroke:#555}.raw{fill:#2878b5}.adj{stroke:#d04a35;stroke-width:3}</style>
<text x="20" y="28" font-size="18">Surprise and EPA: raw vs. adjusted (cutoff 0.5)</text>
<line class="axis" x1="110" y1="180" x2="730" y2="180"/>
"""
    svg += '<line class="axis" x1="%.1f" y1="55" x2="%.1f" y2="180" stroke-dasharray="4"/>\n' % (zero, zero)
    svg += '<text x="10" y="88">Raw mean difference</text>\n'
    svg += '<circle class="raw" cx="%.1f" cy="83" r="7"/>\n' % xpos(raw_diff)
    svg += '<text x="10" y="133">Adjusted (95%% CI)</text>\n'
    svg += '<line class="adj" x1="%.1f" y1="128" x2="%.1f" y2="128"/>\n' % (
        xpos(effect - 1.96 * se), xpos(effect + 1.96 * se))
    svg += '<circle cx="%.1f" cy="128" r="6" fill="#d04a35"/>\n' % xpos(effect)
    svg += '<text x="110" y="205">%.3f</text><text x="690" y="205">%.3f</text>\n' % (low, high)
    svg += '<text x="370" y="225">EPA difference / adjusted effect</text>\n</svg>\n'
    jvm = spark.sparkContext._jvm
    plot_path = jvm.org.apache.hadoop.fs.Path(OUT + "/raw_vs_adjusted.svg")
    filesystem = plot_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    stream = filesystem.create(plot_path, True)
    try:
        for byte in svg.encode("utf-8"):
            stream.write(byte)
    finally:
        stream.close()

print("Wrote", OUT + "/headline_results and " + OUT + "/raw_vs_adjusted.svg")
spark.stop()
