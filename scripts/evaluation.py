"""Model evaluation, threshold optimization, Precision@K, segment slicing, and reproducibility check."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def attach_prob_pos(pred_df: DataFrame) -> DataFrame:
    """Extract P(y=1) scalar column `prob_pos` from Spark ML `probability` vector."""
    if "prob_pos" in pred_df.columns:
        return pred_df
    return pred_df.withColumn("prob_pos", vector_to_array(F.col("probability")).getItem(1))


def compute_ranking_metrics(pred_df: DataFrame) -> dict[str, float]:
    """Compute threshold-independent PR-AUC and ROC-AUC using Spark BinaryClassificationEvaluator."""
    pr_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )
    roc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    return {
        "pr_auc": round(float(pr_eval.evaluate(pred_df)), 5),
        "roc_auc": round(float(roc_eval.evaluate(pred_df)), 5),
    }


def compute_threshold_metrics(pred_df: DataFrame, threshold: float = 0.5) -> dict[str, Any]:
    """Compute confusion matrix and Precision/Recall/F1 at a specific probability threshold."""
    df = attach_prob_pos(pred_df)
    agg = df.agg(
        F.sum(F.when((F.col("prob_pos") >= threshold) & (F.col("label") == 1), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("prob_pos") >= threshold) & (F.col("label") == 0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("prob_pos") < threshold) & (F.col("label") == 0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("prob_pos") < threshold) & (F.col("label") == 1), 1).otherwise(0)).alias("fn"),
    ).collect()[0]

    tp, fp, tn, fn = int(agg["tp"] or 0), int(agg["fp"] or 0), int(agg["tn"] or 0), int(agg["fn"] or 0)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
    }


def sweep_thresholds_on_val(
    val_pred_df: DataFrame,
    thresholds: list[float] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Evaluate a grid of thresholds on validation predictions in a single Spark aggregation pass."""
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.linspace(0.15, 0.85, 15)]

    df = attach_prob_pos(val_pred_df)
    exprs = []
    for idx, thr in enumerate(thresholds):
        exprs.append(F.sum(F.when((F.col("prob_pos") >= thr) & (F.col("label") == 1), 1).otherwise(0)).alias(f"tp_{idx}"))
        exprs.append(F.sum(F.when((F.col("prob_pos") >= thr) & (F.col("label") == 0), 1).otherwise(0)).alias(f"fp_{idx}"))
        exprs.append(F.sum(F.when((F.col("prob_pos") < thr) & (F.col("label") == 1), 1).otherwise(0)).alias(f"fn_{idx}"))

    row = df.agg(*exprs).collect()[0]
    rows = []
    for idx, thr in enumerate(thresholds):
        tp = int(row[f"tp_{idx}"] or 0)
        fp = int(row[f"fp_{idx}"] or 0)
        fn = int(row[f"fn_{idx}"] or 0)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        rows.append({"threshold": thr, "tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 5), "recall": round(rec, 5), "f1": round(f1, 5)})

    thr_df = pd.DataFrame(rows)
    best_thr = float(thr_df.sort_values("f1", ascending=False).iloc[0]["threshold"])
    return thr_df, best_thr


def compute_precision_at_k(
    pred_df: DataFrame,
    k_fracs: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> pd.DataFrame:
    """Compute product ranking metrics: Precision@Top-K% and Lift over base rate."""
    df = attach_prob_pos(pred_df)
    base_stats = df.agg(
        F.count("*").alias("total"),
        F.avg(F.col("label").cast("double")).alias("base_rate"),
    ).collect()[0]
    total = int(base_stats["total"])
    base_rate = float(base_stats["base_rate"] or 0.0)

    # Approximate quantile thresholds for top-K% cutoffs (fast distributed pass)
    probs = [1.0 - k for k in k_fracs]
    cutoffs = df.approxQuantile("prob_pos", probs, 0.002)

    rows = []
    for k, cutoff in zip(k_fracs, cutoffs):
        top_df = df.filter(F.col("prob_pos") >= F.lit(cutoff))
        agg = top_df.agg(
            F.count("*").alias("selected"),
            F.avg(F.col("label").cast("double")).alias("prec_at_k"),
        ).collect()[0]
        prec_k = float(agg["prec_at_k"] or 0.0)
        rows.append({
            "top_k_pct": f"Top {int(k * 100)}%",
            "score_cutoff": round(float(cutoff), 4),
            "selected_reviews": int(agg["selected"] or 0),
            "base_helpful_rate": round(base_rate, 4),
            "precision_at_k": round(prec_k, 4),
            "lift_vs_random": round(prec_k / max(1e-9, base_rate), 2),
        })
    return pd.DataFrame(rows)


def evaluate_by_segments(
    test_pred_df: DataFrame,
    threshold: float,
    segment_cols: tuple[str, ...] = ("steam_purchase", "recommended", "written_during_early_access"),
) -> pd.DataFrame:
    """Compute Precision, Recall, F1, and positive rate across key product segments."""
    df = attach_prob_pos(test_pred_df)
    rows = []
    for col_name in segment_cols:
        grouped = (
            df.groupBy(F.col(col_name).cast("string").alias("segment_value"))
            .agg(
                F.count("*").alias("n_rows"),
                F.avg(F.col("label").cast("double")).alias("pos_rate"),
                F.sum(F.when((F.col("prob_pos") >= threshold) & (F.col("label") == 1), 1).otherwise(0)).alias("tp"),
                F.sum(F.when((F.col("prob_pos") >= threshold) & (F.col("label") == 0), 1).otherwise(0)).alias("fp"),
                F.sum(F.when((F.col("prob_pos") < threshold) & (F.col("label") == 1), 1).otherwise(0)).alias("fn"),
            )
            .collect()
        )
        for r in grouped:
            tp, fp, fn = int(r["tp"] or 0), int(r["fp"] or 0), int(r["fn"] or 0)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-12, prec + rec)
            rows.append({
                "segment": col_name,
                "value": r["segment_value"],
                "n_rows": int(r["n_rows"]),
                "pos_rate": round(float(r["pos_rate"] or 0.0), 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            })
    return pd.DataFrame(rows)


def verify_model_reproducibility(
    model_path: str,
    sample_df: DataFrame,
    pred_before_df: DataFrame,
) -> dict[str, Any]:
    """Reload saved Spark PipelineModel from disk and verify exact score match (max_abs_diff == 0)."""
    reloaded_model = PipelineModel.load(model_path)
    pred_after_df = attach_prob_pos(reloaded_model.transform(sample_df)).select(
        F.col("review_id"), F.col("prob_pos").alias("prob_after")
    )
    pred_before = attach_prob_pos(pred_before_df).select(
        F.col("review_id"), F.col("prob_pos").alias("prob_before")
    )

    joined = pred_before.join(pred_after_df, on="review_id", how="inner")
    agg = joined.agg(
        F.count("*").alias("n_checked"),
        F.max(F.abs(F.col("prob_before") - F.col("prob_after"))).alias("max_abs_diff"),
    ).collect()[0]

    max_diff = float(agg["max_abs_diff"] or 0.0)
    return {
        "n_checked": int(agg["n_checked"] or 0),
        "max_abs_diff": max_diff,
        "exact_match": max_diff == 0.0,
    }
