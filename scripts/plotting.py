"""Static matplotlib charts, architecture/ETL diagrams, and standalone Plotly HTML dashboard."""

from __future__ import annotations

import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd


def _draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#EEF4FF", edgecolor="#2B59C3"):
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h * (0.64 if subtitle else 0.5),
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#374151",
        )


def _draw_arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color="#4B5563", lw=1.8),
    )
    if label:
        ax.text(
            (x1 + x2) / 2,
            (y1 + y2) / 2 + 0.03,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#374151",
        )


def plot_architecture_diagram(out_path: str | pathlib.Path) -> pathlib.Path:
    """Render clean single-node cloud architecture diagram (Yandex DataSphere + S3 + optional ClickHouse)."""
    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "Архитектура обработки данных Steam Cold-Start UGC & Review-Bombing",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.885,
        "Вычисления: Yandex DataSphere (1 узел, Apache Spark local[*]) · Хранилище: Yandex Object Storage (S3) · OLAP: Spark SQL / ClickHouse",
        ha="center",
        va="center",
        fontsize=9,
        color="#475569",
    )

    _draw_box(ax, 0.03, 0.52, 0.19, 0.25, "Kaggle Dataset", "steam_reviews.csv\n~21.7M строк · 8.17 ГБ", "#FEF3C7", "#D97706")
    _draw_box(ax, 0.29, 0.48, 0.27, 0.33, "Yandex DataSphere\n(1 узел · Spark local[*])", "DuckDB/Spark ETL · StructType\nCleaning · Parquet (Snappy)\nML Pipeline (TF-IDF + LR / GBT)", "#DBEAFE", "#2563EB")
    _draw_box(ax, 0.63, 0.48, 0.34, 0.33, "Yandex Object Storage (S3)\nradaev-steam-ml-2026", "raw/ · processed/ (year=...)\nmarts/ · models/\npredictions/ · reports/", "#DCFCE7", "#16A34A")

    _draw_box(ax, 0.29, 0.08, 0.27, 0.26, "OLAP-контур (ClickHouse)", "MergeTree · PARTITION BY year\ns3(...) прямо из Parquet\nZ-score детектор ревью-бомбинга", "#F3E8FF", "#7C3AED")
    _draw_box(ax, 0.63, 0.08, 0.34, 0.26, "Аналитика и артефакты", "Plotly dashboard.html · PNG графики\nmetrics.json · Spark DAG & explain\nYandex DataLens (опционально)", "#FCE7F3", "#DB2777")

    _draw_arrow(ax, 0.22, 0.64, 0.29, 0.64, "kagglehub")
    _draw_arrow(ax, 0.56, 0.64, 0.63, 0.64, "boto3 / S3")
    _draw_arrow(ax, 0.72, 0.48, 0.56, 0.26, "s3(...) Parquet")
    _draw_arrow(ax, 0.80, 0.48, 0.80, 0.34, "reports/ & marts/")
    _draw_arrow(ax, 0.56, 0.20, 0.63, 0.20, "OLAP-срезы")

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_etl_diagram(out_path: str | pathlib.Path) -> pathlib.Path:
    """Render ETL and ML pipeline data-flow diagram."""
    fig, ax = plt.subplots(figsize=(12, 4.4), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.92,
        "Схема ETL-пайплайна и обучения модели (без Data Leakage)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    boxes = [
        (0.02, "1. Raw CSV", "23 колонки\nStructType\n8.17 ГБ", "#FEF3C7", "#D97706"),
        (0.215, "2. Cleaning", "Аномалии votes,\nauthor, text>5,\nyear 2013-2021", "#E0F2FE", "#0284C7"),
        (0.41, "3. Parquet S3", "Snappy + \npartitionBy(year)\n+ persist() cache", "#DCFCE7", "#16A34A"),
        (0.605, "4. ML Split", "EN + -30d censor\nTrain 18-19\nVal 20H1 / Test 20H2", "#EDE9FE", "#7C3AED"),
        (0.80, "5. Models & Marts", "LR (3 баланса) vs GBT\nPipelineModel + S3\nZ-score Mart + HTML", "#FCE7F3", "#DB2777"),
    ]
    for x, title, sub, fc, ec in boxes:
        _draw_box(ax, x, 0.22, 0.175, 0.54, title, sub, fc, ec)

    for i in range(len(boxes) - 1):
        _draw_arrow(ax, boxes[i][0] + 0.175, 0.49, boxes[i + 1][0], 0.49)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_storage_and_cache(
    csv_mb: float,
    parquet_mb: float,
    cold_sec: float,
    cached_sec: float,
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """Two-panel chart: CSV vs Parquet (Snappy) size and cold vs cached Spark pass duration."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)

    # Panel 1: Storage compression
    ratio = csv_mb / max(0.01, parquet_mb)
    axes[0].bar(["CSV (raw)", "Parquet (Snappy)"], [csv_mb, parquet_mb], color=["#F59E0B", "#10B981"])
    axes[0].set_title(f"Сжатие данных (в {ratio:.2f}×)")
    axes[0].set_ylabel("Размер, МБ")
    for idx, val in enumerate([csv_mb, parquet_mb]):
        axes[0].text(idx, val * 1.02, f"{val:.1f} МБ", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: Cache speedup
    speedup = cold_sec / max(0.001, cached_sec)
    axes[1].bar(["1-й проход (холодный)", "2-й проход (из кэша)"], [cold_sec, cached_sec], color=["#6366F1", "#3B82F6"])
    axes[1].set_title(f"Эффект persist() (ускорение {speedup:.2f}×)")
    axes[1].set_ylabel("Время, сек")
    for idx, val in enumerate([cold_sec, cached_sec]):
        axes[1].text(idx, val * 1.02, f"{val:.2f} с", ha="center", va="bottom", fontsize=9, fontweight="bold")

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(model_comp_df: pd.DataFrame, out_path: str | pathlib.Path) -> pathlib.Path:
    """Bar chart comparing PR-AUC and ROC-AUC across balancing strategies and model families on Val."""
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=150)
    x = range(len(model_comp_df))
    w = 0.36
    ax.bar([i - w / 2 for i in x], model_comp_df["val_pr_auc"], width=w, label="PR-AUC (val)", color="#2563EB")
    ax.bar([i + w / 2 for i in x], model_comp_df["val_roc_auc"], width=w, label="ROC-AUC (val)", color="#10B981")
    ax.set_xticks(list(x))
    ax.set_xticklabels(model_comp_df["model_name"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Метрика")
    ax.set_title("Сравнение моделей и стратегий балансировки на Validation")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_threshold_curve(thr_df: pd.DataFrame, best_thr: float, out_path: str | pathlib.Path) -> pathlib.Path:
    """Plot Precision, Recall, and F1 vs probability threshold on Validation."""
    fig, ax = plt.subplots(figsize=(8.5, 4.3), dpi=150)
    ax.plot(thr_df["threshold"], thr_df["precision"], marker="o", label="Precision", color="#2563EB")
    ax.plot(thr_df["threshold"], thr_df["recall"], marker="s", label="Recall", color="#10B981")
    ax.plot(thr_df["threshold"], thr_df["f1"], marker="^", linewidth=2.2, label="F1", color="#EF4444")
    ax.axvline(best_thr, linestyle="--", color="#111827", label=f"Best F1 thr = {best_thr:.2f}")
    ax.set_xlabel("Порог вероятности P(helpful >= 1)")
    ax.set_ylabel("Значение метрики")
    ax.set_title("Подбор оптимального порога на Validation")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_review_bombing_top(bombing_pd: pd.DataFrame, out_path: str | pathlib.Path) -> pathlib.Path:
    """Horizontal bar chart of top detected review-bombing spikes by Z-score."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
    if bombing_pd.empty:
        ax.text(0.5, 0.5, "Всплесков ревью-бомбинга выше порога Z >= 3 не найдено", ha="center", va="center")
        ax.axis("off")
    else:
        top = bombing_pd.head(10).iloc[::-1]
        labels = [f"{r['app_name'][:28]} ({str(r['review_date'])[:10]})" for _, r in top.iterrows()]
        ax.barh(labels, top["neg_z_score"], color="#DC2626")
        ax.set_xlabel("Z-score всплеска негативных отзывов")
        ax.set_title("Топ-10 аномальных всплесков негатива (детектор ревью-бомбинга)")
        ax.grid(axis="x", alpha=0.3)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def build_plotly_dashboard(
    metrics_summary: dict[str, Any],
    model_comp_df: pd.DataFrame,
    thr_df: pd.DataFrame,
    segment_df: pd.DataFrame,
    bombing_pd: pd.DataFrame,
    out_html: str | pathlib.Path,
) -> pathlib.Path:
    """Build standalone interactive Plotly HTML dashboard for business & technical review."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Сравнение моделей на Validation (PR-AUC / ROC-AUC)",
            "Подбор порога на Validation (Precision / Recall / F1)",
            "Качество победителя на Test по сегментам (F1)",
            "Топ всплесков ревью-бомбинга (Z-score)",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.14,
    )

    # 1. Model comparison
    fig.add_trace(
        go.Bar(name="PR-AUC (val)", x=model_comp_df["model_name"], y=model_comp_df["val_pr_auc"], marker_color="#2563EB"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="ROC-AUC (val)", x=model_comp_df["model_name"], y=model_comp_df["val_roc_auc"], marker_color="#10B981"),
        row=1,
        col=1,
    )

    # 2. Threshold sweep
    fig.add_trace(
        go.Scatter(name="Precision", x=thr_df["threshold"], y=thr_df["precision"], mode="lines+markers", line=dict(color="#2563EB")),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(name="Recall", x=thr_df["threshold"], y=thr_df["recall"], mode="lines+markers", line=dict(color="#10B981")),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(name="F1", x=thr_df["threshold"], y=thr_df["f1"], mode="lines+markers", line=dict(color="#EF4444", width=3)),
        row=1,
        col=2,
    )

    # 3. Segment F1
    seg_labels = [f"{r['segment']}={r['value']}" for _, r in segment_df.iterrows()]
    fig.add_trace(
        go.Bar(name="Segment F1", x=seg_labels, y=segment_df["f1"], marker_color="#7C3AED", showlegend=False),
        row=2,
        col=1,
    )

    # 4. Review bombing spikes
    if not bombing_pd.empty:
        top_b = bombing_pd.head(8)
        b_labels = [f"{str(r['app_name'])[:20]} ({str(r['review_date'])[:10]})" for _, r in top_b.iterrows()]
        fig.add_trace(
            go.Bar(name="Z-score", y=b_labels, x=top_b["neg_z_score"], orientation="h", marker_color="#DC2626", showlegend=False),
            row=2,
            col=2,
        )

    test_pr = metrics_summary.get("test_pr_auc", "N/A")
    test_f1 = metrics_summary.get("test_f1", "N/A")
    winner = metrics_summary.get("winner_model", "N/A")
    fig.update_layout(
        title=f"Steam Cold-Start UGC & Review-Bombing Dashboard · Winner: {winner} (Test PR-AUC={test_pr}, F1={test_f1})",
        height=820,
        template="plotly_white",
        barmode="group",
    )

    out = pathlib.Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out
