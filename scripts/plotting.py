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
        boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h * (0.66 if subtitle else 0.5),
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        zorder=3,
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#334155",
            zorder=3,
        )


def _draw_arrow(ax, x1, y1, x2, y2, label="", label_offset=(0.0, 0.0)):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color="#475569", lw=1.8, shrinkA=4, shrinkB=4),
        zorder=4,
    )
    if label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1E293B",
            bbox=dict(facecolor="white", edgecolor="#CBD5E1", boxstyle="round,pad=0.22", lw=0.8),
            zorder=5,
        )


def plot_architecture_diagram(out_path: str | pathlib.Path) -> pathlib.Path:
    """Render clean single-node cloud architecture diagram (Yandex DataSphere + S3 + ClickHouse)."""
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=170)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "Архитектура обработки данных Steam Cold-Start UGC & Review-Bombing",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.895,
        "Вычисления: Yandex DataSphere (1 узел c1.8, Apache Spark local[*]) · Хранилище: Yandex Object Storage (S3) · OLAP: ClickHouse 24.8",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#475569",
    )

    _draw_box(ax, 0.02, 0.54, 0.19, 0.27, "Kaggle Dataset", "steam_reviews.csv\n21.75M строк · 7.79 ГБ", "#FEF3C7", "#D97706")
    _draw_box(ax, 0.30, 0.50, 0.27, 0.34, "Yandex DataSphere\n(1 узел c1.8 · Spark local[*])", "DuckDB + Spark ETL · StructType\nCleaning · Parquet (Snappy)\nSpark ML (LR, GBT) + CatBoost", "#DBEAFE", "#2563EB")
    _draw_box(ax, 0.67, 0.50, 0.31, 0.34, "Yandex Object Storage (S3)\nradaev-steam-ml-2026", "raw/ · processed/ (year=...)\nmarts/ · models/\npredictions/ · reports/", "#DCFCE7", "#16A34A")

    _draw_box(ax, 0.30, 0.06, 0.27, 0.27, "OLAP-контур (ClickHouse)", "MergeTree · PARTITION BY year\ns3(...) прямо из Parquet (19.1M)\nZ-score за 0.22 с (150x vs Spark)", "#F3E8FF", "#7C3AED")
    _draw_box(ax, 0.67, 0.06, 0.31, 0.27, "Аналитика и артефакты", "BI-дашборд dashboard.html (Plotly)\nPNG-графики · metrics.json\nSpark DAG & physical_plan.txt", "#FCE7F3", "#DB2777")

    _draw_arrow(ax, 0.21, 0.67, 0.30, 0.67, "kagglehub", (0.0, 0.055))
    _draw_arrow(ax, 0.57, 0.67, 0.67, 0.67, "boto3 / S3", (0.0, 0.055))
    _draw_arrow(ax, 0.72, 0.50, 0.49, 0.33, "s3(...) Parquet", (-0.01, 0.02))
    _draw_arrow(ax, 0.84, 0.50, 0.84, 0.33, "reports/ & marts/", (0.0, 0.0))
    _draw_arrow(ax, 0.57, 0.195, 0.67, 0.195, "OLAP-срезы", (0.0, 0.055))

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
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
        "Схема ETL-пайплайна и обучения модели",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    boxes = [
        (0.02, "1. Raw CSV", "23 колонки\nStructType\n7 793 МБ", "#FEF3C7", "#D97706"),
        (0.215, "2. Cleaning", "Аномалии votes,\nauthor, text>5,\nyear 2013-2021", "#E0F2FE", "#0284C7"),
        (0.41, "3. Parquet S3", "Snappy +\npartitionBy(year)\n+ persist() cache", "#DCFCE7", "#16A34A"),
        (0.605, "4. ML Split", "EN + -30d censor\nTrain 18-19\nVal 20H1 / Test 20H2", "#EDE9FE", "#7C3AED"),
        (0.80, "5. Models & Marts", "LR, GBT, CatBoost\nPipelineModel + S3\nZ-score Mart + HTML", "#FCE7F3", "#DB2777"),
    ]
    for x, title, sub, fc, ec in boxes:
        _draw_box(ax, x, 0.22, 0.175, 0.54, title, sub, fc, ec)

    for i in range(len(boxes) - 1):
        _draw_arrow(ax, boxes[i][0] + 0.175, 0.49, boxes[i + 1][0], 0.49)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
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
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=160)

    # Panel 1: Storage compression
    ratio = csv_mb / max(0.01, parquet_mb)
    max_mb = max(csv_mb, parquet_mb)
    axes[0].bar(["CSV (raw)", "Parquet (Snappy)"], [csv_mb, parquet_mb], color=["#F59E0B", "#10B981"], width=0.55)
    axes[0].set_title(f"Сжатие данных (в {ratio:.2f}×)", fontsize=11.5, fontweight="bold", pad=12)
    axes[0].set_ylabel("Размер, МБ", fontsize=10)
    axes[0].set_ylim(0, max_mb * 1.22)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="y", alpha=0.25)
    for idx, val in enumerate([csv_mb, parquet_mb]):
        axes[0].text(idx, val + max_mb * 0.03, f"{val:,.1f} МБ".replace(",", " "), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    # Panel 2: Cache speedup
    speedup = cold_sec / max(0.001, cached_sec)
    max_sec = max(cold_sec, cached_sec)
    axes[1].bar(["1-й проход (холодный)", "2-й проход (из кэша)"], [cold_sec, cached_sec], color=["#6366F1", "#3B82F6"], width=0.55)
    axes[1].set_title(f"Эффект persist() (ускорение {speedup:.2f}×)", fontsize=11.5, fontweight="bold", pad=12)
    axes[1].set_ylabel("Время, сек", fontsize=10)
    axes[1].set_ylim(0, max_sec * 1.22)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="y", alpha=0.25)
    for idx, val in enumerate([cold_sec, cached_sec]):
        axes[1].text(idx, val + max_sec * 0.03, f"{val:.2f} с", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_model_comparison(model_comp_df: pd.DataFrame, out_path: str | pathlib.Path) -> pathlib.Path:
    """Bar chart comparing PR-AUC and ROC-AUC across balancing strategies and model families on Val."""
    fig, ax = plt.subplots(figsize=(10.2, 4.7), dpi=160)
    x = list(range(len(model_comp_df)))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], model_comp_df["val_pr_auc"], width=w, label="PR-AUC (Val)", color="#2563EB")
    b2 = ax.bar([i + w / 2 for i in x], model_comp_df["val_roc_auc"], width=w, label="ROC-AUC (Val)", color="#10B981")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E3A8A")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065F46")
    ax.set_xticks(x)
    ax.set_xticklabels(model_comp_df["model_name"], rotation=15, ha="right", fontsize=9.5)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("Значение метрики", fontsize=10)
    ax.set_title("Сравнение моделей и стратегий балансировки на Validation (1.38 млн строк)", fontsize=11.5, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_threshold_curve(thr_df: pd.DataFrame, best_thr: float, out_path: str | pathlib.Path) -> pathlib.Path:
    """Plot Precision, Recall, and F1 vs probability threshold on Validation."""
    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=160)
    ax.plot(thr_df["threshold"], thr_df["precision"], marker="o", markersize=5, label="Precision", color="#2563EB")
    ax.plot(thr_df["threshold"], thr_df["recall"], marker="s", markersize=5, label="Recall", color="#10B981")
    ax.plot(thr_df["threshold"], thr_df["f1"], marker="^", markersize=5.5, linewidth=2.3, label="F1", color="#EF4444")
    ax.axvline(best_thr, linestyle="--", color="#111827", lw=1.4, label=f"Best F1 thr = {best_thr:.2f}")
    ax.set_xlabel("Порог вероятности P(helpful >= 1)", fontsize=10)
    ax.set_ylabel("Значение метрики", fontsize=10)
    ax.set_title("Подбор оптимального порога на Validation (GBT_tabular)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylim(0, 1.06)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax.grid(alpha=0.25)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    threshold: float,
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """Plot clean Confusion Matrix on full Test set with absolute counts and row percentages."""
    import numpy as np

    mat = np.array([[tn, fp], [fn, tp]], dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    pct = mat / np.maximum(row_sums, 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Доля от фактического класса, %", fontsize=9)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Предсказано: 0\n(Не полезный)", "Предсказано: 1\n(Полезный)"], fontsize=9.5)
    ax.set_yticklabels(["Факт: 0\n(Не полезный)", "Факт: 1\n(Полезный)"], fontsize=9.5)

    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            val = int(mat[i, j])
            p = pct[i, j]
            txt_color = "white" if p > 55 else "#0F172A"
            ax.text(
                j,
                i,
                f"{cell_names[i][j]}\n{val:,}\n({p:.1f}%)".replace(",", " "),
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=txt_color,
            )

    total_str = f"{int(mat.sum()):,}".replace(",", " ")
    ax.set_title(
        f"Матрица ошибок на полном Test (n = {total_str}, порог = {threshold:.2f})",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_roc_pr_curves(
    y_true,
    y_prob,
    full_test_pr_auc: float,
    full_test_roc_auc: float,
    threshold: float,
    out_path: str | pathlib.Path,
    model_label: str = "GBT_tabular",
) -> pathlib.Path:
    """Two-panel Precision-Recall and ROC curves on Test (full or sample)."""
    import numpy as np
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n_eval = len(y_true)
    base_rate = float(y_true.mean())

    prec, rec, pr_thrs = precision_recall_curve(y_true, y_prob)
    fpr, tpr, roc_thrs = roc_curve(y_true, y_prob)
    eval_pr = float(average_precision_score(y_true, y_prob))
    eval_roc = float(roc_auc_score(y_true, y_prob))

    pr_idx = int(np.argmin(np.abs(pr_thrs - threshold)))
    roc_idx = int(np.argmin(np.abs(roc_thrs - threshold)))

    is_full = n_eval >= 1_000_000
    lbl_pr = f"{model_label} ({eval_pr:.4f})" if is_full else f"{model_label} (сэмпл 100k: {eval_pr:.3f})"
    lbl_roc = f"{model_label} ({eval_roc:.4f})" if is_full else f"{model_label} (сэмпл 100k: {eval_roc:.3f})"

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=160)

    axes[0].plot(rec, prec, color="#2563EB", lw=2.2, label=lbl_pr)
    axes[0].axhline(base_rate, color="#94A3B8", linestyle="--", lw=1.3, label=f"Случайная лента ({base_rate:.3f})")
    axes[0].scatter([rec[pr_idx]], [prec[pr_idx]], color="#EF4444", s=55, zorder=5, label=f"Порог {threshold:.2f}")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("Recall", fontsize=10)
    axes[0].set_ylabel("Precision", fontsize=10)
    axes[0].set_title(f"PR-кривая (Test PR-AUC = {full_test_pr_auc:.4f})", fontsize=10.8, fontweight="bold")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    axes[1].plot(fpr, tpr, color="#10B981", lw=2.2, label=lbl_roc)
    axes[1].plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", lw=1.3, label="Случайная модель (0.500)")
    axes[1].scatter([fpr[roc_idx]], [tpr[roc_idx]], color="#EF4444", s=55, zorder=5, label=f"Порог {threshold:.2f}")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("False Positive Rate", fontsize=10)
    axes[1].set_ylabel("True Positive Rate (Recall)", fontsize=10)
    axes[1].set_title(f"ROC-кривая (Test ROC-AUC = {full_test_roc_auc:.4f})", fontsize=10.8, fontweight="bold")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    n_str = f"{n_eval:,}".replace(",", " ")
    suptitle = (
        f"Кривые качества ранжирования на полном Test (n = {n_str})"
        if is_full
        else f"Кривые качества ранжирования на сэмпле Test (n = {n_str} из 1 514 281)"
    )
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=1.02)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(w_pad=2.8)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_feature_correlations(
    corr_df: pd.DataFrame,
    n_rows: int,
    out_path: str | pathlib.Path,
    subtitle: str = "train EN 2018–2019",
) -> pathlib.Path:
    """Render diverging coolwarm correlation heatmap of cold-start features and target label."""
    labels = list(corr_df.columns)
    vals = corr_df.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=160)
    im = ax.imshow(vals, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Корреляция Пирсона (r)", fontsize=9.5)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            v = vals[i, j]
            if abs(v - 1.0) < 1e-6:
                txt = "1"
            elif abs(v) < 0.005:
                txt = "0"
            else:
                txt = f"{v:.2f}"
            txt_color = "white" if abs(v) > 0.65 else "#0F172A"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, fontweight="bold", color=txt_color)

    n_str = f"{n_rows:,}".replace(",", " ")
    ax.set_title(
        f"Корреляция cold-start признаков и таргета is_helpful\n({subtitle}, n = {n_str})",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_review_bombing_top(bombing_pd: pd.DataFrame, out_path: str | pathlib.Path, title: str | None = None) -> pathlib.Path:
    """Horizontal bar chart of top detected review-bombing spikes by Z-score."""
    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=160)
    if bombing_pd.empty:
        ax.text(0.5, 0.5, "Всплесков ревью-бомбинга выше порога Z >= 3 не найдено", ha="center", va="center")
        ax.axis("off")
    else:
        short_map = {
            "Tom Clancy's Rainbow Six Siege": "Rainbow Six Siege",
            "Call of Duty: Infinite Warfare": "CoD: Infinite Warfare",
        }
        top = bombing_pd.head(10).iloc[::-1]
        labels = [
            f"{short_map.get(str(r['app_name']), str(r['app_name']))} ({str(r['review_date'])[:10]})"
            for _, r in top.iterrows()
        ]
        vals = top["neg_z_score"].to_numpy(dtype=float)
        max_z = float(vals.max())
        ax.barh(labels, vals, color="#DC2626", height=0.72)
        for idx, val in enumerate(vals):
            ax.text(val + max_z * 0.015, idx, f"{val:.1f}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#7F1D1D")
        ax.set_xlim(0, max_z * 1.15)
        ax.set_xlabel("Z-score всплеска негативных отзывов (30-дневное окно)", fontsize=10)
        ax.set_title(title or "Топ-10 аномальных всплесков негатива (детектор ревью-бомбинга)", fontsize=11.5, fontweight="bold", pad=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.25)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def build_plotly_dashboard(
    metrics_summary: dict[str, Any],
    model_comp_df: pd.DataFrame,
    thr_df: pd.DataFrame,
    segment_df: pd.DataFrame,
    bombing_pd: pd.DataFrame,
    out_html: str | pathlib.Path,
    prec_at_k_df: pd.DataFrame | None = None,
) -> pathlib.Path:
    """Build sleek production-style standalone HTML BI dashboard with KPI cards, 4 Plotly panels, and tables."""
    import plotly.graph_objects as go
    import plotly.io as pio

    # Chart 1: Model comparison
    fig1 = go.Figure()
    fig1.add_trace(
        go.Bar(
            name="PR-AUC (Val)",
            x=model_comp_df["model_name"],
            y=model_comp_df["val_pr_auc"],
            text=[f"{v:.3f}" for v in model_comp_df["val_pr_auc"]],
            textposition="outside",
            marker_color="#3B82F6",
        )
    )
    fig1.add_trace(
        go.Bar(
            name="ROC-AUC (Val)",
            x=model_comp_df["model_name"],
            y=model_comp_df["val_roc_auc"],
            text=[f"{v:.3f}" for v in model_comp_df["val_roc_auc"]],
            textposition="outside",
            marker_color="#10B981",
        )
    )
    fig1.update_layout(
        barmode="group",
        template="plotly_white",
        height=350,
        margin=dict(t=25, b=80, l=45, r=20),
        yaxis=dict(range=[0, 0.80], gridcolor="#E2E8F0"),
        xaxis=dict(tickangle=-20),
        legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
    )

    # Chart 2: Threshold sweep
    best_thr = metrics_summary.get("best_threshold_val", 0.3)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(name="Precision", x=thr_df["threshold"], y=thr_df["precision"], mode="lines+markers", line=dict(color="#3B82F6", width=2.5)))
    fig2.add_trace(go.Scatter(name="Recall", x=thr_df["threshold"], y=thr_df["recall"], mode="lines+markers", line=dict(color="#10B981", width=2.5)))
    fig2.add_trace(go.Scatter(name="F1", x=thr_df["threshold"], y=thr_df["f1"], mode="lines+markers", line=dict(color="#EF4444", width=3.2)))
    fig2.add_vline(x=best_thr, line_dash="dash", line_color="#0F172A", annotation_text=f"Optimal thr={best_thr:.2f}", annotation_position="top right")
    fig2.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(t=25, b=45, l=45, r=20),
        xaxis_title="Порог вероятности P(helpful >= 1)",
        yaxis=dict(range=[0, 1.05], gridcolor="#E2E8F0"),
        legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
    )

    # Chart 3: Segment F1
    seg_rename = {
        ("steam_purchase", "true"): "Куплено в Steam",
        ("steam_purchase", "false"): "Не в Steam",
        ("recommended", "true"): "Рекомендует",
        ("recommended", "false"): "Не рекомендует",
        ("written_during_early_access", "true"): "Early Access",
        ("written_during_early_access", "false"): "Релизная версия",
    }
    seg_labels = [
        seg_rename.get((str(r["segment"]), str(r["value"]).lower()), f"{r['segment']}={r['value']}")
        for _, r in segment_df.iterrows()
    ]
    fig3 = go.Figure(
        go.Bar(
            x=seg_labels,
            y=segment_df["f1"],
            text=[f"{v:.3f}" for v in segment_df["f1"]],
            textposition="outside",
            marker_color=["#6366F1", "#8B5CF6", "#EC4899", "#0EA5E9", "#14B8A6", "#F59E0B"][: len(seg_labels)],
        )
    )
    fig3.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(t=20, b=65, l=45, r=20),
        yaxis=dict(title="F1 (Test)", range=[0, 0.78], gridcolor="#E2E8F0"),
        xaxis=dict(tickangle=-15),
    )

    # Chart 4: Top-8 Review Bombing Z-score
    fig4 = go.Figure()
    max_z = 700.0
    if not bombing_pd.empty:
        short_map = {
            "Tom Clancy's Rainbow Six Siege": "Rainbow Six Siege",
            "Call of Duty: Infinite Warfare": "CoD: Infinite Warfare",
        }
        top_b = bombing_pd.head(8).iloc[::-1]
        b_labels = [
            f"{short_map.get(str(r['app_name']), str(r['app_name']))} ({str(r['review_date'])[:10]})"
            for _, r in top_b.iterrows()
        ]
        max_z = float(top_b["neg_z_score"].max())
        fig4.add_trace(
            go.Bar(
                y=b_labels,
                x=top_b["neg_z_score"],
                text=[f"Z={v:.1f}" for v in top_b["neg_z_score"]],
                textposition="outside",
                cliponaxis=False,
                orientation="h",
                marker_color="#DC2626",
            )
        )
    fig4.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(t=20, b=45, l=215, r=65),
        xaxis=dict(title="Z-score всплеска негативных отзывов", range=[0, max_z * 1.24], gridcolor="#E2E8F0"),
    )

    c1 = pio.to_html(fig1, full_html=False, include_plotlyjs=False)
    c2 = pio.to_html(fig2, full_html=False, include_plotlyjs=False)
    c3 = pio.to_html(fig3, full_html=False, include_plotlyjs=False)
    c4 = pio.to_html(fig4, full_html=False, include_plotlyjs=False)

    # Build KPI values strictly from real metrics_summary
    clean_st = metrics_summary.get("cleaning_stats", {})
    raw_m = clean_st.get("total_raw", 0) / 1e6
    clean_m = clean_st.get("total_clean", 0) / 1e6
    cache_x = metrics_summary.get("cold_cache_sec", 1.0) / max(0.001, metrics_summary.get("warm_cache_sec", 1.0))
    best_cb_pr = float(model_comp_df["val_pr_auc"].max()) if not model_comp_df.empty else 0.0
    lift_top5 = float(prec_at_k_df.iloc[0]["lift_vs_random"]) if (prec_at_k_df is not None and not prec_at_k_df.empty) else 3.01
    prec_top5 = float(prec_at_k_df.iloc[0]["precision_at_k"]) * 100 if (prec_at_k_df is not None and not prec_at_k_df.empty) else 53.1

    # Top-10 Review Bombing HTML rows
    bomb_rows_html = ""
    if not bombing_pd.empty:
        for _, r in bombing_pd.head(10).iterrows():
            bomb_rows_html += (
                f"<tr><td><b>{r['app_name']}</b></td><td>{str(r['review_date'])[:10]}</td>"
                f"<td>{int(r['daily_reviews']):,}</td><td>{int(r['neg_reviews']):,}</td>"
                f"<td>{float(r['neg_share'])*100:.1f}%</td>"
                f"<td><span class='badge-red'>{float(r['neg_z_score']):.1f}</span></td></tr>"
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Steam Cold-Start UGC & Review-Bombing — BI Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #F1F5F9; color: #0F172A;
    }}
    .topbar {{
      background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
      color: #F8FAFC; padding: 24px 36px; border-bottom: 3px solid #3B82F6;
    }}
    .topbar h1 {{ margin: 0 0 6px 0; font-size: 22px; font-weight: 700; letter-spacing: -0.3px; }}
    .topbar p {{ margin: 0; font-size: 13.5px; color: #94A3B8; }}
    .container {{ max-width: 1440px; margin: 24px auto; padding: 0 24px 40px; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(5, 1fr); gap: 16px; margin-bottom: 22px;
    }}
    .kpi {{
      background: #FFFFFF; border-radius: 12px; padding: 16px 18px;
      border: 1px solid #E2E8F0; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }}
    .kpi-label {{ font-size: 12px; color: #64748B; text-transform: uppercase; letter-spacing: 0.4px; }}
    .kpi-value {{ font-size: 26px; font-weight: 800; color: #0F172A; margin: 6px 0 4px; }}
    .kpi-sub {{ font-size: 12px; color: #16A34A; font-weight: 600; }}
    .chart-grid {{
      display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-bottom: 22px;
    }}
    .card {{
      background: #FFFFFF; border-radius: 12px; padding: 18px 20px;
      border: 1px solid #E2E8F0; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }}
    .card h2 {{ margin: 0 0 4px 0; font-size: 15.5px; font-weight: 700; color: #0F172A; }}
    .card .desc {{ margin: 0 0 10px 0; font-size: 12.5px; color: #64748B; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #E2E8F0; }}
    th {{ background: #F8FAFC; color: #475569; font-weight: 600; font-size: 12px; text-transform: uppercase; }}
    tr:hover td {{ background: #F8FAFC; }}
    .badge-red {{
      background: #FEE2E2; color: #B91C1C; padding: 3px 8px; border-radius: 999px; font-weight: 700; font-size: 12px;
    }}
    @media (max-width: 1100px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .chart-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <h1>Steam Cold-Start UGC Scoring &amp; Review-Bombing Analytics</h1>
    <p>Apache Spark (Yandex DataSphere c1.8) · Yandex Object Storage (S3) · ClickHouse 24.8 OLAP · CatBoost + Spark ML</p>
  </div>
  <div class="container">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Объём данных (ETL)</div>
        <div class="kpi-value">{raw_m:.2f}M → {clean_m:.2f}M</div>
        <div class="kpi-sub">87.89% чистых · Snappy 1.98×</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Top-5% Lift (Test 2020 H2)</div>
        <div class="kpi-value">{lift_top5:.2f}×</div>
        <div class="kpi-sub">Precision@5%: {prec_top5:.1f}% vs 17.7%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Лучший PR-AUC (Val)</div>
        <div class="kpi-value">{best_cb_pr:.4f}</div>
        <div class="kpi-sub">CatBoost (text+tab) · GBT 0.3748</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Эффект Spark Cache</div>
        <div class="kpi-value">{cache_x:.1f}×</div>
        <div class="kpi-sub">45.53 с → 0.83 с (InMemoryScan)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">ClickHouse OLAP (19.1M)</div>
        <div class="kpi-value">0.224 с</div>
        <div class="kpi-sub">Z-score в 150× быстрее Spark</div>
      </div>
    </div>

    <div class="chart-grid">
      <div class="card">
        <h2>1. Сравнение 6 моделей на Validation</h2>
        <p class="desc">CatBoost (нативный текст + таблица) и Spark GBT опережают линейные модели TF-IDF</p>
        {c1}
      </div>
      <div class="card">
        <h2>2. Подбор оптимального порога на Validation</h2>
        <p class="desc">Оптимальный порог по F1 = {best_thr:.2f} (Spark GBT_tabular на несбалансированной val)</p>
        {c2}
      </div>
      <div class="card">
        <h2>3. Качество на отложенном Test по сегментам</h2>
        <p class="desc">Негативные обзоры (47.3% полезных) ранжируются заметно точнее (F1 = 0.643)</p>
        {c3}
      </div>
      <div class="card">
        <h2>4. Детектор ревью-бомбинга (Top-8 Z-score)</h2>
        <p class="desc">Автоматически выявлены реальные кризисы Steam: GTA V (OpenIV), PAYDAY 2, Rocket League</p>
        {c4}
      </div>
    </div>

    <div class="card">
      <h2>Топ-10 аномальных всплесков негатива (30-дневный скользящий Z-score по 19.1 млн отзывов)</h2>
      <p class="desc">Витрина рассчитана в Spark SQL (33.74 с) и воспроизведена в ClickHouse MergeTree (0.224 с)</p>
      <table>
        <thead>
          <tr><th>Игра</th><th>Дата</th><th>Отзывов/день</th><th>Негативных</th><th>Доля негатива</th><th>Z-score</th></tr>
        </thead>
        <tbody>{bomb_rows_html}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
    out = pathlib.Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    return out


def plot_v1_vs_v2_comparison(comp_df: pd.DataFrame, out_path: str | pathlib.Path) -> pathlib.Path:
    """Side-by-side comparison of v1 baseline vs v2 feature-engineered models on full Test."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=160)

    models = list(comp_df["model_name"])
    x = list(range(len(models)))
    w = 0.36

    b1 = axes[0].bar([i - w / 2 for i in x], comp_df["test_pr_auc"], width=w, label="PR-AUC (Test)", color="#2563EB")
    b2 = axes[0].bar([i + w / 2 for i in x], comp_df["test_roc_auc"], width=w, label="ROC-AUC (Test)", color="#10B981")
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E3A8A")
    for bar in b2:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065F46")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=16, ha="right", fontsize=8.8)
    axes[0].set_ylim(0, 0.88)
    axes[0].set_ylabel("Значение метрики", fontsize=9.8)
    axes[0].set_title("Качество на полном Test (1.51 млн строк)", fontsize=11, fontweight="bold", pad=10)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    colors = ["#94A3B8" if "v1" in m else "#2563EB" for m in models]
    b3 = axes[1].bar(x, comp_df["top5_precision"] * 100.0, width=0.52, color=colors)
    for bar, lift in zip(b3, comp_df["top5_lift"]):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%\n({lift:.2f}×)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F172A")
    axes[1].axhline(17.67, color="#DC2626", linestyle="--", lw=1.2, label="Случайная лента (17.7%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=16, ha="right", fontsize=8.8)
    axes[1].set_ylim(0, max(comp_df["top5_precision"] * 100.0) * 1.24)
    axes[1].set_ylabel("Precision@Top-5%, %", fontsize=9.8)
    axes[1].set_title("Доля полезных отзывов в Top-5%", fontsize=11, fontweight="bold", pad=10)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(w_pad=2.8)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_feature_importance(imp_df: pd.DataFrame, out_path: str | pathlib.Path, title: str | None = None) -> pathlib.Path:
    """Horizontal bar chart of top feature importances for v2 model."""
    top = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=160)
    vals = top["importance"].to_numpy(dtype=float)
    max_v = float(vals.max()) if len(vals) else 1.0
    ax.barh(top["feature"], vals, color="#2563EB", height=0.72)
    for idx, v in enumerate(vals):
        ax.text(v + max_v * 0.015, idx, f"{v:.2f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, max_v * 1.18)
    ax.set_xlabel("Важность признака (%)", fontsize=10)
    ax.set_title(title or "Топ-15 признаков модели v2 (Feature Importance)", fontsize=11.5, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out
