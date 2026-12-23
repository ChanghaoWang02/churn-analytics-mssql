"""训练用户流失预测模型并生成可解释性 / 评估产物。

流程（全部读取 SQL Server 特征视图 dbo.vw_user_rfm_features）：
1. 数据校验、目标对齐、EDA 摘要 -> artifacts/eda_summary.json；
2. 统计假设检验：Welch t-test（流失 vs 非流失的行为特征）+ 卡方检验（会员等级 × 流失）；
3. 5 折分层交叉验证（StratifiedKFold）对比 Logistic Regression / Random Forest / LightGBM；
4. 以平均 ROC-AUC 选择最优模型，用全量数据重训并封装为 ModelBundle；
5. 计算 SHAP 全局特征重要性与单样本归因，输出图和 JSON；
6. 写入 model.joblib / metrics.json / feature_importance.json 等产物。

用法：
    python -m src.train_model
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import PROJECT_ROOT, Settings, get_settings
from .db import load_features_dataframe, run_readonly_sql, to_jsonable
from .modeling import (
    ModelBundle,
    clean_transformed_name,
    humanize_feature_name,
    top_shap_factors,
)
from .schema import (
    CATEGORICAL_FEATURES,
    EVENT_TYPE_LABELS_ZH,
    FEATURE_COLUMNS,
    FEATURE_LABELS_ZH,
    FEATURES_VIEW,
    LEAKAGE_COLUMNS,
    NON_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PROJECT_NAME,
    PROJECT_VERSION,
    TARGET_COLUMN,
)

RANDOM_STATE = 42
N_SPLITS = 5
DECISION_THRESHOLD = 0.5
SELECTION_METRIC = "roc_auc"

METRIC_KEYS: tuple[str, ...] = ("roc_auc", "pr_auc", "f1", "precision", "recall")
METRIC_LABELS: dict[str, str] = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "f1": "F1-Score",
    "precision": "Precision",
    "recall": "Recall",
}
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}
EXPLAINER_KINDS: dict[str, str] = {
    "logistic_regression": "linear",
    "random_forest": "tree",
    "lightgbm": "tree",
}
RISK_LABELS_ZH: dict[str, str] = {"high": "高风险", "medium": "中风险", "low": "低风险"}


class TrainingError(RuntimeError):
    """训练前置条件或产物生成失败。"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_float(value: Any, digits: int = 6) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def _short_text(exc: BaseException, limit: int = 300) -> str:
    text = " ".join(str(exc).split())
    return text[:limit] + ("..." if len(text) > limit else "")


def _write_json(path: Path, payload: Any) -> None:
    """原子写入 JSON（先写临时文件再替换），禁止输出 NaN / Infinity。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = to_jsonable(payload)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def _atomic_joblib_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(payload, temp_path, compress=3)
    os.replace(temp_path, path)


def _relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# =============================================================================
# 数据读取与 EDA
# =============================================================================
def prepare_training_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """校验字段并把输入规范为模型可用的 DataFrame + 0/1 目标 Series。"""
    required = ["user_id", TARGET_COLUMN, *FEATURE_COLUMNS]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise TrainingError(
            "特征视图缺少必要字段：" + ", ".join(missing)
            + "。请先执行 python -m src.init_db 并确认 sql/02_feature_views.sql 已更新。"
        )

    frame = raw.copy().reset_index(drop=True)
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].where(frame[column].notna(), "未知").astype(str)

    target_raw = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    valid_mask = target_raw.notna()
    frame = frame.loc[valid_mask].reset_index(drop=True)
    target = target_raw.loc[valid_mask].astype(int).reset_index(drop=True)
    if len(frame) < 200:
        raise TrainingError(f"有效样本仅 {len(frame)} 条，至少需要 200 条；请先运行数据生成脚本。")
    if sorted(target.unique().tolist()) != [0, 1]:
        raise TrainingError("目标列 churn_label 必须同时包含 0 与 1 两类样本。")

    frame["user_id"] = pd.to_numeric(frame["user_id"], errors="coerce")
    frame[TARGET_COLUMN] = target
    return frame, target


def _group_churn_summary(frame: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    grouped = (
        frame.groupby(column, dropna=False)
        .agg(
            users=("user_id", "count"),
            churned_users=(TARGET_COLUMN, "sum"),
            churn_rate=(TARGET_COLUMN, "mean"),
            avg_monetary=("monetary", "mean"),
            avg_recency_days=("recency_days", "mean"),
        )
        .reset_index()
        .sort_values(["users", column], ascending=[False, True])
    )
    records: list[dict[str, Any]] = []
    for row in grouped.itertuples(index=False):
        records.append(
            {
                "group": str(getattr(row, column)),
                "users": int(row.users),
                "churned_users": int(row.churned_users),
                "churn_rate": _safe_float(row.churn_rate, 4),
                "avg_monetary": _safe_float(row.avg_monetary, 2),
                "avg_recency_days": _safe_float(row.avg_recency_days, 2),
            }
        )
    return records


def _numeric_overview(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    overview: dict[str, dict[str, Any]] = {}
    for column in NUMERIC_FEATURES:
        series = pd.to_numeric(frame[column], errors="coerce").dropna()
        if series.empty:
            overview[column] = {
                "label": FEATURE_LABELS_ZH.get(column, column),
                "missing": int(frame[column].isna().sum()),
            }
            continue
        overview[column] = {
            "label": FEATURE_LABELS_ZH.get(column, column),
            "missing": int(frame[column].isna().sum()),
            "mean": _safe_float(series.mean(), 4),
            "std": _safe_float(series.std(ddof=1), 4),
            "min": _safe_float(series.min(), 4),
            "p25": _safe_float(series.quantile(0.25), 4),
            "median": _safe_float(series.median(), 4),
            "p75": _safe_float(series.quantile(0.75), 4),
            "max": _safe_float(series.max(), 4),
        }
    return overview


def _event_type_summary(settings: Settings) -> list[dict[str, Any]]:
    """从 dbo.user_events 读取事件类型分布（失败时不阻塞训练）。"""
    try:
        result = run_readonly_sql(
            "SELECT event_type, COUNT_BIG(*) AS events, COUNT(DISTINCT user_id) AS users, "
            "CAST(SUM(CASE WHEN event_type = N'purchase' THEN amount ELSE 0 END) AS DECIMAL(18, 2)) AS gmv "
            "FROM dbo.user_events GROUP BY event_type ORDER BY events DESC",
            max_rows=100,
            settings=settings,
        )
        rows: list[dict[str, Any]] = []
        for row in result.rows:
            item = dict(row)
            event_type = str(item.get("event_type", ""))
            item["event_label"] = EVENT_TYPE_LABELS_ZH.get(event_type, event_type)
            rows.append(item)
        return rows
    except Exception as exc:  # noqa: BLE001 - EDA 附加信息，不应阻断主训练流程
        print(f"[eda] 事件分布查询跳过：{_short_text(exc)}")
        return []


def build_eda_summary(frame: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    """生成 JSON 友好的 EDA 摘要。"""
    churn_rate = float(frame[TARGET_COLUMN].mean())
    numeric_missing = int(frame[NUMERIC_FEATURES].isna().sum().sum())
    categorical_missing = int((frame[CATEGORICAL_FEATURES] == "未知").sum().sum())
    event_rows = _event_type_summary(settings)
    return {
        "generated_at": _utc_now(),
        "project": PROJECT_NAME,
        "version": PROJECT_VERSION,
        "rows": int(len(frame)),
        "churned_users": int(frame[TARGET_COLUMN].sum()),
        "churn_rate": _safe_float(churn_rate, 4),
        "feature_count_raw": len(FEATURE_COLUMNS),
        "numeric_feature_count": len(NUMERIC_FEATURES),
        "categorical_feature_count": len(CATEGORICAL_FEATURES),
        "missing": {
            "numeric_cells": numeric_missing,
            "categorical_as_unknown": categorical_missing,
        },
        "duplicate_user_ids": int(frame["user_id"].duplicated().sum()),
        "numeric_overview": _numeric_overview(frame),
        "churn_by_channel": _group_churn_summary(frame, "acquisition_channel"),
        "churn_by_membership_tier": _group_churn_summary(frame, "membership_tier"),
        "churn_by_rfm_segment": _group_churn_summary(frame, "rfm_segment"),
        "churn_by_gender": _group_churn_summary(frame, "gender"),
        "churn_by_city": _group_churn_summary(frame, "city"),
        "event_type_summary": event_rows,
        "event_type_totals": {
            "events": int(sum(int(item.get("events") or 0) for item in event_rows)),
            "top_event_types": [item.get("event_type") for item in event_rows[:3]],
        },
    }

# =============================================================================
# 统计假设检验
# =============================================================================
def run_hypothesis_tests(frame: pd.DataFrame, target: pd.Series) -> list[dict[str, Any]]:
    """执行 Welch t-test（多特征）与会员等级卡方独立性检验。"""
    tests: list[dict[str, Any]] = []
    alpha = 0.05
    churned_mask = target.to_numpy() == 1
    retained_mask = ~churned_mask

    for feature, hypothesis_text in (
        ("recency_days", "流失组与非流失组的最近活跃间隔均值相同"),
        ("frequency", "流失组与非流失组的历史购买次数均值相同"),
        ("monetary", "流失组与非流失组的累计消费金额均值相同"),
    ):
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        churned_values = values[churned_mask]
        retained_values = values[retained_mask]
        churned_values = churned_values[np.isfinite(churned_values)]
        retained_values = retained_values[np.isfinite(retained_values)]
        if len(churned_values) < 2 or len(retained_values) < 2:
            continue
        statistic, p_value = stats.ttest_ind(
            churned_values, retained_values, equal_var=False, nan_policy="omit"
        )
        p_float = float(p_value) if np.isfinite(p_value) else 1.0
        significant = bool(p_float < alpha)
        mean_churned = float(np.mean(churned_values))
        mean_retained = float(np.mean(retained_values))
        direction = "高于" if mean_churned > mean_retained else "低于"
        tests.append(
            {
                "id": f"welch_ttest_{feature}",
                "method": "Welch's t-test（异方差双样本 t 检验）",
                "feature": feature,
                "feature_label": FEATURE_LABELS_ZH.get(feature, feature),
                "null_hypothesis": hypothesis_text,
                "alpha": alpha,
                "group_churned": {"n": int(len(churned_values)), "mean": _safe_float(mean_churned, 4)},
                "group_retained": {"n": int(len(retained_values)), "mean": _safe_float(mean_retained, 4)},
                "mean_difference": _safe_float(mean_churned - mean_retained, 4),
                "statistic": _safe_float(statistic, 6),
                "p_value": float(f"{p_float:.6g}"),
                "significant": significant,
                "conclusion": (
                    f"p={p_float:.4g} {'<' if significant else '>='} 0.05，"
                    + ("拒绝原假设：" if significant else "不拒绝原假设：")
                    + f"流失组该指标均值{direction}非流失组。"
                ),
            }
        )

    contingency = pd.crosstab(frame["membership_tier"], target)
    if contingency.shape[0] >= 2 and contingency.shape[1] == 2:
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency.to_numpy())
        p_float = float(p_value) if np.isfinite(p_value) else 1.0
        n_obs = int(contingency.to_numpy().sum())
        min_dimension = max(1, min(contingency.shape) - 1)
        cramers_v = float(np.sqrt(chi2 / (n_obs * min_dimension))) if n_obs > 0 else 0.0
        significant = bool(p_float < alpha)
        tests.append(
            {
                "id": "chi2_membership_tier_churn",
                "method": "卡方独立性检验（Chi-square test of independence）",
                "feature": "membership_tier",
                "feature_label": "会员等级",
                "null_hypothesis": "会员等级与是否流失相互独立",
                "alpha": alpha,
                "degrees_of_freedom": int(dof),
                "statistic": _safe_float(chi2, 6),
                "p_value": float(f"{p_float:.6g}"),
                "cramers_v": _safe_float(cramers_v, 4),
                "min_expected_frequency": _safe_float(expected.min(), 4),
                "significant": significant,
                "conclusion": (
                    f"p={p_float:.4g} {'<' if significant else '>='} 0.05，"
                    + ("会员等级与流失显著相关。" if significant else "未发现会员等级与流失显著相关。")
                ),
            }
        )
    return tests


# =============================================================================
# 模型与 5 折交叉验证
# =============================================================================
def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_model_specs() -> dict[str, Pipeline]:
    """三种模型共享同一预处理，避免特征口径差异影响对比公平性。"""
    specs: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=11,
            min_samples_leaf=5,
            min_samples_split=8,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "lightgbm": LGBMClassifier(
            objective="binary",
            n_estimators=350,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.2,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
            force_col_wise=True,
        ),
    }
    return {
        key: Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])
        for key, model in specs.items()
    }


def _compute_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
    }


def _aggregate_folds(fold_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    aggregated: dict[str, dict[str, Any]] = {}
    for metric in METRIC_KEYS:
        values = np.asarray([record["metrics"][metric] for record in fold_records], dtype=float)
        aggregated[metric] = {
            "mean": _safe_float(values.mean(), 6),
            "std": _safe_float(values.std(ddof=1), 6) if len(values) > 1 else 0.0,
            "values": [_safe_float(value, 6) for value in values],
        }
    return aggregated


def cross_validate_models(
    frame: pd.DataFrame,
    target: pd.Series,
) -> dict[str, dict[str, Any]]:
    """对三种模型执行相同划分的 5 折分层交叉验证。"""
    features = frame[FEATURE_COLUMNS].reset_index(drop=True)
    y = target.to_numpy(dtype=int)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(splitter.split(features, y))
    specs = build_model_specs()
    results: dict[str, dict[str, Any]] = {}

    for model_key, pipeline in specs.items():
        folds: list[dict[str, Any]] = []
        started = time.perf_counter()
        print(f"[cv] {MODEL_DISPLAY_NAMES[model_key]}: 开始 {N_SPLITS} 折训练 ...")
        for fold_number, (train_index, valid_index) in enumerate(splits, start=1):
            fitted = clone(pipeline)
            x_train = features.iloc[train_index]
            x_valid = features.iloc[valid_index]
            y_train = y[train_index]
            y_valid = y[valid_index]
            fitted.fit(x_train, y_train)
            probabilities = fitted.predict_proba(x_valid)[:, 1]
            metrics = _compute_metrics(y_valid, probabilities, DECISION_THRESHOLD)
            folds.append(
                {
                    "fold": fold_number,
                    "n_train": int(len(train_index)),
                    "n_valid": int(len(valid_index)),
                    "positive_rate_train": _safe_float(y_train.mean(), 4),
                    "positive_rate_valid": _safe_float(y_valid.mean(), 4),
                    "metrics": {key: _safe_float(value, 6) for key, value in metrics.items()},
                }
            )
            print(
                f"  fold {fold_number}/{N_SPLITS}: "
                + ", ".join(f"{METRIC_LABELS[key]}={metrics[key]:.4f}" for key in METRIC_KEYS)
            )
        elapsed = round(time.perf_counter() - started, 2)
        results[model_key] = {
            "display_name": MODEL_DISPLAY_NAMES[model_key],
            "explainer_kind": EXPLAINER_KINDS[model_key],
            "metrics": _aggregate_folds(folds),
            "folds": folds,
            "elapsed_seconds": elapsed,
        }
        print(f"[cv] {MODEL_DISPLAY_NAMES[model_key]} 完成，耗时 {elapsed:.1f}s")
    return results


def print_model_comparison(results: dict[str, dict[str, Any]], best_key: str) -> None:
    """在终端打印清晰的均值 ± 标准差对比表。"""
    header = (
        f"{'Model':<24}{'ROC-AUC':>15}{'PR-AUC':>15}"
        f"{'F1-Score':>15}{'Precision':>15}{'Recall':>15}"
    )
    width = len(header)
    print("\n" + "=" * width)
    print(f"{N_SPLITS}-Fold Stratified CV model comparison (threshold={DECISION_THRESHOLD:.1f})")
    print("=" * width)
    print(header)
    print("-" * width)
    for model_key, payload in results.items():
        name = payload["display_name"] + (" *" if model_key == best_key else "")
        row = f"{name:<24}"
        for metric in METRIC_KEYS:
            stats_payload = payload["metrics"][metric]
            cell = f"{stats_payload['mean']:.4f} ± {stats_payload['std']:.4f}"
            row += f"{cell:>15}"
        print(row)
    print("-" * width)
    print(f"* 最优模型（按 {METRIC_LABELS[SELECTION_METRIC]} 均值选择）：{results[best_key]['display_name']}")
    print("=" * width)


def select_best_model(results: dict[str, dict[str, Any]]) -> str:
    return sorted(
        results,
        key=lambda key: (
            results[key]["metrics"][SELECTION_METRIC]["mean"] or -1.0,
            results[key]["metrics"]["pr_auc"]["mean"] or -1.0,
        ),
        reverse=True,
    )[0]

# =============================================================================
# SHAP 可解释性产物（全局重要性 + 样本级归因）
# =============================================================================
CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "PingFang SC",
    "Arial Unicode MS",
)
SHAP_SAMPLE_SIZE = 320
SHAP_TOP_N = 15
SHAP_SINGLE_TOP_K = 5


def _setup_matplotlib() -> bool:
    """配置无界面绘图后端与中文字体；返回是否找到可用中文字体。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: F401
    from matplotlib import font_manager, rcParams

    available = {font.name for font in font_manager.fontManager.ttflist}
    chosen = next((name for name in CJK_FONT_CANDIDATES if name in available), None)
    rcParams["axes.unicode_minus"] = False
    if chosen:
        rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    else:
        rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return chosen is not None


def _sample_rows(
    frame: pd.DataFrame,
    target: pd.Series,
    size: int = SHAP_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """按流失 / 未流失分层抽样，保证 SHAP 背景覆盖两类样本。"""
    if len(frame) <= size:
        return frame.reset_index(drop=True)
    rng = np.random.default_rng(random_state)
    labels = target.to_numpy(dtype=int)
    chosen: list[int] = []
    for label in (0, 1):
        positions = np.flatnonzero(labels == label)
        if positions.size == 0:
            continue
        share = max(1, int(round(size * positions.size / len(frame))))
        share = min(share, positions.size)
        chosen.extend(int(index) for index in rng.choice(positions, size=share, replace=False))
    if not chosen:  # 理论上不会发生，兜底
        return frame.sample(n=size, random_state=random_state).reset_index(drop=True)
    return frame.iloc[sorted(chosen)].reset_index(drop=True)


def _raw_value_for_feature(feature_name: str, row: pd.Series) -> Any:
    """取 SHAP 特征对应的原始取值；One-Hot 展开列回退到所属原始类别列。"""
    if feature_name in FEATURE_COLUMNS:
        return to_jsonable(row.get(feature_name))
    base = next(
        (column for column in CATEGORICAL_FEATURES if feature_name.startswith(column + "_")),
        None,
    )
    return to_jsonable(row.get(base)) if base else None


def _display_feature_names(columns: Any, use_cjk: bool) -> list[str]:
    if use_cjk:
        return [humanize_feature_name(str(column)) for column in columns]
    return [clean_transformed_name(str(column)) for column in columns]


def _save_shap_artifacts(
    bundle: ModelBundle,
    frame: pd.DataFrame,
    target: pd.Series,
    settings: Settings,
) -> dict[str, Any]:
    """计算 SHAP 全局重要性、单样本归因，并保存 JSON 与 PNG 图。"""
    import matplotlib.pyplot as plt
    import shap

    use_cjk = _setup_matplotlib()
    artifacts_dir = settings.artifacts_path
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    sample = _sample_rows(frame, target, SHAP_SAMPLE_SIZE)
    contributions, base_value = bundle.explain(sample)
    values = contributions.to_numpy(dtype=float)
    feature_names = [str(column) for column in contributions.columns]
    display_names = _display_feature_names(feature_names, use_cjk)

    mean_abs = np.abs(values).mean(axis=0)
    mean_signed = values.mean(axis=0)
    order = np.argsort(mean_abs)[::-1]

    importance_rows: list[dict[str, Any]] = []
    for rank, index in enumerate(order, start=1):
        importance_rows.append(
            {
                "rank": int(rank),
                "feature": clean_transformed_name(feature_names[index]),
                "label": display_names[index],
                "mean_abs_shap": _safe_float(mean_abs[index], 6),
                "mean_signed_shap": _safe_float(mean_signed[index], 6),
                "direction": "increases_risk" if mean_signed[index] >= 0 else "decreases_risk",
            }
        )

    importance_payload = {
        "generated_at": _utc_now(),
        "model_name": bundle.model_name,
        "explainer_kind": bundle.explainer_kind,
        "value_space": "model raw output / log-odds（正值表示提升流失风险）",
        "sample_size": int(len(sample)),
        "base_value": _safe_float(base_value, 6),
        "n_features_transformed": len(feature_names),
        "top_features": importance_rows[:SHAP_TOP_N],
        "all_features": importance_rows,
    }
    _write_json(settings.feature_importance_path, importance_payload)

    # ---------------- 全局重要性条形图（主产物 shap_summary.png） ----------------
    plot_indices = order[: min(SHAP_TOP_N, len(order))][::-1]
    bar_colors = ["#DC2626" if mean_signed[index] >= 0 else "#2563EB" for index in plot_indices]
    fig, ax = plt.subplots(figsize=(10, 7))
    y_positions = np.arange(len(plot_indices))
    bar_values = mean_abs[plot_indices]
    ax.barh(y_positions, bar_values, color=bar_colors, height=0.66)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([display_names[index] for index in plot_indices], fontsize=9)
    ax.set_xlabel("mean(|SHAP value|)")
    model_display = MODEL_DISPLAY_NAMES.get(bundle.model_name, bundle.model_name)
    ax.set_title(
        f"SHAP 全局特征重要性 Top {len(plot_indices)}（{model_display}，红=提升流失风险 / 蓝=降低）"
        if use_cjk
        else f"SHAP Global Feature Importance Top {len(plot_indices)} ({model_display})",
        fontsize=12,
        pad=12,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    x_max = float(bar_values.max()) if len(bar_values) else 1.0
    ax.set_xlim(0, x_max * 1.18 if x_max > 0 else 1.0)
    for y_position, value in zip(y_positions, bar_values):
        ax.text(
            float(value) + x_max * 0.012,
            float(y_position),
            f"{float(value):.4f}",
            va="center",
            fontsize=8,
            color="#334155",
        )
    fig.tight_layout()
    fig.savefig(settings.shap_summary_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---------------- SHAP beeswarm 图（可选增强产物） ----------------
    beeswarm_path = artifacts_dir / "shap_beeswarm.png"
    beeswarm_created = False
    try:
        prepared = bundle.prepare(sample)
        transformed = np.asarray(bundle.preprocessor.transform(prepared), dtype=float)
        plt.figure(figsize=(10, 7))
        shap.summary_plot(
            values,
            transformed,
            feature_names=display_names,
            max_display=SHAP_TOP_N,
            show=False,
            plot_type="dot",
            color_bar=True,
        )
        plt.gca().set_title(
            f"SHAP beeswarm（样本 n={len(sample)}）" if use_cjk else f"SHAP beeswarm (n={len(sample)})",
            fontsize=12,
        )
        current_figure = plt.gcf()
        current_figure.tight_layout()
        current_figure.savefig(beeswarm_path, dpi=160, bbox_inches="tight")
        beeswarm_created = True
    except Exception as exc:  # noqa: BLE001 - 增强图失败不影响主流程
        print(f"[shap] beeswarm 图生成跳过：{_short_text(exc)}")
    finally:
        plt.close("all")

    # ---------------- 单样本归因 JSON ----------------
    probabilities = bundle.predict_proba(sample)
    top_position = int(np.argmax(probabilities))
    single_row = sample.iloc[[top_position]]
    single_probability = float(probabilities[top_position])
    single_contributions, single_base = bundle.explain(single_row)
    factors = top_shap_factors(single_contributions.iloc[0], top_k=SHAP_SINGLE_TOP_K)
    risk_level = bundle.risk_level(single_probability)
    for factor in factors:
        factor["raw_value"] = _raw_value_for_feature(str(factor["feature"]), single_row.iloc[0])

    single_payload = {
        "generated_at": _utc_now(),
        "description": f"在用于 SHAP 的分层样本（n={len(sample)}）中预测流失概率最高的样本",
        "user_id": to_jsonable(single_row.iloc[0].get("user_id")),
        "predicted_probability": _safe_float(single_probability, 6),
        "threshold": float(bundle.threshold),
        "risk_level": risk_level,
        "risk_label_zh": RISK_LABELS_ZH.get(risk_level, ""),
        "base_value": _safe_float(single_base, 6),
        "top_factors": factors,
        "raw_features": {
            column: to_jsonable(single_row.iloc[0].get(column)) for column in FEATURE_COLUMNS
        },
    }
    _write_json(settings.shap_example_path, single_payload)

    print(
        "[shap] 可解释性产物已生成："
        + _relative_path(settings.shap_summary_path)
        + (f"、{_relative_path(beeswarm_path)}" if beeswarm_created else "")
        + f"、{_relative_path(settings.feature_importance_path)}、{_relative_path(settings.shap_example_path)}"
    )
    return {
        "single_payload": single_payload,
        "beeswarm_created": beeswarm_created,
        "shap_summary": _relative_path(settings.shap_summary_path),
        "shap_beeswarm": _relative_path(beeswarm_path) if beeswarm_created else None,
        "sample_size": int(len(sample)),
    }


# =============================================================================
# 主流程
# =============================================================================
def train_and_evaluate(settings: Settings | None = None) -> dict[str, Any]:
    """端到端训练：读数 -> EDA -> 假设检验 -> 5 折 CV -> 重训 -> SHAP -> 落盘。"""
    current = settings or get_settings()
    started = time.perf_counter()
    artifacts_dir = current.artifacts_path
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 82)
    print(f"{PROJECT_NAME} · v{PROJECT_VERSION} · 模型训练")
    print(f"特征视图：{FEATURES_VIEW} | 产物目录：{_relative_path(artifacts_dir)}")
    print("=" * 82)

    # 1) 读取 + 校验 + EDA
    print(f"\n[1/6] 从 {FEATURES_VIEW} 读取训练数据 ...")
    raw = load_features_dataframe(settings=current)
    frame, target = prepare_training_frame(raw)
    eda = build_eda_summary(frame, current)
    _write_json(current.eda_summary_path, eda)
    print(
        f"  有效样本 {len(frame):,} | 流失 {int(target.sum()):,} ({float(target.mean()):.2%}) | "
        f"原始特征 {len(FEATURE_COLUMNS)} 个（数值 {len(NUMERIC_FEATURES)} / 类别 {len(CATEGORICAL_FEATURES)}）"
    )
    print("  已排除非特征列：" + ", ".join(NON_FEATURE_COLUMNS))
    print(f"  EDA 摘要 -> {_relative_path(current.eda_summary_path)}")

    # 2) 统计假设检验
    print("\n[2/6] 统计假设检验（alpha=0.05）")
    tests = run_hypothesis_tests(frame, target)
    for test in tests:
        print(
            f"  - {test['id']}: statistic={test['statistic']}, "
            f"p-value={test['p_value']:.4g} -> {test['conclusion']}"
        )
    if not tests:
        print("  （样本分组不足，未产生有效检验结果）")

    # 3) 5 折分层交叉验证
    print(f"\n[3/6] {N_SPLITS} 折分层交叉验证（StratifiedKFold, shuffle=True, seed={RANDOM_STATE}）")
    cv_results = cross_validate_models(frame, target)
    best_key = select_best_model(cv_results)
    print_model_comparison(cv_results, best_key)

    # 4) 全量数据重训最优模型并封装 ModelBundle
    best_display = MODEL_DISPLAY_NAMES[best_key]
    print(f"\n[4/6] 使用全量数据重训最优模型：{best_display} ...")
    best_pipeline = clone(build_model_specs()[best_key])
    best_pipeline.fit(frame[FEATURE_COLUMNS], target.to_numpy(dtype=int))
    best_cv_metrics = {
        metric: {
            "mean": cv_results[best_key]["metrics"][metric]["mean"],
            "std": cv_results[best_key]["metrics"][metric]["std"],
        }
        for metric in METRIC_KEYS
    }
    trained_at = _utc_now()
    bundle = ModelBundle.build(
        pipeline=best_pipeline,
        model_name=best_key,
        training_frame=frame,
        threshold=DECISION_THRESHOLD,
        explainer_kind=EXPLAINER_KINDS[best_key],
        metrics={
            "display_name": best_display,
            "cv": best_cv_metrics,
            "n_splits": N_SPLITS,
            "selection_metric": SELECTION_METRIC,
            "decision_threshold": DECISION_THRESHOLD,
        },
        trained_at=trained_at,
        random_state=RANDOM_STATE,
    )
    _atomic_joblib_dump(bundle, current.model_path)
    print(f"  模型 Bundle -> {_relative_path(current.model_path)}")

    # 5) SHAP 可解释性
    print("\n[5/6] 计算 SHAP 全局重要性与单样本归因 ...")
    shap_info: dict[str, Any] = {
        "shap_summary": _relative_path(current.shap_summary_path),
        "shap_beeswarm": None,
        "feature_importance": _relative_path(current.feature_importance_path),
        "shap_single_example": _relative_path(current.shap_example_path),
        "sample_size": 0,
        "error": None,
    }
    shap_single: dict[str, Any] | None = None
    try:
        shap_result = _save_shap_artifacts(bundle, frame, target, current)
        shap_info.update(
            {
                "shap_summary": shap_result["shap_summary"],
                "shap_beeswarm": shap_result["shap_beeswarm"],
                "sample_size": shap_result["sample_size"],
            }
        )
        shap_single = shap_result["single_payload"]
    except Exception as exc:  # noqa: BLE001 - SHAP 失败不应丢失已保存的模型
        shap_info["error"] = _short_text(exc)
        print(f"[warn] SHAP 产物生成失败（模型已保存）：{_short_text(exc)}")

    # 6) 写入评估 JSON
    print("\n[6/6] 写入评估结果 ...")
    payload: dict[str, Any] = {
        "generated_at": _utc_now(),
        "project": PROJECT_NAME,
        "version": PROJECT_VERSION,
        "dataset": {
            "source_view": FEATURES_VIEW,
            "rows": int(len(frame)),
            "churned_users": int(target.sum()),
            "retained_users": int(len(target) - target.sum()),
            "churn_rate": _safe_float(target.mean(), 4),
            "n_features_raw": len(FEATURE_COLUMNS),
            "n_features_numeric": len(NUMERIC_FEATURES),
            "n_features_categorical": len(CATEGORICAL_FEATURES),
            "n_features_transformed": len(bundle.transformed_feature_names),
            "excluded_columns": list(NON_FEATURE_COLUMNS),
        },
        "validation": {
            "method": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "decision_threshold": DECISION_THRESHOLD,
            "selection_metric": SELECTION_METRIC,
            "metric_keys": list(METRIC_KEYS),
        },
        "hypothesis_tests": tests,
        "models": cv_results,
        "best_model": {
            "key": best_key,
            "display_name": best_display,
            "explainer_kind": EXPLAINER_KINDS[best_key],
            "selection_metric": SELECTION_METRIC,
            "selection_value": cv_results[best_key]["metrics"][SELECTION_METRIC]["mean"],
            "metrics": best_cv_metrics,
            "trained_at": trained_at,
        },
        "artifacts": {
            "model": _relative_path(current.model_path),
            "eda_summary": _relative_path(current.eda_summary_path),
            "metrics": _relative_path(current.metrics_path),
            "feature_importance": _relative_path(current.feature_importance_path),
            "shap_summary": shap_info["shap_summary"],
            "shap_beeswarm": shap_info["shap_beeswarm"],
            "shap_single_example": _relative_path(current.shap_example_path),
        },
        "shap": shap_info,
        "shap_single_example": shap_single,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    _write_json(current.metrics_path, payload)

    elapsed = round(time.perf_counter() - started, 2)
    print("\n" + "=" * 82)
    print(f"训练完成，总耗时 {elapsed:.1f}s | 最优模型：{best_display}")
    print(
        f"  {N_SPLITS} 折 CV 均值："
        + " | ".join(
            f"{METRIC_LABELS[metric]}={cv_results[best_key]['metrics'][metric]['mean']:.4f}"
            for metric in METRIC_KEYS
        )
    )
    print(f"  模型：{_relative_path(current.model_path)}")
    print(f"  指标：{_relative_path(current.metrics_path)}")
    print(f"  SHAP：{_relative_path(current.shap_summary_path)}")
    print("=" * 82)
    return payload


def main() -> int:
    started = time.perf_counter()
    try:
        train_and_evaluate(get_settings())
    except TrainingError as exc:
        print(f"\n[error] 训练前置条件不满足：{exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI 入口统一给出可操作提示
        print(f"\n[error] 训练失败：{type(exc).__name__}: {_short_text(exc, 700)}")
        print(
            "排查建议：\n"
            "  1) 检查 .env 中 DB_SERVER / DB_NAME / DB_USER / DB_PASSWORD 与 ODBC Driver 18；\n"
            "     （可先执行 python -m src.init_db 验证连接与数据库对象）\n"
            "  2) 确认已执行 python -m src.init_db 与 python -m src.generate_data --truncate；\n"
            "  3) 确认依赖已安装：pip install -r requirements.txt。"
        )
        return 1
    print(f"\n[done] 训练流程结束，耗时 {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())