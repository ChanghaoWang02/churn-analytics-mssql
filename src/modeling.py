"""推理与解释封装：ModelBundle（sklearn Pipeline + SHAP 解释器元数据）。

设计目标：
- 训练产物只保存一个 ``model.joblib``，其中包含预处理 + 模型 + 推理列对齐默认值 +
  SHAP 解释所需的特征名 / 背景样本；
- API 的 ``/predict`` 与 Streamlit 看板的 SHAP 图都通过本模块的 ``ModelBundle`` 完成；
- 推理输入可以是数据库视图整行、部分字段字典或 DataFrame：缺失字段自动用训练集
  中位数 / 众数补齐，未知类别由 OneHotEncoder(handle_unknown="ignore") 安全忽略；
- SHAP 解释器在加载后延迟构建（不随 joblib 序列化），避免包体膨胀与跨版本兼容问题。
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .schema import (
    CATEGORICAL_FEATURES,
    CATEGORICAL_LABELS_ZH,
    COLUMN_LABELS_ZH,
    FEATURE_COLUMNS,
    FEATURE_LABELS_ZH,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
)

BUNDLE_VERSION = "1.0"
_PREFIX_RE = re.compile(r"^(?:num|cat)__")


# =============================================================================
# 特征名 / 展示名辅助
# =============================================================================
def clean_transformed_name(name: str) -> str:
    """去掉 ColumnTransformer 可能添加的 ``num__`` / ``cat__`` 前缀。"""
    return _PREFIX_RE.sub("", str(name))


def humanize_feature_name(name: str) -> str:
    """把转换后的特征名转换为中文展示名。

    例：``recency_days`` -> ``最近活跃间隔(天)``；
        ``membership_tier_金卡会员`` -> ``会员等级=金卡会员``。
    """
    raw = clean_transformed_name(name)
    if raw in FEATURE_LABELS_ZH:
        return FEATURE_LABELS_ZH[raw]
    for base in CATEGORICAL_FEATURES:
        prefix = f"{base}_"
        if raw.startswith(prefix):
            category_value = raw[len(prefix):]
            base_label = CATEGORICAL_LABELS_ZH.get(base, base)
            return f"{base_label}={category_value}"
    return COLUMN_LABELS_ZH.get(raw, raw)


# =============================================================================
# 默认值 / 输入对齐
# =============================================================================
def compute_feature_defaults(frame: pd.DataFrame) -> dict[str, Any]:
    """计算各原始特征列的填充默认值（数值=中位数，类别=众数）。"""
    defaults: dict[str, Any] = {}
    for column in NUMERIC_FEATURES:
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            defaults[column] = float(values.median()) if values.notna().any() else 0.0
        else:
            defaults[column] = 0.0
    for column in CATEGORICAL_FEATURES:
        if column in frame.columns:
            values = frame[column].dropna().astype(str)
            if not values.empty:
                defaults[column] = str(values.value_counts().idxmax())
            else:
                defaults[column] = ""
        else:
            defaults[column] = ""
    return defaults


def prepare_feature_frame(
    data: Mapping[str, Any] | pd.DataFrame,
    defaults: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """把任意推理输入（字典 / DataFrame）对齐为固定列顺序、固定类型的特征表。

    - 字典视为单行样本（支持 ``{"features": {...}}`` 之外的直接字段字典）；
    - 缺少的数值列用 default 填充，非法值先转 NaN 再填充；
    - 缺少的类别列用 default 填充，未知类别保留原字符串由 OneHotEncoder 忽略；
    - 输入中的标签 / 时间等非特征列会被忽略（不读取 churn_label，避免推理期泄漏）。
    """
    defaults = dict(defaults or {})
    if isinstance(data, pd.DataFrame):
        raw = data.copy()
    elif isinstance(data, Mapping):
        raw = pd.DataFrame([dict(data)])
    else:
        raise TypeError("特征输入必须是 dict 或 pandas.DataFrame")

    prepared = pd.DataFrame(index=raw.index)
    for column in NUMERIC_FEATURES:
        default = float(defaults.get(column, 0.0) or 0.0)
        if column in raw.columns:
            values = pd.to_numeric(raw[column], errors="coerce")
            prepared[column] = values.fillna(default).astype(float)
        else:
            prepared[column] = default
    for column in CATEGORICAL_FEATURES:
        default = str(defaults.get(column, "") or "")
        if column in raw.columns:
            series = raw[column]
            prepared[column] = series.where(series.notna(), default).astype(str)
        else:
            prepared[column] = default
    return prepared[FEATURE_COLUMNS]


# =============================================================================
# SHAP 数值规范化
# =============================================================================
def positive_class_shap(values: Any) -> np.ndarray:
    """把不同 shap / 模型版本返回的 shap_values 规范化为 (n_samples, n_features)。

    - LightGBM / LinearExplainer：直接返回 (n, f) 数组；
    - 旧版 RandomForest：返回 ``[class0_values, class1_values]`` 列表 -> 取 class1；
    - 新版部分版本：返回 (n, f, n_classes) -> 取最后一类。
    """
    if isinstance(values, list):
        selected = values[-1] if len(values) >= 2 else values[0]
        return np.asarray(selected)
    array = np.asarray(values)
    if array.ndim == 3:
        return array[:, :, -1]
    if array.ndim == 1:
        return array.reshape(1, -1)
    return array


def scalar_expected_value(value: Any) -> float:
    """把 explainer.expected_value（标量 / 二元数组 / 列表）规范化为正类基准值。"""
    array = np.asarray(value, dtype=float).ravel()
    return float(array[-1]) if array.size else 0.0


# =============================================================================
# 单样本归因
# =============================================================================
def top_shap_factors(contributions: pd.Series, top_k: int = 3) -> list[dict[str, Any]]:
    """按 |SHAP| 取 Top-K 归因因子，返回 API / 看板可直接使用的结构。"""
    series = contributions.astype(float)
    order = series.abs().sort_values(ascending=False).head(max(1, int(top_k))).index
    factors: list[dict[str, Any]] = []
    for name in order:
        value = float(series[name])
        factors.append(
            {
                "feature": clean_transformed_name(str(name)),
                "label": humanize_feature_name(str(name)),
                "contribution": round(value, 6),
                "direction": "increases_risk" if value >= 0 else "decreases_risk",
                "direction_label": "提升流失风险" if value >= 0 else "降低流失风险",
            }
        )
    return factors


# =============================================================================
# ModelBundle
# =============================================================================
class ModelBundle:
    """模型推理 + SHAP 解释的统一封装（joblib 序列化对象）。"""

    def __init__(
        self,
        pipeline: Any,
        model_name: str,
        numeric_features: list[str],
        categorical_features: list[str],
        defaults: dict[str, Any],
        transformed_feature_names: list[str],
        background: np.ndarray,
        threshold: float = 0.5,
        explainer_kind: str = "tree",
        metrics: dict[str, Any] | None = None,
        trained_at: str | None = None,
        bundle_version: str = BUNDLE_VERSION,
    ) -> None:
        self.pipeline = pipeline
        self.model_name = model_name
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.defaults = dict(defaults)
        self.transformed_feature_names = list(transformed_feature_names)
        self.background = np.asarray(background, dtype=float)
        self.threshold = float(threshold)
        self.explainer_kind = explainer_kind
        self.metrics = dict(metrics or {})
        self.trained_at = trained_at
        self.bundle_version = bundle_version
        self._explainer: Any | None = None

    # ------------------------------------------------------------ 序列化
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_explainer"] = None  # 解释器不落盘，加载后按需重建
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("_explainer", None)

    # ------------------------------------------------------------ 构造
    @classmethod
    def build(
        cls,
        pipeline: Any,
        model_name: str,
        training_frame: pd.DataFrame,
        threshold: float = 0.5,
        explainer_kind: str = "tree",
        metrics: dict[str, Any] | None = None,
        trained_at: str | None = None,
        background_size: int = 200,
        random_state: int = 42,
    ) -> "ModelBundle":
        """从已拟合的 Pipeline 构建可落盘的 Bundle（计算特征名、默认值与背景样本）。"""
        preprocessor = pipeline.named_steps["preprocessor"]
        names = [clean_transformed_name(str(name)) for name in preprocessor.get_feature_names_out()]
        defaults = compute_feature_defaults(training_frame)
        prepared = prepare_feature_frame(training_frame, defaults)
        transformed = np.asarray(preprocessor.transform(prepared), dtype=float)

        if transformed.shape[0] > background_size:
            rng = np.random.default_rng(random_state)
            indices = rng.choice(transformed.shape[0], size=background_size, replace=False)
            background = transformed[np.sort(indices)]
        else:
            background = transformed

        return cls(
            pipeline=pipeline,
            model_name=model_name,
            numeric_features=list(NUMERIC_FEATURES),
            categorical_features=list(CATEGORICAL_FEATURES),
            defaults=defaults,
            transformed_feature_names=names,
            background=background,
            threshold=threshold,
            explainer_kind=explainer_kind,
            metrics=metrics,
            trained_at=trained_at,
        )

    # ------------------------------------------------------------ 推理
    @property
    def feature_columns(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    @property
    def preprocessor(self) -> Any:
        return self.pipeline.named_steps["preprocessor"]

    @property
    def estimator(self) -> Any:
        return self.pipeline.named_steps["model"]

    def prepare(self, data: Mapping[str, Any] | pd.DataFrame) -> pd.DataFrame:
        """对齐推理输入；整行视图数据中的非特征列会被自动忽略。"""
        return prepare_feature_frame(data, self.defaults)

    def predict_proba(self, data: Mapping[str, Any] | pd.DataFrame) -> np.ndarray:
        """返回每条样本的流失概率（正类概率，一维数组）。"""
        frame = self.prepare(data)
        probabilities = self.pipeline.predict_proba(frame)[:, 1]
        return np.asarray(probabilities, dtype=float)

    def risk_level(self, probability: float, threshold: float | None = None) -> str:
        """三档风险分级：high（>= 阈值）/ medium（>= 阈值的 60%）/ low。"""
        cut = float(self.threshold if threshold is None else threshold)
        if probability >= cut:
            return "high"
        if probability >= cut * 0.6:
            return "medium"
        return "low"

    # ------------------------------------------------------------ SHAP
    def _get_explainer(self) -> Any:
        if self._explainer is not None:
            return self._explainer
        import shap  # 延迟导入：仅推理解释时加载

        kind = (self.explainer_kind or "tree").lower()
        if kind == "tree":
            explainer = shap.TreeExplainer(self.estimator)
        elif kind == "linear":
            masker = shap.maskers.Independent(self.background, max_samples=self.background.shape[0])
            explainer = shap.LinearExplainer(self.estimator, masker)
        else:
            raise ValueError(f"不支持的 SHAP explainer_kind：{self.explainer_kind}")
        self._explainer = explainer
        return explainer

    def explain(self, data: Mapping[str, Any] | pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """计算样本的 SHAP 贡献。

        Returns:
            (contributions, base_value)
            - contributions: DataFrame，行=样本，列=转换后特征名；SHAP 值方向与“流失概率”一致
              （正值表示提升流失风险；不同模型的数值尺度不同：树模型/线性模型原始输出尺度）；
            - base_value: 解释器基准值（expected_value 的正类分量）。
        """
        frame = self.prepare(data)
        transformed = np.asarray(self.preprocessor.transform(frame), dtype=float)
        explainer = self._get_explainer()
        raw_values = explainer.shap_values(transformed)
        values = positive_class_shap(raw_values)
        if values.shape[0] != transformed.shape[0]:
            # 个别版本对单样本返回一维数组
            values = values.reshape(transformed.shape[0], len(self.transformed_feature_names))
        contributions = pd.DataFrame(values, columns=self.transformed_feature_names, index=frame.index)
        return contributions, scalar_expected_value(getattr(explainer, "expected_value", 0.0))

    def top_factors(self, data: Mapping[str, Any] | pd.DataFrame, top_k: int = 3) -> tuple[list[dict[str, Any]], float, float]:
        """便捷方法：返回 (Top-K 因子, 基准值, 预测概率)。"""
        probabilities = self.predict_proba(data)
        contributions, base_value = self.explain(data)
        factors = top_shap_factors(contributions.iloc[0], top_k=top_k)
        return factors, base_value, float(probabilities[0])

    # ------------------------------------------------------------ 元信息
    def summary(self) -> dict[str, Any]:
        """非敏感元信息（/health、/meta 与看板展示用）。"""
        return {
            "bundle_version": self.bundle_version,
            "model_name": self.model_name,
            "trained_at": self.trained_at,
            "threshold": round(float(self.threshold), 4),
            "explainer_kind": self.explainer_kind,
            "n_features_raw": len(self.feature_columns),
            "n_features_transformed": len(self.transformed_feature_names),
            "numeric_feature_count": len(self.numeric_features),
            "categorical_feature_count": len(self.categorical_features),
            "background_samples": int(self.background.shape[0]),
            "metrics": self.metrics,
            "feature_labels": {col: FEATURE_LABELS_ZH.get(col, col) for col in self.feature_columns},
            "leakage_columns_ignored": list(LEAKAGE_COLUMNS),
        }