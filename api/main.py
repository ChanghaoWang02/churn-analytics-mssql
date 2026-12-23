"""FastAPI 后端服务：健康检查 / 单用户流失预测（SHAP Top3 归因）/ Text-to-SQL 智能问数 / 业务概览。

启动：
    uvicorn api.main:app --host 127.0.0.1 --port 8000
或：
    python -m api.main

接口：
    GET  /health      服务、数据库、模型、LLM 模式健康状态（不鉴权，供探活使用）
    GET  /overview    看板「业务概览与 EDA」所需的聚合指标（一次请求返回全部图表数据）
    POST /predict     单用户流失预测 + SHAP Top3 归因
    POST /chat_sql    自然语言问数（Text-to-SQL：LLM 或 Mock 规则模式 -> 只读安全执行 -> 中文总结）

鉴权：在 .env 中设置 API_KEY 后，/overview、/predict、/chat_sql 需要请求头 ``X-API-Key``；/health 始终开放。
"""
from __future__ import annotations

import logging
import math
import secrets
import threading
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.config import PROJECT_ROOT, Settings, get_settings
from src.db import (
    DEFAULT_MAX_ROWS,
    UnsafeSQLError,
    fetch_user_features,
    ping_database,
    run_readonly_sql,
    to_jsonable,
)
from src.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    NON_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PROJECT_NAME,
    PROJECT_VERSION,
)
from src.text_to_sql import (
    DEFAULT_QUERY_MAX_ROWS,
    LLMError,
    MAX_QUESTION_LENGTH,
    TextToSQLError,
    ask_question,
)

LOGGER = logging.getLogger("churn_analytics.api")
if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

API_VERSION = PROJECT_VERSION
RISK_LABELS_ZH: dict[str, str] = {"high": "高风险", "medium": "中风险", "low": "低风险"}
PREDICTION_LABELS_ZH: dict[int, str] = {1: "流失", 0: "留存"}

# 模型特征之外的列（ID / 标签 / 时间戳）：不允许通过 features 覆盖，防止数据泄漏或越权改写
_FORBIDDEN_OVERRIDE_COLUMNS: frozenset[str] = frozenset(NON_FEATURE_COLUMNS) | frozenset(LEAKAGE_COLUMNS) | {
    "churn_date",
    "user_id",
}


# =============================================================================
# 错误模型与异常处理
# =============================================================================
class APIError(Exception):
    """业务异常：携带 HTTP 状态码、稳定错误码与可读信息。"""

    def __init__(self, status_code: int, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code
        self.message = message
        self.details = details


def _error_body(code: str, message: str, details: Any = None) -> dict[str, Any]:
    body: dict[str, Any] = {"ok": False, "error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return body


def _short_error(exc: BaseException, limit: int = 300) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# =============================================================================
# 模型仓库（惰性加载 joblib，线程安全，支持训练后热更新）
# =============================================================================
class ModelStore:
    """按文件 mtime 缓存 ModelBundle；训练脚本重新产出模型后可自动重新加载。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self.explain_lock = threading.Lock()  # SHAP 解释器惰性初始化不是线程安全的，串行化
        self._bundle: Any | None = None
        self._mtime: float | None = None
        self._error: str | None = None
        self._loaded_at: str | None = None

    @property
    def error(self) -> str | None:
        return self._error

    def load(self) -> Any | None:
        """加载（或复用）模型 Bundle；失败返回 None 并把原因记录在 ``error``。"""
        path = self._settings.model_path
        try:
            mtime = path.stat().st_mtime
        except OSError:
            with self._lock:
                self._bundle = None
                self._mtime = None
                self._error = (
                    f"模型文件不存在：{path.name}。请先执行 python -m src.train_model 生成 artifacts/model.joblib。"
                )
            return None

        with self._lock:
            if self._bundle is not None and self._mtime == mtime:
                return self._bundle
            try:
                import joblib  # 延迟导入：未安装依赖时 /health 仍可返回结构化状态

                bundle = joblib.load(path)
            except Exception as exc:  # noqa: BLE001 - 健康检查 / 预测接口都需要结构化错误
                self._bundle = None
                self._mtime = None
                self._error = f"模型加载失败：{type(exc).__name__}: {_short_error(exc)}"
                LOGGER.warning("model load failed: %s", self._error)
                return None
            self._bundle = bundle
            self._mtime = mtime
            self._error = None
            self._loaded_at = _utc_now()
            LOGGER.info("model bundle loaded: %s", getattr(bundle, "model_name", "unknown"))
            return bundle

    def status(self) -> dict[str, Any]:
        """非敏感模型状态（/health 展示）。"""
        bundle = self.load()
        if bundle is None:
            return {
                "loaded": False,
                "message": self._error or "模型尚未加载",
                "model_file": self._settings.model_path.name,
                "retrain_command": "python -m src.train_model",
            }
        try:
            summary = bundle.summary()
        except Exception as exc:  # noqa: BLE001
            return {
                "loaded": True,
                "message": f"模型已加载，但读取摘要失败：{_short_error(exc)}",
                "model_file": self._settings.model_path.name,
                "model_name": getattr(bundle, "model_name", None),
            }
        metrics = summary.get("metrics") or {}
        return {
            "loaded": True,
            "message": "ready",
            "model_file": self._settings.model_path.name,
            "loaded_at": self._loaded_at,
            "model_name": summary.get("model_name"),
            "trained_at": summary.get("trained_at"),
            "threshold": summary.get("threshold"),
            "n_features_raw": summary.get("n_features_raw"),
            "n_features_transformed": summary.get("n_features_transformed"),
            "explainer_kind": summary.get("explainer_kind"),
            "cv_metrics": metrics.get("cv") or {},
            "selection_metric": metrics.get("selection_metric"),
        }

# =============================================================================
# 请求 / 响应模型
# =============================================================================
class PredictRequest(BaseModel):
    """单用户流失预测请求：user_id 必填；features 可选，用于覆盖个别特征做 what-if 分析。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    user_id: int = Field(..., ge=1, description="用户 ID（从 dbo.vw_user_rfm_features 读取基线特征）")
    features: dict[str, Any] | None = Field(
        default=None,
        description=(
            "可选：覆盖 / 补充的特征字典，键必须属于模型特征列（见 src/schema.py 的 FEATURE_COLUMNS）；"
            "禁止提交 churn_label / churn_date / user_id 等非特征列。"
        ),
    )


class ShapFactor(BaseModel):
    feature: str = Field(..., description="原始特征名（已去掉预处理前缀）")
    label: str = Field(..., description="中文展示名")
    contribution: float = Field(..., description="SHAP 值：正数提升流失风险，负数降低流失风险")
    direction: Literal["increases_risk", "decreases_risk"]
    direction_label: str
    value: Any | None = Field(default=None, description="该特征在当前样本中的原始取值（若可得）")


class UserProfile(BaseModel):
    membership_tier: str | None = None
    city: str | None = None
    acquisition_channel: str | None = None
    rfm_segment: str | None = None
    recency_days: float | None = None
    frequency: float | None = None
    monetary: float | None = None
    r_score: float | None = None
    f_score: float | None = None
    m_score: float | None = None


class ModelInfo(BaseModel):
    model_name: str
    display_name: str | None = None
    trained_at: str | None = None
    threshold: float
    cv_metrics: dict[str, Any] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    ok: bool = True
    user_id: int
    churn_probability: float = Field(..., ge=0.0, le=1.0, description="流失概率（正类概率）")
    predicted_label: int = Field(..., description="按阈值二值化后的预测：1=流失，0=留存")
    prediction_label: str = Field(..., description="流失 / 留存")
    threshold: float
    risk_level: Literal["high", "medium", "low"]
    risk_label: str
    top_factors: list[ShapFactor] = Field(default_factory=list, description="SHAP Top3 归因因子")
    base_value: float | None = Field(default=None, description="SHAP 解释器基准值")
    explanation_error: str | None = Field(default=None, description="SHAP 解释失败时的降级说明")
    overrides_applied: list[str] = Field(default_factory=list)
    profile: UserProfile
    model: ModelInfo
    latency_ms: float


class ChatSQLRequest(BaseModel):
    """自然语言问数请求。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="自然语言业务问题，例如：各获客渠道的流失率对比",
    )


class ChatSQLResponse(BaseModel):
    ok: bool = True
    question: str
    sql: str = Field(..., description="经过安全校验并注入 / 收紧 TOP 后实际执行的 T-SQL")
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    summary: str
    summary_mode: str = Field(..., description="rule / llm / rule_fallback")
    mode: Literal["mock", "llm"]
    intent: str | None = None
    intent_label: str | None = None
    llm_model: str | None = None
    llm_sql_generation_ms: float | None = None
    sql_execution_ms: float
    elapsed_ms: float


# =============================================================================
# 依赖：配置 / 模型仓库 / API Key 鉴权
# =============================================================================
def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def get_model_store(request: Request) -> ModelStore:
    return request.app.state.model_store  # type: ignore[no-any-return]


def require_api_key(
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """启用 API_KEY 后校验 ``X-API-Key`` 请求头（常量时间比较，避免时序侧信道）。"""
    if not settings.auth_enabled:
        return
    provided = (x_api_key or "").strip()
    if not provided or not secrets.compare_digest(provided, settings.api_key):
        raise APIError(
            status.HTTP_401_UNAUTHORIZED,
            "unauthorized",
            "缺少或无效的 X-API-Key 请求头。请在请求头中携带与 .env 中 API_KEY 一致的密钥。",
        )


# =============================================================================
# 业务概览 SQL（全部为 T-SQL，只读、走 run_readonly_sql 统一校验与 TOP 限制）
# =============================================================================
_CHURN_RATE_EXPR = (
    "CAST(SUM(CASE WHEN churn_label = 1 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT_BIG(*), 0) AS DECIMAL(6, 4))"
)
_CHURNED_EXPR = "SUM(CASE WHEN churn_label = 1 THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END)"

OVERVIEW_QUERIES: dict[str, tuple[int, str]] = {
    "kpis": (
        1,
        "SELECT COUNT_BIG(*) AS total_users,\n"
        f"       {_CHURNED_EXPR} AS churned_users,\n"
        f"       {_CHURN_RATE_EXPR} AS churn_rate,\n"
        "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary,\n"
        "       CAST(SUM(CAST(monetary AS DECIMAL(18, 2))) AS DECIMAL(18, 2)) AS total_monetary,\n"
        "       CAST(AVG(CAST(frequency AS DECIMAL(10, 2))) AS DECIMAL(10, 2)) AS avg_frequency,\n"
        "       CAST(AVG(CAST(recency_days AS DECIMAL(10, 2))) AS DECIMAL(10, 2)) AS avg_recency_days,\n"
        "       CAST(AVG(CAST(age AS DECIMAL(6, 2))) AS DECIMAL(6, 2)) AS avg_age\n"
        "FROM dbo.vw_user_rfm_features",
    ),
    "by_channel": (
        50,
        "SELECT acquisition_channel AS name,\n"
        "       COUNT_BIG(*) AS users,\n"
        f"       {_CHURNED_EXPR} AS churned_users,\n"
        f"       {_CHURN_RATE_EXPR} AS churn_rate,\n"
        "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary\n"
        "FROM dbo.vw_user_rfm_features\n"
        "GROUP BY acquisition_channel\n"
        "ORDER BY churn_rate DESC, users DESC",
    ),
    "by_tier": (
        20,
        "SELECT membership_tier AS name,\n"
        "       COUNT_BIG(*) AS users,\n"
        f"       {_CHURNED_EXPR} AS churned_users,\n"
        f"       {_CHURN_RATE_EXPR} AS churn_rate,\n"
        "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary\n"
        "FROM dbo.vw_user_rfm_features\n"
        "GROUP BY membership_tier\n"
        "ORDER BY churn_rate DESC, users DESC",
    ),
    "by_city": (
        15,
        "SELECT TOP (15) city AS name,\n"
        "       COUNT_BIG(*) AS users,\n"
        f"       {_CHURNED_EXPR} AS churned_users,\n"
        f"       {_CHURN_RATE_EXPR} AS churn_rate,\n"
        "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary\n"
        "FROM dbo.vw_user_rfm_features\n"
        "GROUP BY city\n"
        "ORDER BY users DESC",
    ),
    "by_rfm_segment": (
        30,
        "SELECT rfm_segment AS name,\n"
        "       COUNT_BIG(*) AS users,\n"
        f"       {_CHURNED_EXPR} AS churned_users,\n"
        f"       {_CHURN_RATE_EXPR} AS churn_rate,\n"
        "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary\n"
        "FROM dbo.vw_user_rfm_features\n"
        "GROUP BY rfm_segment\n"
        "ORDER BY churn_rate DESC, users DESC",
    ),
    "event_types": (
        30,
        "SELECT event_type,\n"
        "       COUNT_BIG(*) AS events,\n"
        "       COUNT(DISTINCT user_id) AS users,\n"
        "       CAST(SUM(CASE WHEN event_type = N'purchase' THEN amount ELSE 0 END) AS DECIMAL(18, 2)) AS gmv\n"
        "FROM dbo.user_events\n"
        "GROUP BY event_type\n"
        "ORDER BY events DESC",
    ),
    "gmv_trend": (
        60,
        "WITH snapshot AS (\n"
        "    SELECT MAX(snapshot_ts) AS snapshot_ts\n"
        "    FROM dbo.vw_user_rfm_features\n"
        ")\n"
        "SELECT CAST(e.event_time AS DATE) AS activity_date,\n"
        "       COUNT_BIG(*) AS events,\n"
        "       SUM(CASE WHEN e.event_type = N'purchase' THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END) AS orders,\n"
        "       CAST(SUM(CASE WHEN e.event_type = N'purchase' THEN e.amount ELSE 0 END) AS DECIMAL(14, 2)) AS gmv\n"
        "FROM dbo.user_events AS e\n"
        "CROSS JOIN snapshot AS s\n"
        "WHERE e.event_time >= DATEADD(DAY, -29, s.snapshot_ts)\n"
        "  AND e.event_time < DATEADD(DAY, 1, s.snapshot_ts)\n"
        "GROUP BY CAST(e.event_time AS DATE)\n"
        "ORDER BY activity_date ASC",
    ),
    "recency_buckets": (
        10,
        "SELECT CASE\n"
        "           WHEN recency_days <= 7 THEN N'0-7 天'\n"
        "           WHEN recency_days <= 30 THEN N'8-30 天'\n"
        "           WHEN recency_days <= 90 THEN N'31-90 天'\n"
        "           WHEN recency_days <= 180 THEN N'91-180 天'\n"
        "           ELSE N'180 天以上'\n"
        "       END AS bucket,\n"
        "       COUNT_BIG(*) AS users,\n"
        f"       {_CHURN_RATE_EXPR} AS churn_rate,\n"
        "       MIN(recency_days) AS sort_key\n"
        "FROM dbo.vw_user_rfm_features\n"
        "GROUP BY CASE\n"
        "           WHEN recency_days <= 7 THEN N'0-7 天'\n"
        "           WHEN recency_days <= 30 THEN N'8-30 天'\n"
        "           WHEN recency_days <= 90 THEN N'31-90 天'\n"
        "           WHEN recency_days <= 180 THEN N'91-180 天'\n"
        "           ELSE N'180 天以上'\n"
        "       END\n"
        "ORDER BY sort_key ASC",
    ),
    "frequency_buckets": (
        10,
        "SELECT CASE\n"
        "           WHEN frequency = 0 THEN N'0 次'\n"
        "           WHEN frequency = 1 THEN N'1 次'\n"
        "           WHEN frequency <= 3 THEN N'2-3 次'\n"
        "           WHEN frequency <= 6 THEN N'4-6 次'\n"
        "           ELSE N'7 次及以上'\n"
        "       END AS bucket,\n"
        "       COUNT_BIG(*) AS users,\n"
        f"       {_CHURN_RATE_EXPR} AS churn_rate,\n"
        "       MIN(frequency) AS sort_key\n"
        "FROM dbo.vw_user_rfm_features\n"
        "GROUP BY CASE\n"
        "           WHEN frequency = 0 THEN N'0 次'\n"
        "           WHEN frequency = 1 THEN N'1 次'\n"
        "           WHEN frequency <= 3 THEN N'2-3 次'\n"
        "           WHEN frequency <= 6 THEN N'4-6 次'\n"
        "           ELSE N'7 次及以上'\n"
        "       END\n"
        "ORDER BY sort_key ASC",
    ),
}


def collect_overview(settings: Settings) -> dict[str, Any]:
    """一次性执行全部概览聚合查询；任何查询失败都抛 APIError(503)。"""
    started = time.perf_counter()
    payload: dict[str, Any] = {"ok": True, "generated_at": _utc_now()}
    try:
        for key, (limit, sql) in OVERVIEW_QUERIES.items():
            result = run_readonly_sql(sql, max_rows=max(1, min(limit, DEFAULT_MAX_ROWS)), settings=settings)
            payload[key] = result.rows if key != "kpis" else (result.rows[0] if result.rows else {})
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("overview query failed")
        raise APIError(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "database_unavailable",
            "业务概览查询失败：无法连接数据库或特征视图不存在。请确认已执行 python -m src.init_db 与 python -m src.generate_data --truncate。",
            details=_short_error(exc),
        ) from exc
    payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return payload


# =============================================================================
# 工具函数
# =============================================================================
def _clean_feature_overrides(
    features: dict[str, Any] | None,
    allowed_columns: set[str],
) -> dict[str, Any]:
    """校验并规范化 features 覆盖字典：只允许模型特征列，数值列必须可转为有限数字。"""
    if not features:
        return {}
    forbidden = sorted(set(features) & _FORBIDDEN_OVERRIDE_COLUMNS)
    if forbidden:
        raise APIError(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "forbidden_feature",
            "features 中包含禁止提交的非特征列（标签 / 时间戳 / 主键等），已拒绝请求。",
            details={"forbidden_columns": forbidden},
        )
    unknown = sorted(set(features) - allowed_columns)
    if unknown:
        raise APIError(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "unknown_feature",
            "features 中包含模型未使用的未知特征列。",
            details={"unknown_columns": unknown, "allowed_count": len(allowed_columns)},
        )

    cleaned: dict[str, Any] = {}
    for column, value in features.items():
        if value is None:
            continue
        if column in NUMERIC_FEATURES:
            if isinstance(value, bool):
                raise APIError(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "invalid_feature_value",
                    f"数值特征 {column} 不能为布尔值。",
                    details={"feature": column},
                )
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise APIError(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "invalid_feature_value",
                    f"数值特征 {column} 的取值无法转换为数字。",
                    details={"feature": column},
                ) from exc
            if math.isnan(number) or math.isinf(number):
                raise APIError(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "invalid_feature_value",
                    f"数值特征 {column} 不能为 NaN / Infinity。",
                    details={"feature": column},
                )
            cleaned[column] = number
        elif column in CATEGORICAL_FEATURES:
            text = str(value).strip()
            if not text:
                raise APIError(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "invalid_feature_value",
                    f"类别特征 {column} 不能为空字符串。",
                    details={"feature": column},
                )
            cleaned[column] = text
        else:  # pragma: no cover - 上面的 unknown 分支已覆盖
            cleaned[column] = value
    return cleaned


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _build_profile(row: dict[str, Any]) -> UserProfile:
    return UserProfile(
        membership_tier=row.get("membership_tier"),
        city=row.get("city"),
        acquisition_channel=row.get("acquisition_channel"),
        rfm_segment=row.get("rfm_segment"),
        recency_days=_coerce_float(row.get("recency_days")),
        frequency=_coerce_float(row.get("frequency")),
        monetary=_coerce_float(row.get("monetary")),
        r_score=_coerce_float(row.get("r_score")),
        f_score=_coerce_float(row.get("f_score")),
        m_score=_coerce_float(row.get("m_score")),
    )


def _enrich_factors(factors: list[dict[str, Any]], row: dict[str, Any]) -> list[dict[str, Any]]:
    """为 SHAP 因子补充当前样本原始取值（若该特征为原始列名）。"""
    enriched: list[dict[str, Any]] = []
    for factor in factors:
        item = dict(factor)
        feature = str(item.get("feature", ""))
        item["value"] = to_jsonable(row.get(feature)) if feature in row else None
        enriched.append(item)
    return enriched


# =============================================================================
# 应用工厂
# =============================================================================
def create_app(settings: Settings | None = None) -> FastAPI:
    """创建 FastAPI 实例（便于测试时注入自定义 Settings）。"""
    current_settings = settings or get_settings()
    application = FastAPI(
        title=PROJECT_NAME,
        version=API_VERSION,
        description=(
            "基于 Microsoft SQL Server 的智能数据分析与用户流失预测系统后端："
            "RFM 特征视图 + 5 折交叉验证选优的流失模型 + SHAP 可解释性 + 安全的 T-SQL Text-to-SQL 问数。"
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    application.state.settings = current_settings
    application.state.model_store = ModelStore(current_settings)
    application.state.started_at = time.time()

    application.add_middleware(
        CORSMiddleware,
        allow_origins=current_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ---------------- 异常处理器：统一 {"ok": false, "error": {...}} 结构 ----------------
    @application.exception_handler(APIError)
    async def _handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, exc.details),
        )

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": [str(part) for part in error.get("loc", [])], "msg": error.get("msg", ""), "type": error.get("type", "")}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=_error_body("validation_error", "请求参数校验失败，请检查请求体格式与字段取值范围。", details),
        )

    @application.exception_handler(StarletteHTTPException)
    async def _handle_http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        message = "接口不存在，请访问 /docs 查看全部可用接口。" if exc.status_code == 404 else str(exc.detail)
        return JSONResponse(status_code=exc.status_code, content=_error_body(code, message))

    @application.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_body("internal_error", "服务器内部错误，请查看后端日志定位原因。", _short_error(exc)),
        )

    # ---------------- 路由 ----------------
    @application.get("/", tags=["meta"], summary="服务信息")
    def root() -> dict[str, Any]:
        return {
            "ok": True,
            "project": PROJECT_NAME,
            "version": API_VERSION,
            "docs": "/docs",
            "endpoints": ["GET /health", "GET /overview", "POST /predict", "POST /chat_sql"],
        }

    @application.get("/health", tags=["meta"], summary="健康检查（数据库 / 模型 / LLM 模式）")
    def health(request: Request) -> dict[str, Any]:
        app_settings: Settings = request.app.state.settings
        store: ModelStore = request.app.state.model_store
        db_state = ping_database(settings=app_settings)
        model_state = store.status()
        llm_state = {
            "enabled": app_settings.llm_enabled,
            "mode": "llm" if app_settings.llm_enabled else "mock",
            "model": app_settings.llm_model if app_settings.llm_enabled else None,
            "message": "已配置 LLM_API_KEY，问数使用 LLM 生成 SQL。"
            if app_settings.llm_enabled
            else "未配置 LLM_API_KEY，问数使用内置 Mock 规则演示模式。",
        }
        healthy = bool(db_state.get("ok")) and bool(model_state.get("loaded"))
        return {
            "status": "ok" if healthy else "degraded",
            "project": PROJECT_NAME,
            "version": API_VERSION,
            "timestamp": _utc_now(),
            "uptime_seconds": round(time.time() - float(request.app.state.started_at), 1),
            "database": db_state,
            "model": model_state,
            "llm": llm_state,
            "auth_enabled": app_settings.auth_enabled,
        }

    @application.get("/overview", tags=["analytics"], summary="业务概览与 EDA 聚合数据（看板 Tab 1）")
    def overview(
        _auth: Annotated[None, Depends(require_api_key)],
        app_settings: Annotated[Settings, Depends(get_app_settings)],
    ) -> dict[str, Any]:
        return collect_overview(app_settings)

    @application.post(
        "/predict",
        response_model=PredictResponse,
        tags=["ml"],
        summary="单用户流失预测 + SHAP Top3 归因",
        dependencies=[Depends(require_api_key)],
    )
    def predict(
        payload: PredictRequest,
        app_settings: Annotated[Settings, Depends(get_app_settings)],
        store: Annotated[ModelStore, Depends(get_model_store)],
    ) -> PredictResponse:
        started = time.perf_counter()
        bundle = store.load()
        if bundle is None:
            raise APIError(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "model_not_ready",
                "流失预测模型尚未就绪：请先执行 python -m src.train_model 生成 artifacts/model.joblib。",
                details=store.error,
            )

        # 1) 从特征视图读取该用户的基线特征（数据来自 SQL Server）
        try:
            baseline = fetch_user_features(payload.user_id, settings=app_settings)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("fetch_user_features failed for user_id=%s", payload.user_id)
            raise APIError(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "database_unavailable",
                "读取用户特征失败：无法连接数据库或特征视图不存在。请确认已执行 python -m src.init_db。",
                details=_short_error(exc),
            ) from exc
        if baseline is None:
            raise APIError(
                status.HTTP_404_NOT_FOUND,
                "user_not_found",
                f"未找到 user_id={payload.user_id} 的用户，请确认已执行 python -m src.generate_data --truncate。",
            )

        # 2) 合并可选覆盖特征（仅允许模型特征列；数据库基线作为默认值）
        allowed = set(getattr(bundle, "feature_columns", FEATURE_COLUMNS) or FEATURE_COLUMNS) & set(FEATURE_COLUMNS)
        overrides = _clean_feature_overrides(payload.features, allowed)
        merged: dict[str, Any] = dict(baseline)
        merged.update(overrides)

        # 3) 只把模型特征列送入推理，显式剔除 churn_label 等非特征列，杜绝标签泄漏
        model_row: dict[str, Any] = {column: merged.get(column) for column in FEATURE_COLUMNS if column in merged}

        threshold = float(getattr(bundle, "threshold", 0.5))
        probability: float
        base_value: float | None = None
        explanation_error: str | None = None
        factors: list[dict[str, Any]] = []
        try:
            with store.explain_lock:
                raw_factors, raw_base_value, raw_probability = bundle.top_factors(model_row, top_k=3)
            factors = _enrich_factors(list(raw_factors), merged)
            base_value = float(raw_base_value)
            probability = float(raw_probability)
        except Exception as exc:  # noqa: BLE001 - SHAP 失败不能阻止预测返回
            explanation_error = f"SHAP 归因计算失败（已降级为仅返回预测概率）：{type(exc).__name__}: {_short_error(exc)}"
            LOGGER.warning("shap explanation failed: %s", explanation_error)
            try:
                with store.explain_lock:
                    probability = float(bundle.predict_proba(model_row)[0])
            except Exception as predict_exc:  # noqa: BLE001
                LOGGER.exception("prediction failed for user_id=%s", payload.user_id)
                raise APIError(
                    status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "prediction_failed",
                    "模型推理失败，请检查模型产物与输入特征。",
                    details=_short_error(predict_exc),
                ) from predict_exc

        probability = min(max(probability, 0.0), 1.0)
        predicted_label = 1 if probability >= threshold else 0
        risk_level = str(bundle.risk_level(probability, threshold))
        if risk_level not in RISK_LABELS_ZH:
            risk_level = "high" if probability >= threshold else "low"

        metrics = dict(getattr(bundle, "metrics", {}) or {})
        model_info = ModelInfo(
            model_name=str(getattr(bundle, "model_name", "unknown")),
            display_name=metrics.get("display_name"),
            trained_at=getattr(bundle, "trained_at", None),
            threshold=round(threshold, 4),
            cv_metrics=metrics.get("cv") or {},
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        return PredictResponse(
            user_id=payload.user_id,
            churn_probability=round(probability, 6),
            predicted_label=predicted_label,
            prediction_label=PREDICTION_LABELS_ZH[predicted_label],
            threshold=round(threshold, 4),
            risk_level=risk_level,  # type: ignore[arg-type]
            risk_label=RISK_LABELS_ZH[risk_level],
            top_factors=[ShapFactor(**factor) for factor in factors],
            base_value=None if base_value is None else round(base_value, 6),
            explanation_error=explanation_error,
            overrides_applied=sorted(overrides),
            profile=_build_profile(merged),
            model=model_info,
            latency_ms=latency_ms,
        )

    @application.post(
        "/chat_sql",
        response_model=ChatSQLResponse,
        tags=["agent"],
        summary="自然语言问数（安全 T-SQL Text-to-SQL）",
        dependencies=[Depends(require_api_key)],
    )
    def chat_sql(
        payload: ChatSQLRequest,
        app_settings: Annotated[Settings, Depends(get_app_settings)],
    ) -> ChatSQLResponse:
        try:
            result = ask_question(payload.question, settings=app_settings)
        except LLMError as exc:
            raise APIError(
                status.HTTP_502_BAD_GATEWAY,
                "llm_error",
                f"LLM 调用失败：{_short_error(exc)}",
                details="请检查 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL / 网络；也可清空 LLM_API_KEY 使用 Mock 演示模式。",
            ) from exc
        except TextToSQLError as exc:
            raise APIError(
                status.HTTP_400_BAD_REQUEST,
                "text_to_sql_error",
                f"无法生成可执行的 T-SQL：{_short_error(exc)}",
            ) from exc
        except UnsafeSQLError as exc:
            raise APIError(
                status.HTTP_400_BAD_REQUEST,
                "unsafe_sql",
                "生成的 SQL 未通过只读安全校验，已拒绝执行。",
                details=_short_error(exc),
            ) from exc
        except Exception as exc:  # noqa: BLE001
            name = type(exc).__name__
            if name in {"ProgrammingError", "DataError"}:
                raise APIError(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "sql_execution_error",
                    "生成的 SQL 无法在 SQL Server 上执行（语法 / 列名 / 类型不匹配）。",
                    details=_short_error(exc),
                ) from exc
            LOGGER.exception("chat_sql failed")
            raise APIError(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "database_error",
                "问数查询执行失败：无法连接数据库或对象不存在。请确认已执行 python -m src.init_db 与 python -m src.generate_data --truncate。",
                details=_short_error(exc),
            ) from exc

        # ask_question 默认最多返回 DEFAULT_QUERY_MAX_ROWS 行，这里再加一层兜底裁剪
        rows = result.get("rows") or []
        return ChatSQLResponse(
            ok=True,
            question=str(result.get("question", payload.question)),
            sql=str(result.get("sql", "")),
            columns=list(result.get("columns") or []),
            rows=rows[:DEFAULT_QUERY_MAX_ROWS],
            row_count=int(result.get("row_count", len(rows))),
            truncated=bool(result.get("truncated", False)),
            summary=str(result.get("summary", "")),
            summary_mode=str(result.get("summary_mode", "rule")),
            mode=result.get("mode", "mock"),
            intent=result.get("intent"),
            intent_label=result.get("intent_label"),
            llm_model=result.get("llm_model"),
            llm_sql_generation_ms=result.get("llm_sql_generation_ms"),
            sql_execution_ms=float(result.get("sql_execution_ms", 0.0)),
            elapsed_ms=float(result.get("elapsed_ms", 0.0)),
        )

    return application


app = create_app()


def main() -> None:
    """python -m api.main：按 .env 的 API_HOST / API_PORT 启动 Uvicorn。"""
    import uvicorn

    current = get_settings()
    uvicorn.run("api.main:app", host=current.api_host, port=current.api_port, reload=False)


if __name__ == "__main__":
    main()
