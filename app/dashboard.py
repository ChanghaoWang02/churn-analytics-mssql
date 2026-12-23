"""Streamlit 智能看板：业务概览与 EDA / 单用户流失预测 / 安全 Text-to-SQL 问数。

运行方式（需先启动 FastAPI 后端）：
    streamlit run app/dashboard.py

看板不直接连接数据库或加载模型，所有业务查询、预测和问数均通过后端 API 完成：
- GET  /overview
- POST /predict
- POST /chat_sql
- GET  /health
"""
from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.schema import (  # noqa: E402
    CHANNEL_WEIGHTS,
    CITY_WEIGHTS,
    EVENT_TYPE_LABELS_ZH,
    FEATURE_LABELS_ZH,
    PROJECT_NAME,
    PROJECT_VERSION,
    TIER_ORDER,
)

RISK_COLORS: dict[str, str] = {
    "high": "#DC2626",
    "medium": "#D97706",
    "low": "#16A34A",
}
PRIMARY_COLOR = "#2563EB"
SECONDARY_COLOR = "#7C3AED"
GRID_COLOR = "#E8EEF7"
TEXT_MUTED = "#64748B"

RFM_SEGMENTS: list[str] = [
    "重要价值客户",
    "重要挽留客户",
    "活跃价值客户",
    "新晋潜力客户",
    "一般保持客户",
    "高价值沉睡客户",
    "流失预警客户",
    "低价值流失客户",
]

EXAMPLE_QUESTIONS: list[str] = [
    "各获客渠道的流失率对比",
    "高流失风险用户名单（前10）",
    "近30天GMV趋势",
    "各会员等级流失率",
    "用户行为事件类型分布",
]

NUMERIC_OVERRIDE_FIELDS: list[tuple[str, float, float, float]] = [
    ("age", 18.0, 80.0, 1.0),
    ("recency_days", 0.0, 1000.0, 1.0),
    ("frequency", 0.0, 1000.0, 1.0),
    ("monetary", 0.0, 1_000_000.0, 100.0),
    ("events_30d", 0.0, 100_000.0, 1.0),
    ("avg_order_value", 0.0, 100_000.0, 10.0),
    ("r_score", 1.0, 5.0, 1.0),
    ("f_score", 1.0, 5.0, 1.0),
    ("m_score", 1.0, 5.0, 1.0),
]

CATEGORICAL_OVERRIDE_OPTIONS: list[tuple[str, list[str]]] = [
    ("membership_tier", list(TIER_ORDER)),
    ("city", list(CITY_WEIGHTS.keys())),
    ("acquisition_channel", list(CHANNEL_WEIGHTS.keys())),
    ("rfm_segment", RFM_SEGMENTS),
    ("gender", ["男", "女", "未知"]),
]


class ApiClientError(RuntimeError):
    """后端 API 调用失败时抛出，携带 HTTP 状态码与可展示信息。"""

    def __init__(self, message: str, status_code: int | None = None, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return "—"


def _fmt_float(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:,.{digits}f}" if math.isfinite(number) else "—"


def _fmt_pct(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number * 100:,.{digits}f}%" if math.isfinite(number) else "—"


def _fmt_money(value: Any, digits: int = 0) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"¥{number:,.{digits}f}" if math.isfinite(number) else "—"


def _extract_error_payload(response: requests.Response) -> tuple[str, Any]:
    try:
        body = response.json()
    except ValueError:
        text = (response.text or "").strip()
        return text[:400] or f"HTTP {response.status_code}", None

    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or f"HTTP {response.status_code}")
            return message, error.get("details")
        if isinstance(error, str) and error:
            return error, body.get("details")
        if isinstance(body.get("detail"), str):
            return str(body["detail"]), None
    return f"HTTP {response.status_code}", body


def request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    api_key: str = "",
    payload: dict[str, Any] | None = None,
    timeout: int = 40,
) -> dict[str, Any]:
    """调用 FastAPI 并统一解析错误结构。异常信息不包含 API Key 或连接密码。"""
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    headers = {"Accept": "application/json"}
    if api_key.strip():
        headers["X-API-Key"] = api_key.strip()
    try:
        response = requests.request(
            method.upper(),
            url,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise ApiClientError(f"请求超时（{timeout}s）：{url}") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError(
            "无法连接 FastAPI 后端。请确认已在另一个终端执行 "
            "uvicorn api.main:app --host 127.0.0.1 --port 8000，并检查 .env 的 API_BASE_URL。"
        ) from exc
    except requests.RequestException as exc:
        raise ApiClientError(f"请求后端失败：{type(exc).__name__}: {exc}") from exc

    if not response.ok:
        message, details = _extract_error_payload(response)
        raise ApiClientError(message, response.status_code, details)

    try:
        body = response.json()
    except ValueError as exc:
        raise ApiClientError("后端返回了无法解析的 JSON 响应。", response.status_code) from exc
    if not isinstance(body, dict):
        raise ApiClientError("后端响应格式不符合预期（应为 JSON 对象）。", response.status_code)
    if body.get("ok") is False:
        message, details = _extract_error_payload(response)
        raise ApiClientError(message, response.status_code, details)
    return body


@st.cache_data(ttl=60, show_spinner=False)
def fetch_overview(base_url: str, api_key: str) -> dict[str, Any]:
    """缓存成功的概览查询 60 秒；失败以异常返回，不写入成功缓存。"""
    return request_json(base_url, "GET", "/overview", api_key=api_key, timeout=60)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_health(base_url: str, api_key: str) -> dict[str, Any]:
    return request_json(base_url, "GET", "/health", api_key=api_key, timeout=15)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_model_metrics(base_url: str, api_key: str) -> dict[str, Any] | None:
    """读取已训练模型在 metrics.json 中的评估摘要（仅用于展示，不参与推理）。"""
    metrics_path = get_settings().metrics_path
    if not metrics_path.is_file():
        return None
    try:
        import json

        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# =============================================================================
# 视觉样式与 Plotly 图表组件
# =============================================================================
def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px; }
        .app-hero {
            padding: 1.25rem 1.5rem; border-radius: 16px; margin-bottom: 1rem;
            background: linear-gradient(125deg, #0F172A 0%, #1D4ED8 62%, #7C3AED 100%);
            color: #FFFFFF; box-shadow: 0 10px 28px rgba(30, 64, 175, .18);
        }
        .app-hero h1 { margin: 0; font-size: 1.85rem; letter-spacing: .02em; color: #FFFFFF; }
        .app-hero p { margin: .5rem 0 0; opacity: .9; font-size: .95rem; }
        .status-pill {
            display: inline-block; padding: .18rem .65rem; border-radius: 999px;
            font-size: .78rem; font-weight: 600; margin-right: .4rem; margin-top: .55rem;
            background: rgba(255,255,255,.16); color: #FFFFFF;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
            padding: .85rem 1rem; box-shadow: 0 2px 8px rgba(15, 23, 42, .04);
        }
        div[data-testid="stMetricLabel"] { color: #64748B; font-size: .82rem; }
        .section-title { font-size: 1.12rem; font-weight: 700; color: #0F172A; margin: .4rem 0 .1rem; }
        .hint { color: #64748B; font-size: .86rem; margin-bottom: .6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_geometry(fig: go.Figure, *, height: int = 360, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=44, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", color="#1E293B", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title="")
        if legend
        else dict(),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False)
    return fig


def churn_rate_bar_chart(frame: pd.DataFrame, title: str, *, height: int = 360) -> go.Figure | None:
    if not isinstance(frame, pd.DataFrame) or frame.empty or "churn_rate" not in frame.columns:
        return None
    data = frame.copy()
    data["churn_rate"] = pd.to_numeric(data["churn_rate"], errors="coerce").fillna(0.0)
    max_rate = float(data["churn_rate"].max())
    hover = "<b>%{x}</b><br>流失率：%{y:.1%}<br>用户数：%{customdata[0]:,}<br>流失人数：%{customdata[1]:,}<extra></extra>"
    custom = data.reindex(columns=["users", "churned_users"], fill_value=0).to_numpy()
    figure = go.Figure(
        go.Bar(
            x=data["name"].astype(str),
            y=data["churn_rate"],
            customdata=custom,
            marker_color=data["churn_rate"],
            marker_colorscale=[[0.0, "#DBEAFE"], [0.55, "#60A5FA"], [1.0, "#1D4ED8"]],
            text=[f"{value:.1%}" for value in data["churn_rate"]],
            textposition="outside",
            hovertemplate=hover,
            cliponaxis=False,
        )
    )
    figure.update_layout(title=dict(text=title, font=dict(size=15)), coloraxis_showscale=False)
    figure.update_yaxes(title="流失率", tickformat=".0%", range=[0.0, min(1.0, max(0.12, max_rate * 1.28))])
    return _style_geometry(figure, height=height)


def _step_bar_chart(frame: pd.DataFrame, title: str, x_column: str) -> go.Figure | None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    data = frame.copy()
    data["churn_rate"] = pd.to_numeric(data["churn_rate"], errors="coerce").fillna(0.0)
    custom = data.reindex(columns=["users"], fill_value=0).to_numpy()
    figure = go.Figure(
        go.Bar(
            x=data[x_column].astype(str),
            y=data["churn_rate"],
            customdata=custom,
            marker_color="#3B82F6",
            text=[f"{value:.1%}" for value in data["churn_rate"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>流失率：%{y:.1%}<br>用户数：%{customdata[0]:,}<extra></extra>",
        )
    )
    figure.update_layout(title=dict(text=title, font=dict(size=15)))
    figure.update_yaxes(title="流失率", tickformat=".0%", range=[0, max(0.15, float(data["churn_rate"].max()) * 1.25)])
    return _style_geometry(figure, height=330)


def event_type_chart(frame: pd.DataFrame) -> go.Figure | None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    data = frame.copy()
    data["事件"] = data["event_type"].map(lambda value: EVENT_TYPE_LABELS_ZH.get(str(value), str(value)))
    custom = data.reindex(columns=["users", "gmv"], fill_value=0).to_numpy()
    figure = go.Figure(
        go.Bar(
            x=data["events"],
            y=data["事件"],
            orientation="h",
            marker_color="#7C3AED",
            customdata=custom,
            text=[_fmt_int(value) for value in data["events"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>事件数：%{x:,}<br>用户数：%{customdata[0]:,}<br>GMV：¥%{customdata[1]:,.2f}<extra></extra>",
        )
    )
    figure.update_layout(title=dict(text="用户行为事件类型分布", font=dict(size=15)))
    figure.update_xaxes(title="事件数")
    return _style_geometry(figure, height=360)


def gmv_trend_chart(frame: pd.DataFrame) -> go.Figure | None:
    if not isinstance(frame, pd.DataFrame) or frame.empty or "activity_date" not in frame.columns:
        return None
    data = frame.copy()
    data["activity_date"] = pd.to_datetime(data["activity_date"], errors="coerce")
    data = data.dropna(subset=["activity_date"])
    if data.empty:
        return None
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=data["activity_date"],
            y=pd.to_numeric(data["gmv"], errors="coerce").fillna(0.0),
            name="GMV（元）",
            marker_color=PRIMARY_COLOR,
            hovertemplate="%{x|%Y-%m-%d}<br>GMV：¥%{y:,.2f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=data["activity_date"],
            y=pd.to_numeric(data["orders"], errors="coerce").fillna(0.0),
            name="订单数",
            mode="lines+markers",
            line=dict(color="#F59E0B", width=2.5),
            marker=dict(size=5),
            yaxis="y2",
            hovertemplate="%{x|%Y-%m-%d}<br>订单数：%{y:,}<extra></extra>",
        )
    )
    figure.update_layout(
        title=dict(text="近 30 天 GMV 与订单趋势", font=dict(size=15)),
        yaxis=dict(title="GMV（元）", gridcolor=GRID_COLOR),
        yaxis2=dict(title="订单数", overlaying="y", side="right", showgrid=False),
    )
    figure = _style_geometry(figure, height=360, legend=True)
    return figure


def gauge_chart(probability: float, threshold: float, risk_level: str, risk_label: str) -> go.Figure:
    percent = max(0.0, min(100.0, probability * 100.0))
    medium_cut = max(0.0, min(100.0, threshold * 60.0))
    high_cut = max(0.0, min(100.0, threshold * 100.0))
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percent,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44, "color": "#0F172A"}},
            title={"text": f"<b>{risk_label}</b>", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickwidth": 1},
                "bar": {"color": RISK_COLORS.get(risk_level, PRIMARY_COLOR), "thickness": 0.28},
                "bgcolor": "#F8FAFC",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, medium_cut], "color": "#DCFCE7"},
                    {"range": [medium_cut, high_cut], "color": "#FEF3C7"},
                    {"range": [high_cut, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.85,
                    "value": high_cut,
                },
            },
        )
    )
    figure.update_layout(height=300, margin=dict(l=28, r=28, t=58, b=18), paper_bgcolor="rgba(0,0,0,0)")
    return figure


def shap_factor_chart(factors: pd.DataFrame) -> go.Figure | None:
    if factors.empty:
        return None
    data = factors.copy()
    data["contribution"] = pd.to_numeric(data["contribution"], errors="coerce").fillna(0.0)
    data["abs_contribution"] = data["contribution"].abs()
    data = data.sort_values("abs_contribution", ascending=True)
    colors = ["#DC2626" if value >= 0 else "#2563EB" for value in data["contribution"]]
    labels = data["label"].astype(str) if "label" in data.columns else data["feature"].astype(str)
    figure = go.Figure(
        go.Bar(
            x=data["contribution"],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{value:+.4f}" for value in data["contribution"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>SHAP 贡献：%{x:+.4f}<extra></extra>",
        )
    )
    figure.update_layout(title=dict(text="SHAP Top 3 因子贡献", font=dict(size=15)))
    figure.update_xaxes(title="SHAP contribution（正值提升流失风险 / 负值降低风险）", zeroline=True, zerolinecolor="#94A3B8")
    return _style_geometry(figure, height=300)


PLOTLY_CONFIG = {"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def _render_chart(figure: go.Figure | None, *, empty_message: str = "暂无可展示数据") -> None:
    if figure is None:
        st.info(empty_message)
        return
    st.plotly_chart(figure, use_container_width=True, config=PLOTLY_CONFIG)


def _format_generated_at(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return "刚刚"
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return text[:19].replace("T", " ")


def render_hero(health: dict[str, Any] | None, health_error: str | None) -> None:
    if health:
        status_text = "服务正常" if health.get("status") == "ok" else "服务降级"
        db_text = "数据库已连接" if (health.get("database") or {}).get("ok") else "数据库异常"
        llm = health.get("llm") or {}
        mode_text = "LLM 问数" if llm.get("enabled") else "Mock 问数"
        badges = (
            f'<span class="status-pill">{status_text}</span>'
            f'<span class="status-pill">{db_text}</span>'
            f'<span class="status-pill">{mode_text}</span>'
        )
    else:
        badges = '<span class="status-pill">后端未连接</span>'
    st.markdown(
        f"""
        <div class="app-hero">
          <h1>{PROJECT_NAME}</h1>
          <p>SQL Server 特征视图 · 流失预测与 SHAP 归因 · 安全 T-SQL Text-to-SQL 问数 · 版本 {PROJECT_VERSION}</p>
          {badges}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if health_error:
        st.warning(health_error)


def render_sidebar(base_url: str, api_key: str, health: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.markdown("### 系统状态")
        if health:
            db = health.get("database") or {}
            model = health.get("model") or {}
            llm = health.get("llm") or {}
            st.write("后端状态：", "🟢 正常" if health.get("status") == "ok" else "🟠 降级")
            st.write("数据库：", "🟢 可用" if db.get("ok") else "🔴 异常")
            st.write("预测模型：", "🟢 已加载" if model.get("loaded") else "🔴 未就绪")
            st.write("问数模式：", f"🤖 {llm.get('model') or 'LLM'}" if llm.get("enabled") else "🧩 Mock 规则")
            if db.get("database"):
                st.caption(f"SQL Server · {db.get('database')}")
        else:
            st.write("后端状态：🔴 未连接")
        st.divider()
        st.markdown("### 连接配置")
        st.code(base_url, language=None)
        st.caption("API Key：" + ("已启用" if api_key.strip() else "未启用"))
        docs_url = f"{base_url.rstrip('/')}/docs"
        st.link_button("打开 FastAPI 文档", docs_url, use_container_width=True)
        if st.button("刷新全部缓存", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.divider()
        st.caption("前端仅访问 FastAPI；不直接连接 SQL Server，也不接触数据库凭据。")


def render_overview_tab(base_url: str, api_key: str) -> None:
    title_col, action_col = st.columns([5, 1])
    with title_col:
        st.subheader("业务概览与探索性分析")
        st.caption("由 SQL Server 视图 dbo.vw_user_rfm_features 与 dbo.user_events 聚合生成。")
    with action_col:
        if st.button("刷新概览", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    try:
        with st.spinner("正在加载业务指标与 EDA 数据..."):
            overview = fetch_overview(base_url, api_key)
    except ApiClientError as exc:
        st.error(f"加载概览失败：{exc.message}")
        if exc.status_code in {401, 403}:
            st.info("请检查 .env 中 API_KEY 是否与后端一致。")
        elif exc.status_code == 503:
            st.info("请确认已执行 python -m src.init_db 与 python -m src.generate_data --truncate，并检查 SQL Server 连接。")
        return

    kpis = overview.get("kpis") or {}
    st.caption(
        f"数据生成时间：{_format_generated_at(overview.get('generated_at'))} · "
        f"查询耗时：{_fmt_float(overview.get('elapsed_ms'), 1)} ms"
    )

    metric_rows = [
        [
            ("总用户数", _fmt_int(kpis.get("total_users")), "dbo.users 用户总量"),
            ("整体流失率", _fmt_pct(kpis.get("churn_rate")), "churn_label = 1 的占比"),
            ("流失用户数", _fmt_int(kpis.get("churned_users")), "历史观测窗口内已流失用户"),
            ("平均年龄", f"{_fmt_float(kpis.get('avg_age'), 1)} 岁", "模拟用户年龄均值"),
        ],
        [
            ("累计 GMV", _fmt_money(kpis.get("total_monetary")), "用户生命周期累计消费"),
            ("人均累计消费", _fmt_money(kpis.get("avg_monetary")), "monetary 字段均值"),
            ("平均购买次数", f"{_fmt_float(kpis.get('avg_frequency'), 1)} 次", "frequency 字段均值"),
            ("平均最近活跃间隔", f"{_fmt_float(kpis.get('avg_recency_days'), 1)} 天", "recency_days 字段均值"),
        ],
    ]
    for row in metric_rows:
        columns = st.columns(4)
        for column, (label, value, help_text) in zip(columns, row):
            with column:
                st.metric(label, value, help=help_text)

    st.markdown('<div class="section-title">流失率与用户结构</div>', unsafe_allow_html=True)
    channel_df = pd.DataFrame(overview.get("by_channel") or [])
    tier_df = pd.DataFrame(overview.get("by_tier") or [])
    city_df = pd.DataFrame(overview.get("by_city") or [])
    segment_df = pd.DataFrame(overview.get("by_rfm_segment") or [])

    left, right = st.columns(2)
    with left:
        _render_chart(churn_rate_bar_chart(channel_df, "各获客渠道流失率"))
    with right:
        _render_chart(churn_rate_bar_chart(tier_df, "各会员等级流失率"))

    left, right = st.columns(2)
    with left:
        city_figure = churn_rate_bar_chart(city_df, "城市用户数 TOP 15 · 流失率", height=400)
        if city_figure is not None:
            city_figure.update_xaxes(tickangle=-38)
        _render_chart(city_figure)
    with right:
        segment_figure = churn_rate_bar_chart(segment_df, "RFM 客群流失率", height=400)
        if segment_figure is not None:
            segment_figure.update_xaxes(tickangle=-28)
        _render_chart(segment_figure)

    st.markdown('<div class="section-title">行为与交易趋势</div>', unsafe_allow_html=True)
    event_df = pd.DataFrame(overview.get("event_types") or [])
    trend_df = pd.DataFrame(overview.get("gmv_trend") or [])
    left, right = st.columns(2)
    with left:
        _render_chart(event_type_chart(event_df))
    with right:
        _render_chart(gmv_trend_chart(trend_df))

    st.markdown('<div class="section-title">活跃度分桶与流失关系</div>', unsafe_allow_html=True)
    recency_df = pd.DataFrame(overview.get("recency_buckets") or [])
    frequency_df = pd.DataFrame(overview.get("frequency_buckets") or [])
    left, right = st.columns(2)
    with left:
        _render_chart(_step_bar_chart(recency_df, "最近活跃间隔分桶流失率", "bucket"))
    with right:
        _render_chart(_step_bar_chart(frequency_df, "购买频次分桶流失率", "bucket"))


def _format_factor_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        number = float(value)
        return f"{number:,.2f}" if abs(number) >= 10 or not number.is_integer() else f"{int(number):,}"
    return str(value)


def _render_profile(profile: dict[str, Any]) -> None:
    profile_rows = [
        ("会员等级", profile.get("membership_tier")),
        ("所在城市", profile.get("city")),
        ("获客渠道", profile.get("acquisition_channel")),
        ("RFM 客群", profile.get("rfm_segment")),
        ("最近活跃间隔", f"{_fmt_float(profile.get('recency_days'), 0)} 天"),
        ("购买次数", f"{_fmt_float(profile.get('frequency'), 0)} 次"),
        ("累计消费", _fmt_money(profile.get("monetary"))),
        ("R / F / M 得分", f"{_fmt_float(profile.get('r_score'), 0)} / {_fmt_float(profile.get('f_score'), 0)} / {_fmt_float(profile.get('m_score'), 0)}"),
    ]
    profile_df = pd.DataFrame(profile_rows, columns=["用户画像字段", "当前基线取值"])
    st.dataframe(profile_df, use_container_width=True, hide_index=True)


def _render_model_cv(metrics: dict[str, Any]) -> None:
    if not metrics:
        st.caption("模型产物未包含交叉验证明细。")
        return
    rows: list[dict[str, Any]] = []
    labels = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1-Score", "precision": "Precision", "recall": "Recall"}
    for key, label in labels.items():
        value = metrics.get(key)
        if isinstance(value, dict):
            mean = _as_float(value.get("mean"))
            std = _as_float(value.get("std"))
            rows.append({"指标": label, "5 折 CV 均值": round(mean, 4), "标准差": round(std, 4)})
        elif value is not None:
            rows.append({"指标": label, "5 折 CV 均值": round(_as_float(value), 4), "标准差": None})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_prediction_result(result: dict[str, Any], overrides: dict[str, Any]) -> None:
    probability = max(0.0, min(1.0, _as_float(result.get("churn_probability"))))
    threshold = _as_float(result.get("threshold"), 0.5)
    risk_level = str(result.get("risk_level") or "low")
    risk_label = str(result.get("risk_label") or "未知")
    model = result.get("model") or {}
    profile = result.get("profile") or {}
    factors_raw = result.get("top_factors") or []
    factors_df = pd.DataFrame(factors_raw)

    st.markdown('<div class="section-title">预测结果</div>', unsafe_allow_html=True)
    left, middle, right = st.columns([1.25, 1, 1.2])
    with left:
        st.plotly_chart(
            gauge_chart(probability, threshold, risk_level, f"{risk_label} · {result.get('prediction_label', '—')}"),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    with middle:
        st.metric("流失概率", _fmt_pct(probability, 1))
        st.metric("风险等级", risk_label)
        st.metric("决策阈值", f"{threshold:.2f}")
        st.caption(
            f"预测标签：{result.get('prediction_label', '—')} · 推理耗时：{_fmt_float(result.get('latency_ms'), 1)} ms"
        )
    with right:
        st.metric("用户 ID", _fmt_int(result.get("user_id")))
        st.metric("模型", str(model.get("display_name") or model.get("model_name") or "—"))
        st.caption(f"模型训练时间：{_format_generated_at(model.get('trained_at'))}")
        st.caption("概率 ≥ 阈值时二分类为「流失」；风险等级由同一阈值派生。")

    if overrides:
        st.info("本次请求启用了 What-if 特征覆盖：" + "、".join(FEATURE_LABELS_ZH.get(key, key) for key in sorted(overrides)))
    if result.get("explanation_error"):
        st.warning(str(result.get("explanation_error")))

    st.markdown('<div class="section-title">SHAP 可解释性归因（Top 3）</div>', unsafe_allow_html=True)
    st.caption("红色为正贡献（提升流失风险），蓝色为负贡献（降低流失风险）。SHAP 值表示相对基准的模型输出贡献，不等同于概率百分点。")
    if factors_df.empty:
        st.info("当前响应没有可用的 SHAP 因子（可能已降级为仅返回概率）。")
    else:
        if "label" not in factors_df.columns:
            factors_df["label"] = factors_df.get("feature", "")
        _render_chart(shap_factor_chart(factors_df))
        display_df = factors_df.copy()
        display_df["方向"] = display_df.get("direction_label", "")
        display_df["当前取值"] = display_df.get("value", pd.Series([None] * len(display_df))).map(_format_factor_value)
        display_df = display_df.reindex(columns=["feature", "label", "contribution", "方向", "当前取值"])
        display_df.columns = ["特征键", "因子", "SHAP 贡献", "方向", "当前取值"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-title">用户基线画像</div>', unsafe_allow_html=True)
        _render_profile(profile)
    with right:
        st.markdown('<div class="section-title">模型与验证概览</div>', unsafe_allow_html=True)
        st.caption(f"模型键：{model.get('model_name', '—')} · 基准值 base value：{_fmt_float(result.get('base_value'), 4)}")
        _render_model_cv(model.get("cv_metrics") or {})


def render_predict_tab(base_url: str, api_key: str) -> None:
    st.subheader("单用户实时流失预测")
    st.caption("读取该用户在 SQL Server 特征视图中的基线画像；可选覆盖部分特征做 What-if 分析，后端返回流失概率、风险分档与 SHAP Top 3 归因。")

    user_id = st.number_input("用户 ID（来自 dbo.users）", min_value=1, max_value=2_000_000_000, value=10001, step=1)
    numeric_values: dict[str, float | None] = {}
    categorical_values: dict[str, str | None] = {}

    with st.expander("可选：覆盖部分特征（What-if 情景分析）", expanded=False):
        st.caption("留空的字段沿用数据库基线；仅提交合法模型特征列，标签与时间字段会被后端拒绝。")
        st.markdown("**数值特征覆盖**")
        numeric_columns = st.columns(3)
        for index, (column, minimum, maximum, step) in enumerate(NUMERIC_OVERRIDE_FIELDS):
            with numeric_columns[index % 3]:
                numeric_values[column] = st.number_input(
                    FEATURE_LABELS_ZH.get(column, column),
                    min_value=minimum,
                    max_value=maximum,
                    value=None,
                    step=step,
                    key=f"override_num_{column}",
                    placeholder="留空 = 使用数据库基线",
                )
        st.markdown("**类别特征覆盖**")
        categorical_columns = st.columns(3)
        for index, (column, options) in enumerate(CATEGORICAL_OVERRIDE_OPTIONS):
            with categorical_columns[index % 3]:
                selected = st.selectbox(
                    FEATURE_LABELS_ZH.get(column, column),
                    options=["不覆盖", *options],
                    index=0,
                    key=f"override_cat_{column}",
                )
                categorical_values[column] = None if selected == "不覆盖" else selected

    action_left, action_right, _ = st.columns([1, 1, 4])
    with action_left:
        predict_clicked = st.button("开始预测", type="primary", use_container_width=True)
    with action_right:
        clear_clicked = st.button("清空上次结果", use_container_width=True)

    if clear_clicked:
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("prediction_overrides", None)
        st.info("已清空上次预测结果。")
        return

    if predict_clicked:
        overrides: dict[str, Any] = {}
        invalid_fields: list[str] = []
        for column, value in numeric_values.items():
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                invalid_fields.append(column)
                continue
            if math.isfinite(number):
                overrides[column] = number
            else:
                invalid_fields.append(column)
        for column, value in categorical_values.items():
            if value is not None:
                overrides[column] = value
        if invalid_fields:
            st.error("以下覆盖字段不是有效数字：" + "、".join(invalid_fields))
        else:
            payload: dict[str, Any] = {"user_id": int(user_id)}
            if overrides:
                payload["features"] = overrides
            try:
                with st.spinner("正在请求实时预测与 SHAP 归因..."):
                    response = request_json(base_url, "POST", "/predict", api_key=api_key, payload=payload, timeout=60)
            except ApiClientError as exc:
                st.session_state.pop("prediction_result", None)
                st.session_state.pop("prediction_overrides", None)
                st.error(f"预测失败：{exc.message}")
                if exc.status_code == 401:
                    st.info("请检查 .env 的 API_KEY 与请求头是否一致。")
                elif exc.status_code == 404:
                    st.info("用户不存在。请尝试导入数据范围内的 user_id，或先执行 python -m src.generate_data --truncate。")
                elif exc.status_code == 503:
                    st.info("请确认 SQL Server 可连接、特征视图存在且已完成 python -m src.train_model 生成 artifacts/model.joblib。")
                elif exc.status_code == 422 and exc.details:
                    st.json(exc.details)
            else:
                st.session_state["prediction_result"] = response
                st.session_state["prediction_overrides"] = overrides
                st.success("预测完成。")

    result = st.session_state.get("prediction_result")
    if isinstance(result, dict):
        render_prediction_result(result, st.session_state.get("prediction_overrides") or {})
    else:
        st.info("填写用户 ID 后点击「开始预测」。示例数据导入后可从 user_id = 10001 开始体验。")


# =============================================================================
# Tab 3：智能问数助手（Text-to-SQL 对话）
# =============================================================================
def _ensure_chat_state() -> list[dict[str, Any]]:
    if "chat_messages" not in st.session_state or not isinstance(st.session_state["chat_messages"], list):
        st.session_state["chat_messages"] = []
    return st.session_state["chat_messages"]


def _submit_chat_question(question: str, base_url: str, api_key: str) -> None:
    messages = _ensure_chat_state()
    clean_question = question.strip()
    if not clean_question:
        return
    messages.append({"role": "user", "content": clean_question})
    try:
        with st.spinner("正在生成安全 T-SQL、执行查询并总结分析..."):
            response = request_json(
                base_url,
                "POST",
                "/chat_sql",
                api_key=api_key,
                payload={"question": clean_question},
                timeout=110,
            )
    except ApiClientError as exc:
        detail_text = str(exc.details) if exc.details else ""
        messages.append(
            {
                "role": "assistant",
                "content": f"问数失败：{exc.message}" + (f"\n\n详细信息：`{detail_text}`" if detail_text else ""),
                "error": {"status_code": exc.status_code, "message": exc.message},
            }
        )
    else:
        messages.append({"role": "assistant", "content": response.get("summary") or "查询完成。", "response": response})
    if len(messages) > 24:
        st.session_state["chat_messages"] = messages[-24:]


def _render_sql_response(response: dict[str, Any]) -> None:
    rows = response.get("rows") or []
    columns = response.get("columns") or []
    row_count = response.get("row_count", len(rows))
    mode = str(response.get("mode") or "mock")
    summary_mode = str(response.get("summary_mode") or "rule")
    mode_label = f"LLM · {response.get('llm_model') or '兼容模型'}" if mode == "llm" else "Mock 规则模式"
    summary_label = {"llm": "LLM 总结", "rule": "规则总结", "rule_fallback": "规则回退总结"}.get(summary_mode, summary_mode)

    meta_cols = st.columns(4)
    meta_cols[0].caption(f"查询模式：{mode_label}")
    meta_cols[1].caption(f"摘要：{summary_label}")
    meta_cols[2].caption(f"返回行数：{_fmt_int(row_count)}")
    meta_cols[3].caption(f"耗时：{_fmt_float(response.get('elapsed_ms'), 0)} ms")
    if response.get("intent_label"):
        st.caption(f"识别意图：{response.get('intent_label')} ({response.get('intent') or '—'})")
    if response.get("truncated"):
        st.warning("结果超过安全返回上限，已按 TOP 规则截断。请缩小查询范围或增加聚合粒度。")
    if response.get("llm_sql_generation_ms") is not None:
        st.caption(f"SQL 生成耗时：{_fmt_float(response.get('llm_sql_generation_ms'), 0)} ms")

    if rows:
        frame = pd.DataFrame(rows, columns=columns or None)
        st.dataframe(frame, use_container_width=True, hide_index=True, height=min(520, 72 + 35 * min(len(frame), 12)))
    else:
        st.info("查询执行成功，但当前筛选条件下没有返回数据。")

    sql = str(response.get("sql") or "").strip()
    with st.expander("查看生成的 T-SQL（已通过只读安全校验）", expanded=False):
        st.code(sql or "-- 无 SQL", language="sql")
        st.caption("仅允许单条 SELECT / WITH 查询；写操作与 DDL、多语句、系统视图访问会被拦截，并强制限制返回行数。")


def render_chat_tab(base_url: str, api_key: str) -> None:
    st.subheader("智能问数助手（安全 T-SQL Text-to-SQL）")
    st.caption(
        "用自然语言询问业务数据：配置 LLM_API_KEY 时由 OpenAI 兼容模型生成 T-SQL；"
        "未配置时自动进入 Mock 规则演示模式。所有 SQL 均经过方言检查与只读安全校验后才执行。"
    )

    messages = _ensure_chat_state()
    top_left, top_right = st.columns([5, 1])
    with top_left:
        st.markdown("**示例问题**")
    with top_right:
        if st.button("清空对话", use_container_width=True, key="clear_chat"):
            st.session_state["chat_messages"] = []
            st.rerun()

    selected_question: str | None = None
    example_columns = st.columns(3)
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        with example_columns[index % 3]:
            if st.button(example, key=f"example_question_{index}", use_container_width=True):
                selected_question = example

    if selected_question:
        _submit_chat_question(selected_question, base_url, api_key)
        st.rerun()

    if "chat_error_notice" in st.session_state:
        st.error(st.session_state.pop("chat_error_notice"))

    if not messages:
        st.info("还没有对话。点击上方示例问题，或在底部输入框中输入你的业务问题。")
    else:
        for message in messages:
            role = message.get("role", "assistant")
            with st.chat_message(role, avatar="🧑‍💼" if role == "user" else "🤖"):
                st.markdown(str(message.get("content") or ""))
                response = message.get("response")
                if isinstance(response, dict):
                    _render_sql_response(response)
                error = message.get("error")
                if isinstance(error, dict):
                    status_code = error.get("status_code")
                    if status_code == 401:
                        st.info("请检查 .env 中 API_KEY 是否与后端一致。")
                    elif status_code in {400, 422}:
                        st.info("可换个问法，或点击示例问题体验内置的安全问数模板。")
                    elif status_code == 502:
                        st.info("LLM 调用失败。请检查 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL；也可清空 LLM_API_KEY 使用 Mock 模式。")
                    elif status_code == 503:
                        st.info("请确认 FastAPI 可访问 SQL Server，且已执行建库与造数脚本。")

    prompt = st.chat_input("输入业务问题，例如：各获客渠道的流失率对比")
    if prompt:
        _submit_chat_question(prompt, base_url, api_key)
        st.rerun()


# =============================================================================
# 应用入口
# =============================================================================
def main() -> None:
    st.set_page_config(
        page_title=PROJECT_NAME,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    settings = get_settings()
    base_url = settings.api_base_url.rstrip("/")
    api_key = settings.api_key

    health: dict[str, Any] | None = None
    health_error: str | None = None
    try:
        health = fetch_health(base_url, api_key)
    except ApiClientError as exc:
        health_error = f"后端健康检查失败：{exc.message}"

    render_hero(health, health_error)
    render_sidebar(base_url, api_key, health)

    overview_tab, predict_tab, chat_tab = st.tabs(
        ["📊 业务概览与 EDA", "🎯 单用户流失预测", "💬 智能问数助手"]
    )
    with overview_tab:
        render_overview_tab(base_url, api_key)
    with predict_tab:
        render_predict_tab(base_url, api_key)
    with chat_tab:
        render_chat_tab(base_url, api_key)

    st.divider()
    st.caption(
        f"{PROJECT_NAME} · v{PROJECT_VERSION} · Streamlit + Plotly 前端 · "
        "所有指标与预测结果均由后端实时查询 / 推理生成"
    )


if __name__ == "__main__":
    main()
