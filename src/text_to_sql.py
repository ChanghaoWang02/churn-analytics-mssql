"""安全的 T-SQL Text-to-SQL 问数助手（OpenAI 兼容 LLM + 规则 Mock 降级）。

工作流程：
1. 把 ``src/schema.py`` 的三张数据库对象（dbo.users / dbo.user_events /
   dbo.vw_user_rfm_features）与业务口径拼接为 T-SQL 系统 Prompt；
2. 配置了 ``LLM_API_KEY`` 时调用 OpenAI 兼容接口（OpenAI / DeepSeek / 通义千问等）生成 T-SQL；
   未配置时进入确定性的 Mock 规则模式（内置 8 类常见问数意图），保证项目开箱可演示；
3. 从 LLM 输出中提取 SQL 代码块 -> ``validate_readonly_sql`` 安全校验（仅 SELECT/WITH、禁止写操作、
   自动注入/收紧 TOP）-> ``run_readonly_sql`` 执行；
4. 基于真实查询结果生成中文自然语言总结（LLM 或规则模板）。

安全约束：
- 生成的 SQL 必须经过 ``src.db.validate_readonly_sql`` 检查，任何写操作 / DDL / 多语句都会被拒绝；
- 数据库账号仍应使用最小权限（db_datareader），应用层校验不替代数据库权限隔离；
- LLM 调用失败时抛出 ``LLMError``，不会绕过安全执行链路。

用法：
    python -m src.text_to_sql "各获客渠道的流失率对比"
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Iterable, Mapping, Sequence

from .config import Settings, get_settings
from .db import (
    QueryResult,
    UnsafeSQLError,
    run_readonly_sql,
    validate_readonly_sql,
)
from .schema import (
    CATEGORICAL_LABELS_ZH,
    EVENT_TYPES,
    EVENT_TYPE_LABELS_ZH,
    FEATURES_VIEW,
    FEATURE_LABELS_ZH,
    FEATURE_DESCRIPTIONS_ZH,
    VIEW_COLUMNS,
    VIEW_COLUMN_META,
    USERS_COLUMNS,
    USERS_TABLE,
    USER_EVENTS_COLUMNS,
    EVENTS_TABLE,
    AGGREGATE_LABELS_ZH,
    COLUMN_LABELS_ZH,
)

MAX_QUESTION_LENGTH = 500
DEFAULT_QUERY_MAX_ROWS = 200
MAX_SUMMARY_ROWS = 20

# 中文展示名补充（结果列 -> 中文标签）
RESULT_COLUMN_LABELS_ZH: dict[str, str] = {
    **COLUMN_LABELS_ZH,
    **AGGREGATE_LABELS_ZH,
    **CATEGORICAL_LABELS_ZH,
    "users": "用户数",
    "churned_users": "流失用户数",
    "churn_rate": "流失率",
    "avg_monetary": "平均累计消费(元)",
    "avg_recency_days": "平均最近活跃间隔(天)",
    "avg_frequency": "平均购买次数",
    "events": "事件数",
    "orders": "订单数",
    "gmv": "成交额GMV(元)",
    "activity_date": "日期",
}

# 多行结果中视为“指标列”的列名（其余列优先作为分组列展示）
METRIC_COLUMNS: frozenset[str] = frozenset(
    {
        "users",
        "user_count",
        "total_users",
        "churned_users",
        "churn_rate",
        "avg_monetary",
        "avg_recency_days",
        "avg_frequency",
        "events",
        "orders",
        "gmv",
        "count",
    }
)


class TextToSQLError(RuntimeError):
    """Text-to-SQL 流程中的可预期错误（问题为空 / SQL 提取失败 / 方言不合规等）。"""


class LLMError(TextToSQLError):
    """LLM 调用或输出解析失败（API 层映射为 502）。"""


# =============================================================================
# Prompt 构建（Schema + 业务口径，全部使用 T-SQL 术语）
# =============================================================================
def _render_table_columns(columns: Iterable[tuple[str, str, str]], indent: str = "  ") -> str:
    return "\n".join(f"{indent}{name} {dtype} -- {description}" for name, dtype, description in columns)


def build_schema_prompt() -> str:
    """把 schema.py 中的物理表 / 视图结构渲染为 Prompt 文本。"""
    view_columns = "\n".join(
        f"  {name} {dtype} -- {description}" for name, dtype, description in VIEW_COLUMN_META
    )
    return "\n".join(
        [
            f"数据库：Microsoft SQL Server（T-SQL 方言），当前库为业务分析库。",
            "",
            f"【表 1】{USERS_TABLE}（用户维度表，每个用户 1 行）",
            _render_table_columns(USERS_COLUMNS),
            "",
            f"【表 2】{EVENTS_TABLE}（用户行为明细表，每个行为事件 1 行）",
            _render_table_columns(USER_EVENTS_COLUMNS),
            "",
            f"【视图 3】{FEATURES_VIEW}（推荐优先使用：每个用户 1 行的 RFM 特征宽表，已聚合全部行为指标）",
            view_columns,
            "",
            "【枚举取值】",
            "  acquisition_channel: 自然搜索 / 付费搜索 / 社交媒体 / 内容社区 / 直播带货 / 邮件营销 / 线下地推 / 联盟推广",
            "  membership_tier: 普通会员 / 银卡会员 / 金卡会员 / 黑金会员",
            "  rfm_segment: 重要价值客户 / 新晋潜力客户 / 重要挽留客户 / 流失预警客户 / 高价值沉睡客户 / 低价值流失客户 / 活跃价值客户 / 一般保持客户",
            "  gender: 男 / 女 / 未知",
            "  event_type: " + " / ".join(f"{t}（{EVENT_TYPE_LABELS_ZH.get(t, t)}）" for t in EVENT_TYPES),
            "  device_type: Mobile / Desktop / MiniProgram / Tablet",
        ]
    )


BUSINESS_RULES: tuple[str, ...] = (
    "流失定义：dbo.users.churn_label = 1（或视图 dbo.vw_user_rfm_features.churn_label = 1）表示该用户已流失，0 表示留存。",
    "流失率 = 流失用户数 / 用户总数，请写成 CAST(SUM(CASE WHEN churn_label = 1 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT_BIG(*), 0) AS DECIMAL(6, 4))，结果取值 0~1。",
    "GMV（成交额）= dbo.user_events 中 event_type = N'purchase' 的 amount 之和；订单数 = event_type = N'purchase' 的事件数。",
    "“近 N 天”统一以观测快照时间 dbo.vw_user_rfm_features.snapshot_ts 的最大值为基准，使用 DATEADD(DAY, -(N-1), snapshot_ts) 计算起点；不要使用物理当前时间。",
    "金额 / 比率字段建议用 CAST(... AS DECIMAL(p, s)) 明确精度，除法必须用 NULLIF(分母, 0) 防止除零。",
    "视图 dbo.vw_user_rfm_features 已经包含 RFM 得分（r_score / f_score / m_score，5 为最优）、rfm_segment、events_30d、monetary_30d 等派生指标，优先直接使用视图。",
    "churn_label 只用于统计（如流失率、分组对比），不要用它当筛选条件去“挑出”高流失风险用户；高风险名单请基于 R/F/M 行为规则（例如 r_score <= 2 且 f_score <= 2）。",
)

SYSTEM_PROMPT_HEADER = """你是 Microsoft SQL Server（T-SQL）数据分析专家，负责把业务问题翻译成安全、可执行的只读查询。

【T-SQL 硬性要求】
1. 只输出一条以 SELECT 或 WITH 开头的只读查询，不得包含任何写操作、DDL、存储过程调用或多条语句。
2. 只能查询 dbo.users、dbo.user_events、dbo.vw_user_rfm_features 三个对象，禁止访问系统视图或系统过程。
3. 行数限制统一使用 TOP (n)，写在最外层 SELECT 之后（例如 SELECT TOP (20) ...）；严禁使用其他数据库的翻页 / 限流写法。
4. 日期运算只使用 DATEADD / DATEDIFF / CAST(... AS DATE)；获取当前时间使用 SYSUTCDATETIME()；字符串模糊匹配使用 LIKE。
5. 中文字符串常量必须加 N 前缀（例如 N'金卡会员'）；列别名使用英文 snake_case。
6. 不要使用 SELECT *，输出列数不超过 12 列；分组聚合请给出可读的别名（users、churned_users、churn_rate、gmv 等）。
7. 结果默认按业务含义排序（例如流失率降序、日期升序）。
8. 只输出一个 ```sql 代码块，代码块之外不要有任何解释文字。"""

SYSTEM_PROMPT_EXAMPLE = """【输出示例】
```sql
SELECT TOP (10) city, COUNT_BIG(*) AS users
FROM dbo.vw_user_rfm_features
GROUP BY city
ORDER BY users DESC
```"""


def build_sql_system_prompt() -> str:
    """完整系统 Prompt：T-SQL 规则 + 输出示例 + 数据库 Schema + 业务口径。"""
    rules = "\n".join(f"- {rule}" for rule in BUSINESS_RULES)
    return "\n\n".join(
        [
            SYSTEM_PROMPT_HEADER,
            SYSTEM_PROMPT_EXAMPLE,
            "【数据库 Schema】\n" + build_schema_prompt(),
            "【业务口径】\n" + rules,
        ]
    )


def build_sql_messages(question: str) -> list[dict[str, str]]:
    """构造 SQL 生成阶段的消息列表。"""
    return [
        {"role": "system", "content": build_sql_system_prompt()},
        {
            "role": "user",
            "content": (
                f"业务问题：{question}\n\n"
                "请只输出一个 ```sql 代码块，包含一条可直接在 Microsoft SQL Server 执行的只读 T-SQL 查询。"
            ),
        },
    ]

# =============================================================================
# Mock 规则模式（未配置 LLM_API_KEY 时的确定性降级方案）
# =============================================================================
# (intent, 中文名称, 触发关键词)；命中关键词最多者胜出，同分按声明顺序优先
MOCK_INTENTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "recent_gmv_trend",
        "近 30 天成交额（GMV）日趋势",
        (
            "近30天", "近 30 天", "最近30天", "最近 30 天", "30天", "30 天",
            "gmv", "成交额", "销售额", "销售趋势", "趋势", "每天", "日趋势",
        ),
    ),
    (
        "high_risk_users",
        "高流失风险用户名单",
        (
            "高风险", "风险最高", "预警", "可能流失", "流失风险", "最可能流失",
            "名单", "top", "前10", "前 10", "前20", "前 20", "前50", "前 50",
        ),
    ),
    ("rfm_segment", "RFM 客群分布", ("rfm", "客群", "分群", "细分", "客群分布")),
    ("event_type", "用户行为事件类型分布", ("事件类型", "事件分布", "行为分布", "行为类型")),
    ("channel_churn", "各获客渠道流失率", ("渠道", "acquisition_channel")),
    ("membership_churn", "各会员等级流失率", ("会员等级", "会员", "tier", "黑金", "金卡", "银卡")),
    ("city_churn", "各城市用户数与流失率", ("城市", "city", "地域", "地区")),
    ("overall_churn", "总体流失率概览", ("流失率", "流失", "overall", "总体", "整体", "概览", "summary")),
)


def match_mock_intent(question: str) -> str:
    """按关键词命中加权选择 Mock 意图；无命中时回退到总体流失率。

    具体维度意图（渠道 / 会员 / 城市 / RFM / 事件 / 趋势 / 名单）权重为 3，
    通用兜底意图 overall_churn 权重为 1，避免“各渠道流失率”被通用的“流失率”抢走。
    """
    lowered = str(question or "").lower()
    best_intent = "overall_churn"
    best_score = 0
    for intent, _label, keywords in MOCK_INTENTS:
        hits = sum(1 for keyword in keywords if keyword in lowered)
        if hits == 0:
            continue
        score = hits * (1 if intent == "overall_churn" else 3)
        if score > best_score:
            best_intent = intent
            best_score = score
    return best_intent


def _extract_top_n(question: str, default: int = 20, maximum: int = 200) -> int:
    patterns = (
        r"(?:top|前)\s*(\d{1,3})",
        r"(\d{1,3})\s*(?:名|个|位|条)",
    )
    for pattern in patterns:
        found = re.search(pattern, question, flags=re.IGNORECASE)
        if found:
            try:
                value = int(found.group(1))
            except ValueError:
                continue
            return max(1, min(value, maximum))
    return default


def _group_churn_select(group_column: str) -> str:
    return (
        f"SELECT {group_column},\n"
        "       COUNT_BIG(*) AS users,\n"
        "       SUM(CASE WHEN churn_label = 1 THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END) AS churned_users,\n"
        "       CAST(SUM(CASE WHEN churn_label = 1 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT_BIG(*), 0) AS DECIMAL(6, 4)) AS churn_rate,\n"
        "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary\n"
        "FROM dbo.vw_user_rfm_features\n"
        f"GROUP BY {group_column}\n"
        "ORDER BY churn_rate DESC, users DESC"
    )


def _mock_sql_for_intent(intent: str, question: str) -> str:
    """返回与意图对应的 T-SQL 查询（均通过 validate_readonly_sql 校验后执行）。"""
    if intent == "channel_churn":
        return _group_churn_select("acquisition_channel")

    if intent == "membership_churn":
        return (
            "SELECT membership_tier,\n"
            "       COUNT_BIG(*) AS users,\n"
            "       SUM(CASE WHEN churn_label = 1 THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END) AS churned_users,\n"
            "       CAST(SUM(CASE WHEN churn_label = 1 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT_BIG(*), 0) AS DECIMAL(6, 4)) AS churn_rate,\n"
            "       CAST(AVG(CAST(recency_days AS DECIMAL(10, 2))) AS DECIMAL(10, 2)) AS avg_recency_days,\n"
            "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary\n"
            "FROM dbo.vw_user_rfm_features\n"
            "GROUP BY membership_tier\n"
            "ORDER BY churn_rate DESC"
        )

    if intent == "rfm_segment":
        return (
            "SELECT rfm_segment,\n"
            "       COUNT_BIG(*) AS users,\n"
            "       SUM(CASE WHEN churn_label = 1 THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END) AS churned_users,\n"
            "       CAST(SUM(CASE WHEN churn_label = 1 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT_BIG(*), 0) AS DECIMAL(6, 4)) AS churn_rate,\n"
            "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary,\n"
            "       CAST(AVG(CAST(recency_days AS DECIMAL(10, 2))) AS DECIMAL(10, 2)) AS avg_recency_days,\n"
            "       CAST(AVG(CAST(frequency AS DECIMAL(10, 2))) AS DECIMAL(10, 2)) AS avg_frequency\n"
            "FROM dbo.vw_user_rfm_features\n"
            "GROUP BY rfm_segment\n"
            "ORDER BY churn_rate DESC, users DESC"
        )

    if intent == "city_churn":
        return (
            "SELECT TOP (15) city,\n"
            "       COUNT_BIG(*) AS users,\n"
            "       SUM(CASE WHEN churn_label = 1 THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END) AS churned_users,\n"
            "       CAST(SUM(CASE WHEN churn_label = 1 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT_BIG(*), 0) AS DECIMAL(6, 4)) AS churn_rate,\n"
            "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary\n"
            "FROM dbo.vw_user_rfm_features\n"
            "GROUP BY city\n"
            "ORDER BY users DESC"
        )

    if intent == "event_type":
        return (
            "SELECT event_type,\n"
            "       COUNT_BIG(*) AS events,\n"
            "       COUNT(DISTINCT user_id) AS users,\n"
            "       CAST(SUM(CASE WHEN event_type = N'purchase' THEN amount ELSE 0 END) AS DECIMAL(14, 2)) AS gmv\n"
            "FROM dbo.user_events\n"
            "GROUP BY event_type\n"
            "ORDER BY events DESC"
        )

    if intent == "recent_gmv_trend":
        return (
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
            "ORDER BY activity_date ASC"
        )

    if intent == "high_risk_users":
        top_n = _extract_top_n(question, default=20, maximum=200)
        return (
            f"SELECT TOP ({top_n}) user_id,\n"
            "       membership_tier,\n"
            "       acquisition_channel,\n"
            "       city,\n"
            "       recency_days,\n"
            "       frequency,\n"
            "       monetary,\n"
            "       r_score,\n"
            "       f_score,\n"
            "       m_score,\n"
            "       churn_label\n"
            "FROM dbo.vw_user_rfm_features\n"
            "WHERE r_score <= 2\n"
            "  AND f_score <= 2\n"
            "ORDER BY recency_days DESC, frequency ASC, monetary ASC"
        )

    # 默认：总体流失率概览
    return (
        "SELECT COUNT_BIG(*) AS total_users,\n"
        "       SUM(CASE WHEN churn_label = 1 THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END) AS churned_users,\n"
        "       CAST(SUM(CASE WHEN churn_label = 1 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT_BIG(*), 0) AS DECIMAL(6, 4)) AS churn_rate,\n"
        "       CAST(AVG(CAST(monetary AS DECIMAL(14, 2))) AS DECIMAL(14, 2)) AS avg_monetary,\n"
        "       CAST(AVG(CAST(recency_days AS DECIMAL(10, 2))) AS DECIMAL(10, 2)) AS avg_recency_days,\n"
        "       CAST(AVG(CAST(frequency AS DECIMAL(10, 2))) AS DECIMAL(10, 2)) AS avg_frequency\n"
        "FROM dbo.vw_user_rfm_features"
    )


def mock_sql(question: str) -> tuple[str, str]:
    """Mock 模式入口：返回 (T-SQL, intent)。"""
    intent = match_mock_intent(question)
    return _mock_sql_for_intent(intent, question), intent


def mock_intent_label(intent: str | None) -> str:
    for key, label, _keywords in MOCK_INTENTS:
        if key == intent:
            return label
    return "自定义查询"


# =============================================================================
# LLM 输出解析与方言检查
# =============================================================================
_FENCE_RE = re.compile(r"```(?:sql|tsql|mssql)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)

# 常见非 SQL Server 方言特征（命中即拒绝，避免把不兼容 SQL 直接发往数据库）
_FOREIGN_DIALECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("行数限制关键字", re.compile(r"\bLIM(?:IT)\b", flags=re.IGNORECASE)),
    ("ILIKE 匹配", re.compile(r"\bIL(?:IKE)\b", flags=re.IGNORECASE)),
    ("NOW 函数", re.compile(r"\bNO(?:W)\s*\(", flags=re.IGNORECASE)),
    ("IFNULL 函数", re.compile(r"\bIF(?:NULL)\s*\(", flags=re.IGNORECASE)),
    ("DATE_FORMAT 函数", re.compile(r"\bDATE_(?:FORMAT)\s*\(", flags=re.IGNORECASE)),
    ("CURDATE 函数", re.compile(r"\bCUR(?:DATE)\s*\(", flags=re.IGNORECASE)),
)

_SYSTEM_SCHEMA_RE = re.compile(
    r"\b(?:sys|INFORMATION_SCHEMA)\s*\.", flags=re.IGNORECASE
)


def _strip_literals_and_comments(sql: str) -> str:
    """去注释并屏蔽字符串常量，避免方言关键字检查误伤字符串内容。"""
    from .db import _scan_transform  # 复用 db.py 的词法扫描，保证与安全校验一致

    return _scan_transform(sql, mask_literals=True)


def lint_tsql_dialect(sql: str) -> None:
    """拒绝明显不属于 T-SQL 的写法，抛出 TextToSQLError 给出可读原因。"""
    masked = _strip_literals_and_comments(sql)
    for label, pattern in _FOREIGN_DIALECT_PATTERNS:
        if pattern.search(masked):
            raise TextToSQLError(f"生成的 SQL 使用了非 SQL Server 方言（{label}），已拒绝执行。请改写为 T-SQL 后重试。")
    if _SYSTEM_SCHEMA_RE.search(masked):
        raise UnsafeSQLError("仅允许查询业务表 / 视图，禁止访问系统视图（sys / INFORMATION_SCHEMA）")


def extract_sql(text: str) -> str:
    """从 LLM 输出中提取 T-SQL 语句（支持 ```sql 代码块与带说明文字的回复）。"""
    if not isinstance(text, str) or not text.strip():
        raise LLMError("LLM 返回内容为空，无法提取 SQL。")
    match = _FENCE_RE.search(text)
    candidate = match.group(1) if match else text
    candidate = candidate.strip()
    if not candidate:
        raise LLMError("LLM 返回的代码块为空。")

    # 代码块外 / 无代码块时，截取从第一个 SELECT / WITH 开始的内容
    found = re.search(r"\b(SELECT|WITH)\b", candidate, flags=re.IGNORECASE)
    if not found:
        raise LLMError("LLM 输出中未找到 SELECT / WITH 查询语句。")
    candidate = candidate[found.start():].strip()

    # 截断到第一条语句结束（分号后紧跟换行或文本结尾）
    end = re.search(r";\s*(?:\r?\n|$)", candidate)
    if end:
        candidate = candidate[: end.start() + 1].strip()
    else:
        candidate = candidate.rstrip().rstrip(";").strip()
    if not candidate:
        raise LLMError("LLM 输出中未找到有效的 SQL 语句。")
    return candidate



# =============================================================================
# 查询结果格式化与规则摘要
# =============================================================================
_RATIO_SUFFIXES: tuple[str, ...] = ("_rate", "_share", "_ratio")
_MONEY_TOKENS: tuple[str, ...] = ("monetary", "gmv", "amount", "spend", "avg_order_value")
_MAX_SUMMARY_CHARS = 1200


def _column_label(name: str) -> str:
    """结果列 -> 中文展示名（缺失时回退原列名）。"""
    return RESULT_COLUMN_LABELS_ZH.get(name, COLUMN_LABELS_ZH.get(name, name))


def _result_fields(
    result: QueryResult | Mapping[str, Any],
) -> tuple[list[str], list[dict[str, Any]], int, bool]:
    """把 QueryResult 或同结构 dict 统一拆成 (columns, rows, row_count, truncated)。"""
    if isinstance(result, QueryResult):
        return list(result.columns), list(result.rows), int(result.row_count), bool(result.truncated)
    columns = list(result.get("columns") or [])
    rows = list(result.get("rows") or [])
    try:
        row_count = int(result.get("row_count", len(rows)) or 0)
    except (TypeError, ValueError):
        row_count = len(rows)
    return columns, rows, row_count, bool(result.get("truncated", False))


def _is_ratio_column(name: str) -> bool:
    lower = name.lower()
    return lower == "churn_rate" or lower.endswith(_RATIO_SUFFIXES)


def _format_ratio(value: Any) -> str | None:
    """把 0~1 的比率格式化为百分比；无法转换时返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return f"{number * 100:.2f}%"


def _format_metric(name: str, value: Any) -> str:
    """按列名语义格式化指标值：比率 -> 百分比、金额 -> 千分位两位小数。"""
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "是" if value else "否"
    if _is_ratio_column(name):
        percent = _format_ratio(value)
        if percent is not None:
            return percent
    if isinstance(value, (int, float)):
        number = float(value)
        if number != number:
            return "N/A"
        lower = name.lower()
        if any(token in lower for token in _MONEY_TOKENS):
            return f"{number:,.2f}"
        if lower.endswith("_id"):
            return str(int(number)) if number.is_integer() else f"{number:,.2f}"
        if isinstance(value, int) or number.is_integer():
            return f"{int(number):,}"
        return f"{number:,.2f}"
    return str(value)


def _format_dimension(value: Any) -> str:
    """维度值展示：None -> 未知，布尔 -> 是/否，其余转字符串。"""
    if value is None:
        return "未知"
    if isinstance(value, bool):
        return "是" if value else "否"
    return str(value)


def _render_row(
    row: Mapping[str, Any],
    dim_columns: Sequence[str],
    metric_columns: Sequence[str],
) -> str:
    dims = " / ".join(
        f"{_column_label(col)}={_format_dimension(row.get(col))}"
        for col in dim_columns
        if col in row
    )
    metrics = "，".join(
        f"{_column_label(col)} {_format_metric(col, row.get(col))}"
        for col in metric_columns
        if col in row
    )
    if dims and metrics:
        return f"{dims}：{metrics}"
    return dims or metrics


def _churn_rate_extremes(
    rows: Sequence[Mapping[str, Any]],
    dim_columns: Sequence[str],
    metric_columns: Sequence[str],
) -> str | None:
    """当结果含 churn_rate 且有多行时，补充最高 / 最低流失率的文字描述。"""
    if "churn_rate" not in metric_columns or not dim_columns or len(rows) < 2:
        return None
    label_col = dim_columns[0]
    scored: list[tuple[float, str]] = []
    for row in rows:
        if "churn_rate" not in row:
            continue
        number = _format_ratio(row.get("churn_rate"))
        if number is None:
            continue
        try:
            scored.append((float(row["churn_rate"]), _format_dimension(row.get(label_col))))
        except (TypeError, ValueError):
            continue
    if len(scored) < 2:
        return None
    highest = max(scored, key=lambda item: item[0])
    lowest = min(scored, key=lambda item: item[0])
    return (
        f"其中{_column_label(label_col)}“{highest[1]}”流失率最高（{highest[0] * 100:.2f}%），"
        f"“{lowest[1]}”最低（{lowest[0] * 100:.2f}%）。"
    )


def build_rule_based_summary(
    result: QueryResult | Mapping[str, Any],
    intent: str | None = None,
    max_rows: int = 10,
) -> str:
    """不依赖 LLM 的确定性中文摘要（Mock 模式与 LLM 摘要失败时的回退方案）。"""
    columns, rows, row_count, truncated = _result_fields(result)
    prefix = f"【{intent}】" if intent else ""

    if row_count == 0 or not rows:
        return (
            f"{prefix}未查询到符合条件的数据。"
            "建议检查筛选条件（如时间范围、会员等级、城市等）是否过窄，"
            "或确认已执行数据初始化与造数脚本（python -m src.init_db 与 python -m src.generate_data --truncate）。"
        )

    # 指标列 vs 维度列：已知指标列优先；若结果中没有已知指标列，则把最后一列当作指标
    metric_columns = [col for col in columns if col in METRIC_COLUMNS]
    dim_columns = [col for col in columns if col not in METRIC_COLUMNS]
    if not metric_columns and columns:
        metric_columns = columns[-1:]
        dim_columns = columns[:-1]

    shown = max(1, int(max_rows))
    preview = rows[:shown]
    limit_note = f"（最多展示前 {len(preview)} 行）" if row_count > len(preview) or truncated else ""
    truncate_note = "，已按 TOP 200 截断" if truncated else ""
    parts: list[str] = [f"{prefix}共返回 {row_count:,} 行{truncate_note}{limit_note}。"]

    if len(columns) == 1 and not dim_columns:
        # 单列结果（例如 COUNT(*)）：直接给出“标签 值”
        col = columns[0]
        parts.append(f"{_column_label(col)} 为 {_format_metric(col, rows[0].get(col))}。")
    else:
        for row in preview:
            text = _render_row(row, dim_columns, metric_columns)
            if text:
                parts.append(f"- {text}")

    extremes = _churn_rate_extremes(rows, dim_columns, metric_columns)
    if extremes:
        parts.append(extremes)

    if "churn_label" in columns:
        parts.append(
            "说明：该名单按 RFM 行为规则筛选（r_score <= 2 且 f_score <= 2），"
            "用于运营圈选高流失风险用户；churn_label 仅作事后校验参考，不代表模型预测结果。"
        )

    summary = "\n".join(parts) if len(parts) > 2 else "".join(parts)
    if len(summary) > _MAX_SUMMARY_CHARS:
        summary = summary[: _MAX_SUMMARY_CHARS - 1].rstrip() + "…"
    return summary


# =============================================================================
# LLM 调用（OpenAI 兼容接口：OpenAI / DeepSeek / 通义千问等）
# =============================================================================
def _short_error(exc: BaseException, limit: int = 400) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _create_client(settings: Settings) -> Any:
    """延迟导入 openai 并创建客户端；未安装依赖时给出可操作的错误提示。"""
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - 取决于运行环境
        raise LLMError(
            "未安装 openai 依赖，无法调用 LLM。请执行 pip install -r requirements.txt，"
            "或清空 LLM_API_KEY 使用 Mock 演示模式。"
        ) from exc
    try:
        return OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url or None,
            timeout=float(settings.llm_timeout_seconds),
            max_retries=1,
        )
    except Exception as exc:  # noqa: BLE001 - SDK 初始化异常统一转为 LLMError
        raise LLMError(f"初始化 LLM 客户端失败：{type(exc).__name__}: {_short_error(exc)}") from exc


def _chat_completion(messages: list[dict[str, str]], settings: Settings, *, stage: str) -> str:
    """调用 Chat Completions 接口并返回首条回复文本；任何异常统一转 LLMError。"""
    client = _create_client(settings)
    model = settings.llm_model.strip() or "gpt-4o-mini"
    common: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(settings.llm_temperature),
    }
    try:
        try:
            response = client.chat.completions.create(
                **common, max_tokens=int(settings.llm_max_tokens)
            )
        except Exception as exc:  # noqa: BLE001
            # 部分新模型只接受 max_completion_tokens：命中时做一次兼容重试
            if "max_tokens" not in str(exc):
                raise
            response = client.chat.completions.create(
                **common, max_completion_tokens=int(settings.llm_max_tokens)
            )
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"{stage}失败：{type(exc).__name__}: {_short_error(exc)}") from exc

    try:
        choices = response.choices or []
        content = choices[0].message.content if choices else ""
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"{stage}失败：无法解析 LLM 响应（{type(exc).__name__}）") from exc
    text = content.strip() if isinstance(content, str) else ""
    if not text:
        raise LLMError(f"{stage}失败：LLM 返回内容为空。")
    return text


def generate_sql_with_llm(question: str, settings: Settings | None = None) -> str:
    """调用 LLM 生成 T-SQL，并从回复中提取 SQL 语句（尚未执行）。"""
    current = settings or get_settings()
    raw = _chat_completion(build_sql_messages(question), current, stage="LLM 生成 SQL ")
    return extract_sql(raw)


# =============================================================================
# 自然语言分析总结
# =============================================================================
SUMMARY_SYSTEM_PROMPT = """你是一名资深数据分析师。请严格基于给出的 SQL 查询结果，用简体中文回答业务问题。

【硬性要求】
1. 只能使用查询结果中出现的数字与维度取值，禁止编造、猜测或补充未提供的数据；
2. 先用 1 句话直接回答业务问题，再点出最高 / 最低、关键数字或明显异常（2~3 句）；
3. 若查询结果为空，明确说明未查询到符合条件的数据，并给出可能的排查方向；
4. 最后给出 1 条可落地的运营或分析建议（数据不足以支撑时可省略）；
5. 输出纯文本段落，不要 Markdown 表格、不要代码块，整体控制在 200 字以内。"""


def build_summary_messages(
    question: str,
    result: QueryResult | Mapping[str, Any],
    max_rows: int = 12,
) -> list[dict[str, str]]:
    """构造分析总结阶段的消息列表（只附带前若干行，避免 token 膨胀）。"""
    columns, rows, row_count, truncated = _result_fields(result)
    limit = max(1, min(int(max_rows), MAX_SUMMARY_ROWS))
    preview = rows[:limit]
    payload = {
        "columns": [{"name": col, "label": _column_label(col)} for col in columns],
        "row_count": row_count,
        "truncated": truncated,
        "preview_row_count": len(preview),
        "rows": preview,
    }
    user_content = (
        f"业务问题：{question}\n\n"
        f"SQL 查询结果（JSON，最多附带前 {len(preview)} 行）：\n"
        + json.dumps(payload, ensure_ascii=False, default=str)
        + "\n\n请基于以上结果输出中文分析总结。"
    )
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def summarize_with_llm(
    question: str,
    result: QueryResult | Mapping[str, Any],
    settings: Settings | None = None,
) -> str:
    """调用 LLM 生成自然语言分析总结（失败时抛 LLMError，由调用方决定是否回退）。"""
    current = settings or get_settings()
    raw = _chat_completion(
        build_summary_messages(question, result), current, stage="LLM 生成分析总结"
    )
    text = raw.strip()
    if len(text) > 1500:
        text = text[:1499].rstrip() + "…"
    return text


# =============================================================================
# 统一入口：问题 -> T-SQL -> 安全校验 -> 只读执行 -> 中文总结
# =============================================================================
def _normalize_question(question: str) -> str:
    if not isinstance(question, str):
        raise TextToSQLError("问题必须是字符串。")
    text = " ".join(question.split())
    if not text:
        raise TextToSQLError("问题不能为空，请输入你想查询的业务问题。")
    if len(text) > MAX_QUESTION_LENGTH:
        raise TextToSQLError(f"问题过长（{len(text)} 字符），请控制在 {MAX_QUESTION_LENGTH} 字符以内。")
    return text


def ask_question(question: str, settings: Settings | None = None) -> dict[str, Any]:
    """Text-to-SQL 问数统一入口。

    流程：问题清洗 ->（LLM 或 Mock 规则）生成 T-SQL -> 方言 lint -> 只读安全校验（强制 TOP 200）
    -> 只读执行 -> 中文分析总结（LLM 失败时回退规则摘要）。

    Returns:
        dict: 可直接 JSON 序列化的问数结果，包含 question / sql / columns / rows /
        row_count / truncated / summary / summary_mode / mode / intent / 各阶段耗时等字段。

    Raises:
        TextToSQLError: 问题非法、LLM 输出无法解析等；
        LLMError: LLM 调用或输出解析失败；
        UnsafeSQLError: SQL 未通过只读安全校验 / 方言校验；
        Exception: 数据库连接或执行异常（由 API 层转换为 503）。
    """
    current = settings or get_settings()
    started = time.perf_counter()
    clean_question = _normalize_question(question)

    llm_sql_ms: float | None = None
    intent: str | None = None
    intent_label: str | None = None

    if current.llm_enabled:
        mode = "llm"
        sql_started = time.perf_counter()
        raw_sql = generate_sql_with_llm(clean_question, current)
        llm_sql_ms = round((time.perf_counter() - sql_started) * 1000, 1)
    else:
        mode = "mock"
        raw_sql, intent = mock_sql(clean_question)
        intent_label = mock_intent_label(intent)

    # 任何来源的 SQL（LLM / Mock）都必须经过同一套方言检查 + 只读安全校验
    lint_tsql_dialect(raw_sql)
    safe_sql = validate_readonly_sql(raw_sql, max_rows=DEFAULT_QUERY_MAX_ROWS)
    result = run_readonly_sql(safe_sql, max_rows=DEFAULT_QUERY_MAX_ROWS, settings=current)

    # 分析总结：Mock 模式只用规则摘要；LLM 模式的总结失败时回退规则摘要，不影响已成功执行的查询
    summary_mode = "rule"
    summary = build_rule_based_summary(result, intent=intent_label)
    if mode == "llm":
        try:
            summary = summarize_with_llm(clean_question, result, current)
            summary_mode = "llm"
        except LLMError:
            summary_mode = "rule_fallback"

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return {
        "question": clean_question,
        "sql": result.sql,
        "columns": result.columns,
        "rows": result.rows,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "summary": summary,
        "summary_mode": summary_mode,
        "mode": mode,
        "intent": intent,
        "intent_label": intent_label,
        "llm_model": current.llm_model if mode == "llm" else None,
        "llm_sql_generation_ms": llm_sql_ms,
        "sql_execution_ms": result.elapsed_ms,
        "elapsed_ms": elapsed_ms,
    }


# 语义化别名（与模块同名，便于外部按 text_to_sql(...) 调用）
text_to_sql = ask_question


# =============================================================================
# CLI：python -m src.text_to_sql "各获客渠道的流失率对比"
# =============================================================================
def _console_print(text: str = "") -> None:
    """在 Windows GBK 控制台等编码受限环境下安全打印中文。"""
    import sys

    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def _print_payload(payload: Mapping[str, Any], preview: int) -> None:
    _console_print("=" * 82)
    _console_print(f"问题：{payload.get('question', '')}")
    mode_text = "LLM" if payload.get("mode") == "llm" else "Mock 规则模式（未配置 LLM_API_KEY）"
    intent_text = payload.get("intent_label") or "-"
    _console_print(f"模式：{mode_text} | 意图：{intent_text} | 来源：{payload.get('mode')}")
    _console_print("-" * 82)
    _console_print("生成的 T-SQL：")
    _console_print(str(payload.get("sql", "")))
    _console_print("-" * 82)
    columns = list(payload.get("columns") or [])
    rows = list(payload.get("rows") or [])
    _console_print(
        f"查询结果：{payload.get('row_count', len(rows))} 行"
        + ("（已按 TOP 200 截断）" if payload.get("truncated") else "")
        + f"，以下预览前 {min(preview, len(rows))} 行"
    )
    if columns:
        _console_print(" | ".join(str(col) for col in columns))
        for row in rows[:preview]:
            _console_print(" | ".join(f"{row.get(col)!s}" for col in columns))
    _console_print("-" * 82)
    _console_print("分析总结：")
    _console_print(str(payload.get("summary", "")))
    timing = [f"总计 {payload.get('elapsed_ms', 0):.1f}ms", f"SQL 执行 {payload.get('sql_execution_ms', 0):.1f}ms"]
    if payload.get("llm_sql_generation_ms") is not None:
        timing.insert(0, f"LLM 生成 SQL {payload['llm_sql_generation_ms']:.1f}ms")
    _console_print("-" * 82)
    _console_print("耗时：" + " | ".join(timing))
    _console_print("=" * 82)


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：返回进程退出码（0 成功 / 1 执行失败 / 2 参数错误）。"""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="python -m src.text_to_sql",
        description="安全的 T-SQL Text-to-SQL 问数助手（未配置 LLM_API_KEY 时使用 Mock 规则模式）",
    )
    parser.add_argument("question", nargs="*", help="自然语言业务问题，例如：各获客渠道的流失率对比")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出完整结果（便于脚本集成）")
    parser.add_argument("--preview", type=int, default=MAX_SUMMARY_ROWS, help=f"终端预览行数（默认 {MAX_SUMMARY_ROWS}）")
    args = parser.parse_args(argv)

    question = " ".join(args.question).strip()
    if not question:
        parser.print_help()
        return 2

    try:
        payload = ask_question(question)
    except LLMError as exc:
        _console_print(f"[error] LLM 调用失败：{_short_error(exc, 600)}")
        _console_print("提示：可清空 LLM_API_KEY 使用 Mock 演示模式，或检查 LLM_BASE_URL / LLM_MODEL / 网络。")
        return 1
    except TextToSQLError as exc:
        _console_print(f"[error] 问数失败：{_short_error(exc, 600)}")
        return 1
    except UnsafeSQLError as exc:
        _console_print(f"[error] SQL 未通过安全校验，已拒绝执行：{_short_error(exc, 600)}")
        return 1
    except Exception as exc:  # noqa: BLE001 - 数据库连接 / 执行异常
        _console_print(f"[error] 执行失败：{type(exc).__name__}: {_short_error(exc, 600)}")
        _console_print(
            "排查建议：确认 SQL Server 可连接、已执行 python -m src.init_db 与 python -m src.generate_data --truncate，"
            "并检查 .env 中 DB_* 配置与 ODBC Driver 18。"
        )
        return 1

    if args.json:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    else:
        _print_payload(payload, preview=max(1, int(args.preview)))
    return 0


__all__ = [
    "MAX_QUESTION_LENGTH",
    "DEFAULT_QUERY_MAX_ROWS",
    "MAX_SUMMARY_ROWS",
    "TextToSQLError",
    "LLMError",
    "build_schema_prompt",
    "build_sql_system_prompt",
    "build_sql_messages",
    "build_summary_messages",
    "SUMMARY_SYSTEM_PROMPT",
    "MOCK_INTENTS",
    "match_mock_intent",
    "mock_sql",
    "mock_intent_label",
    "lint_tsql_dialect",
    "extract_sql",
    "build_rule_based_summary",
    "generate_sql_with_llm",
    "summarize_with_llm",
    "ask_question",
    "text_to_sql",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
