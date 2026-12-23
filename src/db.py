"""SQL Server 访问层：连接池 + 只读 SQL 安全校验 + 只读执行。

安全设计（纵深防御）：
1. ``validate_readonly_sql`` 对 SQL 做词法级校验：
   - 先屏蔽注释、字符串常量、引号标识符，避免用注释/字符串绕过；
   - 仅允许以 ``SELECT`` 或 ``WITH`` 开头的单条语句，出现多个分号直接拒绝；
   - 命中 INSERT/UPDATE/DELETE/DROP/ALTER/TRUNCATE/EXEC/CREATE/MERGE/GRANT/REVOKE 等
     任何写操作 / DDL / 权限 / 危险关键字即抛出 ``UnsafeSQLError``；
2. ``validate_readonly_sql`` 会强制重写行数限制：在顶层 SELECT 上注入或收紧 ``TOP (N)``，
   默认 200 行（硬上限 1000），并删除 ``PERCENT`` / ``WITH TIES`` 避免绕过；
3. ``run_readonly_sql`` 在执行时再通过 ``fetchmany(N + 1)`` 做物理截断，双重保险；
4. 生产部署请为应用创建仅具备 ``db_datareader`` 的只读账号（见 README 安全章节），
   本模块的校验不能替代数据库权限最小化。

对外主要接口：
- ``get_engine()`` / ``ping_database()`` / ``test_connection()``
- ``validate_readonly_sql(sql, max_rows=200) -> str``
- ``run_readonly_sql(sql, params=None, max_rows=200) -> QueryResult``
- ``execute_script(path)`` / ``run_write_sql(...)``（仅供 init_db / generate_data 使用）
- ``fetch_user_features(user_id)`` / ``load_features_dataframe()``
- ``to_jsonable(value)``
"""
from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .config import PROJECT_ROOT, Settings, get_settings
from .schema import FEATURES_VIEW

# =============================================================================
# 常量与异常
# =============================================================================
DEFAULT_MAX_ROWS = 200
HARD_MAX_ROWS = 1000
MAX_SQL_LENGTH = 8000

_WORD_RE = re.compile(r"[A-Za-z_@#][A-Za-z0-9_@#$]*")
_STARTS_READ_RE = re.compile(r"^(SELECT|WITH)\b", re.IGNORECASE)

# 宽松覆盖所有写操作 / DDL / 权限 / 过程执行 / 会话控制关键字（匹配前已屏蔽字面量，不会误伤字符串）
_FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "EXEC", "EXECUTE",
    "CREATE", "MERGE", "GRANT", "REVOKE", "DENY",
    "BACKUP", "RESTORE", "SHUTDOWN", "DBCC", "CHECKPOINT", "RECONFIGURE",
    "DECLARE", "PRINT", "RAISERROR", "THROW", "GOTO", "WAITFOR", "KILL",
    "BULK", "INTO", "BEGIN", "COMMIT", "ROLLBACK", "TRANSACTION",
    "CURSOR", "DEALLOCATE",
    "OPENROWSET", "OPENQUERY", "OPENDATASOURCE", "OPENXML",
    "WRITETEXT", "UPDATETEXT", "READTEXT", "SETUSER", "USE",
)
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)
_SYSTEM_PROC_RE = re.compile(r"\b(?:sp|xp)_[A-Za-z0-9_]+", re.IGNORECASE)


class UnsafeSQLError(ValueError):
    """SQL 未通过只读安全校验时抛出。"""


class DatabaseError(RuntimeError):
    """数据库连接或执行失败（不含 SQL 安全校验错误）。"""


@dataclass
class QueryResult:
    """只读查询结果（所有值均已转换为可 JSON 序列化的原生类型）。"""

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    sql: str
    elapsed_ms: float

    def to_dict(self, preview_rows: int | None = None) -> dict[str, Any]:
        rows = self.rows if preview_rows is None else self.rows[:preview_rows]
        return {
            "columns": self.columns,
            "rows": rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "elapsed_ms": self.elapsed_ms,
        }


# =============================================================================
# 类型转换
# =============================================================================
def to_jsonable(value: Any) -> Any:
    """将 pyodbc / numpy / Decimal / datetime 等值转换为可 JSON 序列化的原生类型。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, Decimal):
        number = float(value)
        return None if (math.isnan(number) or math.isinf(number)) else number
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, (date, dt_time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return to_jsonable(item_method())
        except Exception:  # pragma: no cover - 极端兜底
            pass
    return str(value)


def _short_error(exc: BaseException, limit: int = 400) -> str:
    """压缩多行数据库错误信息，便于日志与 API 返回。"""
    text = " ".join(str(exc).split())
    return text[:limit] + ("..." if len(text) > limit else "")


# =============================================================================
# SQL 词法屏蔽与只读校验
# =============================================================================
def _scan_transform(sql: str, *, mask_literals: bool) -> str:
    """扫描 SQL，返回与原文等长的副本。

    - 所有注释（``-- ...`` 与 ``/* ... */``）替换为空格（保留换行）；
    - ``mask_literals=True`` 时，字符串常量、双引号标识符、方括号标识符的内容也替换为空格；
    - ``mask_literals=False`` 时仅去注释，字面量原样保留（用于得到合法可执行 SQL）；
    - 遇到未闭合的字符串 / 注释 / 标识符直接抛出 ``UnsafeSQLError``。
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            j = sql.find("\n", i + 2)
            end = n if j == -1 else j
            out.append(" " * (end - i))
            i = end
            continue
        if ch == "/" and nxt == "*":
            j = sql.find("*/", i + 2)
            if j == -1:
                raise UnsafeSQLError("SQL 包含未闭合的块注释，已拒绝执行")
            end = j + 2
            segment = sql[i:end]
            out.append("".join("\n" if c == "\n" else " " for c in segment))
            i = end
            continue
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    j += 1
                    closed = True
                    break
                j += 1
            if not closed:
                raise UnsafeSQLError("SQL 包含未闭合的字符串或引号标识符，已拒绝执行")
            segment = sql[i:j]
            if mask_literals:
                out.append(quote + " " * (len(segment) - 2) + quote)
            else:
                out.append(segment)
            i = j
            continue
        if ch == "[":
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == "]":
                    if j + 1 < n and sql[j + 1] == "]":
                        j += 2
                        continue
                    j += 1
                    closed = True
                    break
                j += 1
            if not closed:
                raise UnsafeSQLError("SQL 包含未闭合的方括号标识符，已拒绝执行")
            segment = sql[i:j]
            if mask_literals:
                out.append("[" + " " * (len(segment) - 2) + "]")
            else:
                out.append(segment)
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _iter_depth0_tokens(sql: str) -> Iterator[tuple[str, int, int]]:
    """产出括号深度为 0 的标识符单词（跳过字面量与引号标识符）。sql 应为已去注释版本。"""
    depth = 0
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            i = j
            continue
        if ch == "[":
            j = i + 1
            while j < n:
                if sql[j] == "]":
                    if j + 1 < n and sql[j + 1] == "]":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            i = j
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        match = _WORD_RE.match(sql, i)
        if match:
            if depth == 0:
                yield match.group(0).upper(), match.start(), match.end()
            i = match.end()
            continue
        i += 1


def _clamp_max_rows(max_rows: Any) -> int:
    try:
        value = int(max_rows)
    except (TypeError, ValueError):
        value = DEFAULT_MAX_ROWS
    return max(1, min(value, HARD_MAX_ROWS))


def _inject_top_limit(comment_free_sql: str, max_rows: int) -> str:
    """在顶层 SELECT 上注入或收紧 TOP (max_rows)；同时移除 PERCENT / WITH TIES 以杜绝绕过。"""
    sql = comment_free_sql
    tokens = list(_iter_depth0_tokens(sql))
    select_pos: int | None = None
    for index, (word, _start, _end) in enumerate(tokens):
        if word == "SELECT":
            select_pos = index
            break
    if select_pos is None:
        raise UnsafeSQLError("未找到顶层 SELECT 语句，已拒绝执行")

    _word, _sel_start, sel_end = tokens[select_pos]
    insert_pos = sel_end
    next_index = select_pos + 1
    if next_index < len(tokens) and tokens[next_index][0] in ("DISTINCT", "ALL"):
        insert_pos = tokens[next_index][2]
        next_index += 1

    if next_index < len(tokens) and tokens[next_index][0] == "TOP":
        top_word, top_start, top_end = tokens[next_index]
        window = sql[top_end: top_end + 160]
        match = re.match(
            r"\s*(?:\(\s*(?P<paren>\d+)\s*\)\s*|(?P<plain>\d+)\s*)"
            r"(?P<percent>PERCENT\s+)?"
            r"(?P<ties>WITH\s+TIES\s+)?",
            window,
            flags=re.IGNORECASE,
        )
        if match and (match.group("paren") or match.group("plain")):
            number = int(match.group("paren") or match.group("plain"))
            clause_end = top_end + match.end()
            if match.group("percent") or number > max_rows or match.group("ties"):
                replacement = f"TOP ({max_rows}) "
                return sql[:top_start] + replacement + sql[clause_end:]
        # TOP 后是表达式 / 变量（如 TOP (@n)）时不做改写，由 fetchmany 物理截断兜底
        return sql

    return sql[:insert_pos] + f" TOP ({max_rows})" + sql[insert_pos:]


def validate_readonly_sql(sql: str, max_rows: int = DEFAULT_MAX_ROWS) -> str:
    """校验 SQL 为单条只读查询，并返回带 TOP 限制的可执行 SQL。

    Args:
        sql: 候选查询（通常来自 LLM 或调用方）。
        max_rows: 结果行上限，默认 200，硬上限 1000。

    Returns:
        去掉注释、已注入/收紧 ``TOP (N)`` 的安全 SQL。

    Raises:
        UnsafeSQLError: 为空、过长、多语句、非 SELECT/WITH 开头、含禁止关键字等。
    """
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeSQLError("SQL 不能为空")
    if "\x00" in sql:
        raise UnsafeSQLError("SQL 包含非法空字符")
    if len(sql) > MAX_SQL_LENGTH:
        raise UnsafeSQLError(f"SQL 过长（超过 {MAX_SQL_LENGTH} 字符），已拒绝执行")

    limit = _clamp_max_rows(max_rows)
    cleaned = sql.lstrip("\ufeff \t\r\n")

    # 1) 词法屏蔽：注释 + 字面量全部置空后再做关键字判断（避免字符串/注释绕过）
    masked = _scan_transform(cleaned, mask_literals=True)
    masked_core = masked.strip()
    if masked_core.endswith(";"):
        masked_core = masked_core[:-1].rstrip()
    if not masked_core:
        raise UnsafeSQLError("SQL 不能为空")
    if ";" in masked_core:
        raise UnsafeSQLError("仅允许执行单条 SELECT / WITH 语句，禁止多语句批处理")
    if not _STARTS_READ_RE.match(masked_core):
        raise UnsafeSQLError("仅允许以 SELECT 或 WITH 开头的只读查询")

    matched = _FORBIDDEN_RE.search(masked_core)
    if matched:
        raise UnsafeSQLError(f"检测到被禁止的 SQL 关键字：{matched.group(1).upper()}")
    proc_matched = _SYSTEM_PROC_RE.search(masked_core)
    if proc_matched:
        raise UnsafeSQLError(f"检测到被禁止的系统存储过程：{proc_matched.group(0)}")
    if not re.search(r"\bSELECT\b", masked_core, flags=re.IGNORECASE):
        raise UnsafeSQLError("查询中缺少 SELECT 子句")

    # 2) 在“仅去注释”的 SQL 上注入 / 收紧 TOP（位置与 masked 文本一致，长度相同）
    comment_free = _scan_transform(cleaned, mask_literals=False).strip()
    if comment_free.endswith(";"):
        comment_free = comment_free[:-1].rstrip()
    if len(comment_free) > MAX_SQL_LENGTH:
        raise UnsafeSQLError(f"SQL 过长（超过 {MAX_SQL_LENGTH} 字符），已拒绝执行")
    return _inject_top_limit(comment_free, limit)


# =============================================================================
# 引擎管理（延迟导入 SQLAlchemy，便于在无数据库依赖的环境运行纯校验测试）
# =============================================================================
_ENGINE_LOCK = threading.Lock()
_ENGINES: dict[Settings, Any] = {}


def _create_engine(settings: Settings) -> Any:
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    url = URL.create("mssql+pyodbc", query={"odbc_connect": settings.build_odbc_connect_string()})
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=max(1, settings.db_pool_size),
        max_overflow=max(0, settings.db_max_overflow),
        pool_recycle=1800,
        connect_args={
            "timeout": max(1, settings.db_timeout),
        },
    )


def get_engine(settings: Settings | None = None) -> Any:
    """返回当前配置对应的 SQLAlchemy Engine（按配置缓存，线程安全）。"""
    current = settings or get_settings()
    with _ENGINE_LOCK:
        engine = _ENGINES.get(current)
        if engine is None:
            engine = _create_engine(current)
            _ENGINES[current] = engine
        return engine


def dispose_engines() -> None:
    """释放所有缓存的连接池（测试 / 关闭服务时使用）。"""
    with _ENGINE_LOCK:
        for engine in _ENGINES.values():
            try:
                engine.dispose()
            except Exception:
                pass
        _ENGINES.clear()


def ping_database(settings: Settings | None = None, engine: Any | None = None) -> dict[str, Any]:
    """轻量连通性探测，不抛异常，返回结构化状态。"""
    current = settings or get_settings()
    started = time.perf_counter()
    try:
        eng = engine or get_engine(current)
        with eng.connect() as conn:
            row = conn.exec_driver_sql(
                "SELECT CAST(@@VERSION AS NVARCHAR(400)) AS server_version, DB_NAME() AS database_name"
            ).fetchone()
        version = str(row[0]).splitlines()[0] if row and row[0] is not None else ""
        return {
            "ok": True,
            "message": "connected",
            "server_version": version[:120],
            "database": str(row[1]) if row else current.db_name,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    except Exception as exc:  # noqa: BLE001 - 健康检查需要吞掉所有异常
        return {
            "ok": False,
            "message": _short_error(exc),
            "server_version": None,
            "database": current.db_name,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }


# 语义化别名
test_connection = ping_database


# =============================================================================
# 只读查询执行
# =============================================================================
def run_readonly_sql(
    sql: str,
    params: Sequence[Any] | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    engine: Any | None = None,
    settings: Settings | None = None,
) -> QueryResult:
    """校验并执行只读查询，返回 ``QueryResult``。

    - ``params`` 使用 pyodbc 的 ``?`` 占位符（例如 ``WHERE user_id = ?``）；
    - 结果行数受 ``TOP`` 注入 + ``fetchmany`` 双重限制，默认 200 行；
    - SQL 不安全时抛 ``UnsafeSQLError``；数据库异常原样抛出（由上层转换为 503）。
    """
    limit = _clamp_max_rows(max_rows)
    safe_sql = validate_readonly_sql(sql, max_rows=limit)
    started = time.perf_counter()
    eng = engine or get_engine(settings)
    with eng.connect() as conn:
        cursor_result = conn.exec_driver_sql(safe_sql, tuple(params) if params else None)
        columns = list(cursor_result.keys())
        fetched = cursor_result.fetchmany(limit + 1)
        truncated = len(fetched) > limit
        if truncated:
            fetched = fetched[:limit]
        rows = [
            {column: to_jsonable(value) for column, value in zip(columns, row)}
            for row in fetched
        ]
    return QueryResult(
        columns=columns,
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        sql=safe_sql,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
    )


# =============================================================================
# 写操作辅助（仅在 init_db / generate_data 内部使用，禁止暴露给 LLM）
# =============================================================================
def _split_batches(script_text: str) -> list[str]:
    """按 ``GO`` 行拆分 T-SQL 批处理（忽略大小写与行尾空白）。"""
    batches = re.split(r"(?im)^\s*GO\s*(?:--[^\n]*)?$", script_text)
    return [batch.strip() for batch in batches if batch and batch.strip()]


def execute_script(script_path: str | Path, settings: Settings | None = None, engine: Any | None = None) -> int:
    """执行 ``.sql`` 脚本文件（支持 ``GO`` 批处理分隔符）。返回执行的批次数。"""
    from sqlalchemy import text  # noqa: F401 - 确保 SQLAlchemy 可用

    path = Path(script_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    script_text = path.read_text(encoding="utf-8-sig")
    batches = _split_batches(script_text)
    eng = engine or get_engine(settings)
    # 同一连接内逐批执行，保证 SET ANSI_NULLS / QUOTED_IDENTIFIER 等会话选项
    # 对后续 ``CREATE OR ALTER VIEW`` 批次持续生效。
    with eng.connect() as conn:
        for batch in batches:
            with conn.begin():
                conn.exec_driver_sql(batch)
    return len(batches)


def run_write_sql(
    sql: str,
    params: Sequence[Any] | None = None,
    settings: Settings | None = None,
    engine: Any | None = None,
) -> int:
    """执行写语句（INSERT/UPDATE/DELETE/TRUNCATE 等）并提交，返回受影响行数。

    仅用于内部数据生成、初始化脚本；绝不能被 Text-to-SQL 或 API 用户输入触达。
    """
    eng = engine or get_engine(settings)
    with eng.begin() as conn:
        result = conn.exec_driver_sql(sql, tuple(params) if params else None)
        return int(result.rowcount or 0)


def object_exists(name: str, kind: str = "U", settings: Settings | None = None) -> bool:
    """判断数据库对象是否存在。kind: U=用户表, V=视图, P=存储过程。"""
    sql = "SELECT CASE WHEN OBJECT_ID(?, ?) IS NOT NULL THEN 1 ELSE 0 END AS exists_flag"
    result = run_readonly_sql(sql, params=(name, kind), max_rows=1, settings=settings)
    return bool(result.rows and result.rows[0].get("exists_flag"))


# =============================================================================
# 业务查询辅助（特征读取）
# =============================================================================
def fetch_user_features(user_id: int, settings: Settings | None = None) -> dict[str, Any] | None:
    """从 dbo.vw_user_rfm_features 读取单个用户的特征行；不存在返回 None。"""
    sql = f"SELECT TOP (1) * FROM {FEATURES_VIEW} WHERE user_id = ?"
    result = run_readonly_sql(sql, params=(int(user_id),), max_rows=1, settings=settings)
    return result.rows[0] if result.rows else None


def load_features_dataframe(limit: int | None = None, settings: Settings | None = None) -> Any:
    """加载特征视图为 pandas DataFrame（训练 / EDA 使用；内部可信查询）。"""
    import pandas as pd

    query = f"SELECT * FROM {FEATURES_VIEW}"
    if limit is not None:
        query = f"SELECT TOP ({int(limit)}) * FROM {FEATURES_VIEW} ORDER BY user_id"
    with get_engine(settings).connect() as conn:
        return pd.read_sql(query, conn)