"""初始化 SQL Server 数据库、表、索引与特征视图。

执行顺序：
1. 连接 ``master``，若 ``DB_NAME`` 指定的数据库不存在则幂等创建（需要 CREATE DATABASE 权限）；
2. 在目标数据库执行 ``sql/01_schema_and_indexes.sql``（表 + 覆盖索引）；
3. 执行 ``sql/02_feature_views.sql``（CTE + NTILE 特征视图）；
4. 校验表 / 视图存在性并输出结果。

用法：
    python -m src.init_db
    python -m src.init_db --skip-create-database   # 库已由 DBA 创建，仅建表与视图
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, Settings, get_settings
from .db import (
    _short_error,
    dispose_engines,
    execute_script,
    get_engine,
    object_exists,
    run_readonly_sql,
)
from .schema import EVENTS_TABLE, FEATURES_VIEW, USERS_TABLE

SCHEMA_SCRIPT = Path("sql") / "01_schema_and_indexes.sql"
VIEW_SCRIPT = Path("sql") / "02_feature_views.sql"
DATABASE_SCRIPT = Path("sql") / "00_create_database.sql"


class DatabaseInitError(RuntimeError):
    """数据库初始化失败（带可操作的排查提示）。"""


def _ensure_database(settings: Settings, create_database: bool = True) -> dict[str, Any]:
    """确保目标数据库存在；返回创建状态摘要。"""
    if not settings.db_name.strip():
        raise DatabaseInitError("DB_NAME 不能为空，请在 .env 中配置目标数据库名称")

    started = time.perf_counter()
    master_settings = replace(settings, db_name="master")
    master_engine = get_engine(master_settings)
    created = False
    try:
        with master_engine.connect() as raw_conn:
            conn = raw_conn.execution_options(isolation_level="AUTOCOMMIT")
            exists_id = conn.exec_driver_sql(
                "SELECT DB_ID(?)", (settings.db_name,)
            ).scalar_one_or_none()

            if exists_id is None:
                if not create_database:
                    raise DatabaseInitError(
                        f"数据库 {settings.db_name!r} 不存在，且已指定 --skip-create-database。"
                        " 请先创建空库，或去掉该参数重新运行。"
                    )
                # 用参数绑定库名，再交给 QUOTENAME 转义，避免拼接注入。
                conn.exec_driver_sql(
                    "DECLARE @db sysname = ?; "
                    "DECLARE @sql nvarchar(max) = N'CREATE DATABASE ' + QUOTENAME(@db); "
                    "EXEC(@sql);",
                    (settings.db_name,),
                )
                created = True
    except DatabaseInitError:
        raise
    except Exception as exc:
        hint = (
            "无法连接 SQL Server 或创建数据库。请检查："
            "① SQL Server 服务与 TCP 1433 是否可用；"
            "② ODBC Driver 18 for SQL Server 是否已安装；"
            "③ .env 中 DB_SERVER / DB_USER / DB_PASSWORD / DB_ENCRYPT 是否正确；"
            f"④ 当前账号是否具备 CREATE DATABASE 权限。原始错误：{_short_error(exc)}"
        )
        raise DatabaseInitError(hint) from exc
    finally:
        master_engine.dispose()

    return {
        "database": settings.db_name,
        "created": created,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _verify_objects(settings: Settings) -> dict[str, Any]:
    """校验核心表、视图是否存在，并读取基础行数。"""
    expected = {
        "table:dbo.users": object_exists(USERS_TABLE, "U", settings),
        "table:dbo.user_events": object_exists(EVENTS_TABLE, "U", settings),
        "view:dbo.vw_user_rfm_features": object_exists(FEATURES_VIEW, "V", settings),
    }
    missing = [name for name, ok in expected.items() if not ok]
    if missing:
        raise DatabaseInitError("初始化后仍缺少数据库对象：" + ", ".join(missing))

    users = int(
        run_readonly_sql(
            "SELECT COUNT_BIG(*) AS n FROM dbo.users", max_rows=1, settings=settings
        ).rows[0]["n"]
    )
    events = int(
        run_readonly_sql(
            "SELECT COUNT_BIG(*) AS n FROM dbo.user_events", max_rows=1, settings=settings
        ).rows[0]["n"]
    )
    view_rows = int(
        run_readonly_sql(
            "SELECT COUNT_BIG(*) AS n FROM dbo.vw_user_rfm_features",
            max_rows=1,
            settings=settings,
        ).rows[0]["n"]
    )
    return {
        "objects": expected,
        "users_rows": users,
        "events_rows": events,
        "view_rows": view_rows,
    }


def initialize_database(
    settings: Settings | None = None,
    *,
    create_database: bool = True,
) -> dict[str, Any]:
    """执行数据库初始化全流程，并返回结构化摘要。"""
    current = settings or get_settings()
    started = time.perf_counter()

    print(f"[init] 目标实例：{current.db_server} / 数据库：{current.db_name}")
    print(f"[init] ODBC Driver：{current.db_driver}")
    db_state = _ensure_database(current, create_database=create_database)
    if db_state["created"]:
        print(f"[init] 已创建数据库 {current.db_name}。")
    else:
        print(f"[init] 数据库 {current.db_name} 已存在，继续创建对象。")

    schema_count = execute_script(PROJECT_ROOT / SCHEMA_SCRIPT, settings=current)
    print(f"[init] 已执行 {SCHEMA_SCRIPT.as_posix()}（{schema_count} 个批处理）。")
    view_count = execute_script(PROJECT_ROOT / VIEW_SCRIPT, settings=current)
    print(f"[init] 已执行 {VIEW_SCRIPT.as_posix()}（{view_count} 个批处理）。")

    verification = _verify_objects(current)
    elapsed = round(time.perf_counter() - started, 2)
    print("[init] 对象校验通过：")
    for name, ok in verification["objects"].items():
        print(f"  - {name:<32} {'OK' if ok else 'MISSING'}")
    print(
        "  - 当前数据量："
        f"users={verification['users_rows']:,}, "
        f"user_events={verification['events_rows']:,}, "
        f"view={verification['view_rows']:,}"
    )
    print(f"[init] 初始化完成，耗时 {elapsed:.2f}s。下一步：python -m src.generate_data --truncate")
    return {
        "ok": True,
        "database": db_state,
        "scripts": {
            str(SCHEMA_SCRIPT): schema_count,
            str(VIEW_SCRIPT): view_count,
        },
        "verification": verification,
        "elapsed_seconds": elapsed,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="幂等初始化 SQL Server 数据库、表、覆盖索引与 RFM 特征视图"
    )
    parser.add_argument(
        "--skip-create-database",
        action="store_true",
        help="跳过 CREATE DATABASE（目标库需已由 DBA 创建）",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        initialize_database(create_database=not args.skip_create_database)
    except Exception as exc:  # CLI 统一输出可操作的错误提示
        print(f"[init] 初始化失败：{_short_error(exc, limit=1200)}")
        print(
            "[init] 排查建议：确认 SQL Server 可连接、已安装 ODBC Driver 18、"
            "账号有建库权限；也可先由高权限账号执行 sql/00_create_database.sql，"
            "再运行 python -m src.init_db --skip-create-database。"
        )
        raise SystemExit(1) from exc
    finally:
        dispose_engines()


if __name__ == "__main__":
    main()
