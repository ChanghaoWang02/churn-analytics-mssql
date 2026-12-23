"""Schema 契约 / T-SQL 方言 / Mock 问数规则测试（不依赖数据库与第三方数据分析库）。"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from src import text_to_sql as tts
from src.config import PROJECT_ROOT, Settings
from src.db import validate_readonly_sql
from src.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    NON_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    VIEW_COLUMN_META,
    VIEW_COLUMN_TYPES,
    VIEW_COLUMNS,
)

# 拼接构造，避免在仓库源码中出现非 T-SQL 方言字面量
_FOREIGN_TOKENS: tuple[str, ...] = (
    "LIM" + "IT",
    "IL" + "IKE",
    "NO" + "W()",
    "DATE_" + "FORMAT(",
    "CUR" + "DATE()",
    "IF" + "NULL(",
)

SQL_DIR = PROJECT_ROOT / "sql"


class SchemaContractTests(unittest.TestCase):
    def test_feature_counts(self) -> None:
        self.assertEqual(len(NUMERIC_FEATURES), 39)
        self.assertEqual(len(CATEGORICAL_FEATURES), 5)
        self.assertEqual(len(FEATURE_COLUMNS), 44)
        self.assertEqual(len(VIEW_COLUMNS), 50)
        self.assertEqual(len(set(FEATURE_COLUMNS)), len(FEATURE_COLUMNS))
        self.assertEqual(len(set(VIEW_COLUMNS)), len(VIEW_COLUMNS))

    def test_features_do_not_leak_target_or_ids(self) -> None:
        forbidden = set(NON_FEATURE_COLUMNS) | set(LEAKAGE_COLUMNS) | {"user_id", TARGET_COLUMN, "churn_date"}
        self.assertEqual(set(FEATURE_COLUMNS) & forbidden, set())

    def test_view_meta_alignment(self) -> None:
        self.assertEqual([name for name, _t, _d in VIEW_COLUMN_META], VIEW_COLUMNS)
        self.assertEqual(set(VIEW_COLUMN_TYPES), set(VIEW_COLUMNS))
        for name, dtype, description in VIEW_COLUMN_META:
            with self.subTest(column=name):
                self.assertEqual(dtype, VIEW_COLUMN_TYPES[name])
                self.assertTrue(dtype.strip())
                self.assertTrue(description.strip())
                self.assertNotEqual(description, name)

    def test_all_features_exist_in_view(self) -> None:
        self.assertTrue(set(FEATURE_COLUMNS).issubset(set(VIEW_COLUMNS)))

    def test_view_sql_defines_every_declared_column(self) -> None:
        script = (SQL_DIR / "02_feature_views.sql").read_text(encoding="utf-8-sig")
        for column in VIEW_COLUMNS:
            with self.subTest(column=column):
                self.assertRegex(script, rf"\b{re.escape(column)}\b")
        self.assertIn("CREATE OR ALTER VIEW dbo.vw_user_rfm_features", script)

    def test_schema_sql_declares_tables_and_indexes(self) -> None:
        script = (SQL_DIR / "01_schema_and_indexes.sql").read_text(encoding="utf-8-sig")
        self.assertIn("CREATE TABLE dbo.users", script)
        self.assertIn("CREATE TABLE dbo.user_events", script)
        self.assertIn("IX_user_events_user_time", script)
        self.assertRegex(script, r"DATETIME2\(0\)")
        self.assertNotRegex(script, r"(?i)\bDATETIME\b(?!2)")

    def test_sql_scripts_use_tsql_dialect_only(self) -> None:
        for path in sorted(SQL_DIR.glob("*.sql")):
            text = path.read_text(encoding="utf-8-sig")
            for token in _FOREIGN_TOKENS:
                with self.subTest(file=path.name, token=token):
                    self.assertNotIn(token, text.upper())

    def test_prompt_uses_tsql_dialect_only(self) -> None:
        prompt = tts.build_sql_system_prompt()
        upper = prompt.upper()
        for token in _FOREIGN_TOKENS:
            with self.subTest(token=token):
                self.assertNotIn(token, upper)
        self.assertIn("TOP (", prompt)
        self.assertIn("dbo.vw_user_rfm_features", prompt)
        self.assertIn("DATEADD", prompt)

    def test_odbc_connection_string(self) -> None:
        settings = Settings(db_server="db.example.com", db_name="Shop", db_password="pa}ss;word")
        conn = settings.build_odbc_connect_string()
        self.assertIn("DRIVER={ODBC Driver 18 for SQL Server}", conn)
        self.assertIn("SERVER={db.example.com}", conn)
        self.assertIn("DATABASE={Shop}", conn)
        self.assertIn("Encrypt=yes", conn)
        self.assertIn("TrustServerCertificate=yes", conn)
        self.assertIn("PWD={pa}}ss;word}", conn)
        self.assertNotIn("pa}ss", conn)

    def test_safe_summary_hides_secrets(self) -> None:
        settings = Settings(api_key="secret-api-key", llm_api_key="sk-secret", db_password="db-secret")
        summary = settings.safe_summary()
        dumped = repr(summary)
        for secret in ("secret-api-key", "sk-secret", "db-secret"):
            self.assertNotIn(secret, dumped)
        self.assertTrue(summary["auth_enabled"])
        self.assertTrue(summary["llm_enabled"])


class MockSqlTests(unittest.TestCase):
    SAMPLES: tuple[tuple[str, str], ...] = (
        ("最近30天成交额趋势如何？", "recent_gmv_trend"),
        ("最可能流失的高风险用户名单", "high_risk_users"),
        ("各RFM客群的流失率对比", "rfm_segment"),
        ("用户行为事件类型分布", "event_type"),
        ("各获客渠道的流失率对比", "channel_churn"),
        ("各会员等级的流失率", "membership_churn"),
        ("各城市用户流失率排行", "city_churn"),
        ("看一下平台整体的流失率概览", "overall_churn"),
    )

    def test_every_intent_is_reachable(self) -> None:
        seen: set[str] = set()
        for question, expected in self.SAMPLES:
            with self.subTest(question=question):
                sql, intent = tts.mock_sql(question)
                self.assertEqual(intent, expected)
                seen.add(intent)
        self.assertEqual(seen, {intent for intent, _label, _kw in tts.MOCK_INTENTS})

    def test_mock_sql_passes_lint_and_safety_validation(self) -> None:
        for question, _expected in self.SAMPLES:
            with self.subTest(question=question):
                sql, _intent = tts.mock_sql(question)
                tts.lint_tsql_dialect(sql)
                safe = validate_readonly_sql(sql, max_rows=tts.DEFAULT_QUERY_MAX_ROWS)
                self.assertIn("TOP (", safe.upper())
                self.assertTrue("dbo.vw_user_rfm_features" in sql or "dbo.user_events" in sql)

    def test_mock_sql_contains_no_write_keywords(self) -> None:
        for question, _expected in self.SAMPLES:
            sql, _intent = tts.mock_sql(question)
            upper = sql.upper()
            for keyword in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "EXEC", "MERGE"):
                with self.subTest(question=question, keyword=keyword):
                    self.assertNotRegex(upper, rf"\b{keyword}\b")

    def test_top_n_extraction_for_risk_list(self) -> None:
        sql, _intent = tts.mock_sql("前5名最可能流失的高风险用户")
        self.assertIn("SELECT TOP (5) user_id", sql)
        sql_default, _intent = tts.mock_sql("高流失风险用户名单")
        self.assertIn("SELECT TOP (20) user_id", sql_default)

    def test_unknown_question_falls_back_to_overall(self) -> None:
        sql, intent = tts.mock_sql("今天天气怎么样")
        self.assertEqual(intent, "overall_churn")
        self.assertIn("total_users", sql)

    def test_intent_label(self) -> None:
        self.assertEqual(tts.mock_intent_label("channel_churn"), "各获客渠道流失率")
        self.assertEqual(tts.mock_intent_label(None), "自定义查询")


if __name__ == "__main__":
    unittest.main()