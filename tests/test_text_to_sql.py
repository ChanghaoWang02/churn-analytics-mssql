"""Text-to-SQL 解析 / 方言 lint / 摘要 / 统一入口测试（Mock 执行层，不连接数据库）。"""
from __future__ import annotations

import unittest
from unittest import mock

from src import text_to_sql as tts
from src.config import Settings
from src.db import QueryResult, UnsafeSQLError


def _fake_result(sql: str) -> QueryResult:
    return QueryResult(
        columns=["acquisition_channel", "users", "churn_rate"],
        rows=[
            {"acquisition_channel": "自然搜索", "users": 800, "churn_rate": 0.185},
            {"acquisition_channel": "线下地推", "users": 300, "churn_rate": 0.4123},
        ],
        row_count=2,
        truncated=False,
        sql=sql,
        elapsed_ms=1.2,
    )


class ExtractSqlTests(unittest.TestCase):
    def test_code_fence(self) -> None:
        text = "```sql\nSELECT TOP (10) city, COUNT_BIG(*) AS users FROM dbo.users GROUP BY city\n```"
        sql = tts.extract_sql(text)
        self.assertTrue(sql.startswith("SELECT TOP (10) city"))
        self.assertFalse(sql.endswith("```"))

    def test_prose_around_fence(self) -> None:
        text = "好的，以下是查询：\n```tsql\nSELECT 1 AS x;\n```\n以上。"
        self.assertEqual(tts.extract_sql(text), "SELECT 1 AS x;")

    def test_raw_select_without_fence(self) -> None:
        self.assertEqual(tts.extract_sql("SELECT 1 AS x"), "SELECT 1 AS x")

    def test_preamble_before_with(self) -> None:
        text = "查询如下：\nWITH c AS (SELECT 1 AS x) SELECT * FROM c"
        self.assertTrue(tts.extract_sql(text).startswith("WITH c AS"))

    def test_truncates_after_first_statement(self) -> None:
        text = "```sql\nSELECT 1 AS a;\nDROP TABLE dbo.users;\n```"
        extracted = tts.extract_sql(text)
        self.assertEqual(extracted, "SELECT 1 AS a;")
        self.assertNotIn("DROP", extracted)

    def test_empty_or_invalid_output(self) -> None:
        for text in ("", "   ", "```sql\n\n```", "我不确定你想查什么"):
            with self.subTest(text=text):
                with self.assertRaises(tts.LLMError):
                    tts.extract_sql(text)


class LintDialectTests(unittest.TestCase):
    def test_valid_tsql_passes(self) -> None:
        sql = (
            "SELECT TOP (10) city, COUNT_BIG(*) AS users, "
            "DATEADD(DAY, -30, SYSUTCDATETIME()) AS start_at "
            "FROM dbo.vw_user_rfm_features WHERE membership_tier LIKE N'金卡%' "
            "GROUP BY city ORDER BY users DESC"
        )
        tts.lint_tsql_dialect(sql)

    def test_foreign_dialect_tokens_are_rejected(self) -> None:
        cases = (
            "SELECT TOP 10 * FROM t " + "LIM" + "IT 10",
            "SELECT * FROM t WHERE city " + "IL" + "IKE N'%北京%'",
            "SELECT " + "NO" + "W() AS ts",
            "SELECT " + "IF" + "NULL(a, 0) FROM t",
            "SELECT " + "DATE_" + "FORMAT(ts, '%Y') FROM t",
            "SELECT " + "CUR" + "DATE()",
        )
        for sql in cases:
            with self.subTest(sql=sql):
                with self.assertRaises(tts.TextToSQLError):
                    tts.lint_tsql_dialect(sql)

    def test_system_schema_is_rejected(self) -> None:
        for sql in ("SELECT * FROM sys.tables", "SELECT * FROM INFORMATION_SCHEMA.TABLES"):
            with self.subTest(sql=sql):
                with self.assertRaises(UnsafeSQLError):
                    tts.lint_tsql_dialect(sql)

    def test_literals_and_aliases_are_not_false_positives(self) -> None:
        sql = "SELECT TOP (5) N'" + "LIM" + "IT 1' AS note, 1 AS [limit] FROM dbo.users"
        tts.lint_tsql_dialect(sql)


class SummaryTests(unittest.TestCase):
    def test_metric_formatting(self) -> None:
        self.assertEqual(tts._format_metric("churn_rate", 0.1234), "12.34%")
        self.assertEqual(tts._format_metric("mobile_share", 0.5), "50.00%")
        self.assertEqual(tts._format_metric("monetary", 1234.5), "1,234.50")
        self.assertEqual(tts._format_metric("gmv", 88), "88.00")
        self.assertEqual(tts._format_metric("users", 1200), "1,200")
        self.assertEqual(tts._format_metric("user_id", 12), "12")
        self.assertEqual(tts._format_metric("users", None), "N/A")

    def test_column_label(self) -> None:
        self.assertEqual(tts._column_label("churn_rate"), "流失率")
        self.assertEqual(tts._column_label("unknown_col_xyz"), "unknown_col_xyz")

    def test_grouped_summary_mentions_extremes(self) -> None:
        text = tts.build_rule_based_summary(_fake_result("SELECT 1"))
        self.assertIn("共返回 2 行", text)
        self.assertIn("线下地推", text)
        self.assertIn("41.23%", text)
        self.assertIn("18.50%", text)
        self.assertIn("最高", text)

    def test_empty_result_summary(self) -> None:
        result = {"columns": ["users"], "rows": [], "row_count": 0, "truncated": False}
        text = tts.build_rule_based_summary(result)
        self.assertIn("未查询到", text)

    def test_truncated_hint(self) -> None:
        result = {"columns": ["users"], "rows": [{"users": 5000}], "row_count": 200, "truncated": True}
        text = tts.build_rule_based_summary(result)
        self.assertIn("TOP 200", text)
        self.assertIn("5,000", text)

    def test_single_metric_row(self) -> None:
        result = {
            "columns": ["total_users", "churned_users", "churn_rate"],
            "rows": [{"total_users": 5000, "churned_users": 1100, "churn_rate": 0.22}],
            "row_count": 1,
            "truncated": False,
        }
        text = tts.build_rule_based_summary(result)
        self.assertIn("5,000", text)
        self.assertIn("22.00%", text)

    def test_risk_list_note(self) -> None:
        result = {
            "columns": ["user_id", "membership_tier", "recency_days", "churn_label"],
            "rows": [{"user_id": 7, "membership_tier": "金卡会员", "recency_days": 90, "churn_label": 1}],
            "row_count": 1,
            "truncated": False,
        }
        text = tts.build_rule_based_summary(result, intent="高流失风险用户名单")
        self.assertIn("高流失风险用户名单", text)
        self.assertIn("RFM 行为规则", text)

    def test_summary_length_is_bounded(self) -> None:
        rows = [{"city": f"城市{i}", "users": i + 1, "churn_rate": (i % 10) / 10} for i in range(200)]
        result = {"columns": ["city", "users", "churn_rate"], "rows": rows, "row_count": 200, "truncated": False}
        text = tts.build_rule_based_summary(result)
        self.assertLessEqual(len(text), 1200)

    def test_summary_messages_include_question_and_rows(self) -> None:
        messages = tts.build_summary_messages("各渠道流失率", _fake_result("SELECT 1"))
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("各渠道流失率", messages[1]["content"])
        self.assertIn("线下地推", messages[1]["content"])
        self.assertIn("churn_rate", messages[1]["content"])


class AskQuestionTests(unittest.TestCase):
    def test_question_normalization(self) -> None:
        self.assertEqual(tts._normalize_question("  各渠道\n 流失率  "), "各渠道 流失率")
        with self.assertRaises(tts.TextToSQLError):
            tts._normalize_question("   ")
        with self.assertRaises(tts.TextToSQLError):
            tts._normalize_question("字" * (tts.MAX_QUESTION_LENGTH + 1))
        with self.assertRaises(tts.TextToSQLError):
            tts._normalize_question(None)  # type: ignore[arg-type]

    def test_mock_pipeline_with_patched_database(self) -> None:
        with mock.patch.object(tts, "run_readonly_sql", side_effect=lambda sql, **kw: _fake_result(sql)) as patched:
            payload = tts.ask_question("各获客渠道的流失率对比", settings=Settings())
        self.assertEqual(payload["mode"], "mock")
        self.assertEqual(payload["intent"], "channel_churn")
        self.assertEqual(payload["summary_mode"], "rule")
        self.assertEqual(payload["row_count"], 2)
        self.assertIn("TOP (200)", payload["sql"])
        self.assertIn("41.23%", payload["summary"])
        self.assertIsNone(payload["llm_sql_generation_ms"])
        self.assertGreaterEqual(payload["elapsed_ms"], 0)
        patched.assert_called_once()
        self.assertEqual(patched.call_args.kwargs["max_rows"], tts.DEFAULT_QUERY_MAX_ROWS)

    def test_llm_mode_success_and_llm_summary(self) -> None:
        llm_settings = Settings(llm_api_key="test-key", llm_base_url="http://localhost:9/v1", llm_model="test-model")
        with (
            mock.patch.object(tts, "generate_sql_with_llm", return_value="SELECT user_id FROM dbo.users") as gen,
            mock.patch.object(tts, "summarize_with_llm", return_value="这是 LLM 生成的分析总结。") as summ,
            mock.patch.object(tts, "run_readonly_sql", side_effect=lambda sql, **kw: _fake_result(sql)),
        ):
            payload = tts.ask_question("各渠道流失率", settings=llm_settings)
        self.assertEqual(payload["mode"], "llm")
        self.assertEqual(payload["summary_mode"], "llm")
        self.assertEqual(payload["summary"], "这是 LLM 生成的分析总结。")
        self.assertIsNone(payload["intent"])
        self.assertEqual(payload["llm_model"], "test-model")
        self.assertIsNotNone(payload["llm_sql_generation_ms"])
        gen.assert_called_once()
        summ.assert_called_once()

    def test_llm_summary_failure_falls_back_to_rule_summary(self) -> None:
        llm_settings = Settings(llm_api_key="test-key", llm_base_url="http://localhost:9/v1", llm_model="test-model")
        with (
            mock.patch.object(tts, "generate_sql_with_llm", return_value="SELECT user_id FROM dbo.users"),
            mock.patch.object(tts, "summarize_with_llm", side_effect=tts.LLMError("summary down")),
            mock.patch.object(tts, "run_readonly_sql", side_effect=lambda sql, **kw: _fake_result(sql)),
        ):
            payload = tts.ask_question("各渠道流失率", settings=llm_settings)
        self.assertEqual(payload["mode"], "llm")
        self.assertEqual(payload["summary_mode"], "rule_fallback")
        self.assertIn("41.23%", payload["summary"])

    def test_llm_sql_generation_failure_propagates(self) -> None:
        llm_settings = Settings(llm_api_key="test-key", llm_base_url="http://localhost:9/v1", llm_model="test-model")
        with (
            mock.patch.object(tts, "generate_sql_with_llm", side_effect=tts.LLMError("api down")),
            mock.patch.object(tts, "run_readonly_sql") as run,
        ):
            with self.assertRaises(tts.LLMError):
                tts.ask_question("各渠道流失率", settings=llm_settings)
        run.assert_not_called()

    def test_llm_unsafe_sql_is_blocked_before_execution(self) -> None:
        llm_settings = Settings(llm_api_key="test-key", llm_base_url="http://localhost:9/v1", llm_model="test-model")
        with (
            mock.patch.object(tts, "generate_sql_with_llm", return_value="DELETE FROM dbo.users"),
            mock.patch.object(tts, "run_readonly_sql") as run,
        ):
            with self.assertRaises(UnsafeSQLError):
                tts.ask_question("清空用户表", settings=llm_settings)
        run.assert_not_called()

    def test_llm_foreign_dialect_is_blocked(self) -> None:
        llm_settings = Settings(llm_api_key="test-key", llm_base_url="http://localhost:9/v1", llm_model="test-model")
        with (
            mock.patch.object(tts, "generate_sql_with_llm", return_value="SELECT TOP 5 * FROM dbo.users " + "LIM" + "IT 5"),
            mock.patch.object(tts, "run_readonly_sql") as run,
        ):
            with self.assertRaises(tts.TextToSQLError):
                tts.ask_question("列出用户", settings=llm_settings)
        run.assert_not_called()

    def test_text_to_sql_alias(self) -> None:
        self.assertIs(tts.text_to_sql, tts.ask_question)


if __name__ == "__main__":
    unittest.main()