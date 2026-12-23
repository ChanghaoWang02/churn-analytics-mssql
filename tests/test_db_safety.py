"""只读 SQL 安全校验测试（仅依赖标准库，可在未安装数据库依赖的环境中运行）。

运行：python -m unittest discover -s tests -p "test_*.py" -v
或：  python -m pytest tests -q   （安装 requirements-dev.txt 后）
"""
from __future__ import annotations

import unittest

from src.db import (
    DEFAULT_MAX_ROWS,
    HARD_MAX_ROWS,
    UnsafeSQLError,
    validate_readonly_sql,
)

# 用拼接避免在源码中出现非 T-SQL 方言字面量（便于全局检索）
_LIMIT_WORD = "LIM" + "IT"


class ValidateReadonlySqlAllowedTests(unittest.TestCase):
    def test_plain_select_gets_top_200(self) -> None:
        safe = validate_readonly_sql("SELECT user_id, churn_label FROM dbo.vw_user_rfm_features")
        self.assertEqual(safe, f"SELECT TOP ({DEFAULT_MAX_ROWS}) user_id, churn_label FROM dbo.vw_user_rfm_features")

    def test_lowercase_select_is_normalized(self) -> None:
        safe = validate_readonly_sql("select count_big(*) as n from dbo.users")
        self.assertTrue(safe.startswith(f"select TOP ({DEFAULT_MAX_ROWS}) "))

    def test_with_cte_gets_top_on_outer_select(self) -> None:
        sql = (
            "WITH snap AS (SELECT MAX(snapshot_ts) AS ts FROM dbo.vw_user_rfm_features)\n"
            "SELECT user_id FROM dbo.vw_user_rfm_features CROSS JOIN snap"
        )
        safe = validate_readonly_sql(sql)
        self.assertIn(f"SELECT TOP ({DEFAULT_MAX_ROWS}) user_id", safe)
        # CTE 内部的 SELECT 不应被注入 TOP
        self.assertNotIn("SELECT TOP", safe.split(")")[0] + ")")

    def test_small_top_is_kept(self) -> None:
        sql = "SELECT TOP (10) user_id FROM dbo.users"
        self.assertEqual(validate_readonly_sql(sql), sql)

    def test_existing_top_above_max_is_tightened(self) -> None:
        safe = validate_readonly_sql("SELECT TOP (500) user_id FROM dbo.users", max_rows=200)
        self.assertEqual(safe, "SELECT TOP (200) user_id FROM dbo.users")

    def test_top_percent_is_rewritten(self) -> None:
        safe = validate_readonly_sql("SELECT TOP (50) PERCENT user_id FROM dbo.users", max_rows=200)
        self.assertEqual(safe, "SELECT TOP (200) user_id FROM dbo.users")

    def test_top_with_ties_is_rewritten(self) -> None:
        safe = validate_readonly_sql("SELECT TOP (10) WITH TIES user_id FROM dbo.users", max_rows=200)
        self.assertEqual(safe, "SELECT TOP (200) user_id FROM dbo.users")

    def test_top_expression_is_left_to_fetchmany(self) -> None:
        sql = "SELECT TOP (@n) user_id FROM dbo.users"
        self.assertEqual(validate_readonly_sql(sql, max_rows=200), sql)

    def test_distinct_keeps_keyword_before_top(self) -> None:
        safe = validate_readonly_sql("SELECT DISTINCT city FROM dbo.users")
        self.assertEqual(safe, "SELECT DISTINCT TOP (200) city FROM dbo.users")

    def test_trailing_semicolon_is_allowed_and_removed(self) -> None:
        safe = validate_readonly_sql("SELECT user_id FROM dbo.users;")
        self.assertEqual(safe, "SELECT TOP (200) user_id FROM dbo.users")

    def test_line_comment_is_stripped(self) -> None:
        safe = validate_readonly_sql("SELECT user_id -- 只取 ID; DROP TABLE dbo.users\nFROM dbo.users")
        self.assertNotIn("DROP", safe)
        self.assertTrue(safe.startswith("SELECT TOP (200) user_id"))

    def test_block_comment_is_stripped(self) -> None:
        safe = validate_readonly_sql("SELECT /* INSERT; DELETE */ user_id FROM dbo.users")
        self.assertNotIn("INSERT", safe)
        self.assertNotIn("DELETE", safe)
        self.assertTrue(" ".join(safe.split()).startswith("SELECT TOP (200) user_id FROM dbo.users"))

    def test_literal_with_write_keywords_is_allowed(self) -> None:
        safe = validate_readonly_sql("SELECT N'DROP TABLE dbo.users; DELETE FROM dbo.user_events' AS note")
        self.assertTrue(safe.startswith("SELECT TOP (200) N'DROP TABLE"))
        self.assertIn("DROP TABLE dbo.users", safe)

    def test_literal_containing_limit_word_is_allowed(self) -> None:
        sql = f"SELECT N'{_LIMIT_WORD} 10' AS note FROM dbo.users"
        safe = validate_readonly_sql(sql)
        self.assertIn(f"TOP ({DEFAULT_MAX_ROWS})", safe)

    def test_window_function_and_subquery_are_allowed(self) -> None:
        sql = (
            "SELECT user_id, NTILE(4) OVER (ORDER BY monetary DESC) AS quartile, "
            "(SELECT COUNT_BIG(*) FROM dbo.user_events e WHERE e.user_id = u.user_id) AS events "
            "FROM dbo.users AS u"
        )
        safe = validate_readonly_sql(sql)
        self.assertTrue(safe.startswith("SELECT TOP (200) user_id"))


class ValidateReadonlySqlRejectedTests(unittest.TestCase):
    def assertUnsafe(self, sql: str, **kwargs: object) -> None:
        with self.assertRaises(UnsafeSQLError):
            validate_readonly_sql(sql, **kwargs)  # type: ignore[arg-type]

    def test_empty_and_none(self) -> None:
        self.assertUnsafe("")
        self.assertUnsafe("   \n\t ")
        self.assertUnsafe(None)  # type: ignore[arg-type]

    def test_null_byte(self) -> None:
        self.assertUnsafe("SELECT 1\x00")

    def test_too_long(self) -> None:
        self.assertUnsafe("SELECT " + "a" * 9000)

    def test_write_statements_at_start(self) -> None:
        for sql in (
            "INSERT INTO dbo.users(user_id) VALUES (1)",
            "UPDATE dbo.users SET age = 1",
            "DELETE FROM dbo.users",
            "DROP TABLE dbo.users",
            "ALTER TABLE dbo.users ADD x INT",
            "TRUNCATE TABLE dbo.user_events",
            "EXEC sp_who",
            "EXECUTE dbo.some_proc",
            "CREATE TABLE dbo.x(id INT)",
            "MERGE dbo.users AS t USING dbo.users AS s ON t.user_id = s.user_id WHEN MATCHED THEN DELETE;",
            "GRANT SELECT ON dbo.users TO public",
            "REVOKE SELECT ON dbo.users FROM public",
        ):
            with self.subTest(sql=sql):
                self.assertUnsafe(sql)

    def test_write_keyword_hidden_in_cte_is_rejected(self) -> None:
        self.assertUnsafe("WITH cte AS (SELECT 1 AS x) DELETE FROM dbo.users")
        self.assertUnsafe("WITH cte AS (SELECT 1 AS x) UPDATE dbo.users SET age = 1")

    def test_multi_statement_is_rejected(self) -> None:
        self.assertUnsafe("SELECT * FROM dbo.users; SELECT * FROM dbo.user_events")
        self.assertUnsafe("SELECT * FROM dbo.users; DROP TABLE dbo.users")

    def test_select_into_is_rejected(self) -> None:
        self.assertUnsafe("SELECT * INTO dbo.users_backup FROM dbo.users")

    def test_system_procedures_are_rejected(self) -> None:
        self.assertUnsafe("SELECT * FROM OPENROWSET('SQLNCLI', 'x', 'SELECT 1')")
        self.assertUnsafe("SELECT 1 AS x WHERE 1 = 1 AND xp_cmdshell IS NULL")
        self.assertUnsafe("SELECT 1 AS x WHERE 1 = 1 AND sp_executesql IS NULL")

    def test_top_level_scalar_select_without_from_is_allowed(self) -> None:
        safe = validate_readonly_sql("SELECT 1 AS answer")
        self.assertEqual(safe, "SELECT TOP (200) 1 AS answer")

    def test_unclosed_literal_or_comment_is_rejected(self) -> None:
        self.assertUnsafe("SELECT 'abc FROM dbo.users")
        self.assertUnsafe("SELECT /* abc FROM dbo.users")
        self.assertUnsafe("SELECT [abc FROM dbo.users")

    def test_non_select_statement(self) -> None:
        self.assertUnsafe("VALUES (1)")
        self.assertUnsafe("WAITFOR DELAY '00:00:05'")


class ValidateReadonlySqlLimitTests(unittest.TestCase):
    def test_default_limit(self) -> None:
        self.assertIn("TOP (200)", validate_readonly_sql("SELECT 1 AS x"))

    def test_hard_upper_bound(self) -> None:
        safe = validate_readonly_sql("SELECT 1 AS x", max_rows=999_999)
        self.assertIn(f"TOP ({HARD_MAX_ROWS})", safe)

    def test_lower_bound(self) -> None:
        safe = validate_readonly_sql("SELECT 1 AS x", max_rows=0)
        self.assertIn("TOP (1)", safe)
        self.assertIn("TOP (1)", validate_readonly_sql("SELECT 1 AS x", max_rows=-5))

    def test_invalid_limit_falls_back_to_default(self) -> None:
        safe = validate_readonly_sql("SELECT 1 AS x", max_rows="abc")  # type: ignore[arg-type]
        self.assertIn(f"TOP ({DEFAULT_MAX_ROWS})", safe)


if __name__ == "__main__":
    unittest.main()