-- =============================================================================
-- 00_create_database.sql
-- 作用：幂等创建空数据库 ChurnAnalytics（可在 SQL Server 实例级别执行一次）
-- 执行：sqlcmd -S localhost -U sa -P "<password>" -C -i sql\00_create_database.sql
--       （或直接在 SSMS 中执行本文件）
-- 注意：本脚本必须在 master 上下文执行；若要改库名，请同步修改 .env 中 DB_NAME
-- =============================================================================
IF DB_ID(N'ChurnAnalytics') IS NULL
BEGIN
    PRINT N'[00] 正在创建数据库 ChurnAnalytics ...';
    CREATE DATABASE ChurnAnalytics;
END
ELSE
BEGIN
    PRINT N'[00] 数据库 ChurnAnalytics 已存在，跳过创建。';
END;
GO