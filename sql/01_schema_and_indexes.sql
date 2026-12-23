-- =============================================================================
-- 01_schema_and_indexes.sql
-- 作用：创建核心业务表 dbo.users、dbo.user_events 以及覆盖索引（幂等、可重复执行）
-- 方言：Microsoft SQL Server / T-SQL（统一使用 TOP、DATEADD、DATEDIFF、DATETIME2 等语法）
-- 执行：python -m src.init_db   （或 sqlcmd -S localhost -d ChurnAnalytics -C -i sql\01_schema_and_indexes.sql）
-- =============================================================================
SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

-- -----------------------------------------------------------------------------
-- 1. 用户维表：dbo.users（一个用户一行，包含流失标签；仅用于训练与评估）
-- -----------------------------------------------------------------------------
IF OBJECT_ID(N'dbo.users', N'U') IS NULL
BEGIN
    PRINT N'[01] 创建表 dbo.users ...';
    CREATE TABLE dbo.users
    (
        user_id              INT            NOT NULL,
        signup_date          DATE           NOT NULL,
        age                  INT            NOT NULL,
        gender               NVARCHAR(10)   NOT NULL,
        city                 NVARCHAR(50)   NOT NULL,
        acquisition_channel  NVARCHAR(30)   NOT NULL,
        membership_tier      NVARCHAR(20)   NOT NULL,
        churn_label          BIT            NOT NULL
            CONSTRAINT DF_users_churn_label DEFAULT (0),
        churn_date           DATE           NULL,
        CONSTRAINT PK_users PRIMARY KEY CLUSTERED (user_id),
        CONSTRAINT CK_users_age CHECK (age BETWEEN 18 AND 80)
    );
END
ELSE
BEGIN
    PRINT N'[01] 表 dbo.users 已存在，跳过创建。';
END;
GO

-- 用户表索引：按流失标签统计 / 按渠道、会员等级分组时走索引
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_users_churn_label' AND object_id = OBJECT_ID(N'dbo.users')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_users_churn_label
        ON dbo.users (churn_label, membership_tier, acquisition_channel)
        INCLUDE (signup_date, city);
END;
GO

-- -----------------------------------------------------------------------------
-- 2. 用户行为事件表：dbo.user_events（一行一个行为事件，外键指向 dbo.users）
-- -----------------------------------------------------------------------------
IF OBJECT_ID(N'dbo.user_events', N'U') IS NULL
BEGIN
    PRINT N'[01] 创建表 dbo.user_events ...';
    CREATE TABLE dbo.user_events
    (
        event_id          BIGINT         IDENTITY(1, 1) NOT NULL,
        user_id           INT            NOT NULL,
        event_time        DATETIME2(0)   NOT NULL,
        event_type        NVARCHAR(30)   NOT NULL,
        product_category  NVARCHAR(40)   NULL,
        device_type       NVARCHAR(20)   NOT NULL,
        session_id        NVARCHAR(64)   NOT NULL,
        quantity          INT            NOT NULL
            CONSTRAINT DF_user_events_quantity DEFAULT (0),
        amount            DECIMAL(12, 2) NOT NULL
            CONSTRAINT DF_user_events_amount DEFAULT (0),
        CONSTRAINT PK_user_events PRIMARY KEY CLUSTERED (event_id),
        CONSTRAINT FK_user_events_users FOREIGN KEY (user_id)
            REFERENCES dbo.users (user_id),
        CONSTRAINT CK_user_events_amount CHECK (amount >= 0),
        CONSTRAINT CK_user_events_quantity CHECK (quantity >= 0),
        CONSTRAINT CK_user_events_event_type CHECK (event_type IN
            (N'view', N'search', N'add_to_cart', N'purchase', N'favorite',
             N'coupon_click', N'support_ticket'))
    );
END
ELSE
BEGIN
    PRINT N'[01] 表 dbo.user_events 已存在，跳过创建。';
END;
GO

-- 覆盖索引 1：按用户查行为时间线 / 构造特征视图（user_id + event_time 倒序）
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_user_events_user_time' AND object_id = OBJECT_ID(N'dbo.user_events')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_user_events_user_time
        ON dbo.user_events (user_id, event_time DESC)
        INCLUDE (event_type, product_category, device_type, session_id, quantity, amount);
END;
GO

-- 覆盖索引 2：按时间范围做大盘趋势 / 活跃分析
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_user_events_time' AND object_id = OBJECT_ID(N'dbo.user_events')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_user_events_time
        ON dbo.user_events (event_time DESC)
        INCLUDE (user_id, event_type, amount);
END;
GO

-- 覆盖索引 3：按事件类型过滤（购买 GMV、工单分析等）
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_user_events_type_time' AND object_id = OBJECT_ID(N'dbo.user_events')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_user_events_type_time
        ON dbo.user_events (event_type, event_time DESC)
        INCLUDE (user_id, amount, product_category);
END;
GO

PRINT N'[01] dbo.users / dbo.user_events 及覆盖索引已就绪。';
GO