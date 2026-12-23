-- =============================================================================
-- 02_feature_views.sql
-- 作用：基于 CTE + 窗口函数（NTILE）构建用户级 RFM 特征宽表视图
--       dbo.vw_user_rfm_features —— 训练、推理、Text-to-SQL 的统一特征来源
-- 方言：Microsoft SQL Server / T-SQL
-- 要点：
--   * 观测快照 snapshot_ts = 全表最大事件时间（避免依赖 GETDATE() 造成口径漂移）
--   * recency_days / 30 天指标均相对 snapshot_ts 计算
--   * r_score / f_score / m_score 由 NTILE(5) 分为 1~5 分（5 分为最优）
--   * 仅依赖 user_events + users，churn_label 仅作标签，不参与任何特征计算
-- 执行：python -m src.init_db
-- =============================================================================
SET ANSI_NULLS ON;
SET QUOTED_IDENTIFIER ON;
GO

CREATE OR ALTER VIEW dbo.vw_user_rfm_features
AS
WITH snapshot AS
(
    -- 观测截止时间：以数据集中最后一次行为作为“今天”，保证离线训练与在线推理口径一致
    SELECT ISNULL(MAX(event_time), CAST(SYSDATETIME() AS DATETIME2(0))) AS snapshot_ts
    FROM dbo.user_events
),
event_agg AS
(
    -- 逐用户聚合行为事件（一次扫描 user_events）
    SELECT
        e.user_id,
        MAX(e.event_time)                                                        AS last_event_time,
        MAX(CASE WHEN e.event_type = N'purchase' THEN e.event_time END)          AS last_purchase_time,
        COUNT_BIG(e.event_id)                                                    AS total_events,
        COUNT(DISTINCT e.session_id)                                             AS total_sessions,
        COUNT(DISTINCT CAST(e.event_time AS DATE))                               AS active_days,
        COUNT(DISTINCT e.product_category)                                       AS distinct_categories,
        SUM(CASE WHEN e.event_type = N'purchase' THEN e.quantity ELSE 0 END)     AS total_quantity,
        SUM(CASE WHEN e.event_type = N'view' THEN 1 ELSE 0 END)                  AS view_cnt,
        SUM(CASE WHEN e.event_type = N'search' THEN 1 ELSE 0 END)                AS search_cnt,
        SUM(CASE WHEN e.event_type = N'add_to_cart' THEN 1 ELSE 0 END)           AS cart_add_cnt,
        SUM(CASE WHEN e.event_type = N'purchase' THEN 1 ELSE 0 END)              AS frequency,
        SUM(CASE WHEN e.event_type = N'purchase' THEN e.amount ELSE 0.0 END)     AS monetary,
        SUM(CASE WHEN e.event_type = N'favorite' THEN 1 ELSE 0 END)              AS favorite_cnt,
        SUM(CASE WHEN e.event_type = N'coupon_click' THEN 1 ELSE 0 END)          AS coupon_click_cnt,
        SUM(CASE WHEN e.event_type = N'support_ticket' THEN 1 ELSE 0 END)        AS support_ticket_cnt,
        SUM(CASE WHEN e.device_type = N'Mobile' THEN 1 ELSE 0 END)               AS mobile_events,
        -- 1900-01-01 为周一，因此 (天数差 % 7) IN (5, 6) 即周六 / 周日，不依赖 DATEFIRST
        SUM(CASE WHEN DATEDIFF(DAY, CAST('1900-01-01' AS DATE), CAST(e.event_time AS DATE)) % 7 IN (5, 6)
                 THEN 1 ELSE 0 END)                                              AS weekend_events,
        SUM(CASE WHEN e.event_time >= DATEADD(DAY, -30, s.snapshot_ts) THEN 1 ELSE 0 END) AS events_30d,
        SUM(CASE WHEN e.event_time >= DATEADD(DAY, -7,  s.snapshot_ts) THEN 1 ELSE 0 END) AS events_7d,
        SUM(CASE WHEN e.event_type = N'purchase'
                  AND e.event_time >= DATEADD(DAY, -30, s.snapshot_ts) THEN 1 ELSE 0 END) AS purchases_30d,
        SUM(CASE WHEN e.event_type = N'purchase'
                  AND e.event_time >= DATEADD(DAY, -30, s.snapshot_ts) THEN e.amount ELSE 0.0 END) AS monetary_30d
    FROM dbo.user_events AS e
    CROSS JOIN snapshot AS s
    GROUP BY e.user_id
),
feature_base AS
(
    -- 关联用户维表 + 补全无行为用户，产出基础特征
    SELECT
        u.user_id,
        u.signup_date,
        u.age,
        u.gender,
        u.city,
        u.acquisition_channel,
        u.membership_tier,
        u.churn_label,
        s.snapshot_ts,
        DATEDIFF(DAY, u.signup_date, CAST(s.snapshot_ts AS DATE))                       AS tenure_days,
        CAST(ISNULL(DATEDIFF(DAY, a.last_event_time, s.snapshot_ts), 999) AS INT)       AS recency_days,
        CAST(ISNULL(a.frequency, 0) AS INT)                                             AS frequency,
        CAST(ISNULL(a.monetary, 0.0) AS DECIMAL(14, 2))                                 AS monetary,
        CAST(ISNULL(a.total_events, 0) AS INT)                                          AS total_events,
        CAST(ISNULL(a.total_sessions, 0) AS INT)                                        AS total_sessions,
        CAST(ISNULL(a.active_days, 0) AS INT)                                           AS active_days,
        CAST(ISNULL(a.distinct_categories, 0) AS INT)                                   AS distinct_categories,
        CAST(ISNULL(a.total_quantity, 0) AS INT)                                        AS total_quantity,
        CAST(ISNULL(a.view_cnt, 0) AS INT)                                              AS view_cnt,
        CAST(ISNULL(a.search_cnt, 0) AS INT)                                            AS search_cnt,
        CAST(ISNULL(a.cart_add_cnt, 0) AS INT)                                          AS cart_add_cnt,
        CAST(ISNULL(a.favorite_cnt, 0) AS INT)                                          AS favorite_cnt,
        CAST(ISNULL(a.coupon_click_cnt, 0) AS INT)                                      AS coupon_click_cnt,
        CAST(ISNULL(a.support_ticket_cnt, 0) AS INT)                                    AS support_ticket_cnt,
        CAST(ISNULL(a.mobile_events, 0) AS INT)                                         AS mobile_events,
        CAST(ISNULL(a.weekend_events, 0) AS INT)                                        AS weekend_events,
        CAST(ISNULL(a.events_30d, 0) AS INT)                                            AS events_30d,
        CAST(ISNULL(a.events_7d, 0) AS INT)                                             AS events_7d,
        CAST(ISNULL(a.purchases_30d, 0) AS INT)                                         AS purchases_30d,
        CAST(ISNULL(a.monetary_30d, 0.0) AS DECIMAL(14, 2))                             AS monetary_30d,
        a.last_event_time,
        a.last_purchase_time
    FROM dbo.users AS u
    CROSS JOIN snapshot AS s
    LEFT JOIN event_agg AS a
        ON a.user_id = u.user_id
),
feature_ratio AS
(
    -- 比率 / 均值 / 派生特征：全部使用 CASE 防止除零
    SELECT
        f.*,
        CAST(CASE WHEN f.frequency > 0
                  THEN f.monetary / NULLIF(f.frequency, 0) ELSE 0.0 END AS DECIMAL(12, 2)) AS avg_order_value,
        CAST(CASE WHEN f.frequency > 0
                  THEN f.total_quantity * 1.0 / NULLIF(f.frequency, 0) ELSE 0.0 END AS DECIMAL(10, 2)) AS avg_quantity,
        CAST(CASE WHEN f.cart_add_cnt > 0 THEN
                        CASE
                            WHEN 1.0 - (f.frequency * 1.0 / f.cart_add_cnt) < 0.0 THEN 0.0
                            WHEN 1.0 - (f.frequency * 1.0 / f.cart_add_cnt) > 1.0 THEN 1.0
                            ELSE 1.0 - (f.frequency * 1.0 / f.cart_add_cnt)
                        END
                  ELSE 0.0 END AS DECIMAL(6, 4))                                              AS cart_abandon_rate,
        CAST(CASE WHEN f.view_cnt > 0
                  THEN f.cart_add_cnt * 1.0 / NULLIF(f.view_cnt, 0) ELSE 0.0 END AS DECIMAL(8, 4)) AS view_to_cart_rate,
        CAST(CASE WHEN f.cart_add_cnt > 0 THEN
                        CASE WHEN f.frequency > f.cart_add_cnt THEN 1.0
                             ELSE f.frequency * 1.0 / f.cart_add_cnt END
                  ELSE 0.0 END AS DECIMAL(8, 4))                                              AS cart_to_purchase_rate,
        CAST(CASE WHEN f.active_days > 0
                  THEN f.total_events * 1.0 / NULLIF(f.active_days, 0) ELSE 0.0 END AS DECIMAL(10, 2)) AS avg_events_per_active_day,
        CAST(CASE WHEN f.total_sessions > 0
                  THEN f.total_events * 1.0 / NULLIF(f.total_sessions, 0) ELSE 0.0 END AS DECIMAL(10, 2)) AS avg_events_per_session,
        CAST(CASE WHEN f.total_events > 0
                  THEN f.mobile_events_flag * 1.0 / NULLIF(f.total_events, 0) ELSE 0.0 END AS DECIMAL(6, 4)) AS mobile_share,
        CAST(CASE WHEN f.total_events > 0
                  THEN f.weekend_events_flag * 1.0 / NULLIF(f.total_events, 0) ELSE 0.0 END AS DECIMAL(6, 4)) AS weekend_share,
        CAST(CASE WHEN f.tenure_days > 0
                  THEN f.total_events * 30.0 / NULLIF(f.tenure_days, 0) ELSE 0.0 END AS DECIMAL(10, 2)) AS events_per_month,
        CAST(CASE WHEN f.tenure_days > 0
                  THEN f.monetary * 30.0 / NULLIF(f.tenure_days, 0) ELSE 0.0 END AS DECIMAL(14, 2)) AS spend_per_month,
        CAST(CASE WHEN f.tenure_days > 0
                  THEN f.recency_days * 1.0 / NULLIF(f.tenure_days, 0) ELSE 0.0 END AS DECIMAL(6, 4)) AS recency_ratio,
        CAST(CASE WHEN f.total_events > 0
                  THEN f.events_30d * 1.0 / NULLIF(f.total_events, 0) ELSE 0.0 END AS DECIMAL(6, 4)) AS recent_activity_ratio,
        CASE WHEN f.last_purchase_time IS NULL THEN 999
             ELSE DATEDIFF(DAY, f.last_purchase_time, f.snapshot_ts) END                  AS days_since_last_purchase,
        CASE WHEN f.support_ticket_cnt > 0 THEN 1 ELSE 0 END                             AS has_support,
        CASE WHEN f.tenure_days < 90 THEN 1 ELSE 0 END                                   AS is_new_user
    FROM (
        -- 将原始计数重命名，避免与后续派生列同名冲突
        SELECT
            b.user_id, b.signup_date, b.age, b.gender, b.city,
            b.acquisition_channel, b.membership_tier, b.churn_label, b.snapshot_ts,
            b.tenure_days, b.recency_days, b.frequency, b.monetary,
            b.total_events, b.total_sessions, b.active_days, b.distinct_categories,
            b.total_quantity, b.view_cnt, b.search_cnt, b.cart_add_cnt,
            b.favorite_cnt, b.coupon_click_cnt, b.support_ticket_cnt,
            b.events_30d, b.events_7d, b.purchases_30d, b.monetary_30d,
            b.last_event_time, b.last_purchase_time,
            b.mobile_events  AS mobile_events_flag,
            b.weekend_events AS weekend_events_flag
        FROM feature_base AS b
    ) AS f
),
scored AS
(
    -- RFM 打分：NTILE(5) 将用户等频分为 5 档；R 越近越好、F/M 越大越好，因此 5 分为最优
    SELECT
        d.*,
        NTILE(5) OVER (ORDER BY d.recency_days ASC) AS r_score,
        NTILE(5) OVER (ORDER BY d.frequency ASC)    AS f_score,
        NTILE(5) OVER (ORDER BY d.monetary ASC)     AS m_score
    FROM feature_ratio AS d
)
SELECT
    s.user_id,
    s.signup_date,
    s.age,
    s.gender,
    s.city,
    s.acquisition_channel,
    s.membership_tier,
    s.churn_label,
    s.snapshot_ts,
    s.tenure_days,
    s.recency_days,
    s.frequency,
    s.monetary,
    s.total_events,
    s.total_sessions,
    s.active_days,
    s.distinct_categories,
    s.total_quantity,
    s.view_cnt,
    s.search_cnt,
    s.cart_add_cnt,
    s.favorite_cnt,
    s.coupon_click_cnt,
    s.support_ticket_cnt,
    s.events_30d,
    s.events_7d,
    s.purchases_30d,
    s.monetary_30d,
    s.avg_order_value,
    s.avg_quantity,
    s.cart_abandon_rate,
    s.view_to_cart_rate,
    s.cart_to_purchase_rate,
    s.avg_events_per_active_day,
    s.avg_events_per_session,
    s.mobile_share,
    s.weekend_share,
    s.events_per_month,
    s.spend_per_month,
    s.recency_ratio,
    s.recent_activity_ratio,
    s.days_since_last_purchase,
    s.has_support,
    s.is_new_user,
    s.r_score,
    s.f_score,
    s.m_score,
    CASE
        WHEN s.r_score >= 4 AND s.f_score >= 4 AND s.m_score >= 4 THEN N'重要价值客户'
        WHEN s.r_score >= 4 AND s.f_score <= 2                     THEN N'新晋潜力客户'
        WHEN s.r_score <= 2 AND s.f_score >= 4 AND s.m_score >= 4  THEN N'重要挽留客户'
        WHEN s.r_score <= 2 AND s.f_score >= 3                     THEN N'流失预警客户'
        WHEN s.r_score <= 2 AND s.f_score <= 2 AND s.m_score >= 3  THEN N'高价值沉睡客户'
        WHEN s.r_score <= 2                                        THEN N'低价值流失客户'
        WHEN s.r_score >= 4 AND s.f_score >= 3                     THEN N'活跃价值客户'
        ELSE N'一般保持客户'
    END AS rfm_segment,
    s.last_event_time,
    s.last_purchase_time
FROM scored AS s;
GO

PRINT N'[02] 视图 dbo.vw_user_rfm_features 已就绪。';
GO