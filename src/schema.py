"""领域 Schema 单一事实来源（Single Source of Truth）。

本模块同时被以下组件复用，保证“数据库视图 / 训练特征 / 推理输入 / Text-to-SQL Prompt / 看板展示”完全一致：
- src/generate_data.py  —— 模拟数据取值池（城市、渠道、会员等级、事件类型等）
- src/train_model.py    —— 特征列划分（数值 / 类别 / 排除列）
- src/modeling.py       —— 推理时的列对齐与默认值
- src/text_to_sql.py    —— 拼接 T-SQL Schema 文档给 LLM，并用于结果解读
- api/main.py / app/dashboard.py —— 中文列名与展示标签
"""
from __future__ import annotations

PROJECT_NAME = "智能数据分析与用户流失预测系统（MSSQL 版）"
PROJECT_VERSION = "1.0.0"

# =============================================================================
# 1. 数据库对象
# =============================================================================
USERS_TABLE = "dbo.users"
EVENTS_TABLE = "dbo.user_events"
FEATURES_VIEW = "dbo.vw_user_rfm_features"

# =============================================================================
# 2. 模拟数据取值池（权重为相对权重，生成时会自动归一化）
# =============================================================================
EVENT_TYPES: list[str] = [
    "view",
    "search",
    "add_to_cart",
    "purchase",
    "favorite",
    "coupon_click",
    "support_ticket",
]

EVENT_TYPE_LABELS_ZH: dict[str, str] = {
    "view": "浏览商品",
    "search": "搜索",
    "add_to_cart": "加入购物车",
    "purchase": "下单购买",
    "favorite": "收藏",
    "coupon_click": "领券/点击优惠",
    "support_ticket": "提交客服工单",
}

DEVICE_WEIGHTS: dict[str, float] = {
    "Mobile": 58.0,
    "Desktop": 22.0,
    "MiniProgram": 12.0,
    "Tablet": 8.0,
}

CATEGORY_WEIGHTS: dict[str, float] = {
    "服饰鞋包": 20.0,
    "食品生鲜": 18.0,
    "美妆个护": 16.0,
    "数码家电": 14.0,
    "家居日用": 12.0,
    "运动户外": 8.0,
    "母婴玩具": 7.0,
    "图书文娱": 5.0,
}

GENDER_WEIGHTS: dict[str, float] = {"男": 48.0, "女": 50.0, "未知": 2.0}

# 20 个主要城市（权重越高，用户越多）
CITY_WEIGHTS: dict[str, float] = {
    "北京": 12.0, "上海": 13.0, "广州": 9.0, "深圳": 10.0, "杭州": 8.0,
    "成都": 7.0, "武汉": 5.5, "西安": 4.5, "南京": 5.0, "重庆": 5.5,
    "苏州": 4.5, "天津": 3.5, "长沙": 3.5, "郑州": 3.0, "青岛": 3.0,
    "厦门": 2.5, "宁波": 2.5, "合肥": 2.5, "佛山": 2.0, "昆明": 2.0,
}

# 获客渠道（权重 + 对流失概率的净效应，用于生成有业务含义的流失标签）
CHANNEL_WEIGHTS: dict[str, float] = {
    "自然搜索": 26.0,
    "付费搜索": 18.0,
    "社交媒体": 16.0,
    "内容社区": 12.0,
    "直播带货": 10.0,
    "邮件营销": 8.0,
    "线下地推": 6.0,
    "联盟推广": 4.0,
}

CHANNEL_CHURN_EFFECT: dict[str, float] = {
    "自然搜索": -0.28,
    "付费搜索": 0.10,
    "社交媒体": 0.02,
    "内容社区": -0.08,
    "直播带货": 0.16,
    "邮件营销": 0.24,
    "线下地推": 0.32,
    "联盟推广": 0.20,
}

TIER_ORDER: list[str] = ["普通会员", "银卡会员", "金卡会员", "黑金会员"]

TIER_WEIGHTS: dict[str, float] = {
    "普通会员": 50.0,
    "银卡会员": 28.0,
    "金卡会员": 16.0,
    "黑金会员": 6.0,
}

TIER_CHURN_EFFECT: dict[str, float] = {
    "普通会员": 0.38,
    "银卡会员": 0.10,
    "金卡会员": -0.26,
    "黑金会员": -0.55,
}

# =============================================================================
# 3. 特征列（必须与 sql/02_feature_views.sql 的最终 SELECT 严格一致）
# =============================================================================
ID_COLUMN = "user_id"
TARGET_COLUMN = "churn_label"

# 数值特征（39 个）
NUMERIC_FEATURES: list[str] = [
    "age",
    "tenure_days",
    "recency_days",
    "frequency",
    "monetary",
    "total_events",
    "total_sessions",
    "active_days",
    "distinct_categories",
    "total_quantity",
    "view_cnt",
    "search_cnt",
    "cart_add_cnt",
    "favorite_cnt",
    "coupon_click_cnt",
    "support_ticket_cnt",
    "events_30d",
    "events_7d",
    "purchases_30d",
    "monetary_30d",
    "avg_order_value",
    "avg_quantity",
    "cart_abandon_rate",
    "view_to_cart_rate",
    "cart_to_purchase_rate",
    "avg_events_per_active_day",
    "avg_events_per_session",
    "mobile_share",
    "weekend_share",
    "events_per_month",
    "spend_per_month",
    "recency_ratio",
    "recent_activity_ratio",
    "days_since_last_purchase",
    "has_support",
    "is_new_user",
    "r_score",
    "f_score",
    "m_score",
]

# 类别特征（5 个）
CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "city",
    "acquisition_channel",
    "membership_tier",
    "rfm_segment",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# 视图中的非特征列（ID、时间戳、标签等，训练时必须剔除，避免数据泄漏）
NON_FEATURE_COLUMNS: list[str] = [
    "user_id",
    "signup_date",
    "churn_label",
    "snapshot_ts",
    "last_event_time",
    "last_purchase_time",
]

# 视图输出列全集（用于契约测试 / 文档 / Prompt 生成）
VIEW_COLUMNS: list[str] = [
    "user_id", "signup_date", "age", "gender", "city", "acquisition_channel",
    "membership_tier", "churn_label", "snapshot_ts", "tenure_days", "recency_days",
    "frequency", "monetary", "total_events", "total_sessions", "active_days",
    "distinct_categories", "total_quantity", "view_cnt", "search_cnt", "cart_add_cnt",
    "favorite_cnt", "coupon_click_cnt", "support_ticket_cnt", "events_30d", "events_7d",
    "purchases_30d", "monetary_30d", "avg_order_value", "avg_quantity",
    "cart_abandon_rate", "view_to_cart_rate", "cart_to_purchase_rate",
    "avg_events_per_active_day", "avg_events_per_session", "mobile_share",
    "weekend_share", "events_per_month", "spend_per_month", "recency_ratio",
    "recent_activity_ratio", "days_since_last_purchase", "has_support", "is_new_user",
    "r_score", "f_score", "m_score", "rfm_segment", "last_event_time", "last_purchase_time",
]

# 为 False 时禁止直接提交这些字段（标签 / 未来信息不得作为推理输入）
LEAKAGE_COLUMNS: list[str] = ["churn_label", "churn_date"]

# =============================================================================
# 4. 中文标签与描述（Prompt / 看板 / API 展示）
# =============================================================================
FEATURE_LABELS_ZH: dict[str, str] = {
    "age": "年龄",
    "tenure_days": "注册天数",
    "recency_days": "最近活跃间隔(天)",
    "frequency": "购买次数",
    "monetary": "累计消费金额",
    "total_events": "总行为事件数",
    "total_sessions": "总会话数",
    "active_days": "活跃天数",
    "distinct_categories": "购买品类数",
    "total_quantity": "累计购买件数",
    "view_cnt": "浏览次数",
    "search_cnt": "搜索次数",
    "cart_add_cnt": "加购次数",
    "favorite_cnt": "收藏次数",
    "coupon_click_cnt": "领券次数",
    "support_ticket_cnt": "客服工单数",
    "events_30d": "近30天行为数",
    "events_7d": "近7天行为数",
    "purchases_30d": "近30天购买次数",
    "monetary_30d": "近30天消费金额",
    "avg_order_value": "平均客单价",
    "avg_quantity": "平均购买件数",
    "cart_abandon_rate": "加购未购买率",
    "view_to_cart_rate": "浏览加购转化率",
    "cart_to_purchase_rate": "加购下单转化率",
    "avg_events_per_active_day": "活跃日均行为数",
    "avg_events_per_session": "单会话平均行为数",
    "mobile_share": "移动端行为占比",
    "weekend_share": "周末行为占比",
    "events_per_month": "月均行为数",
    "spend_per_month": "月均消费金额",
    "recency_ratio": "最近间隔/注册天数",
    "recent_activity_ratio": "近30天行为占比",
    "days_since_last_purchase": "距上次购买天数",
    "has_support": "是否有客服工单",
    "is_new_user": "是否新用户",
    "r_score": "R 最近活跃得分",
    "f_score": "F 购买频次得分",
    "m_score": "M 消费金额得分",
    "gender": "性别",
    "city": "城市",
    "acquisition_channel": "获客渠道",
    "membership_tier": "会员等级",
    "rfm_segment": "RFM 客群",
}

FEATURE_DESCRIPTIONS_ZH: dict[str, str] = {
    "age": "用户年龄（18-80）",
    "tenure_days": "注册至观测快照的天数",
    "recency_days": "最近一次任意行为距观测快照的天数（越小越活跃）",
    "frequency": "历史购买（purchase）次数",
    "monetary": "历史购买金额合计（人民币元）",
    "total_events": "历史全部行为事件数（view/search/add_to_cart/purchase 等）",
    "total_sessions": "历史会话数（同一会话内相邻行为间隔 <= 30 分钟）",
    "active_days": "有行为发生的自然天数",
    "distinct_categories": "产生过行为的不同商品品类数",
    "total_quantity": "购买商品件数合计",
    "view_cnt": "浏览事件数",
    "search_cnt": "搜索事件数",
    "cart_add_cnt": "加入购物车事件数",
    "favorite_cnt": "收藏事件数",
    "coupon_click_cnt": "领券/点击优惠事件数",
    "support_ticket_cnt": "提交客服工单数（投诉/售后信号）",
    "events_30d": "最近 30 天（相对快照）行为事件数",
    "events_7d": "最近 7 天（相对快照）行为事件数",
    "purchases_30d": "最近 30 天购买次数",
    "monetary_30d": "最近 30 天购买金额合计",
    "avg_order_value": "monetary / frequency（无购买为 0）",
    "avg_quantity": "total_quantity / frequency（无购买为 0）",
    "cart_abandon_rate": "1 - frequency / cart_add_cnt，取值 0~1（加购后未下单比例）",
    "view_to_cart_rate": "cart_add_cnt / view_cnt，浏览到加购的转化率",
    "cart_to_purchase_rate": "frequency / cart_add_cnt，加购到购买的转化率（上限 1）",
    "avg_events_per_active_day": "total_events / active_days",
    "avg_events_per_session": "total_events / total_sessions",
    "mobile_share": "Mobile 设备行为数占总行为数的比例",
    "weekend_share": "周六/周日行为数占总行为数的比例",
    "events_per_month": "total_events * 30 / tenure_days（月均行为频次）",
    "spend_per_month": "monetary * 30 / tenure_days（月均消费额）",
    "recency_ratio": "recency_days / tenure_days，衡量“沉默时长占生命周期比例”",
    "recent_activity_ratio": "events_30d / total_events，近 30 天活跃集中度",
    "days_since_last_purchase": "距最后一次购买的天数（从未购买记 999）",
    "has_support": "是否提交过客服工单（1=是，0=否）",
    "is_new_user": "是否注册不足 90 天的新用户（1=是，0=否）",
    "r_score": "NTILE(5) 最近活跃得分，5 分最优（越近得分越高）",
    "f_score": "NTILE(5) 购买频次得分，5 分最优（购买越多得分越高）",
    "m_score": "NTILE(5) 消费金额得分，5 分最优（消费越高得分越高）",
    "gender": "用户性别（男/女/未知）",
    "city": "常驻城市（20 个模拟城市）",
    "acquisition_channel": "获客渠道（自然搜索/付费搜索/社交媒体/内容社区/直播带货/邮件营销/线下地推/联盟推广）",
    "membership_tier": "会员等级（普通会员/银卡会员/金卡会员/黑金会员）",
    "rfm_segment": "基于 R/F/M 得分规则划分的 8 类客群标签（重要价值客户、流失预警客户等）",
}

# 文本到 SQL 摘要 / 看板中常用的聚合列别名
AGGREGATE_LABELS_ZH: dict[str, str] = {
    "users": "用户数",
    "user_count": "用户数",
    "total_users": "总用户数",
    "churned_users": "流失用户数",
    "churn_rate": "流失率",
    "monetary": "累计消费金额",
    "total_monetary": "累计消费金额",
    "avg_monetary": "人均消费金额",
    "avg_order_value": "平均客单价",
    "avg_recency_days": "平均最近活跃间隔(天)",
    "avg_frequency": "平均购买次数",
    "avg_tenure_days": "平均注册天数",
    "channel": "获客渠道",
    "tier": "会员等级",
    "support_group": "工单分组",
    "month": "月份",
    "activity_date": "日期",
    "active_users": "活跃用户数",
    "orders": "订单数",
    "gmv": "成交额(GMV)",
    "buyers": "购买用户数",
    "events": "行为事件数",
    "product_category": "商品品类",
    "count": "数量",
}

CATEGORICAL_LABELS_ZH: dict[str, str] = {
    "gender": "性别",
    "city": "城市",
    "acquisition_channel": "获客渠道",
    "membership_tier": "会员等级",
    "rfm_segment": "RFM 客群",
}

COLUMN_LABELS_ZH: dict[str, str] = {
    **FEATURE_LABELS_ZH,
    **AGGREGATE_LABELS_ZH,
    "user_id": "用户ID",
    "signup_date": "注册日期",
    "churn_label": "是否流失",
    "churn_date": "流失日期",
    "snapshot_ts": "观测快照时间",
    "last_event_time": "最近行为时间",
    "last_purchase_time": "最近购买时间",
}

# =============================================================================
# 5. 物理表结构（供 Text-to-SQL Prompt 使用）
# =============================================================================
USERS_COLUMNS: list[tuple[str, str, str]] = [
    ("user_id", "INT", "用户唯一 ID（主键）"),
    ("signup_date", "DATE", "注册日期"),
    ("age", "INT", "年龄（18-80）"),
    ("gender", "NVARCHAR(10)", "性别：男 / 女 / 未知"),
    ("city", "NVARCHAR(50)", "城市（20 个）"),
    ("acquisition_channel", "NVARCHAR(30)", "获客渠道"),
    ("membership_tier", "NVARCHAR(20)", "会员等级：普通会员 / 银卡会员 / 金卡会员 / 黑金会员"),
    ("churn_label", "BIT", "是否已流失：1=流失，0=未流失（监督学习标签）"),
    ("churn_date", "DATE NULL", "流失日期（未流失为 NULL）"),
]

USER_EVENTS_COLUMNS: list[tuple[str, str, str]] = [
    ("event_id", "BIGINT IDENTITY", "事件主键"),
    ("user_id", "INT", "用户 ID（外键 -> dbo.users.user_id）"),
    ("event_time", "DATETIME2(0)", "事件发生时间"),
    ("event_type", "NVARCHAR(30)", "事件类型：" + " / ".join(EVENT_TYPES)),
    ("product_category", "NVARCHAR(40) NULL", "商品品类（8 个）"),
    ("device_type", "NVARCHAR(20)", "设备类型：Mobile / Desktop / MiniProgram / Tablet"),
    ("session_id", "NVARCHAR(64)", "会话 ID（同一会话相邻行为间隔 <= 30 分钟）"),
    ("quantity", "INT", "购买件数（非购买事件为 0）"),
    ("amount", "DECIMAL(12,2)", "订单金额（非购买事件为 0，单位：人民币元）"),
]# =============================================================================
# 6. 特征视图列类型与统一元数据（Prompt / 契约测试 / 文档共用）
# =============================================================================
VIEW_COLUMN_TYPES: dict[str, str] = {
    "user_id": "INT",
    "signup_date": "DATE",
    "age": "INT",
    "gender": "NVARCHAR(10)",
    "city": "NVARCHAR(50)",
    "acquisition_channel": "NVARCHAR(30)",
    "membership_tier": "NVARCHAR(20)",
    "churn_label": "BIT",
    "snapshot_ts": "DATETIME2(0)",
    "tenure_days": "INT",
    "recency_days": "INT",
    "frequency": "INT",
    "monetary": "DECIMAL(12,2)",
    "total_events": "INT",
    "total_sessions": "INT",
    "active_days": "INT",
    "distinct_categories": "INT",
    "total_quantity": "INT",
    "view_cnt": "INT",
    "search_cnt": "INT",
    "cart_add_cnt": "INT",
    "favorite_cnt": "INT",
    "coupon_click_cnt": "INT",
    "support_ticket_cnt": "INT",
    "events_30d": "INT",
    "events_7d": "INT",
    "purchases_30d": "INT",
    "monetary_30d": "DECIMAL(12,2)",
    "avg_order_value": "DECIMAL(12,2)",
    "avg_quantity": "DECIMAL(10,2)",
    "cart_abandon_rate": "DECIMAL(6,4)",
    "view_to_cart_rate": "DECIMAL(8,4)",
    "cart_to_purchase_rate": "DECIMAL(8,4)",
    "avg_events_per_active_day": "DECIMAL(10,2)",
    "avg_events_per_session": "DECIMAL(10,2)",
    "mobile_share": "DECIMAL(6,4)",
    "weekend_share": "DECIMAL(6,4)",
    "events_per_month": "DECIMAL(10,2)",
    "spend_per_month": "DECIMAL(14,2)",
    "recency_ratio": "DECIMAL(6,4)",
    "recent_activity_ratio": "DECIMAL(6,4)",
    "days_since_last_purchase": "INT",
    "has_support": "INT",
    "is_new_user": "INT",
    "r_score": "INT",
    "f_score": "INT",
    "m_score": "INT",
    "rfm_segment": "NVARCHAR(20)",
    "last_event_time": "DATETIME2(0)",
    "last_purchase_time": "DATETIME2(0) NULL",
}

VIEW_COLUMN_DESCRIPTIONS: dict[str, str] = {
    "user_id": "用户唯一 ID（主键）",
    "signup_date": "注册日期",
    "churn_label": "是否已流失：1=流失，0=未流失（监督学习标签；只用于统计对比，不得作为模型特征）",
    "snapshot_ts": "观测快照时间（所有 recency / 近 N 天指标均相对该时间计算）",
    "last_event_time": "最近一次任意行为时间",
    "last_purchase_time": "最近一次购买时间（从未购买为 NULL）",
    **FEATURE_DESCRIPTIONS_ZH,
}

# 视图列顺序与 02_feature_views.sql 的最终 SELECT 列表严格一致
VIEW_COLUMN_META: list[tuple[str, str, str]] = [
    (name, VIEW_COLUMN_TYPES[name], VIEW_COLUMN_DESCRIPTIONS.get(name, FEATURE_LABELS_ZH.get(name, name)))
    for name in VIEW_COLUMNS
]