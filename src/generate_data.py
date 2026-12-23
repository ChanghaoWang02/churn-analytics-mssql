"""生成逼真的电商用户行为模拟数据（约 5 万条事件）并批量导入 SQL Server。

生成逻辑（固定随机种子可复现）：
1. 生成 5,000 名用户：注册天数、年龄、性别、城市、获客渠道、会员等级，
   并采样一个“潜在活跃度” latent base（会员等级越高整体越活跃）；
2. 逐用户生成行为事件（浏览/搜索/加购/购买/收藏/领券/客服工单）：
   - 由 latent base 决定事件总量、购买倾向、客服工单倾向与“休眠”概率；
   - 最近活跃间隔 recency 由指数分布（随活跃度变化）+ 休眠人群混合产生；
   - 事件在 [最近活跃日, 注册日] 窗口内随机分布，时间戳带真实日内高峰；
   - 同一用户相邻事件间隔 <= 30 分钟视为同一会话，生成 session_id；
   - 每笔 purchase 之前强制存在 add_to_cart，保证转化漏斗口径自洽；
3. 依据行为特征 + 渠道/会员等级效应 + 随机噪声，用逻辑回归生成流失概率，
   并通过二分法校准截距，使整体流失率接近目标值（默认 22%），再采样流失标签
   （因此标签可学习、有业务含义，且存在贝叶斯噪声，AUC 不会虚高到 1.0）；
4. 使用 pyodbc ``fast_executemany`` 分块写入 dbo.users 与 dbo.user_events。

用法（在项目根目录执行）：
    python -m src.init_db                      # 先建表 / 视图
    python -m src.generate_data --truncate     # 生成并导入（清空旧数据）
    python -m src.generate_data --users 3000 --seed 7 --churn-rate 0.25
    python -m src.generate_data --dry-run      # 只在内存生成并打印摘要
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings, get_settings
from .db import execute_script  # noqa: F401  (保留给调试脚本用)
from .db import get_engine, object_exists, run_readonly_sql, run_write_sql, to_jsonable
from .schema import (
    CATEGORY_WEIGHTS,
    CHANNEL_CHURN_EFFECT,
    CHANNEL_WEIGHTS,
    CITY_WEIGHTS,
    DEVICE_WEIGHTS,
    EVENT_TYPES,
    EVENTS_TABLE,
    FEATURES_VIEW,
    GENDER_WEIGHTS,
    TIER_CHURN_EFFECT,
    TIER_ORDER,
    TIER_WEIGHTS,
    USERS_TABLE,
)

USER_ID_START = 10001
DEFAULT_USERS = 5000
DEFAULT_SEED = 42
DEFAULT_CHURN_RATE = 0.22

USER_COLUMNS: list[str] = [
    "user_id", "signup_date", "age", "gender", "city",
    "acquisition_channel", "membership_tier", "churn_label", "churn_date",
]
EVENT_COLUMNS: list[str] = [
    "user_id", "event_time", "event_type", "product_category",
    "device_type", "session_id", "quantity", "amount",
]

_EVENT_CODE = {name: index for index, name in enumerate(EVENT_TYPES)}
_PURCHASE = _EVENT_CODE["purchase"]
_CART = _EVENT_CODE["add_to_cart"]


@dataclass
class GeneratedDataset:
    users: pd.DataFrame
    events: pd.DataFrame
    snapshot_date: date
    profile: dict[str, Any]


# =============================================================================
# 工具函数
# =============================================================================
def _probabilities(weights: dict[str, float]) -> tuple[list[str], np.ndarray]:
    names = list(weights.keys())
    values = np.array([weights[name] for name in names], dtype=float)
    return names, values / values.sum()


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _out_of_window_dates(n_days: int, weights: np.ndarray) -> np.ndarray:
    return np.arange(n_days)


# =============================================================================
# 第一步：用户维表
# =============================================================================
def _generate_users(
    n_users: int,
    rng: np.random.Generator,
    snapshot_date: date,
) -> dict[str, Any]:
    """生成用户基础属性与 latent 活跃度（返回内部数组字典）。"""
    user_ids = np.arange(USER_ID_START, USER_ID_START + n_users, dtype=int)

    # 注册天数 30~730，偏向中段（模拟持续获客）
    tenure_days = np.clip((rng.beta(2.2, 2.6, n_users) * 700.0 + 30.0).astype(int), 30, 730)
    signup_dates = [snapshot_date - timedelta(days=int(days)) for days in tenure_days]

    age = np.clip(np.rint(rng.normal(34.0, 9.0, n_users)).astype(int), 18, 72)

    gender_names, gender_p = _probabilities(GENDER_WEIGHTS)
    gender = rng.choice(gender_names, size=n_users, p=gender_p)

    city_names, city_p = _probabilities(CITY_WEIGHTS)
    city = rng.choice(city_names, size=n_users, p=city_p)

    channel_names, channel_p = _probabilities(CHANNEL_WEIGHTS)
    channel = rng.choice(channel_names, size=n_users, p=channel_p)

    # 会员等级与注册时长正相关（老用户更容易升级）
    tier_base = np.array([TIER_WEIGHTS[name] for name in TIER_ORDER], dtype=float)
    tier_growth = np.array([0.0, 0.25, 0.55, 0.95])[None, :]
    tenure_factor = (tenure_days / 365.0)[:, None]
    tier_matrix = tier_base[None, :] * np.exp(tier_growth * (tenure_factor - 0.6))
    tier_probs = tier_matrix / tier_matrix.sum(axis=1, keepdims=True)
    uniforms = rng.random((n_users, 1))
    tier_idx = (np.cumsum(tier_probs, axis=1) < uniforms).sum(axis=1).clip(0, len(TIER_ORDER) - 1)
    membership_tier = np.asarray(TIER_ORDER, dtype=object)[tier_idx]

    # 潜在活跃度：标准正态 + 会员等级带来的轻微偏移
    latent = rng.normal(0.0, 1.0, n_users) + 0.22 * (tier_idx - 1.5)

    return {
        "user_id": user_ids,
        "tenure_days": tenure_days,
        "signup_date": signup_dates,
        "age": age,
        "gender": gender,
        "city": city,
        "acquisition_channel": channel,
        "membership_tier": membership_tier,
        "tier_idx": tier_idx,
        "latent": latent,
    }


# =============================================================================
# 第二步：行为事件（逐用户模拟）
# =============================================================================
_HOUR_WEIGHTS = np.array(
    [0.30, 0.15, 0.10, 0.08, 0.08, 0.12, 0.35, 0.70, 0.95, 1.00, 0.95, 0.90,
     1.05, 0.95, 0.90, 0.95, 1.00, 1.05, 1.25, 1.35, 1.30, 1.10, 0.60, 0.35],
    dtype=float,
)
_HOUR_P = _HOUR_WEIGHTS / _HOUR_WEIGHTS.sum()

_CATEGORY_NAMES = list(CATEGORY_WEIGHTS.keys())
_CATEGORY_P = np.array(list(CATEGORY_WEIGHTS.values()), dtype=float)
_CATEGORY_P = _CATEGORY_P / _CATEGORY_P.sum()

_DEVICE_NAMES = list(DEVICE_WEIGHTS.keys())
_DEVICE_P = np.array(list(DEVICE_WEIGHTS.values()), dtype=float)
_DEVICE_P = _DEVICE_P / _DEVICE_P.sum()

_TIER_PRICE_MULT = {"普通会员": 1.00, "银卡会员": 1.18, "金卡会员": 1.40, "黑金会员": 1.75}


def _simulate_events(
    n_users: int,
    users: dict[str, Any],
    rng: np.random.Generator,
    snapshot_date: date,
) -> pd.DataFrame:
    """逐用户生成行为事件明细（返回事件 DataFrame）。"""
    rows: list[tuple[Any, ...]] = []
    snapshot_floor = datetime.combine(snapshot_date, dt_time(0, 0, 0))

    for index in range(n_users):
        uid = int(users["user_id"][index])
        tenure = int(users["tenure_days"][index])
        base = float(users["latent"][index])
        tier_idx = int(users["tier_idx"][index])

        # ---- 事件总量：潜在活跃度 × 生命周期长度 ----
        expected = math.exp(2.12 + 0.42 * base) * (0.55 + 0.45 * min(tenure / 365.0, 1.6))
        n_events = int(np.clip(rng.poisson(expected), 3, 60))

        # ---- 最近活跃间隔（recency）：指数分布 + 休眠人群 ----
        dormant_prob = 1.0 / (1.0 + math.exp(2.5 + 1.2 * base))
        if rng.random() < dormant_prob:
            recency = int(rng.uniform(0.35, 0.95) * tenure)
        else:
            scale = 26.0 * math.exp(-0.55 * base)
            recency = int(min(rng.exponential(scale), tenure - 1))
        recency = max(0, min(recency, tenure - 1))

        # ---- 活跃窗口：[recency, recency + span] 天前，span <= 剩余生命周期 ----
        available = max(tenure - recency, 1)
        span = int(np.clip(available * rng.uniform(0.30, 0.95), 7, available))
        offsets = rng.integers(recency, recency + span + 1, size=n_events)
        offsets[0] = recency  # 钉住最近活跃日，使 recency_days 与生成值一致

        hours = rng.choice(24, size=n_events, p=_HOUR_P)
        minutes = rng.integers(0, 60, size=n_events)
        seconds = rng.integers(0, 60, size=n_events)
        timestamps = sorted(
            datetime.combine(
                snapshot_date - timedelta(days=int(offset)),
                dt_time(int(hour), int(minute), int(second)),
            )
            for offset, hour, minute, second in zip(offsets, hours, minutes, seconds)
        )

        # ---- 行为类型：概率随 latent / 会员等级变化 ----
        purchase_p = float(np.clip(0.09 * math.exp(0.35 * base) * (0.85 + 0.13 * tier_idx), 0.03, 0.32))
        ticket_p = float(np.clip(0.012 + 0.045 / (1.0 + math.exp(base)), 0.005, 0.075))
        other = {"search": 0.15, "add_to_cart": 0.13, "favorite": 0.09, "coupon_click": 0.07}
        view_p = max(0.05, 1.0 - purchase_p - ticket_p - sum(other.values()))
        type_probs = np.array(
            [view_p, other["search"], other["add_to_cart"], purchase_p,
             other["favorite"], other["coupon_click"], ticket_p],
            dtype=float,
        )
        type_probs = type_probs / type_probs.sum()
        type_codes = rng.choice(len(EVENT_TYPES), size=n_events, p=type_probs)

        # 漏斗自洽：每笔购买前必须有加购（必要时改写前一个事件）
        for idx in np.flatnonzero(type_codes == _PURCHASE):
            if idx == 0:
                type_codes[idx] = _CART
            elif type_codes[idx - 1] != _CART:
                type_codes[idx - 1] = _CART

        # ---- 品类（用户级偏好）与设备（用户级主设备）----
        category_p = rng.dirichlet(np.full(len(_CATEGORY_NAMES), 0.75))
        category_codes = rng.choice(len(_CATEGORY_NAMES), size=n_events, p=category_p)
        primary_device = int(rng.choice(len(_DEVICE_NAMES), p=_DEVICE_P))
        device_codes = np.where(
            rng.random(n_events) < 0.86,
            primary_device,
            rng.choice(len(_DEVICE_NAMES), size=n_events, p=_DEVICE_P),
        )

        # ---- 金额与件数（仅购买事件）----
        amounts = np.zeros(n_events, dtype=float)
        quantities = np.zeros(n_events, dtype=int)
        is_purchase = type_codes == _PURCHASE
        purchase_count = int(is_purchase.sum())
        if purchase_count > 0:
            tier_mult = _TIER_PRICE_MULT[TIER_ORDER[tier_idx]]
            qty = rng.choice([1, 2, 3], size=purchase_count, p=[0.72, 0.22, 0.06])
            unit_price = np.clip(
                rng.lognormal(mean=math.log(165.0 * tier_mult), sigma=0.62, size=purchase_count),
                19.0, 3500.0,
            )
            qty = np.where(unit_price > 1500.0, 1, qty)
            amounts[is_purchase] = np.round(unit_price * qty, 2)
            quantities[is_purchase] = qty

        # ---- 会话切分：同一自然日内相邻事件间隔 <= 30 分钟为同一会话 ----
        session_ids: list[str] = []
        day_seq: dict[date, int] = {}
        previous_ts: datetime | None = None
        for ts in timestamps:
            day = ts.date()
            same_session = (
                previous_ts is not None
                and day == previous_ts.date()
                and (ts - previous_ts).total_seconds() <= 1800
            )
            if not same_session:
                day_seq[day] = day_seq.get(day, 0) + 1
            session_ids.append(f"S{uid}-{day:%Y%m%d}-{day_seq[day]:02d}")
            previous_ts = ts

        # ---- 写入事件行 ----
        for pos in range(n_events):
            code = int(type_codes[pos])
            rows.append(
                (
                    uid,
                    timestamps[pos],
                    EVENT_TYPES[code],
                    _CATEGORY_NAMES[int(category_codes[pos])],
                    _DEVICE_NAMES[int(device_codes[pos])],
                    session_ids[pos],
                    int(quantities[pos]),
                    float(amounts[pos]),
                )
            )

    events = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    # 防御性裁剪：事件时间不得晚于观测快照（今日 23:59:59）
    max_allowed = datetime.combine(snapshot_date, dt_time(23, 59, 59))
    events["event_time"] = events["event_time"].clip(upper=max_allowed)
    events = events.sort_values(["user_id", "event_time", "session_id"], kind="mergesort").reset_index(drop=True)
    # 仅为内部特征计算添加的辅助列
    events["_event_date"] = events["event_time"].dt.normalize()
    return events


# =============================================================================
# 第三步：依据真实行为特征生成流失标签（可学习 + 含噪声）
# =============================================================================
def _calibrate_intercept(z_base: np.ndarray, target_rate: float) -> float:
    """二分法求截距，使平均预测流失率 ≈ target_rate（保证基础流失率符合业务假设）。"""
    low, high = -12.0, 12.0
    for _ in range(60):
        middle = (low + high) / 2.0
        rate = float(np.mean(_sigmoid(z_base + middle)))
        if rate > target_rate:
            high = middle
        else:
            low = middle
    return (low + high) / 2.0


def _assign_churn_labels(
    users_df: pd.DataFrame,
    events: pd.DataFrame,
    snapshot_date: date,
    rng: np.random.Generator,
    target_rate: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """通过特征 -> 逻辑概率 -> 采样标签，返回带 churn_label/churn_date 的用户表与摘要。"""
    ev = events.copy()
    snapshot_ts = pd.Timestamp(datetime.combine(snapshot_date, dt_time(23, 59, 59)))
    cutoff_30 = snapshot_ts - pd.Timedelta(days=30)
    cutoff_7 = snapshot_ts - pd.Timedelta(days=7)

    is_purchase = ev["event_type"] == "purchase"
    within_30 = ev["event_time"] >= cutoff_30
    within_7 = ev["event_time"] >= cutoff_7
    weekday = ev["event_time"].dt.dayofweek
    ev = ev.assign(
        _is_purchase=is_purchase.astype(int),
        _is_cart=(ev["event_type"] == "add_to_cart").astype(int),
        _is_support=(ev["event_type"] == "support_ticket").astype(int),
        _within_30=within_30.astype(int),
        _within_7=within_7.astype(int),
        _purchase_30=(is_purchase & within_30).astype(int),
        _amount=np.where(is_purchase, ev["amount"].astype(float), 0.0),
        _amount_30=np.where(is_purchase & within_30, ev["amount"].astype(float), 0.0),
        _is_mobile=(ev["device_type"] == "Mobile").astype(int),
        _is_weekend=(weekday >= 5).astype(int),
    )

    grouped = ev.groupby("user_id", sort=False)
    agg = grouped.agg(
        last_event_time=("event_time", "max"),
        total_events=("event_time", "size"),
        active_days=("_event_date", "nunique"),
        total_sessions=("session_id", "nunique"),
        frequency=("_is_purchase", "sum"),
        monetary=("_amount", "sum"),
        support_cnt=("_is_support", "sum"),
        cart_cnt=("_is_cart", "sum"),
        events_30d=("_within_30", "sum"),
        events_7d=("_within_7", "sum"),
        purchases_30d=("_purchase_30", "sum"),
        monetary_30d=("_amount_30", "sum"),
        mobile_cnt=("_is_mobile", "sum"),
        weekend_cnt=("_is_weekend", "sum"),
    ).reindex(users_df["user_id"])
    for column in ("total_events", "active_days", "total_sessions", "frequency", "monetary",
                   "support_cnt", "cart_cnt", "events_30d", "events_7d", "purchases_30d",
                   "monetary_30d", "mobile_cnt", "weekend_cnt"):
        agg[column] = agg[column].fillna(0.0)

    recency_days = (snapshot_ts - agg["last_event_time"]).dt.days.fillna(999).clip(lower=0)
    tenure_days = np.array(
        [(snapshot_date - isinstance_day).days for isinstance_day in users_df["signup_date"]],
        dtype=float,
    )
    tenure_days = np.maximum(tenure_days, 1.0)

    total_events = agg["total_events"].to_numpy(dtype=float)
    active_days = np.maximum(agg["active_days"].to_numpy(dtype=float), 1.0)
    events_30d = agg["events_30d"].to_numpy(dtype=float)
    events_7d = agg["events_7d"].to_numpy(dtype=float)
    purchases_30d = agg["purchases_30d"].to_numpy(dtype=float)
    frequency = agg["frequency"].to_numpy(dtype=float)
    monetary = agg["monetary"].to_numpy(dtype=float)
    support_cnt = agg["support_cnt"].to_numpy(dtype=float)
    cart_cnt = agg["cart_cnt"].to_numpy(dtype=float)
    recency = recency_days.to_numpy(dtype=float)

    recent_ratio = np.clip(events_30d / np.maximum(total_events, 1.0), 0.0, 1.0)
    cart_abandon = np.where(
        cart_cnt > 0,
        np.clip(1.0 - frequency / np.maximum(cart_cnt, 1.0), 0.0, 1.0),
        0.0,
    )
    tier_effect = np.array(
        [TIER_CHURN_EFFECT[str(tier)] for tier in users_df["membership_tier"]], dtype=float
    )
    channel_effect = np.array(
        [CHANNEL_CHURN_EFFECT[str(channel)] for channel in users_df["acquisition_channel"]], dtype=float
    )

    # 线性风险分数（系数具备业务可解释性：沉默、近 30 天不活跃、无购买、有工单 -> 风险更高）
    z_base = (
        -0.20
        + 0.85 * np.clip(recency / 90.0, 0.0, 2.5)          # 最近活跃间隔越长越危险
        + 0.65 * (1.0 - recent_ratio)                       # 近 30 天行为占比越低越危险
        + 0.50 * (purchases_30d == 0)                       # 近 30 天无购买
        + 0.20 * (events_7d == 0)                           # 近 7 天完全沉默
        + 0.55 * (support_cnt > 0)                          # 有客服工单（投诉/售后信号）
        + 0.40 * cart_abandon                               # 加购未转化
        - 0.32 * np.log1p(frequency)                        # 购买频次高更稳定
        - 0.20 * np.log1p(monetary / 100.0)                 # 消费金额高更稳定
        - 0.28 * np.log1p(tenure_days / 30.0)               # 老用户更稳定
        - 0.14 * np.log1p(total_events / active_days)       # 活跃密度高更稳定
        + tier_effect
        + channel_effect
    )
    noise = rng.normal(0.0, 0.55, size=len(users_df))
    z_noisy = z_base + noise
    intercept = _calibrate_intercept(z_noisy, target_rate)
    probabilities = _sigmoid(z_noisy + intercept)
    labels = (rng.random(len(users_df)) < probabilities).astype(int)

    churn_date: list[date | None] = []
    last_dates = agg["last_event_time"].dt.date.fillna(snapshot_date)
    for is_churned, last_day in zip(labels, last_dates):
        if int(is_churned) == 1:
            offset = int(rng.integers(0, 21))
            candidate = last_day + timedelta(days=offset)
            churn_date.append(candidate if candidate <= snapshot_date else snapshot_date)
        else:
            churn_date.append(None)

    users_labeled = users_df.copy()
    users_labeled["churn_label"] = labels.astype(int)
    users_labeled["churn_date"] = churn_date

    signal_auc: float | None = None
    try:  # sklearn 可用时输出“生成概率 vs 标签”的 AUC 供自检（应显著低于 1）
        from sklearn.metrics import roc_auc_score

        signal_auc = round(float(roc_auc_score(labels, probabilities)), 4)
    except Exception:
        signal_auc = None

    profile = {
        "generative_intercept": round(float(intercept), 4),
        "bayes_noise_std": 0.55,
        "generative_auc_signal": signal_auc,
        "churn_rate_target": target_rate,
        "churn_rate_realized": round(float(labels.mean()), 4),
        "churned_users": int(labels.sum()),
        "calibration_note": "标签由行为特征 + 渠道/会员效应 + 高斯噪声经逻辑函数采样得到，故存在不可消除的贝叶斯噪声。",
    }
    return users_labeled, profile


# =============================================================================
# 组装数据集
# =============================================================================
def generate_dataset(
    n_users: int = DEFAULT_USERS,
    seed: int = DEFAULT_SEED,
    churn_rate: float = DEFAULT_CHURN_RATE,
    snapshot_date: date | None = None,
) -> GeneratedDataset:
    """在内存中生成完整数据集（users + events + 生成摘要）。"""
    if n_users < 100 or n_users > 200_000:
        raise ValueError("n_users 需在 100 ~ 200000 之间")
    if not 0.01 <= churn_rate <= 0.60:
        raise ValueError("churn_rate 需在 0.01 ~ 0.60 之间（建议 0.15 ~ 0.30）")

    snapshot_date = snapshot_date or date.today()
    rng = np.random.default_rng(seed)

    internal = _generate_users(n_users, rng, snapshot_date)
    users_df = pd.DataFrame(
        {
            "user_id": internal["user_id"],
            "signup_date": internal["signup_date"],
            "age": internal["age"],
            "gender": internal["gender"],
            "city": internal["city"],
            "acquisition_channel": internal["acquisition_channel"],
            "membership_tier": internal["membership_tier"],
        }
    )

    events = _simulate_events(n_users, internal, rng, snapshot_date)
    users_labeled, label_profile = _assign_churn_labels(
        users_df, events, snapshot_date, rng, churn_rate
    )

    # 去掉内部辅助列，保持入库列干净
    events_clean = events.drop(columns=["_event_date"]).reset_index(drop=True)
    users_clean = users_labeled[USER_COLUMNS].copy()

    purchase_events = events_clean[events_clean["event_type"] == "purchase"]
    profile = {
        "seed": seed,
        "snapshot_date": snapshot_date.isoformat(),
        "users": int(len(users_clean)),
        "events": int(len(events_clean)),
        "events_per_user": round(len(events_clean) / max(len(users_clean), 1), 2),
        "purchase_orders": int(len(purchase_events)),
        "total_gmv": round(float(purchase_events["amount"].sum()), 2),
        "avg_order_value": round(float(purchase_events["amount"].mean()), 2) if len(purchase_events) else 0.0,
        "event_date_min": events_clean["event_time"].min().isoformat(),
        "event_date_max": events_clean["event_time"].max().isoformat(),
        "user_id_min": int(users_clean["user_id"].min()),
        "user_id_max": int(users_clean["user_id"].max()),
        **label_profile,
    }
    return GeneratedDataset(users=users_clean, events=events_clean, snapshot_date=snapshot_date, profile=profile)


# =============================================================================
# 导入 SQL Server
# =============================================================================
def _ensure_schema_ready(settings: Settings) -> None:
    """确认表 / 视图已创建，否则给出明确指引。"""
    missing = []
    if not object_exists(USERS_TABLE, "U", settings):
        missing.append(USERS_TABLE)
    if not object_exists(EVENTS_TABLE, "U", settings):
        missing.append(EVENTS_TABLE)
    if not object_exists(FEATURES_VIEW, "V", settings):
        missing.append(FEATURES_VIEW)
    if missing:
        raise RuntimeError(
            "缺少数据库对象：" + ", ".join(missing)
            + "。请先执行 `python -m src.init_db`（或按 README 用 sqlcmd 执行 sql/01、sql/02）。"
        )


def _current_row_counts(settings: Settings) -> tuple[int, int]:
    users_count = run_readonly_sql("SELECT COUNT(*) AS n FROM dbo.users", max_rows=1, settings=settings).rows[0]["n"]
    events_count = run_readonly_sql("SELECT COUNT(*) AS n FROM dbo.user_events", max_rows=1, settings=settings).rows[0]["n"]
    return int(users_count), int(events_count)


def _build_user_rows(users_df: pd.DataFrame) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for record in users_df.itertuples(index=False, name=None):
        user_id, signup_date, age, gender, city, channel, tier, churn_label, churn_date = record
        rows.append(
            (
                int(user_id),
                signup_date,
                int(age),
                str(gender),
                str(city),
                str(channel),
                str(tier),
                int(churn_label),
                None if churn_date is None or pd.isna(churn_date) else churn_date,
            )
        )
    return rows


def _build_event_rows(events_df: pd.DataFrame) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for record in events_df.itertuples(index=False, name=None):
        user_id, event_time, event_type, category, device, session_id, quantity, amount = record
        rows.append(
            (
                int(user_id),
                event_time.to_pydatetime() if hasattr(event_time, "to_pydatetime") else event_time,
                str(event_type),
                str(category) if category is not None else None,
                str(device),
                str(session_id),
                int(quantity),
                Decimal(f"{float(amount):.2f}"),
            )
        )
    return rows


def _bulk_insert(
    table: str,
    columns: list[str],
    rows: list[tuple[Any, ...]],
    settings: Settings,
    chunk_size: int = 5000,
) -> int:
    """使用 pyodbc fast_executemany 分块写入（表名与列名为内部常量，非用户输入）。"""
    if not rows:
        return 0
    engine = get_engine(settings)
    raw = engine.raw_connection()
    inserted = 0
    try:
        cursor = raw.cursor()
        cursor.fast_executemany = True
        placeholders = ", ".join(["?"] * len(columns))
        column_sql = ", ".join(columns)
        sql = f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders})"
        total = len(rows)
        for start in range(0, total, chunk_size):
            chunk = rows[start:start + chunk_size]
            cursor.executemany(sql, chunk)
            raw.commit()
            inserted += len(chunk)
            print(f"  -> {table}: {inserted:,}/{total:,} 行已写入")
        cursor.close()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
    return inserted


def load_dataset(dataset: GeneratedDataset, settings: Settings, truncate: bool = False) -> dict[str, int]:
    """将生成的数据集写入 SQL Server（先用户表，再事件表）。"""
    _ensure_schema_ready(settings)
    users_count, events_count = _current_row_counts(settings)
    if (users_count > 0 or events_count > 0) and not truncate:
        raise RuntimeError(
            f"目标表已有数据（users={users_count:,}, user_events={events_count:,}）。"
            "如需覆盖，请追加 `--truncate` 参数（会先清空 dbo.user_events 与 dbo.users）。"
        )
    if truncate:
        print("[truncate] 清空 dbo.user_events 与 dbo.users ...")
        run_write_sql("TRUNCATE TABLE dbo.user_events", settings=settings)
        # dbo.users 被外键引用，SQL Server 不允许直接 TRUNCATE；事件表已清空，这里用 DELETE。
        run_write_sql("DELETE FROM dbo.users", settings=settings)

    started = time.perf_counter()
    print(f"[load] 写入 {len(dataset.users):,} 名用户 ...")
    inserted_users = _bulk_insert(USERS_TABLE, USER_COLUMNS, _build_user_rows(dataset.users), settings, chunk_size=1000)
    print(f"[load] 写入 {len(dataset.events):,} 条行为事件 ...")
    inserted_events = _bulk_insert(EVENTS_TABLE, EVENT_COLUMNS, _build_event_rows(dataset.events), settings, chunk_size=5000)
    elapsed = time.perf_counter() - started
    print(f"[load] 完成：users={inserted_users:,}，user_events={inserted_events:,}，耗时 {elapsed:.1f}s")
    return {"users": inserted_users, "events": inserted_events}


def verify_loaded(settings: Settings) -> dict[str, Any]:
    """导入后校验：表行数、视图输出、流失率、关键约束。"""
    users_count = int(run_readonly_sql("SELECT COUNT(*) AS n FROM dbo.users", max_rows=1, settings=settings).rows[0]["n"])
    events_count = int(run_readonly_sql("SELECT COUNT(*) AS n FROM dbo.user_events", max_rows=1, settings=settings).rows[0]["n"])
    view_row = run_readonly_sql(
        "SELECT COUNT(*) AS n, AVG(CAST(churn_label AS FLOAT)) AS churn_rate, "
        "AVG(CAST(recency_days AS FLOAT)) AS avg_recency_days, "
        "CAST(SUM(monetary) AS DECIMAL(16, 2)) AS total_monetary "
        "FROM dbo.vw_user_rfm_features",
        max_rows=1,
        settings=settings,
    ).rows[0]
    orphan = run_readonly_sql(
        "SELECT COUNT(*) AS n FROM dbo.user_events AS e "
        "LEFT JOIN dbo.users AS u ON u.user_id = e.user_id WHERE u.user_id IS NULL",
        max_rows=1,
        settings=settings,
    ).rows[0]["n"]
    purchase_before_cart = run_readonly_sql(
        "WITH ordered_events AS ("
        "  SELECT user_id, event_type, "
        "         LAG(event_type) OVER (PARTITION BY user_id ORDER BY event_time, event_id) AS prev_type "
        "  FROM dbo.user_events"
        ") SELECT COUNT(*) AS n FROM ordered_events "
        "WHERE event_type = N'purchase' AND (prev_type IS NULL OR prev_type <> N'add_to_cart')",
        max_rows=1,
        settings=settings,
    ).rows[0]["n"]
    return {
        "users": users_count,
        "events": events_count,
        "view_rows": int(view_row["n"]),
        "churn_rate": round(float(view_row["churn_rate"] or 0.0), 4),
        "avg_recency_days": round(float(view_row["avg_recency_days"] or 0.0), 2),
        "total_monetary": round(float(view_row["total_monetary"] or 0.0), 2),
        "orphan_events": int(orphan),
        "purchase_without_cart": int(purchase_before_cart),
    }


def print_profile(profile: dict[str, Any]) -> None:
    print("\n=== 数据生成摘要 ===")
    print(f"  随机种子            : {profile['seed']}")
    print(f"  观测快照日期        : {profile['snapshot_date']}")
    print(f"  用户数              : {profile['users']:,}")
    print(f"  行为事件数          : {profile['events']:,}（人均 {profile['events_per_user']} 条）")
    print(f"  事件时间范围        : {profile['event_date_min']} ~ {profile['event_date_max']}")
    print(f"  购买订单数 / GMV    : {profile['purchase_orders']:,} 单 / {profile['total_gmv']:,.2f} 元（客单价 {profile['avg_order_value']:,.2f} 元）")
    print(f"  流失率（目标/实际） : {profile['churn_rate_target']:.1%} / {profile['churn_rate_realized']:.1%}（{profile['churned_users']:,} 人）")
    if profile.get("generative_auc_signal") is not None:
        print(f"  生成概率 AUC 自检   : {profile['generative_auc_signal']} （含噪声，用于确认标签非泄漏）")


# =============================================================================
# CLI
# =============================================================================
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成电商用户行为模拟数据并导入 SQL Server")
    parser.add_argument("--users", type=int, default=DEFAULT_USERS, help="用户数量（默认 5000，对应约 5 万条事件）")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子（默认 42）")
    parser.add_argument("--churn-rate", type=float, default=DEFAULT_CHURN_RATE, help="目标流失率（默认 0.22）")
    parser.add_argument("--snapshot-date", type=str, default=None, help="观测快照日期 YYYY-MM-DD（默认今天）")
    parser.add_argument("--truncate", action="store_true", help="导入前清空 dbo.user_events 与 dbo.users")
    parser.add_argument("--dry-run", action="store_true", help="只在内存中生成并打印摘要，不连接数据库")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    snapshot_date = date.fromisoformat(args.snapshot_date) if args.snapshot_date else None

    print(f"[generate] 生成模拟数据：users={args.users:,}, seed={args.seed}, target_churn_rate={args.churn_rate:.1%} ...")
    started = time.perf_counter()
    dataset = generate_dataset(
        n_users=args.users,
        seed=args.seed,
        churn_rate=args.churn_rate,
        snapshot_date=snapshot_date,
    )
    print(f"[generate] 内存生成完成，耗时 {time.perf_counter() - started:.1f}s")
    print_profile(dataset.profile)

    if args.dry_run:
        print("\n[dry-run] 已跳过数据库写入。")
        return

    settings = get_settings()
    load_dataset(dataset, settings, truncate=args.truncate)
    verification = verify_loaded(settings)
    print("\n=== 数据库校验 ===")
    for key, value in verification.items():
        print(f"  {key}: {value}")
    if verification["orphan_events"] != 0:
        raise SystemExit("校验失败：存在孤儿事件（user_id 不在 dbo.users 中）")
    if verification["purchase_without_cart"] != 0:
        raise SystemExit("校验失败：存在没有前置加购的购买事件")
    if verification["view_rows"] != verification["users"]:
        raise SystemExit("校验失败：特征视图行数与用户数不一致")
    print("\n[ok] 数据生成与导入完成。下一步：python -m src.train_model")


if __name__ == "__main__":
    main()