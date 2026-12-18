"""指标计算：把干净明细变成可用于决策的指标表。"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- 经营概览
def monthly_overview(sales: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """月度销售额 / 订单数 / 活跃客户 / 客单价 / 退货额 / 退货率。"""
    g = sales.groupby("month").agg(
        revenue=("revenue", "sum"),
        orders=("invoice", "nunique"),
        customers=("customer_id", "nunique"),
    )
    g["aov"] = g["revenue"] / g["orders"]

    ret = returns.groupby("month").agg(
        return_amount=("revenue", "sum"),
        return_orders=("invoice", "nunique"),
    )
    g = g.join(ret).fillna({"return_amount": 0, "return_orders": 0})
    # 退货率口径：退货金额 / 同期销售额（不是退货单数占比）
    g["return_rate"] = g["return_amount"] / g["revenue"]
    return g.reset_index()


# ---------------------------------------------------------------- SKU 分层
def sku_summary(sales: pd.DataFrame) -> pd.DataFrame:
    """每个 SKU 的销售额、销量、收入占比、需求波动系数。"""
    s = sales.groupby("stock_code", observed=True).agg(
        revenue=("revenue", "sum"),
        qty=("quantity", "sum"),
        orders=("invoice", "nunique"),
        active_months=("month", "nunique"),
        avg_price=("price", "mean"),
    )
    # 同一 SKU 可能有多条品名写法，取出现次数最多的作为代表
    s["description"] = sales.groupby("stock_code", observed=True)["description"].agg(
        lambda x: x.mode().iat[0] if not x.mode().empty else ""
    )

    # 月度销量矩阵 -> 变异系数 CV（需求稳定性）
    mat = (
        sales.pivot_table(index="month", columns="stock_code",
                          values="quantity", aggfunc="sum")
        .fillna(0)
    )
    cv = (mat.std() / mat.mean().replace(0, np.nan)).rename("cv")
    s = s.join(cv)

    s["revenue_share"] = s["revenue"] / s["revenue"].sum()
    s = s.sort_values("revenue", ascending=False)
    s["cum_share"] = s["revenue_share"].cumsum()
    s["abc"] = np.select(
        [s["cum_share"] <= 0.80, s["cum_share"] <= 0.95],
        ["A", "B"], default="C",
    )
    s["cv_level"] = pd.cut(
        s["cv"], bins=[-np.inf, 0.5, 1.0, np.inf],
        labels=["稳定", "波动", "高波动"],
    )
    return s.reset_index()


def abc_stats(sku: pd.DataFrame) -> pd.DataFrame:
    """A/B/C 三类的 SKU 数量与销售贡献对比。"""
    t = sku.groupby("abc", observed=True).agg(
        sku_count=("stock_code", "nunique"),
        revenue=("revenue", "sum"),
        qty=("qty", "sum"),
    )
    total_rev, total_sku = t["revenue"].sum(), t["sku_count"].sum()
    t["sku_pct"] = t["sku_count"] / total_sku
    t["revenue_pct"] = t["revenue"] / total_rev
    t["avg_revenue_per_sku"] = t["revenue"] / t["sku_count"]
    return t


# ---------------------------------------------------------------- 退货诊断
def return_sku(returns: pd.DataFrame, sales: pd.DataFrame,
               min_sales_qty: int = 2000) -> pd.DataFrame:
    """SKU 级退货：退货金额、退货率（退货件数 / 销售件数）。"""
    r = returns.groupby("stock_code", observed=True).agg(
        return_qty=("quantity", "sum"),
        return_amount=("revenue", "sum"),
        return_orders=("invoice", "nunique"),
    )
    r["description"] = returns.groupby("stock_code", observed=True)["description"].agg(
        lambda x: x.mode().iat[0] if not x.mode().empty else ""
    )
    s = sales.groupby("stock_code", observed=True).agg(
        sales_qty=("quantity", "sum"),
        sales_amount=("revenue", "sum"),
    )
    m = r.join(s, how="left").fillna(0)
    m["return_rate"] = m["return_qty"] / (m["sales_qty"] + m["return_qty"])
    m["amount_share"] = m["return_amount"] / m["return_amount"].sum()
    # 只看有销量基数的 SKU，避免「卖了 3 件退 2 件」的噪声
    return m[m["sales_qty"] >= min_sales_qty].sort_values("return_amount", ascending=False)


# ---------------------------------------------------------------- 客户分层
def rfm(sales: pd.DataFrame) -> pd.DataFrame:
    """RFM 客户分层（R/F/M 各 1~5 分，5 分最优）。"""
    snapshot = sales["invoice_date"].max() + pd.Timedelta(days=1)
    g = sales.groupby("customer_id", observed=True).agg(
        last_purchase=("invoice_date", "max"),
        frequency=("invoice", "nunique"),
        monetary=("revenue", "sum"),
    )
    g["recency"] = (snapshot - g["last_purchase"]).dt.days

    # 统一按「值升序」排名后五等分：1 分最小、5 分最大
    # R 是「越小越好」，所以用 6 分减，保证 5 分 = 最近有购买
    def _score(col: str) -> pd.Series:
        r = g[col].rank(method="first", ascending=True)
        return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int)

    g["F_score"] = _score("frequency")
    g["M_score"] = _score("monetary")
    g["R_score"] = 6 - _score("recency")

    def seg(row) -> str:
        r, f, m = row["R_score"], row["F_score"], row["M_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "重要价值"
        if r <= 2 and f >= 4 and m >= 4:
            return "重要挽留"
        if r >= 4 and f <= 2:
            return "新客户"
        if r <= 2 and f <= 2:
            return "流失预警"
        if m >= 4:
            return "重要发展"
        return "一般维持"

    g["segment"] = g.apply(seg, axis=1)
    return g.reset_index()


def segment_stats(cust: pd.DataFrame) -> pd.DataFrame:
    t = cust.groupby("segment", observed=True).agg(
        customers=("customer_id", "nunique"),
        revenue=("monetary", "sum"),
        avg_monetary=("monetary", "mean"),
        avg_recency=("recency", "mean"),
    )
    t["customer_pct"] = t["customers"] / t["customers"].sum()
    t["revenue_pct"] = t["revenue"] / t["revenue"].sum()
    return t.sort_values("revenue", ascending=False)


# ---------------------------------------------------------------- 备货策略
STRATEGY = {
    ("A", "稳定"): "核心畅销品：小批量高频补货，安全库存按 2 周销量设定，重点保不缺货",
    ("A", "波动"): "核心波动品：拉高安全库存 + 淡旺季分批备货，避免旺季断货",
    ("A", "高波动"): "核心爆款/季节品：按预测备货，旺季前 1 个月锁量，滞销即清",
    ("B", "稳定"): "常规补货：按 3 周销量设定补货点，可用经济订货批量",
    ("B", "波动"): "观察补货：月度复核销量，超过 2 倍波动才加单",
    ("B", "高波动"): "谨慎备货：小批量试销，售罄再补，不压库存",
    ("C", "稳定"): "长尾维持：允许缺货，或改为按单采购",
    ("C", "波动"): "长尾清理：优先做捆绑/搭售消耗库存",
    ("C", "高波动"): "建议汰换：清完不再进，释放库位给 A 类",
}


def stocking_matrix(sku: pd.DataFrame) -> pd.DataFrame:
    """ABC 价值 × CV 稳定性的九宫格备货策略。"""
    m = sku.dropna(subset=["cv_level"]).groupby(["abc", "cv_level"], observed=True).agg(
        sku_count=("stock_code", "nunique"),
        revenue=("revenue", "sum"),
    ).reset_index()
    m["revenue_share"] = m["revenue"] / m["revenue"].sum()
    m["strategy"] = [STRATEGY.get((a, c), "") for a, c in zip(m["abc"], m["cv_level"])]
    return m.sort_values(["abc", "cv_level"])