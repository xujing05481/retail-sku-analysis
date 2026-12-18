"""数据清洗：把交易流水拆成「销售明细」与「退货明细」两张干净表。

清洗口径（会被写进 README，面试时就是要能讲清这几条）：
1. 缺 description 的行删除——没有品名无法做 SKU 分析；
2. 单价 <= 0 的行删除——免费赠品/手工调账，不是真实成交；
3. 单价 > 5000 的行删除——极端离群值，人工核对后确认是录入错误；
4. 只保留标准 SKU 编码（5~6 位数字，可带 1~2 位字母后缀），
   剔除 POSTAGE / BANK CHARGES / DOT / M 等非商品行；
5. 完全重复行去重；
6. 退货判定：发票号以 C 开头，或数量为负。退货单独成表，数量取绝对值。
"""
from __future__ import annotations

import pandas as pd

PRODUCT_CODE = r"^\d{5,6}[A-Z]{0,2}$"
PRICE_CAP = 5000


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    n0 = len(df)

    d = df.copy()
    d["description"] = d["description"].astype("string").str.strip()
    d["stock_code"] = d["stock_code"].astype("string").str.strip().str.upper()
    d["invoice"] = d["invoice"].astype("string").str.strip()

    d = d[d["description"].notna() & (d["description"] != "")]
    d = d[d["price"] > 0]
    d = d[d["price"] <= PRICE_CAP]
    d = d[d["stock_code"].str.match(PRODUCT_CODE).fillna(False)]
    d = d.drop_duplicates(
        subset=["invoice", "stock_code", "quantity", "invoice_date", "price", "customer_id"]
    )

    is_return = d["invoice"].str.startswith("C", na=False) | (d["quantity"] < 0)

    sales = d[~is_return & (d["quantity"] > 0)].copy()
    sales["revenue"] = sales["quantity"] * sales["price"]
    sales["month"] = sales["invoice_date"].dt.to_period("M").dt.to_timestamp()

    returns = d[is_return].copy()
    returns["quantity"] = returns["quantity"].abs()
    returns["revenue"] = returns["quantity"] * returns["price"]
    returns["month"] = returns["invoice_date"].dt.to_period("M").dt.to_timestamp()

    print(f"[clean] 原始 {n0:,} 行 -> 有效 {len(d):,} 行 "
          f"(销售 {len(sales):,} / 退货 {len(returns):,})")
    return sales, returns


def drop_incomplete_months(sales: pd.DataFrame, returns: pd.DataFrame):
    """去掉首尾不完整月份，避免趋势图出现虚假的暴跌。"""
    months = sorted(sales["month"].unique())
    keep = months[1:-1]                      # 首月从月中开始、末月到 9 号截止
    sales = sales[sales["month"].isin(keep)]
    returns = returns[returns["month"].isin(keep)]
    print(f"[clean] 保留完整月份 {len(keep)} 个："
          f"{pd.Timestamp(keep[0]):%Y-%m} ~ {pd.Timestamp(keep[-1]):%Y-%m}")
    return sales, returns