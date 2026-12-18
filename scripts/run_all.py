"""一键跑通全流程：下载 -> 清洗 -> 指标 -> 出图 -> 生成结论摘要。

用法：
    python -m scripts.run_all
"""
from __future__ import annotations

import json

import pandas as pd

from src import clean, load, metrics, plots
from src.config import DATA_PROCESSED, REPORTS


def pct(x: float) -> str:
    return f"{x:.1%}"


def main() -> None:
    load.download()
    raw = load.load_raw()
    sales, returns = clean.clean(raw)
    sales, returns = clean.drop_incomplete_months(sales, returns)

    # ---- 指标
    ov = metrics.monthly_overview(sales, returns)
    sku = metrics.sku_summary(sales)
    abc = metrics.abc_stats(sku)
    rs = metrics.return_sku(returns, sales).reset_index()
    cust = metrics.rfm(sales)
    seg = metrics.segment_stats(cust)
    mat = metrics.stocking_matrix(sku)

    # ---- 落盘（处理后的明细 + 指标表）
    sales.to_csv(DATA_PROCESSED / "sales_clean.csv.gz", index=False, compression="gzip")
    returns.to_csv(DATA_PROCESSED / "returns_clean.csv.gz", index=False, compression="gzip")
    for name, df in [("m_monthly", ov), ("m_sku", sku.reset_index(drop=True)),
                     ("m_return_sku", rs), ("m_rfm", cust),
                     ("m_segment", seg.reset_index()), ("m_matrix", mat)]:
        df.to_csv(DATA_PROCESSED / f"{name}.csv", index=False, encoding="utf-8-sig")

    # ---- 出图
    plots.plot_monthly(ov)
    plots.plot_return_rate(ov)
    plots.plot_pareto(sku)
    plots.plot_return_sku(rs)
    plots.plot_rfm(seg.reset_index())
    plots.plot_matrix(mat)

    # ---- 关键结论
    peak = ov.loc[ov["revenue"].idxmax()]
    trough = ov.loc[ov["revenue"].idxmin()]
    # 同比：只比两年都有的月份（1~11 月），避免末月不完整造成失真
    piv = ov.assign(y=ov.month.dt.year, m=ov.month.dt.month).pivot_table(
        index="m", columns="y", values="revenue", aggfunc="sum"
    ).dropna()
    yoy = piv[2011].sum() / piv[2010].sum() - 1
    top10_share = sku.head(10)["revenue_share"].sum()
    a_row = abc.loc["A"]

    summary = {
        "期间": f"{ov.month.min():%Y-%m} ~ {ov.month.max():%Y-%m}（{len(ov)} 个完整月）",
        "总销售额": round(sales.revenue.sum(), 0),
        "订单数": int(sales.invoice.nunique()),
        "活跃客户数": int(sales.customer_id.nunique()),
        "SKU数": int(sku.shape[0]),
        "客单价": round(ov.aov.mean(), 1),
        "峰值月": f"{peak.month:%Y-%m}（{peak.revenue/1e6:.2f} 百万）",
        "谷值月": f"{trough.month:%Y-%m}（{trough.revenue/1e6:.2f} 百万）",
        "峰谷倍数": round(peak.revenue / trough.revenue, 2),
        "同比增长": pct(yoy),
        "整体退货率": pct(returns.revenue.sum() / sales.revenue.sum()),
        "退货率波动区间": f"{pct(ov.return_rate.min())} ~ {pct(ov.return_rate.max())}",
        "TOP10_SKU销售占比": pct(top10_share),
        "A类SKU数": int(a_row.sku_count),
        "A类SKU占比": pct(a_row.sku_count / sku.shape[0]),
        "A类销售占比": pct(a_row.revenue_pct),
        "TOP退货SKU": f"{rs.loc[0, 'stock_code']}（退货额 {rs.loc[0, 'return_amount']:,.0f}）",
        "退货TOP10金额占比": pct(rs.head(10).amount_share.sum()),
        "客户数": int(cust.shape[0]),
        "重要价值客户占比": pct(seg.loc["重要价值", "customer_pct"]),
        "重要价值客户销售额占比": pct(seg.loc["重要价值", "revenue_pct"]),
        "A类稳定品销售额占比": pct(
            mat[(mat.abc == "A") & (mat.cv_level == "稳定")].revenue_share.sum()
        ),
    }

    (REPORTS / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = ["# 自动生成的分析摘要\n",
          f"数据区间：{summary['期间']}\n", "## 经营概览\n"]
    md += [f"- {k}：{v}" for k, v in list(summary.items())[:9]]
    md += ["\n## 退货\n"] + [f"- {k}：{v}" for k, v in list(summary.items())[9:13]]
    md += ["\n## SKU 结构\n"] + [f"- {k}：{v}" for k, v in list(summary.items())[13:18]]
    md += ["\n## 客户\n"] + [f"- {k}：{v}" for k, v in list(summary.items())[18:]]
    md += ["\n## 备货九宫格\n", mat.to_markdown(index=False)]
    (REPORTS / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print("\n===== 核心结论 =====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\n[run] 摘要 -> {REPORTS / 'summary.md'}")


if __name__ == "__main__":
    main()