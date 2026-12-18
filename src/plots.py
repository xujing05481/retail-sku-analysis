"""出图：每张图对应一个业务问题，存进 reports/figures/。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from .config import C_ALERT, C_GRAY, C_MAIN, FIG_DPI, FIG_DIR, PALETTE

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#CCCCCC",
    "axes.labelcolor": "#333333",
    "text.color": "#333333",
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.color": "#EEEEEE",
    "grid.linewidth": 0.8,
})


def _style(ax, top_right_off: bool = True):
    if top_right_off:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _save(fig, name: str):
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    print(f"[plot] {path.relative_to(FIG_DIR.parents[1])}")
    return path


def plot_monthly(ov: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    x = ov["month"].dt.strftime("%Y-%m")
    ax1.bar(x, ov["revenue"] / 1e6, color=C_MAIN, width=0.6, label="销售额（百万英镑）")
    ax1.set_ylabel("销售额（百万英镑）")
    ax1.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f"))

    ax2 = ax1.twinx()
    ax2.plot(x, ov["orders"], color=C_ALERT, marker="o", ms=3.5, lw=1.8, label="订单数")
    ax2.set_ylabel("订单数")
    ax2.grid(False)
    _style(ax1)
    ax2.spines["top"].set_visible(False)

    ax1.set_title(f"月度销售额与订单数：{ov.loc[ov.revenue.idxmax(), 'month']:%Y-%m} 为峰值、"
                  f"{ov.loc[ov.revenue.idxmin(), 'month']:%Y-%m} 最淡",
                  fontsize=13, pad=12, loc="left")
    step = 2
    ax1.set_xticks(range(0, len(x), step))
    ax1.set_xticklabels(x[::step], rotation=45, ha="right", fontsize=9)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=9)
    return _save(fig, "01_monthly_sales_orders.png")


def plot_return_rate(ov: pd.DataFrame):
    avg = ov["return_rate"].mean()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = ov["month"].dt.strftime("%Y-%m")
    ax.plot(x, ov["return_rate"] * 100, color=C_ALERT, marker="o", ms=4, lw=2)
    ax.axhline(avg * 100, color=C_GRAY, ls="--", lw=1.2,
               label=f"期间均值 {avg:.2%}")
    ax.fill_between(range(len(x)), ov["return_rate"] * 100, avg * 100,
                    color=C_ALERT, alpha=0.08)
    ax.set_ylabel("退货率（退货金额 / 销售额，%）")
    pk = ov.loc[ov.return_rate.idxmax()]
    ax.annotate(f"{pk.month:%Y-%m} 冲高至 {pk.return_rate:.1%}",
                xy=(list(x).index(f"{pk.month:%Y-%m}"), pk.return_rate * 100),
                xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=9, color=C_ALERT,
                arrowprops=dict(arrowstyle="-", color=C_ALERT, lw=0.8))
    ax.set_title(f"退货率月度走势：均值 {avg:.1%}，波动区间 "
                 f"{ov.return_rate.min():.1%} ~ {ov.return_rate.max():.1%}",
                 fontsize=13, pad=12, loc="left")
    ax.set_xticks(range(0, len(x), 2))
    ax.set_xticklabels(x[::2], rotation=45, ha="right", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    return _save(fig, "02_return_rate_trend.png")


def plot_pareto(sku: pd.DataFrame, top_n: int = 30):
    top = sku.head(top_n)
    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    idx = np.arange(len(top))
    ax1.bar(idx, top["revenue"] / 1e3, color=PALETTE[1], label="SKU 销售额（千英镑）")
    ax1.set_ylabel("单个 SKU 销售额（千英镑）")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(top["stock_code"], rotation=90, fontsize=8)

    ax2 = ax1.twinx()
    ax2.plot(idx, top["cum_share"] * 100, color=C_ALERT, marker="o", ms=3, lw=1.8)
    ax2.set_ylabel("累计销售占比（%）")
    ax2.set_ylim(0, 100)
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    ax2.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.0f%%"))

    _style(ax1)
    ax1.set_title(f"TOP{top_n} SKU 帕累托图：累计仅占 {top['cum_share'].iloc[-1]:.1%} 销售额，"
                  f"商品结构高度分散", fontsize=13, pad=12, loc="left")
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    return _save(fig, "03_abc_pareto.png")


def plot_return_sku(rs: pd.DataFrame, top_n: int = 12):
    top = rs.head(top_n).sort_values("return_amount")
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{c} {d[:30]}…" if isinstance(d, str) and len(d) > 30
              else f"{c} {d}" if isinstance(d, str) else str(c)
              for c, d in zip(top["stock_code"], top["description"])]
    bars = ax.barh(labels, top["return_amount"] / 1e3, color=C_ALERT)
    for b, r in zip(bars, top["return_rate"]):
        ax.text(b.get_width() + 0.6, b.get_y() + b.get_height() / 2,
                f"{r:.1%}", va="center", fontsize=8.5, color="#555555")
    ax.set_xlabel("退货金额（千英镑）  ·  条末数字为该 SKU 退货率")
    ax.set_title(f"退货金额 TOP{top_n} SKU：定位退货集中点", fontsize=13, pad=12, loc="left")
    ax.tick_params(axis="y", labelsize=8.5)
    _style(ax)
    return _save(fig, "04_top_return_sku.png")


def plot_rfm(seg: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    idx = np.arange(len(seg))
    w = 0.38
    ax.bar(idx - w / 2, seg["customer_pct"] * 100, w, color=PALETTE[1], label="客户数占比")
    ax.bar(idx + w / 2, seg["revenue_pct"] * 100, w, color=C_ALERT, label="销售额占比")
    for i, (c, r) in enumerate(zip(seg["customer_pct"], seg["revenue_pct"])):
        ax.text(i - w / 2, c * 100 + 1, f"{c:.0%}", ha="center", fontsize=8)
        ax.text(i + w / 2, r * 100 + 1, f"{r:.0%}", ha="center", fontsize=8)
    ax.set_xticks(idx)
    ax.set_xticklabels(seg["segment"], fontsize=9)
    ax.set_ylabel("占比（%）")
    ax.set_ylim(0, max(seg["revenue_pct"].max(), seg["customer_pct"].max()) * 100 * 1.25)
    ax.set_title("RFM 客户分层：谁在贡献收入", fontsize=13, pad=12, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    return _save(fig, "05_rfm_segments.png")


def plot_matrix(mat: pd.DataFrame):
    order = ["稳定", "波动", "高波动"]
    piv = mat.pivot_table(index="abc", columns="cv_level", values="revenue_share",
                          observed=True).reindex(columns=order).fillna(0)
    cnt = mat.pivot_table(index="abc", columns="cv_level", values="sku_count",
                          observed=True).reindex(columns=order).fillna(0)

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    im = ax.imshow(piv.values * 100, cmap="Blues", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v, c = piv.values[i, j] * 100, int(cnt.values[i, j])
            ax.text(j, i, f"{c} 个 SKU\n{v:.1f}% 销售额", ha="center", va="center",
                    fontsize=9, color="white" if v > piv.values.max() * 60 else "#333333")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{o}需求" for o in order])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{i} 类" for i in piv.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("备货策略矩阵：SKU 价值 × 需求稳定性", fontsize=13, pad=12, loc="left")
    fig.colorbar(im, ax=ax, label="销售额占比（%）", fraction=0.035)
    return _save(fig, "06_stocking_matrix.png")