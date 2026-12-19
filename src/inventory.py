"""库存策略仿真：(s, S) 周度补货，对比「预测驱动」与「经验固定」两套参数。

口径：
- 提前期 LT = 2 周，每周一定时补货；
- 服务水平 z = 1.65（约 95%）；
- 安全库存 SS = z × σ × √LT，其中 σ 用「预测残差」而不是销量本身的波动，
  这样季节性和趋势已经被预测吸收，不会重复放大安全库存；
- 补货点 ROP = μ̂ × LT + SS；目标库存 S = μ̂ × (LT+1) + SS。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from .config import C_ALERT, C_MAIN, FIG_DIR, PALETTE

LT = 2
Z = 1.65


def _simulate_one(demand: np.ndarray, mu: np.ndarray, sigma: float,
                  lt: int = LT, z: float = Z) -> dict:
    """单 SKU 的顺序仿真，返回服务水平与库存占用。"""
    ss = z * sigma * np.sqrt(lt)
    rop = mu * lt + ss
    target = mu * (lt + 1) + ss

    on_hand = target[0]
    pipeline = np.zeros(len(demand) + lt + 1)
    filled = stockout_weeks = 0.0
    inv_sum = 0.0

    for t, d in enumerate(demand):
        on_hand += pipeline[t]
        f = min(on_hand, d)
        filled += f
        on_hand -= f
        if d > 0 and f < d:
            stockout_weeks += 1

        ip = on_hand + pipeline[t + 1:t + lt + 1].sum()
        if ip < rop[t]:
            order = max(target[t] - ip, 0.0)
            pipeline[t + lt] += order
        inv_sum += on_hand

    total = demand.sum()
    return {
        "fill_rate": filled / total if total else np.nan,
        "stockout_weeks": stockout_weeks,
        "avg_inventory": inv_sum / len(demand),
        "weeks_of_supply": (inv_sum / len(demand)) / (total / len(demand)) if total else np.nan,
        "safety_stock": ss,
    }


def compare_policies(pred: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """对每个 SKU 分别跑两套策略，并做「同服务水平」公平对比。"""
    hist_mean = hist.groupby("stock_code", observed=True)["qty"].mean()
    hist_std = hist.groupby("stock_code", observed=True)["qty"].std().fillna(0)

    rows, series = [], []      # series 存每个 SKU 的 (demand, mu_base, sigma_base)，供网格搜索复用
    for sku, g in pred.groupby("stock_code", observed=True):
        g = g.sort_values("week")
        demand = g["y_true"].to_numpy(float)
        if demand.sum() <= 0:
            continue

        fc = g["y_lgbm"].to_numpy(float)
        resid = g["y_true"] - g["y_lgbm"]
        sigma_fc = float(resid.std()) if len(resid) > 2 else float(hist_std.get(sku, 0))

        mu_base = float(hist_mean.get(sku, 0))
        sd_base = float(hist_std.get(sku, 0))

        m = _simulate_one(demand, np.clip(fc, 0, None), max(sigma_fc, 1e-6))
        b = _simulate_one(demand, np.full_like(demand, mu_base), sd_base)
        rows.append({
            "stock_code": sku,
            "demand": demand.sum(),
            "fill_pred": m["fill_rate"], "fill_base": b["fill_rate"],
            "inv_pred": m["avg_inventory"], "inv_base": b["avg_inventory"],
            "stockout_pred": m["stockout_weeks"], "stockout_base": b["stockout_weeks"],
        })
        series.append((demand, mu_base, sd_base))

    r = pd.DataFrame(rows).set_index("stock_code")

    # 「同服务水平」对比：把经验固定策略的 z 放大，直到把服务水平追平预测驱动，
    # 再看它需要压多少库存——这才是两套策略的公平比法。
    fill_pred_w = np.average(r["fill_pred"], weights=r["demand"])
    best = None
    for k in np.arange(0.5, 51.01, 0.1):
        fills, invs, ws = [], [], []
        for demand, mu_base, sd_base in series:
            s = _simulate_one(demand, np.full_like(demand, mu_base), sd_base, z=Z * k)
            fills.append(s["fill_rate"] if not np.isnan(s["fill_rate"]) else 0)
            invs.append(s["avg_inventory"])
            ws.append(demand.sum())
        f = np.average(fills, weights=ws)
        if best is None or abs(f - fill_pred_w) < abs(best[1] - fill_pred_w):
            best = (k, f, np.average(invs, weights=ws))
    k_best, fill_matched, inv_matched = best

    w = r["demand"]
    summary = pd.DataFrame({
        "预测驱动（LightGBM + 残差安全库存）": {
            "加权服务水平": np.average(r["fill_pred"], weights=w),
            "加权平均库存(件)": np.average(r["inv_pred"], weights=w),
            "缺货周次合计": r["stockout_pred"].sum(),
        },
        "经验固定（历史均值 + 历史波动）": {
            "加权服务水平": np.average(r["fill_base"], weights=w),
            "加权平均库存(件)": np.average(r["inv_base"], weights=w),
            "缺货周次合计": r["stockout_base"].sum(),
        },
        "经验固定（服务水平对齐后）": {
            "加权服务水平": fill_matched,
            "加权平均库存(件)": inv_matched,
            "缺货周次合计": np.nan,
        },
    })
    summary.attrs["z_multiplier"] = k_best
    print(f"[inventory] 经验策略 z 放大 {k_best:.1f} 倍后服务水平 {fill_matched:.1%}，"
          f"平均库存 {inv_matched:,.0f} 件")
    return r, summary


def plot_compare(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["预测驱动", "经验固定", "经验固定\n(服务水平对齐)"]
    colors = [C_MAIN, C_ALERT, "#8C8C8C"]

    vals = summary.loc["加权服务水平"].values * 100
    b1 = axes[0].bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(b1, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                     ha="center", fontsize=10)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("加权服务水平（%）")
    axes[0].set_title("服务水平：预测驱动 vs 经验固定")

    inv = summary.loc["加权平均库存(件)"].values
    b2 = axes[1].bar(labels, inv, color=colors, width=0.55)
    for b, v in zip(b2, inv):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(inv) * 0.02, f"{v:,.0f}",
                     ha="center", fontsize=10)
    axes[1].set_ylim(0, max(inv) * 1.18)
    axes[1].set_ylabel("平均在库（件）")
    k = summary.attrs.get("z_multiplier")
    axes[1].set_title("同服务水平下要压多少库存" if k else "平均库存占用")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", visible=False)
    fig.suptitle("库存策略对比：预测驱动 vs 经验固定（4 折平均，提前期 2 周）",
                 fontsize=12, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    p = FIG_DIR / "08_inventory_policy_compare.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"[inventory] 图 -> {p.name}")
    return p