"""一键跑预测与库存仿真：python -m scripts.run_forecast"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import forecast, inventory
from src.config import DATA_PROCESSED, FIG_DIR, REPORTS
from src.plots import _style  # 复用统一字体与坐标轴风格

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_forecast(pred: pd.DataFrame, top_k: int = 3):
    """挑需求量最大的几个 SKU，画预测 vs 实际。"""
    top = pred.groupby("stock_code", observed=True)["y_true"].sum().nlargest(top_k).index
    fig, axes = plt.subplots(1, top_k, figsize=(4.2 * top_k, 3.6), squeeze=False)
    for ax, sku in zip(axes[0], top):
        g = pred[pred["stock_code"] == sku].sort_values("week")
        ax.plot(g["week"], g["y_true"], color="#333333", lw=1.8, marker="o", ms=3, label="实际")
        ax.plot(g["week"], g["y_lgbm"], color="#2E5E8C", lw=1.8, ls="--", label="融合预测")
        ax.plot(g["week"], g["y_ma4"], color="#C0504D", lw=1.2, ls=":", label="4周均值")
        ax.set_title(f"{sku}", fontsize=11)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        _style(ax)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("回测期（最后 12 周）销量预测对比：融合模型 vs 4 周均值基线",
                 fontsize=13, x=0.02, ha="left")
    fig.subplots_adjust(top=0.82)
    fig.tight_layout()
    p = FIG_DIR / "07_forecast_vs_actual.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"[forecast] 图 -> {p.name}")


def main() -> None:
    wk = forecast.load_weekly()
    feat = forecast.add_features(wk)

    # 1) 单折回测（最后 12 周）用于画图，看清具体曲线
    pred, metrics, _ = forecast.backtest(feat)
    plot_forecast(pred)

    # 2) 滚动 4 折回测，验证 0.5 左右的 WAPE 不是单窗口的运气
    pooled, fold_table, fold_long = forecast.backtest_folds(feat)

    # 3) 库存仿真：逐折分别仿真（每折只用该折之前的数据当历史基准），再对 4 折取平均
    summaries, per_skus = [], []
    for f, g in pooled.groupby("fold"):
        hist_f = feat[(feat["week"] < g["week"].min()) & feat["lag4"].notna()]
        per_sku_f, s_f = inventory.compare_policies(g, hist_f)
        per_skus.append(per_sku_f.assign(fold=f))
        summaries.append(s_f)
    LABELS = ["加权服务水平", "加权平均库存(件)", "缺货周次合计"]
    mean_vals = np.mean([[s.loc[l].to_numpy(float) for l in LABELS] for s in summaries], axis=0)
    summary = pd.DataFrame(
        {c: mean_vals[:, i] for i, c in enumerate(summaries[0].columns)}, index=LABELS)
    summary.attrs["z_multiplier"] = float(np.mean([s.attrs.get("z_multiplier", np.nan)
                                                  for s in summaries]))
    print("\n[inventory] 4 折平均后的策略对比：")
    print(summary.round(3).to_string())
    inventory.plot_compare(summary)
    per_sku = pd.concat(per_skus, axis=0)

    pooled.to_csv(DATA_PROCESSED / "f_forecast_backtest.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(DATA_PROCESSED / "f_forecast_metrics.csv", encoding="utf-8-sig")
    fold_table.to_csv(DATA_PROCESSED / "f_forecast_folds.csv", encoding="utf-8-sig")
    per_sku.to_csv(DATA_PROCESSED / "f_inventory_per_sku.csv", encoding="utf-8-sig")
    summary.to_csv(DATA_PROCESSED / "f_inventory_summary.csv", encoding="utf-8-sig")

    md = ["# 预测与库存策略结果（自动生成）\n",
          "## 单折回测（最后 12 周，用于画图）\n",
          metrics.to_markdown(), "\n",
          "> WAPE = 绝对误差合计 / 实际销量合计；MAE 为每周每 SKU 平均绝对误差；偏差率 > 0 表示系统性高估。\n",
          "\n## 滚动 4 折回测（每折 12 周，训练集只用到该折起点之前）\n",
          fold_table.to_markdown(), "\n",
          "> 折内日期为该折测试窗口的起始周（周一）；均值与标准差在 4 折之间计算。\n",
          "\n## 库存策略对比（4 折分别仿真后取平均；LT=2 周，目标服务水平 95%，z=1.65）\n",
          summary.to_markdown(), "\n",
          f"> 「服务水平对齐」= 把经验固定策略的安全库存系数放大（各折平均 {summary.attrs.get('z_multiplier', float('nan')):.1f} 倍），"
          "使其服务水平追平预测驱动策略后的库存占用，用来回答「同样的服务水平下能省多少库存」。\n"]
    (REPORTS / "forecast_results.md").write_text("\n".join(md), encoding="utf-8")

    print("\n===== 库存策略对比 =====")
    print(summary.round(3).to_string())
    print(f"\n[forecast] 结果 -> {REPORTS / 'forecast_results.md'}")


if __name__ == "__main__":
    main()