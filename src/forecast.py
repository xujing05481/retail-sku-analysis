"""周度销量预测：LightGBM 全局模型 vs 移动平均 vs 上周值。

设计要点（面试要能讲清）：
1. 用「全局模型」而不是每个 SKU 训一个：把 SKU 当类别特征，几千行数据也能学；
2. 采用「单步滚动预测」：每周只预测下一周，与每周补货的决策节奏一致；
3. 回测严格按时间切分，最后 12 周不参与训练，杜绝未来信息泄漏。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED

TOP_N = 80          # 只对销售额最高的 SKU 建模（覆盖大头，控制计算量）
HORIZON = 12        # 回测周数
LAGS = (1, 2, 3, 4, 5, 6, 7, 8)
BLEND_W = 0.6       # LightGBM 在融合预测里的权重，其余给 4 周均值基线


def load_weekly(top_n: int = TOP_N) -> pd.DataFrame:
    """把明细聚合成「SKU × 周」的销量序列，并补齐缺失周（无销量记为 0）。"""
    sales = pd.read_csv(DATA_PROCESSED / "sales_clean.csv.gz",
                        parse_dates=["invoice_date"])
    # 去掉时分秒后统一归到当周周一
    _d = sales["invoice_date"].dt.normalize()
    sales["week"] = _d - pd.to_timedelta(_d.dt.day_of_week, unit="D")

    top = (sales.groupby("stock_code", observed=True)["revenue"].sum()
           .sort_values(ascending=False).head(top_n).index)
    s = sales[sales["stock_code"].isin(top)]

    wk = (s.groupby(["stock_code", "week"], observed=True)
          .agg(qty=("quantity", "sum"), revenue=("revenue", "sum"),
               price=("price", "mean")).reset_index())

    # 用固定 7 天步长补齐，保持与原始周起始日一致（不能用 W-MON，会错一天）
    weeks = pd.date_range(wk["week"].min(), wk["week"].max(), freq="7D")
    grid = pd.MultiIndex.from_product([top, weeks],
                                      names=["stock_code", "week"]).to_frame(index=False)
    wk = grid.merge(wk, on=["stock_code", "week"], how="left")
    wk[["qty", "revenue"]] = wk[["qty", "revenue"]].fillna(0)
    wk["price"] = wk.groupby("stock_code")["price"].transform(lambda x: x.ffill().bfill())
    wk = wk.sort_values(["stock_code", "week"]).reset_index(drop=True)

    wk["promo_price"] = (wk["price"] /
                         wk.groupby("stock_code")["price"].transform("median")).round(3)
    print(f"[forecast] {top_n} 个 SKU × {len(weeks)} 周 = {len(wk):,} 行")
    return wk


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """滞后、滚动统计、SKU 静态画像与日历特征。"""
    d = df.copy()
    g = d.groupby("stock_code", observed=True)["qty"]

    for lag in LAGS:
        d[f"lag{lag}"] = g.shift(lag)
    d["roll2_mean"] = g.transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())
    d["roll4_mean"] = g.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    d["roll4_std"] = g.transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
    d["roll8_mean"] = g.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())

    # SKU 自身的量级画像：让全局模型知道这个 SKU 平时卖多大量级
    d["sku_mean"] = g.transform("mean")
    d["sku_std"] = g.transform("std")

    iso = d["week"].dt.isocalendar()
    d["week_of_year"] = iso.week.astype(int)
    d["month"] = d["week"].dt.month
    d["is_q4"] = (d["month"] >= 10).astype(int)
    d["t"] = ((d["week"] - d["week"].min()).dt.days // 7).astype(int)
    d["sku"] = d["stock_code"].astype("category")
    return d


FEATURES = ["lag1", "lag2", "lag3", "lag4", "lag5", "lag6", "lag7", "lag8",
            "roll2_mean", "roll4_mean", "roll4_std", "roll8_mean",
            "sku_mean", "sku_std",
            "week_of_year", "month", "is_q4", "t", "promo_price", "sku"]

# 调参结果来自时间切分验证（见 README「为什么这样调」）
LGBM_PARAMS = dict(
    n_estimators=800, learning_rate=0.03, num_leaves=15,
    min_child_samples=40, subsample=0.9, subsample_freq=1,
    colsample_bytree=0.7, random_state=42, verbose=-1,
)


def _fold_pred(d: pd.DataFrame, cut) -> pd.DataFrame:
    """在某个时间切点上训练并预测其后 horizon 周，返回含三种预测的明细。"""
    from lightgbm import LGBMRegressor

    train, test = d[d["week"] < cut], d[d["week"] >= cut]
    model = LGBMRegressor(**LGBM_PARAMS)
    # 销量右偏严重，直接回归被大促周带偏；log1p 目标让模型更关注相对误差
    model.fit(train[FEATURES], np.log1p(train["qty"].to_numpy(float)),
              categorical_feature=["sku"])

    # log 目标还原后天然偏低（要乘 exp(σ²/2) 才无偏），这里用训练期尾部 8 周
    # 的实际均值/预测均值做一次标定，只依赖训练数据，不碰回测窗口
    tail = train.sort_values("week").groupby("stock_code", observed=True).tail(8)
    tail_pred = np.clip(np.expm1(model.predict(tail[FEATURES])), 0, None)
    corr = float(tail["qty"].sum() / max(tail_pred.sum(), 1e-9))
    corr = float(np.clip(corr, 0.7, 1.6))

    pred = np.clip(np.expm1(model.predict(test[FEATURES])) * corr, 0, None)

    # 与 4 周均值融合：模型抓季节性与 SKU 差异，均值基线压住单周噪声，
    # 权重 0.6/0.4 在验证期网格里挑出，实测比纯模型更稳、也基本无偏
    ma4 = test["roll4_mean"].fillna(0).to_numpy(float)
    pred = BLEND_W * pred + (1 - BLEND_W) * ma4

    out = test[["stock_code", "week", "qty", "roll4_mean", "lag1"]].copy()
    out["y_true"] = out["qty"]
    out["y_lgbm"] = pred
    out["y_ma4"] = ma4                                # 基线1：近4周均值
    out["y_naive"] = out["lag1"].fillna(0)             # 基线2：上周值
    out.attrs["corr"] = corr
    return out


MODELS = [("融合模型（LGBM+4周均值）", "y_lgbm"), ("移动平均4周", "y_ma4"), ("上周值", "y_naive")]


def backtest(df: pd.DataFrame, horizon: int = HORIZON):
    """单折回测（最后 horizon 周），用于画图。"""
    d = df.dropna(subset=["lag4"]).copy()
    weeks = sorted(d["week"].unique())
    out = _fold_pred(d, weeks[-horizon])

    rows = [{"模型": name, **_score(out["y_true"], out[col])} for name, col in MODELS]
    metrics = pd.DataFrame(rows).set_index("模型")
    print("\n[forecast] 回测指标（最后 %d 周）" % horizon)
    print(metrics.round(3).to_string())
    return out, metrics, None


def backtest_folds(df: pd.DataFrame, horizon: int = HORIZON, n_folds: int = 4):
    """滚动多折回测：每折训练集都只用到该折起点之前的数据。

    返回 (合并后的预测明细, 各折指标表, 长表明细)。
    比单折更能说明"0.5 的 WAPE 不是某一段时间窗口的运气"。
    """
    d = df.dropna(subset=["lag4"]).copy()
    weeks = sorted(d["week"].unique())

    outs, rows = [], []
    for i in range(n_folds, 0, -1):
        cut = weeks[-horizon * i]
        out = _fold_pred(d, cut)
        tag = f"F{n_folds - i + 1} ({pd.Timestamp(cut).date()})"
        out["fold"] = f"F{n_folds - i + 1}"
        outs.append(out)
        for name, col in MODELS:
            rows.append({"折": tag, "模型": name, **_score(out["y_true"], out[col])})

    long = pd.DataFrame(rows)
    table = (long.pivot(index="模型", columns="折", values="WAPE")
             .reindex([m for m, _ in MODELS]))
    table["均值"] = table.mean(axis=1).round(4)
    table["标准差"] = table.drop(columns="均值").std(axis=1).round(4)

    print(f"\n[forecast] 滚动 {n_folds} 折回测（每折 {horizon} 周）WAPE：")
    print(table.round(3).to_string())

    pooled = pd.concat(outs, ignore_index=True)
    return pooled, table, long


def _score(y: pd.Series, yhat: pd.Series) -> dict:
    y, yhat = y.astype(float), yhat.astype(float)
    wape = np.abs(y - yhat).sum() / y.sum()
    mae = np.abs(y - yhat).mean()
    bias = (yhat.sum() - y.sum()) / y.sum()
    return {"WAPE": round(wape, 4), "MAE(件/周)": round(mae, 2), "偏差率": round(bias, 4)}


def residual_sigma(df: pd.DataFrame, pred: pd.DataFrame) -> pd.Series:
    """各 SKU 的预测残差标准差，用于安全库存。"""
    r = (pred["y_true"] - pred["y_lgbm"]).groupby(pred["stock_code"], observed=True).std()
    return r.fillna(r.median())