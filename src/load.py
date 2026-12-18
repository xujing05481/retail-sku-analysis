"""数据获取：从 UCI 机器学习库下载 Online Retail II 原始数据。

数据来源：UCI Machine Learning Repository, ID 502（CC BY 4.0）
一份英国线上零售商的 2009-12-01 ~ 2011-12-09 交易流水，含发票号、SKU、
数量、单价、客户 ID、国家，退货以负数量 / C 开头发票号表示。
"""
from __future__ import annotations

import urllib.request
import zipfile

import pandas as pd

from .config import DATA_RAW

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_PATH = DATA_RAW / "online_retail_ii.zip"
XLSX_PATH = DATA_RAW / "online_retail_II.xlsx"

COLUMN_MAP = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def download(force: bool = False) -> None:
    """下载并解压原始数据（约 45MB xlsx）。"""
    if XLSX_PATH.exists() and not force:
        print(f"[load] 原始文件已存在：{XLSX_PATH}")
        return
    print(f"[load] 下载 {URL}")
    urllib.request.urlretrieve(URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(DATA_RAW)
    print(f"[load] 已解压到 {DATA_RAW}")


def load_raw() -> pd.DataFrame:
    """读取两个年度 sheet 并纵向合并。"""
    sheets = pd.read_excel(XLSX_PATH, sheet_name=None)
    frames = []
    for name, sdf in sheets.items():
        sdf = sdf.copy()
        sdf["source_sheet"] = name
        frames.append(sdf)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns=COLUMN_MAP)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    print(f"[load] 原始记录 {len(df):,} 行，时间范围 "
          f"{df.invoice_date.min():%Y-%m-%d} ~ {df.invoice_date.max():%Y-%m-%d}")
    return df


if __name__ == "__main__":
    download()
    print(load_raw().head())