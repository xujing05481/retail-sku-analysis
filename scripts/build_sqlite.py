"""把清洗后的明细装进 SQLite，并跑 sql/queries.sql 里所有查询。

用途：数据分析岗普遍要求 SQL，这个脚本让「清洗用 pandas、取数用 SQL」的分工可复现。
输出：data/processed/retail.db 与 reports/sql_results.md
"""
from __future__ import annotations

import sqlite3

import pandas as pd

from src.config import DATA_PROCESSED, REPORTS, ROOT

DB = DATA_PROCESSED / "retail.db"
SQL_FILE = ROOT / "sql" / "queries.sql"


def build() -> None:
    sales = pd.read_csv(DATA_PROCESSED / "sales_clean.csv.gz", parse_dates=["invoice_date", "month"])
    returns = pd.read_csv(DATA_PROCESSED / "returns_clean.csv.gz", parse_dates=["invoice_date", "month"])

    if DB.exists():
        DB.unlink()
    with sqlite3.connect(DB) as con:
        sales.to_sql("sales", con, index=False)
        returns.to_sql("returns", con, index=False)
        con.executescript("""
            CREATE INDEX idx_sales_month ON sales(month);
            CREATE INDEX idx_sales_sku   ON sales(stock_code);
            CREATE INDEX idx_sales_cust  ON sales(customer_id);
        """)
    print(f"[sql] 已建库 {DB} (sales {len(sales):,} 行 / returns {len(returns):,} 行)")


def run_queries() -> None:
    text = SQL_FILE.read_text(encoding="utf-8")
    # 以「-- N.」开头的编号注释切分多条查询
    blocks, buf = [], []
    for line in text.splitlines():
        if line.strip().startswith("-- ") and line.strip()[3:4].isdigit() and buf:
            blocks.append("\n".join(buf).strip())
            buf = [line]
        else:
            buf.append(line)
    blocks.append("\n".join(buf).strip())

    out = ["# SQL 查询结果（由 scripts/build_sqlite.py 自动生成）\n"]
    with sqlite3.connect(DB) as con:
        for b in blocks:
            if not b or "SELECT" not in b.upper():
                continue
            title = next((l.lstrip("- ").strip() for l in b.splitlines() if l.startswith("--")), "查询")
            df = pd.read_sql_query(b, con)
            out.append(f"## {title}\n\n{df.to_markdown(index=False)}\n")
            print(f"[sql] {title} -> {len(df)} 行")
    (REPORTS / "sql_results.md").write_text("\n".join(out), encoding="utf-8")
    print(f"[sql] 结果 -> {REPORTS / 'sql_results.md'}")


if __name__ == "__main__":
    build()
    run_queries()