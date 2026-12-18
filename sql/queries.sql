-- 说明：所有查询跑在 sqlite3 的 retail.db 上（由 scripts/build_sqlite.py 生成）
-- 表结构：
--   sales(invoice, stock_code, description, quantity, invoice_date, price,
--         customer_id, country, revenue, month)
--   returns(同上)

-- 1. 月度销售额、订单数、客单价（含环比）
WITH m AS (
    SELECT strftime('%Y-%m', month)               AS ym,
           ROUND(SUM(revenue), 2)                 AS revenue,
           COUNT(DISTINCT invoice)                AS orders,
           COUNT(DISTINCT customer_id)            AS customers
    FROM sales
    GROUP BY ym
)
SELECT ym,
       revenue,
       orders,
       ROUND(revenue / orders, 2)                 AS aov,
       ROUND(revenue / LAG(revenue) OVER (ORDER BY ym) - 1, 4) AS mom_rate
FROM m
ORDER BY ym;

-- 2. 销售额 TOP10 国家及占比（英国以外市场的机会点）
SELECT country,
       ROUND(SUM(revenue), 2)                                              AS revenue,
       ROUND(SUM(revenue) * 100.0 / (SELECT SUM(revenue) FROM sales), 2)   AS pct
FROM sales
GROUP BY country
ORDER BY revenue DESC
LIMIT 10;

-- 3. SKU 销售额 TOP20 与累计占比（帕累托）
WITH sku AS (
    SELECT stock_code,
           MAX(description) AS description,
           SUM(revenue)     AS revenue
    FROM sales
    GROUP BY stock_code
)
SELECT stock_code, description, ROUND(revenue, 2) AS revenue,
       ROUND(revenue * 100.0 / SUM(revenue) OVER (), 2)                        AS pct,
       ROUND(SUM(revenue) OVER (ORDER BY revenue DESC) * 100.0
             / SUM(revenue) OVER (), 2)                                        AS cum_pct
FROM sku
ORDER BY revenue DESC
LIMIT 20;

-- 4. 月度退货率（退货金额 / 销售额）
WITH s AS (SELECT strftime('%Y-%m', month) AS ym, SUM(revenue) AS rev
           FROM sales GROUP BY ym),
     r AS (SELECT strftime('%Y-%m', month) AS ym, SUM(revenue) AS ret
           FROM returns GROUP BY ym)
SELECT s.ym,
       ROUND(s.rev, 2)                  AS revenue,
       ROUND(COALESCE(r.ret, 0), 2)     AS return_amount,
       ROUND(COALESCE(r.ret, 0) * 100.0 / s.rev, 2) AS return_rate_pct
FROM s LEFT JOIN r USING (ym)
ORDER BY s.ym;

-- 5. 客户 RFM 原始指标（分层在 Python 里打分）
WITH snap AS (SELECT MAX(invoice_date) AS d FROM sales)
SELECT customer_id,
       CAST(julianday((SELECT d FROM snap)) - julianday(MAX(invoice_date)) AS INT) AS recency,
       COUNT(DISTINCT invoice)                                                     AS frequency,
       ROUND(SUM(revenue), 2)                                                     AS monetary
FROM sales
WHERE customer_id IS NOT NULL
GROUP BY customer_id
ORDER BY monetary DESC
LIMIT 20;

-- 6. 单笔订单金额分布：看大客户依赖度
WITH inv AS (SELECT invoice, SUM(revenue) AS amount FROM sales GROUP BY invoice)
SELECT CASE WHEN amount < 100   THEN '0-100'
            WHEN amount < 500   THEN '100-500'
            WHEN amount < 1000  THEN '500-1000'
            WHEN amount < 5000  THEN '1000-5000'
            ELSE '5000+' END            AS bucket,
       COUNT(*)                          AS orders,
       ROUND(SUM(amount), 2)             AS revenue
FROM inv
GROUP BY bucket
ORDER BY revenue DESC;