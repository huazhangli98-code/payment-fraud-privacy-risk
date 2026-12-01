-- === H1_VELOCITY_1H ===
-- 假设 1：同一卡片在 1 小时滑动窗口内的交易频次与欺诈率关系（仅限训练集 1-4 月）
WITH train_base AS (
    SELECT
        TransactionID,
        isFraud,
        TransactionDT,
        TransactionAmt,
        CONCAT_WS('_',
            COALESCE(CAST(card1 AS VARCHAR), 'NA'),
            COALESCE(CAST(card2 AS VARCHAR), 'NA'),
            COALESCE(CAST(card3 AS VARCHAR), 'NA'),
            COALESCE(CAST(card5 AS VARCHAR), 'NA')
        ) AS card_proxy
    FROM raw_transaction
    WHERE CAST(FLOOR((TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
),
velocity_calc AS (
    SELECT
        isFraud,
        TransactionAmt,
        COUNT(*) OVER (
            PARTITION BY card_proxy
            ORDER BY TransactionDT
            RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW
        ) AS txn_cnt_1h
    FROM train_base
)
SELECT
    CASE
        WHEN txn_cnt_1h = 1 THEN '1_单笔(1次)'
        WHEN txn_cnt_1h = 2 THEN '2_低频(2次)'
        WHEN txn_cnt_1h BETWEEN 3 AND 5 THEN '3_中频(3-5次)'
        ELSE '4_高频(6次及以上)'
    END AS velocity_bucket,
    COUNT(*) AS txns,
    SUM(isFraud) AS frauds,
    ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
FROM velocity_calc
GROUP BY 1
ORDER BY 1;

-- === H2_PRODUCT_CHANNEL ===
-- 假设 2：业务渠道 (ProductCD) × 外部身份覆盖情况的“量价背离”拆解
WITH train_joined AS (
    SELECT
        t.ProductCD,
        CASE WHEN i.TransactionID IS NOT NULL THEN '有设备表' ELSE '无设备表' END AS has_identity,
        t.isFraud,
        t.TransactionAmt
    FROM raw_transaction t
    LEFT JOIN raw_identity i ON t.TransactionID = i.TransactionID
    WHERE CAST(FLOOR((t.TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
)
SELECT
    ProductCD,
    has_identity,
    COUNT(*) AS txns,
    SUM(isFraud) AS frauds,
    ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt,
    ROUND(AVG(CASE WHEN isFraud = 1 THEN TransactionAmt END), 2) AS avg_fraud_amt
FROM train_joined
GROUP BY 1, 2
ORDER BY fraud_amt DESC;

-- === H3A_TIME_BLOCK ===
-- 假设 3A：一天内不同时间段（相对秒数映射 24 小时）的欺诈率波动
WITH train_time AS (
    SELECT
        CAST(FLOOR((TransactionDT % 86400) / 3600) AS INT) AS txn_hour,
        isFraud,
        TransactionAmt
    FROM raw_transaction
    WHERE CAST(FLOOR((TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
)
SELECT
    CASE
        WHEN txn_hour BETWEEN 0 AND 3 THEN '1_00-03时'
        WHEN txn_hour BETWEEN 4 AND 7 THEN '2_04-07时'
        WHEN txn_hour BETWEEN 8 AND 11 THEN '3_08-11时'
        WHEN txn_hour BETWEEN 12 AND 15 THEN '4_12-15时'
        WHEN txn_hour BETWEEN 16 AND 19 THEN '5_16-19时'
        ELSE '6_20-23时'
    END AS hour_block,
    COUNT(*) AS txns,
    SUM(isFraud) AS frauds,
    ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
FROM train_time
GROUP BY 1
ORDER BY 1;

-- === H3B_AMT_DEVIATION ===
-- 假设 3B：单笔金额相对该卡【过往历史均值】的偏离度（严格防未来信息泄露）
WITH train_base AS (
    SELECT
        TransactionID,
        isFraud,
        TransactionDT,
        TransactionAmt,
        CONCAT_WS('_',
            COALESCE(CAST(card1 AS VARCHAR), 'NA'),
            COALESCE(CAST(card2 AS VARCHAR), 'NA'),
            COALESCE(CAST(card3 AS VARCHAR), 'NA'),
            COALESCE(CAST(card5 AS VARCHAR), 'NA')
        ) AS card_proxy
    FROM raw_transaction
    WHERE CAST(FLOOR((TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
),
amt_hist AS (
    SELECT
        isFraud,
        TransactionAmt,
        AVG(TransactionAmt) OVER (
            PARTITION BY card_proxy
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prev_avg_amt
    FROM train_base
)
SELECT
    CASE
        WHEN prev_avg_amt IS NULL THEN '1_该卡首笔交易'
        WHEN TransactionAmt / NULLIF(prev_avg_amt, 0) < 0.5 THEN '2_低于历史均值50%'
        WHEN TransactionAmt / NULLIF(prev_avg_amt, 0) <= 2.0 THEN '3_正常波动(0.5x-2x)'
        ELSE '4_高于历史均值2倍以上'
    END AS amt_dev_bucket,
    COUNT(*) AS txns,
    SUM(isFraud) AS frauds,
    ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
FROM amt_hist
GROUP BY 1
ORDER BY 1;

-- === H4A_DEVICE_TYPE ===
-- 假设 4A：外部设备类型（移动端 vs 桌面端）的风险区分度
SELECT
    COALESCE(i.DeviceType, '无外部设备记录') AS device_type,
    COUNT(*) AS txns,
    SUM(t.isFraud) AS frauds,
    ROUND(AVG(t.isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN t.isFraud = 1 THEN t.TransactionAmt ELSE 0 END), 2) AS fraud_amt
FROM raw_transaction t
LEFT JOIN raw_identity i ON t.TransactionID = i.TransactionID
WHERE CAST(FLOOR((t.TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
GROUP BY 1
ORDER BY fraud_rate_pct DESC;

-- === H4B_EMAIL_MATCH ===
-- 假设 4B：买方邮箱与收方邮箱域名一致性/缺失模式的风险区分度
SELECT
    CASE
        WHEN P_emaildomain IS NULL AND R_emaildomain IS NULL THEN '1_买卖邮箱均缺失'
        WHEN R_emaildomain IS NULL THEN '2_仅买方邮箱(传统无收方)'
        WHEN P_emaildomain = R_emaildomain THEN '3_买卖邮箱域名一致'
        ELSE '4_买卖邮箱域名不一致'
    END AS email_match_status,
    COUNT(*) AS txns,
    SUM(isFraud) AS frauds,
    ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
FROM raw_transaction
WHERE CAST(FLOOR((TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
GROUP BY 1
ORDER BY fraud_rate_pct DESC;