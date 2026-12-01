-- =========================================================================
-- Step 3: 基于假设验证结论构建防泄露风控特征宽表 (mart_fraud_features)
-- 原则：
--   1. 所有时序窗口严格仅使用历史记录 (PRECEDING)，杜绝未来信息泄露
--   2. 引入细粒度实体 uid_proxy，解决 H1 中粗粒度卡 BIN 高频稀释问题
--   3. 引入分渠道相对金额偏离度与小数位特征，解决金额分布辛普森悖论
--   4. 保留原始交易主表与外部身份表全部字段，支撑第 3 周跨机构隐私实验
-- =========================================================================

CREATE OR REPLACE TABLE mart_fraud_features AS
WITH base AS (
    SELECT
        t.*,
        i.* EXCLUDE (TransactionID),

        -- 1. 时间切片与严格 OOT 划分标签
        CAST(FLOOR((t.TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) AS approx_month,
        CASE
            WHEN CAST(FLOOR((t.TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4 THEN 'train'
            WHEN CAST(FLOOR((t.TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) = 5 THEN 'val'
            ELSE 'oot'
        END AS dataset_split,

        -- 2. 外部表关联标记（用于分场景与跨机构实验）
        CASE WHEN i.TransactionID IS NOT NULL THEN 1 ELSE 0 END AS feat_has_identity,

        -- 3. 时段特征（源自 H3A）
        CAST(FLOOR((t.TransactionDT % 86400) / 3600) AS INT) AS feat_txn_hour,
        CAST(FLOOR(t.TransactionDT / 86400) % 7 AS INT) AS feat_txn_dow,
        CASE
            WHEN CAST(FLOOR((t.TransactionDT % 86400) / 3600) AS INT) BETWEEN 4 AND 11 THEN 1
            ELSE 0
        END AS feat_is_offpeak_04_11,

        -- 4. 金额细粒度结构特征（源自辛普森悖论：非整分金额常对应跨境外币折算）
        ROUND(t.TransactionAmt - FLOOR(t.TransactionAmt), 4) AS feat_amt_decimal,
        CASE
            WHEN ABS((t.TransactionAmt * 100) - ROUND(t.TransactionAmt * 100)) > 1e-4 THEN 1
            ELSE 0
        END AS feat_is_fx_amt,

        -- 5. 邮箱匹配风险特征（源自 H4B 黄金反转）
        CASE
            WHEN t.P_emaildomain IS NULL AND t.R_emaildomain IS NULL THEN 0
            WHEN t.R_emaildomain IS NULL THEN 1
            WHEN t.P_emaildomain = t.R_emaildomain THEN 3  -- 最高危：买卖同域
            ELSE 2
        END AS feat_email_match_code,

        -- 6. 细粒度用户实体代理（修复 H1 粗粒度 card_proxy 稀释问题）
        CONCAT_WS('_',
            COALESCE(CAST(t.card1 AS VARCHAR), 'NA'),
            COALESCE(CAST(t.card2 AS VARCHAR), 'NA'),
            COALESCE(CAST(t.addr1 AS VARCHAR), 'NA'),
            COALESCE(t.P_emaildomain, 'NA')
        ) AS uid_proxy

    FROM raw_transaction t
    LEFT JOIN raw_identity i
        ON t.TransactionID = i.TransactionID
),
window_feats AS (
    SELECT
        b.*,

        -- [窗口 1] 细粒度实体 1 小时 / 24 小时短时滑窗频次与累计金额（防试卡套现）
        COUNT(*) OVER (
            PARTITION BY uid_proxy
            ORDER BY TransactionDT
            RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW
        ) AS feat_uid_txn_cnt_1h,

        COUNT(*) OVER (
            PARTITION BY uid_proxy
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW
        ) AS feat_uid_txn_cnt_24h,

        SUM(TransactionAmt) OVER (
            PARTITION BY uid_proxy
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW
        ) AS feat_uid_amt_sum_24h,

        -- [窗口 2] 距离该实体上一笔交易的时间间隔（秒），首笔置为 -1
        COALESCE(
            TransactionDT - LAG(TransactionDT) OVER (
                PARTITION BY uid_proxy
                ORDER BY TransactionDT, TransactionID
            ),
            -1
        ) AS feat_uid_sec_since_prev,

        -- [窗口 3] 严格历史消费均值与笔数（不含当前行，防目标/自我泄露）
        COUNT(*) OVER (
            PARTITION BY uid_proxy
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS feat_uid_prev_cnt,

        AVG(TransactionAmt) OVER (
            PARTITION BY uid_proxy
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS feat_uid_prev_avg_amt,

        -- [窗口 4] 严格历史同渠道均值（解决 H2 & 辛普森悖论）
        AVG(TransactionAmt) OVER (
            PARTITION BY ProductCD
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS feat_prod_prev_avg_amt

    FROM base b
)
SELECT
    w.* EXCLUDE (uid_proxy),

    -- 7. 衍生相对偏离度比率特征
    CASE
        WHEN feat_uid_prev_avg_amt IS NULL OR feat_uid_prev_avg_amt = 0 THEN -1.0
        ELSE ROUND(TransactionAmt / feat_uid_prev_avg_amt, 4)
    END AS feat_amt_to_uid_hist_ratio,

    CASE
        WHEN feat_prod_prev_avg_amt IS NULL OR feat_prod_prev_avg_amt = 0 THEN -1.0
        ELSE ROUND(TransactionAmt / feat_prod_prev_avg_amt, 4)
    END AS feat_amt_to_prod_hist_ratio,

    -- 单笔金额占该实体近 24 小时总金额比例
    ROUND(TransactionAmt / NULLIF(feat_uid_amt_sum_24h, 0), 4) AS feat_amt_share_24h

FROM window_feats w;