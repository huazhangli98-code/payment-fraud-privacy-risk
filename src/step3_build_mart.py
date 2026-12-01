from pathlib import Path
import time
import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "fraud_risk.duckdb"
SQL_PATH = BASE_DIR / "sql" / "step3_feature_mart.sql"


def main():
    t0 = time.time()
    con = duckdb.connect(str(DB_PATH))

    print("正在执行 SQL 构建防泄露特征宽表 mart_fraud_features ...")
    sql_text = SQL_PATH.read_text(encoding="utf-8")
    con.execute(sql_text)
    print(f"特征宽表构建完成！耗时: {time.time() - t0:.2f} 秒\n")

    # 验收 1：核查总行数、列数与 train / val / oot 切分分布
    col_cnt = con.execute("SELECT COUNT(*) FROM pragma_table_info('mart_fraud_features')").fetchone()[0]
    print(f"=== [验收 1] 宽表规模: 总列数 = {col_cnt} | 数据集时序切分分布 ===")
    q_split = """
    SELECT
        dataset_split,
        MIN(approx_month) AS min_month,
        MAX(approx_month) AS max_month,
        COUNT(*) AS txns,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS share_pct,
        SUM(isFraud) AS frauds,
        ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
        ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
    FROM mart_fraud_features
    GROUP BY 1
    ORDER BY min_month;
    """
    print(con.execute(q_split).df().to_string(index=False), "\n")

    # 验收 2：复验细粒度实体 uid_proxy 是否修复了 H1 高频回落问题（仅限训练集）
    print("=== [验收 2] 细粒度实体 uid_proxy 1小时滑窗频次复验（训练集） ===")
    q_h1_fix = """
    SELECT
        CASE
            WHEN feat_uid_txn_cnt_1h = 1 THEN '1_单笔(1次)'
            WHEN feat_uid_txn_cnt_1h = 2 THEN '2_低频(2次)'
            WHEN feat_uid_txn_cnt_1h BETWEEN 3 AND 5 THEN '3_中频(3-5次)'
            ELSE '4_高频(6次及以上)'
        END AS uid_velocity_1h,
        COUNT(*) AS txns,
        SUM(isFraud) AS frauds,
        ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
        ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
    FROM mart_fraud_features
    WHERE dataset_split = 'train'
    GROUP BY 1
    ORDER BY 1;
    """
    print(con.execute(q_h1_fix).df().to_string(index=False), "\n")

    # 验收 3：核查新衍生特征 feat_is_fx_amt（非整分/跨境汇率折算金额）的风险信号
    print("=== [验收 3] 金额小数位特征 feat_is_fx_amt 风险区分度（训练集） ===")
    q_fx = """
    SELECT
        CASE WHEN feat_is_fx_amt = 1 THEN '非整分金额(疑似跨境/外币折算)' ELSE '常规整分金额' END AS amt_type,
        COUNT(*) AS txns,
        SUM(isFraud) AS frauds,
        ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
        ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
    FROM mart_fraud_features
    WHERE dataset_split = 'train'
    GROUP BY 1
    ORDER BY fraud_rate_pct DESC;
    """
    print(con.execute(q_fx).df().to_string(index=False), "\n")

    con.close()


if __name__ == "__main__":
    main()