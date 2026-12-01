from pathlib import Path
import duckdb

# 自动定位项目根目录：payment-fraud-privacy-risk
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

txn_csv = RAW_DIR / "train_transaction.csv"
id_csv = RAW_DIR / "train_identity.csv"

# 启动前先核查文件是否存在
for f in (txn_csv, id_csv):
    if not f.exists():
        raise FileNotFoundError(f"未找到数据文件，请确认已放入该路径: {f}")

db_path = PROCESSED_DIR / "fraud_risk.duckdb"
con = duckdb.connect(str(db_path))

# 1. 将两张 CSV 持久化为数据库物理表
print(f"项目根目录: {BASE_DIR}")
print("正在导入交易主表与设备身份副表...")
con.execute(f"""
    CREATE OR REPLACE TABLE raw_transaction AS
    SELECT * FROM read_csv_auto('{txn_csv.as_posix()}');
""")
con.execute(f"""
    CREATE OR REPLACE TABLE raw_identity AS
    SELECT * FROM read_csv_auto('{id_csv.as_posix()}');
""")
print("数据入库完成！\n")

# 2. 业务基线 SQL 1：大盘交易规模、欺诈率与资金资损占比
print("=== [核查 1] 大盘业务基线 ===")
q1 = """
SELECT
    COUNT(*) AS total_txns,
    SUM(isFraud) AS fraud_txns,
    ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(TransactionAmt), 2) AS total_amt,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END) * 100.0 / SUM(TransactionAmt), 3) AS fraud_amt_ratio_pct,
    ROUND(AVG(CASE WHEN isFraud = 0 THEN TransactionAmt END), 2) AS avg_normal_amt,
    ROUND(AVG(CASE WHEN isFraud = 1 THEN TransactionAmt END), 2) AS avg_fraud_amt
FROM raw_transaction;
"""
print(con.execute(q1).df().to_string(index=False), "\n")

# 3. 业务基线 SQL 2：时间跨度检查（TransactionDT 为相对秒数，用于后续 OOT 切分）
print("=== [核查 2] 时间跨度与按月分布 ===")
q2 = """
SELECT
    CAST(FLOOR((TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) AS approx_month,
    COUNT(*) AS txns,
    SUM(isFraud) AS frauds,
    ROUND(AVG(isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_amt
FROM raw_transaction
GROUP BY 1
ORDER BY 1;
"""
print(con.execute(q2).df().to_string(index=False), "\n")

# 4. 业务基线 SQL 3：多表关联覆盖率（验证“外部设备/身份表缺失”与欺诈风险的关系）
print("=== [核查 3] 交易主表关联外部设备表情况 ===")
q3 = """
SELECT
    CASE WHEN i.TransactionID IS NOT NULL THEN '有外部身份/设备信息' ELSE '无外部身份/设备信息' END AS identity_status,
    COUNT(*) AS txns,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS txn_share_pct,
    SUM(t.isFraud) AS frauds,
    ROUND(AVG(t.isFraud) * 100, 3) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN t.isFraud = 1 THEN t.TransactionAmt ELSE 0 END), 2) AS fraud_amt
FROM raw_transaction t
LEFT JOIN raw_identity i
    ON t.TransactionID = i.TransactionID
GROUP BY 1;
"""
print(con.execute(q3).df().to_string(index=False), "\n")

con.close()