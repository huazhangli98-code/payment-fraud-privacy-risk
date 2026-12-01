from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "fraud_risk.duckdb"
SQL_PATH = BASE_DIR / "sql" / "step2_hypotheses.sql"


def load_sql_queries(sql_path: Path) -> dict[str, str]:
    text = sql_path.read_text(encoding="utf-8")
    queries = {}
    current_name = None
    buffer = []
    for line in text.splitlines():
        if line.strip().startswith("-- ===") and line.strip().endswith("==="):
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = line.strip().replace("-- ===", "").replace("===", "").strip()
            buffer = []
        else:
            buffer.append(line)
    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()
    return queries


def evaluate_hypothesis(name: str, df: pd.DataFrame, base_fraud_rate: float):
    df = df.copy()
    df["lift"] = (df["fraud_rate_pct"] / (base_fraud_rate * 100)).round(2)

    # 卡方独立性检验（欺诈 vs 非欺诈）
    contingency = np.column_stack([df["frauds"], df["txns"] - df["frauds"]])
    chi2, p_val, dof, _ = chi2_contingency(contingency)

    print(f"================ [{name}] ================")
    print(df.to_string(index=False))
    p_str = "< 1e-16 (极显著)" if p_val < 1e-16 else f"{p_val:.4e}"
    print(f"--> 卡方统计量 chi2 = {chi2:.2f}, dof = {dof}, p-value = {p_str}\n")


def main():
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # 计算训练集（1-4月）基线欺诈率
    base_rate = con.execute("""
        SELECT AVG(isFraud)
        FROM raw_transaction
        WHERE CAST(FLOOR((TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
    """).fetchone()[0]
    print(f"训练集（第 1-4 个月）基准欺诈率: {base_rate * 100:.3f}%\n")

    queries = load_sql_queries(SQL_PATH)
    for name, sql in queries.items():
        df = con.execute(sql).df()
        evaluate_hypothesis(name, df, base_rate)

    # 补充检验：欺诈交易与正常交易金额分布差异（Mann-Whitney U 检验）
    amt_df = con.execute("""
        SELECT isFraud, TransactionAmt
        FROM raw_transaction
        WHERE CAST(FLOOR((TransactionDT - 86400) / (86400 * 30)) + 1 AS INT) <= 4
    """).df()
    normal_amt = amt_df.loc[amt_df["isFraud"] == 0, "TransactionAmt"]
    fraud_amt = amt_df.loc[amt_df["isFraud"] == 1, "TransactionAmt"]
    stat, p_val = mannwhitneyu(fraud_amt, normal_amt, alternative="two-sided")
    print("================ [金额分布 Mann-Whitney U 检验] ================")
    print(f"正常交易中位数: {normal_amt.median():.2f} | 欺诈交易中位数: {fraud_amt.median():.2f}")
    print(f"正常交易均值:   {normal_amt.mean():.2f} | 欺诈交易均值:   {fraud_amt.mean():.2f}")
    print(f"U 统计量 = {stat:.2f}, p-value = {p_val:.4e}\n")

    con.close()


if __name__ == "__main__":
    main()