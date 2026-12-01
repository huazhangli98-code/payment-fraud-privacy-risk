from pathlib import Path
import time
import warnings
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "fraud_risk.duckdb"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def calc_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def calc_top_k_recall(y_true: np.ndarray, y_prob: np.ndarray, amt: np.ndarray, top_pct: float = 0.05):
    k = max(1, int(len(y_prob) * top_pct))
    top_idx = np.argsort(y_prob)[::-1][:k]
    cnt_recall = y_true[top_idx].sum() / max(1, y_true.sum())
    amt_recall = amt[top_idx][y_true[top_idx] == 1].sum() / max(1e-9, amt[y_true == 1].sum())
    return float(cnt_recall), float(amt_recall)


def calc_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_cnt, _ = np.histogram(expected, bins=edges)
    act_cnt, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_cnt / len(expected), 1e-6, None)
    act_pct = np.clip(act_cnt / len(actual), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def prepare_categoricals(train_df: pd.DataFrame, val_df: pd.DataFrame, oot_df: pd.DataFrame, cols: list[str]):
    """仅基于训练集词表编码类别特征，未见类别自动映射为 NaN，严防数据泄露"""
    cat_cols = []
    for col in cols:
        if train_df[col].dtype == "object" or str(train_df[col].dtype) == "category":
            cats = pd.Index(train_df[col].dropna().unique())
            train_df[col] = pd.Categorical(train_df[col], categories=cats)
            val_df[col] = pd.Categorical(val_df[col], categories=cats)
            oot_df[col] = pd.Categorical(oot_df[col], categories=cats)
            cat_cols.append(col)
    return cat_cols


def train_and_eval(
    exp_name: str,
    features: list[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    oot_df: pd.DataFrame,
):
    t0 = time.time()
    X_train, y_train = train_df[features], train_df["isFraud"].values
    X_val, y_val = val_df[features], val_df["isFraud"].values
    X_oot, y_oot = oot_df[features], oot_df["isFraud"].values

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1500,
        learning_rate=0.05,
        num_leaves=64,
        subsample_for_bin=200000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=50,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    val_prob = model.predict_proba(X_val)[:, 1]
    oot_prob = model.predict_proba(X_oot)[:, 1]

    val_cnt_r5, val_amt_r5 = calc_top_k_recall(y_val, val_prob, val_df["TransactionAmt"].values, 0.05)
    oot_cnt_r5, oot_amt_r5 = calc_top_k_recall(y_oot, oot_prob, oot_df["TransactionAmt"].values, 0.05)
    psi_val_oot = calc_psi(val_prob, oot_prob, bins=10)

    metrics = {
        "model": exp_name,
        "n_feats": len(features),
        "best_iter": model.best_iteration_,
        "val_roc_auc": round(roc_auc_score(y_val, val_prob), 4),
        "val_pr_auc": round(average_precision_score(y_val, val_prob), 4),
        "val_ks": round(calc_ks(y_val, val_prob), 4),
        "oot_roc_auc": round(roc_auc_score(y_oot, oot_prob), 4),
        "oot_pr_auc": round(average_precision_score(y_oot, oot_prob), 4),
        "oot_ks": round(calc_ks(y_oot, oot_prob), 4),
        "oot_top5_cnt_recall": round(oot_cnt_r5 * 100, 2),
        "oot_top5_amt_recall": round(oot_amt_r5 * 100, 2),
        "psi_val_to_oot": round(psi_val_oot, 4),
        "time_sec": round(time.time() - t0, 1),
    }
    print(f"[{exp_name}] 完成 | 特征数={len(features)} | OOT ROC-AUC={metrics['oot_roc_auc']} | "
          f"PR-AUC={metrics['oot_pr_auc']} | KS={metrics['oot_ks']} | PSI={metrics['psi_val_to_oot']} | 耗时={metrics['time_sec']}s")
    return model, metrics, val_prob, oot_prob


def main():
    print("正在从 DuckDB 加载特征宽表 mart_fraud_features ...")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM mart_fraud_features").df()
    con.close()

    # 内存压缩：float64 -> float32，大幅提升训练速度
    float64_cols = df.select_dtypes(include=["float64"]).columns
    df[float64_cols] = df[float64_cols].astype(np.float32)

    # 严格按时序切分三集
    train_df = df[df["dataset_split"] == "train"].copy()
    val_df = df[df["dataset_split"] == "val"].copy()
    oot_df = df[df["dataset_split"] == "oot"].copy()
    del df

    # 划分特征边界（保证跨机构边界 100% 隔离）
    exclude_cols = {"TransactionID", "TransactionDT", "isFraud", "approx_month", "dataset_split"}
    all_candidate_cols = [c for c in train_df.columns if c not in exclude_cols]

    # 外部身份/设备平台特征（含 feat_has_identity，严格归属外部机构侧）
    identity_cols = [
        c for c in all_candidate_cols
        if c.startswith("id_") or c.startswith("id-") or c in {"DeviceType", "DeviceInfo", "feat_has_identity"}
    ]
    # 银行侧 SQL 业务衍生特征
    sql_bank_cols = [
        c for c in all_candidate_cols
        if c.startswith("feat_") and c != "feat_has_identity"
    ]
    # 银行原始交易表特征
    raw_bank_cols = [
        c for c in all_candidate_cols
        if c not in identity_cols and c not in sql_bank_cols
    ]

    print(f"特征分组核查 -> 银行原始特征: {len(raw_bank_cols)} | 银行SQL衍生特征: {len(sql_bank_cols)} | 外部平台特征: {len(identity_cols)}")

    # 仅基于训练集构建类别编码字典
    cat_cols = prepare_categoricals(train_df, val_df, oot_df, all_candidate_cols)
    print(f"类别特征防泄露编码完成，共 {len(cat_cols)} 个类别特征。\n")

    # 定义三组消融特征集
    feats_a = raw_bank_cols
    feats_b = raw_bank_cols + sql_bank_cols
    feats_c = raw_bank_cols + sql_bank_cols + identity_cols

    results = []
    model_a, m_a, val_p_a, oot_p_a = train_and_eval("A_银行单边原始基线", feats_a, train_df, val_df, oot_df)
    model_b, m_b, val_p_b, oot_p_b = train_and_eval("B_银行单边+SQL特征", feats_b, train_df, val_df, oot_df)
    model_c, m_c, val_p_c, oot_p_c = train_and_eval("C_跨机构全量明文融合", feats_c, train_df, val_df, oot_df)
    results.extend([m_a, m_b, m_c])

    res_df = pd.DataFrame(results)
    print("\n================ [Step 4 三组消融实验核心指标对比] ================")
    print(res_df.to_string(index=False))

    # 查看 Model C 的 Top 20 特征重要性（按分裂增益 Gain 排序）
    imp_df = pd.DataFrame({
        "feature": feats_c,
        "gain": model_c.booster_.feature_importance(importance_type="gain"),
        "split": model_c.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    imp_df["gain_share_pct"] = (imp_df["gain"] / imp_df["gain"].sum() * 100).round(2)
    print("\n================ [Model C Top 20 核心特征增益 (Gain)] ================")
    print(imp_df.head(20).to_string(index=False))

    # 持久化保存预测结果与核心模型，供 Step 5 (SHAP + 策略仿真) 直接调用
    meta_cols = ["TransactionID", "isFraud", "TransactionAmt", "ProductCD", "approx_month", "feat_has_identity"]
    val_out = val_df[meta_cols].copy()
    val_out["prob_a"] = val_p_a
    val_out["prob_b"] = val_p_b
    val_out["prob_c"] = val_p_c
    val_out.to_csv(PROCESSED_DIR / "step4_preds_val.csv", index=False)

    oot_out = oot_df[meta_cols].copy()
    oot_out["prob_a"] = oot_p_a
    oot_out["prob_b"] = oot_p_b
    oot_out["prob_c"] = oot_p_c
    oot_out.to_csv(PROCESSED_DIR / "step4_preds_oot.csv", index=False)

    model_c.booster_.save_model(str(MODEL_DIR / "lgb_model_c.txt"))
    res_df.to_csv(PROCESSED_DIR / "step4_ablation_metrics.csv", index=False)
    print("\n已保存预测结果至 data/processed/step4_preds_*.csv，模型已保存至 models/lgb_model_c.txt")


if __name__ == "__main__":
    main()