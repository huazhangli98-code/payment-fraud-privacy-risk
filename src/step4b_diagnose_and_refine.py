from pathlib import Path
import json
import time
import warnings
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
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
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    exp_cnt, _ = np.histogram(expected, bins=edges)
    act_cnt, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_cnt / len(expected), 1e-6, None)
    act_pct = np.clip(act_cnt / len(actual), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def parse_browser_family(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.lower()
    conditions = [
        s.isna(),
        x.str.contains("chrome"),
        x.str.contains("safari"),
        x.str.contains("firefox"),
        x.str.contains("edge"),
        x.str.contains("ie "),
        x.str.contains("samsung"),
        x.str.contains("opera"),
        x.str.contains("android"),
        x.str.contains("google"),
    ]
    choices = ["missing", "chrome", "safari", "firefox", "edge", "ie", "samsung", "opera", "android", "google"]
    return pd.Series(np.select(conditions, choices, default="other"), index=s.index)


def parse_os_family(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.lower()
    conditions = [
        s.isna(),
        x.str.contains("windows"),
        x.str.contains("ios"),
        x.str.contains("mac"),
        x.str.contains("android"),
        x.str.contains("linux"),
    ]
    choices = ["missing", "windows", "ios", "mac", "android", "linux"]
    return pd.Series(np.select(conditions, choices, default="other"), index=s.index)


def parse_device_brand(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.lower()
    conditions = [
        s.isna(),
        x.str.contains("windows|trident|rv:"),
        x.str.contains("ios"),
        x.str.contains("macos"),
        x.str.contains("sm-|samsung|gt-"),
        x.str.contains("moto|xt"),
        x.str.contains("lg"),
        x.str.contains("huawei|ale-|hi6210|cam-|pra-"),
        x.str.contains("pixel|nexus"),
        x.str.contains("htc"),
        x.str.contains("redmi|mi "),
    ]
    choices = ["missing", "windows_pc", "ios_device", "macos_pc", "samsung", "moto", "lg", "huawei", "google", "htc", "xiaomi"]
    return pd.Series(np.select(conditions, choices, default="other"), index=s.index)


def diagnose_v1_issues(train_df: pd.DataFrame, oot_df: pd.DataFrame):
    print("================ [Step 4B 诊断取证：定位 V1 漂移根因] ================")
    # 1. 验证无界累积均值是否充当了隐性时间时钟
    w_train = train_df[train_df["ProductCD"] == "W"]
    corr, p_val = spearmanr(w_train["TransactionDT"], w_train["feat_prod_prev_avg_amt"], nan_policy="omit")
    print(f"[证据 1 - 时间时钟漂移] W渠道 feat_prod_prev_avg_amt 与时间 TransactionDT 的 Spearman 相关系数 = {corr:.4f} (p={p_val:.2e})")
    print(f"    -> Train 均值区间: [{w_train['feat_prod_prev_avg_amt'].min():.2f}, {w_train['feat_prod_prev_avg_amt'].max():.2f}] "
          f"| OOT 均值区间: [{oot_df.loc[oot_df['ProductCD']=='W', 'feat_prod_prev_avg_amt'].min():.2f}, "
          f"{oot_df.loc[oot_df['ProductCD']=='W', 'feat_prod_prev_avg_amt'].max():.2f}]")

    # 2. 验证高基数设备/浏览器版本在 OOT 中的未登录词（OOV）漂移率
    print("[证据 2 - 外部版本号跨期 OOV 漂移率]")
    for col in ["id_31", "id_30", "DeviceInfo"]:
        train_vocab = set(train_df[col].dropna().unique())
        oot_non_null = oot_df[col].dropna()
        oov_rate = (~oot_non_null.isin(train_vocab)).mean() * 100
        print(f"    -> {col:10s}: Train 类别数={len(train_vocab):4d} | OOT 非空样本中未见新版本占比 = {oov_rate:.2f}%")
    print()


def prepare_categoricals_v2(train_df: pd.DataFrame, val_df: pd.DataFrame, oot_df: pd.DataFrame, cols: list[str], min_freq: int = 50):
    """仅基于训练集构建类别词表，并将训练集频次 < min_freq 的长尾噪声统一归并为 __RARE__"""
    cat_cols = []
    for col in cols:
        if train_df[col].dtype == "object" or str(train_df[col].dtype) == "category":
            vc = train_df[col].value_counts(dropna=True)
            valid_cats = pd.Index(vc[vc >= min_freq].index.tolist() + ["__RARE__"])

            for df_part in (train_df, val_df, oot_df):
                s = df_part[col].astype("object")
                mask_rare = s.notna() & (~s.isin(valid_cats))
                s = s.where(~mask_rare, "__RARE__")
                df_part[col] = pd.Categorical(s, categories=valid_cats)
            cat_cols.append(col)
    return cat_cols


def train_and_eval(exp_name: str, features: list[str], train_df: pd.DataFrame, val_df: pd.DataFrame, oot_df: pd.DataFrame):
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
        cat_smooth=50.0,
        min_data_per_group=100,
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

    oot_cnt_r5, oot_amt_r5 = calc_top_k_recall(y_oot, oot_prob, oot_df["TransactionAmt"].values, 0.05)
    psi_val_oot = calc_psi(val_prob, oot_prob, bins=10)

    # 额外计算【有外部设备表的高危线上子群】OOT 指标
    id_mask = oot_df["feat_has_identity"].values == 1
    id_roc = roc_auc_score(y_oot[id_mask], oot_prob[id_mask])
    id_pr = average_precision_score(y_oot[id_mask], oot_prob[id_mask])
    id_ks = calc_ks(y_oot[id_mask], oot_prob[id_mask])

    metrics = {
        "model": exp_name,
        "n_feats": len(features),
        "val_pr_auc": round(average_precision_score(y_val, val_prob), 4),
        "oot_roc_auc": round(roc_auc_score(y_oot, oot_prob), 4),
        "oot_pr_auc": round(average_precision_score(y_oot, oot_prob), 4),
        "oot_ks": round(calc_ks(y_oot, oot_prob), 4),
        "oot_top5_amt_rec": round(oot_amt_r5 * 100, 2),
        "id_sub_roc": round(id_roc, 4),
        "id_sub_pr": round(id_pr, 4),
        "id_sub_ks": round(id_ks, 4),
        "psi": round(psi_val_oot, 4),
        "sec": round(time.time() - t0, 1),
    }
    print(f"[{exp_name}] 完成 | 全量OOT ROC={metrics['oot_roc_auc']} PR={metrics['oot_pr_auc']} KS={metrics['oot_ks']} "
          f"| 外部设备子群 ROC={metrics['id_sub_roc']} PR={metrics['id_sub_pr']} KS={metrics['id_sub_ks']}")
    return model, metrics, val_prob, oot_prob


def main():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM mart_fraud_features").df()
    con.close()

    float64_cols = df.select_dtypes(include=["float64"]).columns
    df[float64_cols] = df[float64_cols].astype(np.float32)

    train_df = df[df["dataset_split"] == "train"].copy()
    val_df = df[df["dataset_split"] == "val"].copy()
    oot_df = df[df["dataset_split"] == "oot"].copy()
    del df

    # 1. 输出 V1 诊断定量证据
    diagnose_v1_issues(train_df, oot_df)

    # 2. 执行 V2 抗漂移特征治理（三集同步应用无状态规则）
    for part in (train_df, val_df, oot_df):
        # 截断时间间隔上限为 30 天，消除跨月尺度漂移
        part["feat_uid_sec_since_prev"] = np.clip(part["feat_uid_sec_since_prev"], -1, 30 * 86400).astype(np.float32)
        # 外部平台高基数版本号 -> 去版本大类家族特征
        part["id_31_browser_family"] = parse_browser_family(part["id_31"])
        part["id_30_os_family"] = parse_os_family(part["id_30"])
        part["device_brand_family"] = parse_device_brand(part["DeviceInfo"])

    # 明确剔除漂移元凶
    drop_drift_cols = {
        "feat_prod_prev_avg_amt",  # 无界渠道均值（时间时钟漂移）
        "feat_uid_prev_cnt",       # 无界累积笔数（随月份单调增长）
        "id_31",                   # 原始浏览器版本号（跨月高 OOV 漂移）
        "id_30",                   # 原始系统版本号（跨月高 OOV 漂移）
        "DeviceInfo",              # 原始长尾设备型号（1700+ 高基数过拟合）
    }
    exclude_cols = {"TransactionID", "TransactionDT", "isFraud", "approx_month", "dataset_split"} | drop_drift_cols
    all_candidate_cols = [c for c in train_df.columns if c not in exclude_cols]

    identity_cols_v2 = [
        c for c in all_candidate_cols
        if c.startswith("id_") or c.startswith("id-") or c in {"DeviceType", "device_brand_family", "feat_has_identity"}
    ]
    sql_bank_cols_v2 = [
        c for c in all_candidate_cols
        if c.startswith("feat_") and c != "feat_has_identity"
    ]
    raw_bank_cols = [
        c for c in all_candidate_cols
        if c not in identity_cols_v2 and c not in sql_bank_cols_v2
    ]

    prepare_categoricals_v2(train_df, val_df, oot_df, all_candidate_cols, min_freq=50)

    feats_a = raw_bank_cols
    feats_b = raw_bank_cols + sql_bank_cols_v2
    feats_c = raw_bank_cols + sql_bank_cols_v2 + identity_cols_v2

    _, m_a, val_p_a, oot_p_a = train_and_eval("A_v2_银行原始基线", feats_a, train_df, val_df, oot_df)
    _, m_b, val_p_b, oot_p_b = train_and_eval("B_v2_银行+平稳SQL特征", feats_b, train_df, val_df, oot_df)
    model_c, m_c, val_p_c, oot_p_c = train_and_eval("C_v2_跨机构去漂移融合", feats_c, train_df, val_df, oot_df)

    res_df = pd.DataFrame([m_a, m_b, m_c])
    print("\n================ [Step 4B V2 抗漂移治理后三组消融对比] ================")
    print(res_df.to_string(index=False))

    # 保存 V2 预测、模型与特征元数据，供 Step 5 (策略仿真 + SHAP) 使用
    meta_cols = ["TransactionID", "isFraud", "TransactionAmt", "ProductCD", "approx_month", "feat_has_identity"]
    for split_name, df_part, pa, pb, pc in [
        ("val", val_df, val_p_a, val_p_b, val_p_c),
        ("oot", oot_df, oot_p_a, oot_p_b, oot_p_c),
    ]:
        out = df_part[meta_cols].copy()
        out["prob_a"] = pa
        out["prob_b"] = pb
        out["prob_c"] = pc
        out.to_csv(PROCESSED_DIR / f"step4b_preds_{split_name}.csv", index=False)

    model_c.booster_.save_model(str(MODEL_DIR / "lgb_model_c_v2.txt"))
    res_df.to_csv(PROCESSED_DIR / "step4b_ablation_metrics.csv", index=False)
    with open(MODEL_DIR / "features_v2.json", "w", encoding="utf-8") as f:
        json.dump(
            {"raw_bank_cols": raw_bank_cols, "sql_bank_cols_v2": sql_bank_cols_v2, "identity_cols_v2": identity_cols_v2},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("\nV2 模型与预测结果已保存，可直接进入 Step 5 业务策略收益测算与 SHAP 归因。")


if __name__ == "__main__":
    main()