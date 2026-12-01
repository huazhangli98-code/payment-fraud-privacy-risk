from pathlib import Path
import json
import warnings
import duckdb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "fraud_risk.duckdb"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 高频业务特征中文映射字典（用于合规审计原因码展示）
FEAT_CN_MAP = {
    "TransactionAmt": "单笔交易金额",
    "ProductCD": "业务渠道类型",
    "P_emaildomain": "买方邮箱域名",
    "R_emaildomain": "收方邮箱域名",
    "card1": "发卡行/卡BIN属性1",
    "card2": "发卡行/卡BIN属性2",
    "card4": "卡组织(Visa/MC等)",
    "card6": "卡类型(借记/贷记)",
    "addr1": "账单地址编码",
    "DeviceType": "外部设备类型",
    "device_brand_family": "外部设备品牌族",
    "id_31_browser_family": "外部浏览器族",
    "id_30_os_family": "外部操作系统族",
    "feat_has_identity": "是否关联外部设备表",
    "feat_uid_txn_cnt_1h": "同实体1小时交易频次(SQL)",
    "feat_uid_txn_cnt_24h": "同实体24小时交易频次(SQL)",
    "feat_uid_amt_sum_24h": "同实体24小时累计金额(SQL)",
    "feat_uid_sec_since_prev": "距上一笔交易间隔秒数(SQL)",
    "feat_uid_prev_avg_amt": "该实体历史均额(SQL)",
    "feat_amt_to_uid_hist_ratio": "金额相对历史均值偏离倍数(SQL)",
    "feat_amt_to_prod_hist_ratio": "金额相对同渠道均额偏离(SQL)",
    "feat_amt_share_24h": "单笔占24h累计金额比例(SQL)",
    "feat_email_match_code": "买卖邮箱域名匹配模式(SQL)",
    "feat_is_fx_amt": "非整分/跨境折算金额标记(SQL)",
    "feat_amt_decimal": "交易金额小数位结构(SQL)",
    "feat_txn_hour": "交易发生小时(SQL)",
    "feat_is_offpeak_04_11": "高危非活跃时段04-11时(SQL)",
}


def feat_label(name: str) -> str:
    if name in FEAT_CN_MAP:
        return f"{name} ({FEAT_CN_MAP[name]})"
    if name.startswith("V"):
        return f"{name} (第三方风险图谱特征)"
    if name.startswith("C"):
        return f"{name} (关联实体计数特征)"
    if name.startswith("D"):
        return f"{name} (历史时间间隔特征)"
    if name.startswith("M"):
        return f"{name} (账户信息核验特征)"
    if name.startswith("id_"):
        return f"{name} (外部设备/身份特征)"
    return name


def parse_browser_family(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.lower()
    conditions = [
        s.isna(), x.str.contains("chrome"), x.str.contains("safari"),
        x.str.contains("firefox"), x.str.contains("edge"), x.str.contains("ie "),
        x.str.contains("samsung"), x.str.contains("opera"), x.str.contains("android"),
        x.str.contains("google"),
    ]
    choices = ["missing", "chrome", "safari", "firefox", "edge", "ie", "samsung", "opera", "android", "google"]
    return pd.Series(np.select(conditions, choices, default="other"), index=s.index)


def parse_os_family(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.lower()
    conditions = [
        s.isna(), x.str.contains("windows"), x.str.contains("ios"),
        x.str.contains("mac"), x.str.contains("android"), x.str.contains("linux"),
    ]
    choices = ["missing", "windows", "ios", "mac", "android", "linux"]
    return pd.Series(np.select(conditions, choices, default="other"), index=s.index)


def parse_device_brand(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.lower()
    conditions = [
        s.isna(), x.str.contains("windows|trident|rv:"), x.str.contains("ios"),
        x.str.contains("macos"), x.str.contains("sm-|samsung|gt-"),
        x.str.contains("moto|xt"), x.str.contains("lg"),
        x.str.contains("huawei|ale-|hi6210|cam-|pra-"), x.str.contains("pixel|nexus"),
        x.str.contains("htc"), x.str.contains("redmi|mi "),
    ]
    choices = ["missing", "windows_pc", "ios_device", "macos_pc", "samsung", "moto", "lg", "huawei", "google", "htc", "xiaomi"]
    return pd.Series(np.select(conditions, choices, default="other"), index=s.index)


def el_actions(p: np.ndarray, amt: np.ndarray, lam_dist: float = 6.0, lam_blk: float = 0.0) -> np.ndarray:
    e_pass = p * amt
    e_ver = 2.0 + 0.25 * p * amt + lam_dist * (1.0 - p)
    e_blk = (1.0 - p) * (15.0 + 0.02 * amt + lam_dist + lam_blk)
    return np.argmin(np.vstack([e_pass, e_ver, e_blk]), axis=0)


def rebuild_oot_features_v2(feats_c: list[str]):
    """严格复现 Step 4B 的 V2 特征构造与训练集类别词表映射"""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM mart_fraud_features WHERE dataset_split IN ('train', 'oot')").df()
    con.close()

    float64_cols = df.select_dtypes(include=["float64"]).columns
    df[float64_cols] = df[float64_cols].astype(np.float32)

    train_df = df[df["dataset_split"] == "train"].copy()
    oot_df = df[df["dataset_split"] == "oot"].copy()
    del df

    for part in (train_df, oot_df):
        part["feat_uid_sec_since_prev"] = np.clip(part["feat_uid_sec_since_prev"], -1, 30 * 86400).astype(np.float32)
        part["id_31_browser_family"] = parse_browser_family(part["id_31"])
        part["id_30_os_family"] = parse_os_family(part["id_30"])
        part["device_brand_family"] = parse_device_brand(part["DeviceInfo"])

    for col in feats_c:
        if train_df[col].dtype == "object" or str(train_df[col].dtype) == "category":
            vc = train_df[col].value_counts(dropna=True)
            valid_cats = pd.Index(vc[vc >= 50].index.tolist() + ["__RARE__"])
            s = oot_df[col].astype("object")
            mask_rare = s.notna() & (~s.isin(valid_cats))
            s = s.where(~mask_rare, "__RARE__")
            oot_df[col] = pd.Categorical(s, categories=valid_cats)

    return oot_df


def plot_global_shap(global_df: pd.DataFrame, sql_df: pd.DataFrame, save_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160)

    # 左图：全量 Top 15 特征平均绝对 SHAP 贡献
    top15 = global_df.head(15).iloc[::-1]
    colors = ["#e74c3c" if f.startswith("feat_") else ("#2980b9" if f.startswith(("id_", "Device", "device_")) else "#7f8c8d")
              for f in top15["feature"]]
    axes[0].barh(top15["short_label"], top15["mean_abs_shap"], color=colors)
    axes[0].set_title("OOT 全局 Top 15 风险驱动特征（Exact TreeSHAP）\n红=SQL衍生 | 蓝=外部设备 | 灰=原始/图谱", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("平均绝对 SHAP 值（对欺诈对数几率的影响强度）", fontsize=9.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    # 右图：我们用 SQL 构建的衍生特征 SHAP 贡献排名
    top_sql = sql_df.head(12).iloc[::-1]
    axes[1].barh(top_sql["short_label"], top_sql["mean_abs_shap"], color="#e67e22")
    axes[1].set_title("SQL 假设驱动衍生特征 SHAP 贡献拆解（OOT）", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("平均绝对 SHAP 值", fontsize=9.5)
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_case_audit(cases_info: list[dict], save_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)
    for ax, info in zip(axes, cases_info):
        cdf = info["top_contrib"].iloc[::-1]
        colors = ["#e74c3c" if v > 0 else "#27ae60" for v in cdf["shap_val"]]
        ax.barh(cdf["label"], cdf["shap_val"], color=colors)
        ax.axvline(0, color="black", linewidth=0.9)
        ax.set_title(info["title"], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("SHAP 贡献（红=推高风险 / 绿=降低风险）", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def main():
    with open(MODEL_DIR / "features_v2.json", "r", encoding="utf-8") as f:
        feat_meta = json.load(f)
    feats_c = feat_meta["raw_bank_cols"] + feat_meta["sql_bank_cols_v2"] + feat_meta["identity_cols_v2"]

    print("正在重建 OOT 特征矩阵并加载 V2 模型...")
    oot_df = rebuild_oot_features_v2(feats_c)
    booster = lgb.Booster(model_file=str(MODEL_DIR / "lgb_model_c_v2.txt"))

    # 一致性核查：确保预测概率与 Step 4B 完全对齐
    preds_ref = pd.read_csv(PROCESSED_DIR / "step4b_preds_oot.csv")
    oot_prob = booster.predict(oot_df[feats_c])
    max_diff = float(np.max(np.abs(oot_prob - preds_ref["prob_c"].values)))
    print(f"特征对齐核查完成：与 Step 4B 预测概率最大绝对误差 = {max_diff:.2e}（<1e-5 即完全一致）")

    oot_df["prob_c"] = oot_prob
    oot_df["el_action"] = el_actions(oot_prob, oot_df["TransactionAmt"].values, lam_dist=6.0, lam_blk=0.0)

    # 1. 在 OOT 分层抽样 6,000 笔交易计算精确 TreeSHAP（全量欺诈 3,213 笔 + 正常随机抽样 2,787 笔）
    np.random.seed(42)
    fraud_idx = oot_df.index[oot_df["isFraud"] == 1].to_numpy()
    norm_idx = np.random.choice(oot_df.index[oot_df["isFraud"] == 0].to_numpy(), size=2787, replace=False)
    sample_idx = np.concatenate([fraud_idx, norm_idx])
    sample_df = oot_df.loc[sample_idx].copy()

    print(f"正在计算 {len(sample_df):,} 笔 OOT 交易的精确 TreeSHAP 值（C++ 原生引擎）...")
    shap_matrix = booster.predict(sample_df[feats_c], pred_contrib=True)
    shap_vals = shap_matrix[:, :-1]  # 最后一列为截距项 base_value

    # 全局平均绝对 SHAP 与均值方向（欺诈组 - 正常组）
    is_f_mask = sample_df["isFraud"].values == 1
    global_df = pd.DataFrame({
        "feature": feats_c,
        "mean_abs_shap": np.mean(np.abs(shap_vals), axis=0),
        "fraud_mean_shap": np.mean(shap_vals[is_f_mask], axis=0),
        "norm_mean_shap": np.mean(shap_vals[~is_f_mask], axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    global_df["shap_share_pct"] = (global_df["mean_abs_shap"] / global_df["mean_abs_shap"].sum() * 100).round(2)
    global_df["short_label"] = global_df["feature"].apply(lambda x: FEAT_CN_MAP.get(x, x))

    print("\n================ [全局 Top 15 风险驱动特征（Exact TreeSHAP）] ================")
    print(global_df[["feature", "short_label", "mean_abs_shap", "shap_share_pct", "fraud_mean_shap", "norm_mean_shap"]].head(15).to_string(index=False))

    # 统计 SQL 衍生特征 & 外部设备特征各自的总体 SHAP 贡献占比
    sql_mask = global_df["feature"].isin(feat_meta["sql_bank_cols_v2"])
    id_mask = global_df["feature"].isin(feat_meta["identity_cols_v2"])
    print(f"\n--> 特征组总 SHAP 贡献占比：SQL衍生特征(14维) = {global_df.loc[sql_mask, 'shap_share_pct'].sum():.2f}% "
          f"| 外部设备/身份特征(41维) = {global_df.loc[id_mask, 'shap_share_pct'].sum():.2f}%")

    sql_df = global_df[sql_mask].copy()
    print("\n================ [SQL 假设驱动特征 SHAP 贡献明细] ================")
    print(sql_df[["feature", "short_label", "mean_abs_shap", "shap_share_pct"]].to_string(index=False))

    # 2. 抽取 3 个极具代表性的 OOT 合规审计个案（含 1 个误杀 Bad Case 复盘）
    # 案例 A：真实高额欺诈 + 自动硬拦截（el_action == 2）
    cand_a = oot_df[(oot_df["isFraud"] == 1) & (oot_df["el_action"] == 2) & (oot_df["TransactionAmt"] >= 200) & (oot_df["feat_has_identity"] == 1)]
    row_a = cand_a.sort_values("prob_c", ascending=False).iloc[0]

    # 案例 B：真实欺诈 + 二次核验（el_action == 1，金额较大但概率中等）
    cand_b = oot_df[(oot_df["isFraud"] == 1) & (oot_df["el_action"] == 1) & (oot_df["TransactionAmt"] >= 150)]
    row_b = cand_b.sort_values("TransactionAmt", ascending=False).iloc[0]

    # 案例 C（Bad Case 复盘）：正常客户却被自动硬拦截（isFraud == 0, el_action == 2）
    cand_c = oot_df[(oot_df["isFraud"] == 0) & (oot_df["el_action"] == 2) & (oot_df["TransactionAmt"] >= 150)]
    row_c = cand_c.sort_values("prob_c", ascending=False).iloc[0]

    case_specs = [
        ("案例A_精准大额拦截(TP)", row_a),
        ("案例B_精准二次核验(2FA)", row_b),
        ("案例C_正常客户误杀复盘(FP)", row_c),
    ]

    cases_info = []
    print("\n================ [单笔交易监管合规解释审计卡（Top 6 原因码）] ================")
    for tag, row in case_specs:
        one_x = oot_df.loc[[row.name], feats_c]
        one_shap = booster.predict(one_x, pred_contrib=True)[0, :-1]
        cdf = pd.DataFrame({
            "feature": feats_c,
            "raw_val": [one_x[c].iloc[0] for c in feats_c],
            "shap_val": one_shap,
            "abs_shap": np.abs(one_shap),
        }).sort_values("abs_shap", ascending=False).head(8)

        cdf["label"] = cdf.apply(
            lambda r: f"{FEAT_CN_MAP.get(r['feature'], r['feature'])}={str(r['raw_val'])[:12]}", axis=1
        )
        print(f"\n>>> [{tag}] TransactionID={int(row['TransactionID'])} | 渠道={row['ProductCD']} | "
              f"金额=${row['TransactionAmt']:.2f} | 预测概率={row['prob_c']:.4f} | 真实标签={int(row['isFraud'])}")
        for _, r in cdf.head(6).iterrows():
            direction = "推高风险(+)" if r["shap_val"] > 0 else "降低风险(-)"
            print(f"    - {feat_label(r['feature']):38s} | 取值={str(r['raw_val']):12s} | SHAP={r['shap_val']:+.4f} [{direction}]")

        cases_info.append({
            "title": f"{tag}\n渠道={row['ProductCD']} | ${row['TransactionAmt']:.0f} | p={row['prob_c']:.3f}",
            "top_contrib": cdf,
        })

    # 保存图表与明细 CSV
    global_df.to_csv(PROCESSED_DIR / "step6_shap_global.csv", index=False)
    plot_global_shap(global_df, sql_df, FIG_DIR / "fig2_shap_global.png")
    plot_case_audit(cases_info, FIG_DIR / "fig3_shap_case_audit.png")
    print(f"\n合规解释图表已保存：\n - {FIG_DIR / 'fig2_shap_global.png'}\n - {FIG_DIR / 'fig3_shap_case_audit.png'}")


if __name__ == "__main__":
    main()