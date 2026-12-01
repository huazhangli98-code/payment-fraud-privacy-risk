from pathlib import Path
import json
import time
import warnings
import duckdb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "fraud_risk.duckdb"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 严格复用 Step 5 的业务成本与 SLA 红线，保证所有金额指标 100% 同口径可比
COST_CFG = {
    "c_ver": 2.0,
    "ver_catch_rate": 0.75,
    "c_block": 15.0,
    "r_fee": 0.02,
    "max_block_fp": 0.01,
    "max_disturb_fp": 0.05,
}


def calc_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def eval_actions(y: np.ndarray, amt: np.ndarray, actions: np.ndarray, cfg: dict = COST_CFG) -> dict:
    is_fraud, is_norm = (y == 1), (y == 0)
    pass_m, ver_m, blk_m = (actions == 0), (actions == 1), (actions == 2)

    total_fraud_loss = amt[pass_m & is_fraud].sum() + (1.0 - cfg["ver_catch_rate"]) * amt[ver_m & is_fraud].sum()
    ops_fp_cost = cfg["c_ver"] * ver_m.sum() + (cfg["c_block"] + cfg["r_fee"] * amt[blk_m & is_norm]).sum()
    total_cost = total_fraud_loss + ops_fp_cost

    baseline_loss = amt[is_fraud].sum()
    net_savings = baseline_loss - total_cost
    norm_cnt = max(1, is_norm.sum())
    block_fp = (blk_m & is_norm).sum() / norm_cnt
    disturb_fp = ((blk_m | ver_m) & is_norm).sum() / norm_cnt

    return {
        "total_cost": float(total_cost),
        "net_savings": round(float(net_savings), 2),
        "net_save_pct": round(float(net_savings / baseline_loss * 100), 2),
        "norm_block_pct": round(float(block_fp * 100), 3),
        "norm_disturb_pct": round(float(disturb_fp * 100), 3),
    }


def el_dynamic_actions(p: np.ndarray, amt: np.ndarray, lam_dist: float, lam_blk: float, cfg: dict = COST_CFG) -> np.ndarray:
    e_pass = p * amt
    e_ver = cfg["c_ver"] + (1.0 - cfg["ver_catch_rate"]) * p * amt + lam_dist * (1.0 - p)
    e_blk = (1.0 - p) * (cfg["c_block"] + cfg["r_fee"] * amt + lam_dist + lam_blk)
    return np.argmin(np.vstack([e_pass, e_ver, e_blk]), axis=0)


def optimize_and_eval_el(y_val, amt_val, p_val, y_oot, amt_oot, p_oot):
    """在验证集上寻优拉格朗日影子价格，并在冻结 OOT 上评估真实净收益"""
    best = None
    lam_dists = [0, 1, 2, 4, 6, 8, 10, 14, 18, 24, 32, 45, 65, 95, 140]
    lam_blks = [0, 5, 10, 20, 35, 55, 80, 120, 180, 260]
    for ld in lam_dists:
        for lb in lam_blks:
            acts = el_dynamic_actions(p_val, amt_val, ld, lb)
            m = eval_actions(y_val, amt_val, acts)
            if m["norm_block_pct"] <= COST_CFG["max_block_fp"] * 100 and m["norm_disturb_pct"] <= COST_CFG["max_disturb_fp"] * 100:
                if best is None or m["total_cost"] < best[0]:
                    best = (m["total_cost"], float(ld), float(lb))
    _, best_ld, best_lb = best
    oot_acts = el_dynamic_actions(p_oot, amt_oot, best_ld, best_lb)
    oot_m = eval_actions(y_oot, amt_oot, oot_acts)
    oot_m["lam_dist"] = best_ld
    oot_m["lam_blk"] = best_lb
    return oot_m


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


def prepare_data():
    with open(MODEL_DIR / "features_v2.json", "r", encoding="utf-8") as f:
        feat_meta = json.load(f)

    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM mart_fraud_features").df()
    con.close()

    float64_cols = df.select_dtypes(include=["float64"]).columns
    df[float64_cols] = df[float64_cols].astype(np.float32)

    train_df = df[df["dataset_split"] == "train"].copy()
    val_df = df[df["dataset_split"] == "val"].copy()
    oot_df = df[df["dataset_split"] == "oot"].copy()
    del df

    for part in (train_df, val_df, oot_df):
        part["feat_uid_sec_since_prev"] = np.clip(part["feat_uid_sec_since_prev"], -1, 30 * 86400).astype(np.float32)
        part["id_31_browser_family"] = parse_browser_family(part["id_31"])
        part["id_30_os_family"] = parse_os_family(part["id_30"])
        part["device_brand_family"] = parse_device_brand(part["DeviceInfo"])

    # 严格按金融监管边界切分：甲方（银行账务+SQL） vs 乙方（外部设备+V图谱）
    raw_bank_cols = feat_meta["raw_bank_cols"]
    v_graph_cols = [c for c in raw_bank_cols if c.startswith("V")]
    bank_native_cols = [c for c in raw_bank_cols if not c.startswith("V")]

    party_a_cols = bank_native_cols + feat_meta["sql_bank_cols_v2"]
    party_b_cols = v_graph_cols + feat_meta["identity_cols_v2"]
    all_cols = party_a_cols + party_b_cols

    for col in all_cols:
        if train_df[col].dtype == "object" or str(train_df[col].dtype) == "category":
            vc = train_df[col].value_counts(dropna=True)
            valid_cats = pd.Index(vc[vc >= 50].index.tolist() + ["__RARE__"])
            for part in (train_df, val_df, oot_df):
                s = part[col].astype("object")
                s = s.where(~(s.notna() & (~s.isin(valid_cats))), "__RARE__")
                part[col] = pd.Categorical(s, categories=valid_cats)

    return train_df, val_df, oot_df, party_a_cols, party_b_cols


def fit_lgb(X_tr, y_tr, X_va, y_va, seed: int = 42, n_estimators: int = 1000):
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=64,
        subsample_for_bin=200000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        min_child_samples=50,
        cat_smooth=50.0,
        min_data_per_group=100,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def generate_party_b_risk_scores(train_df, val_df, oot_df, party_b_cols):
    """
    乙方（外部设备+风控图谱侧）在本地训练风险评分表征 p_B ∈ [0, 1]：
    - 训练集使用 3 折 Out-of-Fold 严格防止目标过拟合
    - Val 与 OOT 使用 3 折集成均分（完全不触碰 Val/OOT 标签）
    """
    print(f"[阶段 1/3] 乙方（外部平台，{len(party_b_cols)}维特征）本地 3 折生成不出域风险分 p_B ...")
    t0 = time.time()
    X_tr, y_tr = train_df[party_b_cols], train_df["isFraud"].values
    X_va, X_oot = val_df[party_b_cols], oot_df[party_b_cols]

    oof_b = np.zeros(len(train_df), dtype=np.float32)
    val_b = np.zeros(len(val_df), dtype=np.float32)
    oot_b = np.zeros(len(oot_df), dtype=np.float32)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y_tr), 1):
        m = fit_lgb(X_tr.iloc[tr_idx], y_tr[tr_idx], X_tr.iloc[va_idx], y_tr[va_idx], seed=42 + fold, n_estimators=900)
        oof_b[va_idx] = m.predict_proba(X_tr.iloc[va_idx])[:, 1]
        val_b += m.predict_proba(X_va)[:, 1] / 3.0
        oot_b += m.predict_proba(X_oot)[:, 1] / 3.0
        print(f"    -> 乙方 Fold {fold}/3 完成 | Fold PR-AUC = {average_precision_score(y_tr[va_idx], oof_b[va_idx]):.4f}")

    print(f"乙方本地风险分生成完成（耗时 {time.time()-t0:.1f}s）| 乙方单独 OOT ROC-AUC = {roc_auc_score(oot_df['isFraud'], oot_b):.4f} "
          f"| OOT PR-AUC = {average_precision_score(oot_df['isFraud'], oot_b):.4f}\n")
    return oof_b, val_b, oot_b


def plot_privacy_pareto(res_df: pd.DataFrame, save_path: Path):
    vfl_df = res_df[res_df["mode"].str.startswith("VFL")].copy()
    bank_row = res_df[res_df["mode"] == "1_银行孤岛(66维)"].iloc[0]
    clear_row = res_df[res_df["mode"] == "0_明文全量融合(446维_不合规上限)"].iloc[0]

    x_labels = vfl_df["eps_label"].tolist()
    x_pos = np.arange(len(x_labels))

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=160)

    # 左图：隐私预算 vs 模型跨期风控能力（OOT PR-AUC & KS）
    axes[0].plot(x_pos, vfl_df["oot_pr_auc"], marker="o", linewidth=2.4, color="#2980b9", label="纵向联邦 + ε-LDP (OOT PR-AUC)")
    axes[0].axhline(clear_row["oot_pr_auc"], linestyle="--", color="#e74c3c", linewidth=1.6, label=f"明文融合上限 ({clear_row['oot_pr_auc']:.4f})")
    axes[0].axhline(bank_row["oot_pr_auc"], linestyle=":", color="#7f8c8d", linewidth=1.8, label=f"银行孤岛下限 ({bank_row['oot_pr_auc']:.4f})")
    for xi, yi in zip(x_pos, vfl_df["oot_pr_auc"]):
        axes[0].text(xi, yi + 0.004, f"{yi:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels, fontsize=9)
    axes[0].set_xlabel("差分隐私预算 ε（从左到右：隐私保护逐步增强 →）", fontsize=9.5)
    axes[0].set_ylabel("OOT 跨期 PR-AUC", fontsize=10)
    axes[0].set_title("隐私保护强度 vs. 反欺诈精准度（OOT 帕累托曲线）", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, loc="lower left")

    # 右图：隐私预算 vs 真金白银净挽回资损（千美元）
    axes[1].plot(x_pos, vfl_df["oot_net_savings"] / 1000.0, marker="s", linewidth=2.4, color="#27ae60", label="纵向联邦 + ε-LDP (EL策略净挽回)")
    axes[1].axhline(clear_row["oot_net_savings"] / 1000.0, linestyle="--", color="#e74c3c", linewidth=1.6,
                    label=f"明文融合上限 (${clear_row['oot_net_savings']/1000:.1f}k)")
    axes[1].axhline(bank_row["oot_net_savings"] / 1000.0, linestyle=":", color="#7f8c8d", linewidth=1.8,
                    label=f"银行孤岛下限 (${bank_row['oot_net_savings']/1000:.1f}k)")
    for xi, yi, pct in zip(x_pos, vfl_df["oot_net_savings"] / 1000.0, vfl_df["oot_net_save_pct"]):
        axes[1].text(xi, yi + 1.8, f"${yi:.1f}k\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels, fontsize=9)
    axes[1].set_xlabel("差分隐私预算 ε（从左到右：隐私保护逐步增强 →）", fontsize=9.5)
    axes[1].set_ylabel("OOT 跨期净挽回资损（千美元）", fontsize=10)
    axes[1].set_title("隐私保护强度 vs. 商业净挽回资损（合规收益权衡）", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def main():
    train_df, val_df, oot_df, party_a_cols, party_b_cols = prepare_data()
    y_tr = train_df["isFraud"].values
    y_va, amt_va = val_df["isFraud"].values, val_df["TransactionAmt"].values
    y_oot, amt_oot = oot_df["isFraud"].values, oot_df["TransactionAmt"].values

    print(f"跨机构特征隔离核查 -> 甲方(银行核心账务+SQL): {len(party_a_cols)} 维 | 乙方(外部设备+V图谱): {len(party_b_cols)} 维\n")

    # 阶段 1：生成乙方本地不出域风险分
    oof_b, val_b, oot_b = generate_party_b_risk_scores(train_df, val_df, oot_df, party_b_cols)

    results = []

    # 基准 0：加载 Step 4B 的明文全量融合上限（Model C_v2）
    val_ref = pd.read_csv(PROCESSED_DIR / "step4b_preds_val.csv")
    oot_ref = pd.read_csv(PROCESSED_DIR / "step4b_preds_oot.csv")
    m_clear = optimize_and_eval_el(y_va, amt_va, val_ref["prob_c"].values, y_oot, amt_oot, oot_ref["prob_c"].values)
    results.append({
        "mode": "0_明文全量融合(446维_不合规上限)",
        "eps_label": "Cleartext",
        "noise_scale_b": 0.0,
        "oot_roc_auc": round(roc_auc_score(y_oot, oot_ref["prob_c"].values), 4),
        "oot_pr_auc": round(average_precision_score(y_oot, oot_ref["prob_c"].values), 4),
        "oot_ks": round(calc_ks(y_oot, oot_ref["prob_c"].values), 4),
        "oot_net_savings": m_clear["net_savings"],
        "oot_net_save_pct": m_clear["net_save_pct"],
        "norm_block_pct": m_clear["norm_block_pct"],
        "norm_disturb_pct": m_clear["norm_disturb_pct"],
    })

    # 阶段 2：银行单边孤岛建模（仅甲方 66 维特征）
    print("[阶段 2/3] 训练甲方（银行单边孤岛，66维特征）基线模型...")
    t0 = time.time()
    m_bank = fit_lgb(train_df[party_a_cols], y_tr, val_df[party_a_cols], y_va, seed=42, n_estimators=1200)
    val_p_bank = m_bank.predict_proba(val_df[party_a_cols])[:, 1]
    oot_p_bank = m_bank.predict_proba(oot_df[party_a_cols])[:, 1]
    el_bank = optimize_and_eval_el(y_va, amt_va, val_p_bank, y_oot, amt_oot, oot_p_bank)
    results.append({
        "mode": "1_银行孤岛(66维)",
        "eps_label": "ε=0 (孤岛)",
        "noise_scale_b": np.inf,
        "oot_roc_auc": round(roc_auc_score(y_oot, oot_p_bank), 4),
        "oot_pr_auc": round(average_precision_score(y_oot, oot_p_bank), 4),
        "oot_ks": round(calc_ks(y_oot, oot_p_bank), 4),
        "oot_net_savings": el_bank["net_savings"],
        "oot_net_save_pct": el_bank["net_save_pct"],
        "norm_block_pct": el_bank["norm_block_pct"],
        "norm_disturb_pct": el_bank["norm_disturb_pct"],
    })
    print(f"    -> 银行孤岛完成({time.time()-t0:.1f}s) | OOT ROC={results[-1]['oot_roc_auc']} | PR={results[-1]['oot_pr_auc']} "
          f"| KS={results[-1]['oot_ks']} | 净挽回=${el_bank['net_savings']:,.2f} ({el_bank['net_save_pct']}%)\n")

    # 阶段 3：扫描 6 档差分隐私预算（纵向联邦 + ε-LDP Laplace 机制，灵敏度 Δ1 = 1.0）
    print("[阶段 3/3] 扫描 6 档差分隐私预算 ε（纵向联邦 + ε-LDP 噪声感知融合训练）...")
    eps_list = [
        (np.inf, "ε=∞ (纯联邦)"),
        (10.0, "ε=10.0"),
        (5.0, "ε=5.0"),
        (2.0, "ε=2.0"),
        (1.0, "ε=1.0"),
        (0.5, "ε=0.5"),
    ]

    for idx, (eps, label) in enumerate(eps_list):
        t_e = time.time()
        rng = np.random.default_rng(100 + idx)
        if np.isinf(eps):
            scale = 0.0
            tr_score, va_score, oot_score = oof_b.copy(), val_b.copy(), oot_b.copy()
        else:
            scale = 1.0 / eps  # 严格 Δ1 = 1.0 的拉普拉斯机制
            tr_score = (oof_b + rng.laplace(0.0, scale, size=len(oof_b))).astype(np.float32)
            va_score = (val_b + rng.laplace(0.0, scale, size=len(val_b))).astype(np.float32)
            oot_score = (oot_b + rng.laplace(0.0, scale, size=len(oot_b))).astype(np.float32)

        X_tr_f = train_df[party_a_cols].copy()
        X_va_f = val_df[party_a_cols].copy()
        X_oot_f = oot_df[party_a_cols].copy()
        X_tr_f["ext_party_b_dp_score"] = tr_score
        X_va_f["ext_party_b_dp_score"] = va_score
        X_oot_f["ext_party_b_dp_score"] = oot_score

        m_vfl = fit_lgb(X_tr_f, y_tr, X_va_f, y_va, seed=42, n_estimators=1200)
        vp = m_vfl.predict_proba(X_va_f)[:, 1]
        op = m_vfl.predict_proba(X_oot_f)[:, 1]
        el_m = optimize_and_eval_el(y_va, amt_va, vp, y_oot, amt_oot, op)

        row = {
            "mode": f"VFL_{label}",
            "eps_label": label,
            "noise_scale_b": round(scale, 3),
            "oot_roc_auc": round(roc_auc_score(y_oot, op), 4),
            "oot_pr_auc": round(average_precision_score(y_oot, op), 4),
            "oot_ks": round(calc_ks(y_oot, op), 4),
            "oot_net_savings": el_m["net_savings"],
            "oot_net_save_pct": el_m["net_save_pct"],
            "norm_block_pct": el_m["norm_block_pct"],
            "norm_disturb_pct": el_m["norm_disturb_pct"],
        }
        results.append(row)
        print(f"    -> [{label:12s}] 完成({time.time()-t_e:.1f}s) | OOT ROC={row['oot_roc_auc']} | PR={row['oot_pr_auc']} "
              f"| KS={row['oot_ks']} | 净挽回=${row['oot_net_savings']:,.2f} ({row['oot_net_save_pct']}%)")

    res_df = pd.DataFrame(results)
    bank_save = el_bank["net_savings"]
    clear_save = m_clear["net_savings"]
    gap = max(1e-6, clear_save - bank_save)
    res_df["gain_vs_bank_usd"] = (res_df["oot_net_savings"] - bank_save).round(2)
    res_df["gap_capture_pct"] = ((res_df["oot_net_savings"] - bank_save) / gap * 100).round(1)

    print("\n================ [Step 7 跨机构纵向联邦 + ε-LDP 隐私与资损权衡总表（OOT）] ================")
    show_cols = [
        "mode", "noise_scale_b", "oot_roc_auc", "oot_pr_auc", "oot_ks",
        "oot_net_savings", "oot_net_save_pct", "gain_vs_bank_usd", "gap_capture_pct"
    ]
    print(res_df[show_cols].to_string(index=False))

    res_df.to_csv(PROCESSED_DIR / "step7_privacy_tradeoff.csv", index=False)
    fig_path = FIG_DIR / "fig4_privacy_utility_pareto.png"
    plot_privacy_pareto(res_df, fig_path)
    print(f"\n隐私-效用-资损权衡表与帕累托前沿图已保存至: {fig_path}")


if __name__ == "__main__":
    main()