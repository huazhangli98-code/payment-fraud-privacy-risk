from pathlib import Path
import json
import time
import warnings
import duckdb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "fraud_risk.duckdb"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COST_CFG = {
    "c_ver": 2.0,
    "ver_catch_rate": 0.75,
    "c_block": 15.0,
    "r_fee": 0.02,
    "max_block_fp": 0.01,
    "max_disturb_fp": 0.05,
}

# 乙方有界对数几率归一化区间（确保严格全局敏感度 Δ1 = 1.0）
LOGIT_LOW, LOGIT_HIGH = -6.0, 4.0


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

    return {
        "total_cost": float(total_cost),
        "net_savings": float(net_savings),
        "net_save_pct": float(net_savings / baseline_loss * 100),
        "norm_block_pct": float((blk_m & is_norm).sum() / norm_cnt * 100),
        "norm_disturb_pct": float(((blk_m | ver_m) & is_norm).sum() / norm_cnt * 100),
    }


def el_dynamic_actions(p: np.ndarray, amt: np.ndarray, lam_dist: float, lam_blk: float, cfg: dict = COST_CFG) -> np.ndarray:
    e_pass = p * amt
    e_ver = cfg["c_ver"] + (1.0 - cfg["ver_catch_rate"]) * p * amt + lam_dist * (1.0 - p)
    e_blk = (1.0 - p) * (cfg["c_block"] + cfg["r_fee"] * amt + lam_dist + lam_blk)
    return np.argmin(np.vstack([e_pass, e_ver, e_blk]), axis=0)


def optimize_and_eval_el(y_val, amt_val, p_val, y_oot, amt_oot, p_oot):
    best = None
    lam_dists = [0, 2, 4, 6, 8, 10, 14, 18, 24, 32, 45, 65, 95]
    lam_blks = [0, 5, 10, 20, 35, 60, 100]
    for ld in lam_dists:
        for lb in lam_blks:
            acts = el_dynamic_actions(p_val, amt_val, ld, lb)
            m = eval_actions(y_val, amt_val, acts)
            if m["norm_block_pct"] <= COST_CFG["max_block_fp"] * 100 and m["norm_disturb_pct"] <= COST_CFG["max_disturb_fp"] * 100:
                if best is None or m["total_cost"] < best[0]:
                    best = (m["total_cost"], float(ld), float(lb))
    _, best_ld, best_lb = best
    oot_acts = el_dynamic_actions(p_oot, amt_oot, best_ld, best_lb)
    return eval_actions(y_oot, amt_oot, oot_acts)


def prob_to_bounded_unit(p: np.ndarray) -> np.ndarray:
    """将概率转为有界对数几率并线性映射至 [0, 1] 满量程（严格 Δ1 = 1.0）"""
    z = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    z_clipped = np.clip(z, LOGIT_LOW, LOGIT_HIGH)
    return (z_clipped - LOGIT_LOW) / (LOGIT_HIGH - LOGIT_LOW)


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


def fit_lgb(X_tr, y_tr, X_va, y_va):
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1500,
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
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return model


def plot_pareto_v2(res_df: pd.DataFrame, save_path: Path):
    vfl = res_df[res_df["mode"].str.startswith("VFL")].copy()
    bank = res_df[res_df["mode"] == "1_银行孤岛(66维)"].iloc[0]
    clear = res_df[res_df["mode"] == "0_明文全量融合(446维_不合规上限)"].iloc[0]

    x_labels = vfl["eps_label"].tolist()
    x_pos = np.arange(len(x_labels))

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=160)

    # 左图：全量 OOT PR-AUC 与高危设备子群 PR-AUC 帕累托曲线（带蒙特卡洛误差阴影）
    axes[0].plot(x_pos, vfl["oot_pr_mean"], marker="o", linewidth=2.4, color="#2980b9", label="纵向联邦 + ε-LDP (全量 OOT PR-AUC)")
    axes[0].fill_between(x_pos, vfl["oot_pr_mean"] - vfl["oot_pr_std"], vfl["oot_pr_mean"] + vfl["oot_pr_std"],
                         color="#2980b9", alpha=0.18)
    axes[0].axhline(clear["oot_pr_mean"], linestyle="--", color="#e74c3c", linewidth=1.6,
                    label=f"明文融合上限 ({clear['oot_pr_mean']:.4f})")
    axes[0].axhline(bank["oot_pr_mean"], linestyle=":", color="#7f8c8d", linewidth=1.8,
                    label=f"银行孤岛下限 ({bank['oot_pr_mean']:.4f})")
    for xi, yi in zip(x_pos, vfl["oot_pr_mean"]):
        axes[0].text(xi, yi + 0.002, f"{yi:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels, fontsize=9)
    axes[0].set_xlabel("差分隐私预算 ε（从左到右：隐私保护逐步增强 →）", fontsize=9.5)
    axes[0].set_ylabel("OOT 跨期 PR-AUC（均值 ± 标准差）", fontsize=10)
    axes[0].set_title("解耦联邦 + 满量程 ε-LDP：隐私保护 vs. 反欺诈精准度", fontsize=10.8, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, loc="lower left")

    # 右图：真金白银净挽回收益帕累托曲线（千美元）
    y_k = vfl["oot_save_mean"] / 1000.0
    y_std_k = vfl["oot_save_std"] / 1000.0
    axes[1].plot(x_pos, y_k, marker="s", linewidth=2.4, color="#27ae60", label="纵向联邦 + ε-LDP (EL动态策略净挽回)")
    axes[1].fill_between(x_pos, y_k - y_std_k, y_k + y_std_k, color="#27ae60", alpha=0.18)
    axes[1].axhline(clear["oot_save_mean"] / 1000.0, linestyle="--", color="#e74c3c", linewidth=1.6,
                    label=f"明文融合上限 (${clear['oot_save_mean']/1000:.2f}k)")
    axes[1].axhline(bank["oot_save_mean"] / 1000.0, linestyle=":", color="#7f8c8d", linewidth=1.8,
                    label=f"银行孤岛下限 (${bank['oot_save_mean']/1000:.2f}k)")
    for xi, yi, pct in zip(x_pos, y_k, vfl["oot_save_pct_mean"]):
        axes[1].text(xi, yi + 0.35, f"${yi:.1f}k\n({pct:.2f}%)", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels, fontsize=9)
    axes[1].set_xlabel("差分隐私预算 ε（从左到右：隐私保护逐步增强 →）", fontsize=9.5)
    axes[1].set_ylabel("OOT 跨期净挽回资损（千美元，10次蒙特卡洛均值）", fontsize=10)
    axes[1].set_title("解耦联邦 + 满量程 ε-LDP：隐私保护 vs. 商业净挽回资损", fontsize=10.8, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def main():
    t_all = time.time()
    train_df, val_df, oot_df, party_a_cols, party_b_cols = prepare_data()
    y_tr = train_df["isFraud"].values
    y_va, amt_va = val_df["isFraud"].values, val_df["TransactionAmt"].values
    y_oot, amt_oot = oot_df["isFraud"].values, oot_df["TransactionAmt"].values
    id_mask_oot = oot_df["feat_has_identity"].values == 1

    # 1. 甲乙双方严格在 1-4 月独立训练，彻底零特征交换、零随机 K-Fold 泄露
    print(f"[1/3] 甲方（银行核心账务+SQL，{len(party_a_cols)}维）独立训练本地模型...")
    m_a = fit_lgb(train_df[party_a_cols], y_tr, val_df[party_a_cols], y_va)
    p_va_a = m_a.predict_proba(val_df[party_a_cols])[:, 1]
    p_oot_a = m_a.predict_proba(oot_df[party_a_cols])[:, 1]

    print(f"[2/3] 乙方（外部设备+V图谱，{len(party_b_cols)}维）独立训练本地模型...")
    m_b = fit_lgb(train_df[party_b_cols], y_tr, val_df[party_b_cols], y_va)
    p_va_b = m_b.predict_proba(val_df[party_b_cols])[:, 1]
    p_oot_b = m_b.predict_proba(oot_df[party_b_cols])[:, 1]

    # 转为满量程 [0, 1] 有界对数几率表征（严格敏感度 Δ1 = 1.0）
    z_va_a = logit(np.clip(p_va_a, 1e-6, 1.0 - 1e-6))
    z_oot_a = logit(np.clip(p_oot_a, 1e-6, 1.0 - 1e-6))
    u_va_b = prob_to_bounded_unit(p_va_b)
    u_oot_b = prob_to_bounded_unit(p_oot_b)

    print(f"    -> 双边独立建模完成（耗时 {time.time()-t_all:.1f}s）| "
          f"甲方单独 OOT PR={average_precision_score(y_oot, p_oot_a):.4f} | "
          f"乙方单独 OOT PR={average_precision_score(y_oot, p_oot_b):.4f}\n")

    results = []

    # 基准 0：明文全量融合上限（Step 4B C_v2）
    val_ref = pd.read_csv(PROCESSED_DIR / "step4b_preds_val.csv")
    oot_ref = pd.read_csv(PROCESSED_DIR / "step4b_preds_oot.csv")
    el_clear = optimize_and_eval_el(y_va, amt_va, val_ref["prob_c"].values, y_oot, amt_oot, oot_ref["prob_c"].values)
    results.append({
        "mode": "0_明文全量融合(446维_不合规上限)",
        "eps_label": "Cleartext",
        "oot_roc_mean": round(roc_auc_score(y_oot, oot_ref["prob_c"].values), 4),
        "oot_pr_mean": round(average_precision_score(y_oot, oot_ref["prob_c"].values), 4),
        "oot_pr_std": 0.0,
        "oot_ks_mean": round(calc_ks(y_oot, oot_ref["prob_c"].values), 4),
        "id_sub_pr_mean": round(average_precision_score(y_oot[id_mask_oot], oot_ref["prob_c"].values[id_mask_oot]), 4),
        "oot_save_mean": round(el_clear["net_savings"], 2),
        "oot_save_std": 0.0,
        "oot_save_pct_mean": round(el_clear["net_save_pct"], 2),
        "w_b_weight": np.nan,
    })

    # 基准 1：银行单边孤岛（仅甲方 66 维）
    el_bank = optimize_and_eval_el(y_va, amt_va, p_va_a, y_oot, amt_oot, p_oot_a)
    results.append({
        "mode": "1_银行孤岛(66维)",
        "eps_label": "ε=0 (孤岛)",
        "oot_roc_mean": round(roc_auc_score(y_oot, p_oot_a), 4),
        "oot_pr_mean": round(average_precision_score(y_oot, p_oot_a), 4),
        "oot_pr_std": 0.0,
        "oot_ks_mean": round(calc_ks(y_oot, p_oot_a), 4),
        "id_sub_pr_mean": round(average_precision_score(y_oot[id_mask_oot], p_oot_a[id_mask_oot]), 4),
        "oot_save_mean": round(el_bank["net_savings"], 2),
        "oot_save_std": 0.0,
        "oot_save_pct_mean": round(el_bank["net_save_pct"], 2),
        "w_b_weight": 0.0,
    })

    # 2. 阶段 3：扫描 7 档隐私预算（每档 10 次蒙特卡洛独立加噪，输出均值 ± 标准差）
    print("[3/3] 执行 7 档 ε-LDP 满量程校准融合（每档 10 次蒙特卡洛重复评估）...")
    eps_grid = [
        (np.inf, "ε=∞(纯联邦)", 1),
        (10.0, "ε=10.0", 10),
        (5.0, "ε=5.0", 10),
        (2.0, "ε=2.0", 10),
        (1.0, "ε=1.0", 10),
        (0.5, "ε=0.5", 10),
        (0.2, "ε=0.2", 10),
    ]

    for idx, (eps, label, n_runs) in enumerate(eps_grid):
        rocs, prs, kss, sub_prs, saves, save_pcts, wb_list = [], [], [], [], [], [], []
        for run in range(n_runs):
            rng = np.random.default_rng(1000 * idx + run)
            if np.isinf(eps):
                u_va_noisy = u_va_b
                u_oot_noisy = u_oot_b
            else:
                scale = 1.0 / eps
                u_va_noisy = u_va_b + rng.laplace(0.0, scale, size=len(u_va_b))
                u_oot_noisy = u_oot_b + rng.laplace(0.0, scale, size=len(u_oot_b))

            # 仅在 5 月跨期验证集拟合 2 参数 L2 正则校准融合器（零过拟合，且自动随噪声增大下调乙方权重 w_b）
            X_va_meta = np.column_stack([z_va_a, u_va_noisy])
            X_oot_meta = np.column_stack([z_oot_a, u_oot_noisy])
            meta = LogisticRegression(C=1.0, solver="lbfgs")
            meta.fit(X_va_meta, y_va)

            p_va_f = meta.predict_proba(X_va_meta)[:, 1]
            p_oot_f = meta.predict_proba(X_oot_meta)[:, 1]
            el_m = optimize_and_eval_el(y_va, amt_va, p_va_f, y_oot, amt_oot, p_oot_f)

            rocs.append(roc_auc_score(y_oot, p_oot_f))
            prs.append(average_precision_score(y_oot, p_oot_f))
            kss.append(calc_ks(y_oot, p_oot_f))
            sub_prs.append(average_precision_score(y_oot[id_mask_oot], p_oot_f[id_mask_oot]))
            saves.append(el_m["net_savings"])
            save_pcts.append(el_m["net_save_pct"])
            wb_list.append(float(meta.coef_[0, 1]))

        row = {
            "mode": f"VFL_{label}",
            "eps_label": label,
            "oot_roc_mean": round(float(np.mean(rocs)), 4),
            "oot_pr_mean": round(float(np.mean(prs)), 4),
            "oot_pr_std": round(float(np.std(prs)), 4),
            "oot_ks_mean": round(float(np.mean(kss)), 4),
            "id_sub_pr_mean": round(float(np.mean(sub_prs)), 4),
            "oot_save_mean": round(float(np.mean(saves)), 2),
            "oot_save_std": round(float(np.std(saves)), 2),
            "oot_save_pct_mean": round(float(np.mean(save_pcts)), 2),
            "w_b_weight": round(float(np.mean(wb_list)), 3),
        }
        results.append(row)
        print(f"    -> [{label:11s}] OOT ROC={row['oot_roc_mean']} | PR={row['oot_pr_mean']}±{row['oot_pr_std']} "
              f"| KS={row['oot_ks_mean']} | 高危子群PR={row['id_sub_pr_mean']} "
              f"| 净挽回=${row['oot_save_mean']:,.2f}±{row['oot_save_std']:.0f} | 乙方自适应权重w_b={row['w_b_weight']}")

    res_df = pd.DataFrame(results)
    bank_pr = results[1]["oot_pr_mean"]
    clear_pr = results[0]["oot_pr_mean"]
    res_df["pr_gap_capture_pct"] = ((res_df["oot_pr_mean"] - bank_pr) / max(1e-6, clear_pr - bank_pr) * 100).round(1)
    res_df["gain_vs_bank_usd"] = (res_df["oot_save_mean"] - results[1]["oot_save_mean"]).round(2)

    print("\n================ [Step 7B 解耦纵向联邦 + 满量程 ε-LDP 权衡总表（10次蒙特卡洛均值）] ================")
    show_cols = [
        "mode", "oot_roc_mean", "oot_pr_mean", "oot_ks_mean", "id_sub_pr_mean",
        "pr_gap_capture_pct", "oot_save_mean", "gain_vs_bank_usd", "w_b_weight"
    ]
    print(res_df[show_cols].to_string(index=False))

    res_df.to_csv(PROCESSED_DIR / "step7b_privacy_tradeoff_v2.csv", index=False)
    fig_path = FIG_DIR / "fig4_privacy_utility_pareto.png"
    plot_pareto_v2(res_df, fig_path)
    print(f"\n平滑版隐私-效用-资损帕累托曲线已更新至: {fig_path}（总耗时 {time.time()-t_all:.1f}s）")


if __name__ == "__main__":
    main()