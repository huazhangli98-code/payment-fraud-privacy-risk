from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 设置中文字体，避免图表中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ==================== 业务成本与 SLA 参数 ====================
COST_CFG = {
    "c_ver": 2.0,          # 二次核验（短信/人脸）单笔运营+轻微摩擦成本 ($)
    "ver_catch_rate": 0.75,# 二次核验对真实欺诈的成功阻断率 (75%)
    "c_block": 15.0,       # 误杀正常客户的固定客诉与流失惩罚 ($)
    "r_fee": 0.02,         # 误杀正常交易损失的通道手续费比例 (2%)
    "max_block_fp": 0.01,  # 银行硬红线 1：正常交易硬拦截误杀率 <= 1.0%
    "max_disturb_fp": 0.05 # 银行硬红线 2：正常交易总打扰率(拦截+核验) <= 5.0%
}


def eval_actions(
    y: np.ndarray,
    amt: np.ndarray,
    actions: np.ndarray,
    cfg: dict = COST_CFG,
) -> dict:
    """
    actions: 0=无感放行, 1=二次核验(2FA), 2=自动硬拦截
    计算真实业务总成本、挽回资损、误杀率与打扰率
    """
    is_fraud = y == 1
    is_norm = y == 0

    pass_m = actions == 0
    ver_m = actions == 1
    blk_m = actions == 2

    # 1. 资金资损（漏放 + 核验未拦住的 25%）
    loss_pass = amt[pass_m & is_fraud].sum()
    loss_ver_leak = (1.0 - cfg["ver_catch_rate"]) * amt[ver_m & is_fraud].sum()
    total_fraud_loss = loss_pass + loss_ver_leak

    # 2. 运营核验成本（所有触发 2FA 的交易） + 误杀正常客户惩罚成本
    cost_ver_ops = cfg["c_ver"] * ver_m.sum()
    cost_fp_block = (cfg["c_block"] + cfg["r_fee"] * amt[blk_m & is_norm]).sum()
    total_cost = total_fraud_loss + cost_ver_ops + cost_fp_block

    # 3. 相对“无风控裸奔”的净收益指标
    baseline_loss = amt[is_fraud].sum()
    gross_fraud_saved = baseline_loss - total_fraud_loss
    net_savings = baseline_loss - total_cost

    # 4. 客户体验红线指标
    norm_cnt = max(1, is_norm.sum())
    fraud_cnt = max(1, is_fraud.sum())
    block_fp_rate = (blk_m & is_norm).sum() / norm_cnt
    ver_fp_rate = (ver_m & is_norm).sum() / norm_cnt
    disturb_fp_rate = block_fp_rate + ver_fp_rate

    fraud_blk_recall = (blk_m & is_fraud).sum() / fraud_cnt
    fraud_any_catch = ((blk_m | ver_m) & is_fraud).sum() / fraud_cnt

    return {
        "total_cost": round(float(total_cost), 2),
        "fraud_loss_left": round(float(total_fraud_loss), 2),
        "ops_and_fp_cost": round(float(cost_ver_ops + cost_fp_block), 2),
        "net_savings": round(float(net_savings), 2),
        "net_save_pct": round(float(net_savings / baseline_loss * 100), 2),
        "gross_amt_save_pct": round(float(gross_fraud_saved / baseline_loss * 100), 2),
        "norm_block_pct": round(float(block_fp_rate * 100), 3),
        "norm_disturb_pct": round(float(disturb_fp_rate * 100), 3),
        "fraud_hit_pct": round(float(fraud_any_catch * 100), 2),
        "block_txn_pct": round(float(blk_m.mean() * 100), 2),
        "ver_txn_pct": round(float(ver_m.mean() * 100), 2),
    }


def optimize_static_prob_3tier(y_val, amt_val, p_val, cfg=COST_CFG):
    """在验证集上搜索满足 SLA 红线的静态概率双阈值 (t_mid, t_high)"""
    best = None
    t_mids = np.linspace(0.04, 0.35, 32)
    t_highs = np.linspace(0.25, 0.85, 31)
    for tm in t_mids:
        for th in t_highs:
            if th <= tm + 0.05:
                continue
            acts = np.where(p_val >= th, 2, np.where(p_val >= tm, 1, 0))
            m = eval_actions(y_val, amt_val, acts, cfg)
            if m["norm_block_pct"] <= cfg["max_block_fp"] * 100 and m["norm_disturb_pct"] <= cfg["max_disturb_fp"] * 100:
                if best is None or m["total_cost"] < best[0]:
                    best = (m["total_cost"], float(tm), float(th), m)
    return best


def el_dynamic_actions(p: np.ndarray, amt: np.ndarray, lam_dist: float, lam_blk: float, cfg=COST_CFG) -> np.ndarray:
    """
    金额加权预期资损动态决策（拉格朗日影子价格实现带约束运筹优化）：
    单笔交易选择期望广义成本最小的动作 argmin(E_pass, E_ver, E_block)
    """
    e_pass = p * amt
    e_ver = cfg["c_ver"] + (1.0 - cfg["ver_catch_rate"]) * p * amt + lam_dist * (1.0 - p)
    e_blk = (1.0 - p) * (cfg["c_block"] + cfg["r_fee"] * amt + lam_dist + lam_blk)
    return np.argmin(np.vstack([e_pass, e_ver, e_blk]), axis=0)


def optimize_el_dynamic_3tier(y_val, amt_val, p_val, cfg=COST_CFG):
    """在验证集上搜索最优拉格朗日影子价格 (lam_dist, lam_blk)"""
    best = None
    lam_dists = [0, 1, 2, 4, 6, 8, 10, 14, 18, 24, 32, 45, 65, 95, 140, 200]
    lam_blks = [0, 5, 10, 20, 35, 55, 80, 120, 180, 260, 400, 600]
    for ld in lam_dists:
        for lb in lam_blks:
            acts = el_dynamic_actions(p_val, amt_val, ld, lb, cfg)
            m = eval_actions(y_val, amt_val, acts, cfg)
            if m["norm_block_pct"] <= cfg["max_block_fp"] * 100 and m["norm_disturb_pct"] <= cfg["max_disturb_fp"] * 100:
                if best is None or m["total_cost"] < best[0]:
                    best = (m["total_cost"], float(ld), float(lb), m)
    return best


def plot_strategy_comparison(summary_df: pd.DataFrame, sens_df: pd.DataFrame, save_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # 左图：不同策略在 OOT 上的净挽回资损对比
    plot_df = summary_df[summary_df["strategy"] != "0_无风控裸奔"].copy()
    colors = ["#95a5a6", "#3498db", "#2ecc71", "#e67e22", "#e74c3c"]
    bars = axes[0].bar(range(len(plot_df)), plot_df["net_savings"] / 1000.0, color=colors[: len(plot_df)], width=0.58)
    axes[0].set_xticks(range(len(plot_df)))
    axes[0].set_xticklabels(plot_df["strategy"], rotation=18, ha="right", fontsize=9)
    axes[0].set_ylabel("OOT 跨期净挽回收益（千美元）", fontsize=10)
    axes[0].set_title("OOT 跨期（6-7月）不同风控策略净收益对比", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, pct in zip(bars, plot_df["net_save_pct"]):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 3, f"${h:.1f}k\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0, plot_df["net_savings"].max() / 1000.0 * 1.22)

    # 右图：客诉误杀成本敏感性压力测试（静态概率 vs 金额加权动态策略）
    axes[1].plot(sens_df["c_block"], sens_df["static_net_save_pct"], marker="o", linewidth=2, label="静态概率三级策略 (C_v2)", color="#3498db")
    axes[1].plot(sens_df["c_block"], sens_df["el_net_save_pct"], marker="s", linewidth=2.4, label="金额加权EL动态策略 (C_v2)", color="#e74c3c")
    axes[1].set_xlabel("单笔硬拦截误杀惩罚成本 c_block（美元）", fontsize=10)
    axes[1].set_ylabel("OOT 净资损挽回率（%）", fontsize=10)
    axes[1].set_title("误杀客诉成本敏感性压力测试（OOT 稳健性）", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def main():
    val = pd.read_csv(PROCESSED_DIR / "step4b_preds_val.csv")
    oot = pd.read_csv(PROCESSED_DIR / "step4b_preds_oot.csv")

    y_val, amt_val = val["isFraud"].values, val["TransactionAmt"].values
    y_oot, amt_oot = oot["isFraud"].values, oot["TransactionAmt"].values

    print(f"验证集 (第5月) 交易数={len(val):,}, 欺诈资损=${amt_val[y_val==1].sum():,.2f}")
    print(f"跨期OOT(6-7月) 交易数={len(oot):,}, 欺诈资损=${amt_oot[y_oot==1].sum():,.2f}\n")

    # 1. 在验证集上完成参数寻优（严格不偷看 OOT）
    _, tm_c, th_c, _ = optimize_static_prob_3tier(y_val, amt_val, val["prob_c"].values)
    _, ld_a, lb_a, _ = optimize_el_dynamic_3tier(y_val, amt_val, val["prob_a"].values)
    _, ld_c, lb_c, _ = optimize_el_dynamic_3tier(y_val, amt_val, val["prob_c"].values)

    print("=== [验证集寻优锁定参数（冻结用于 OOT 回测）] ===")
    print(f"静态概率三级策略 (C_v2): 二次核验阈值 t_mid = {tm_c:.3f}, 自动拦截阈值 t_high = {th_c:.3f}")
    print(f"EL动态三级策略   (A_v2): 影子价格 lam_dist = {ld_a:.1f}, lam_blk = {lb_a:.1f}")
    print(f"EL动态三级策略   (C_v2): 影子价格 lam_dist = {ld_c:.1f}, lam_blk = {lb_c:.1f}\n")

    # 2. 在冻结的 OOT（6-7 月）上对比 5 组策略表现
    rows = []
    # 基线 0：裸奔
    r0 = eval_actions(y_oot, amt_oot, np.zeros(len(oot), dtype=int))
    rows.append({"strategy": "0_无风控裸奔", **r0})

    # 基线 1：初级数分一刀切 p >= 0.5 直接拦截
    acts_naive = np.where(oot["prob_c"].values >= 0.5, 2, 0)
    r1 = eval_actions(y_oot, amt_oot, acts_naive)
    rows.append({"strategy": "1_一刀切(p>=0.5拦截)", **r1})

    # 策略 2：静态概率三级分层 (C_v2)
    acts_static_c = np.where(oot["prob_c"].values >= th_c, 2, np.where(oot["prob_c"].values >= tm_c, 1, 0))
    r2 = eval_actions(y_oot, amt_oot, acts_static_c)
    rows.append({"strategy": "2_静态概率三级(C_v2)", **r2})

    # 策略 3A：金额加权 EL 动态三级策略（仅用银行单边基线 A_v2）
    acts_el_a = el_dynamic_actions(oot["prob_a"].values, amt_oot, ld_a, lb_a)
    r3a = eval_actions(y_oot, amt_oot, acts_el_a)
    rows.append({"strategy": "3A_EL动态三级(银行A_v2)", **r3a})

    # 策略 3C：金额加权 EL 动态三级策略（跨机构融合 C_v2）
    acts_el_c = el_dynamic_actions(oot["prob_c"].values, amt_oot, ld_c, lb_c)
    r3c = eval_actions(y_oot, amt_oot, acts_el_c)
    rows.append({"strategy": "3C_EL动态三级(跨机构C_v2)", **r3c})

    summary_df = pd.DataFrame(rows)
    show_cols = [
        "strategy", "net_savings", "net_save_pct", "gross_amt_save_pct",
        "ops_and_fp_cost", "norm_block_pct", "norm_disturb_pct", "fraud_hit_pct"
    ]
    print("================ [OOT 跨期（6-7月）核心业务策略收益对比] ================")
    print(summary_df[show_cols].to_string(index=False), "\n")

    # 3. 分渠道落地下钻：展示 3C 最优策略在各业务渠道的执行动作与净收益
    print("================ [最优策略 3C 分业务渠道落地动作与收益拆解（OOT）] ================")
    ch_rows = []
    for prod, grp in oot.assign(action=acts_el_c).groupby("ProductCD"):
        m = eval_actions(grp["isFraud"].values, grp["TransactionAmt"].values, grp["action"].values)
        ch_rows.append({
            "ProductCD": prod,
            "txns": len(grp),
            "fraud_amt": round(float(grp.loc[grp["isFraud"] == 1, "TransactionAmt"].sum()), 2),
            "net_savings": m["net_savings"],
            "net_save_pct": m["net_save_pct"],
            "block_txn_pct": m["block_txn_pct"],
            "ver_txn_pct": m["ver_txn_pct"],
            "norm_block_pct": m["norm_block_pct"],
            "norm_disturb_pct": m["norm_disturb_pct"],
        })
    ch_df = pd.DataFrame(ch_rows).sort_values("fraud_amt", ascending=False)
    print(ch_df.to_string(index=False), "\n")

    # 4. 误杀客诉成本敏感性压力测试（验证业务参数变化时策略是否依然稳健）
    print("================ [误杀惩罚成本 c_block 敏感性压力测试（OOT）] ================")
    sens_rows = []
    for cb in [10.0, 15.0, 25.0, 35.0, 50.0]:
        cfg_test = {**COST_CFG, "c_block": cb}
        _, tm_s, th_s, _ = optimize_static_prob_3tier(y_val, amt_val, val["prob_c"].values, cfg_test)
        _, ld_s, lb_s, _ = optimize_el_dynamic_3tier(y_val, amt_val, val["prob_c"].values, cfg_test)

        a_st = np.where(oot["prob_c"].values >= th_s, 2, np.where(oot["prob_c"].values >= tm_s, 1, 0))
        a_el = el_dynamic_actions(oot["prob_c"].values, amt_oot, ld_s, lb_s, cfg_test)
        m_st = eval_actions(y_oot, amt_oot, a_st, cfg_test)
        m_el = eval_actions(y_oot, amt_oot, a_el, cfg_test)
        sens_rows.append({
            "c_block": cb,
            "static_net_savings": m_st["net_savings"],
            "static_net_save_pct": m_st["net_save_pct"],
            "el_net_savings": m_el["net_savings"],
            "el_net_save_pct": m_el["net_save_pct"],
            "el_gain_over_static": round(m_el["net_savings"] - m_st["net_savings"], 2),
        })
    sens_df = pd.DataFrame(sens_rows)
    print(sens_df.to_string(index=False), "\n")

    # 保存表格与高清业务图表
    summary_df.to_csv(PROCESSED_DIR / "step5_oot_strategy_summary.csv", index=False)
    ch_df.to_csv(PROCESSED_DIR / "step5_oot_channel_breakdown.csv", index=False)
    sens_df.to_csv(PROCESSED_DIR / "step5_sensitivity_analysis.csv", index=False)

    fig_path = FIG_DIR / "fig1_strategy_roi_oot.png"
    plot_strategy_comparison(summary_df, sens_df, fig_path)
    print(f"策略分析结果与高清业务图表已保存至: {fig_path}")


if __name__ == "__main__":
    main()