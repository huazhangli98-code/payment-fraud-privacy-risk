from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="金融支付反欺诈与隐私合规风控决策看板",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"


@st.cache_data
def load_data():
    ablation = pd.read_csv(PROCESSED_DIR / "step4b_ablation_metrics.csv")
    oot_preds = pd.read_csv(PROCESSED_DIR / "step4b_preds_oot.csv")
    strategy_sum = pd.read_csv(PROCESSED_DIR / "step5_oot_strategy_summary.csv")
    channel_df = pd.read_csv(PROCESSED_DIR / "step5_oot_channel_breakdown.csv")
    shap_global = pd.read_csv(PROCESSED_DIR / "step6_shap_global.csv")
    privacy_df = pd.read_csv(PROCESSED_DIR / "step7b_privacy_tradeoff_v2.csv")
    return ablation, oot_preds, strategy_sum, channel_df, shap_global, privacy_df


def simulate_el(oot_df: pd.DataFrame, c_ver: float, ver_catch: float, c_block: float, r_fee: float, lam_dist: float, lam_blk: float):
    y = oot_df["isFraud"].values
    amt = oot_df["TransactionAmt"].values
    p = oot_df["prob_c"].values

    e_pass = p * amt
    e_ver = c_ver + (1.0 - ver_catch) * p * amt + lam_dist * (1.0 - p)
    e_blk = (1.0 - p) * (c_block + r_fee * amt + lam_dist + lam_blk)
    acts = np.argmin(np.vstack([e_pass, e_ver, e_blk]), axis=0)

    is_f, is_n = (y == 1), (y == 0)
    pass_m, ver_m, blk_m = (acts == 0), (acts == 1), (acts == 2)

    fraud_loss_left = amt[pass_m & is_f].sum() + (1.0 - ver_catch) * amt[ver_m & is_f].sum()
    ops_fp_cost = c_ver * ver_m.sum() + (c_block + r_fee * amt[blk_m & is_n]).sum()
    base_loss = amt[is_f].sum()
    net_savings = base_loss - fraud_loss_left - ops_fp_cost

    norm_cnt = max(1, is_n.sum())
    block_fp = (blk_m & is_n).sum() / norm_cnt * 100
    disturb_fp = ((blk_m | ver_m) & is_n).sum() / norm_cnt * 100
    fraud_hit = ((blk_m | ver_m) & is_f).sum() / max(1, is_f.sum()) * 100

    # 分渠道汇总
    tmp = oot_df[["ProductCD", "isFraud", "TransactionAmt"]].copy()
    tmp["action"] = acts
    ch_rows = []
    for prod, grp in tmp.groupby("ProductCD"):
        gy, ga, gact = grp["isFraud"].values, grp["TransactionAmt"].values, grp["action"].values
        gf, gn = (gy == 1), (gy == 0)
        gb = ga[gf].sum()
        g_left = ga[(gact == 0) & gf].sum() + (1.0 - ver_catch) * ga[(gact == 1) & gf].sum()
        g_ops = c_ver * (gact == 1).sum() + (c_block + r_fee * ga[(gact == 2) & gn]).sum()
        g_net = gb - g_left - g_ops
        ch_rows.append({
            "业务渠道": prod,
            "交易笔数": len(grp),
            "原始欺诈资损($)": round(float(gb), 2),
            "净挽回资损($)": round(float(g_net), 2),
            "净挽回率(%)": round(float(g_net / max(1e-6, gb) * 100), 2),
            "正常误拦截率(%)": round(float(((gact == 2) & gn).sum() / max(1, gn.sum()) * 100), 3),
            "正常总打扰率(%)": round(float((((gact == 2) | (gact == 1)) & gn).sum() / max(1, gn.sum()) * 100), 3),
        })
    ch_df = pd.DataFrame(ch_rows).sort_values("原始欺诈资损($)", ascending=False)

    return {
        "base_loss": base_loss,
        "net_savings": net_savings,
        "net_save_pct": net_savings / base_loss * 100,
        "ops_fp_cost": ops_fp_cost,
        "block_fp": block_fp,
        "disturb_fp": disturb_fp,
        "fraud_hit": fraud_hit,
        "ch_df": ch_df,
    }


def main():
    st.title("🛡️ 金融支付智能反欺诈与隐私合规风控决策平台")
    st.caption("覆盖 SQL 业务假说取证 → 抗漂移时序建模 → 运筹学代价敏感三级策略 → Exact TreeSHAP 合规审计 → 跨机构纵向联邦与 ε-LDP 隐私权衡")

    ablation, oot_preds, strategy_sum, channel_df, shap_global, privacy_df = load_data()

    # 顶部核心 KPI 卡片
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("全量交易规模", "590,540 笔", "OOT 跨期 92,427 笔")
    k2.metric("解耦联邦 OOT ROC-AUC", "0.9116", "+0.0050 vs 银行孤岛")
    k3.metric("跨期稳定性 PSI", "0.0053", "远低于 0.1 警戒线")
    k4.metric("EL动态策略 OOT 净挽回", "$307,788", "挽回率 63.1% (+39.1% vs 一刀切)")
    k5.metric("ε=5.0 合规甜点净收益", "$306,872", "+$6,030 vs 银行孤岛")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "1️⃣ 业务基线与抗漂移消融",
        "2️⃣ 运筹学三级策略沙盘（交互模拟）",
        "3️⃣ TreeSHAP 监管合规审计",
        "4️⃣ 跨机构纵向联邦与 ε-LDP 帕累托前沿",
    ])

    with tab1:
        st.subheader("V2 抗漂移特征治理与消融对比（Train 1-4月 / Val 5月 / OOT 6-7月）")
        st.markdown("""
        - **关键业务排障 1（修复试卡频次稀释）**：细粒度实体 `uid_proxy` 将 1 小时高频（≥6次）欺诈率从粗粒度 `3.54%` 还原至 **`13.55%`（Lift 3.85x）**。
        - **关键业务排障 2（破解全局金额辛普森悖论）**：非整分/跨境汇率折算标记 `feat_is_fx_amt` 欺诈率达 **`11.24%`**，为常规整分交易（`2.57%`）的 **4.37 倍**。
        - **关键模型排障 3（定位跨期漂移元凶）**：定量定位无界渠道均值时间相关性（Spearman `r=0.638`）及浏览器版本号 `id_31` 跨期未见新版本占比 **`43.55%`**，去版本号治理后跨机构模型止跌回升且 Top 5% 金额捕获率达 **`56.85%`**。
        """)
        st.dataframe(ablation, hide_index=True)

    with tab2:
        st.subheader("实时调节业务成本与运营红线，测算 OOT（6-7月）净挽回资损")
        c_left, c_right = st.columns([1, 2.2])
        with c_left:
            st.markdown("**业务成本与拉格朗日影子价格参数**")
            c_block = st.slider("误杀正常客户惩罚成本 c_block ($)", 5.0, 60.0, 15.0, 1.0)
            c_ver = st.slider("二次核验(2FA)单笔运营成本 c_ver ($)", 0.5, 10.0, 2.0, 0.5)
            ver_catch = st.slider("二次核验对真实盗刷阻断率", 0.50, 0.95, 0.75, 0.05)
            lam_dist = st.slider("总打扰率影子价格 λ_dist", 0.0, 40.0, 6.0, 1.0)
            lam_blk = st.slider("硬拦截误杀影子价格 λ_blk", 0.0, 100.0, 0.0, 5.0)

        sim = simulate_el(oot_preds, c_ver, ver_catch, c_block, 0.02, lam_dist, lam_blk)
        with c_right:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("OOT 净挽回资损", f"${sim['net_savings']:,.0f}", f"占总资损 {sim['net_save_pct']:.2f}%")
            m2.metric("运营+误杀总成本", f"${sim['ops_fp_cost']:,.0f}")
            blk_flag = "✅ 合规 (≤1%)" if sim["block_fp"] <= 1.0 else "⚠️ 超红线"
            dist_flag = "✅ 合规 (≤5%)" if sim["disturb_fp"] <= 5.0 else "⚠️ 微超红线"
            m3.metric("正常硬拦截误杀率", f"{sim['block_fp']:.3f}%", blk_flag)
            m4.metric("正常总打扰率", f"{sim['disturb_fp']:.3f}%", dist_flag)

            st.markdown("**分业务渠道实时拆解（OOT 跨期）**")
            st.dataframe(sim["ch_df"], hide_index=True)

        st.divider()
        st.markdown("**固化策略对比与客诉成本压力测试图（Step 5 离线回测）**")
        fig1 = FIG_DIR / "fig1_strategy_roi_oot.png"
        if fig1.exists():
            st.image(str(fig1))
        st.dataframe(strategy_sum, hide_index=True)

    with tab3:
        st.subheader("精确 TreeSHAP 全局特征归因与单笔拒付合规审计")
        st.info("14 维 SQL 业务衍生特征仅占全量特征的 3.1%，却贡献了 **8.73%** 的精确 SHAP 权重（信息密度达平均水平 2.8 倍），超过 41 维外部设备特征组（8.24%）。")
        fig2 = FIG_DIR / "fig2_shap_global.png"
        if fig2.exists():
            st.image(str(fig2))
        st.markdown("**单笔交易合规拒付审计卡（含 TP 拦截、2FA 捕获 3,133 美元大额盗刷、及 FP 误杀复盘）**")
        fig3 = FIG_DIR / "fig3_shap_case_audit.png"
        if fig3.exists():
            st.image(str(fig3))
        st.markdown("**全局 Top 20 特征 SHAP 明细表**")
        st.dataframe(shap_global.head(20), hide_index=True)

    with tab4:
        st.subheader("跨机构数据不出域：解耦纵向联邦 + 满量程 ε-LDP 效用与资损权衡")
        st.success(
            "**合规架构落地建议**：\n"
            "- 当监管允许 **ε ∈ [5.0, 10.0]** 时，部署解耦纵向联邦 + 拉普拉斯本地差分隐私，可在零原始明细出域下实现 **$306.9k～$307.5k** OOT 净挽回（较银行孤岛 **+$6,030～+$6,626**），且系统具备噪声自适应降权防崩溃特性。\n"
            "- 当监管强制要求 **ε ≤ 1.0** 强隐私时，LDP 噪声已击穿效用拐点（乙方权重自动衰减至 <0.04），建议切换至 **MPC / 同态加密（HE）** 密码学协议，逼近无噪声损的 **$307.8k** 上限。"
        )
        fig4 = FIG_DIR / "fig4_privacy_utility_pareto.png"
        if fig4.exists():
            st.image(str(fig4))
        st.dataframe(privacy_df, hide_index=True)


if __name__ == "__main__":
    main()