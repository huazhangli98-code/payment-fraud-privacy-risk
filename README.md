# 🛡️ 金融支付智能反欺诈与隐私合规风控决策系统
**End-to-End Payment Fraud Detection, Cost-Sensitive Strategy Optimization & Privacy-Preserving Cross-Institution Risk Modeling**

本项目面向支付机构与商业银行反欺诈真实业务场景，针对**“资金资损与误杀客诉博弈”、“跨期特征概念漂移”、“强监管可解释审计”**及**“跨机构数据合规孤岛”**四大核心痛点，基于 59 万笔多表支付流水与设备身份脱敏数据，构建了从 **SQL 假说取证 → 抗漂移时序建模 → 运筹学三级策略优化 → Exact TreeSHAP 合规解释 → 跨机构纵向联邦与 ε-LDP 隐私权衡 → 交互式决策沙盘** 的全链路闭环方案。

---

## 📊 核心业务成果（完全冻结的 6–7 月 OOT 跨期测试集）

> 严格时序切分防泄露：**Train（第 1–4 月，414,542 笔）** / **Val（第 5 月，83,571 笔）** / **OOT（第 6–7 月，92,427 笔，总欺诈资损 $487,462.18）**。

| 评估维度 | 基准 / V1 方案 | 本项目优化方案 | 核心量化增益 |
| :--- | :--- | :--- | :--- |
| **SQL 假说与实体修复** | 粗粒度卡 BIN 1h 高频组欺诈率 `3.54%` | 细粒度实体 `uid_proxy` 1h 高频组 **`13.55%`** | 消除流量稀释，还原 **Lift 3.85x** 试卡信号 |
| **辛普森悖论破解** | 全局金额分布检验 $p=0.914$（不显著） | 衍生非整分/跨境折算标记 `feat_is_fx_amt` | 欺诈率达 **`11.24%`**（常规交易 **4.37 倍**） |
| **抗漂移治理（V1→V2）** | V1 跨机构 OOT ROC-AUC `0.9060` | 剔除时钟特征 (`r=0.638`) + 清洗 `id_31` (`43.55%` OOV) | 跨期 PSI **`0.0053`**，Top5% 金额捕获率 **`56.85%`** |
| **风控策略商业净收益** | $p \ge 0.5$ 一刀切 `$111.9k` / 静态三级 `$258.3k` | 拉格朗日影子价格 **EL 动态三级策略** | OOT 净挽回 **`$302.4k` (62.04%)**，较静态三级 **`+$44.2k`** |
| **监管合规可解释性** | 黑盒模型无法定位拒付原因 | Exact TreeSHAP 全局与单笔审计卡 | 14 维 SQL 特征 (3.1%) 贡献 **`8.73%`** SHAP 权重 |
| **跨机构隐私合规建模** | 银行单边孤岛 (66 维) 净挽回 `$300.8k` | 解耦纵向联邦 + 满量程有界 Logit $\epsilon$-LDP | 无噪联邦 **`$307.8k`** (ROC `0.9116`)；$\epsilon \in [5,10]$ 甜点 **`+$6.0k～+$6.6k`** |

---

## 🏗️ 项目架构与执行链路

```text
payment-fraud-privacy-risk/
├── sql/
│   ├── step2_hypotheses.sql          # 4 大黑产假说 SQL 窗口函数取证脚本（仅限训练集）
│   └── step3_feature_mart.sql        # 严格 PRECEDING 防泄露特征宽表构建 SQL
├── src/
│   ├── step1_init_db.py              # DuckDB 建库与大盘/月度/跨表基线探测
│   ├── step2_hypothesis_test.py      # 卡方检验、Lift 计算与金额 Mann-Whitney U 检验
│   ├── step3_build_mart.py           # 特征宽表落地与实体/跨境特征验收
│   ├── step4_ablation_modeling.py    # V1 三组消融实验（暴露时间时钟与版本号 OOV 漂移）
│   ├── step4b_diagnose_and_refine.py # 定量漂移诊断与 V2 抗漂移特征治理建模
│   ├── step5_strategy_roi.py         # 带 SLA 红线的拉格朗日 EL 动态三级策略与压力测试
│   ├── step6_shap_explain.py         # C++ 原生 Exact TreeSHAP 全局归因与 3 类单笔审计卡
│   ├── step7_privacy_vfl.py          # V1 纵向联邦实验（暴露随机 K-Fold Stacking 过拟合）
│   ├── step7b_vfl_calibrated_dp.py   # V2 解耦联邦 + 满量程 ε-LDP（10 次蒙特卡洛评估）
│   └── step8_dashboard.py            # Streamlit 交互式风控策略与隐私合规监控沙盘
└── reports/
    └── figures/                      # 自动生成的高清业务图表与看板截图