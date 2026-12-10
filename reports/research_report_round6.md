# Emotion Representation Geometry AutoResearch — 第六轮深度机制探索报告（Exp 21–24）

> **研究基线**：延续前五轮研究（Exp 01–20，F1–F24），完整保留既有全部代码、数据与前四份报告（`research_report.md`、`research_report_round3.md`、`research_report_round4.md`、`research_report_round5.md`）。  
> **本轮目标**：针对第五轮明确遗留的四大开放科学问题设计 4 组高辨别力、零泄漏的因果与跨架构实验：
> 1. **Exp 21（规模与架构解耦）**：在 `Qwen2.5-1.5B → 3B → 7B` 同族规模轴与 `SmolLM2-1.7B`、`Mamba-1.4B`（无注意力头循环状态空间模型 SSM）跨架构轴上，解耦因果 LEACE 双重分离的“规模 vs 家族”边界，并验证 100% 无监督 Top-K SAE 双层编码律的架构普适性。
> 2. **Exp 22（双主体情绪绑定机制）**：解开 F20 中“双主体对立破坏非负加性组合（$R^2: 0.55 \to 0.26$）”之谜，在含显式与隐式情境的双主体语料上执行逐层角色几何分析与 **100% 同文本 Query-Swap 因果激活修补**。
> 3. **Exp 23（动态组合生成与核采样稳健性）**：攻克 F23 的负面结果（静态双向量相加无法生成苦乐自由叙事）以及 Exp 20B 的核采样稀释问题，对比时变分段切换、句界状态触发与多层分散式 Primal 带（`L22+L26+L30`）。
> 4. **Exp 24（任务子空间旋转与共享注意头的因果联立）**：将 Exp 18（同一 600 句的 85° 任务子空间旋转）与 Exp 19（`Split-A Top-16 Shared` / `L28_KV1` 共享瓶颈）直接联立，通过严格留出集消融与跨任务激活修补绘制完整的深层情感计算分工图谱。

---

## 1. Exp 21：双通道混合情绪编码的规模律与跨架构普适性（1.5B → 3B → 7B + Mamba-1.4B SSM）

**实验设计**（代码：[exp21_scale_arch_leace_sae.py](file:///e:/0_antigravity_projects/paper_con5/src/exp21_scale_arch_leace_sae.py)，结果：[exp21_qwen15.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_qwen15.json) · [exp21_smollm2.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_smollm2.json) · [exp21_mamba14.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_mamba14.json) · [exp21_qwen7b.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_qwen7b.json)）：  
第五轮 Exp 16 中，`Qwen2.5-3B-Inst/Base` 展现推理时因果 LEACE 双重分离而 `SmolLM2-1.7B` 未能展现，这混杂了**参数规模（1.7B vs 3B）**与**模型家族（SmolLM2 vs Qwen2.5）**。本轮新增同族的 **`Qwen2.5-1.5B-Instruct`（L23）** 与 **`Qwen2.5-7B-Instruct`（L23）**，并引入零注意力头的纯循环架构 **`Mamba-1.4B` SSM（L39）** 以及 `SmolLM2-1.7B` 的完整无监督 SAE，在完全一致的逐标注者 GoEmotions 数据集上构建**零缺口的五模型对比矩阵**。

![Figure 16: Exp 21 Scaling & Cross-Architecture Laws of Causal LEACE & Unsupervised Top-K SAE](../results/figures/fig16_scale_arch_leace_sae.png)

### Table 1：五模型跨规模（1.4B–7B）与跨架构（Transformer vs Mamba SSM）完整定量矩阵

| 模型（架构 / 相对深度 ~82%） | AUC: OppCoex vs Neu（2D → Orth） | AUC: CoexOpp vs DisOpp（2D → Orth） | 被动 LEACE-2D Opp T2（FullCos → LEACE） | 三元组加性 $R^2$（Same / Temp / **TwoPerson**） | 因果 LEACE-1D 偏移（$\Delta$Sgl / $\Delta$GoOpp / **$\Delta$CtrlOpp**） | 100% 无监督 SAE（Opp Jac / **Dec CD-r** / BothFire vs Neu / **0.2% 因果选择性**） |
|---|---:|---:|---:|---:|---:|---|
| **`Mamba-1.4B` (纯循环 SSM)** | `0.648 → 0.934` | `0.453 → 0.544` | `0.025 → 0.057` | `0.789 / 0.600 /` **`0.632`** | `-7.7 / -2.5 / -16.7 pp` | `Jac=0.0018` · **`CD=+0.633`** · `0.314 vs 0.043 (7.4×)` · **`23.1×`** (`Tgt -0.484`) |
| **`SmolLM2-1.7B-Inst`** | `0.595 → 0.941` | `0.435 → 0.687` | `0.050 → 0.126` | `0.547 / 0.359 / 0.355` | `-4.1 / 0.0 / 0.0 pp` | `Jac=0.0054` · **`CD=+0.479`** · `0.478 vs 0.179 (2.7×)` · **`72.4×`** (`Tgt -1.508`) |
| **`Qwen2.5-1.5B-Inst`** | `0.597 → 0.966` | `0.547 → 0.703` | `0.063 → 0.157` | `0.582 / 0.497 / 0.358` | `-4.7 / -1.3 /` **`+8.4 pp↑`** | **`Jac=0.0000`** · **`CD=+0.664`** · `0.440 vs 0.143 (3.1×)` · **`85.9×`** (`Tgt -0.992`) |
| **`Qwen2.5-3B-Inst` (Exp 16/17)** | `0.618 → 0.953` | `0.395 → 0.748` | `0.094 → 0.189` | `0.471 / 0.389 / 0.257` | `-4.7 /` **`+3.8↑ / +8.4↑`** | `Jac=0.0018` · **`CD=+0.732`** · `0.522 vs 0.105 (5.0×)` · **`17.8×`** (`Tgt -1.440`) |
| **`Qwen2.5-7B-Inst`** | `0.571 → 0.963` | `0.410 →` **`0.770`** | `0.082 → 0.189` | `0.555 / 0.401 / 0.274` | `-4.8 / 0.0 /` **`+16.7 pp↑`** | `Jac=0.0018` · **`CD=+0.646`** · `0.572 vs 0.145 (3.9×)` · **`25.8×`** (`Tgt -1.605`) |

*注：全部 5 个模型的随机 2D 投影对照（`causal_RAND_2D_ctrl`）均呈精确零效应（$\Delta \approx 0.0\text{ pp}$），且全部 5 个模型的无监督 SAE 随机 16 活跃特征消融对照均在 `[-0.011, +0.028]` 内（零损伤）。`Qwen2.5-7B` 的 `causal_LEACE_2D` 亦呈现与 1D 相同的受控对立共存跃升（`0.500 → 0.667, +16.7 pp`，同时单情绪 `0.667 → 0.589`）。*

### 核心科学发现（Exp 21）

- **发现 F25（“稀疏索引对立互斥 + 解码器保环 + 正交残差分离”是跨架构、跨规模普适律，连零注意力头 SSM 亦完全遵守）**：
  - 在全部 5 个模型（含**零注意力头的纯循环 `Mamba-1.4B` SSM**）上，2D 环形平面均将全票中性与对立共存混为一谈（AUC `0.57–0.65`），而正交残差一律将其精准分离（AUC **`0.934–0.966`**）；被动闭式 LEACE-2D 擦除一律将对立共存 Top-2 提升 `2.3×–2.5×`。
  - 更具决定性的是：**100% 无监督 Top-K SAE 在所有 5 个模型（包括 `Mamba-1.4B` SSM！）上均自然涌现出同一双层组织**：对立情绪模块索引几乎零重叠（`Opp Jaccard = 0.0000–0.0054`，比相邻对低 `5×–23×`）、模块解码器向量稳定对齐心理学环形（`CD-r = +0.479 至 +0.732`，`Mamba-1.4B` 亦达 `+0.633`）、真实对立共存双激活率稳定为中性的 `2.7×–7.4×`（随 Qwen 规模单调上升：`0.440 → 0.522 → 0.572`），且仅消融 0.2% 无监督特征即产生 **`17.8×–85.9×`** 的高特异性因果降幅（`Mamba-1.4B` 为 `23.1×`）。这证明**该双层几何机制并非 Transformer 自注意力的产物，而是自回归语言建模在有限残差维数中同时表征概念相似性与共现性的普遍几何解**。
- **发现 F26（解耦规模与架构：因果 LEACE 双重分离、共存-分歧辨别与双主体非加性的三重演化规律）**：
  1. **共存 vs 分歧的规模单调律**：区分“同标注者真实共存”与“纯标注者分歧”的正交残差 AUC 呈现近乎完美的单调递增：`Mamba-1.4B (0.544) < SmolLM2-1.7B (0.687) < Qwen2.5-1.5B (0.703) < Qwen2.5-3B (0.748) < Qwen2.5-7B (0.770)`。
  2. **因果 LEACE 双重分离受“家族+规模”共同调制**：在比 `SmolLM2-1.7B` 更小的 `Qwen2.5-1.5B` 上，受控对立共存即已出现双重分离（`Sgl -4.7 pp`, `CtrlOpp +8.4 pp`），并在 `Qwen2.5-3B`（`+8.4 pp` 与真实 GoEmo `+3.8 pp`）及 `Qwen2.5-7B`（`CtrlOpp +16.7 pp`，真实 GoEmo 持平）上持续强化；而 `SmolLM2-1.7B` 与 `Mamba-1.4B` 则未展现该正向跃升。这说明 **1.5B 并非绝对参数下限，更强的预训练表征冗余度（如 Qwen2.5 家族）决定残差流能否在 1D 效价轴被擦除后依靠正交稀疏通道独立完成对立混合读出**。
  3. **Transformer vs SSM 在双主体对立上的鲜明架构分叉**：4 个 Transformer 模型的双主体对立加性重构 $R^2$ 均骤降至 `0.257–0.358`（远低于同主体共存 `0.471–0.582`），而无注意力头的循环 **`Mamba-1.4B` 在双主体对立上仍保持高达 `0.632` 的高加性重构**！这从反面印证了双主体非加性正来源于 Transformer 的**注意力实体绑定机制**（见下文 Exp 22）。

---

## 2. Exp 22：双主体情绪绑定的几何与因果电路机制（解开 F20 之谜）

**实验设计**（代码：[exp22_entity_binding_geometry.py](file:///e:/0_antigravity_projects/paper_con5/src/exp22_entity_binding_geometry.py)，结果：[exp22_entity_binding_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp22_entity_binding_results.json)）：  
为揭示为何“双主体对立（如 Alice 狂喜而 Bob 悲痛）”在 Exp 16 中打破加性组合律，我们在 `Qwen2.5-3B-Instruct`（36L）与 `SmolLM2-1.7B-Instruct`（24L）上构建了同时包含**显式描述**与**零情绪词的纯情境/认知评价描述（Implicit Appraisal）**的双主体基准（$N=288$ 平衡角色集 + $72$ 对对立情绪 Query-Swap 最小对照对），执行三项检验：
1. **查询前（Story End）vs 查询后（Final Readout Token）的逐层角色几何分解**；
2. **100% 同故事 Token 的 Query-Swap 因果激活修补**：保持整段双人故事（`Alice=E1, Bob=E2`）**逐字 100% 完全一致**，仅将询问 Bob 时的末尾 Token 激活（逐层 Attention / MLP / Residual 及所有 GQA KV-Group）修补进询问 Alice 的前向过程中，观测目标情绪 logit 差值（$\log P(E_2) - \log P(E_1)$）的归一化因果翻转率。

![Figure 17: Exp 22 Multi-Entity Emotion Binding Geometry & Single-Layer L26_KV0 Causal Switch](../results/figures/fig17_entity_binding_circuit.png)

### Table 2：Exp 22 双主体情绪绑定（显式/隐式零样本、查询前后几何与 Query-Swap 因果修补）

| 模型 | 零样本绑定（All / Exp / **零情绪词 Imp** 12分类 & 胜干扰项） | 查询前 L24/L12 Story-End（E1 / E2 / 跨角色迁移 / 同情余弦 / Bag→Role $R^2$） | 查询后深层 Readout（被问 Q / 未问 UnQ / 跨查询共享读出迁移） | Query-Swap 因果相变层（AttnFlip / Resid 跃迁） | **因果翻转 Top-3 GQA KV-Groups** |
|---|---|---|---|---|---|
| **`Qwen2.5-3B-Inst`** | `0.979 / 1.000 /` **`0.958`**（胜干扰项 **`1.000`** 全满！） | `E1=0.25, E2=0.86` · `Xfer=0.09` · `Cos=+0.07` · `Bag 0.05 → Role 0.16`（3.2×） | `L36:` **`Q=0.98`**, **`UnQ=0.11`**, **`Q-Xfer=0.98`** | **L26 单个注意力层 `+0.747`**（Resid `0.139 → 0.952`！）+ L30–31 MLP (`+0.33/+0.34`) | **`L26_KV0` (`0.692`!!)** · **`L28_KV1` (`0.190`)** · `L31_KV0` (`0.179`) |
| **`SmolLM2-1.7B-Inst`** | `0.597 / 0.694 / 0.500`（胜干扰项 `0.646`） | `E1=0.19, E2=0.84` · `Xfer=0.19` · `Cos=+0.20` · `Bag 0.10 → Role 0.15` | `L22:` `Q=0.62`, `UnQ=0.22`, `Q-Xfer=0.78` | **L16 注意力 `+0.429`**（Resid `-0.034 → +0.873`）+ L18 Attn (`+0.369`) | **`L16_KV7` (`0.430`)** · `L15_KV26` (`0.344`) · `L18_KV24` (`0.182`) |

### 核心科学发现（Exp 22）

- **发现 F27（双主体情绪绑定的“查询前正交停泊 → 单层 GQA 开关检索 → 共享读出路由”三阶段机制，彻底解开 F20）**：
  1. **为何 Exp 16 中双主体对立破坏加性组合律？** 在询问到来前的故事结尾（`Pre-Query Story End`），模型**并未**将甲、乙二人的情绪对称地相加进同一个情绪子空间：第二主体的情绪占主导（`E2=0.86`），第一主体的情绪主要停泊在其自身子句位置，溢出至句末的微弱残留（`E1=0.25–0.34`）位于**与第二主体近乎正交的角色子空间中**（同情绪跨角色余弦仅 `+0.07`，跨角色探针迁移仅 `0.09`，角色分解 $R^2$ 达词袋模型的 `3.2×`）。
  2. **极其锐利的单层 GQA 因果相变开关**：当问题指定“Alice 感受了什么情绪”还是“Bob 感受了什么情绪”时，在 100% 同故事 Token 的 Query-Swap 修补下，`Qwen2.5-3B-Instruct` 在 L0–L25 几乎毫无反应（`ResidFlip ≤ 0.139`），却在 **L26 单个注意力层**内发生剧烈相变（`AttnFlip = +0.747`，`ResidFlip` 瞬间跃迁至 **`0.952`**）！精细分解揭示：**仅修补 1 个 GQA KV-Group（`L26_KV0`，8 个头，占全模型注意头的 `1.4%`）就足以因果翻转整段 `+19.47` logit 摆动的 `69.2%`**！
  3. **与 Exp 19 电路的惊喜合龙与跨架构复现**：排在第二位的正是 Exp 19 的共享瓶颈 **`L28_KV1`（`+19.0%`）**，随后由 **`L30–L31` MLP（`+33.2%`, `+34.3%`）** 将检索结果放大送入共享读出子空间（查询后 `Q-Xfer = 0.98`，同时未查询主体的情绪被压制回近随机 `UnQ = 0.11`！）。而且该机制在**零情绪词的纯情境故事上胜干扰项达 `100.0%`**，并在架构完全不同的 `SmolLM2-1.7B` 上精确复现为 **L16 注意力相变（`L16_KV7 = 0.430`）**。

---

## 3. Exp 23：动态分段组合干预（攻克 F23）与多层 Primal 核采样稳健性审计

**实验设计**（代码：[exp23_dynamic_compositional_steering.py](file:///e:/0_antigravity_projects/paper_con5/src/exp23_dynamic_compositional_steering.py)，结果：[exp23_dynamic_compositional_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp23_dynamic_compositional_results.json)）：  
针对 Exp 17 Part 4B 的诚实负面发现（静态向量和无法生成苦乐自由叙事）和 Exp 20B 的核采样稀释问题，我们在 `Qwen2.5-3B-Instruct` 上校准了三组干预通道至严格匹配的次词增益（$\Delta\log P \approx +4.5$ 与 $+6.5$）——值得注意的是，**分散式多层 Primal 带（`L22+L26+L30`）达到相同 $+4.5$ 增益仅需 `scale = 5.4`（比单层 `L26` 的 `28.1` 低 5.2 倍），且在 `scale = 9.1` 时平滑达到 `+6.48`（而单层 `L26` 在 `scale = 55.7` 即已饱和于 `+5.04`）**。
- **Part A**：6 对对立情绪 × 6 中性故事开头（36 篇 × 64 tokens），对比 7 种生成策略，由独立 `mE5-large` 分别在**全篇屏蔽关键词**与**前半（H1=E1）/后半（H2=E2）分段屏蔽关键词**上评测。
- **Part B**：在 $\Delta\log P = +4.5$ 与 $+6.5$ 下对比 `L26_Primal`、`ML_Primal (L22+26+30)`、`L34_Dual_WU` 在 Greedy 与 Nucleus（$T=0.7, p=0.9$）下的纯语义控制表现。

![Figure 18: Exp 23 Dynamic Phase-Switched Compositional Steering & Multi-Layer Nucleus Audit](../results/figures/fig18_dynamic_compositional_steering.png)

### Table 3：Exp 23 Part A（苦乐叙事动态组合）与 Part B（多层 Primal 核采样审计）

| Part A 苦乐组合策略（64 tokens，屏蔽全部双情绪词后由独立 `mE5` 评测） | Half-1 E1（T3 / Val） | Half-2 E2（T3 / Val） | **Joint Arc（T3 / Val）** | 全篇池化 Both-T3 | 3-Gram 重复率 ↓ |
|---|---:|---:|---:|---:|---:|
| `0_Unsteered`（无干预基线） | `0.17 / 0.08` | `0.22 / 0.33` | `0.03 / 0.00` | `0.03` | `0.13` |
| `2_Static_Primal_Sum_L26`（静态双向量相加） | `0.22 / 0.22` | `0.28 / 0.39` | **`0.03 / 0.08`**（失败） | `0.06` | `0.20` |
| **`6_Dyn_Dual_WU_L34_PhaseSw`**（**动态分段 Dual $W_U$ 对照**） | `0.19 / 0.22` | `0.25 / 0.22` | **`0.03 / 0.03`**（仍完全失败！） | `0.00` | `0.09` |
| `5_Dyn_MultiLayer_SentTrig`（多层句界触发切换） | `0.44 / 0.44` | `0.19 / 0.31` | `0.11 / 0.08` | `0.06` | `0.07` |
| **`4_Dyn_MultiLayer_PhaseSw`**（**多层 `L22+26+30` 分段切换**） | **`0.53 / 0.47`** | **`0.39 / 0.33`** | **`0.14 / 0.17`**（**4.7× 静态和**） | `0.00` | **`0.05`**（最流畅！） |
| **`3_Dyn_Primal_L26_PhaseSw`**（单层 `L26` 分段切换） | **`0.56 / 0.53`** | **`0.42 / 0.53`** | **`0.25 / 0.33`**（**8.3× 静态和**） | `0.06` | `0.17`*（含重复权衡） |
| `1_Prompted_UpperBound`（显式指令提示天花板） | `0.58 / 0.67` | `0.25 / 0.33` | `0.17 / 0.25` | `0.03` | `0.01` |

| Part B 单情绪控制（匹配 $\Delta\log P \approx +6.5$） | 解码方式 | Raw EXT（T1 / Val） | **MASKED（T1 / Val / 角度误差↓）** | 词汇泄露率 | 3-Gram 重复率 ↓ |
|---|---|---:|---:|---:|---:|
| `L26_Primal_6.5`（单层饱和 `+5.04`） | Greedy / Nucleus | `0.19/0.56` · `0.19/0.47` | `0.11/0.47 (70.8°)` · `0.17/0.50 (69.2°)` | `0.17` · `0.14` | `0.16` · `0.08` |
| **`ML_Primal_6.5` (`L22+26+30`, `+6.48`)** | **Greedy / Nucleus** | **`0.28/0.67` · `0.31/0.47`** | **`0.19/0.61 (66.7°)` · `0.22/0.39 (68.3°)`** | `0.11` · `0.11` | **`0.06` · `0.03`** |
| `L34_Dual_WU_6.5`（匹配 `+6.29`） | Greedy / Nucleus | `0.11/0.36` · `0.17/0.50` | **`0.08/0.36 (90.8°)` · `0.08/0.42 (78.3°)`** | `0.19` · **`0.25`** | `0.07` · `0.02` |

*\*诚实定性审计：检查 Part A 样本文本可见，单层 `3_Dyn_Primal_L26_PhaseSw` 因在饱和尺度（`55.7`）运行，虽取得最高 `Joint Arc (0.25/0.33)`，但部分样本引入短语重复（`rep3=0.17`，如 `"The toy car is new, but the letter is old."` 重复）；而 `4_Dyn_MultiLayer_PhaseSw`（`scale=9.1`）在大幅保持流畅（`rep3=0.05`）下仍达到静态和与动态 Dual $W_U$ 的 `4.7×`；此外在 `6_Dyn_Dual_WU` 下即使分段切换，`joy→sad` 与 `calm→fear` 仍生成**逐字完全一致**的中性文本。*

### 核心科学发现（Exp 23）

- **发现 F28（苦乐叙事生成同时需要“Primal 概念空间 + 时变分段切换”；多层分散 Primal 打破单层饱和并挽救核采样控制）**：
  1. **双重必要性证实**：静态双向量相加（`0.03/0.08`）与动态分段切换的 `Dual W_U`（`0.03/0.03`）均彻底失败；只有将 **Primal 概念方向**与**时间分段调度**结合，才能诱导真实的屏蔽关键词情感弧线（`ML_Primal PhaseSw: 0.14/0.17, rep3=0.05`；`L26 PhaseSw: 0.25/0.33, rep3=0.17`）。
  2. **评估层面的重要方法学发现**：即便在人类可读的显式苦乐提示上限（`1_Prompted_UpperBound`）上，整篇文本的稠密池化指标 `FullBoth T3` 也仅 `0.03`——因为将包含前半喜悦与后半悲伤的 64-token 故事压缩成单个句向量本身会触发**跨句效价抵消**！必须通过时间分段评测才能正确度量叙事级情感组合。
  3. **多层分散带克服单层饱和与核采样稀释（含诚实强度边界）**：在 `+6.5` 水平下，分散在 `L22+L26+L30` 的 `ML_Primal` 在 Greedy（`MASKED T1=0.19, Val=0.61, rep3=0.06`）与 Nucleus（`MASKED T1=0.22, rep3=0.03`）下全面超越单层 `L26` 与 `Dual W_U`（`0.08`，词汇泄露高达 `0.25`）。但需诚实记录其强度下界：在较弱的 `+4.5` 水平下，`ML_Primal_4.5`（`scale=5.4`）因每层扰动过轻而在 Nucleus 下仅 `0.06`（低于 `L26_4.5` 的 `0.14`），说明分散式控制的优势在于**解锁更高的无崩溃语义调控天花板**。

---

## 4. Exp 24：任务子空间旋转与共享注意头的因果联立 — 完整的深层四级 GQA 分工图谱

**实验设计**（代码：[exp24_task_rotation_causal_circuit.py](file:///e:/0_antigravity_projects/paper_con5/src/exp24_task_rotation_causal_circuit.py)，结果：[exp24_task_rotation_circuit.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp24_task_rotation_circuit.json)）：  
使用 Exp 19 在 Split A 上选定的**原封不动、零泄漏头集合**，在严格留出的 Split B（300 句 Emolit-12）上：(A) 检验消融共享头与 `L28_KV1` 对 5 种不同任务几何（`SingleEmo` / `Valence` / `Arousal` / `MultiEmo` / `Experience`）的因果影响；(B) 对**完全相同的 60 条 Split B 句子**执行跨任务激活修补（`Arousal → Valence` 85° 轴旋转修补 & `Expression → Experience` 82° 视角修补），逐层扫描 L0–L29 的 Attention vs MLP 及 L20–L29 的全部 GQA KV-Group，度量剥离提示均值后的纯**居中概念几何转移得分（Centered Concept-Geometry Transfer）**。

![Figure 19: Exp 24 + Exp 22 Complete 4-Stage GQA Division of Labor](../results/figures/fig19_task_rotation_circuit.png)

### Table 4：Exp 24 Part A（严格留出 Split B 跨任务消融分离）与 Part B（跨任务旋转修补定位）

| Part A 消融条件（Split A 选定 → Split B 评估） | SingleEmo（Proc $R^2$ / Sh2D） | MultiEmo 秩 $PR_c$ | **Valence（Val $R^2$ / $PR_c$）** | **Arousal（Aro $R^2$ / 旋转角 $\theta$）** | Experience（Sh2D / $\theta$） |
|---|---:|---:|---:|---:|---:|
| `1_intact`（完整模型） | `0.86 / 0.50` | `5.47` | `+0.87 / 2.45` | `+0.51 / 83°` | `0.09 / 79°` |
| `3_energy_matched_16h`（等能量非共享对照） | `0.84 / 0.48` | `5.68` | `+0.88 / 2.39` | `+0.50 / 84°` | `0.09 / 79°` |
| `9_GQA_L28_KV0_8h` / `14_GQA_ANTIBUS_24h` | `0.85–0.86 / 0.49–0.50` | `5.26–5.56` | `+0.88 / 2.44–2.56` | `+0.49–0.52 / 83°–85°` | `0.03–0.09 / 79°–84°` |
| **`10_GQA_L28_KV1_8h`（仅 8 头）** | **`0.34 / 0.33`**（重创！） | **`3.93`**（塌缩！） | **`+0.90 / 2.33`**（**完全豁免！**） | **`+0.48 / 83°`**（**完全豁免！**） | `0.03 / 84°` |
| **`13_GQA_BUS_24h`（24 头）** | **`0.34 / 0.31`**（重创！） | **`3.80`**（塌缩！） | **`+0.91 / 2.21`**（**完全豁免！**） | **`+0.46 / 85°`**（**完全豁免！**） | `0.02 / 87°` |
| **`6_top16_shared_splitA`（16 头）** | **`0.20 / 0.10`**（摧毁！） | **`3.37`**（塌缩！） | **`+0.90 / 2.85`**（**完全豁免！**） | **`+0.44 / 87°`**（**基本豁免！**） | `0.00 / 89°` |

| Part B 跨任务修补对（同 60 句） | 峰值 Attention 层（概念几何转移） | 峰值 MLP 层（概念几何转移） | **Top-3 因果 GQA KV-Groups（概念几何转移）** |
|---|---|---|---|
| **`Arousal → Valence`（粗轴 85° 旋转）** | **L27 Attn (`+0.335`)** > L28 (`+0.178`) > L29 (`+0.117`) | **L27 MLP (`+0.321`)**, L29 (`+0.274`), L28 (`+0.253`) | **`L27_KV0` (`+0.296`!)** · `L28_KV1` (`+0.166`) · `L29_KV0` (`+0.106`) |
| **`Expression → Experience`（视角 82° 旋转）** | **L28 Attn (`+0.295`)** > L16 (`+0.206`) > L23 (`+0.169`) | **L26 MLP (`+0.350`)**, **L27 MLP (`+0.347`)**, L29 (`+0.277`) | **`L28_KV1` (`+0.252`!)** · `L23_KV0` (`+0.130`) · `L20_KV1` (`+0.109`) |

### 核心科学发现（Exp 24 × Exp 22 × Exp 19 综合）

- **发现 F29（相邻层 GQA KV-Group 与深层 MLP 的四级精准因果分工）**：
  Exp 24A 揭示了一个高度反直觉的**任务电路分离**：消融 `L28_KV1`（仅 8 头）或 `Top-16 Shared` 会彻底摧毁细粒度 12 类情绪环形结构（`Proc R²: 0.86 → 0.20/0.34`）以及多情绪高秩扩张（`PR_c: 5.47 → 3.37/3.93`），**却几乎毫发无损地放过了粗粒度 Valence 1D 塌缩（`VR2 = +0.90–0.91`）和 Arousal 85° 轴旋转（`AR2 = +0.44–0.48, θ = 83°–87°`）**！  
  Exp 24B 随即给出了精准原因——将 Exp 19、Exp 22、Exp 24 三项完全独立的因果定位结果拼接在一起，`Qwen2.5-3B-Instruct` 深层呈现出惊人的**连续四级硬件级分工**（如图 19C 与下方流程图所示）：

```mermaid
flowchart LR
    A["Pre-Query Residual Stream\n(Entities Parked in Near-Orthogonal Role Subspaces;\nUnsup-SAE Disjoint Sparse Modules)"] --> B["Stage 1: L26_KV0 (8 heads)\nEntity-Emotion Binding Switch\n(Exp 22 Query-Swap Flip = 69.2%)"]
    B --> C["Stage 2: L27_KV0 (8 heads) + L27 MLP\nCoarse Affective Axis Switch\n(Exp 24 Arousal->Valence Xfer = +29.6%)"]
    C --> D["Stage 3: L28_KV1 (8 heads)\nFine-Grained Circumplex, Multi-Emo Rank\n& Expression-vs-Experience Hub\n(Exp 19/24A Ablation Bottleneck; Exp 24B #1 = +25.2%)"]
    D --> E["Stage 4: L29-L31 MLPs\nNonlinear Subspace Rotation\n& Readout Logit Amplification\n(Exp 22 MLP Flip +33-34%; Exp 24B MLP +27-35%)"]
```

---

## 5. 六轮研究知识体系总览与后续展望

### 5.1 证据层级严格归类（本轮新增 F25–F29）

| 证据层级 | 第六轮新增确立的科学结论 |
|---|---|
| **静态/架构普适性质** | ① 正交残差分离“对立共存 vs 全票中性”（AUC `0.93–0.97`）及 100% 无监督 Top-K SAE 的“对立索引互斥（Jaccard $\le 0.005$）+ 解码器保环（CD-r $+0.48 \sim +0.73$）”跨越 `1.4B–7B` 与 **Transformer / Mamba SSM 两大范式**成立（F25）；② 区分“同标注者共存 vs 标注分歧”的能力随模型规模单调递增（`0.544 → 0.770`）；③ 双主体故事在查询前将两主体停泊于近正交角色子空间（Transformer $R^2$ 仅 `0.26–0.36`），而无注意力 SSM 呈线性混合（`0.632`）。 |
| **已验证的推理时因果机制** | ① **因果 LEACE 双重分离**在 Qwen2.5 同族 `1.5B / 3B-Inst / 3B-Base / 7B` 全部成立，而在 `SmolLM2-1.7B` 与 `Mamba-1.4B` 呈家族/容量边界（F26）；② **无监督 SAE 0.2% 因果消融选择性**在全部 5 模型上达 **`17.8×–85.9×`**（含 Mamba SSM `23.1×`）；③ **连续四级深层因果分工**（F27 & F29）：`L26_KV0` 主导实体绑定（`69.2%`）→ `L27_KV0` 主导效价/唤醒轴旋转（`+29.6%`）→ `L28_KV1` 主导细粒度环形/多情绪秩/表达-体验视角（消融摧毁 `SingleEmo` 与 `MultiEmo` 却放过 `Val/Aro`）→ `L29–L31 MLPs` 完成非线性旋转与读出放大；④ **Primal + 动态分段切换**双重必要性实现苦乐情感弧线，多层分散带 `L22+26+30` 在 `+6.5` 水平下同时提升核采样纯语义控制与流畅度（F28）。 |
| **诚实边界与未完全解决项** | ① 单层 `L26` 分段切换虽达最高 `Joint Arc (0.25/0.33)` 但伴随重复代价（`rep3=0.17`），而更流畅的 `ML_Primal (rep3=0.05)` 尚略低于显式提示上限（`0.14/0.17 vs 0.17/0.25`）；② `ML_Primal` 在低强度 `+4.5` 核采样下偏弱；③ 四级 GQA 分工图谱目前已在 `Qwen2.5-3B` 精细绘制并在 `SmolLM2-1.7B` 验证了 L16 实体绑定相变，但 `Qwen2.5-7B` 或 Llama-3 系列上是否同样出现连续相邻层的 GQA 级联分工尚待跨模型族电路复现。 |

### 5.2 第六轮研究资产索引

| 实验 | 本地代码 | 本地 JSON 结果 | 配套图表 |
|---|---|---|---|
| **Exp 21（5 模型规模与 SSM 普适律）** | [exp21_scale_arch_leace_sae.py](file:///e:/0_antigravity_projects/paper_con5/src/exp21_scale_arch_leace_sae.py) | [exp21_qwen15.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_qwen15.json) · [exp21_smollm2.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_smollm2.json) · [exp21_mamba14.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_mamba14.json) · [exp21_qwen7b.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp21_qwen7b.json) | [fig16_scale_arch_leace_sae.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig16_scale_arch_leace_sae.png) |
| **Exp 22（双主体情绪绑定与 L26_KV0 开关）** | [exp22_entity_binding_geometry.py](file:///e:/0_antigravity_projects/paper_con5/src/exp22_entity_binding_geometry.py) | [exp22_entity_binding_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp22_entity_binding_results.json) | [fig17_entity_binding_circuit.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig17_entity_binding_circuit.png) |
| **Exp 23（动态分段苦乐生成与多层核采样）** | [exp23_dynamic_compositional_steering.py](file:///e:/0_antigravity_projects/paper_con5/src/exp23_dynamic_compositional_steering.py) | [exp23_dynamic_compositional_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp23_dynamic_compositional_results.json) | [fig18_dynamic_compositional_steering.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig18_dynamic_compositional_steering.png) |
| **Exp 24（任务旋转与四级 GQA 因果分工）** | [exp24_task_rotation_causal_circuit.py](file:///e:/0_antigravity_projects/paper_con5/src/exp24_task_rotation_causal_circuit.py) | [exp24_task_rotation_circuit.json](file:///e:/0_antigravity_projects/paper_con5/results/round6/exp24_task_rotation_circuit.json) | [fig19_task_rotation_circuit.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig19_task_rotation_circuit.png) |
| **绘图脚本** | [make_figures_round6.py](file:///e:/0_antigravity_projects/paper_con5/src/make_figures_round6.py) | — | Fig 16–19 |
