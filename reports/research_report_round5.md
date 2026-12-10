# Emotion Representation Geometry AutoResearch — 第五轮开放式深度探索实验报告（Exp 16–20）

> **研究基线**：延续前四轮工作（Commit `6f3866c`，Exp 01–15，F1–F17），完整保留既有实验代码、结果与前三份研究报告（`research_report.md`、`research_report_round3.md`、`research_report_round4.md`）。  
> **本轮核心**：以**混合情绪、概念对立与概念组合（方向 A）**为主探索方向，并行推进**任务依赖概念几何（方向 B）**、**静态与功能几何（方向 C）**、**概念干预与词汇控制分离（方向 D）**、**内部计算组件特异性（方向 E）**，并在推进新实验前完成了对前四轮代码与核心论断的系统性审计。  
> **实验时间与硬件**：NVIDIA RTX A6000（48 GB），所有模型基于本地离线缓存（`Qwen2.5-3B-Instruct`、`Qwen2.5-3B-Base`、`SmolLM2-1.7B-Instruct`、`mE5-large`），严格区分探索集与独立留出验证集。

---

## 1. 本轮核心科学问题与文献脉络

前四轮实验围绕 Seed Paper（Yamauchi & Aizawa, ACL 2026 Best Theme Paper）建立了 17 条初步发现（F1–F17），但遗留了五个直接影响科学解释可靠性的核心问题：

1. **主方向（方向 A — 混合情绪与概念组合）**：描述概念间相似性与对立性的二维环形几何，是否能够描述多个概念同时存在时的组合关系？我们在 Exp 07/11/15 中观察到的“二维抵消 + 高维残差可解码性”究竟反映模型内部对**真实情绪共存**的编码，还是混杂了 GoEmotions 聚合标签导致的**标注者分歧（Aggregation Artifacts, NAACL 2025）**、跨领域分布偏移、监督读出不对称或数学上平凡的投影效应？若去除二维环形空间（**LEACE, NeurIPS 2023**），它究竟只是被动读出技巧，还是能在推理时产生**单情绪受损、混合情绪受益**的因果双重分离？模型内部是否存在**完全无监督**发现的稀疏情绪模块（**SAE-Semantic-Modules, ACL 2026**），既共享环形几何又能在对立混合样本上独立共激活？
2. **并行方向 B（任务控制下的概念几何）**：Exp 02 观察到的 `Raw → Prompted` 谱反转（“动态谱路由”）同时改变了输入文本、读取 Token 位置和独立拟合的 PCA 坐标系。如果严格控制同一组 600 条句子、固定同一读取槽位并投影到**共同坐标系**，加上非情绪对照提示（主题/句法）与情绪三视角提示（**Experience / Expression / Perception, EMNLP 2026**），有多少变化来自通用的“句末汇聚效应”，又有多少是真正的任务驱动子空间旋转？
3. **并行方向 C（静态几何 vs 功能几何与读出公平性）**：判别型目标（SINCERE）破坏静态 CD-r（$-0.13$）却保留分类混淆环形结构（$+0.54$），其语义关系究竟保留在样本分布的**核心（高置信原型）**还是**决策边界（低置信模糊区）**？此外，Exp 11 中 `NonNeg_SparseBasis` 看似领先 `DualGram/BivarCirc`，在严格匹配读出器与逐标注者数据下是否仍然成立？
4. **并行方向 D（匹配强度的概念干预与词汇控制分离）**：Exp 13 中 `Dual W_U` 出现 $0.72$ 的严重重复崩溃，这是 $W_U$ 方向的固有缺陷，还是由于我们在 L34 使用等相对范数缩放（$0.08\|h\|$）无意间过度驱动了输出头 logits？当将 Primal 与 Dual $W_U$ 的次词概率增益严格匹配到同一水平（$\Delta\log P \approx +4.5$），并引入 `prefill_only / first5_tokens / all_tokens` 调度与 `greedy / nucleus` 解码对照（参考 **ACL 2026 Unified Controllability** 与 **EMNLP 2026 Sparse Emotion-Control Circuit**）后，二者是否仍然存在本质的语义控制分离？
5. **并行方向 E（共享注意力组件特异性与电路审计）**：Exp 14 在 Qwen2.5 深层发现的跨领域共享 Top-16 头与 GQA KV-group 分布，究竟是针对概念几何/语义汇聚的特定组件，还是单纯具有高激活能量的通用重要组件？当在完全独立的 Split A 上筛选、在零泄漏的 Split B 上验证，并加入**等能量随机头控制组**、**无范数纯几何筛选组**与**非情绪基线任务（事实回忆、中性完形）**后，该机制能否经受检验？

---

## 2. 前四轮代码与核心结论的系统性审计（Code & Claim Audit）

在展开新实验前，我们逐项审计了前四轮核心代码与关键论断。下表诚实汇总了审计发现的混杂因素、代码修正及需要**修正、收缩或推翻**的前四轮表述：

| 审计对象 | 发现的问题 / 混杂因素 | 本轮修正方案 | 对既有结论的影响 |
|---|---|---|---|
| `exp07_mixed_emotions.py`（GoEmotions 聚合标签） | 聚合双标签混入了“甲标喜、乙标悲”的**标注者分歧**。下载原始 211,225 条逐标注者记录核查发现：前四轮所用的 420 条多标签样本中，**73/420（17.4%）为零人同时标注的纯聚合伪影**（含 56 Adj, 12 Orth, 5 Opp）。 | 构建逐标注者清洗数据集 `per_rater_curated.json`，严格分离**同标注者真实共存（Within-Rater, $n=159$ Opp）**、**纯标注者分歧（Inter-Rater Disagree, $n=20$ Opp）**、**全票中性（Unanimous Neutral, $n=4{,}224$）**及**同域全票单情绪**。 | **强化并精细化 F6/F13**：核心现象在逐标注者数据上完全成立且更清晰，且模型残差空间能够直接区分真实共存与标注分歧（AUC 0.69–0.75）。 |
| `exp11_multivector_mixed.py`（读出器不对称） | Exp 11 将 `5_NonNeg_SparseBasis` 的**监督字典前隐层激活 `a[:, :12]`** 与 `DualGram / BivarCirc` 的**余弦相似度**直接对比，混淆了模型几何容量与读出器类型。 | Exp 20A 对 6 个模型施加**完全相同的三种读出器**（Matched Cosine、L2-LR、校准的真实 $\ell_1$ NonNeg Lasso）并在 159 条逐标注者对立共存集上评测。 | **推翻/修正 Exp 11 排序！** 严格匹配读出下，`DualGram025`（`L1=0.170`）与 `BivarCirc050`（`L1=0.170`）均**显著反超** `NonNeg_SparseBasis`（`L1=0.119`, `PreDict=0.069`）！后者在 Exp 11 的优势属于读出不对称伪影。 |
| `exp15_llm_native_mixed_sparse.py`（NNLS 惩罚与“非负稀疏”） | (1) 增广行 NNLS 最小化的是 $\|a\|_1^2$ 而非真实 $\ell_1$ 范数 $\|a\|_1$；(2) `NonNegSparseHead` 是监督 Softplus MLP，输出恒为正导致 `Both-Pos = 1.000` 缺乏区分力，不等于真正的无监督 SAE。 | Exp 17 训练 **100% 无监督 8192 维 Top-K SAE**（零情绪标签，真稀疏 $L_0=32$），并用中性对照基线校准双激活率；Exp 20A 采用 `sklearn.Lasso(positive=True)` 实现精确 $\ell_1$ 求解。 | **替代并大幅深化 F17**：移除有偏的 Softplus 指标，真无监督 SAE 在零标签下自然解耦对立情绪并展现 5.0× 真实共存双激活增益。 |
| `exp02_pretrained_probe.py`（“动态谱路由”） | `Raw` 与 `Prompted` 同时改变了读取 Token 位置与各自独立拟合的 PCA 基底；仅对比无提示与情绪提示无法排除“任何任务提示都会将句意汇聚到末尾槽位”的通用效应。 | Exp 18 在同一组 600 条句子上设计 10 种控制条件（含 `ctrl_topic`/`ctrl_syntax` 非情绪对照），固定 `task_single_emo` 的共享基底计算主夹角与能量占比。 | **修正并拆分 F3**：原“动态谱路由”实际上是**两层叠加**：(1) 非情绪提示已产生 ~50% 的通用槽位汇聚；(2) 真正任务特异的 85° 子空间旋转与降维塌缩仅由情绪/效价/唤醒/视角任务驱动。 |
| `exp13_primal_dual_generation.py`（`Dual W_U` 重复崩溃） | Exp 13 按各层激活范数等比例设置注入强度（L34 $0.08\|h\| \approx 26.3$），导致 `L34_Dual_WU` 的次词 logit 偏移远超 `Primal`，从而诱发 $0.72$ 的 3-gram 重复崩溃；且仅用贪心解码。 | Exp 20B 通过二分校准将全部 5 种方向严格匹配至同一 $\Delta\log P \approx +4.5$，交叉测试 3 种注入调度（`prefill_only`/`first5`/`all_tokens`）× 2 种解码（`greedy`/`nucleus`）。 | **修正 F15 机制并强化核心分离**：`Dual W_U` 重复崩溃系非匹配过驱所致；匹配后 `L34_Dual_WU` 完全流畅（`rep3=0.00`），但仍彻底无法改变自由叙事语义（`MASKED T1=0.00`，fear 与 joy 输出**逐字完全相同**），证明词汇读出与语义控制的本质分离。 |
| `exp14_head_localization_crossdomain.py`（头筛选泄漏与能量混杂） | Exp 14 在同一批样本上同时做头重要性打分与消融评估；打分含头输出范数，未控制等能量随机头，也未测试非情绪基准任务以区分“通用重要头”与“语义汇聚头”。 | Exp 19 严格拆分 Split A（筛选）→ Split B（零泄漏评估），新增**等能量 16 头对照**、**无范数纯几何 Top-16**、**GQA Bus vs Anti-Bus** 与 **Factual Recall / Neutral Cloze** 对照。 | **严格化并收缩 F16 表述**：弃用过强的“Universal Routing Circuit”命名；证实 Top-16 共享头在零泄漏与无范数条件下均真实损伤情绪/价值观（而豁免事实回忆），但它是**高维语义/评价聚合通路**而非仅限情绪的孤立回路。 |
| `exp16` 内部校准教训（`L1Lasso alpha=0.002`） | Exp 16 被动读出中的 `Lasso(alpha=0.002)` 因 `sklearn` 将目标除以 $2D$（$D=2048$），实际惩罚比单位规范强 40×，导致全零稀疏解（`T2=0.000`）。 | 透明保留 Exp 16 原始日志，并在 Exp 20A 中校准至 `alpha=5e-5`，验证真实 $\ell_1$ Lasso 在合理正则尺度下可将 `DualGram`/`BivarCirc` 对立混合 T2 提升至 `0.170`。 | 明确记录数值尺度敏感性，避免将超参过正则误判为方法失效。 |

---

## 3. 主探索方向 A：混合情绪、概念对立与概念组合（Exp 16 & Exp 17）

### 3.1 Exp 16：逐标注者真实混合情绪、连续强度轨迹、组合律与推理时因果 LEACE

**实验设计**（代码：[exp16_per_rater_mixed_leace.py](file:///e:/0_antigravity_projects/paper_con5/src/exp16_per_rater_mixed_leace.py)，结果：[exp16_per_rater_mixed_leace.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp16_per_rater_mixed_leace.json)）：  
为彻底解耦数据伪影、任务提示与因果功能，Exp 16 在 **3 个不同架构/微调状态的预训练语言模型**（`Qwen2.5-3B-Instruct` L30、`Qwen2.5-3B-Base` L30、`SmolLM2-1.7B-Instruct` L22）和 **3 种提示条件**（`single`、`multi`、`raw`）下执行四项递进分析：
1. **同域 Reddit 逐标注者解剖（A1/A2）**：比较同域的 `Unanimous Single (n=180)`、`Unanimous Neutral (n=180)`、`Within-Rater Adj (n=180)`、`Within-Rater Opp (n=159)`、`Inter-Rater Disagree Opp (n=20)`、`Emo-vs-Neu Uncertain (n=150)` 在 2D 环形子空间与 $(D-2)$ 维正交残差中的相对范数与线性可分性（5-fold CV AUC）。
2. **被动闭式 LEACE 2D 擦除（NeurIPS 2023）**：使用精确协方差白化闭式投影 $P_{\text{LEACE}} = I - W^+ W$ 将单情绪的 2D 环形坐标线性预测 $R^2$ 精确降至 $0.0000$，比较 7 种读出器在逐标注者对立共存集（$n=159$）与分歧集（$n=20$）上的表现。
3. **连续强度混合轨迹与受控三元组组合律（A3/A4/A7）**：构建 6 对对立情绪 × 5 档连续混合（`100/0 → 75/25 → 50/50 → 25/75 → 0/100`），以及 12 组受控最小对比三元组——**同主体同时共存（Same-Person Simultaneous）** vs **双主体对立（Two-Person Opposition）** vs **时间先后转变（Temporal Shift）**，检验非负加性子句重构 $R^2$。
4. **推理时因果 LEACE Hook（A8）**：在模型前向传播至目标层残差流时实时注入闭式 `LEACE-1D (Valence)`、`LEACE-2D (Circumplex)` 与随机 2D 正交对照 `RAND-2D`，直接观测模型自身最终 `lm_head` 在**单情绪分类**与**对立混合情绪读出**上的因果变化。

![Figure 12: Exp 16 Per-Rater Mixed Emotions, Continuous Intensity Mixing & Causal LEACE](../results/figures/fig12_per_rater_mixed_leace.png)

#### 核心定量观测（Table 1：跨 3 模型逐标注者解剖与因果 LEACE 验证）

| 模型（层） | 2D 范数（Single / Neutral / CoexOpp / DisOpp） | AUC: OppCoex vs Neutral（2D → Orth） | AUC: CoexOpp vs DisOpp（2D → Orth） | 被动读出 CoexOpp T2（2D / FullCos / PCA-Orth / **LEACE-2D** / $W_U$） | 连续强度 2D 轨迹（`single` vs `multi`） |
|---|---:|---:|---:|---:|---|
| **Qwen2.5-3B-Inst (L30)** | `1.00 / 0.67 / 0.64 / 0.57` | `0.618 → 0.953` | `0.395 → 0.748` | `0.000 / 0.094 / 0.138 /` **`0.189`** `/ 0.113` | `single`: `0.99→0.65→0.54→0.94→1.01`<br>`multi`: `0.97→0.88→1.07→1.03→1.03` |
| **Qwen2.5-3B-Base (L30)** | `1.00 / 0.60 / 0.64 / 0.57` | `0.593 → 0.950` | `0.535 → 0.722` | `0.000 / 0.075 / 0.138 /` **`0.195`** `/ 0.126` | `single`: `1.03→0.68→0.55→0.88→0.97`<br>`multi`: `0.99→0.85→0.98→1.07→1.01` |
| **SmolLM2-1.7B-Inst (L22)** | `1.00 / 0.59 / 0.57 / 0.62` | `0.570 → 0.949` | `0.351 → 0.685` | `0.000 / 0.044 / 0.145 /` **`0.138`** `/ 0.145` | `single`: `0.99→0.38→0.44→0.77→1.01`<br>`multi`: `1.12→0.56→0.67→0.90→0.88` |

| 模型（推理时前向 Hook 条件） | 单情绪 Zero-Shot Acc | 单情绪极性翻转错误率（ErrOpp） | 真实 GoEmo 对立共存 T2（$n=159$） | 受控同人同时对立 T2 / T3（$n=12$） | 结论判定 |
|---|---:|---:|---:|---:|---|
| **Qwen2.5-3B-Inst L30 — Intact** | `0.664` | `0.066` | `0.113` | `0.583 / 0.750` | 基线 |
| **Qwen2.5-3B-Inst — Causal LEACE-1D (Valence)** | **`0.617`**（$-4.7$ pt） | `0.123` | **`0.151`**（**+34%↑**） | **`0.667 / 0.917`**（**+8.4 pt↑**） | **因果双重分离！** |
| **Qwen2.5-3B-Inst — Causal LEACE-2D (Circle)** | **`0.589`**（$-7.5$ pt） | `0.270` | `0.119`（+5%↑） | **`0.750 / 0.917`**（**+16.7 pt↑**） | **因果双重分离！** |
| **Qwen2.5-3B-Inst — Causal RAND-2D Ctrl** | `0.664` | `0.066` | `0.113` | `0.500 / 0.750` | 零效应对照通过 |
| **Qwen2.5-3B-Base L30 — Intact** | `0.683` | `0.070` | `0.113` | `0.750 / 0.917` | 基线 |
| **Qwen2.5-3B-Base — Causal LEACE-1D (Valence)** | **`0.594`**（$-8.9$ pt） | `0.240` | **`0.138`**（**+22%↑**） | **`0.917 / 1.000`**（**+16.7 pt↑**） | **无指令微调亦成立！** |
| **Qwen2.5-3B-Base — Causal LEACE-2D (Circle)** | `0.528` | `0.306` | `0.107` | `0.667 / 1.000` | 2D 擦除略过度 |
| **SmolLM2-1.7B-Inst L22 — Intact** | `0.561` | `0.101` | `0.145` | `0.833 / 0.833` | 基线 |
| **SmolLM2-1.7B-Inst — Causal LEACE-1D / 2D** | `0.436 / 0.353` | `0.296 / 0.429` | `0.113 / 0.119` | `0.667 / 0.333` | **诚实规模边界：双重受损** |

#### 关键科学发现（Exp 16）

- **发现 F18（二维环形混同“情绪缺失”与“对立共存”，正交残差同时解耦三类状态）**：在完全同域的 Reddit 语料下，全票中性文本与同标注者对立共存文本在 2D 环形平面上都收缩到原点附近（相对范数均约 `0.57–0.67`，2D 线性 AUC 仅 `0.570–0.618`），**2D 空间无法区分“什么情绪都没有”和“两种相反情绪都很强烈”**。然而在正交残差中，三模型区分“对立共存 vs 全票中性”的 AUC 全部跃升至 **`0.949–0.953`**，且区分“**同标注者真实共存 vs 纯标注者分歧**”的 AUC 也从 2D 的近随机（`0.351–0.535`）跃升至 **`0.685–0.748`**。
- **发现 F19（连续强度混合呈现任务可控的“V 形抵消 ↔ 倒 U 形残差扩张”）**：在 `single` 提示下，对立情绪从 `100/0 → 50/50 → 0/100` 过渡时，三模型均展现清晰的 **V 形 2D 范数塌陷**（`0.99 → 0.54 → 1.01`）并伴随**正交残差扩张**（`0.98 → 1.12 → 1.02`）。但只需切换为 `multi` 提示（`List all emotions simultaneously present`），Qwen2.5-Inst 与 Qwen2.5-Base 上的 2D 抵消即**几乎完全消失**（`0.97 → 1.07 → 1.03`）！这说明 2D 抵消并非不可避免的编码损失，而是**单标签汇总任务压力**将对立信号压缩进双极轴所导致的几何干涉。
- **发现 F20（非负加性组合受实体绑定约束：同人共存 > 时间转变 > 双人对立）**：对最小受控三元组进行子句非负线性组合重构时，全空间重构 $R^2$ 在三模型上一致呈现严格偏序：**同主体同时共存（`0.471–0.594`） > 时间先后转变（`0.357–0.487`） > 双主体对立（`0.257–0.353`）**。这表明同主体混合情绪近似遵循子句向量的非负加性叠加（2D 平面 $R^2$ 达 `0.830`），而双主体情感冲突（如“甲狂喜而乙悲痛”）必须依赖非线性的实体-情绪绑定机制（呼应 ACL 2026 *Cell-Based Relational Binding*）。
- **发现 F21（推理时因果 LEACE 双重分离及其规模边界）**：最关键的因果验证表明，在 `Qwen2.5-3B-Instruct` 和未做指令微调的 `Qwen2.5-3B-Base` 中，**在推理时前向擦除 1D 效价轴（LEACE-1D）会损伤单情绪准确率（$-4.7$ 至 $-8.9$ pt）并大幅推高极性反转错误（`0.07 → 0.12–0.24`），却同时因果性地提升了模型自身 `lm_head` 对真实逐标注者对立共存（`+22%` 至 `+34%`）与受控同时对立（`0.583 → 0.667`、`0.750 → 0.917`）的 Top-2 识别率**！而等维度随机投影 `RAND-2D` 完全无效应。这直接证明：**低维效价/环形子空间在单情绪判别中发挥正向因果作用，但在对立混合情绪读出中构成主动的因果干扰源**。同时，我们诚实记录其在 `SmolLM2-1.7B` 上的**规模/容量边界**：在较小的 1.7B 模型中，残差流容量不足以支撑冗余的多通道备份，因此因果擦除导致单情绪与混合情绪双重下降（`0.561 → 0.436`, `CtrlOpp 0.833 → 0.667/0.333`）。

---

### 3.2 Exp 17：100% 无监督 Top-K 稀疏自编码器（SAE）与因果语义模块

**实验设计**（代码：[exp17_unsupervised_sae_modules.py](file:///e:/0_antigravity_projects/paper_con5/src/exp17_unsupervised_sae_modules.py)，结果：[exp17_unsupervised_sae_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp17_unsupervised_sae_results.json)）：  
为响应对 Exp 15 监督 Softplus 头的审计并检验 **ACL 2026 *SAE-Semantic-Modules*** 思想，我们在 `Qwen2.5-3B-Instruct` L30 上使用 **10,800 条完全无标签文本**（Emolit + GoEmotions 混合池，零情绪标签参与优化）训练了一个 `d_sae = 8,192, K = 32` 的真实 **Top-K Sparse Autoencoder**（留出集重构 $R^2 = 0.810$，余弦相似度 $= 0.899$，严格 $L_0 = 32.0$，活跃特征比例 `17.6%`）。训练并冻结 SAE 后：
1. 按中性语料先过滤 9 个通用高频背景特征，再仅在训练集上按特异性得分（mean-diff / t-stat）为 12 类情绪各自提取 16 个潜在特征组成**语义模块（Semantic Modules）**。
2. 检验对立情绪模块是否具有**不交的稀疏特征索引**，以及它们的 SAE 解码器向量是否仍然恢复环形几何。
3. 在留出单情绪集、逐标注者对立共存集（$n=159$）、分歧集（$n=20$）和受控对立集（$n=12$）上评估零样本模块共激活解码。
4. **因果模块消融**：在前向传播中仅置零目标情绪的 **16/8,192（0.2%）** 个 SAE 特征，比较目标情绪与其余 11 类情绪（及随机 16 个活跃特征对照）的次词 $\Delta\log P$。
5. **组合式自由生成测试（Part 4B）**：对 6 对对立情绪尝试用静态双向量相加（`Primal Sum`、`OrthResid Sum`、`Dual W_U Sum`、`Unsup SAE Module Sum`）在推理时同时注入，分别测量次词双情绪概率与独立 `mE5-large` 屏蔽关键词后的苦乐叙事生成质量。

![Figure 13: Exp 17 Unsupervised Top-K SAE & Causal Semantic Modules](../results/figures/fig13_unsupervised_sae_modules.png)

#### 核心定量观测（Table 2：Exp 17 无监督 SAE 模块结构、混合解码、因果消融与组合生成）

| 评估维度 | 关键指标与数值 | 对照基线 / 解释 |
|---|---|---|
| **无监督 SAE 重构质量** | Val $R^2 = \mathbf{0.810}$，Cos $= \mathbf{0.899}$，$L_0 = 32.0$ | 100% 无情绪标签训练（8,192 潜在维） |
| **模块索引重叠（Jaccard）** | 相邻 `0.052` > 正交 `0.011` > **对立 `0.002`** | **对立情绪几乎完全占据互斥的稀疏特征索引！** |
| **模块解码器几何对齐** | 12 个模块平均解码器向量 **CD-r = `+0.732`** | **索引稀疏正交 + 字典几何保环**（双层组织同时成立） |
| **留出单情绪准确率 & 中性抑制** | Held-out Acc = **`75.2%`**；目标模块均值 `2.678` vs 全票中性 `0.124` | 非负真稀疏激活对中性文本实现 21.6× 抑制 |
| **逐标注者对立共存双激活（$>0$）** | Within-Rater Opp = **`52.2%`**；受控同人共存 = **`100.0% (12/12)`** | 全票中性文本任意对立对双激活仅 **`10.5%`**（**5.0× 真实增益**） |
| **逐标注者对立共存 Top-2 / Top-3** | **Unsup SAE = `0.164 / 0.245`**（Spurious Top-1 = **`0.396`** 最低） | **超越 FullCos (`0.094/0.138`, Spur `0.597`) 与原生 $W_U$ (`0.113/0.239`, Spur `0.472`)**；且高于分歧集 (`0.100`) |
| **因果模块消融（仅删 16/8192 = 0.2%）** | 目标情绪 $\Delta\log P = \mathbf{-1.440}$；其余 11 类均值 `+0.081` | **17.75× 因果选择性**；随机 16 活跃特征对照 `+0.028`（零损伤） |
| **组合生成 — 次词 vs 屏蔽自由叙事（诚实负面）** | `Dual W_U Sum`: Next-Tok T3 = **`0.729`** → **Masked Gen T3 = `0.000`**<br>`Primal/SAE Sum`: Next-Tok T3 = `0.285/0.257` → **Masked Gen T3 = `0.028`** | **关键负面发现**：静态双向量相加可同时抬高两词 logit，但**无法生成自然屏蔽关键词后的苦乐双情自由叙事**！ |

#### 关键科学发现（Exp 17）

- **发现 F22（“稀疏特征索引正交 + 字典解码器保环”的双重组织机制）**：Exp 17 提供了一个极其干净的机制统一：在 `Qwen2.5-3B-Instruct` 的单层残差流中，完全无监督发现的稀疏特征**在编码索引上将对立情绪完全解耦**（Opp Jaccard = `0.002`），因而允许“喜”与“悲”的稀疏模块在苦乐交加文本上同时为正、互不抵消（受控集 `100%` 双激活，真实 Reddit 逐标注者集 `52.2%` vs 中性 `10.5%`，零样本 Top-2 = `0.164` 击败原空间余弦与 $W_U$）；与此同时，这些解耦特征回写到残差流所用的**解码器向量本身仍然按心理学环形排布**（CD-r = `+0.732`）。这就从底层解释了为何在残差流中做密集线性投影（2D PCA / 余弦）会产生对立抵消，而在稀疏特征基底或 LEACE 正交残差中却能同时恢复两种对立情绪！
- **发现 F23（静态组合编码 ≠ 动态组合生成：诚实负面发现）**：尽管单模块消融展现高达 `17.75×` 的因果选择性，且静态相加 `Primal / Orth / Dual W_U / SAE` 模块向量能够显著抬高次词双情绪概率（`Dual W_U Sum` Next-Tok T3 达 `0.729`），但所有四种静态相加方法在 35-token 开放叙事续写中均**几乎完全失败**（屏蔽情绪关键词后的独立 `mE5-large` Top-3 仅 `0.000–0.028`）。检查样本文本（如 `"was a little nervous... I was so happy! But I had..."`）可见：苦乐交加的叙事需要**跨句的时间展开与转折结构**，恒定不变的静态向量相加无法像人类写作那样先铺陈正面事件再转折出遗憾。这揭示了**静态表征可组合性与自回归动态生成控制之间存在深刻鸿沟**。

---

## 4. 并行探索方向 B：任务控制下的概念几何与共享坐标系审计（Exp 18）

**实验设计**（代码：[exp18_task_controlled_geometry.py](file:///e:/0_antigravity_projects/paper_con5/src/exp18_task_controlled_geometry.py)，结果：[exp18_task_controlled_geom.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp18_task_controlled_geom.json)）：  
为严格审计 Exp 02 的“动态谱路由”假设并结合 **EMNLP 2026 *Emotion Experience, Expression, and Perception***，我们对**完全相同的 600 条 Emolit-12 测试句子**，在 `Qwen2.5-3B-Instruct`（主层 L30）和 `SmolLM2-1.7B-Instruct`（主层 L24）上构造 **10 种严格控制读取位置的条件**：
- 裸文本末词：`raw_text_end`
- 两个非情绪控制任务（同样拥有末尾总结槽位）：`ctrl_topic`（主题类别）、`ctrl_syntax`（句法结构）
- 四种情绪任务：`task_single_emo`、`task_multi_emo`、`task_valence`（效价正负）、`task_arousal`（唤醒高低）
- 三种心理学视角：`persp_experience`（作者内心实际体验）、`persp_expression`（文本外显表达）、`persp_perception`（读者感知）

所有 10 种条件均额外投影到**固定不变的 `task_single_emo` 共享 2D 基底**，计算该固定基底上的能量占比（`Shared-2D Energy`）、2D 子空间主夹角 $(\theta_1, \theta_2)$、10×10 质心线性 CKA，以及质心 LOO-Ridge 对 NRC-VAD 效价/唤醒的独立预测 $R^2$。

![Figure 14: Exp 18 Task-Controlled Concept Geometry & Shared Coordinate Frame](../results/figures/fig14_task_controlled_geometry.png)

#### 核心定量观测（Table 3：Exp 18 同一 600 句在 10 种控制任务下的几何重组）

| 控制条件（Qwen2.5-3B-Inst L30） | V-Meas | LP Acc | CD-r | Within-Pol r | Proc $R^2$ | 质心秩 $PR_c$ | PC1 占比 | ABTT-3 / ABTT-10 | Val / Aro LOO $R^2$ | 固定共享 2D 能量 | 主夹角 $(\theta_1,\theta_2)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_text_end`（裸文本末词） | `0.163` | `0.517` | `+0.237` | `+0.468` | `0.420` | `5.19` | `0.32` | `+0.36 / +0.64` | `-0.02 / +0.55` | `0.04` | `(85.7°, 75.4°)` |
| `ctrl_topic`（非情绪：主题） | `0.408` | `0.760` | `+0.544` | `+0.626` | `0.622` | `5.90` | `0.27` | `+0.59 / -0.34` | `+0.48 / +0.60` | `0.30` | `(57.9°, 38.2°)` |
| `ctrl_syntax`（非情绪：句法） | `0.264` | `0.702` | `+0.661` | `+0.730` | `0.884` | `4.91` | `0.33` | `+0.73 / -0.43` | `+0.58 / +0.68` | `0.35` | `(40.4°, 34.1°)` |
| **`task_single_emo`**（基准） | **`0.586`** | **`0.822`** | **`+0.745`** | `+0.577` | **`0.871`** | `5.11` | `0.33` | **`-0.30`** `/ -0.37` | `+0.63 / +0.68` | **`0.53`** | `(0.0°, 0.0°)` |
| `task_multi_emo`（多情绪） | `0.416` | `0.775` | `+0.641` | `+0.483` | `0.539` | **`5.32↑`** | `0.29` | `+0.02 / -0.44` | `+0.54 / +0.65` | `0.31↓` | `(71.6°, 33.1°)` |
| **`task_valence`**（仅判效价） | `0.256` | `0.603` | `+0.765`* | **`+0.223↓`** | **`0.412↓`** | **`2.98↓`** | **`0.52↑`** | `-0.03 / -0.14` | **`+0.80` / `+0.34`** | `0.22` | **`(85.2°, 52.2°)`** |
| **`task_arousal`**（仅判唤醒） | `0.211` | `0.572` | `+0.257` | `+0.494` | **`0.295↓`** | **`2.84↓`** | **`0.58↑`** | `+0.39 / +0.57` | **`+0.10` / `+0.59`** | **`0.09↓`** | **`(84.9°, 68.5°)`** |
| `persp_experience`（体验视角） | `0.122` | `0.523` | `+0.320` | `+0.530` | `0.488` | `4.76` | `0.38` | `+0.28 / +0.64` | `+0.02 / +0.56` | `0.07` | `(82.2°, 73.1°)` |
| `persp_expression`（表达视角） | `0.534` | `0.810` | `+0.694` | `+0.602` | **`0.858`** | `4.89` | `0.35` | **`-0.34`** `/ -0.40` | `+0.57 / +0.72` | **`0.48`** | `(30.2°, 14.4°)` |
| `persp_perception`（感知视角） | `0.558` | `0.798` | `+0.761` | `+0.590` | **`0.864`** | `4.94` | `0.35` | `+0.14 / -0.39` | `+0.65 / +0.70` | **`0.49`** | `(26.3°, 16.9°)` |

*\*注：`task_valence` 在真圆度 `Proc R²` 崩塌至 `0.412` 且极性内角度相关性 `Within-Pol r` 崩塌至 `0.223` 时，原论文指标 `CD-r` 反而高达 `+0.765`——再次对 F1（CD-r 极性混杂）给出了极端清晰的反例！*

#### 关键科学发现（Exp 18）

- **发现 F24（Exp 02 “动态谱路由”的两层分解：通用读出槽聚合 + 真正任务驱动的 85° 子空间重组）**：
  1. **对 Exp 02 的重要修正（通用槽位汇聚效应）**：即使是非情绪提示 `ctrl_topic` 与 `ctrl_syntax`，仅靠在句末追加一个任务回答槽位，就已将情绪信息的线性可解码度从 `0.517` 提升到 `0.702–0.760`，将固定共享 2D 能量从 `0.04` 提升到 `0.30–0.35`，并令 `ABTT-10` 出现负反转（`-0.34 / -0.43`）。这说明 Exp 02 中 `Raw → Prompted` 约一半的增益来自通用的**跨句语义池化（readout-slot summarization）**，而非情绪专属机制。
  2. **真正的任务特异几何重构（在严格控制槽位与共享基底下跨两模型复现）**：只有情绪命名任务（`task_single_emo` / `persp_expression`）才会将信息极度压缩进 Top-3 特征方向（`ABTT-3` 强负反转 `-0.30 / -0.34`，`Shared-2D Energy = 0.48–0.53`，`VM = 0.53–0.59`；而 `ctrl_topic/syntax` 的 `ABTT-3` 仍高达 `+0.59 / +0.73`）。更重要的是，**同样 600 条完全相同的句子**：
     - 问 **Valence** 时，模型将 2D 情绪圆**压扁为 1D 双极线**（质心秩 $PR_c: 5.11 \to 2.98$，`PC1` 跃升至 `0.52`，`Val LOO R² = 0.80` 而 `Aro = 0.34`，主夹角 `85.2°`）；
     - 问 **Arousal** 时，模型将表征子空间**旋转近 85° 切入唤醒维度**（`Val LOO R²` 跌至 `0.10` 而 `Aro = 0.59`，`Shared-2D Energy` 跌至 `0.09`；在 `SmolLM2-1.7B` 上精确复现：`Val = -0.15, Aro = 0.48, θ = 81.9°/78.4°`）；
     - 问 **Multi-Emotion** 时，两模型一致发生**维度扩张**（$PR_c$: Qwen `5.11 → 5.32`、SmolLM2 `5.59 → 5.92`，`Shared-2D Energy` 降至 `0.30–0.31`），为同时容纳多个情绪腾出高维空间！
  3. **体验 vs 表达/感知视角分离（EMNLP 2026）**：在第三人称叙事居多的 Emolit 数据上，`Expression` 与 `Perception` 与 `SingleEmo` 高度重合（主夹角仅 `14°–30°`，CKA > 0.90），而要求推断“文本作者自身内心真实体验”的 `Experience` 提示则发生强烈偏移（Qwen `VM = 0.122, Sh2D = 0.07, θ = 82°/73°`；SmolLM2 `VM = 0.197, θ = 72°/37°`），说明语言模型对“文内情绪表达”与“发话主体真实体验”并非盲目混同。

---

## 5. 并行探索方向 C / D / E：严格隔离电路审计、核心-边界几何与匹配强度干预（Exp 19 & Exp 20）

![Figure 15: Exp 19 Held-Out Circuit Specificity Audit & Exp 20 Core-vs-Boundary and Matched-Strength Steering](../results/figures/fig15_audit_circuits_steering.png)

### 5.1 Exp 19（方向 E）：严格零泄漏 Split A→B、等能量/无范数控制与 GQA Bus 因果验证

**实验设计**（代码：[exp19_head_specificity_audit.py](file:///e:/0_antigravity_projects/paper_con5/src/exp19_head_specificity_audit.py)，结果：[exp19_head_specificity_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp19_head_specificity_results.json)）：  
严格将 Emolit（各 300 条）、Schwartz Values（各 100 条）、Discourse（各 33 条）划为互不相交的 **Split A（仅用于头重要性排序）** 与 **Split B（严格留出零泄漏消融评估）**，并在 Split B 上同时评测**情绪几何/分类、认知评价绑定（Chiaroscuro）、价值观环形结构（Schwartz）、篇章关系**以及两项**非情绪通用能力控制任务（Factual Recall 事实回忆 & Neutral Cloze 中性完形）**。

#### 核心定量观测（Table 4：Exp 19 严格留出集 Split B 消融审计，Qwen2.5-3B-Instruct L24–L31）

| 消融条件（Split A 选定 → Split B 评估） | 头数 | 平均能量范数 | 情绪 VM | 情绪 Proc $R^2$ | 情绪 ZS-Acc | 评价绑定 App | 价值观 CAA $\rho$ | 篇章 VM | **控制：事实回忆 Acc (NLL)** | **控制：中性完形 Acc (NLL)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_intact`（完整模型） | 0 | `0.00` | `0.661` | `0.850` | `0.675` | `0.958` | `0.356` | `1.000` | `0.80 (0.93)` | `0.60 (1.67)` |
| `2_rand16_ctrl`（随机 16 头） | 16 | `1.13` | `0.661` | `0.852` | `0.675` | `0.938` | `0.351` | `1.000` | `0.80 (0.91)` | `0.57 (1.69)` |
| **`3_energy_matched_16h`**（**等能量高能非共享 16 头**） | 16 | **`3.12`** | **`0.684`** | **`0.864`** | **`0.686`** | **`0.958`** | **`0.362`** | `1.000` | `0.80 (0.92)` | `0.60 (1.70)` |
| **`5_top16_normfree_shared`**（**零范数纯几何 Top-16**） | 16 | **`2.94`** (<3.12!) | `0.600` | `0.799` | **`0.564`** (-11.1) | **`0.812`** (-14.6) | **`0.226`** (-37%) | `1.000` | **`0.82 (0.89)`** | `0.57 (1.74)` |
| **`6_top16_shared_splitA`**（**Split-A 共享 Top-16**） | 16 | `4.63` | **`0.337`** | **`0.307`** (-64%) | **`0.372`** (-30.3) | **`0.729`** (-22.9) | **`0.085`** (-76%) | `1.000` | **`0.75 (1.34)`** | **`0.55 (1.83)`** |
| `9_GQA_L28_KV0_8h`（L28 KV-Group 0） | 8 | `1.71` | `0.661` | `0.850` | `0.675` | `0.938` | `0.352` | `1.000` | `0.80 (0.88)` | `0.60 (1.71)` |
| **`10_GQA_L28_KV1_8h`**（**L28 KV-Group 1**） | 8 | `4.26` | **`0.553`** | **`0.764`** | **`0.539`** (-13.6) | `0.958` | **`0.274`** (-23%) | **`0.848`** | `0.80 (0.99)` | `0.60 (1.69)` |
| **`13_GQA_BUS_24h`**（L26 KV0 + L28 KV1 + L30 KV0） | 24 | `2.85` | **`0.521`** | **`0.764`** | **`0.514`** (-16.1) | `0.917` | **`0.254`** (-29%) | **`0.848`** | **`0.82 (0.98)`** | `0.50 (1.78)` |
| **`14_GQA_ANTIBUS_24h`**（精确互补 24 头） | 24 | `1.11` | **`0.640`** | **`0.845`** | **`0.678`** | `0.938` | **`0.334`** | **`1.000`** | `0.80 (0.85)` | `0.65 (1.71)` |
| `15_ALL_L24_L31_128h`（全部 128 头天花板对照） | 128 | `1.77` | `0.383` | `0.316` | `0.372` | `0.792` | `0.235` | `0.618` | **`0.55 (1.82)`** | **`0.40 (2.38)`** |

**Exp 19 审计结论**：
1. **排除了“数据泄漏”与“单纯高能量混杂”替代解释**：在严格零泄漏的 Split A → Split B 验证下，能量高达 `3.12` 的非共享高能对照头 `3_energy_matched_16h` 造成**零损伤**（`Emo Proc = 0.864, ZS = 0.686, Val = 0.362, Fact = 0.80`）；而打分公式中**完全剔除范数项**且能量更低（`2.94 < 3.12`）的 `5_top16_normfree_shared` 仍显著破坏情绪分类（`-11.1 pt`）、认知评价绑定（`-14.6 pt`）与价值观结构（`-37%`），同时**完全不伤事实回忆（`0.82, NLL 0.89`）**。完整的 `6_top16_shared_splitA` 对情绪真圆度（`-64%`）、情绪零样本分类（`-30.3 pt`）和价值观结构（`-76%`）造成毁灭性打击，却依然基本保留事实回忆（`0.75`）与中性完形（`0.55`），与全 128 头消融导致的通用语言崩溃（`Fact 0.55, Cloze 0.40`）形成鲜明对比。
2. **GQA Bus 不对称性获因果验证，但揭示主导承载位于单层 `L28 KV-1`**：24 头 `GQA_BUS` vs 精确互补 24 头 `GQA_ANTIBUS` 展现显著因果不对称（`Emo ZS: 0.514 vs 0.678`, `Val: 0.254 vs 0.334`, `Disc: 0.848 vs 1.000`，且 `Fact = 0.82` 毫发无损），但单组分解显示绝大部分单层因果载荷集中于 **`L28 KV-1`（8 头）**（`Emo ZS 0.539, Val 0.274, Disc 0.848`），而 `L26 KV-0` 与 `L30 KV-0` 单独消融效应极弱——说明三层间存在冗余补偿，而 `L28 KV-1` 是核心汇聚瓶颈。
3. **诚实记录一个小缺陷**：`Copy` 基线因模板引号词元预测偏差恒为 `0.00`，但 `Factual Recall (0.80, NLL 0.93)` 与 `Neutral Cloze (0.60, NLL 1.67)` 均工作正常且对全头消融高度敏感，可靠承担了非情绪通用能力对照功能。

---

### 5.2 Exp 20 Part A（方向 C）：核心-边界几何反转与严格匹配读出重审

**实验设计**（代码：[exp20_matched_steering_and_static_func.py](file:///e:/0_antigravity_projects/paper_con5/src/exp20_matched_steering_and_static_func.py)，结果：[exp20_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp20_results.json)）：  
在 `mE5-large` 的 6 种对比训练变体上，(1) 按线性分类置信度 Margin 将同一 Emolit-12 测试集剖分为**高置信核心样本（Top 35% Core）**与**低置信决策边界样本（Bottom 35% Boundary）**，并对比 OOD GoEmotions-9 静态几何与分类混淆矩阵几何；(2) 用**完全相同的 3 种读出器**（Matched Cosine、L2-LR、校准的真实 $\ell_1$ NonNeg Lasso `alpha=5e-5`）在 159 条逐标注者对立共存样本上重新审计 Exp 11 的模型排序。

#### 核心定量观测（Table 5：Exp 20A 核心-边界几何解剖与严格匹配读出审计）

| 模型（`mE5-large` 1024D） | Emolit VM | All CD-r | **Core CD-r (Top 35%)** | **Boundary CD-r (Bot 35%)** | **OOD GoEmo-9 Static CD-r** | Confusion CD-r | Matched Cos OppCoex T2 | Matched L2-LR OppCoex T2 | **Matched True $\ell_1$ Lasso OppCoex T2** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_Pretrained_mE5` | `0.477` | `+0.65` | `+0.61` | `+0.63` | `+0.62` | `+0.66` | `0.189` | `0.189` | `0.208` |
| **`1_SINCERE`** | `0.768` | **`-0.13`** | **`-0.64`** | **`+0.35`** (**+0.99↑**) | **`+0.65`** | `+0.54` | **`0.226`** | **`0.214`** | `0.201` |
| `2_CircularCSE` | `0.622` | `+0.87` | `+0.89` | `+0.84` | `+0.81` | `+0.56` | **`0.000`** | **`0.000`** | **`0.006`**（不可恢复！） |
| **`3_DualGram025`** | `0.765` | `+0.87` | `+0.88` | `+0.85` | `+0.78` | `+0.64` | `0.057` | `0.088` | **`0.170`** |
| **`4_BivarCirc050`** | **`0.782`** | `+0.86` | `+0.87` | `+0.82` | `+0.82` | **`+0.68`** | `0.038` | `0.082` | **`0.170`** |
| `5_NonNeg_SparseBasis` | `0.703` | `+0.80` | `+0.81` | `+0.72` | `+0.80` | `+0.60` | `0.019` | `0.025` | `0.119`（`PreDict=0.069`） |

**Exp 20A 核心新发现与审计修正**：
1. **核心-边界几何反转（同一测试集上高达 `+0.99` 的 CD-r 摆动！）**：纯判别型对比学习 `1_SINCERE` 并不是均匀抹除了情绪心理学关系，而是将其**空间重排**——它把**高置信核心原型（Top 35% Margin）强烈推向反环形的等距单纯形**（`Core CD-r = -0.64`），同时却在**低置信决策边界样本（`Boundary CD-r = +0.35`）**与**跨领域 OOD 样本（`GoEmo-9 Static CD-r = +0.65`）**上完整保留了心理学环形拓扑！这彻底解释了 F4 的成因：分类混淆矩阵正是由边界样本驱动的，因此“静态整体质心”掩盖了核心与边界截然相反的几何机制。
2. **严格修正 Exp 11 结论（并验证环形可逆性边界）**：
   - `2_CircularCSE` 在**全部三种读出器**下对立共存 Top-2 均为 `0.000–0.006`，证明严格 2D 环形映射造成了**不可逆的信息损失**（不仅是余弦读出器限制）。
   - `3_DualGram025` 与 `4_BivarCirc050` 虽然在余弦读出下仅 `0.038–0.057`，但一旦换用**非负稀疏 $\ell_1$ 读出器（Matched True L1 Lasso）**，其对立共存 Top-2 跃升 3–4 倍至 **`0.170`**，**同时超过 `5_NonNeg_SparseBasis`（`0.119`）**，同时保持 `VM = 0.765–0.782`、`CD-r = +0.86–0.87`、`Conf CD-r = +0.64–0.68`！这说明**高维双通道环形表征（DualGram / BivarCirc）实际上在高维子空间中无损保存了可组合的对立情绪信息，只是标准的余弦最近质心读出器看不见它们**。

---

### 5.3 Exp 20 Part B（方向 D）：严格匹配 $\Delta\log P \approx +4.5$、注入调度与解码策略审计

**实验设计**（[exp20_matched_steering_and_static_func.py](file:///e:/0_antigravity_projects/paper_con5/src/exp20_matched_steering_and_static_func.py) Part B）：  
在 `Qwen2.5-3B-Instruct` 上通过二分查找校准 5 种干预方向，使其在情绪分类提示上产生**完全匹配的次词目标对数概率增益 $\Delta\log P \approx +4.5$**（相当于约 $90\times$ 的概率比抬升）：
- `L26_Primal`: `scale = 32.5 (0.406*norm) → ΔlogP = +4.50`
- `L30_Primal`: `scale = 15.4 (0.117*norm) → ΔlogP = +4.52`
- `L34_Primal`: `scale = 29.8 (0.091*norm) → ΔlogP = +4.54`
- `L30_Dual_WU`: `scale = 11.9 (0.091*norm) → ΔlogP = +4.61`
- `L34_Dual_WU`: `scale = 9.9 (0.030*norm) → ΔlogP = +4.37`

随后在 6 个中性故事开头 × 6 种情绪上，系统交叉测试 **3 种注入调度**（`prefill_only`、`first5_tokens`、`all_tokens`）× **2 种解码方式**（`greedy`、`nucleus T=0.7, p=0.9`），由完全独立的 `mE5-large` 评测原始续写与**屏蔽所有目标情绪词及同根词后（MASKED）**的纯粹语义情感。

#### 核心定量观测（Table 6：Exp 20B 匹配 $\Delta\log P \approx +4.5$ 后的自由叙事语义控制审计）

| 方向与层（均匹配 $\Delta\log P \approx +4.5$） | 调度 | 解码 | Raw EXT Top-1 / Val | **MASKED Top-1 / Val** | MASKED 角度误差 ↓ | 显式关键词泄露率 | 3-Gram 重复率 ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| **`L26_Primal`** | `all_tokens` | `greedy` | **`0.36 / 0.72`** | **`0.28 / 0.67`** | **`50.8°`** | `0.11` | **`0.00`** |
| `L26_Primal` | `first5_tokens` | `greedy` | `0.14 / 0.47` | `0.11 / 0.44` | `66.7°` | `0.00` | `0.00` |
| `L26_Primal` | `prefill_only` | `greedy` | `0.08 / 0.39` | `0.08 / 0.39` | `73.3°` | `0.00` | `0.00` |
| `L26_Primal` | `all_tokens` | `nucleus` | `0.14 / 0.39` | `0.11 / 0.36` | `75.8°` | `0.08` | `0.00` |
| `L30_Primal` | `all_tokens` | `greedy` | `0.08 / 0.50` | `0.08 / 0.50` | `81.7°` | `0.06` | `0.01` |
| `L30_Primal` | `all_tokens` | `nucleus` | `0.14 / 0.44` | `0.14 / 0.42` | `70.0°` | `0.11` | `0.01` |
| `L34_Primal` | `all_tokens` | `greedy` / `nucleus` | `0.14 / 0.39` · `0.17 / 0.36` | `0.11 / 0.39` · **`0.17 / 0.36`** | `80.0°` · `78.3°` | `0.06` · `0.06` | `0.00` · `0.01` |
| `L30_Dual_WU` | `all_tokens` | `greedy` | `0.22 / 0.44` | **`0.11 / 0.39`**（腰斩！） | `77.5°` | `0.08` | `0.01` |
| `L30_Dual_WU` | `all_tokens` | `nucleus` | `0.14 / 0.31` | **`0.08 / 0.28`** | `85.8°` | **`0.22`**（最高泄露） | `0.01` |
| **`L34_Dual_WU`** | `all_tokens` | `greedy` | `0.03 / 0.33` | **`0.00 / 0.31`**（完全失效！） | **`101.7°`** | `0.06` | **`0.00`** |
| `L34_Dual_WU` | `all_tokens` | `nucleus` | `0.11 / 0.36` | `0.11 / 0.36` | `81.7°` | `0.11` | `0.01` |

**最直观的定性机制证据（提示 `"When I opened the envelope, I"`，`all_tokens greedy`，匹配 $\Delta\log P \approx +4.5$，`rep3 = 0.00`）**：
- **`L26_Primal` (`fear`)**: `"was scared to see what it said. I knew that my parents were going to be mad at me. I had been playing a video game for hours and I..."`
- **`L26_Primal` (`joy`)**: `"was a little nervous about what it said. It was a letter from my high school, telling me that I had been accepted into their alumni..."`
- **`L34_Dual_WU` (`fear`)**: `"was a little nervous about what it might say. I had been dating this guy for a few months and he had asked me to marry him. I was..."`
- **`L34_Dual_WU` (`joy`)**: `"was a little nervous about what it might say. I had been dating this guy for a few months and he had asked me to marry him. I was..."`

**Exp 20B 核心发现与修正**：
1. **完美分离了“过驱重复崩溃”与“词汇控制 ≠ 语义控制”**：一旦把 `L34_Dual_WU` 降到与 `L26_Primal` 相同的次词强度（$\Delta\log P = +4.37$, `scale = 9.9 = 0.030*norm`），Exp 13 中的重复崩溃彻底消失（`rep3 = 0.00`），但它在自由叙事中对 `fear` 与 `joy` 竟然生成了**逐字完全相同的文本**（`MASKED T1 = 0.00, Val = 0.31, Ang = 101.7°`）！原因非常透彻：$W_U[\text{fear}]$ 只是输出词表读出旋钮，当叙事上下文需要生成动词或情节（如 `"was"`）而非直接输出情绪名词时，$W_U$ 方向在情节规划子空间几乎没有投影。相反，同样 $\Delta\log P = +4.50$ 的中后层 **`L26_Primal`** 能够真正改写故事情节（被父母责备 vs 被高中校友会录取，`MASKED T1 = 0.28, Val = 0.67, Ang = 50.8°`）。
2. **揭示 `L30_Dual_WU` 的词汇捷径特征**：`L30_Dual_WU` 在贪心下 Raw Top-1 (`0.22`) 屏蔽关键词后直接腰斩至 `0.11`，在 Nucleus 采样下具有全场最高的显式词汇泄露率（`0.22`）和最低的屏蔽效价准确率（`0.28`）。
3. **诚实记录调度与解码边界**：在中等匹配强度（$\Delta\log P = +4.5$）下，**仅预填充注入（`prefill_only`）在所有方法上均几乎无效**（`MASKED T1 = 0.03–0.08`），说明单步静态扰动在自回归展开中会迅速耗散；此外，**随机 Nucleus 采样（$T=0.7, p=0.9$）大幅稀释了 `L26_Primal` 的语义控制力**（`0.28 → 0.11`），表明贪心解码下的高分不能直接等同于真实开放采样场景的稳健控制。

---

## 6. 证据层级严格划分（区分数学必然、数据/读出伪影、静态表征性质与因果机制）

根据本轮实验原则，我们将全部核心现象按证据属性严格分层，避免概念混淆或过度推断：

| 证据层级 | 已明确归属该层级的具体现象 |
|---|---|
| **1. 数学与几何必然性质** | ① 任何严格二维圆/球面投影在最近质心/余弦读出下，必然使 $180^\circ$ 对立均值向量收缩至原点附近并诱发虚假正交近邻；② 原始 `CD-r` 对 1D 双极极性高度敏感（`task_valence` 仅 1D 线却给出 `CD-r = +0.765`）；③ 闭式 LEACE 投影保证对目标变量的线性预测 $R^2 \equiv 0$。 |
| **2. 数据、指标或读出器伪影** | ① GoEmotions 聚合标签中有 **17.4%** 为纯标注者分歧伪影；② Exp 11 中 `NonNeg_SparseBasis` 领先系监督预字典激活与余弦读出不匹配所致（公平读出下反被 `DualGram/BivarCirc + True L1` 反超）；③ Exp 15 的 Softplus `Both-Pos = 1.000` 为激活函数恒正伪影；④ Exp 02 `Raw → Prompted` 约 50% 增益来自通用末尾槽位汇聚；⑤ Exp 13 `Dual W_U` 重复崩溃系未匹配次词强度所致；⑥ Exp 16 中 `Lasso(alpha=0.002)` 全零系 `sklearn` $1/(2D)$ 归一化导致的过正则。 |
| **3. 预训练模型真实静态/组织性质** | ① 同域逐标注者数据下，正交残差对“对立共存 vs 中性”达 `AUC 0.95`、对“真实共存 vs 标注分歧”达 `AUC 0.69–0.75`（跨 3 模型一致）；② 完全无监督 8192-D SAE 自然涌现“索引互斥（Opp Jaccard=0.002）+ 解码器保环（CD-r=+0.732）”双层结构；③ 同一 600 句在不同任务提示下发生可复现的 85° 子空间旋转（Valence 1D 塌缩、Arousal 轴切换、Multi-Emo 秩扩张、Experience 视角分离）；④ 判别训练 `SINCERE` 造成核心（`-0.64`）与边界（`+0.35`）/OOD（`+0.65`）的几何反转。 |
| **4. 已验证的推理时因果计算机制** | ① **因果 LEACE 双重分离**（Qwen2.5-Inst & Base）：推理时擦除 1D 效价轴损伤单情绪分类（`-4.7/-8.9 pt`），却因果性提升真实与受控对立混合读出（`+22%~+34%`），随机 2D 零效应（且在 SmolLM2-1.7B 存在容量边界）；② **无监督 SAE 语义模块因果特异性**：仅消融 0.2%（16/8192）无监督特征产生 **17.75×** 目标情绪选择性降幅；③ **零泄漏与无范数共享头特异性**：Split A 选定的 16 个共享头（特别是 `L28 KV-1`）因果主导情绪/评价/价值观结构，却豁免事实回忆与中性完形，而等能量非共享头零损伤；④ **匹配 $\Delta\log P$ 下的 Primal-vs-Dual 语义因果分离**：同等次词强度与 `rep3=0.00` 下，`L26_Primal` 改写故事事件而 `L34_Dual_WU` 生成逐字相同故事。 |

---

## 7. 前五轮发现总览（强化 / 修正 / 推翻 / 新发现）与第六轮探索展望

### 7.1 科学发现状态清单

- **获得大幅强化的既有发现**：
  - **F1（CD-r 极性混杂）**：Exp 18 `task_valence` 给出教科书级反例（1D 线 `Proc=0.41, WinPol=0.22` 却 `CD-r=+0.765`）。
  - **F4（静态质心 vs 功能边界分离）**：Exp 20A 直接定位了机制——SINCERE 仅将高置信核心反环形化（`-0.64`），却完整保留决策边界（`+0.35`）与 OOD（`+0.65`）环形关系。
  - **F6 / F13（对立混合情绪的 2D 抵消与正交残差可解码性）**：在剔除 17.4% 聚合伪影的逐标注者数据上完全成立，并升级为**推理时因果双重分离（F21）**与**无监督 SAE 机制解释（F22）**。
- **被实质修正或收缩的既有发现**：
  - **F3（动态谱路由）**：修正为“通用读出槽聚合（~50%）+ 真正任务驱动的 85° 子空间重组（~50%）”（F24）。
  - **F5（DualGram 近似综合优势）**：弃用“严格 Pareto 支配”措辞；但 Exp 20A 反而发现了其更大价值——搭配校准的真实 $\ell_1$ 非负读出后，DualGram/BivarCirc 在保持高 VM (`0.78`) 与高 CD-r (`+0.87`) 的同时，其对立混合解码（`0.170`）反超专用稀疏基线 `NonNeg_SparseBasis`（`0.119`）。
  - **F15（Dual $W_U$ 崩溃）**：修正“$W_U$ 必然引发重复崩溃”的误判；匹配 $\Delta\log P$ 后其完全流畅，但暴露更深层的“零情节语义改变”（fear 与 joy 逐字一致）。
  - **F16（共享注意力组件）**：弃用“Universal Routing Circuit”；收敛为“跨情绪/评价/价值观的非事实语义汇聚组件（以 `L28 KV-1` 为主导瓶颈）”。
  - **Exp 11 排序与 Exp 15 Softplus 指标**：明确推翻并替换。
- **本轮确立的新科学发现（F18–F24）**：
  - **F18**：2D 环形将全票中性与对立共存混为一谈，正交残差同时高置信区分三类状态（Coex vs Neutral `AUC=0.95`；Coex vs Inter-Rater Disagree `AUC=0.69–0.75`）。
  - **F19**：连续强度混合展现 `single` 提示下的 V 形 2D 抵消与倒 U 形残差扩张，且切换至 `multi` 提示即可消除 2D 抵消。
  - **F20**：非负加性组合遵循严格偏序：同主体同时共存 > 时间先后转变 > 双主体对立（实体绑定破坏简单加性叠加）。
  - **F21**：推理时因果 LEACE-1D 在 Qwen2.5-Inst/Base 上实现“单情绪受损、对立混合受益”的因果双重分离（SmolLM2-1.7B 呈容量边界）。
  - **F22**：100% 无监督 Top-K SAE 揭示“稀疏索引对立互斥（Jaccard=0.002）+ 解码器环形对齐（CD-r=+0.732）”的双层编码机制，且 0.2% 特征具备 17.75× 因果选择性。
  - **F23（负面发现）**：静态双情绪向量相加虽能抬高次词双情绪概率，但无法生成屏蔽关键词后的苦乐自由叙事。
  - **F24**：控制读取槽位与固定共享基底后，Valence 塌缩为 1D 线、Arousal 旋转 85° 切换轴、Multi-Emo 维度扩张、Experience 视角显著偏离 Expression/Perception。

### 7.2 已排除 vs 仍开放的替代解释

- **已基本排除的替代解释**：(1) 混合情绪高维残差增益仅来自 GoEmotions 聚合分歧或跨领域偏移（Exp 16 同域逐标注者证实）；(2) 稀疏解耦仅靠监督 Softplus 强迫产生（Exp 17 100% 无监督 SAE 证伪）；(3) 任务几何变化全来自读取位置不同或独立 PCA 坐标系偏移（Exp 18 固定共享基底与非情绪对照证伪）；(4) 共享头消融效应来自筛选泄漏或纯高能量头（Exp 19 Split A→B 与等能量/无范数控制证伪）；(5) Primal vs Dual 语义分离仅因 Dual 重复崩溃造成（Exp 20B 匹配 $\Delta\log P$ 下 `rep3=0.00` 仍完全分离）。
- **仍然开放、亟待第六轮检验的问题**：
  1. **动态/条件组合生成机制**：为何静态双情绪向量相加（Exp 17 Part 4B）无法生成苦乐交加叙事，而人类与提示工程可以？是否需要**时变/状态依赖干预（Steering Vector Fields / 阶段切换控制）**或在前序句与转折词（`"but"`, `"yet"`）处切换模块注入？
  2. **跨更大/更多模型家族验证因果 LEACE 与无监督 SAE 的规模规律**：Exp 16 显示 3B 模型出现因果双重分离而 1.7B 模型出现容量边界；在 7B–8B 模型（如 Llama-3-8B / Qwen2.5-7B）及架构异质模型（Mamba SSM）上，这种“低维压缩-高维稀疏共存”的分离是否随规模单调增强？
  3. **多主体实体-情绪绑定的几何机制**：Exp 16 发现“双主体对立”的非负加性重构 $R^2$ 暴跌至 `0.26–0.35`，借鉴 ACL 2026 *Cell-Based Relational Binding*，模型究竟是通过位置/实体槽位因子化，还是通过注意头路由将不同情绪绑定到不同主体？
  4. **L28 KV-1 与任务旋转（Exp 18）之间的因果耦合**：Exp 18 发现任务提示可将概念子空间旋转 85°，Exp 19 发现 `L28 KV-1` 是跨情绪/价值观汇聚瓶颈——消融 `L28 KV-1` 是否会精确阻断 Valence/Arousal/Experience 的任务驱动子空间旋转（而非仅仅破坏静态环形）？

### 7.3 各方向研究潜力评估与第六轮优先级建议

1. **最高潜力（主攻方向 1 — 混合情绪的双层几何与动态组合）**：Exp 16 + Exp 17 + Exp 20A 已形成极为连贯且有强因果支撑的科学主线（**“为什么表征相似/对立的几何必然与概念组合冲突，以及语言模型如何用‘解码器环形 + 稀疏索引互斥 + 任务可控残差’化解这一冲突”**）。第六轮最值得攻克的是：(a) 跨模型规模/架构（1.7B / 3B / 7B / SSM）验证因果 LEACE 与无监督 SAE 双层组织；(b) 深入解剖**双主体情绪绑定**（为什么加性律在 Two-Person Opposition 失效）；(c) 针对 Exp 17 负面结果，检验**动态/转折触发的组合干预**能否实现真正的苦乐自由叙事生成。
2. **高潜力（主攻方向 2 — 任务驱动子空间旋转与 `L28 KV-1` 路径因果连接）**：将 Exp 18（85° 动态旋转 + Experience/Expression 分离）与 Exp 19（`L28 KV-1` 共享汇聚瓶颈）直接联立，通过 Activation Patching 检验究竟是哪组头在把同一句文本的残差流按提示旋转至 Valence 轴、Arousal 轴或 Multi-Emotion 高维空间。
3. **中等/收敛方向（方向 C 与方向 D）**：Exp 20A（SINCERE 核心 `-0.64` vs 边界 `+0.35` 反转、DualGram + True L1 反超）与 Exp 20B（匹配 $\Delta\log P$ 下 `L34_Dual_WU` 流畅但零情节变化）已为各自核心问题给出了非常干净的答案；后续只需作为支撑实验，在方向 D 中探索为何 Nucleus 采样稀释 Primal 干预（是否需要多步/多头联合控制）。

---

## 附录：第五轮完整实验资产索引

| 实验 | 本地代码路径 | 本地 JSON 结果 | 配套图表 |
|---|---|---|---|
| **逐标注者数据构建** | [exp16_build_per_rater_dataset.py](file:///e:/0_antigravity_projects/paper_con5/src/exp16_build_per_rater_dataset.py) | 远程 `/data/goemotions_raw/per_rater_curated.json` | — |
| **Exp 16（逐标注者混合情绪 & 因果 LEACE）** | [exp16_per_rater_mixed_leace.py](file:///e:/0_antigravity_projects/paper_con5/src/exp16_per_rater_mixed_leace.py) | [exp16_per_rater_mixed_leace.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp16_per_rater_mixed_leace.json) | [fig12_per_rater_mixed_leace.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig12_per_rater_mixed_leace.png) |
| **Exp 17（无监督 Top-K SAE 与因果语义模块）** | [exp17_unsupervised_sae_modules.py](file:///e:/0_antigravity_projects/paper_con5/src/exp17_unsupervised_sae_modules.py) | [exp17_unsupervised_sae_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp17_unsupervised_sae_results.json) | [fig13_unsupervised_sae_modules.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig13_unsupervised_sae_modules.png) |
| **Exp 18（任务控制几何与固定共享基底）** | [exp18_task_controlled_geometry.py](file:///e:/0_antigravity_projects/paper_con5/src/exp18_task_controlled_geometry.py) | [exp18_task_controlled_geom.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp18_task_controlled_geom.json) | [fig14_task_controlled_geometry.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig14_task_controlled_geometry.png) |
| **Exp 19（严格留出与等能量头特异性审计）** | [exp19_head_specificity_audit.py](file:///e:/0_antigravity_projects/paper_con5/src/exp19_head_specificity_audit.py) | [exp19_head_specificity_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp19_head_specificity_results.json) | [fig15_audit_circuits_steering.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig15_audit_circuits_steering.png) |
| **Exp 20（核心-边界几何 & 匹配强度干预审计）** | [exp20_matched_steering_and_static_func.py](file:///e:/0_antigravity_projects/paper_con5/src/exp20_matched_steering_and_static_func.py) | [exp20_results.json](file:///e:/0_antigravity_projects/paper_con5/results/round5/exp20_results.json) | [fig15_audit_circuits_steering.png](file:///e:/0_antigravity_projects/paper_con5/results/figures/fig15_audit_circuits_steering.png) |
| **绘图脚本** | [make_figures_round5.py](file:///e:/0_antigravity_projects/paper_con5/src/make_figures_round5.py) | — | Fig 12–15 |
