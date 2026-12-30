# 我们和同行在测同一件事吗？

已有研究用姐妹细胞估计预测能力，也用克隆结局比较模型。splitfate 进一步追问，在同一批克隆上，模型的概率误差与独立培养的姐妹细胞所提示的最低误差相差多少？

这个差距只有在条码能识别共同祖先、给定起点后两孔独立且可互换时，才有[起点上限](../method.md)的含义。早期表达可能漏掉信息，现有模型未必能达到这个上限。

## 已经做了哪些比较

| 研究 | 具体比较 | 结论的范围 |
|---|---|---|
| [LARRY 双类别题](larry.md#与-fatescore-对照) | 按 fatescore 的筛法找到 567 个克隆，其中 190 个也满足本题两孔要求。原始游走在交集上的 AUROC 为 **0.785**，表示它把中性粒占优的克隆排在单核占优的克隆前面的能力 | [论文表 2](https://arxiv.org/html/2611.36326v1#S4)的连接图游走为 0.810。样本、建图细胞和终点都不同，不能据此判断哪种实现更好 |
| [LARRY 和 CellTag-multi 的五次抽样](sampling.md) | 每次让 [CellRank、CoSpar、最优传输](../guides/method.md)和游走共用 9,000 个细胞。分别比较原始预测和用训练克隆校准的预测 | 直接使用时三种方法都高于原始游走。校准后次序会变。事后检查发现，它们的点估计均未超过逻辑回归。五次抽样共享评估克隆，不能算五次独立验证 |
| [STRACK](strack.md) 的[探索性指标](metrics.md) | 在同一次六类祖细胞状态的留出预测上，看概率误差（Brier）、预测比例离观测比例多远（总变差距离）和主导类型的排序（宏平均 AUROC） | Brier 和主得分共用一项损失。另两项不能与起点上限相减。只比较本次参评方法，未在这里重跑上述三种已发表方法 |

## 同行的任务与划分

预印本按链接所示版本引用。

| 工作 | 原文怎么测 | 对照时要区分什么 |
|---|---|---|
| [Weinreb 等，Science，图 3、5](https://doi.org/10.1126/science.aaw3381) | 以克隆的主导类型为目标，比较早期表达和分开培养后姐妹细胞提供的信息。另测中性粒与单核的命运偏向 | 主导类型会丢掉混合比例。姐妹细胞提供的参照已有先例 |
| [PRESCIENT，图 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163769/) | 在既定测试细胞上比较中性粒在两类中的比例，报 Pearson 相关系数和比例超过一半的 AUROC，并列出留出克隆提供的参照 | [335 个细胞复算](larry-published.md)只核对公开预测。相关性和排序都可能很高，概率仍可能偏大或偏小 |
| [CoSpar，图 4](https://doi.org/10.1038/s41587-022-01209-1) | 看预测的中性粒与单核偏向同谱系观测的 Pearson 相关性，比较不同谱系信息量 | 本项目只接入依赖细胞状态的模式，不能代表同时提供谱系信息时的能力 |
| [CellRank，图 4f](https://pmc.ncbi.nlm.nih.gov/articles/PMC8828480/) | 重编程成功和失败的细胞按天配平，随机分出 60% 训练、40% 测试。用命运概率训练逻辑回归，报 AUROC | 本项目按整个克隆留出，运行的是 [CellRank 2](https://doi.org/10.1038/s41592-024-02303-9) 的实验时间方法 |
| [CellTag-multi，方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC11180607/) | 早期单细胞预测克隆的离散标签，分层五折重复五次，报准确率和按类别样本数加权的 F1 | 分层保证类别比例，按克隆留出保证同一克隆不跨训练和测试。两者解决的问题不同 |
| [MultistageOT](https://pubmed.ncbi.nlm.nih.gov/41379995/) | 汇总姐妹细胞计数，比较每个早期细胞的预测和观测分布，另看主导类型准确率。距离公式见[预印本式 13](https://arxiv.org/html/2502.05241v1) | 本项目先让各孔等权，再让各克隆等权。细胞多的孔不会占更大权重 |
| [fatescore，预印本，§2、附录 C](https://arxiv.org/html/2611.36326v1) | 克隆内平均预测，比较各方法相对无方向游走的 AUROC 增量，按克隆配对重抽。另做六类一对其余的宏平均 | 只有图和终点相同才能单独比较方向信息的贡献。预测到结局也不能证明学会了动态过程 |
| [FateMultiplicity，预印本](https://arxiv.org/html/2610.11185v1) | 留出克隆的一名成员，用其余成员预测其类型，得到姐妹分类准确率参照 | 这里比较独立培养分支之间的分歧，且和模型使用同一种概率损失 |
| [LCL，ICML 2026，预印本](https://doi.org/10.1101/2024.10.28.620670) | 用对比学习让同一克隆的细胞靠近，再用线性解码器预测克隆后来的细胞组成，报 KL 散度。正文按细胞划分训练和测试，附录另有其他划分，这里没有读到附录 | 同一克隆共享同一个结局，按细胞划分时会同时出现在两边。[姐妹网络](sister-network.md)检验同一思路在没见过的克隆上还剩多少提高 |
| [Deep Lineage，Cell Systems 2026](https://doi.org/10.1016/j.cels.2026.101759) | 用循环神经网络学习同一克隆多个时间点的表达。[预印本](https://doi.org/10.1101/2024.04.25.591126)在留出克隆上报命运分类准确率 77%，CoSpar 为 65% | 目标是单一类别的准确率。本项目预测各类比例，并与同一批克隆的上限比较 |

## fatescore 的版本与样本

[预印本第一版](https://arxiv.org/html/2611.36326v1#S2)的三道二分类题各有 567、667、304 个克隆。18 种方法合计 48 项比较中，36 项低于无方向游走，12 项分不出差异。六类任务另有 StationaryOT 的例外。

[作者的复算说明](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/REPRODUCE.md#L44-L84)扩大到 26 种方法、78 项比较。LARRY 上 Pyro-Velocity 和 cellDancer 的 AUROC 超过游走，Holm 校正后只有前者仍通过。主表和去方向实验的游走分别为 0.808 和 0.810。这里引用作者报告，未重跑完整图。

- [原任务的标签](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/02b_labels.py#L14-L55)合并晚期各天、各孔的计数。[入选条件](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/99_calibrated_table.py#L45-L81)要求至少三个成熟后代，且中性粒或单核占优。[图的默认输入](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/29_expression_kernel.py#L72-L141)包括完整的 49,302 个细胞。本项目排除带条码的晚期细胞，另要求两孔都有目标类型。上表的 190 个交集克隆中有 115 个中性粒占优。
- [用一孔预测另一孔](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/16_ceiling_ci.py#L47-L98)和[只用来源孔训练](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/22_matched_ceiling.py#L53-L114)都在同一批克隆上比较姐妹参照和模型的排序。作者还用[分层模型](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/57_label_ceiling.py#L124-L192)区分克隆和孔内波动，用[重新拟合](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/72_label_param_uncertainty.py#L1-L20)估计不确定性。这些比较已有先例。
- 用一孔的实测比例预测另一孔的随机后代，两个方向平均的平方损失为 `1 − p₁·p₂ + ‖p₁ − p₂‖²/2`。本项目用前一部分 `1 − p₁·p₂` 估计完整起点下的损失。后一项来自两孔实测比例的差异，不能从 AUROC 换算出来。两种参照改变绝对差距，但在固定目标和同一批预测下，模型之间的损失差不变。

## 统计方法的来源

- [Mimori 等](https://proceedings.mlr.press/v130/mimori21a/mimori21a.pdf#page=4)用条件独立的重复分类标签校正平方误差。[Diedrichsen 等](https://arxiv.org/pdf/2007.02789#page=6)用独立分组的差向量内积估计平方距离。[Huang 附录 E](https://arxiv.org/html/2612.35243v1#A5)用重复实验的误差乘积比较预测。这里以分开的培养孔为重复单位，同一孔内的后代可以相关。
- [Xu、Reiss 和 Cribben](https://doi.org/10.1111/biom.13287)用组内与组间平方距离之比估计重复性。每孔一个后代时，类别指示向量的平方距离恰好是类别不一致指示量的两倍。每孔细胞数不同时，直接汇总全部细胞对会改变权重。
- [Pospisil 和 Bair](https://doi.org/10.1371/journal.pcbi.1009212)讨论了重复观测的噪声校正。分子与分母分别校正，不能保证比值无偏。[起点上限](../method.md)还依赖两孔的条件独立性。若两孔共享额外扰动，只凭重复性不能判断信息来自哪里。

## 第二个早期细胞能补回多少信息？

在 [LARRY](larry.md) 中，307 个评估克隆有 193 个早期只测到一个细胞。[CellTag-multi](celltag.md) 中对应的是 382 个中的 269 个。[STRACK](strack.md) 有 188 个评估克隆，60 个只测到一个早期细胞。三套实验能做双早双孔配对的评估克隆分别有 114、113、128 个。直接比较早期测到一个和多个细胞的克隆，会把克隆大小、存活和取样差异混进来。

只有一孔结局的克隆也能参加同一批克隆的配对比较，这样可用数增加到 445、295、618 个。[姐妹细胞实验](dose.md)固定克隆，只改变可见的细胞数。[克隆扩增造成的选择偏差](https://doi.org/10.1093/bioinformatics/btae483)仍限制结果能推广到哪些克隆。

[CellTag-multi](https://pmc.ncbi.nlm.nih.gov/articles/PMC11180607/) 比较了姐妹细胞的 RNA 和 ATAC 联合输入与单独 RNA。这里两次测量都是 RNA。fatescore 另有[拆分测序读数](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/15_readsplit_ci.py#L1-L12)和[改变训练克隆数](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/code/76_learning_curve.py#L1-L14)的实验。测得更深、测更多姐妹和增加训练克隆是三个不同的问题。

## 工程上怎样让人复核

- [按细胞随机划分的泄漏研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC13596545/)指出，同一克隆的标签可被姐妹细胞泄露。这里只按克隆留出，预处理、校准、选参也要隔离留出答案。固定预测的重抽不含重新训练的波动。
- [OpenProblems](https://openproblems.bio/documentation/advanced_topics/safeguards/) 把方法能读的输入与答案分开，另设正负对照。这里可以用模拟真概率和打乱克隆的预测检验计分程序，两者都不进入真实方法排名。
- [scTimeBench](https://github.com/li-lab-mcgill/scTimeBench/blob/53f3af2cb37b57ce792c25edd23cfb5ca48d262b/docs/source/base_run.rst#L125-L152) 在评测前检查方法输出和指标所需输入。只有汇总成绩时，不能据此补算逐克隆排序。
- [fatescore 复算索引](https://github.com/xuanruihuang/fatescore/blob/61324a71569b87339e56d9542a29be32ae418f9a/REPRODUCE.md) 逐图表标出命令和输出。复核本项目时，从[数据入口](../../benches/README.md)找到原始文件指纹、筛选和运行方式，再对照各研究的结果文件。
