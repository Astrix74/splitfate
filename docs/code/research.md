# 研究、外部方法和工具

[阅读路线](README.md) · [生成方式](../../tools/source_map.py)

## benches/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`benchmark_table.py`](../../benches/benchmark_table.py) | 从两份培养主问题的抽样成绩单生成双语首页总表。运行 python benches/benchmark_table.py 更新。 |
| [`bridge.py`](../../benches/bridge.py) | 校验五次抽样账目，在同一抽样的克隆上保留原始方法、校准与全部配对指标。 |
| [`cohort.py`](../../benches/cohort.py) | 把体检通过的类别题拆成只含早期观测的克隆表和按分支计数的答案。 |
| ↳ `Cohort` | 按克隆对齐训练与评估材料，单支辅助任务没有可估计的分孔重复性。 |
| [`contrasts.py`](../../benches/contrasts.py) | 以单支训练、双支留出检验分差，并直接分解同孔配对和按记录加权的影响。 |
| [`coordinates.py`](../../benches/coordinates.py) | 在原评估克隆上更换坐标，复用原种子与同一套配对计分。 |
| [`dose.py`](../../benches/dose.py) | 在同一批留出克隆上，比较不同早期姐妹细胞数和测序深度的预测损失。 |
| [`downloads.py`](../../benches/downloads.py) | 真实数据共用的下载和指纹检查。只有完整且指纹一致的文件才能替换已有文件。 |
| [`exchange.py`](../../benches/exchange.py) | 在克隆和采样日固定边际下分解异孔不一致率，并用条件随机分配检验额外差异。 |
| [`expression.py`](../../benches/expression.py) | 为各培养实验分别从表达量建立主成分坐标，拟合只使用指定的无条码细胞。 |
| ↳ `SelectedGenes` | 一套坐标选中的基因。保留所有细胞的表达量，均值和标准差只来自用于建坐标的无条码细胞。 |
| [`frozen.py`](../../benches/frozen.py) | 锁定同一批培养克隆，复算历史表、单支训练估计和分孔单位对照。 |
| [`hidden.py`](../../benches/hidden.py) | 按姐妹细胞量出的协方差模拟命运，检验不同隐藏份额能否重现既有观测。 |
| ↳ `Experiment` | 仅保留模拟所需的总体参数和样本量，双早在前，补充训练用的单早在后。 |
| [`method_comparison.py`](../../benches/method_comparison.py) | 两套小鼠培养实验共用的判卷和汇总步骤，确保游走与三种已发表的方法使用同一批细胞。 |
| [`metrics.py`](../../benches/metrics.py) | 对同一批留出预测补算概率损失、比例距离和主导类别排序，不参与模型选择。 |
| [`network.py`](../../benches/network.py) | 在培养主问题上按克隆选择神经网络，比较五个训练种子及其平均概率。 |
| ↳ `Params` | 一层隐藏单元的数量、L2 正则强度和全批次更新次数。 |
| ↳ `_Ensemble` | 在同一训练折上用五个种子各拟合一次，保留原始类别顺序。 |
| ↳ `Submission` | 每折创建新答卷，选择平均概率或其中一个种子的概率。 |
| [`reference.py`](../../benches/reference.py) | 只从两支比例和已锁定预测重建经验孔参照，检验两种参照是否改变相对位置。 |
| [`reliability.py`](../../benches/reliability.py) | 把两孔比例和留出概率变成可配对的误差、相关性敏感阈值和独立评估检验。 |
| [`repeated_trials.py`](../../benches/repeated_trials.py) | 对照枚举真值，测量分孔重复性、留出概率分差及有限样本检验的失效范围。 |
| ↳ `Scenario` | 一项合成试验的固定参数。每孔 m 个细胞，s 和 a 分别控制起点和观测信号。 |
| [`research.py`](../../benches/research.py) | 公开研究共用的题目选择、体检停止、配置核对和汇总写出。 |
| [`sampling.py`](../../benches/sampling.py) | 固定培养主问题的克隆与分折，逐次比较五批细胞上的三种方法和随机游走。 |
| [`scaling.py`](../../benches/scaling.py) | 事后比较逐细胞逻辑回归的两种缩放，并与已锁定的姐妹网络损失配对。 |
| [`sister.py`](../../benches/sister.py) | 在内外两层克隆留出中，比较缩放、姐妹方向和小网络对命运比例预测的影响。 |

## benches/celltag/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`fetch.py`](../../benches/celltag/fetch.py) | 下载 CellTag-multi 的克隆表、九个 RNA 文库和作者注释，逐文件核对 SHA-256。 |
| [`prepare.py`](../../benches/celltag/prepare.py) | 核对 CellTag-multi 文库，按 RNA 细胞编号拼接谱系和类型，用无克隆标签的细胞拟合表达坐标。 |
| ↳ `Cell` | 进入谱系表的一行，与所在 GEO 表达矩阵的一列对应。缺少克隆编号和缺少类型分别留空。 |
| [`run.py`](../../benches/celltag/run.py) | 判 CellTag-multi 的两道题和两项坐标对照，也可单独比较主问题的逐细胞命运表。 |

## benches/fatemap/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`barcodes.py`](../../benches/fatemap/barcodes.py) | 按原作者的计数顺序从大型条码表追溯克隆，再用 GEO 细胞编号检验两份培养的对应关系。 |
| ↳ `Experiment` | 固定一次独立加条码实验的来源、计数规则和表达质控上界，避免按成绩调整筛法。 |
| ↳ `Barcodes` | 区分原表有读段、条码计数达标和最终能分配克隆编号三种情况，供两种参考细胞筛法使用。 |
| [`diagnostics.py`](../../benches/fatemap/diagnostics.py) | 在分类规则确定后核对培养差异和种子敏感性，所有比较只用两份培养都检出的克隆。 |
| ↳ `Pairs` | 把成对细胞映射到克隆和培养，保留每个克隆在各培养中的细胞数。 |
| [`fetch.py`](../../benches/fatemap/fetch.py) | 从 Figshare 只取四个条码表，从 GEO 下载各文库的三份文件。写入前核验原始指纹。 |
| [`prepare.py`](../../benches/fatemap/prepare.py) | 将两份 GEO 表达矩阵按细胞编号与 Figshare 条码对应，质控后用无条码细胞建立状态。 |
| ↳ `Culture` | 一个样本通过质控的细胞和稀疏计数。两份培养合并前核对基因编号和名称。 |
| [`run.py`](../../benches/fatemap/run.py) | 先体检再计算各研究的上限和分类对照，独立核对跨实验条码，只发布汇总。 |
| [`states.py`](../../benches/fatemap/states.py) | 按指定参考细胞定义表达坐标、状态和名称，给其余细胞分配最近的状态。 |
| ↳ `States` | 供体检使用的主成分、正式分类及各项对照的分类，行序与输入细胞一致。 |

## benches/iep/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`fetch.py`](../../benches/iep/fetch.py) | 下载 iEP 的公开克隆表、九个早期文库和八个仅用于列名核对的晚期前缀。 |
| [`keys.py`](../../benches/iep/keys.py) | 只用 RNA 克隆键、文库和采样日划定 iEP 纳入范围。此模块没有结局字段。 |
| ↳ `Cell` | 一个已分配克隆的细胞。用完整标识符区分相同序列的不同文库。 |
| ↳ `Cohort` | 一个生物重复的早晚细胞。linked 指早晚均观测到，eligible 另要求至少两个早期细胞。 |
| [`prepare.py`](../../benches/iep/prepare.py) | 分别处理两个 iEP 生物重复。先拟合和体检第 3 天，再单独保存第 21 天观测。 |
| [`quality.py`](../../benches/iep/quality.py) | 不读取晚期结局或表达，核验 iEP 早期稀疏计数和早晚索引，报告分重复容量。 |
| ↳ `Prefix` | 只允许访问已取得的 HDF5 前缀，保留按文件尾定位的原始语义。 |
| ↳ `Lane` | 一份早期文库的全部真实列名和内源表达特征掩码。 |

## benches/larry/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`fetch.py`](../../benches/larry/fetch.py) | 从论文数据页下载 LARRY 三个实验的小文件。加 --full 同时下载培养实验的表达矩阵。 |
| [`geo.py`](../../benches/larry/geo.py) | 从 GSM4185642 恢复培养类别题，不填造镜像未提供的拟时序。 |
| [`prepare.py`](../../benches/larry/prepare.py) | 把 LARRY 的三个实验分别写成谱系表和按细胞编号对齐的特征。完整制表需先运行 fetch.py --full。 |
| [`published.py`](../../benches/larry/published.py) | 从公开固定预测复算两篇 LARRY 论文的指标，不训练模型或修改项目成绩。 |
| [`run.py`](../../benches/larry/run.py) | 先体检再判 LARRY 三项研究，保存不含克隆明细的汇总。三份命运表齐全时另判培养实验的主问题。 |

## benches/quickstart/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`prepare.py`](../../benches/quickstart/prepare.py) | 用同一份模拟谱系重建入门研究、通用试卷和一份只看早期表达的预测表。 |

## benches/sisseq/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`fetch.py`](../../benches/sisseq/fetch.py) | 按已核对的公开记录下载 SIS-seq 的两份原文件。小鼠参考注释只用于复核行名。 |
| [`prepare.py`](../../benches/sisseq/prepare.py) | 把每克隆一份的早期合池表达与独立计量的晚期孔分开写表，不拟合跨克隆的变换。 |
| [`quality.py`](../../benches/sisseq/quality.py) | 只按技术条件核对 SIS-seq 早期池和末期两孔的可用性，不汇总任何亚型或模型结果。 |
| ↳ `Record` | 一份早期 RNA 文库和它的两个孔位。盲检阶段不保留实测值。 |

## benches/strack/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`annotations.py`](../../benches/strack/annotations.py) | 从已核验的 STRACK 双层 gzip RDS 中读取细胞表。仅支持该表之前出现的 R 序列化类型。 |
| ↳ `_Found` | 读完目标数据框即退出嵌套的 R 对象，不再展开后续的表达矩阵。 |
| ↳ `_Reader` | 按大端整数读取 R XDR v3。引用表仅存属性名，数值矩阵按块跳过。 |
| [`fetch.py`](../../benches/strack/fetch.py) | 下载 STRACK 的四个表达文库及细胞注释，绑定研究所用的 GEO 文件指纹。 |
| [`prepare.py`](../../benches/strack/prepare.py) | 按细胞编号连接 STRACK 注释和表达量，输出 WT 谱系表、正式坐标和早期对照。 |
| ↳ `Cell` | 谱系表的一行。细胞编号包含文库前缀，克隆编号保留供体后缀。 |
| ↳ `Library` | 单个表达文库的行、列索引。矩阵里未注释或不在研究范围的细胞没有入选列号。 |
| [`run.py`](../../benches/strack/run.py) | 体检后评估 STRACK 的主次问题，并单独检查供体条码和仅早期建坐标的结果。 |

## benches/watermelon/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`fetch.py`](../../benches/watermelon/fetch.py) | 下载 PC9 时间序列的两份 GEO 文件，用原文件指纹区分 pooled 与时间序列。 |
| [`lineages.py`](../../benches/watermelon/lineages.py) | 只从各时点的谱系编号和分支覆盖筛选候选克隆，分开记录两种防串折规则的损耗。 |
| [`prepare.py`](../../benches/watermelon/prepare.py) | 把同一份 Watermelon 计数表按两种盲筛规则制成研究，只从第 0 天无标签细胞拟合坐标。 |
| [`quality.py`](../../benches/watermelon/quality.py) | Watermelon 数据盲检。只报告矩阵、文库与元数据的技术一致性，不输出表达或结局。 |
| ↳ `Record` | 盲筛所用的元数据。cell 是隐含行名，tags 为空表示未检出谱系编号。 |

## methods/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`common.py`](../../methods/common.py) | 独立脚本共用的读写入口。先隔离判卷用的后代，再调用方法，最后补全命运表的列。 |
| ↳ `States` | 方法能看到的细胞按日期和编号排列，所有早期细胞排在最前。 |
| ↳ `_Cell` | 读谱系表时只保留允许入选的行。按日期、编号排序，抽样时必须保留带条码的早期细胞。 |
| [`run_cellrank.py`](../../methods/run_cellrank.py) | 用 CellRank 2.4.0（BSD-3-Clause）的 RealTimeKernel 连接跨日和同日的细胞，再算到达已知终点的概率。 Weiler 等，Nature Methods 2024，https://doi.org/10.1038/s41592-024-02303-9 https://cellrank.readthedocs.io/en/stable/notebooks/tutorials/kernels/500_real_time.html 按教程用 moscot 0.5.3（epsilon=0.05、tau_a=0.95、其余默认），同日连接权重 0.2， 自动筛去小权重，已知终点直接交给 GPCCA，默认用 GMRES 求解。 |
| [`run_cospar.py`](../../methods/run_cospar.py) | 用 CoSpar 0.6.0（MIT）只从细胞状态推断早晚两批细胞之间的转移，再按终点类型求和。 Wang 等，Nature Biotechnology 2022，https://doi.org/10.1038/s41587-022-01209-1 https://cospar.readthedocs.io/en/latest/cospar.tmap.infer_Tmap_from_state_info_alone.html 使用默认的最优传输初始化（SPD、5 近邻、epsilon=0.02），20 近邻平滑 15、10、5 轮， 稀疏阈值 0.2。命运概率取从早期细胞出发的 sum，见 https://cospar.readthedocs.io/en/latest/cospar.tl.fate_map.html 大样本时 Scanpy 会切换到 PyNNDescent，固定返回稀疏矩阵的版本以配合 AnnData 0.10。 |
| [`run_wot.py`](../../methods/run_wot.py) | 调用 Waddington-OT 作者包求相邻日期的运输矩阵，再按共同的多日期终点规则回传。 Schiebinger 等，Cell 2019，https://doi.org/10.1016/j.cell.2019.01.006 wot 1.0.8.post2（BSD-3-Clause），https://pypi.org/project/wot/1.0.8.post2/ 沿用研究坐标，取消局部降维。增长初值均为 1，保留默认边际约束和求解器。 |
| ↳ `_SolverWarning` | 作者求解器到达迭代上限只会记警告，不能直接使用其返回矩阵。 |
| [`transport.py`](../../methods/transport.py) | 用 moscot 0.5.3（BSD-3-Clause）的最优传输连接相邻采样日，再把终点类型的概率传回早期。 Klein 等，Nature 2025，https://doi.org/10.1038/s41586-024-08453-2 https://moscot.readthedocs.io/en/latest/user/genapi/moscot.problems.time.TemporalProblem.solve.html 两份答卷共用 CellRank 时间序列教程的 moscot 设置，平方欧氏距离除以均值， epsilon=0.05，tau_a=0.95，tau_b=1。没有增殖和凋亡数据，使用均匀的初始权重。 https://cellrank.readthedocs.io/en/stable/notebooks/tutorials/kernels/500_real_time.html |

## tools/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`paper.py`](../../tools/paper.py) | 只读研究汇总，生成带数据图和出处的中文研究稿。打印需要本地 Chrome 或 Chromium。 |
| [`record_run.py`](../../tools/record_run.py) | 在本机锁定分析代码、协议和输入指纹，独立留存每次运行及其退出状态。 |
| [`source_map.py`](../../tools/source_map.py) | 从模块和类的说明生成源码索引，按职责导航，检查时不改动任何文件。 |
