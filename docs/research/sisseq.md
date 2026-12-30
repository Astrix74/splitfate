# SIS-seq 早期合池预测与双孔重复性

## 来源与已见范围

[Tian 等，Immunity 2021](https://www.sciencedirect.com/science/article/pii/S1074761321001242) 的图 1 和 STAR Methods 描述同一起始小鼠祖细胞的早期扩增，约第 2.5 天取其中一部分合池测量 RNA，其余两份分开培养，第 8 天测量树突细胞的三个亚型。分支共享祖先、分开前的历史、培养条件和技术流程。未能据此证实给定完整状态后的独立性或可交换性。没有核实单个克隆的供体身份。不能把另外的六文库实验 GSE153675 当成这一批克隆的额外观测。

[系列记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119097)和[逐样本 SOFT](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119097&targ=gsm&form=text&view=brief)的 Sample_data_processing 明确 gene_counts 的每列对应一个克隆。sis1、sis2 的三类计数来自分开的末期观测，已按校准珠归一化，可以为非整数。带 fill 的字段是另一个来源的群体对照，不是该克隆的测量。公开数据遵守 [GEO 说明](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)。不分发原文件、逐克隆记录或表达坐标。[作者的分析归档](https://doi.org/10.17632/vj9tskkvks.1)页面为 CC BY 4.0，公开下载入口返回 403，未读取归档内容，不能把归档许可转给 GEO。

初筛只核对文件结构、克隆键、采样分组和早期细胞数量，未查看末期类型、组分分布或模型表现。作者论文提到 105 个克隆、4 次实验。数据处理提到 scPipe 质量筛查，但没有找到能把这两份文件独立复原到上述样本量的非结局规则。作者还用姐妹一致性和细胞数排除了部分克隆，剩余的 98 个克隆不能作为独立重复性的纳入依据。本项目不使用这项筛选或作者基于它选择的基因。

## 技术检查与容量

第一轮只做技术检查，先测试合成数据、冻结规格、入口、环境和输入。检查仅输出文件指纹、规模、索引和质量类别计数，严禁打印克隆号、逐列值、实际类别计数、表型分布、模型或成绩。每个文库是否有足够早期信号仅根据计数总和是否为正，晚期只判断一孔能否组成计量分母。当前阶段不运行正式制表、变换、分折、模型或判卷。本地一次核对预算 120 秒、1 GiB，纯确定性处理。研究问题、分折、最小效应和后续模型另行锁定。

- **SIS-01** 只取 [gene_counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119097/suppl/GSE119097_gene_counts.csv.gz) 和未压缩的 SOFT 文本。绑定各自完整 SHA-256，另提供只核对基因键的公开参考校验。所有文件留在仓库外。下载只按已登记的公开地址取得文件。 `test_sisseq_fetch`、`test_sisseq_reference`
- **SIS-02** SOFT 每条记录须有唯一 GSM 与唯一 Sample_title。计数表第一列用数字基因键，其余列与标题一一对应且顺序相同。克隆 ID 取 Sample_title，不用 GEO 编号或行号代替。标题前缀 ILSGR0260r、D9JS27、JS91、JS96 为四个来源组的代理。缺少可证明其与论文四次实验一一对应的映射，禁止称为四个已核实的独立供体或实验。 `test_sisseq_quality`、`test_sisseq_bad_records`
- **SIS-03** Rsubread [3.7 发布分支的版本文件](https://github.com/bioc/Rsubread/blob/RELEASE_3_7/DESCRIPTION)和[注释函数](https://github.com/bioc/Rsubread/blob/RELEASE_3_7/R/getInBuiltAnnotation.R)给出 1.30.9 的 mm10 小鼠内置参考。[参考表](https://raw.githubusercontent.com/bioc/Rsubread/RELEASE_3_7/inst/annot/mm10_RefSeq_exon.txt)按 GeneID 首次出现去重，全部 27,179 行逐行等于 gene_counts 的数字键。因此保留所有行，包括全零行。论文使用过 ERCC，不表示这里的矩阵另有 ERCC 行。注释吻合不能反证原作者确切软件版本。计数表按已发布的计数解释，拒绝缺失、非有限、负数、非整数、行长异常或重复基因，不假定一定为 UMI。 `test_sisseq_reference`、`test_sisseq_bad_matrix`
- **SIS-04** cells_sorted 表示早期混池的实际分选数。0 必须与 no cell sorted 同时出现，永不用于拟合或判卷。非零必须标作 progenitor cells at day 2.5。论文写每克隆 1–10 个细胞，SOFT 有两个为 11。主资格按文件口径允许 1–11，另报限定 1–10 的成对和单支容量。任何其他数量、记录不一致或未知来源组均停。计数和为零的早期列不参与预测，单独登记。 `test_sisseq_quality`、`test_sisseq_bad_records`
- **SIS-05** 依次取 cdc1、cdc2、pdc 的 sis1 和 sis2 字段，仅对真实克隆判断分支。空字符串、NA、N/A、NaN、null 和单独的短横线按缺失处理，忽略大小写与两端空白。三项均缺、部分缺、非有限或负数、全零及有效五种状态分别登记。未知文本直接报错，不自动按零或缺失解释。所有非缺项须可解析，只有三项均有限非负且总量为正才计为有效。仅填充对照的孔一律视为没有克隆测量，禁止填补。总数为正时允许单项为零，禁止把单个零分量改判为缺失。 `test_sisseq_wells`、`test_sisseq_quality`
- **SIS-06** 合格早期列至少有一个有效克隆孔才进入训练候选，两个有效孔才能进入成对评估候选。只报告各步损耗、各孔质量数量和配对交集。不核对任何亚型分布、相关性或分数。按标题前缀汇总只作为来源组容量。 `test_sisseq_quality`

## 正式制表

- **SIS-07** 以一个克隆的一份早期合池表达为输入。每列除以本列所有基因计数之和，乘一万后取 log1p。变换不拟合任何全局参数。不拆分伪细胞，不使用空对照拟合。高变基因、标准化、主成分和模型须在每个训练折内分别拟合，测试克隆不参与。 `test_sisseq_prepare`、`test_sisseq_isolation`
- **SIS-08** 按孔分别保存校准计数原值和等于该孔三项计数除以本孔总和的比例。不给大孔额外权重，不做取整、平滑或补值，不把两孔合并。早期输入与晚期答案分开。每列独立的质量记录仅留本地，不能作为训练特征。输入或已存在输出不合要求即停止。 `test_sisseq_prepare`、`test_sisseq_isolation`

本任务没有可独立使用的同克隆多份早期表达，不能检验多看一个早期姐妹细胞的收益。两个晚期孔没有配套逐细胞表达，不能对其运行依赖这些坐标的姐妹相似性体检。物理分离避免了跨批条码碰撞问题，但不排除克隆混入或孔位误配。必须明确未知的预筛选、低质量输入、技术组别、不同早期池大小和成对幸存选择对估计对象的影响。
