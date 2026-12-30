# CellTag-multi 直接重编程的单支辅助验证

## 观测对象与限制

[Jindal 等，Nature Biotechnology](https://doi.org/10.1038/s41587-023-01931-4)的直接重编程实验追踪小鼠成纤维细胞。按生物重复 r1、r2 分开处理。它们各有独立的克隆编号，同名数字不能跨重复配成姐妹。每个克隆只有一组第 21 天的观测，文库编号不代表独立培养分支。只比较同一批克隆单支结局下的配对预测损失，不估上限。此研究与项目中已评过的造血实验同论文同方法，但实验系统与克隆不同，不能作为另一个实验室的复现。

文章 Methods 中的 Basic single-cell and clonal analysis 及 State–fate analysis 先在第 12、21 天的合并晚期细胞内重新聚类，再结合细胞身份评分和标志基因注释，随后才计算克隆的主要命运。[作者代码](https://github.com/morris-lab/CellTag-multi-2023/blob/dc6da79353c59ec4947dea3ddfcda7c53d9cc85e/fig3_4_iep_reprogramming/cce_plotting/230214_coemb_plotting_rev1.ipynb)的单元 28、33–34 区分细胞注释和克隆汇总。这里检验发表的逐细胞状态，不能把终点标签当作直接功能测量。对照和模型的训练、分折、计分另见主问题锁定方案。

## 来源、可见范围和预算

只取作者 [Zenodo 1.1.0](https://doi.org/10.5281/zenodo.23442375) 中的 rev1 注释表。文件按 CC BY 4.0 发布，[作者的版本说明](https://zenodo.org/records/23442375/files/README_ATAC_addendum.md?download=1)将同名 v2 文件标为旧版。保留来源及改编说明。GEO 的 [GSE216518](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE216518) 单独遵守 [公开使用说明](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)。不重新分发任何原文件、细胞或克隆明细。

已核过公开研究设计、表头、克隆覆盖数和细胞索引。作者版本说明含非本问题的 ATAC 汇总。未看过第 21 天 RNA 的个体标签、类别分布或评分。技术检查只输出来源指纹、索引交集、未分配数量、结构质量结果与合格数量。禁止查看表达实值、合成以外的标签、拟合主成分、实际制表、训练或计分。正式制表及体检另行锁定后才可运行。

已取的第 3 天九个文库和第 21 天八个文库各有前 524,288 字节用于核对列名。第 3 天仅续传缺失部分，预期九个全文件合计 545,784,047 字节。第 21 天严格限于前缀。不取第 12 天数据。按此前约 100 KiB 每秒估算，单连接下载约 90 分钟。每文件最多三次，每次最多 1,800 秒，按已收到字节续传。总新流量连同 Watermelon 低于 2 GiB。文件来源、前缀或长度不符即停止。结构检查内存预算 4 GiB，最多 600 秒。技术核验先通过合成测试，另锁定源码与环境。无模型或调参。

## 输入资格与技术检查

- **IE-01** 下载和使用文件时复核 SHA-256。第 21 天不请求完整文件，必须返回从零开始的指定字节段，并验证 HDF5 头记录的完整文件长度。禁止将前缀之外的数据视为零。仅访问 matrix/barcodes。 `test_iep_download`、`test_iep_prefix`
- **IE-02** 盲筛只用 RNA 行的 clone_id、cell.bc、day、assay。在每个重复、天和文库内精确匹配细胞列和条码。任何未知、重复、缺失或跨重复的键都停。第 12 天只检查键格式，既不训练也不计分。 `test_iep_keys`、`test_iep_key_errors`
- **IE-03** 入选需至少一个第 3 天和一个第 21 天 RNA 细胞，双早问题再要求至少两个不同第 3 天细胞。按文库登记入选双早克隆数、同文库内至少两个早期细胞的入选克隆数和入选细胞数。一个克隆可出现于多个文库。各折同文库替换另由实验方案核查，文库容量本身不保证实际抽样可行。 `test_iep_keys`
- **IE-04** 九个早期 HDF5 文件仅按有效的稀疏列结构读取整数非负计数，核对表达矩阵形状、特征 ID、细胞 ID、每列有效表达非零和各文库特征顺序。只保留 Gene Expression 且 ID 匹配小鼠 Ensembl 基因 ENSMUSG 加数字的特征，排除报告基因及条码特征。若编码不符，报告并停止。 `test_iep_matrix`、`test_iep_bad_matrix`

## 仅在正式方案锁定后使用

- **IE-05** 第 3 天表达列没有出现在该文库 RNA 克隆表的细胞称为未分配。不能断言这些细胞不带标签或与被评估克隆无关。各重复分别以未分配细胞为参考，复用项目的每细胞归一至一万后 log1p、平均表达分 20 箱选 2,000 个高变基因、标准化截断和 50 维主成分。只投影第 3 天，带标签细胞不能参与拟合。 `test_iep_early`、`test_iep_isolation`
- **IE-06** 第 21 天仅使用 RNA 逐细胞的 cell_type。去除两端空白、忽略大小写，按原文和作者代码只承认 reprogramming、reprogrammed、dead-end、transition，前两个合为 reprogramming。未知或空白先停止，不按观察到的值补写映射。完全忽略 state/fate、most_dominant_fate、比例及任何按克隆汇总的字段。 `test_iep_late`、`test_iep_unknown`
- **IE-07** 不伪造第 21 天表达，不使用依赖双支的通用上限体检。每个重复分别用所有分配到克隆的第 3 天细胞检查姐妹相似性。每克隆最多选一对同文库细胞，至少 100 对。固定随机种子 20261229，在满足条件的文库内等概率选一个，再无放回选两个细胞。比对平均欧氏距离和 999 次文库内细胞索引置换，按小于等于真实距离的次数加一除以 1,000。单侧 p 大于 0.01 或对数不足即停止。该检查仅支持早期链接质量，不验证晚期标签或跨重复碰撞。 `test_iep_check`、`test_iep_prepare`
- **IE-08** 通过体检后，每重复分别保存 early.npz（cell、clone、library、values）、late.csv.gz（cell、clone、outcome）和 checks.json。早晚两表只写均有观测的克隆。另存与 early.npz 同字段、同坐标的 sisters.npz，仅含第 3 天已分配至少两个细胞且第 21 天没有链接的克隆，仅用于估计姐妹方向。方法只接收允许的早期行，晚期逐细胞标签由独立判卷过程按克隆归一化，训练仅用折内聚合目标。拒绝覆盖。 `test_iep_prepare`、`test_iep_isolation`、`test_iep_sisters`

- **IE-09** 正式制表先完成两个重复的早期体检，再在同一次受控流程内读取标签。若任一早期体检失败，不解读任意一份晚期类别，不留下部分制表结果。 `test_iep_failure_before_late`
