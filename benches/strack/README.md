# STRACK 造血干细胞分孔培养

[研究问题与事先规则](../../docs/research/strack.md) · [论文](https://doi.org/10.1016/j.stem.2025.01.012) · [GEO GSE266232](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE266232)

## 数据与复算

在源码根目录运行。工作目录放在仓库外。GEO 记录未见原始数据再分发许可，仓库只保存脚本、配置和汇总。

```sh
uv run --locked python benches/strack/fetch.py --data <工作目录>
uv run --locked python benches/strack/prepare.py --data <工作目录>
uv run --locked splitfate check <工作目录>/culture/study.toml
uv run --locked python benches/strack/run.py --data <工作目录>
uv run --locked python benches/network.py strack --data <工作目录>
```

先核对体检，出现停止项时查明原因。判卷脚本和网络可传 `--details <单独的本地目录>`，保留同次运行的明细供独立核对。这些文件不可入库。正式网络研究沿用已通过体检的输入，不能更换数据或重复调参。神经网络另按[已固定的配方](../../docs/research/network.md)运行。

## 本地复算记录

macOS arm64，Python 3.12.13，使用项目锁定环境。13 个原文件合计 2.41 GiB。复用本机已有文件并验证指纹耗时 1.77 秒，未测网络下载用时。两次独立制表分别耗时 32.89 秒和 33.84 秒，进程峰值内存最高 4.07 GiB，单份输出约 28 MiB。两次生成的四个文件逐字节一致。

第 7 天剔除 1,648 个仅有候选条码的细胞，保留 26,722 个。第 14 天从 11,448 个 WT 细胞中剔除 1,612 个仅有第二轮条码和 206 个仅有候选条码的细胞，保留 9,630 个。合计 36,352 个。四个文库都有 32,285 行相同的基因特征。第 7 天的文库名虽然有 `rep1` 和 `rep2`，但每个库里都能找到两只供体的细胞。

Apple M1 Pro 上体检 4.89 秒。主次题和坐标对照合计 596.87 秒，网络与同行指标 178.78 秒。峰值内存分别约为 574 MiB 和 381 MiB。使用本地文件，耗时只作复算预算参考。

[主分析与对照](results/culture.json) · [固定网络和同行指标](results/network.json) · [结果解读](../../docs/research/strack.md#首次正式结果)

## 数据接入规格

- **STR-01** [下载](fetch.py)四个文库的条码、特征、表达矩阵和一个 RDS，制表前重新核对 13 个原文件的 SHA-256。任何一个不符就停止。 `test_strack_fetch`
- **STR-02** [注释](annotations.py)只支持这批文件的双层 gzip、R XDR v3 和读到细胞表为止所用的对象类型。跳过使用整数行号的其他数据框，读到 96,662 行、63 列的细胞表即停，只选所需字段，保留因子缺值。遇到截断、未知类型或非法编号停止。 `test_strack_rds`、`test_bad_strack_rds`
- **STR-03** [制表](prepare.py)用文库名加矩阵条码匹配 RDS 行名。每库矩阵编号唯一，全部对应注释行都要找到，矩阵里其余细胞不使用。仅使用四库编号和顺序一致的 Gene Expression 行。换注释顺序或同时换细胞条码和矩阵列序不改变结果。 `test_strack_alignment`、`test_strack_mismatch`
- **STR-04** 第 7 天和第 14 天只取 WT，克隆保留第一轮条码的供体后缀。供体取注释中的 replicate，不能从文库名推测。排除只有第二轮条码的细胞，核对[登记数量](../../docs/research/strack.md)。 `test_strack_alignment`、`test_strack_counts`
- **STR-05** 正式坐标仅用无条码细胞拟合，对照仅用早期无条码细胞拟合。带条码晚期细胞只投影供体检，改变其表达不能改变任何方法可见的坐标。 `test_strack_isolation`
- **STR-06** 无正式指派时，原始 larry 或任一 Sapphire 单通道非空均剔除，核对排除数量。网络须重新体检并核对主分析输入指纹，失败时不创建模型。 `test_strack_candidates`、`test_network_gate`、`test_network_report`

`culture/data/cells.csv.gz` 与两份坐标文件按完整细胞编号对齐。正式文件为 `features.npz`，仅早期拟合的对照为 `features_early.npz`。分孔后的第二轮条码只用于识别需要剔除的细胞，不参与定义克隆或拟合基因坐标。
