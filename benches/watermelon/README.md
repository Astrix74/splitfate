# Watermelon 的 PC9 时间序列

以第 0 天姐妹细胞的表达预测第 14 天两次实验内观测到的高、中、低荧光分选层构成。只适用于末次仍然检出且成功链接的克隆。不能从这项任务估计存活概率。来源、共享条件、分选偏差与选择规则见[数据规格](../../docs/research/watermelon.md)。

## 核查来源与已知差异

在仓库根目录指定仓库外的工作目录。只取 [GSE150949](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150949) 的两份 PC9 时间序列文件。程序按[登记的 SHA-256 与技术记录](review.json)核对。原文件和制表结果都留在本地。

```bash
export WM_DIR="$HOME/splitfate-data/watermelon"
uv run python benches/watermelon/fetch.py --data "$WM_DIR"
uv run python benches/watermelon/quality.py --data "$WM_DIR"
```

本版本已知检查结果为 `review`，故第二条 Python 命令返回 3。22,166 个基因和 56,419 个细胞构成的非负整数矩阵，在相同的 3,401 列中低于元数据的 nUMI 和 nGene。58 个保留基因在不到三个细胞中检出。无法从记录确定作者的实际处理顺序。程序拒绝任何不同的技术记录或文件，不能补齐计数、删列或把它称作全量原始 UMI。

## 正式制表

制表程序再次验证完整记录，以发布矩阵每列的实际总和归一化。只用第 0 天 1,691 个未检出标签的细胞选基因和拟合 50 维主成分。第 14 天的投影只供体检，不能交给方法。

```bash
uv run python benches/watermelon/prepare.py --data "$WM_DIR"
```

输出目录 `strict` 和 `component` 各含 `study.toml`、`data/cells.csv.gz`、`data/features.npz`、`screening.json` 和 `quality.json`。读取 Study 后先运行 `inspect_study`，再按 `fate` 出题。程序没有豁免体检停止项。文库与第 14 天分选层混杂，单一加条码批次无法估计跨批碰撞。两队列互相重叠，不能当独立重复。

| 盲筛群体 | 早晚均观测 | 两孔都有结局 | 至少两早且有任一孔 | 至少两早且有两孔 |
|---|---:|---:|---:|---:|
| strict 排除有过共现的标签 | 287 | 137 | 143 | 81 |
| component 每个共现分量最多留一个独立标签 | 554 | 289 | 268 | 163 |

[独立验证](../../docs/research/dose.md)已完成。至少两早且有任一孔结局的克隆全部入选，主分析 [component](results/dose.json) 有 268 个，敏感性分析 [strict](results/dose_strict.json) 有 143 个。strict 的文库 9 有体检警告。
