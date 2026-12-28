# 接入已发表的方法

## 加入一个新方法

1. 在 `methods/` 目录新建独立脚本，文件名避开所导入的包名。参照现有脚本用 PEP 723 固定依赖并注明方法、参数、许可证和出处。不要导入 `splitfate`。
2. 从 `common` 导入 `States` 和 `run`，写一个 `predict(states: States)`。只使用传入的数据。`features` 和 `day` 按日期、细胞编号排好，前 `n_start` 行是早期细胞。`outcome` 为 −1 时不是终点，其他值是从 0 开始的终点类型编号。
3. 返回形状为 `(states.n_start, states.n_types)` 的非负概率矩阵，保持早期行序和类型编号顺序。脚本入口调用 `run(predict)`，由公共入口检查并写表。用模拟克隆验证能交卷，再调换带条码晚期细胞的特征和名单内的类型，确认输出逐字节相同。

## 用现有脚本试跑

在仓库根目录选择一份有早期特征的类型题。先运行数据体检，通过后再生成答卷。uv 会按各脚本开头固定的版本建立独立的 Python 3.12 环境，首次运行需要下载依赖。

方法脚本只读包含 `cell`、`clone`、`day`、`type` 列的 CSV（可用 gzip 压缩）和 `.npz` 特征。如果使用 h5ad 或配置了 `columns`、`days`、`missing`，先导出标准格式。以题目 `fate` 和最优传输为例。

```sh
uv run splitfate export data/study.toml --out data/standard
uv run splitfate check data/standard/study.toml
uv run methods/transport.py data/standard/study.toml --question fate --out out/transport.csv
uv run splitfate run --view terminal data/study.toml --question fate --fates transport=out/transport.csv --out out/results
```

导出时已经换算了列名、日期和缺失值，原配置和新配置都可用来判卷。导出的文件含逐细胞数据，请留在本机。目标文件夹里已有同名文件时，用 `--out` 换一个文件夹。

例如，先生成 120 个模拟克隆，再用三个脚本预测同一道题。换成自己的数据时，省去第一行并替换研究路径和题目短名。

```sh
uv run python -c 'from splitfate import write_clone_study; write_clone_study("out/clones", seed=0, groups=120)'
uv run splitfate check out/clones/study.toml
uv run methods/run_cellrank.py out/clones/study.toml --question fate --out out/cellrank.csv
uv run methods/run_cospar.py out/clones/study.toml --question fate --out out/cospar.csv
uv run methods/transport.py out/clones/study.toml --question fate --out out/transport.csv
uv run splitfate run --view terminal out/clones/study.toml --question fate \
  --fates cellrank=out/cellrank.csv --fates cospar=out/cospar.csv \
  --fates transport=out/transport.csv --out out/results
```

CSV 第一列是 `cell`，其余列按类型名排序。每个早期细胞一行，概率之和为 1。判卷时，同一克隆内的预测取平均。成绩单还列出名字带 `_fit` 的校准版本，用其他克隆的结局学习怎样修正概率。

## 方法能看到什么

`common.py` 按细胞编号对齐特征，只把早期细胞和没有条码的晚期细胞交给预测函数。早期只用日期和特征。晚期还可以知道哪些细胞是终点、分别属于哪一类。没有条码的细胞里可能混有漏测条码的后代，无法排除这种间接影响。

结局列名取自题目指定结局日里带条码且有类型的细胞，应用 `keep` 或 `drop` 后只留名字。方法接触不到这些细胞的特征、编号、类型分布或克隆关系。名单以外的类型不能当终点。名单里没有无条码终点的类型由写表时补 0。没有任何可用终点时停止。

## 三种方法怎样得到概率

- **[最优传输](https://doi.org/10.1038/s41586-024-08453-2)** 用 [moscot 的 TemporalProblem](https://moscot.readthedocs.io/en/latest/user/genapi/moscot.problems.time.TemporalProblem.solve.html) 匹配相邻的采样日。细胞状态越接近，匹配代价越低。把一行内送往各个后继细胞的质量换成比例，按这些比例从后向前求命运概率。遇到已知终点就停。最后一个有终点的采样日只保留终点。
- **[CellRank](https://doi.org/10.1038/s41592-024-02303-9)** 在同一批跨日匹配上加入同日近邻。按[实验时间教程](https://cellrank.readthedocs.io/en/stable/notebooks/tutorials/kernels/500_real_time.html)，两份答卷的跨日匹配都用 `epsilon=0.05` 和 `tau_a=0.95`。CellRank 把同日连接的权重设为 0.2。直接指定已知类型的晚期细胞为终点，用 [GPCCA](https://cellrank.readthedocs.io/en/stable/api/_autosummary/estimators/cellrank.estimators.GPCCA.html) 计算最终到达各类终点的概率。
- **[CoSpar](https://doi.org/10.1038/s41587-022-01209-1)** 用[仅有细胞状态的模式](https://cospar.readthedocs.io/en/latest/cospar.tmap.infer_Tmap_from_state_info_alone.html)。将观测日和结局日各合成一批。软件把每个晚期细胞当作独立的伪克隆，用近邻图上的最短路径和最优传输初始化，再让相似的早期细胞倾向于少数共同的去向。把最终转移矩阵中指向同一类终点的权重相加，在题目允许的终点间归一化。这里采用[正向概率的 sum 定义](https://cospar.readthedocs.io/en/latest/cospar.tl.fate_map.html)，因为要回答从这个细胞出发会去哪一类。

三种方法都使用研究提供的坐标，不估计 RNA 速率，也不依据得分选择参数。版本、许可证和参数见各脚本开头。

## 大研究怎样抽样

默认使用全部可用细胞。CoSpar 的两两距离矩阵和最优传输的跨日矩阵可能超出内存。可在上述生成命令末尾加 `--max-cells 9000`，三个脚本用相同的数就会抽到相同的细胞。抽样保留全部带条码的早期细胞，其余从无条码细胞中按研究的 `seed`（默认 0）无放回抽取。程序打印抽样前后的数量，报告结果时应一并注明。成绩单的误差范围按克隆重抽，不含抽取细胞带来的波动。未抽到的稀有终点也会导致对应列为 0。

## 两套小鼠培养实验的比较

[LARRY](../../benches/larry/README.md#复算已发表的方法) 和 [CellTag-multi](../../benches/celltag/README.md#复算已发表的方法) 各自只判主问题 `fate`，依次运行三个脚本，用默认参数、`--max-cells 9000` 和研究种子 0。[共用的判卷步骤](../../benches/method_comparison.py)让随机游走用同一批细胞重新预测，带条码的晚期细胞只供体检和评分。

每套实验的 `results/methods.json` 都保留直接使用和校准后的全部答卷。比较直接使用的三种方法与未校准游走时看 `versus_raw_walk`，比较校准后与校准游走的分差时看相应答卷的 `versus_walk`。区间按克隆配对重抽。运行 `uv run python benches/benchmark_table.py` 可从这两份汇总更新中英文首页的总表。
