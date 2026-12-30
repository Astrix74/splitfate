# LARRY 数据与复算

[Weinreb 等人，Science 2020](https://doi.org/10.1126/science.aaw3381)的小鼠血细胞实验。见[研究问题、三项结果和方法比较](../../docs/research/larry.md)。

## 数据的已知问题和许可证

- **移植文件的行序。** 公开的细胞说明表与克隆矩阵没有对齐。第 2 天 `d2_1_IV5` 到 `d2_5_IV5` 的 222 个细胞在克隆矩阵中占最后 222 列。整理脚本先核对两份原始文件的指纹，再把说明表里对应的行按原顺序移到末尾。指纹不符就停止。这一问题只涉及公开文件的对应关系。
- **文库 `w2_B4_4`。** 移植实验第 16 天的这个文库收到体检提醒。后半段的姐妹细胞与随机配对几乎一样远，条码可能仍未对齐。原因未明，保留原样。第 9 天的题不使用这个文库。
- **重复的细胞条码。** 移植实验的同一测序文库内也会出现相同的细胞条码。整理时在“文库名与细胞条码”后按出现顺序加 `#2`、`#3` 区分，保留每行的克隆和坐标。这里的细胞编号和标记共同祖先的克隆条码用途不同。

[论文数据页](https://github.com/AllonKleinLab/paper-data/blob/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation/README.md)未注明数据许可证。本目录只分发脚本、配置、文件指纹和汇总结果。原始数据、逐细胞特征、逐细胞命运表和逐克隆明细请留在本机。项目代码使用 [Apache-2.0](../../LICENSE)。

### 为什么移动这 222 行

把同一克隆的晚期细胞（第 9 天和第 16 天）两两配对，类型相同的比例按公开文件是 0.32，按上述方式对齐后是 0.76。在 −60,000 到 60,000 之间另试约 1.8 万种错位（±400 以内逐行，其余每隔 7 行），最高 0.33。222 正好是这几个文库的细胞总数。同时出现在不同批小鼠里的克隆从 261 个降到 0 个，而寻找错位时没有用到这个指标。

## 数据与复算

在仓库根目录运行。前三项研究共用项目环境，复算它们不需要安装 CellRank 或 CoSpar。

```sh
uv sync --locked
uv run python benches/larry/fetch.py --full
uv run python benches/larry/prepare.py
uv run python benches/larry/run.py
```

| 步骤 | 新增磁盘占用 | 内存和时间 |
|---|---|---|
| [下载](fetch.py) | 表达矩阵约 2.07 GB，另有三项实验的小文件 | 每次读取 1 MiB。按每秒 10 MB 估算，矩阵约需 3 分半，另计网络等待 |
| [整理](prepare.py) | 谱系表和坐标合计约 113 MB | 读完整矩阵的参考峰值约 4.3 GB，在 M1 Pro 上约 40 秒。另需计算并压缩两套坐标 |
| [判卷](run.py) | 汇总不足 1 MB | 本次在 M1 Pro 上分步运行，三项研究连同坐标检查约 18 分钟，峰值约 0.9 GB。已有命运表时，另判三种方法约 7 分钟，峰值约 0.8 GB |

下载脚本逐份核对压缩文件的 SHA-256，重试时跳过已通过的文件。网络中断时最多尝试六次，保留 `.part` 文件。重新运行同一命令即可续传，服务器不支持续传时会从头下载。若只关心移植和细胞因子，可以省去 `--full`，整理后分别给判卷命令加 `--study transplant` 和 `--study cytokines`。只算培养实验用 `--study culture`。已有整理好的文件时，`--data` 指向包含各项研究目录的文件夹，每个目录内应有 `study.toml` 和 `data/`。

[培养](culture/study.toml)使用无条码细胞选高变基因、标准化并建立主成分坐标，再投影每个细胞。[移植](transplant/study.toml)和[细胞因子](cytokines/study.toml)只用公开的二维坐标做体检。每次判卷前先检查姐妹是否更相似、个别文库有无异常和能否估计条码撞车。体检要求停止时，不覆盖该项已有汇总。

每项研究的 [JSON 汇总](results/) 含输入文件的指纹、软件版本、分组和重抽样设置。培养实验另有 `sensitivity` 和 `fatescore` 两项对照。`methods.json` 中，`versus_walk` 以校准后的随机游走为参照，`versus_raw_walk` 另列三种方法直接使用时与原始随机游走的分差。分数在文件中用 1 表示 100 分。需要查看每个克隆的预测时，可在本机单独运行下面的命令。

```sh
uv run splitfate run --view terminal benches/larry/culture/study.toml --question fate --out out/larry
```

### 复算已发表的方法

先用上面的命令准备好培养实验。以下脚本在独立环境中运行，首次使用会下载额外依赖。参数和抽样过程见[方法说明](../../methods/README.md)。

```sh
study=benches/larry/culture/study.toml
fates=benches/larry/fates
uv run splitfate check "$study"
uv run methods/run_cellrank.py "$study" --question fate --max-cells 9000 --out "$fates/cellrank.csv"
uv run methods/run_cospar.py "$study" --question fate --max-cells 9000 --out "$fates/cospar.csv"
uv run methods/transport.py "$study" --question fate --max-cells 9000 --out "$fates/transport.csv"
uv run python benches/larry/run.py --study methods
```

三份表合计约 4 MB，不含独立环境。若命运表保存在其他位置，给判卷命令加 `--fates 目录`。不指定 `--study` 时，程序依次判三项研究，只有三份命运表齐全才重算 `methods.json`。缺表时，已有的这份文件仍是上一次的成绩。

## 培养实验的备用来源

[数据适配器](geo.py)可从 [GSM4185642](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4185642) 读取培养表、克隆矩阵、基因名和归一化表达矩阵。运行 `python -m benches.larry.geo --download --data out/geo/raw --out out/geo`。程序核对四份压缩文件、细胞表及两套坐标的 SHA-256。此来源没有拟时序列，只生成前四道类别题。见 `test_geo_categories`、`test_geo_seal`。
