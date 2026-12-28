# 怎样用自己的谱系数据建题

先确定哪些细胞有共同的祖先，再确定后代分开后在哪些地方独立生长。同一祖先的后代算一个克隆。一个克隆至少要在两个孔或两只小鼠中留下结局，才能用来估计起点上限。把同一个孔里的细胞随机分成两半，无法替代独立培养。

- [入门样例](quickstart/README.md)用 120 个模拟克隆演示谱系表和两张通用表两种输入。
- [LARRY](larry/README.md)给出分孔培养、移植和改变细胞因子的真实结果、数据说明及复算步骤。
- [CellTag-multi](celltag/README.md)用另一个实验室的小鼠血细胞，检验第 2.5 天的表达能预测多少第 5 天的命运，并与 LARRY 分孔培养对照。

## 从现有 h5ad 或 CSV 生成配置

在仓库根目录运行 `uv run splitfate init data/culture.h5ad`。命令先列出每列的不同取值数、缺失数、例子和可用坐标。信息不全时会给出补全命令，退出码为 2。按实验选好列和日期后再运行，例如下面这条命令。

```sh
uv run splitfate init data/culture.h5ad --clone clone_id --day time --type cell_type --branch well --start-days 2 --fate-days 4 6 --features X_pca
```

程序取 `obs` 的行名作为细胞编号，从 `obsm` 读取指定的稠密二维坐标，不加载表达矩阵。请把注释和坐标保存在同一个文件内。也可以把输入换成 `cells.csv` 或 `cells.csv.gz`，并把 `--features` 换成同目录的 `.npz` 文件名。去掉 `--start-days` 和 `--features` 只估计起点上限。需要筛掉某些结局类型时加 `--drop` 和类型名。

`init` 在数据旁写出并检查 `study.toml`。体检停止时仍保留配置，先核对数据，再按提示复查。已有同名文件时用 `--out other.toml` 指定新名字。请按实验核对 `same_start` 和 `shared`，再核对文件顶层的设置。

| 设置 | 怎样核对 |
|---|---|
| `columns` | 例如 `columns = {clone = "clone_id", day = "time", type = "cell_type"}`。未指定的字段按同名列读取 |
| `days` | 例如 `days = {"Day 2" = 2, "Day 4" = 4, "Day 6" = 6}`。填写后要涵盖所有采样日。原列已是数字时可以省略 |
| `missing` | 例如 `missing = ["NA", "unassigned"]`。这些文字在克隆编号和细胞类型两列中按空白处理。`init` 也会识别 `-1`，保留编号 `0`。最大克隆占带条码细胞的比例超过一成时，请确认它的编号是否表示未测到条码 |
| `coordinates` | `init` 无法判断坐标来源，请自行填写。只用无条码细胞填 `"unbarcoded"`，只用早期细胞填 `"early"`，全部细胞填 `"all"`。坐标由模拟公式、预训练模型或外部参照给出，没有用本研究的细胞拟合时填 `"fixed"` |

带条码的晚期细胞参与建立坐标时，坐标可能带有结局信息。填 `"all"` 或未填时，`check` 和成绩单会提醒预测得分可能偏高。只用坐标做体检、只算上限或比较条件时没有这条提醒。

## 从谱系表开始

新建一个研究目录，放入 `study.toml` 和它引用的文件。路径相对于配置文件，只能指向同目录或其子目录。先用这份小例子核对读表和上限。将下列两个文件保存到源码根目录下的 `out/example/`。

**`cells.csv`** 每行一个细胞。`cell` 全表唯一，必要时把测序文库名也写进编号。`clone` 是祖先的条码，没测到时留空。`day` 是采样日，`type` 是细胞类型，未知时留空。`well` 区分独立培养的孔。

```csv
cell,clone,day,type,well
c1,01,6,a,A
c2,01,6,a,B
c3,02,6,a,A
c4,02,6,a,B
c5,03,6,b,A
c6,03,6,b,B
c7,04,6,a,A
c8,04,6,b,B
```

**`study.toml`** 说明为什么把这些细胞归为同一个起点（`same_start`），以及两孔共享哪些条件（`shared`）。`branch` 指定区分分支的列。移植实验可换成小鼠编号列。

```toml
name = "两孔培养"
same_start = "同一条码标记同一祖先的后代。"
cells = "cells.csv"

[[questions]]
key = "fate"
name = "第 6 天的成熟类型"
question = "同一克隆的后代在两个孔里更常长成同一类细胞吗？"
shared = "分孔前一起培养，分孔后各自生长。"
fate_days = [6]
branch = "well"
```

在源码根目录执行以下命令。

```sh
uv sync --locked
uv run splitfate check out/example/study.toml
uv run splitfate run out/example/study.toml --out out/example-results
```

这四个克隆的起点上限为 57.1 分，与[手算例子](../docs/method.md#四组可以手算的例子)相同。样本太少，误差范围很宽，有些体检项目也无法进行。这个例子只用来核对计算。

## 加上早期观测

按[样例配置](quickstart/study.toml)补入早期细胞，填写 `start_days` 和研究级的 `features`。同一研究可以写多段 `[[questions]]`，每道题用不同的 `key`。

- **输入特征。** 在分开前或分开时测量。`.npz` 文件的 `cell` 数组要与谱系表包含完全相同的细胞编号。`values` 是按这些编号排列的二维浮点数组，每行一个细胞。程序按编号对齐。选基因、标准化和建立坐标时只用无条码细胞，写明用到哪些采样日。
- **选择结局。** 同一孔内合并 `fate_days` 列出的天数，按细胞数算各类型比例，再给各孔相同权重。用 `keep` 或 `drop` 筛选类型。预测成熟进度时，将 `outcome` 设为记录进度的数值列名，按天分别建题，见 [LARRY 培养配置](larry/culture/study.toml)。后代数量受分孔和抽样影响，不能当独立结局。
- **比较环境。** 比较不同条件时，`branch` 填条件列名，`repeat` 填同一条件下区分重复的列名。结果是[条件对照表](larry/cytokines/study.toml)，不评模型。来自同一孔的不同测序文库只能反映部分抽样和测序差异。

## 先体检，再打分

`check` 会检查姐妹细胞是否更相似。研究里可用 `library` 指定测序文库列，检查个别文库有无异常。若不同批次独立加条码，用 `batch` 指定批次列，估计不同祖先拿到同一条码的风险。

`run` 也会先体检。遇到“停止”时，先核对细胞编号、文件行序和批次。程序不自动纠正数据。确需修正时，把依据和原始文件的 SHA-256 指纹写进该数据集的整理脚本。确认数据无误时可在研究的 `accepted` 中按检查项写明理由，成绩单会显示该理由。见[体检规则](../docs/design.md#4-数据体检)。

- **评估克隆**至少有两个分支。有早期观测表时，还必须有观测。每份答卷在同一批克隆上打分。
- **可训练克隆**有早期观测和至少一个分支。每一轮都要排除当前留出的克隆。
- **全部成对克隆**也包括缺少早期观测的克隆。它们的上限另列，不能用它计算模型差距。

研究汇总保存在 `study.json`。预测题的逐克隆结果在 `groups-<key>.csv`，加 `--html` 可生成离线网页 `report-<key>.html`。多道题中只算一道时用 `--question` 选取它的 `key`。提交预测表、逐细胞命运表或导出分组时一次只选一道题。

## 两张通用表

已经按克隆和分支整理好数据时，可以照着 [`bench.toml`](quickstart/bench.toml) 直接描述一道题。这个入口跳过逐细胞体检，使用同样的计分公式。

| 文件 | 列和内容 |
|---|---|
| [结局表](quickstart/outcomes.csv) | 每行一条记录。`group` 是克隆，`branch` 是孔。类别填 `outcome`，数值填 `value`，二选一。可用 `weight` 指定权重 |
| [观测表](quickstart/observations.csv) | 每行一个早期细胞。`group` 以外的列全部作为数值特征交给模型。省去 `observations` 仍可估上限和评外部预测表 |

同一分支有多条记录时，类别题计算各类比例，数值题计算均值和方差。若有多个时间点，结局表和预测表都加 `time`，逐时刻训练和评估。单题输出为 `result.json`、`groups.csv` 和可选的 `report.html`。完整字段见[设计稿第 5 节](../docs/design.md#5-两张通用表)。

## 提交预测与复算

按[首页示例](../README.md#交自己的答卷)导出分组。每个 `repeat` 中依次留出一个 `fold`，只用其他折训练，预测留出折里 `graded=1` 的克隆。按克隆平均各轮预测后交表。类别题表头是 `group` 加所有类别名，概率非负，和与 1 相差不超过 1e-6。数值题表头为 `group,value`。谱系研究的类别题还可交[逐细胞命运表](../methods/README.md)。任何方法都不能接触带条码的晚期细胞。

把数据集加入仓库时，参照 [LARRY 目录](larry/)组织文件。`fetch.py` 下载并核对指纹，`prepare.py` 整理谱系和特征，`run.py` 用公开接口计算汇总。说明里写清来源、许可证、筛选条件、复算命令和结论的限制。只提交脚本、配置、文档和可公开的汇总结果。原始数据、逐细胞文件和逐克隆明细留在本机。
