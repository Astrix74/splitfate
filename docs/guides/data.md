# 换成自己的数据

先确定哪些细胞有共同的祖先，再确定后代分开后在哪些地方独立生长。同一祖先的后代算一个克隆。一个克隆至少要在两个孔或两只小鼠中留下结局，才能用来估计起点上限。把同一个孔里的细胞随机分成两半，无法替代独立培养。

先在[源码根目录准备环境](../../README.md#跑起来)。手里只有两个孔的结局时，先用[四个克隆的文件](../../README.md#自己算一次上限)跑一遍。要加上模型，再准备分开前的观测。

## 从现有 h5ad 或 CSV 生成配置

在仓库根目录运行 `uv run splitfate init data/culture.h5ad`。命令先列出每列的不同取值数、缺失数、例子和可用坐标。信息不全时会给出补全命令，退出码为 2。按实验选好列和日期后再运行，例如下面这条命令。

```sh
uv run splitfate init data/culture.h5ad --clone clone_id --day time --type cell_type --branch well --start-days 2 --fate-days 4 6 --features X_pca
```

程序取 `obs` 的行名作为细胞编号，从 `obsm` 读取指定的稠密二维坐标，不加载表达矩阵。请把注释和坐标保存在同一个文件内。也可以把输入换成 `cells.csv` 或 `cells.csv.gz`，并把 `--features` 换成同目录的 `.npz` 文件名。去掉 `--start-days` 和 `--features` 只估计起点上限。需要筛掉某些结局类型时加 `--drop` 和类型名。

`init` 在数据旁写出并检查 `study.toml`。体检停止时仍保留配置，先核对数据，再按提示复查。已有同名文件时用 `--out other.toml` 指定新名字。请按实验核对 `shared`，再核对文件顶层的设置。

| 设置 | 怎样核对 |
|---|---|
| `columns` | 例如 `columns = {clone = "clone_id", day = "time", type = "cell_type"}`。未指定的字段按同名列读取 |
| `days` | 例如 `days = {"Day 2" = 2, "Day 4" = 4, "Day 6" = 6}`。填写后要涵盖所有采样日。原列已是数字时可以省略 |
| `missing` | 例如 `missing = ["NA", "unassigned"]`。这些文字在克隆编号和细胞类型两列中按空白处理。`init` 也会识别 `-1`，保留编号 `0`。最大克隆占带条码细胞的比例超过一成时，请确认它的编号是否表示未测到条码 |
| `coordinates` | `init` 无法判断坐标来源，请自行填写。只用无条码细胞填 `"unbarcoded"`，只用早期细胞填 `"early"`，全部细胞填 `"all"`。坐标由模拟公式、预训练模型或外部参照给出，没有用本研究的细胞拟合时填 `"fixed"` |

带条码的晚期细胞参与建立坐标时，坐标可能带有结局信息。填 `"all"` 或未填时，`check` 和成绩单会提醒预测得分可能偏高。只用坐标做体检、只算上限或比较条件时没有这条提醒。

## 加上早期观测

按[样例配置](../../benches/quickstart/study.toml)补入早期细胞，填写 `start_days` 和研究级的 `features`。同一研究可以写多段 `[[questions]]`，每道题用不同的 `key`。

- **输入特征。** 在分开前或分开时测量。`.npz` 文件的 `cell` 数组要与谱系表包含完全相同的细胞编号。`values` 是按这些编号排列的二维浮点数组，每行一个细胞。程序按编号对齐。选基因、标准化和建立坐标时只用无条码细胞，写明用到哪些采样日。
- **选择结局。** 同一孔内合并 `fate_days` 列出的天数，按细胞数算各类型比例，再给各孔相同权重。用 `keep` 或 `drop` 筛选类型。预测成熟进度时，将 `outcome` 设为记录进度的数值列名，按天分别建题，见 [LARRY 培养配置](../../benches/larry/culture/study.toml)。后代数量受分孔和抽样影响，不能当独立结局。
- **比较环境。** 比较不同条件时，`branch` 填条件列名，`repeat` 填同一条件下区分重复的列名。结果是[条件对照表](../../benches/larry/cytokines/study.toml)，不评模型。来自同一孔的不同测序文库只能反映部分抽样和测序差异。

## 先体检，再打分

`check` 会检查姐妹细胞是否更相似。研究里可用 `library` 指定测序文库列，检查个别文库有无异常。若不同批次独立加条码，用 `batch` 指定批次列，估计不同祖先拿到同一条码的风险。

`run` 也会先体检。遇到“停止”时，先核对细胞编号、文件行序和批次。程序不自动纠正数据。确需修正时，把依据和原始文件的 SHA-256 指纹写进该数据集的整理脚本。确认数据无误时可在研究的 `accepted` 中按检查项写明理由，成绩单会显示该理由。见[体检规则](../specs/checks.md)。

```sh
uv run splitfate check data/study.toml
uv run splitfate run data/study.toml --view both --out out/culture
```

主成分等特征的单位相同时，给 `run` 加 `--shared-scale`，可以多比较一份各列共用尺度的逻辑回归（数值题为岭回归）。这样能保留各列原有的大小差别，单位不同时不适用。用 Python 时给 `run` 或 `run_study` 传 `shared_scale=True`。

研究汇总保存在 `study.json`。预测题的逐克隆结果在 `clones-<key>.csv`，加 `--view web` 或 `--view both` 会把所有题的成绩和条件对照写进同一份离线网页 `report.html`，打开后按 `P` 即可演示。多道题中只算一道时用 `--question` 选取它的 `key`。提交预测表、逐细胞命运表或导出分组时一次只选一道题。

## 两张通用表

已经按克隆和分支整理好数据时，可以照着 [`bench.toml`](../../benches/quickstart/bench.toml) 直接描述一道题。这个入口跳过逐细胞体检，使用同样的计分公式。

| 文件 | 列和内容 |
|---|---|
| [结局表](../../benches/quickstart/outcomes.csv) | 每行一条记录。`clone` 是克隆，`branch` 是孔。类别填 `outcome`，数值填 `value`，二选一。可用 `weight` 指定权重 |
| [观测表](../../benches/quickstart/observations.csv) | 每行一个早期细胞。`clone` 以外的列全部作为数值特征交给模型。省去 `observations` 仍可估上限和评外部预测表 |

如果只测了条码数量，没有单细胞表达，可以用 `weight` 填计数。例如克隆 c1 在第一孔有 12 条 A 类、3 条 B 类记录，结局表里写两行。其余孔和克隆也按此填写。

```csv
clone,branch,outcome,weight
c1,1,A,12
c1,1,B,3
```

`weight` 只影响该分支内的类型比例或数值均值和方差。两个孔仍然等权。使用非单位权重时，不拆分分支内混合和分支间差异。

若要分别比较不同采样日，请每天各出一道题。结局、观测、预测表都不能带 `time` 列。单题输出为 `result.json`、`clones.csv` 和可选的 `report.html`。完整字段见[通用表规格](../specs/bench.md)。

## 已有 AnnData 对象

如果细胞注释和测量值已存在 AnnData 对象里，导入 `cells_from_anndata` 后只需最后一行。想用样例试跑，用 `uv run --with anndata==0.13.5 python` 打开 Python，再粘贴整段。

```python
import pandas as pd
from anndata import AnnData
from splitfate import cells_from_anndata

obs = pd.read_csv("benches/quickstart/cells.csv.gz", dtype=str, keep_default_na=False)
adata = AnnData(obs=obs.set_index("cell"))
cells = cells_from_anndata(adata, clone="clone", day="day", type="type", columns=["well"])
```

把 `cells` 传给 [`Study`](../specs/study.md)。要同时读取 `adata.obsm["X_pca"]` 中的坐标，在转换时加上 `features="X_pca"`。

[所有配置字段](../specs/study.md) · [提交自己的答卷](submit.md) · [接入已发表的方法](method.md)
