# splitfate · 细胞命运预测

[English](README.en.md) · [建题指南](benches/README.md) · [计分方法](docs/method.md)

**一个细胞的后代将来会长成什么样，今天能看出多少？**

一个祖先细胞分裂后，研究者把它的后代分到两个培养孔里，让两边各自生长。同一祖先的后代叫一个**克隆**。如果两孔里的姐妹细胞比不同克隆的细胞更常长成同一类，说明分孔前就有了命运偏向。两边长成不同类型，可能受后来环境的影响，也可能出于偶然。

splitfate 是一个评估细胞命运预测方法的框架。它比较许多克隆在两孔里的结局，估计看清分孔前的全部状态最多能得多少分，这叫**起点上限**。它再给各种方法打分，看它们在同一批克隆上离上限还有多远。

## 一份真实的成绩单

[LARRY 小鼠血细胞实验](benches/larry/README.md)用能遗传的标记（条码）追踪后代。研究者在第 2 天测了基因表达，也就是哪些基因有多活跃。能据此预测第 4 天和第 6 天各类成熟血细胞的比例吗？

以下是终端成绩单节选，来自[有早期观测和两孔结局的 307 个克隆](benches/larry/results/culture.json)。

```text
  起点上限  68.0    95% 误差范围  [62.7, 72.9]

  答卷      得分  95% 误差范围  0                                     100  差距
  只学早期细胞 · 用训练组的早期特征和已知结局
  logistic  38.4  [32.4, 44.1]  ████████████████▒▒▒▒▒▒▒▒▒▒▒▒·············  29.6
  forest    35.6  [31.2, 40.1]  ███████████████▒▒▒▒▒▒▒▒▒▒▒▒▒·············  32.4

  看得到晚期细胞 · 还可以使用无条码的晚期细胞
  walk      14.3  [10.1, 18.0]  ██████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒·············  53.7
  walk_fit  34.2  [28.8, 39.4]  ██████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒·············  33.8

  █ 预测到了  ▒ 还没预测到  · 起点决定不了 32.0 分
```

逻辑回归（`logistic`）根据早期表达估计各类概率。它得了 **38.4 分**，离 **68.0 分**的起点上限还差 **29.6 分**。分数衡量预测误差减少了多少，不能当作命中率。

## 跑起来

目前从源码运行。准备好 git、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.12 或更新版本，依次执行：

```sh
git clone https://github.com/Astrix74/splitfate.git && cd splitfate
uv sync --locked
uv run splitfate check benches/quickstart/study.toml
uv run splitfate run benches/quickstart/study.toml --no-learning-curve --html --out out/clones
```

这里用的是随源码提供的 [120 个模拟克隆](benches/quickstart/README.md)，无需下载两套真实数据。`check` 检查数据，`run` 打分。成绩默认显示在终端。加上 `--html`，整项研究还会保存到 `out/clones/report.html`，离线就能打开。按 `P` 开始演示，用方向键或空格翻页，按 `F` 切换全屏，按 `Esc` 回到原来的阅读位置。

## 两项小鼠血细胞实验中，哪些方法能预测命运？

[LARRY](benches/larry/README.md) 和 [CellTag-multi](benches/celltag/README.md) 都用小鼠血细胞的早期表达预测两份培养中成熟细胞的类型比例。两项实验里，逻辑回归和随机森林的得分都高于零、低于起点上限。[三种已发表的方法](methods/README.md)直接使用时都高于随机游走。校准后，三种方法的得分都低于逻辑回归。它们与校准后游走的配对分差区间都跨过零，分不出高低。

<!-- splitfate:mouse-scores -->

| 得分 [95% 区间] | [LARRY](benches/larry/results/methods.json) | [CellTag-multi](benches/celltag/results/methods.json) |
|:---|---:|---:|
| 起点上限 | 68.0 [62.7, 72.9] | 48.2 [40.5, 55.4] |
| 逻辑回归 | 38.4 [32.4, 44.1] | 29.4 [22.1, 35.7] |
| 随机森林 | 35.6 [31.2, 40.1] | 28.2 [22.2, 33.3] |
| 随机游走，直接使用 | 10.7 [7.2, 13.6] | -61.8 [-80.9, -47.3] |
| 随机游走，校准后 | 32.8 [27.6, 37.7] | 22.6 [16.1, 28.2] |
| CellRank，直接使用 | 22.5 [15.1, 29.5] | 2.6 [-8.0, 11.4] |
| CellRank，校准后 | 34.6 [29.1, 40.1] | 24.3 [17.8, 30.3] |
| CoSpar，直接使用 | 20.9 [13.6, 27.5] | -3.4 [-13.1, 4.8] |
| CoSpar，校准后 | 34.2 [28.8, 39.4] | 21.0 [15.1, 26.3] |
| 最优传输，直接使用 | 19.1 [12.2, 25.6] | 8.7 [3.0, 14.5] |
| 最优传输，校准后 | 33.4 [28.3, 38.6] | 23.5 [17.1, 29.3] |

<!-- /splitfate:mouse-scores -->

每列的 0 分参照（猜总体比例）和起点上限都不同，只能在同一列内比较。每项实验中，直接用到晚期细胞的四种方法共用同一批抽取的 9,000 个细胞，校准只用训练克隆的结局。区间按克隆重抽得到，不含抽取细胞带来的波动，而这种波动可能很大。在 CellTag-multi 上，随机游走直接使用时，用[全部细胞](benches/celltag/results/culture.json)得 -20.0 分，用这 9,000 个细胞得 -61.8 分。本页开头的成绩单节选用的也是全部细胞，所以其中 LARRY 的随机游走得分与表中不同。人类黑色素瘤实验没有可用的早期观测，只能估计上限。

## 人类黑色素瘤细胞用药后，同一克隆的后代会走向同一状态吗？

[FateMap](benches/fatemap/README.md) 把同一克隆的后代分到两份培养里。我们在每份中各抽一个后代，比较它们是否落在同一类表达状态。每项实验用没有条码达标的细胞作参考，分出六类。下表是扣除偶然一致后的起点上限（分），方括号为按克隆重抽样得到的 95% 区间。

| 实验 | 成对克隆 | 减均值（原定规则） | 不减均值 |
|---|---:|---:|---:|
| [FM01 · WM989 用维莫非尼](benches/fatemap/results/wm989.json) | 77 | 59.2 [47.9, 69.5] | 43.0 [32.5, 52.5] |
| [FM05 · WM983B 用维莫非尼](benches/fatemap/results/wm983b.json) | 313 | 23.4 [16.4, 29.9] | 33.2 [25.2, 41.0] |
| [FM06 · WM989 未用药](benches/fatemap/results/untreated.json) | 2,057 | 30.8 [28.0, 33.4] | 29.7 [26.9, 32.3] |

**FM05 的 23.4 分和 33.2 分都不能单独当作定论。** 原定规则假设两份培养的参考细胞构成相近，可以减去各自的平均位置来消除批次差异。FM05 不满足这个假设。看到结果后补做的核对表明，这一步把本来接近的两份后代推开了。直接比较基因表达不需要这一步，FM05 的 MLANA 上限为 45.2 分，ACTA2 为 −0.8 分。

参考细胞也会影响结果。首轮只用没有条码读段的细胞，FM01 和 FM05 的上限分别为 58.9 和 1.7 分，FM06 的成对后代全落入一类。看到这一结果后，我们才改用上表的参考细胞。多条条码达标的细胞不参与拟合或计分。按首轮口径，FM05 即使不减均值也只有 2.6 分。两套参考口径差异的原因尚未查明。

[Goyal 等人](https://doi.org/10.1038/s41586-023-06342-8)根据后代群体的整体表达，认为耐药状态大多在用药前就定了。两个群体即使整体相似，也可能各含多种状态，抽到的两个细胞就未必同类。这里的分数不能解释为命运已定的细胞比例。只有两边都存活且被测到的克隆入选。FM01 和 FM06 没有共同条码，不能据此预测同一克隆用药后的结局或推断药物效应。

## 换成自己的数据

**已有 h5ad 文件时，直接从命令行开始。** 先运行 `uv run splitfate init data/culture.h5ad`，查看细胞注释 `obs` 各列的取值、缺失数和可用的 `obsm` 坐标。程序会标出唯一匹配的列，遇到歧义时给出待补全的命令。例如用第 2 天的主成分预测第 4 和第 6 天的细胞类型，可以这样写。

```sh
uv run splitfate init data/culture.h5ad --clone clone_id --day time --type cell_type --branch well --start-days 2 --fate-days 4 6 --features X_pca
uv run splitfate run data/study.toml --out out/culture
```

`init` 在数据旁生成并检查 `study.toml`。运行 `run` 前，按实验核对同一起点的依据（`same_start`）、分支共享的条件（`shared`）、日期换算和缺失写法。若已有同名文件，可用 `--out other.toml` 换名。只看上限时省去 `--start-days` 和 `--features`。CSV 和压缩 CSV 也可用 `init`，特征填配套的 `.npz` 文件名。

请在配置顶层用 `coordinates` 写明坐标来源。只用无条码细胞填 `"unbarcoded"`，只用早期细胞填 `"early"`，由预训练模型、外部参照或模拟公式给出填 `"fixed"`。用全部细胞填 `"all"`。填 `"all"` 或留空时，预测题会提醒得分可能偏高，起点上限不受影响。

要跑[最优传输、CellRank 或 CoSpar](methods/README.md)，先运行 `uv run splitfate export data/study.toml --out data/standard`，再把 `data/standard/study.toml` 交给方法脚本。

**从一张小表开始。** 先用四个克隆试算起点上限。新建文件夹 `out/example/`，在里面新建 `cells.csv`，每行写一个细胞。前三个克隆在两孔中的结局相同，第四个不同。

```csv
cell,clone,day,type,well
c1,g1,6,A,1
c2,g1,6,A,2
c3,g2,6,A,1
c4,g2,6,A,2
c5,g3,6,B,1
c6,g3,6,B,2
c7,g4,6,A,1
c8,g4,6,B,2
```

在同一目录新建 `study.toml`。`[[questions]]` 上面写整项研究的设置，下面写这道题看哪几天的结局、怎样区分分支，以及两孔共享的条件。

```toml
name = "分孔培养"
same_start = "同一条码的细胞来自同一个祖先。"
cells = "cells.csv"

[[questions]]
key = "fate"
name = "第 6 天的细胞类型"
question = "第 6 天的细胞类型有多少在分孔前就定了？"
shared = "同一克隆的细胞在分孔前一起培养。"
fate_days = [6]
branch = "well"
```

```sh
uv run splitfate check out/example/study.toml
uv run splitfate run out/example/study.toml --out out/mine
```

起点上限为 **57.1 分**。只有四个克隆，程序会提醒样本太少。换成自己的谱系表时，按下面的含义填写各列。

| 列 | 填什么 |
|---|---|
| `cell`、`clone` | 唯一的细胞编号、克隆编号。没测到条码时留空 `clone` |
| `day`、`type` | 采样日、细胞类型。类型未知时留空 |
| `well` | 孔号。移植实验可用小鼠编号，把 `branch` 指向对应列 |

要比较模型，先把早期细胞也写入谱系表。按[样例配置](benches/quickstart/study.toml)，在文件顶层加 `features = "features.npz"`，在题目里加 `start_days = [2]`。NumPy 特征文件中，`cell` 是形状为 `(细胞数,)` 的字符串数组，编号与整张谱系表一一对应。`values` 是形状为 `(细胞数, 特征数)` 的浮点数组，第 i 行对应 `cell[i]`。建立表达坐标时只用没测到条码的细胞。

如果细胞注释和测量值已存在 AnnData 对象里，导入 `cells_from_anndata` 后只需最后一行。想用样例试跑，用 `uv run --with anndata==0.13.5 python` 打开 Python，再粘贴整段。

```python
import pandas as pd
from anndata import AnnData
from splitfate import cells_from_anndata

obs = pd.read_csv("benches/quickstart/cells.csv.gz", dtype=str, keep_default_na=False)
adata = AnnData(obs=obs.set_index("cell"))
cells = cells_from_anndata(adata, clone="clone", day="day", type="type", columns=["well"])
```

把 `cells` 传给 [`Study`](docs/design.md#102-模块之间的约定)。要同时读取 `adata.obsm["X_pca"]` 中的坐标，在转换时加上 `features="X_pca"`。

若已整理好每个克隆的早期特征和各孔结局，也可以直接交[观测表和结局表](benches/README.md#两张通用表)。

## 交自己的答卷

每个克隆的预测都必须来自训练时没见过它的模型。任何方法都不能使用带条码的晚期细胞。外部表格的生成过程由提交者负责，程序无法核验。

**每个克隆一行。** 先导出分组表。每轮依次留出一批克隆（一折），只用其他折训练，再把同一克隆各轮的预测取平均。第二行用现成的[概率表](benches/quickstart/predictions.csv)示范交卷，第一列是 `group`，其余每列是一种命运的概率。

```sh
uv run splitfate split benches/quickstart/study.toml --out out/splits.csv
uv run splitfate run benches/quickstart/study.toml --predictions trial=benches/quickstart/predictions.csv --no-learning-curve --out out/trial
```

**每个早期细胞一行。** 用 `--fates` 提交各类概率，覆盖训练和评估克隆的早期细胞。程序按克隆取平均，另列一份用训练克隆修正过概率的成绩。见[逐细胞命运表](methods/README.md)。

**直接交模型。** 在 `uv run python` 里运行下面的例子。每折新建一棵决策树，从早期特征学习各类细胞的比例。

```python
from functools import partial

from sklearn.tree import DecisionTreeRegressor
from splitfate import load_study, run_study, show

study = load_study("benches/quickstart/study.toml")
tree = partial(DecisionTreeRegressor, max_depth=3, random_state=0)
result = run_study(study, models={"tree": tree}, learning_curve=False)
show(result)
```

自己的模型需实现 `fit(X, Y, weight)` 和 `predict(X)`。每行对应一个早期细胞，权重让每个克隆贡献相同。`Y` 和预测都按类别顺序给出比例，数值题则每行给一个数。

## 怎样读成绩单

- **看得分。** 每个克隆都猜总体比例，长期平均得 0 分。数值题的参照是总体平均值。负分表示比参照差，完全猜中得 100 分。
- **看方法用了什么。** 随机森林（`forest`）综合多棵决策树的预测。随机游走（`walk`）沿相似细胞间的连线走，看会到达哪种成熟细胞。`walk_fit` 用训练克隆的结局修正这些概率。LARRY 和 CellTag-multi 都用各天的无条码细胞建立坐标，因此早期模型也间接用到了晚期表达。
- **看误差范围。** 程序以克隆为单位反复抽样，每次用同一批克隆比较所有方法。95% 误差范围只反映抽样波动，不含重新训练的波动。比较方法时看分差的范围，跨过零就还分不出高低。

## 不能说明什么

起点上限假设分开后各分支独立、条件可互换。它取决于实验设计，单靠测到的表达未必能达到。上限本身也有抽样误差，得分偶尔会略高于它。

“起点决定不了”还包括分孔时姐妹之间已有的差异、抽样和标注误差。整批克隆的分数不能断定一个细胞的命运。分孔时一边多分到的细胞，另一边就会少分到，所以不能拿后代数量当独立结局。

## 怎样知道它算得对

用答案能算出来的题检验。`uv run splitfate demo --out out/demo` 按已知规则生成 [1,500 个模拟克隆](docs/design.md#91-模拟克隆每个数字都有标准答案)，再像真实数据一样打分。规则决定的起点上限是 55.7 分，这批克隆估出 56.6 分，误差范围 [53.2, 59.9]。只看早期表达最多能得 38.9 分，逻辑回归得了 38.9 分。

[小世界](docs/design.md#92-小世界每个数字都有标准答案)里，预测机器人走完第 16 步会在哪个区域，按规则算出的上限是 38.8 分。每个起点独立走两次，估出的上限是 37.2 分，相差 1.6 分。

[混沌系统](docs/design.md#93-混沌系统起点可以随意复制)用更多次重复作参照。时刻 1.5，每个起点跑两次估出 95.5 分，另取一批起点各跑 24 次估出 95.7 分，相差 0.2 分。换台电脑，舍入误差可能让轨迹略有不同。

## 与已有工作的关系

[Weinreb 等人](https://doi.org/10.1126/science.aaw3381)已用姐妹细胞发现，早期测到的表达没能反映全部命运偏向。splitfate 在同一批克隆上估计上限、模型得分和两者之差的误差范围。

中性粒细胞和单核细胞是两类白细胞。[fatescore 论文第 4 节](https://arxiv.org/html/2611.36326v1#S4)用 AUROC 衡量能否把中性粒占优的克隆排在单核占优的克隆前面。分类器只看第 2 天的基因表达和细胞最初分在哪一组，得到 0.87。随机游走得到 0.81。这里的 [`myeloid` 题](benches/larry/results/culture.json)也显示逻辑回归高于随机游走，但[筛选条件和指标不同](benches/larry/README.md#与-fatescore-对照)，只能比较方向。

[FateMultiplicity](https://arxiv.org/html/2610.11185v1) 用同一克隆的其他成员预测一个成员，以命中率作参照。这里用扣除碰巧一致后的上限与概率预测比较。

<details>
<summary>上限和得分的统计依据</summary>

类别题的上限和 Fleiss’ κ 一样扣除碰巧一致的部分，并对小样本作了修正。得分用 Brier 技巧评分，衡量概率预测比猜总体比例减少了多少平方误差。数值题中，若每个克隆的分支数相同、每个分支只有一条记录，上限就等于衡量组内相似程度的组内相关系数 ICC(1)。见[公式和推导](docs/method.md#与已有工作的关系)。

[Brain-Score](https://brain-score.readthedocs.io/en/latest/modules/benchmarks.html) 为每项评测设置上限。[重复实验研究](https://arxiv.org/abs/2612.35243)说明，共享条件不同，上限也会变。[遗传率缺失](https://pmc.ncbi.nlm.nih.gov/articles/PMC2831613/)研究比较家系资料估出的遗传影响和已知基因变异能解释的部分。[成对回答](https://arxiv.org/abs/2402.08733)和[高阶校准](https://arxiv.org/abs/2412.18808)研究如何区分结果的随机性和模型知识的不足。

</details>

## 怎样引用

请按 [CITATION.cff](CITATION.cff) 引用软件，注明实际使用的提交哈希。使用真实数据时请同时引用相应论文和数据来源，见 [LARRY 原论文](https://doi.org/10.1126/science.aaw3381)和 [CellTag-multi 数据说明](benches/celltag/README.md#数据来源与许可)。代码采用 [Apache-2.0](LICENSE) 许可证。[参与贡献](CONTRIBUTING.md)
