# splitfate · 细胞命运预测

[English](README.en.md) · [概览与手算](docs/overview.md) · [研究结果](docs/research/README.md) · [代码导读](docs/code/README.md) · [规格索引](docs/specs/README.md)

**一个细胞的后代将来会长成什么样，今天能看出多少？**

一个祖先细胞分裂后，研究者把它的后代分到两个培养孔里，让两边各自生长。同一祖先的后代叫一个**克隆**。如果两孔里的姐妹细胞比不同克隆的细胞更常长成同一类，说明分孔前就有了命运偏向。两边长成不同类型，可能受后来环境的影响，也可能出于偶然。

splitfate [只用于细胞命运预测](docs/decisions/scope.md)。它比较许多克隆在两孔里的结局，估计看清分孔前的全部状态最多能得多少分，这叫**起点上限**。它再给各种方法打分，看它们在同一批克隆上离上限还有多远。

## 一份真实的成绩单

[LARRY 小鼠血细胞实验](docs/research/larry.md)用能遗传的标记（条码）追踪后代。研究者在第 2 天测了基因表达，也就是哪些基因有多活跃。能据此预测第 4 天和第 6 天各类成熟血细胞的比例吗？

以下是终端成绩单节选，来自[有早期观测和两孔结局的 307 个克隆](benches/larry/results/culture.json)。

```text
  起点上限  68.0    95% 误差范围  [62.7, 72.9]

  答卷      得分  95% 误差范围  0                                     100  差距
  只学早期细胞 · 用训练克隆的早期特征和已知结局
  logistic  38.4  [32.4, 44.1]  ████████████████▒▒▒▒▒▒▒▒▒▒▒▒·············  29.6
  forest    35.6  [31.2, 40.1]  ███████████████▒▒▒▒▒▒▒▒▒▒▒▒▒·············  32.4

  看得到晚期细胞 · 还可以使用无条码的晚期细胞
  walk      14.3  [10.1, 18.0]  ██████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒·············  53.7
  walk_fit  34.2  [28.8, 39.4]  ██████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒·············  33.8

  █ 预测到了  ▒ 还没预测到  · 起点决定不了 32.0 分
```

逻辑回归（`logistic`）根据早期表达估计各类概率。它得了 **38.4 分**，离 **68.0 分**的起点上限还差 **29.6 分**。分数衡量预测误差减少了多少，不能当作命中率。

## 跑起来

从源码运行。准备好 git、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.12 或更新版本，依次执行：

```sh
git clone https://github.com/Astrix74/splitfate.git && cd splitfate
uv sync --locked
uv run splitfate check benches/quickstart/study.toml
uv run splitfate run benches/quickstart/study.toml --no-learning-curve --view both --out out/clones
```

这次运行用[随源码提供的 120 个模拟克隆](benches/quickstart/README.md)，无需下载真实数据，在 M1 Pro 上约 15 秒。持续集成在 Linux 和 macOS 上运行全部测试，没有测过 Windows。`check` 检查数据，`run` 打分。`--view terminal|web|both` 默认选终端。`web` 只看网页，`both` 两种都看，后两种需要 `--out`。上例保存 `out/clones/report.html`，交互终端会自动打开网页，重定向时只打印网页路径。按 `P` 可开始演示。

用 `uv run --extra figures splitfate figure out/clones/study.json --out out/figures` 从保存的成绩导出论文插图（PDF 和 300 dpi PNG）。

可用 `--model 名称=文件.py:类名` 交模型。也可先用 `split --folds` 导出各折，再提交预测表。只运行可信代码。[模型接口与文件示例](docs/guides/submit.md)

要在自己的 Python 项目里调用，运行 `uv add git+https://github.com/Astrix74/splitfate`，再[接入模型](docs/guides/submit.md)。

## 两项小鼠血细胞实验中，哪些方法能预测命运？

[LARRY](docs/research/larry.md) 和 [CellTag-multi](docs/research/celltag.md) 都用小鼠血细胞的早期表达预测两份培养中成熟细胞的类型比例。两项实验里，逻辑回归和随机森林的得分都高于零、低于起点上限。校准指用训练克隆的已知结局修正预测概率。

下表只列种子 0。[五次抽样](docs/research/sampling.md)中，[三种已发表的方法](methods/README.md)直接使用时都高于随机游走。校准后的名次会变。在 LARRY 上，校准后的 CellRank 与校准游走的分差区间在种子 0 时跨过零，另四次都在零以上。两项实验中，三种方法校准后的得分都没有超过逻辑回归，这是看过结果后的归纳。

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

## 怎样才能预测得更准？

**每个克隆多测一个早期细胞有帮助。换一种数据缩放有时有小幅帮助。换成神经网络没有带来额外提高。**

- **姐妹网络。** 我们用同一克隆早期细胞之间的相似性训练小网络，锁定规则后在 CellTag-multi、STRACK 和 iEP 上各运行一次。它比逐维标准化的逻辑回归高 2.0 [0.5, 3.6]、3.0 [1.5, 4.5] 和 1.8 [0.4, 3.3] 分，与共用尺度的逻辑回归只差 0.0 [-1.2, 1.2]、0.4 [-0.6, 1.5] 和 0.0 [-1.4, 1.3] 分（98.33% 区间）。[研究过程和全部结果](docs/research/sister-network.md)
- **缩放。** 只把自带的逻辑回归换成共用尺度，在只用早期细胞建立的坐标上，四套数据提高约 1 至 2.5 分。在本页成绩单所用的坐标上，三套数据提高 0.3 至 0.8 分，LARRY 上分不清有没有提高。这些都是看过结果后的比较，证据较弱。给 `run` 加 `--shared-scale`，成绩单里会多比较这一份。
- **多测一个早期细胞。** 三套血细胞数据提高 2.2 至 3.6 分，并在一套事先没看过结局的[肺癌数据](docs/research/watermelon.md)上重现。[比较方法](docs/research/dose.md)
- **早先的网络。** 在 [STRACK](docs/research/strack.md#首次正式结果) 中，起点上限估计为 37.6 分，逻辑回归 13.3 分，固定网络 13.3 分，两者相差 0.02 [-0.65, 0.79] 分（95% 区间）。[这套网络](docs/research/network.md)在 CellTag-multi 上同样没有明确优势。

Chen Haibin 的论文初稿可下载[中文版](https://github.com/Astrix74/splitfate/releases/download/v0.1.0/splitfate-zh.pdf)和[英文版](https://github.com/Astrix74/splitfate/releases/download/v0.1.0/splitfate-en.pdf)。两版均[从研究汇总生成](docs/research/manuscript.md)。[同行研究](docs/research/related.md)列出了各自的任务、划分和可比范围。

## 人类黑色素瘤细胞用药后，同一克隆的后代会走向同一状态吗？

[FateMap](docs/research/fatemap.md) 把同一克隆的后代分到两份培养里。我们在每份中各抽一个后代，比较它们是否落在同一类表达状态。每项实验用没有条码达标的细胞作参考，分出六类。下表是扣除偶然一致后的起点上限（分），方括号为按克隆重抽样得到的 95% 区间。

| 实验 | 成对克隆 | 减均值（原定规则） | 不减均值 |
|---|---:|---:|---:|
| [FM01 · WM989 用维莫非尼](benches/fatemap/results/wm989.json) | 77 | 59.2 [47.9, 69.5] | 43.0 [32.5, 52.5] |
| [FM05 · WM983B 用维莫非尼](benches/fatemap/results/wm983b.json) | 313 | 23.4 [16.4, 29.9] | 33.2 [25.2, 41.0] |
| [FM06 · WM989 未用药](benches/fatemap/results/untreated.json) | 2,057 | 30.8 [28.0, 33.4] | 29.7 [26.9, 32.3] |

FM05 的结果取决于怎样划分类别。减去各自参考细胞的均值，反而把原本相近的两份后代推开了。首轮分析后我们还改过参考细胞的定义。[两套结果](docs/research/fatemap.md)都只覆盖两边存活且被测到的克隆，不能推断药物效应。

## 自己算一次上限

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

起点上限为 **57.1 分**。只有四个克隆，程序会提醒样本太少。[看手算过程和模型得分](docs/overview.md)。

## 接下来读什么

- 想读懂成绩单，看[概览](docs/overview.md)和[推导](docs/method.md)。
- 有数据或模型，看[换成自己的数据](docs/guides/data.md)和[提交答卷](docs/guides/submit.md)。
- 想复算，看[数据集](benches/README.md)和[已发表的方法](methods/README.md)。
- 想改程序，先看[仓库里有什么、数据怎样流动](docs/architecture.md)，再找[模块规格](docs/specs/README.md)。
- 想接着研究，看[已知结论、可用数据和下一步问题](docs/roadmap.md)。

## 怎样引用

请按 [CITATION.cff](CITATION.cff) 引用软件，注明实际使用的提交哈希。使用真实数据时请同时引用相应论文和数据来源，见 [LARRY 原论文](https://doi.org/10.1126/science.aaw3381)、[CellTag-multi 数据说明](benches/celltag/README.md#数据来源与许可)、[其余数据的入口](benches/README.md)。代码采用 [Apache-2.0](LICENSE) 许可证。[参与贡献](CONTRIBUTING.md)
