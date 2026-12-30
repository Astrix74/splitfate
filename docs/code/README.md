# 用一次判卷读懂工程

先读[四个克隆的手算](../overview.md#四个克隆手算一次)，再顺着下面的调用读。想查某个名称，直接进[库](library.md)、[研究和工具](research.md)、[测试](verification.md)。每张表里，缩进的一行是上面那个文件定义的类。

## 模型、上限和成绩怎样连起来

把一个克隆想成一道题。第 7 天测到的基因表达是题面，第 14 天两孔各自的细胞比例是两份答案。模型交一组概率。上限和模型成绩分别算，最后放到同一张表里。模型训练时拿不到本题答案，也不需要先知道上限。

| 顺序 | 从哪里开始 | 这里要问的问题 |
|---|---|---|
| 1 | [STRACK 的 study.toml](../../benches/strack/culture/study.toml) → [load_study](../../src/splitfate/data/cells.py) | `Study` 是整项研究。`Cells` 用细胞编号连接表达坐标和谱系信息。两道 `Question` 共用同一张表，排除或保留 HSC、MPP |
| 2 | [run_study](../../src/splitfate/grading/study.py) → [inspect](../../src/splitfate/grading/checks.py) | 姐妹像不像，文库有没有异常，条码能否区分祖先？只想做体检可以单独调用 `inspect_study` |
| 3 | [assemble_bench](../../src/splitfate/data/bench.py) → [read_exam](../../src/splitfate/data/tables.py) | `Bench` 说明一道题用了哪些表。`Exam` 把克隆、分支和观测行排齐。只有一个孔有结局的克隆可以训练，需要两个孔才能评估上限 |
| 4 | [分折](../../src/splitfate/models/folds.py) → [逐折训练](../../src/splitfate/models/fitting.py) | 一折就是一批暂时藏起的克隆。`Fold` 给出训练行、预测行和权重。`cross_fit` 每折建一个新模型，多行预测先在克隆内平均，再跨重复平均 |
| 5 | [grade_exam](../../src/splitfate/grading/analysis.py) → [grade](../../src/splitfate/scoring/shares.py) | 对同一批评估克隆，用两孔之间的分歧估计上限，用预测与真实后代的平方误差给模型打分。按克隆同步重抽得到各自的 95% 区间和配对分差 |
| 6 | [结果类型](../../src/splitfate/types.py) → [输出](../../src/splitfate/report/output.py) | `StudyResult` 收齐每题的 `QuestionResult`。预测题有 `Result`，每个模型一项 `Entry`，其中 `score` 是得分，`missed` 是差距。条件对照另存，不排模型名次 |

这也解释了为什么仅有分孔结局可以单算上限，为什么只交一张预测表也能评分。把数据整理成通用表后，`run(Bench)` 直接从第 3 步进入单题流程。通用表缺少细胞级信息，不能代替谱系研究的体检。

## 三类方法从哪里接入

| 手里有什么 | 交给谁 | 谁防止泄漏 |
|---|---|---|
| 一个能训练的模型 | [命令行加载](../../src/splitfate/cli/models.py)或 `models=`。每折调用无参工厂创建实现 `fit` 和 `predict` 的对象。内置模型的例子在 [baselines.py](../../src/splitfate/models/baselines.py) | [forecasts.py](../../src/splitfate/grading/forecasts.py) 每折给新模型训练数据。模型作者仍需保证外部预训练和全局状态合规 |
| 已算好的逐克隆或逐轮逐细胞预测 | [导出每折数组](../../src/splitfate/cli/folds.py)后用外部程序训练，交 `--predictions`。见[文件检查](../../src/splitfate/data/predictions.py) | 程序检查编号、轮次和概率，无法从一张表判断模型是否提前看过答案 |
| 从细胞图得到的命运概率 | [外部方法脚本](../../methods/README.md)或[内置游走](../../src/splitfate/models/walk.py)。`--fates` 用于命运表，另交按训练克隆校准的版本 | [研究流程](../../src/splitfate/grading/study.py)从图中排除带条码的晚期细胞。外部程序也必须遵守[相同规则](../guides/method.md) |

[提交完整示例](../guides/submit.md)里有对外的文件格式。判卷器和模型彼此仅通过数组交接。结果汇总可用 `summarize` 直接取字典，研究脚本无须生成临时明细。

## 哪一处改动会影响什么

- **新数据**放在 [benches](../../benches/README.md)。下载指纹、字段映射和排除理由随数据走。正式结论回到[研究记录](../research/README.md)。新增已发表方法放到 [methods](../../methods/README.md)。两者只引用顶层公开接口。
- **改公式**先看[计分规格](../specs/scoring.md)和[推导](../method.md)。变更可能使历史研究的数字失去可比性。改分折要同时核对模型实收数组和外部导出。
- **改显示**只进对应目录。终端在 [text](../../src/splitfate/report/text)，网页在 [web](../../src/splitfate/report/web)，其中 [JS](../../src/splitfate/report/web/report.js) 处理翻页与交互，[CSS](../../src/splitfate/report/web/report.css) 控制版式。论文图在 [print](../../src/splitfate/report/print)。三者共用已经算出的结果，网页和论文图还共用[克隆顺序](../../src/splitfate/report/order.py)。
- **改依赖**看 [pyproject.toml](../../pyproject.toml) 声明和 [uv.lock](../../uv.lock) 锁定的环境。[持续集成](../../.github/workflows/ci.yml)跑离线测试、构建和演示。只有 `src/splitfate` 进入 wheel，公开研究另从源码运行。

## 自己走一遍

在仓库根目录执行。下面使用随仓库提供的模拟数据，不下载真实细胞。

```sh
uv run --locked splitfate check benches/quickstart/study.toml
uv run --locked splitfate split benches/quickstart/study.toml --out out/groups.csv --folds out/folds
uv run --locked splitfate run benches/quickstart/study.toml --no-learning-curve --view both --out out/read
uv run --locked --extra figures splitfate figure out/read/study.json --out out/plots --lang en
```

先比较一折的 `train.npz` 和 `test.npz`。后者只有细胞、克隆和特征。再对照 `out/read/study.json`、逐克隆 CSV 和 `report.html`。看一遍[分层图](../architecture.md)，再按问题查索引即可。

执行 `uv run --locked python tools/source_map.py` 更新索引，加 `--check` 只核对。新增文件、移动模块或更改类说明时，[索引测试](../../tests/test_source_map.py)会检查是否同步。
