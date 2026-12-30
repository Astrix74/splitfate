# 从一张细胞表到一份成绩单

[概览](overview.md)讲实验，[规格](specs/README.md)讲各步承诺的行为，[风险和核对](review.md)列出风险和核对办法。下面按四层结构读代码。图里的箭头表示数据流，调用由判卷层和入口层组织。

```mermaid
flowchart TD
    demo[模拟数据] --> study[谱系研究]
    cells[CSV 或 h5ad + study.toml] --> study
    study --> check{数据体检}
    check -->|未放行的停止| stop[说明原因和复查办法]
    check -->|条件题| compare[条件对照]
    check -->|预测题| bench[单题 Bench]
    tables[通用表 + bench.toml] --> bench
    bench --> clones[选择评估克隆]
    models[内置模型与外部模型工厂] --> fit
    clones --> fit[留出预测]
    fates[逐细胞命运表] --> fit
    clones --> score[计分与对照]
    fit --> score
    external[外部逐克隆预测] --> score
    score --> grade[比较、分层与结论]
    grade --> result[单题或研究结果]
    compare --> result
    result --> report[终端、网页和文件]
    report --> saved[汇总与逐克隆明细]
    saved --> printed[论文插图]
```

## 仓库里有什么

| 目录 | 放什么 |
|---|---|
| `src/splitfate/` | 可安装的核心库，读数据、体检、训练、计分、出报告 |
| `benches/` | 每套真实数据的下载、制表和判卷脚本，跨数据的研究程序，以及只含汇总的 `results/` |
| `methods/` | 已发表方法的适配脚本，各用独立环境 |
| `tests/` | 离线测试，目录与被测代码对应 |
| `tools/` | 锁定运行、生成论文、更新源码索引 |
| `docs/` | 规格、决策、研究记录、使用指南和论文模板 |

以下内容只留在本机，由 `.gitignore` 排除：原始数据和逐细胞坐标（体积大，且部分来源没有写明再分发许可），逐克隆预测，锁定运行的完整记录，生成的论文 PDF。仓库保存它们的指纹、生成命令和汇总，因此能重建并核对。

## 依赖方向

路径相对 `src/splitfate/`。每一层只可依赖更低的层。第 2 层的五个模块各自独立，彼此不能导入，只通过第 1 层类型交接。

| 层 | 包或文件 | 负责什么 |
|---|---|---|
| 4 | `cli/`、`__init__.py`、`__main__.py` | [命令和公开调用](specs/interface.md)，选输入、输出和演示 |
| 3 | `grading/` | [体检](specs/checks.md)、[研究和单题判卷](specs/grading.md)，串起第 2 层 |
| 2 | `data/` | [研究](specs/study.md)、[通用表](specs/bench.md)、配置生成和导出 |
| 2 | `models/` | [交叉拟合和游走](specs/models.md) |
| 2 | `scoring/` | [公式、区间和对照](specs/scoring.md)，根据判卷规格产生结论 |
| 2 | `report/` | [终端、网页、论文图](specs/report.md)及 JSON、CSV 写出 |
| 2 | `simulation.py` | [模拟克隆](specs/demos.md)的数据和参照 |
| 1 | `types.py`、`errors.py` | 数据对象、模型约定和输入错误 |

## 从哪里读代码

[顺着一次真实判卷读](code/README.md) · [核心库每个文件和类](code/library.md) · [研究脚本](code/research.md) · [测试](code/verification.md)

1. 从 `cli/` 的 `main` 或顶层公开接口开始。`load_study` 读细胞和题目，`load_bench` 直接读一道题。先看 `Study`、`Question`、`Cells` 和 `Bench` 四种数据。
2. 看 `run_study` 如何选题、调用体检、用 `make_bench` 出题。再看单题流程怎样通过 `read_exam` 整理成 `Exam`。它把克隆编号、分支和观测放在同一顺序，标出哪些克隆可训练、可评估。
3. 看训练如何产生留出预测，怎样和外部表格按克隆对齐。模型只接收该次训练或预测所需的数组。游走和外部方法需要的细胞另由研究流程筛出。
4. 用 `split_shares` 读懂一次计分，再看整批答卷如何共用重抽样。`Result` 内，每个 `Entry` 是一份答卷，各项区间都是 `Interval`。
5. `StudyResult` 汇总每道题。`show` 和 `save` 消费已算好的结果，网页脚本只管交互。

## 模块交接时看哪些字段

| 交接 | 约定 |
|---|---|
| 读表到判卷 | 每题一个 `Exam`。`clones` 按有结局的克隆编号排序，`graded` 是同长的评估标志。`branches` 和 `branch_names` 按克隆、分支对齐。类别题最后一维与 `classes` 同序，数值题另带分支方差 `spreads`。非单位权重下没有整数计数 `records` |
| 判卷到训练 | `features` 每行一条观测，`rows` 给出对应的克隆下标。留出折号矩阵为重复次数 × 克隆数，内部从零编号。模型看不到整份试卷 |
| 训练到计分 | 留出预测与 `Exam.predictions` 同序，未评估克隆填 NaN。研究层把游走和命运表转成逐克隆预测，单题流程无须知道细胞图 |
| 对照到计分 | 按克隆、环境、类别排列计数，另传参与比较的环境下标对。返回共同克隆数及可选区间 |
| 计分到判卷 | 仅传入评估克隆和对齐后的预测。`Grade` 中的 `agreements` 和每份答卷的 `clues` 都与这批克隆一一对应。没有答卷也能估上限 |
| 判卷到展示 | `Result.clones` 含逐克隆结果，汇总文件省去这一项。字段及缺值见[结果文件](specs/interface.md#结果文件) |

## 哪里可以扩展

- 数据不进包。按[加一套数据](guides/dataset.md)在 `benches/` 编写脚本，只从顶层导入公开接口。新实验确实无法用现有字段表达时，先改对应规格和共用类型。
- 本地试验可[交表或交模型](guides/submit.md)。[接入已发表的方法](guides/method.md)用独立脚本。核心包不能反向导入 `benches/` 或 `methods/`。
- 添加提醒时，判卷决定条件，展示层登记归属和两种语言。两种显示共用同一份结果。

## 工程约束

Python 3.12 起。NumPy 计算数组，SciPy 解稀疏方程，scikit-learn 训练基线，h5py 读 h5ad。环境用 uv 和锁文件，构建用 hatchling。依赖声明见 [pyproject.toml](../pyproject.toml)。

同一环境同种子要可复算，换行序不能改分。输入问题报告位置和改法。测试用手算、模拟真值和改变留出克隆结局检查正确性与泄漏。性能目标为演示 60 秒、整套测试 90 秒，报告实际硬件和耗时。其他检查见[贡献指南](../CONTRIBUTING.md)。
