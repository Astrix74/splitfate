# 命令、Python 和结果文件

## 负责什么

统一进入数据检查、判卷、演示和输出。文件含义见[谱系研究](study.md)与[通用表](bench.md)，排版见[成绩单](report.md)。

## 输入和输出

### 命令行

在源码根目录完成 `uv sync --locked` 后用 `uv run splitfate`。`python -m splitfate` 使用同一入口。`--lang zh|en` 默认中文。

| 子命令 | 输入 | 结果 |
|---|---|---|
| init | CSV 或 h5ad，列名和日期选项见[指南](../guides/data.md) | 研究配置 |
| export | 研究配置、`--out 目录` | 标准格式 |
| check | 两种配置之一 | 体检、克隆数和提醒 |
| split | 一道题、`--out 文件`，可加 `--folds 目录` | `clone,graded,repeat,fold` 和可选的逐折数组 |
| run | 配置，可加 `--question 键`、`--model NAME=FILE.py:OBJECT`、`--predictions 名=文件`、`--fates 名=文件`、`--shared-scale`、`--no-walk`、`--no-learning-curve` | 成绩单，用 `--out 目录` 指定保存位置 |
| demo | 无需指定数据 | [模拟数据](demos.md)和成绩单 |
| figure | `RESULT.json --out 目录`，研究可加 `--question KEY` | 每道预测题的[论文插图](report.md)，各存 PDF 和 300 dpi PNG |

`run`、`demo` 共用 `--view terminal|web|both`，默认 `terminal`。

### Python

```python
from splitfate import load_bench, load_study, run, run_study, save, show

study = load_study("benches/quickstart/study.toml")
result = run_study(study)
show(result)  # 在终端打印总表和每道题的成绩单
save(result, "out/clones")  # 写出 study.json 和逐克隆表

fate = result.questions[0].result
fate.ceiling  # 起点上限：estimate、low、high、se
fate.entries["logistic"].score  # 得分
fate.entries["logistic"].missed  # 还没预测到
fate.by_class  # 每种类型各自的上限和得分

result = run(load_bench("benches/quickstart/bench.toml"))
result.ceiling  # 本题的起点上限
result.clones[0].clone  # 第一条 CloneResult 的克隆编号
```

`inspect_study(study)` 只体检，返回一组 `Check`。例如从中选择 `code == "collisions"` 的项，读取 `values` 里的跨批次同名率和假姐妹占比。它不放行异常，也不改变研究。

`run_study(study, questions=None, models=None, predictions=None, fates=None, walk=True, learning_curve=True, progress=None, *, shared_scale=False)` 中，questions 是题目键的序列，progress 接收当前序号、总题数和名称。`shared_scale=True` 等同命令行的 `--shared-scale`，多交一份[共用尺度的线性模型](models.md#内置方法)。`run` 接受 Bench、模型工厂映射、预测表映射，以及学习曲线和共用尺度的开关。表可用路径或列名到数组的映射。`split_shares` 的数组约定见[计分](scoring.md)。

`summarize(result)` 只取内存中的汇总。`show(result, lang="zh")` 打印成绩，`save(result, folder, html=False, lang="zh")` 写文件。传 `html=True` 同时保存网页。

### 结果文件

`result.json` 的顶层字段：

| 字段 | 内容 |
|---|---|
| `schema_version` | 整数，当前为 3 |
| `software` | splitfate、Python、NumPy、SciPy、scikit-learn 的版本 |
| `bench` | 名称、问题、`shared`、来源、许可证和单位 |
| `settings` | 全部参数与种子，不写运行时间，保证重复运行内容相同 |
| `inputs` | 每个输入文件的名称、SHA-256 和行数，不写完整路径 |
| 以下字段均在顶层 | `classes`、`counts`、`ceiling`、`undecided`、`undecided_parts`、`all_pairs_ceiling`、`by_class`、`all_pairs_by_class`、`rare_classes`、`adjusted`、`shuffled`、`typical_errors`、`entries`、`warnings` |

`entries` 中每份答卷含 `source`（`builtin`、`model`、`predictions`、`walk` 或 `fates`）、`score`、`missed`、`versus_baseline`、`versus_walk`、`accuracy`、`typical_error`、`learning_curve`、`conclusion`。带误差范围的数值一律为 `{estimate, low, high, se}`，`se` 是标准误，供[判词](grading.md)使用。`accuracy` 是预测最可能类别的命中率，概率并列取第一类，按克隆平均实际比例。只作直观参考，数值题为 `null`。

数值题的 `classes` 是空列表，程序和读者都以此区分两种题。它的 `typical_errors` 含 `mean_guess`（每次都猜平均值）和 `full_start`（看清整个起点），答卷的 `typical_error` 是自己的典型误差，都用原单位。类别题的这两项为 `null`。

`undecided_parts` 含 `clones`（参与拆分的克隆数）、`within` 和 `between`，不做拆分时为 `null`。`learning_curve` 含各档的训练克隆数和得分，以及从 75% 到 100% 的涨幅 `gain`，没有学习曲线时为 `null`。

`settings` 记录 `seed`、`folds`、`repeats`、`draws`、`permutations`、`shuffles`、`learning_curve`、`fractions` 和 `learning_repeats`。研究另记录是否启用游走和坐标来源。`counts` 分列评估、训练、成对、单分支、缺观测的成对克隆，以及忽略的观测和预测克隆数。

| 结果代码 | 含义 |
|---|---|
| `above_ceiling`、`no_evidence`、`room_to_improve`、`near_ceiling` | 按[结论优先级](grading.md)依次表示异常超上限、无明确证据、仍有差距、接近上限或样本不足 |
| `few_clones`、`rare_outcomes`、`dominant_clone`、`numeric_classes` | 克隆数少、稀有结局、单克隆影响大、类别可能是数值 |
| `weighted`、`few_replicates`、`split_unstable` | 权重、克隆数或数值范围使拆分不可用 |
| `branch_order_unchecked`、`branch_order_suspect` | 未查分支条件、分支条件可能不同 |
| `coordinate_leakage`、`walk_unavailable` | 特征可能泄漏、游走缺终点 |

`clones.csv` 每个评估克隆一行。表头为 `clone,branches,agreement,forecasts,clues`。三个映射列用 JSON 保存分支和答卷名，数组按 `classes` 排列。数值题用单元素列表保存均值和预测。[一致率和线索](scoring.md#逐克隆线索)用于复查。

**谱系研究的结果。** `study.json` 是整项研究的汇总，字段为 `schema_version`、`software`、`study`、`settings`、`inputs`、`checks`、`accepted` 和 `questions`。`questions` 的每一项含 `key`、`name`，以及：

| 字段 | 内容 |
|---|---|
| `result` | 与 `result.json` 相同的计分字段，省去版本、软件、题面、参数和输入指纹。比较条件的题为 `null` |
| `strata` | [判卷](grading.md)的分层，每项含列名、取值、克隆数、上限和各答卷的得分 |
| `variants` | 三种筛法，每项含筛法、克隆数和上限 |
| `conditions` | [计分](scoring.md)的条件对照表，每项含两个条件、克隆数和一致程度。其他题为空 |

每道预测题另写一份 `clones-<key>.csv`，格式与 `clones.csv` 相同。比较条件的题没有逐克隆预测，不写这个文件。

`figure` 读取版本 3 的研究汇总或单题结果。研究输出 `scores-<key>` 和 `outcomes-<key>`，单题输出 `scores` 和 `outcomes`。每张图各用 `.pdf`、`.png` 两个扩展名。同目录缺少对应的逐克隆表时仍输出成绩图。

## 必须满足的规则

- **API-01** 按配置里的 `cells` 识别研究，检查不训练，判卷先体检再按配置顺序算所选题。 `test_study_commands`、`test_study_split`
- **API-02** `--question` 可重复。导出折号或带外部表时必须唯一确定一道题。 `test_question_errors`、`test_study_submissions`
- **API-03** 分组文件保留重复轮次、折号、评估标志，外部按同折交表能复现得分。 `test_split_flags`、`test_external_submission`
- **API-04** `terminal` 在终端显示完整成绩。`web` 在终端只显示进度、体检停止或提醒、网页路径。`both` 同时输出完整成绩和网页。 `test_view_modes`、`test_web_checks`、`test_demo_web`
- **API-05** `web`、`both` 必须给 `--out`，成功后写 `report.html`。标准输出为交互终端时用系统浏览器打开，否则只打印路径，不启动浏览器。 `test_view_modes`、`test_view_requires_output`、`test_browser_unavailable`
- **API-06** 仅用终端时保留旧网页并提醒未更新。 `test_stale_report`
- **API-07** 帮助、提示和错误使用所选语言。 `test_help_language`、`test_english_input_errors`
- **API-08** 标准错误是终端才在一行显示进度和用时，完成、出错或中断均清除。Ctrl+C 提示成绩不完整并返回 130。 `test_progress`、`test_progress_cleared_on_error`、`test_cancel`
- **API-09** 命令行体检停止时不写成绩。Python 返回空题目序列，显式保存时只留研究汇总。 `test_stop_before_writing`、`test_stopped_study`
- **API-10** 同种子、同输入、同环境重复保存结果一致。汇总不含逐克隆明细，逐克隆表按题输出。 `test_default_files_and_additional_entry`、`test_save`、`test_study_files`
- **API-11** 条件题无逐克隆表，多道题保存为同一份网页。 `test_only_conditions`、`test_six_questions_one_report`
- **API-20** 只从命令行加载可重复的 `--model`，同目录导入以文件目录为准。无参工厂按 `models=` 参加单题或多道预测题，重名和实例复用见 MOD-16、MOD-04。加载错误提示答卷名和改法，训练与预测异常保留回溯。 `test_model_routes`、`test_study_factories`、`test_model_input_errors`、`test_model_traceback`、`test_sibling_imports`
- **API-21** `--folds` 只写空目录或新目录。按分组表从零编号，每次实际预测写 `repeat-R-fold-F/train.npz`（cell、clone、X、Y、weight，类别题另有 classes）和 `test.npz`（仅 cell、clone、X）。数组与模型实收逐位同序，固定题面类别和克隆后，改变留出结局不影响该折。研究用细胞编号，通用表用从 1 开始的观测数据行号。 `test_model_routes`、`test_fold_holdout`、`test_fold_destination`、`test_study_factories`
- **API-22** `figure` 不重新判卷，默认画全部预测题，按键只能选预测题。忽略额外字段，版本不符、缺少绘图字段或明细损坏时指出文件并报错。缺表时提示文件名。 `test_figure_study`、`test_figure_files`、`test_bad_figure_input`
- **API-23** 只有画图才需要 `figures` 附加项。缺少 matplotlib 时按所选语言说明从 GitHub 安装的命令。 `test_without_matplotlib`、`test_help_language`
- **API-24** `inspect_study(study)` 单独返回体检记录，含未舍入的数值，不训练或打分。 `test_inspect_study`
- **API-25** `run` 不接受内部来源或游走参照。外部答卷不能覆盖内置方法或改写来源。 `test_public_sources`、`test_sources_and_paired_walk_comparison`
- **API-26** 研究结果的 settings 保存 coordinates。各预测题保留问题、共享条件、分支列和单位。旧版缺少时不推测单位。 `test_study_files`、`test_study_metadata`、`test_study_unit`
- **API-27** `paired_scores(reference, baseline, candidate, methods)` 比较两份类别题结果。检查克隆、各孔分布和类别后按编号配对，用参考结果的种子计算各方法减基准的分差与区间。 `test_paired`、`test_missing_training_class`
- **API-28** `summarize(result)` 在内存返回与 `save` 的 JSON 汇总相同的字典，不落盘或生成逐克隆明细。 `test_summary_in_memory`、`test_summary`

## 关键参数和来源

结果格式版本 3。默认运行游走和学习曲线，适用范围见[模型](models.md)。演示关闭学习曲线。

## 已知局限

导出文件和逐克隆表可能包含敏感标识。
