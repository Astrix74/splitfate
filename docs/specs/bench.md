# 一道题的两张表

## 负责什么

`load_bench` 从配置得到 `Bench`，整理出克隆、分支、结局和观测。谱系表转换后走同一条[判卷流程](grading.md)。

## 输入和输出

```toml
name = "小鼠血细胞的命运"
question = "只看第 2 天的细胞，能猜出它最后变成哪种血细胞吗？"
shared = "同一次实验、同一个实验室、分开前相同的培养条件"
observations = "day2.csv"
outcomes = "fates.csv"
source = "Weinreb 等，Science 2020"
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `name`、`question` | 是 | 名称，以及用一句话写出的预测问题 |
| `shared` | 是 | 分支之间共享的条件，也就是起点上限成立的前提 |
| `outcomes` | 是 | 结局表，相当于标准答案 |
| `observations` | 否 | 观测表，相当于考题。没有时只能算起点上限，以及给外部预测表打分 |
| `source`、`license` | 否 | 数据来源和许可证，显示在报告里 |
| `unit` | 否 | 数值结局的单位，例如“log1p(counts per 10,000)”，显示在典型误差后面。类别题填写时报错 |
| `seed`、`folds`、`repeats` | 否 | 固定的分组方式，默认 0、5、5，后两项不超过 1,000 |

### 结局表

已按克隆汇总的实验也能出题。例如只测条码数量、没有单细胞表达时，同一克隆在一个分支中有 12 条同类记录，可以合写一行，填 `weight=12`。省略观测表即可估计上限。

CSV，每行是一次结局记录。`outcome` 和 `value` 必须恰好有一列，前者是类别题，后者是数值题。同一分支可以有多行，类别题按 `weight` 累加后换算成比例，数值题按 `weight` 求平均和方差。

| 列 | 必填 | 说明 |
|---|---|---|
| `clone` | 是 | 克隆编号，按字符串处理 |
| `branch` | 是 | 分支编号，只需在克隆内唯一 |
| `outcome` | 类别题 | 结局类别 |
| `value` | 数值题 | 有限数值，绝对值不超过 1e100 |
| `weight` | 否 | 1e-100 到 1e100 之间的正数，默认 1，同一分支内最大与最小的比值不超过 1e12。是否能拆分见[计分](scoring.md) |

### 观测表与答卷

观测表每行一个 `clone` 及若干数值特征。预测表用 `clone` 标识评估克隆，或用 `cell,repeat` 标识[逐折导出](interface.md)的测试细胞和轮次。类别题每类一列概率，数值题一列 `value`。也可[直接交模型](models.md)。

## 必须满足的规则

- **BEN-01** 缺必填项、未知配置或参数非法时抛出 `InputError`，配置里的文本不执行。直接建题也要检查。 `test_missing_setting`、`test_invalid_setting`、`test_config_is_data`、`test_direct_bench_validation`
- **BEN-02** 文件只用配置目录内相对路径。允许子目录，拒绝绝对路径、向上越界和通过链接越界。 `test_path_boundary`、`test_local_subdirectory_and_external_config_link`
- **BEN-03** 缺文件、无法解码、空表、缺列、空编号或结局、非有限特征报错，内存表检查列长。 `test_outcome_errors`、`test_missing_or_unreadable_file`、`test_observation_errors`、`test_memory_errors`
- **BEN-04** 缺保留列时对大小写、空格、增删一字母或相邻颠倒给纠错提示。观测特征只查前两种，其他附加列可用。 `test_reserved_typos`、`test_reserved_feature_names`、`test_ignore_replaced_letter`
- **BEN-05** 结局列二选一，已有一列不检查另一列的近似名。类别题不接受单位。 `test_numeric_headers_and_units`、`test_features_and_classes_can_look_like_reserved_names`
- **BEN-06** 观测和结局不能同源。观测含 `outcome`、`branch`、`weight`、`time` 或数值题含 `value` 时拒绝。 `test_answer_columns_in_observations`、`test_same_data_as_observations`
- **BEN-07** 按分支内权重汇总，权重不改变克隆间或分支间权重，颠倒行序不改比例。 `test_weighted_proportions`、`test_numeric_weights_and_alignment`、`test_stable_weight_sum`
- **BEN-08** 权重超出表中范围或单支权重比超限时报错，比例边界允许 1e-9 相对误差。 `test_weight_magnitude`、`test_extreme_weights`、`test_weight_limit_applies_only_within_a_branch`
- **BEN-09** 使用整表排序后的类别，缺席类占零。超过十类且全是数字时提示检查题型。 `test_weights_and_order`、`test_check_and_run_warnings`
- **BEN-11** 按克隆核对唯一预测。列与类别对齐，概率有限、非负，和偏离 1 不超过 1e-6，不改写输入。模型输出同样检查。 `test_prediction_errors`、`test_probability_tolerance`、`test_model_and_table_probability_bounds`
- **BEN-12** 数值结局和预测须有限且绝对值不超过 1e100，数值预测表拒绝额外列。变化幅度另按[计分](scoring.md)核对。 `test_invalid_values`、`test_numeric_headers_and_units`
- **BEN-13** 缺评估克隆报总数及前五个编号，多余克隆忽略并计数。 `test_missing_clones_preview`、`test_counts_and_alignment`
- **BEN-14** 成对克隆或评估克隆不足两个、评估结局无变异时拒绝。 `test_outcome_errors`、`test_observation_errors`、`test_variation_only_in_graded_clones`、`test_numeric_constant`
- **BEN-15** 留出后无克隆可训时 `check` 就要报错。 `test_check_empty_training_fold`
- **BEN-16** 输入错误提供中英文原因和改法，尽可能给文件、列及原始行号。命令行只显示所选语言，返回 2。 `test_bad_row`、`test_english_input_errors`、`test_cli_error`
- **BEN-17** 读表头时，结局、观测、预测表一律拒绝 `time` 列，提示每天各出一道题，避免混合不同天的记录。疑似拼错的 `time` 也提示拆题。 `test_outcome_time`、`test_observation_time`、`test_prediction_time`、`test_time_before_missing_clone`
- **BEN-18** 逐细胞预测表每轮恰好覆盖全部评估细胞。缺行、重复、多余细胞或轮次、违反 BEN-11 或 BEN-12 的值均报数量和至多五个编号。按模型行序先在克隆内平均，再平均各轮。逐克隆表仍按 BEN-13 处理。 `test_cell_prediction_errors`、`test_model_routes`、`test_study_factories`
- **BEN-19** 数值范围越界属于可区分的输入错误，只有可选的分批对照可以在越界时仅报告数量。 `test_batch_scale`

## 关键参数和来源

列名按表中拼写。`seed` 非负，`folds` 至少 2、`repeats` 至少 1，默认值及上限为项目设定。克隆编号作为文本保留前导零。

## 已知局限

换名的答案列和提交者曾见过的结局无法识别。类别名单属于题面，无法评估发现新类别的能力。
