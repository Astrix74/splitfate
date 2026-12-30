# 选择样本并比较答卷

## 负责什么

按题选择参与者，调用[模型](models.md)和[计分](scoring.md)，给出比较、结论和复查线索。

## 输入和输出

输入为一份 Bench 及可选答卷，或一项通过[体检](checks.md)的研究。输出 `Result` 或 `StudyResult`，字段见[接口](interface.md)。条件对照题不训练。

## 必须满足的规则

- **GRA-01** 有至少两个分支的克隆都是成对克隆，另报它们的上限。有观测表时只评估其中有观测者，否则评估全部成对克隆。 `test_counts_and_alignment`、`test_no_observations`
- **GRA-02** 有观测且有结局的克隆都可训练，单分支克隆只训练。只有观测的克隆忽略，分别计数。 `test_training_and_prediction_rows`、`test_counts_and_alignment`
- **GRA-03** 多交答卷不会改变上限、评估克隆及已有成绩。 `test_default_files_and_additional_entry`
- **GRA-04** 少于 50 个评估克隆时提醒。检查时分别列出缺观测的成对克隆和缺结局的观测克隆中按编号排序的前五个。 `test_few_clones_threshold`、`test_check_shows_unmatched_clone_ids`
- **GRA-05** 按评估克隆总体比例找最常见类，计算含其他结局的克隆数，并列取最小计数。少于 20 或少于 50 且不到五分之一时提醒区间可能过窄。 `test_rare_outcomes`、`test_rare_outcomes_use_only_scored_clones`、`test_tied_majorities_renaming`
- **GRA-06** 类别基准为逻辑回归，数值基准为岭回归，无观测时取第一份预测表。另与校准游走比较，缺该答卷时 `versus_walk` 为空。 `test_no_observations`、`test_sources_and_paired_walk_comparison`、`test_numeric_model_table_and_curve`
- **GRA-07** 学习曲线比较全部训练克隆和四分之三训练克隆的配对分差。区间下端严格大于零才报告仍在提高，否则说未测出涨幅。 `test_learning_curve`、`test_conclusion_and_gain_use_different_rules`
- **GRA-08** 优先检查“还没预测到”低于零且超过三个标准误，成立时提示查观测日期、答案泄漏和分支条件。 `test_conclusion_priority`、`test_leak_and_false_alarms`
- **GRA-09** 上一条不成立且上限区间下端不大于零时，说明尚无起点决定结局的证据。 `test_conclusion_priority`
- **GRA-10** 其余情况中，差距区间整体高于零则提示仍有信息未预测到，否则说明已接近上限或样本不足。 `test_conclusion_priority`
- **GRA-11** 按[逐克隆线索](scoring.md#逐克隆线索)由高到低取每份答卷前十个克隆，同分按编号。 `test_clues_are_ranked_per_entry`、`test_numeric_files_and_clone_identities`
- **GRA-12** 分层复用留出预测，用各层自己的总变异重算上限和得分，无答卷时只算上限。少于 20 个评估克隆只列数目。 `test_strata_keep_held_predictions`、`test_numeric_stratum_and_minimum`
- **GRA-13** 指定列按克隆全部细胞非空值多数归层，平票按名称取首项。`start_cells` 按早期细胞 1、2、至少 3 个分层。 `test_strata_keep_held_predictions`、`test_row_order_and_missing_outcomes`
- **GRA-14** 对全部成对克隆分别筛每个分支至少 2 或 5 个细胞，先删分支再留成对克隆。配置批次时另拆开不同批同名克隆。少于 20 个成对克隆只报克隆数，不改主成绩。 `test_variants_use_all_pairs`、`test_numeric_stratum_and_minimum`
- **GRA-15** 两支独立随机的 200 次模拟中，用克隆内结局比例交表每次都触发超上限提醒，固定猜各半误报不超过两次。 `test_leak_and_false_alarms`
- **GRA-16** 一次研究只校验整批题目一次。放行后逐题组装，模型和逐细胞方法复用同一份对齐后的试卷。 `test_prepare_once`
- **GRA-17** 数值分层及筛选对照按自身变化幅度复核数值范围。失稳时只报克隆数，不向主成绩写入非有限值。 `test_subset_scale`、`test_batch_scale`
- **GRA-18** 同批类别预测换参照时使用原评估克隆的全部类别，含仅在训练克隆中出现的类型。克隆或分支结局不同则拒绝比较。 `test_missing_training_class`、`test_paired`

## 关键参数和来源

判词比较零时绝对值不超过 1e-9 算零。三个标准误用于减少多份答卷下的误报。少见结局门槛见[模拟依据](../method.md#怎样给出误差范围)。

## 已知局限

每层和每种筛法的零分参照都可能变化。层间分数不能直接相减，线索也不能证明因果。
