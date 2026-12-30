# 训练、留出与命运表

## 负责什么

从早期观测或逐细胞概率得到每个评估克隆的留出预测。样本资格与比较见[判卷](grading.md)，损失与误差范围见[计分](scoring.md)。

## 输入和输出

| 赛道 | 可以使用 | 不能使用 | 有哪些答卷 |
|---|---|---|---|
| **只学早期细胞** | 训练克隆的早期特征和命运 | 晚期细胞的类型和特征 | `logistic`、`ridge`、`forest`、以模型方式提交的答卷 |
| **看得到晚期细胞** | 上一行的全部，加上**没有条码**的晚期细胞的特征和类型 | 带条码的晚期细胞 | 随机游走，以及以 `--fates` 提交的方法 |

自定义模型由无参工厂创建。`fit(X, Y, weight)` 的 X 为观测 × 特征，weight 每行一个权重。类别 Y 为观测 × 类别的比例，数值 Y 为一维克隆均值。按位置调用 `fit`，忽略返回值。`predict(X)` 返回对应行数与标签形状的数组。

逐细胞命运表为 CSV，`cell` 后每类一列。`--fates 名字=文件` 同时产生直接答卷和后缀 `_fit` 的校准答卷。逐克隆表见[通用表](bench.md)。

### 内置方法

| 名称 | 规格 |
|---|---|
| `logistic` | 标准化加 L2 逻辑回归，`alpha` 为 `C` 的倒数，`C` 从 `0.001, 0.01, 0.1, 1` 中选，在训练折内部按克隆做 3 折、以预测损失最小为准，相同时取较小的 `C` |
| `ridge` | 标准化加 L2 线性回归，正则强度从 `1000, 100, 10, 1` 中选，与 `logistic` 的四档相同，选法也相同，相同时取较强的一档 |
| `forest` | 400 棵树的随机森林，`min_samples_leaf=10`，`random_state=0`，类别题用分类树，数值题用回归树 |

加 `--shared-scale` 时另交一份 `logistic_shared`，数值题为 `ridge_shared`。它与同题的线性模型只有缩放不同：每列减去训练均值，再除以同一个数，即各列方差平均值的平方根。各列原有的大小差别因此保留。主成分等单位相同的坐标适合这样做，各列单位不同时不适合。它比逐列标准化高多少随数据和坐标而变，[事后比较](../research/sister-network.md#只换缩放的事后比较)中为 0.3 至 2.5 分。

### 游走图

每个细胞连到特征空间里最近的 30 个细胞，任一方选中就算相连。边的权重是 `exp(−d² / (σ_i σ_j))`，`σ_i` 是细胞 `i` 到第 30 个近邻的距离。距离为 0 的重复细胞权重为 1。几个位置与第 30 名一样远时，按坐标的次序取舍。最后入选的位置上若有多个坐标完全相同的细胞，剩下的名额由它们平分，每个细胞被选中的机会就是名额除以细胞数。边的权重乘以至少一方选中对方的机会 `p + q − pq`，等于随机打破平局、反复多次取平均的结果。这样给类型改名或打乱行序都不会改变结果。

每步按边权比例选邻居，遇终点即停。另有 1e-6 的机会直接按终点类型比例结束。稀疏方程求每个早期细胞在各类终点停止的概率。

## 必须满足的规则

- **MOD-01** 有观测时类别题自动加入 `logistic` 和 `forest`，数值题加入 `ridge` 和 `forest`。无观测不训练。 `test_default_files_and_additional_entry`、`test_numeric_model_table_and_curve`、`test_no_observations_or_no_training_clones`
- **MOD-02** 按克隆名排序后用种子打乱，均衡分折。先按克隆和特征排序观测，行序不改变预测。 `test_folds_follow_names`、`test_reproducibility_and_holdout`
- **MOD-03** 留出整个克隆，预测先平均同一克隆各行，再平均各轮。独立按相同折号交表与交模型得分相同。 `test_training_and_prediction_rows`、`test_manual_submission`、`test_numeric_model_table_and_curve`
- **MOD-04** 每折新建模型，跨折或跨题复用实例报错。 `test_reused_model_instances`、`test_rotating_slotted_models`、`test_reused_model_between_questions`
- **MOD-05** 单改留出克隆的结局不改变该克隆预测。 `test_reproducibility_and_holdout`、`test_regression_holdout_and_noise`
- **MOD-06** 标准化和选参仅用训练折，内层同分时选较强正则。 `test_scaling_stays_inside_each_fold`、`test_two_clones_tie`、`test_ridge_two_clone_tie`
- **MOD-07** 同一克隆训练观测均分单位权重。分类器按类别展开观测再乘该类比例，森林预测固定单线程。 `test_training_and_prediction_rows`、`test_forest_proportions_and_prediction_order`
- **MOD-08** 训练缺席类概率为零，只有一类就恒猜这一类。 `test_single_class_and_missing_column`
- **MOD-09** 模型返回行数、维度或概率不合规时指明答卷，能定位时给出预测行。 `test_invalid_predictions`、`test_invalid_numeric_predictions`、`test_prediction_error_identifies_entry_and_row`
- **MOD-10** 学习曲线只按整个克隆抽训练样本，向下取整且至少一个克隆。评估克隆不变，先平均重复预测再计分。 `test_learning_curve_samples_whole_clones`、`test_learning_curve`
- **MOD-11** 游走图只含全部起点日细胞和无条码结局日细胞。后者中命中题面类别名单的作终点。保持名单不变时，改带条码晚期特征或调换标签不影响预测。 `test_walk_excludes_tagged_late_cells_and_held_answers`、`test_class_list_and_days`
- **MOD-12** 有早期特征的类别预测题默认参加 `walk`，无可用终点时跳过并提示 `walk_unavailable`。 `test_no_terminal_types`、`test_strata_keep_held_predictions`
- **MOD-13** 游走按上述图求吸收概率，重复坐标和边界平局不受行序影响，断开的点也有预测。近邻截断处的距离差接近内积舍入误差时按坐标差复核。 `test_close_neighbors`、`test_three_cells`、`test_tied_edges_against_random_draws`、`test_order_and_ties`、`test_duplicate_and_disconnected_cells`
- **MOD-14** 逐细胞表仅用于类别预测题，按编号和类别对齐，覆盖训练与评估克隆全部早期细胞。缺行或不满足[概率要求](bench.md)时报错。 `test_read_fates`、`test_fate_errors`、`test_fates_require_prediction_question`
- **MOD-15** 直接答卷取同一克隆平均。校准用逐细胞概率加 1e-6 后取对数，按逻辑回归相同分组留出训练，游走也交两份。 `test_fate_tables_and_inputs`、`test_held_out_clone`
- **MOD-16** 与内置名、自动生成的 `_fit` 名或其他答卷重名时，读表前拒绝。 `test_name_conflicts`、`test_duplicate_names`
- **MOD-17** 独立方法脚本只读标准格式，先剔除带条码晚期细胞。限量抽样保留全部带条码早期细胞。 `test_isolation_and_submission`、`test_sample_keeps_all_required_cells`、`test_unsupported_input_format`
- **MOD-18** 纯噪声观测的分类模拟中，内置答卷得分不超过 0.03。 `test_noise`
- **MOD-19** 更换类别名并同步预测列后，上限误差不超过 1e-12，逻辑回归得分误差不超过 1e-3。 `test_order_labels_and_holdout`、`test_logistic_renamed_classes`
- **MOD-20** 独立脚本和比较用的游走按同一抽样种子抽无条码细胞，默认取研究的 `seed`。`--sample-seed` 只改变抽样，分折和克隆重抽仍用研究的种子。 `test_sample_seed`、`test_same_sample_for_walk_and_methods`
- **MOD-21** 方法看不到条码标记。没有答案时返回整行 NaN，例如 CoSpar 到允许终点的总权重为零。写表时跳过没有答案的无条码早期细胞，在标准错误中报告数量。任何带条码早期细胞缺答都停止。部分 NaN、无穷值和不合规概率仍报错。 `test_missing_answer`、`test_reject_bad_probabilities`
- **MOD-22** 内外层训练折分别识别常数特征，按训练常量居中、尺度取 1，避免加权方差舍入成负数。没有常数列时标准化结果逐位不变。 `test_constant_features`、`test_scaling_without_constants`
- **MOD-23** 两套培养实验都用种子 0、1、2、3、4 各抽 9,000 个细胞。逐次保存输入指纹、全部答卷和区间，按克隆配对比较校准后与逻辑回归、校准后与校准游走、直接使用与原始游走。首页沿用种子 0。五次共用克隆和分折，不合并、不平均。 `test_sampling_report`、`test_sampling_record`
- **MOD-24** [网络研究](../research/network.md)用公开模型接口交卷。按连续行的权重恢复克隆，内层三折分别标准化，按克隆平均概率的平方误差选参数。比例标签只展开正权重行，训练缺席类补零。 `test_inner_clones`、`test_clone_loss`、`test_network_scaling`、`test_expansion`、`test_missing_classes`
- **MOD-25** 网络按固定种子交五份答卷和一份平均概率答卷。改变留出克隆的结局不改变它的预测。汇总逐折入选次数、得分和相对逻辑回归、森林、校准游走的配对分差。 `test_network_holdout`、`test_network_report`、`test_network_record`
- **MOD-26** 共用尺度默认不启用，启用后其他答卷的预测和得分不变。均值和方差按克隆等权，内外层训练折分别计算，留出克隆不参与。全部列为常数时尺度取 1。选参、分组和平局规则与 `logistic`、`ridge` 相同。`logistic_shared`、`ridge_shared` 是保留名称，不能用作提交的答卷名。没有早期观测时不训练。 `test_shared_scale_default`、`test_shared_scale_fit`、`test_shared_scale_holdout`、`test_shared_scale_names`

## 关键参数和来源

分折默认值见[配置](bench.md)。学习曲线默认开启，训练量为 25%、50%、75%、100%，各跑 3 次。树数、正则候选、近邻数与跳转率为项目设定。已发表方法的版本和参数见[脚本索引](../../methods/README.md)。

## 已知局限

程序无法检查外部表的训练过程，也无法防止自定义模型借全局变量或文件记住答案。两条赛道的可用信息不同，见[决策](../decisions/tracks.md)。
