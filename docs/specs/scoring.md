# 上限和得分

## 负责什么

把每个克隆的分支结局和留出预测换成同一尺度的成绩。哪些克隆入选见[判卷](grading.md)，推导见[方法](../method.md)。

## 输入和输出

- 用 `g = 1…n` 给克隆编号。每个克隆有 `B_g ≥ 2` 个分支，结局共有 `K` 类。
- `p_gb` 是第 `g` 个克隆第 `b` 个分支的结局比例，长度为 `K`，和为 1。一个分支里有 3 个中性粒细胞和 1 个单核细胞，就是 `[0.75, 0.25]`。
- `ȳ_g` 是该克隆各分支 `p_gb` 的平均。每个克隆权重相同。
- `f_g` 是模型对第 `g` 个克隆给出的预测概率，训练时没有用过第 `g` 个克隆。

`split_shares(branches, f, spreads=None)` 返回得分、还没预测到、起点决定不了。类别题每个克隆一个 [分支数, 类别数] 数组，预测为 [克隆数, 类别数]。数值题每个克隆一维分支均值，可另给同形的分支方差，预测为每个克隆一个数。

起点上限假设克隆编号相同的细胞来自同一祖先。

### 类别题

分支内按权重抽记录。先给克隆等权，再给克隆内各分支等权。点号表示向量内积。C 等于两个不同克隆各取一条记录时同类的概率，第二项排除了自己和自己配对。

```text
一致率    A = mean_g [ (1 / (B_g(B_g−1))) · Σ_{b≠b'} p_gb · p_gb' ]
边际分布  π = mean_g ȳ_g
碰巧一致  C = Σ_k π_k²  −  Σ_g Σ_k (ȳ_gk − π_k)² / (n(n−1))
总变异    T = 1 − C

起点上限      ceiling   = (A − C) / T
预测损失      L         = mean_g [ 1 − 2·f_g·ȳ_g + f_g·f_g ]
得分          score     = 1 − L / T
还没预测到    missed    = ceiling − score
起点决定不了  undecided = 1 − ceiling
```

### 拆分起点决定不了的部分

在符合拆分条件的克隆上重算 A 和 T。`m_gbk` 为该分支属于 k 类的记录数，`m_gb` 为总记录数。

```text
分支内混合  within  = mean_g mean_b [ 1 − Σ_k m_gbk(m_gbk − 1) / (m_gb(m_gb − 1)) ] / T
分支间差异  between = (1 − A) / T − within
```

### 数值题

一个分支由两个数描述：`m_gb` 是分支内记录的加权平均，`v_gb` 是分支内的加权方差（除以总权重）。分支只有一条记录时 `v_gb = 0`。`f_g` 是模型给这个克隆预测的数。

```text
克隆平均      ȳ_g = mean_b m_gb
克隆内方差    D_g = mean_b v_gb + Σ_b (m_gb − ȳ_g)² / B_g
同一克隆差异    U_g = mean_b v_gb + Σ_b (m_gb − ȳ_g)² / (B_g − 1)
未修正变异  M   = mean_g D_g + mean_g ȳ_g² − (mean_g ȳ_g)²
总变异      T   = M + (M − mean_g D_g) / (n − 1)

起点上限      ceiling   = 1 − mean_g U_g / T
预测损失      L         = mean_g [ (f_g − ȳ_g)² + D_g ]
得分          score     = 1 − L / T
还没预测到    missed    = ceiling − score
起点决定不了  undecided = 1 − ceiling
```

拆分“起点决定不了”时，`m` 是分支里的记录条数，`within = mean_g mean_b [ v_gb · m / (m − 1) ] / T`，`between = undecided − within`，参与条件与类别题相同。

**典型误差。** 分数没有单位，所以数值题另外给出原单位下的典型误差，也就是误差平方平均后再开方。每次都猜平均值是 `√T`，每份答卷是 `√L`，看清整个起点是 `√(mean_g U_g)`。

### 逐类贡献

```text
A_k = mean_g [ (1 / (B_g(B_g−1))) · Σ_{b≠b'} p_gbk · p_gb'k ]
C_k = π_k²  −  Σ_g (ȳ_gk − π_k)² / (n(n−1))
T_k = π_k − C_k
L_k = mean_g [ ȳ_gk − 2·f_gk·ȳ_gk + f_gk² ]

这一类的上限  ceiling_k = (A_k − C_k) / T_k
这一类的得分  score_k   = 1 − L_k / T_k
占总变异份额  share_k   = T_k / T
```

### 环境对照

取两个环境 `e` 和 `f`，找出在两边都有结局的 `n_ef` 个克隆，`x_g` 和 `z_g` 是克隆 `g` 在两边的结局比例：

```text
实际一致  same   = mean_g x_g · z_g
碰巧一致  chance = [ (Σ_g x_g)·(Σ_g z_g) − Σ_g x_g·z_g ] / (n_ef(n_ef−1))
各自变异  U(x)   = [ ‖Σ_g x_g‖² − Σ_g ‖x_g‖² ] / (n_ef(n_ef−1))
          T_ef   = 1 − [ U(x) + U(z) ] / 2

两个环境之间的一致程度  r_ef = (same − chance) / T_ef
多对环境合起来          r    = Σ n_ef·(same − chance) / Σ n_ef·T_ef
```

### 数值等价式

一种结局极少时，一致率可能被浮点数舍入到 1。为保留小概率，代码直接数不同类别的有序对。记

$$
D(x)=2\sum_k x_k\sum_{j<k}x_j
=\left(\sum_k x_k\right)^2-\|x\|^2.
$$

对概率向量，$D(x)=1-\|x\|^2$。代回上面的公式，得到代码实际使用的等价写法。

$$
\begin{aligned}
1-A_g &= \frac{D(\sum_b p_{gb})-\sum_b D(p_{gb})}{B_g(B_g-1)},\\
T &= D(\pi)+\frac{D(\pi)-\frac1n\sum_g D(\bar y_g)}{n-1},\\
L &= \frac1n\sum_g\left[\|f_g-\bar y_g\|^2+D(\bar y_g)\right].
\end{aligned}
$$

对分支内的计数向量 $x=(m_{gb1},\ldots,m_{gbK})$，不同类别的记录必然是两条不同的记录，所以拆分式方括号里的量等于 $D(x)/(m_{gb}(m_{gb}-1))$。

### 逐克隆线索

类别题的线索分是该克隆分支一致率减去 `f_g · ȳ_g`。数值题的分支一致率是 `1 − U_g / T`，线索分是 `[(f_g − ȳ_g)² + D_g − U_g] / T`，两者按克隆平均分别得到上限和还没预测到的部分。

## 必须满足的规则

- **SCO-01** 各克隆分支数不等时按上述两层等权计分。四个克隆 AA、AA、BB、AB 都猜各半时，上限为 4/7，得分为 1/7。 `test_four_clone_example`、`test_hand_calculation`、`test_uneven_branches_and_relabeling`
- **SCO-02** 保留负值及越界估计，小概率类别不能因相减被当成不存在。 `test_negative_scores_and_estimates_are_kept`、`test_tiny_positive_weight_is_not_a_single_class`
- **SCO-03** 直接调用拒绝非有限值、负概率及概率和偏离 1 超过 1e-6 的行。算不出有限结果时抛出 `ValueError`。 `test_invalid_probabilities`、`test_probability_tolerance`、`test_nonfinite_numbers`、`test_extreme_public_formula`
- **SCO-04** 拆分只用全部成对克隆中每个分支至少两条记录的克隆。少于 50 个克隆、权重不全为 1 或没有变异时不拆分。 `test_split_uses_only_eligible_clones`、`test_parts_and_branch_warnings`
- **SCO-05** 分支内按不同记录对估计混合，两项之和等于拆分子集的起点决定不了，分支间差异可为负。 `test_within_and_between_simulations`、`test_numeric_repeated_records`
- **SCO-06** 0/1 数值题与两类题的分数、区间和拆分一致。每个分支一条记录且各克隆分支数相等时，上限等于 ICC(1)。 `test_same_binary_question`、`test_numeric_icc_and_unpaired_outcomes`
- **SCO-07** 平移和换单位不改变分数，典型误差随单位等比变化。 `test_numeric_scale_and_shift`、`test_numeric_hand_calculation`
- **SCO-08** 用评估克隆求 √M，低于 1e-46 时拒绝。训练和评估结局、逐行模型输出及提交预测的绝对值超过 10⁹√M 时拒绝。公开公式以分支均值和分支内方差恢复同一尺度，检查均值和预测。 `test_public_numeric_limits`、`test_numeric_scale_boundaries`、`test_numeric_scale_uses_graded_records`、`test_training_limit_checks_each_raw_record`、`test_prediction_limit_by_row`、`test_numeric_model_output_before_averaging`
- **SCO-09** 在拆分子集上重新核对数值范围。失稳时仅取消拆分并提示 `split_unstable`。 `test_numeric_split_rechecks_subset`、`test_numeric_split_reuses_validated_boundary`
- **SCO-10** 典型误差和分支检查把小于 10⁻⁹√M 的差异视为零。 `test_numeric_branch_resolution`、`test_numeric_error_resolution`
- **SCO-11** 单克隆占总变异的比例 `[(ȳ_g − mean_g ȳ_g)² + D_g] / (n M)` 超过四分之一时提醒。 `test_check_and_run_warnings`
- **SCO-12** 逐类 T 和 L 相加还原总量，按变异份额加权还原上限和得分。二分类两类的上限都等于总上限。 `test_class_scores_against_record_pairs`、`test_binary_class_intervals_and_rare_clones`
- **SCO-13** 评估克隆和全部成对克隆分别计数，出现某类的克隆不足 20 个时只列名字。数值题不拆类别。 `test_graded_and_all_pairs_class_scopes`、`test_numeric_controls_without_class_results`
- **SCO-14** 类别题的 `adjusted` 只合并至少 5 个共同评估克隆的环境对，跳过零变异对，不同克隆不足 20 个不算。它不改变主分数。 `test_agreement_against_record_pairs`、`test_environment_thresholds`、`test_shifted_environments_warn_without_changing_scores`
- **SCO-15** 条件对照用该题全部克隆。跨条件先合并重复，条件内合并至少 5 个共同克隆的重复对。少于 20 个克隆的格子只写数量。 `test_condition_pairs`
- **SCO-16** 环境对由原样本确定，抽中克隆时保留它在所有环境的记录，不按抽样量重选环境对。 `test_agreement_against_record_pairs`
- **SCO-17** 至少两个分支名各覆盖至少 20 个评估克隆才做 `shuffled`。分支名内独立打乱克隆对应关系，数值均值和方差一起移动。 `test_shuffled_ties_and_missing_branches`、`test_numeric_shuffle_moves_means_and_variances_together`
- **SCO-18** 打乱 200 次，给出上限均值、样本标准差和 `p = (1 + 不低于原值的次数) / 201`。 `test_shuffled_null_distribution`、`test_shuffled_ties_and_missing_branches`
- **SCO-19** 至少 80% 成对克隆共用同一套分支名才检查可交换性。按内容排序后在各克隆内独立重排标签，比较各标签平均结局两两平方距离之和。 `test_branch_order_threshold_and_alignment`、`test_permutations_are_independent_across_clones`、`test_branch_names_and_exact_ties`
- **SCO-20** 克隆内换标签 1,000 次，相对差不超过 1e-9 算平局。`p = (1 + 不低于原值的次数) / 1001`，低于 0.01 时提醒。 `test_branch_names_and_exact_ties`、`test_shifted_environments_warn_without_changing_scores`
- **SCO-21** 以克隆为单位有放回地抽取同样多个，保留预测，重算分母、上限、得分和同轮差值。答卷、各类和不同训练量共用抽样，拆分单独按合格克隆抽。 `test_paired_intervals_and_extra_forecast`、`test_sources_and_paired_walk_comparison`、`test_learning_curve`
- **SCO-22** 类别只剩一类、数值总变异不超过原值 1e-12 倍的轮次丢弃。 `test_single_class_resamples_are_discarded`、`test_tiny_resampled_variation`
- **SCO-23** 点估计用原样本，2,000 轮中有效值的 2.5% 和 97.5% 分位数为 95% 区间，样本标准差为标准误。 `test_paired_intervals_and_extra_forecast`、`test_known_ceiling_and_coverage`、`test_numeric_signal_and_coverage`
- **SCO-24** 类别和数值模拟各用 300 个克隆、每个克隆 2 至 5 支、100 个种子。上限均值距真值不超过 0.02，95% 区间的覆盖率在 88% 至 99% 之间。 `test_known_ceiling_and_coverage`、`test_numeric_signal_and_coverage`
- **SCO-25** 数值模拟的起点方差为 2、分支方差为 1，只知道一半起点时得分均值距 1/3 不超过 0.02。 `test_numeric_signal_and_coverage`
- **SCO-26** 起点无影响或打乱第二支后，上限接近零，偏差小于 0.02。 `test_no_signal_and_leaked_answers`、`test_shuffling_breaks_pairing`
- **SCO-27** 环境间存在固定偏移时，校正后的上限均值距真值小于 0.02。 `test_known_environment_bias`
- **SCO-28** 无共同起点信号的模拟重复 200 次，打乱对照得到 p < 0.05 的比例为 2% 到 9%。 `test_shuffled_null_distribution`

## 关键参数和来源

抽样次数、覆盖门槛和数值容差为项目设定。读表先缩放再估计变化幅度，计分先中心化再除以最大绝对偏差，最后换回原单位。参见[数值边界](../decisions/precision.md)。

[四克隆例子](../overview.md)用不同预测说明怎么读分。结果文件中的 1 对应成绩单的 100 分。

## 已知局限

区间只反映换一批克隆的波动，未计入重新训练的变化。相关克隆和稀少类别可能使区间过窄。非线性变换会改变数值题的含义。
