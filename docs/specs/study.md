# 从谱系研究出题

## 负责什么

一项研究可以用同一张细胞表出多道题。`load_study` 读成 `Study`，`make_bench` 把预测题转成[两张通用表](bench.md)。条件对照交给[计分](scoring.md#环境对照)。

## 输入和输出

```toml
name = "小鼠血细胞，培养皿"
same_start = "带有同一条码的细胞来自同一个祖先，合起来算一个起点。"
cells = "data/cells.csv.gz"
features = "data/features.npz"
coordinates = "unbarcoded"
library = "library"
batch = "population"
source = "Weinreb 等，Science 2020"

[[questions]]
key = "fate"
name = "成熟类型，第 4 和第 6 天"
question = "只看第 2 天的基因表达，能预测后代会变成哪种血细胞吗？"
shared = "两个孔里的细胞来自同一次实验，分孔前在一起培养。"
start_days = [2]
fate_days = [4, 6]
branch = "well"
drop = ["Undifferentiated"]
strata = ["population", "start_cells"]
```

| 研究的字段 | 必填 | 说明 |
|---|---|---|
| `name`、`same_start` | 是 | 名称，以及为什么这些细胞算同一个起点 |
| `cells` | 是 | 谱系表，可以是 CSV 或 `.h5ad` |
| `columns` | 否 | 一张表，写明 `clone`、`day`、`type` 分别对应原文件的哪一列。没写的按同名列读取 |
| `days` | 否 | 一张表，把原文件里的采样日写法换成数字，例如 `"Day 2" = 2`。采样日本来就是数字时不用写 |
| `missing` | 否 | 一个列表，写明 `clone` 和 `type` 两列里哪些文字表示没有测到，例如 `["nan", "unassigned"]` |
| `features` | 否 | NPZ 相对路径或 h5ad 的坐标键 |
| `coordinates` | 否 | 特征的坐标用哪些细胞建立：`unbarcoded` 只用没有条码的细胞，`early` 只用早期细胞，`all` 用了全部细胞，`fixed` 表示坐标不是用这项研究的细胞拟合的 |
| `library` | 否 | 谱系表里哪一列是测序文库，数据体检使用 |
| `batch` | 否 | 哪一列是各自独立加条码的批次。真正的姐妹细胞一定在同一批，数据体检用它估计条码撞车 |
| `accepted` | 否 | 一张表，键是体检项目，值是理由。见[体检](checks.md) |
| `source`、`license` | 否 | 来源和许可证，显示在报告里 |
| `seed`、`folds`、`repeats` | 否 | 与[通用表](bench.md)相同 |

| 题目的字段 | 必填 | 说明 |
|---|---|---|
| `key`、`name`、`question`、`shared` | 是 | 短名、标题、问题，以及分支之间共享的条件。`key` 只含小写字母、数字和下划线，同一项研究里不能重复 |
| `fate_days` | 是 | 在哪几天看结局。填了 `start_days` 时必须全部晚于它 |
| `branch` | 是 | 谱系表里哪一列区分各份独立的后代，例如孔或小鼠 |
| `start_days` | 否 | 用哪几天的细胞当观测，需要同时提供特征。不填时这道题只算起点上限，特征仅供体检使用 |
| `outcome` | 否 | 默认 `type`，预测细胞类型。也可以填一个数值列的名字，做成数值题 |
| `keep`、`drop` | 否 | 只保留或去掉哪些类型，两者不能同时填写。数值题也按类型筛选细胞 |
| `unit` | 否 | 数值结局的单位 |
| `strata` | 否 | 按哪些列分层查看，另有内置的 `start_cells`，见[判卷](grading.md) |
| `repeat` | 否 | 填写后这道题改为比较条件：`branch` 是培养条件，`repeat` 是同一条件内的重复，输出条件对照表 |

### 谱系表和特征

CSV，可以用 gzip 压缩，每行一个细胞。

| 列 | 说明 |
|---|---|
| `cell` | 细胞编号，全表不能重复。不同文库里的细胞条码可能相同，应当连同文库名一起写成编号 |
| `clone` | 克隆编号，没有测到条码时留空 |
| `day` | 有限数值 |
| `type` | 细胞类型，没有注释时留空 |
| 其他列 | 由配置按名字引用，例如孔、小鼠、培养条件、文库、批次、成熟进度。没有被引用的列忽略 |

h5ad 用 `obs` 行名作编号，注释取自 `obs`，`features` 指向 `obsm` 中的二维稠密坐标。CSV 配套的 NPZ 含 `cell` 编号和浮点矩阵 `values`（细胞数 × 特征数）。已有 AnnData 对象可用 `cells_from_anndata(adata, clone="clone", day="day", type="cell_type", features="X_pca")`。

`init` 从数据文件生成同目录的 `study.toml`。`export` 从配置生成标准配置、`cells.csv.gz` 和可选的 `features.npz`。[操作步骤](../guides/data.md)

## 必须满足的规则

- **STU-01** 缺必填项、无题、键重复、字段放错段或未知时拒绝，能定位时给出配置行号。 `test_required`、`test_study_settings`、`test_question_list`、`test_misplaced_setting`
- **STU-02** 互斥或空的筛选列表、采样日重叠或倒置、预测题没有特征时拒绝。直接建题同样检查。 `test_question_fields`、`test_empty_filter`、`test_direct_question`
- **STU-03** 日期和列名先按映射转换。找不到列、日期或类型时列出可选值。 `test_available`、`test_missing_column_hint_and_fate_day`、`test_csv_aliases_and_days`
- **STU-04** `missing` 对克隆和类型生效。可疑克隆占位符未声明时报错，0 可作真实编号。 `test_undeclared_missing`、`test_integer_clone_ids`
- **STU-05** 细胞编号重复先报错。只在使用列的行要求非空，检查撞车时所有带条码的结局日细胞都需要分支。 `test_csv_errors`、`test_optional_rows`、`test_duplicate_cell_before_features`
- **STU-06** NPZ 禁用 pickle，按编号一一对齐，乱序不改结果。缺、多、重复报数量及前五个编号，拒绝错误维度和非有限特征。 `test_bitwise_equivalence`、`test_feature_ids`、`test_feature_shape`、`test_bad_features`
- **STU-07** h5ad 只读所需注释和二维坐标，不读取表达矩阵。 `test_anndata_files`、`test_unused_data`、`test_reject_non_matrix`
- **STU-08** 读取路径经过外部链接、外部存储或虚拟数据集时拒绝。 `test_external_link`、`test_indirect_storage`
- **STU-09** 仅带条码细胞成组。筛选后的晚期细胞按分支合并各天，缺失结局不入题。早期每个带条码细胞给一行观测，未设早期时只估上限。 `test_gzip_and_questions`、`test_minimal_study`
- **STU-10** 同一问题直接写通用表或从谱系表转换，得分逐位相同。 `test_bitwise_equivalence`、`test_same_scores_and_forecasts`
- **STU-11** 只对用特征预测的题检查坐标来源。填 `all` 或未填时，检查和成绩单均提示 `coordinate_leakage`。 `test_warning_by_question`
- **STU-12** `init` 以至多 80 列列出字段、取值、缺失、示例及可用坐标。最大克隆占带条码细胞超过一成时提醒。 `test_column_width_and_index`、`test_clone_share_threshold`
- **STU-13** `init` 只自动选择唯一匹配项，日期文字提取唯一数字，记录缺失写法。参数日期只收数字，缺参数给补全命令并返回 2。 `test_csv_init`、`test_h5ad_missing_options`、`test_h5ad_text_dates_and_sentinels`、`test_day_arguments`
- **STU-14** `init` 不覆盖已有配置，写入或读入失败撤回新文件。读通后保留，体检停止时返回 3 并给复查命令。 `test_bad_columns_and_dates`、`test_inspection_stop_keeps_config`
- **STU-15** `export` 落实列名、日期、缺失映射后去掉三项设置，保留所需列和其余设置。新旧成绩逐位一致，重复导出内容一致。 `test_anndata`、`test_csv`、`test_without_features`
- **STU-16** 保留列和标准列同名异值时拒绝。独占创建，最后写配置，失败只撤回本次文件。 `test_conflicting_column`、`test_no_overwrite`、`test_failed_export`

## 关键参数和来源

研究级分组参数和路径限制沿用[通用表](bench.md)。采样日、条件、共同起点及共享环境由实验者确认。`init` 不猜 `coordinates`。

## 已知局限

程序无法从已拟合的坐标识别答案泄漏。用无条码细胞建坐标也可能混入漏测后代。
