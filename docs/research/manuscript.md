# 怎样从研究汇总生成中英文论文

论文回答一个问题：姐妹细胞信息和神经网络，能不能让早期表达更准地预测命运比例？中文和英文是同一篇论文的两个版本，结构、数字、图和参考文献完全相同。

```sh
python -m tools.paper --out out/paper --pdf
```

程序只读仓库里的研究汇总，写出 `splitfate-zh` 和 `splitfate-en` 两份离线 HTML。加 `--pdf` 时用本机 Chrome 或 Chromium（131 以上）打印成 A4 PDF，中文版需要中文字体。生成过程不训练、不下载，也不读原始数据。

## 文件

| 文件 | 内容 |
|---|---|
| [zh.html](../paper/zh.html)、[en.html](../paper/en.html) | 两种语言的正文、表格和图注，实验结果写成占位符 |
| [references.html](../paper/references.html) | 两个版本共用的参考文献 |
| [style.css](../paper/style.css) | 共用版式 |
| [paper.py](../../tools/paper.py) | 读取并核对汇总，算出占位符的值，画图，填入模板 |

## 数字从哪里来

占位符写成“数据名_量”，例如 `$celltag_e_b` 是 CellTag-multi 上 E − B 的分差。数据名为 larry、celltag、strack、iep、watermelon。汇总都在 `benches/<数据名>/results/`。

| 汇总 | 量 | 含义 |
|---|---|---|
| `sister.json` | `n`、`unlinked` | 评估的克隆数，没有结局的姐妹克隆数。iEP 的两个重复相加 |
| | `a` 至 `e` | 五种方法的得分 |
| | `e_a`、`e_b`、`e_c` | E 减 A、B、C，98.33% 区间 |
| | `c_b`、`d_b`、`e_only` | C − B、D − B、E 减去不用无结局克隆的 E，95% 区间 |
| | `hit_a`、`hit_b`、`hit_e` | 最大类别的命中率，单位为 %，已去掉并列最大的克隆 |
| | `pairs`、`ceiling`、`pair_b`、`gap_b` | 两孔都有结局的克隆数、上限、B 的得分、上限减 B。上限和差距带 95% 区间 |
| `scaling.json` | `builtin`、`shared` | 自带逻辑回归的得分，换成共用尺度后的得分 |
| | `shared_builtin`、`e_builtin` | 后者减前者，E 减自带，95% 区间 |
| `shared_scale.json` | `official_shared` | 正式成绩单的坐标上，两孔都有结局的克隆换成共用尺度后的提高，95% 区间 |
| `shared_scale_early.json` | `early_shared` | 同一程序和分折，坐标换成只用早期细胞拟合的一套，提高和区间的含义同上 |
| LARRY 的 `contrastive.json` | `f`、`f_a`、`f_e` | 对比学习网络的得分，减 A、减 E 的 95% 区间 |
| `dose.json` | `second_n`、`one`、`two`、`gain` | 看一个和两个早期细胞的得分与收益。前三套收益用 98.33% 区间，Watermelon 用 95% |
| | `share` | 收益占差距的百分比，95% 区间，只有两孔都有结局的克隆 |
| `dose_shared.json` | `gain_shared` | 换成共用尺度、正则强度 100 时的收益，95% 区间 |
| `dose_depth.json` | `split` | 两个半深度细胞减一个全深度细胞，95% 区间 |
| `network.json` | `network` | 第一次网络研究中网络减逻辑回归，95% 区间 |
| `culture.json` | `classes` | 主问题的类别数 |

另有三个跨数据的值。`max_e_b` 是三套验证数据上 E − B 的 98.33% 区间上界的最大值。`peer_count` 和 `peer_wins` 是 LARRY、CellTag-multi 的 `sampling.json` 里，CellRank、CoSpar、最优传输校准后与逻辑回归比较的次数，以及得分更高的次数。

两张图是 `figure_main`（E 减 A、B、C 的分差和区间，LARRY 用空心标记）和 `figure_ceiling`（两孔都有结局的克隆上，上限与 B 的得分）。图内只写数据名、方法代号和数字，因此两个版本用同一张图，说明写在图注里。

## 规则

1. **单位。** `culture`、`network`、`sampling`、`shared_scale`、`shared_scale_early` 存的是 0 至 1 的比例，其余汇总存的是分。换算只在读取时做一次。
2. **显示。** 分数和百分比保留一位小数，克隆数用千分位逗号，负号用 `−`。先用完整精度计算再舍入。区间端点舍入后为 0.0 而实际不为 0 时，改为两位小数，让读者看得出它在零的哪一边。点估计不显示 `−0.0`。区间方括号内不换行。
3. **核对。** 出现以下任何一种情况就停止，不生成文件：
   - 缺文件，或汇总里有非有限值。
   - 同一数据的 `sister.json`、`scaling.json`、LARRY 的 `contrastive.json` 克隆数不同，或与 `culture.json` 的可训练克隆数不同（iEP 没有 `culture.json`）。
   - `scaling.json` 的 B − A 和 E − 自带，与 `sister.json` 及自身得分算出的差不同。`contrastive.json` 的 F − A、F − E 同样核对。允许误差 1e-6 分。
   - 三套双孔数据的评估克隆数或上限估计值，在 `sister.json`、`network.json` 与 `culture.json` 之间不同，上限的允许误差同为 1e-6 分。`network.json` 和 `culture.json` 的上限区间或输入指纹不同。`sister.json` 的重抽次数更多，区间不参与核对，论文里的上限区间取自它。
   - `shared_scale.json` 的输入指纹、评估克隆数或自带逻辑回归得分与 `culture.json` 的主要结果不同，或 `shared_scale_early.json` 的这三项与其中只用早期坐标的检查不同。LARRY 的细胞表也可以来自[登记过的 GEO 来源](../../benches/larry/README.md#培养实验的备用来源)，它没有拟时序列，不影响命运题，坐标指纹仍须相同。
   - `dose.json`、`dose_shared.json` 的克隆数不同。
   - `scaling.json`、`dose_shared.json` 没有标明事后比较，或 `contrastive.json` 没有标明开发数据。
   - 正式成绩单设定下的各份汇总，重抽次数不是论文方法一节写的 2,000 次。
   - 两套抽样的细胞预算不同，或抽样与 `culture.json` 的逻辑回归得分不同。
4. **两个版本一致。** 两份模板的标题、段落、图注和表格一一对应，对应的每一处用同样的占位符，顺序也相同。手写的数字只能是方法参数、日期、编号和文献中的数字，两份模板须相同。
5. **占位符。** 模板用到没有定义的占位符时报错。
6. **安全。** 输出不含脚本、本机路径和外部资源，参考文献链接除外。
7. **版面。** A4，每页有页码，表格和图不跨页，文字和图没有溢出或重叠。每次修改后逐页查看打印稿。
8. **打印。** 以 PDF 是否完整写出为准。Chrome 在机器繁忙时可能写完文件后才在退出阶段超时，这时文件有效。没有写出完整 PDF 时报错，并附上 Chrome 的输出。

## 怎样写结论

- 主要结论来自事先锁定的验证。LARRY 用于开发，只换缩放和共用尺度下的第二个细胞是事后比较，在首次出现时说明。
- 说“没有证据说明网络更好”，不说网络没有用。结论限于这套训练方法和这些数据。
- 缩放为什么有用没有检验过，写成可能的原因。提高的幅度取决于坐标怎样建立，两种坐标的结果一起给出。
- 离上限的差距只在两孔都有结局的克隆上讨论。每张表写明数据、克隆数和区间。CellTag-multi 的逻辑回归在不同设置下得分不同，不跨表比较。
- 第二个细胞的收益和缩放的收益来自不同的克隆和设置，不比较大小。
- 不写“首次”。待 [Fu 的基准](https://doi.org/10.5281/zenodo.24773995)全文可查后，再比较两项研究的任务、数据划分和评价指标。
- 中英文初稿在标题下署名 Chen Haibin，与软件包作者一致。两版每页都注明未发表初稿。由 `test_manuscript` 核对两版署名和初稿标记。

由 [test_paper.py](../../tests/test_paper.py) 检查以上规则中能自动判断的部分。
