# 离线验证

[阅读路线](README.md) · [生成方式](../../tools/source_map.py)

## tests/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`conftest.py`](../../tests/conftest.py) | 只为显式选择的跨模块测试提供较小的模拟模型。 |
| [`test_architecture.py`](../../tests/test_architecture.py) | 按包检查依赖方向和循环。只解析源码，不执行外部脚本。 |
| [`test_docs.py`](../../tests/test_docs.py) | 逐篇核对文档长度、仓库内链接、规格编号、测试引用和概览中的计算。 |
| [`test_paper.py`](../../tests/test_paper.py) | 验证论文图表、配对区间和结论都来自同一批已保存的汇总。 |
| [`test_quickstart.py`](../../tests/test_quickstart.py) | 核对仓库自带的小研究能重建，且从两张通用表判卷会得到完全相同的分数。 |
| [`test_record_run.py`](../../tests/test_record_run.py) | 用小型本地进程核对研究锁定副本、失败留存与复算前的完整性检查。 |
| [`test_simulation.py`](../../tests/test_simulation.py) | 独立抽样核对模拟真值，再只凭写出的谱系表、表达和答卷重算得分并检查三种故障。 |
| [`test_source_map.py`](../../tests/test_source_map.py) | 核对每个 Python 模块、类和工程索引，避免重构后留下过时路径。 |
| [`test_types.py`](../../tests/test_types.py) | 从公共样例核对类型约定、逐克隆数据和成绩之间的对应关系。 |

## tests/benches/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`test_benchmark_table.py`](../../tests/benches/test_benchmark_table.py) | 检查中英文首页与自动生成的总表逐字一致，并独立逐项核对两列的来源、顺序和区间。 |
| [`test_bridge.py`](../../tests/benches/test_bridge.py) | 用同一合成抽样的命运表核验公平配对，并用历史汇总验证旧表账目。 |
| [`test_celltag.py`](../../tests/benches/test_celltag.py) | 离线模拟九个 10x 文库和作者注释，核对 CellTag-multi 制表、筛选与信息隔离。 |
| [`test_celltag_run.py`](../../tests/benches/test_celltag_run.py) | 用已提交的汇总核对 CellTag-multi 的体检、两种筛法、与 LARRY 的对照及双语首页。 |
| [`test_cohort.py`](../../tests/benches/test_cohort.py) | 核验按克隆保留早期观测、分孔计数和两种坐标对齐的规则。 |
| [`test_dose.py`](../../tests/benches/test_dose.py) | 用已知信号与独立噪声核对姐妹抽样、留出预测、深度和汇总边界。 |
| [`test_exchange.py`](../../tests/benches/test_exchange.py) | 独立逐项枚举固定日边际与孔样本量的所有分配，核验分解和超几何抽样。 |
| [`test_fatemap.py`](../../tests/benches/test_fatemap.py) | 用虚构的条码和稀疏表达矩阵，离线核对 FateMap 的配对、质控、分类和汇总。 |
| [`test_fatemap_diagnostics.py`](../../tests/benches/test_fatemap_diagnostics.py) | 用不等大的成对克隆手算培养差异，核对位置对照、分类比例和不同种子的上限。 |
| [`test_fatemap_fetch.py`](../../tests/benches/test_fatemap_fetch.py) | 模拟 ZIP 分段传输和内容损坏，确认不接受整包、错位或未经校验的条码数据。 |
| ↳ `Response` | 只返回测试请求的区间，保留响应状态码和服务端声明的范围。 |
| [`test_fatemap_results.py`](../../tests/benches/test_fatemap_results.py) | 离线核对公开成绩单、输入指纹和中英文首页，防止误发逐细胞或逐克隆记录。 |
| [`test_frozen.py`](../../tests/benches/test_frozen.py) | 通过手算、明确的独立训练集和原始明细错位来挑战分孔分析。 |
| [`test_hidden.py`](../../tests/benches/test_hidden.py) | 用已知噪声和命运分布检验协方差、上限校准、模拟计分与判断表。 |
| [`test_iep.py`](../../tests/benches/test_iep.py) | 只用人工标记、文库和计数验证 iEP 的盲筛、早期体检和单支制表。 |
| ↳ `Reply` | 只为测试提供 HTTP 状态和范围。 |
| [`test_larry.py`](../../tests/benches/test_larry.py) | 用内存中的下载响应和微型压缩文件，离线核对LARRY 三个实验的下载、谱系表和特征。 |
| [`test_larry_geo.py`](../../tests/benches/test_larry_geo.py) | GEO 备用入口的合成验证，只允许复原不依赖成熟进度的类别题。 |
| [`test_larry_published.py`](../../tests/benches/test_larry_published.py) | 用合成数组核对论文复算的行序、指标、文件保护与全部参照。 |
| [`test_larry_run.py`](../../tests/benches/test_larry_run.py) | 用小谱系离线核对 LARRY 汇总和两个对照，再核对研究说明、双语首页。 |
| [`test_methods.py`](../../tests/benches/test_methods.py) | 只检查独立方法的公共入口。用可核对输入的预测函数代替三个外部包。 |
| [`test_metrics.py`](../../tests/benches/test_metrics.py) | 独立枚举排序、分支误差和比例距离，核对同行指标的纳入范围。 |
| [`test_network.py`](../../tests/benches/test_network.py) | 用小型模拟克隆核对网络的选参、留出预测和配对汇总。 |
| [`test_rare_probabilities.py`](../../tests/benches/test_rare_probabilities.py) | 用可精确表示的极不平衡类别触发分母消去，防止修正时替换最初的锁定测试。 |
| [`test_reference.py`](../../tests/benches/test_reference.py) | 按单个后代显式求平方误差，核对把一孔比例当参照时损失增加多少。 |
| [`test_reliability.py`](../../tests/benches/test_reliability.py) | 用显式配对、精确零假设和三分类反例核对分孔残差分析。 |
| [`test_repeated_trials.py`](../../tests/benches/test_repeated_trials.py) | 用解析解、直接枚举与留出反例检验模拟生成器及统计验证入口。 |
| [`test_sampling.py`](../../tests/benches/test_sampling.py) | 用模拟答卷验证五次判卷，再从两份汇总逐行核对研究记录。 |
| [`test_scaling.py`](../../tests/benches/test_scaling.py) | 用合成克隆核对加权缩放、内外层训练隔离和历史损失的配对。 |
| [`test_sisseq.py`](../../tests/benches/test_sisseq.py) | 用合成的 SOFT 记录、混池表达和珠校准计数检验 SIS-seq 技术核验及单独的制表。 |
| [`test_sister.py`](../../tests/benches/test_sister.py) | 以合成姐妹和手算重抽检验嵌套留出、复合计分与独立重复的隔离。 |
| [`test_strack_prepare.py`](../../tests/benches/test_strack_prepare.py) | 用手工 RDS 字节和四个微型表达矩阵核对 STRACK 读表、筛选、坐标与信息隔离。 |
| [`test_strack_results.py`](../../tests/benches/test_strack_results.py) | 从 STRACK 汇总复核正式题、配对对照、探索性指标与研究记录。 |
| [`test_strack_run.py`](../../tests/benches/test_strack_run.py) | 用模拟谱系检查 STRACK 的体检、题目、对照以及评分门槛。 |
| [`test_trial_agreement.py`](../../tests/benches/test_trial_agreement.py) | 首个试验通过不能代表其余试验，要求公开公式检查覆盖每个可估的点估计。 |
| [`test_watermelon.py`](../../tests/benches/test_watermelon.py) | 用离线虚构索引和压缩计数表核对 Watermelon 资格、技术检查和留出隔离。 |
| [`test_wot.py`](../../tests/benches/test_wot.py) | 用可手算的稀疏运输矩阵核对 WOT 的输入隔离、回传次序和拒绝条件。 |
| ↳ `_NoDense` | 拒绝把稀疏运输矩阵整体转为稠密，避免对结果重复分配大矩阵。 |
| ↳ `_Model` | 给出两个采样时段的手算矩阵，按匿名编号故意颠倒两根轴。 |

## tests/cli/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`conftest.py`](../../tests/cli/conftest.py) | 给命令行测试提供终端替身和可选题的研究配置。 |
| [`examples.py`](../../tests/cli/examples.py) | 为命令行测试写入小型试题并读取导出的 CSV。 |
| [`test_check.py`](../../tests/cli/test_check.py) | 核对训练前检查、克隆数、漏交的观测与分折文件。 |
| [`test_demo.py`](../../tests/cli/test_demo.py) | 核对模拟克隆的答案、对照和输出。 |
| [`test_main.py`](../../tests/cli/test_main.py) | 核对命令分发、提交答卷、体检停止和写出成绩的行为。 |
| ↳ `_Frequency` | 只按训练克隆里的结局比例猜，可完全用分组表在框架外重做。 |
| [`test_model_entry.py`](../../tests/cli/test_model_entry.py) | 用同一份答卷检查命令行加载、留出数据导出和逐轮交表。 |
| ↳ `Probe` | 记录每折实收数组，预测同时依赖训练标签、权重和留出特征。 |
| [`test_parser.py`](../../tests/cli/test_parser.py) | 核对参数错误、双语用法和帮助文字。 |
| [`test_paths.py`](../../tests/cli/test_paths.py) | 核对终端字符集、显示宽度与本轮文件列表。 |
| [`test_view.py`](../../tests/cli/test_view.py) | 检查命令行选择的阅读方式、浏览器触发条件和体检提醒。 |

## tests/data/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`paths.py`](../../tests/data/paths.py) | 定位手算题和随仓库分发的快速入门研究，供各包测试从任意目录读取。 |
| [`samples.py`](../../tests/data/samples.py) | 给各模块提供能独立使用的试题和成绩单。样例仅有两类、两个分支，每个分支恰好抽两次。 |
| [`study_samples.py`](../../tests/data/study_samples.py) | 给谱系测试提供同一份内存研究、配置和细胞表，并检查双语报错。 |
| [`table_samples.py`](../../tests/data/table_samples.py) | 为通用表测试构造试卷，核对内存与文件输入的结果及错误位置。 |
| [`test_bench.py`](../../tests/data/test_bench.py) | 检查谱系试卷对齐以及逐细胞命运答卷的限制。 |
| [`test_cells.py`](../../tests/data/test_cells.py) | 检验谱系研究、内存数组与通用表使用同一套输入规则，按真实细胞编号核对打分。 |
| [`test_config.py`](../../tests/data/test_config.py) | 核对试题配置、路径边界和折数设置。 |
| [`test_export.py`](../../tests/data/test_export.py) | 从命令行导出标准谱系研究，对照原始配置的成绩、逐克隆预测和失败时的目录内容。 |
| [`test_h5ad.py`](../../tests/data/test_h5ad.py) | 离线核对真实 AnnData 小样例、早期编码，以及文件内各级引用的读取边界。 |
| [`test_lineage.py`](../../tests/data/test_lineage.py) | 核对谱系字段转换、缺失写法和特征对齐。 |
| [`test_outcomes.py`](../../tests/data/test_outcomes.py) | 核对结局权重、类别与数值量纲及分支精度。 |
| [`test_questions.py`](../../tests/data/test_questions.py) | 检查谱系配置中的日期、列名、字段归属和选题条件。 |
| [`test_sheets.py`](../../tests/data/test_sheets.py) | 从内存和文件核对列名、输入格式和拼写。 |
| ↳ `_Frame` | 只提供数据框必需的两个接口，每列只能遍历一次。 |
| [`test_starter.py`](../../tests/data/test_starter.py) | 从缺少选项的列清单走到可直接检查的研究，核对两种文件的命令和逐题提醒。 |
| [`test_tables.py`](../../tests/data/test_tables.py) | 从配置、文件和内存三条路径核对试卷内容，逐项检查输入错误是否指向用户能修改的位置。 |

## tests/grading/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`examples.py`](../../tests/grading/examples.py) | 给交叉拟合和判卷测试提供能跑完全部训练步骤的两道试题。 |
| [`test_analysis.py`](../../tests/grading/test_analysis.py) | 从公开入口提交试题和答卷，核对判卷规则、学习曲线、泄漏检查和结果文件。 |
| [`test_analysis_numeric.py`](../../tests/grading/test_analysis_numeric.py) | 用数值题检验量纲、误差和模型输出边界。 |
| ↳ `Cancel` | 每个克隆中间一行贡献正确答案，前后两行的数值超出可用精度。 |
| [`test_checks.py`](../../tests/grading/test_checks.py) | 用已知祖先的细胞核对体检，分别注入错行、异常文库和条码撞车。 |
| [`test_forecasts.py`](../../tests/grading/test_forecasts.py) | 核对模型创建、学习曲线、留出预测和训练失败的提示。 |
| ↳ `BySize` | 只按训练克隆数出概率，便于直接重建每档预测。 |
| ↳ `Fresh` | 每折构造全新实例，测试时记录仍然存活的模型。 |
| ↳ `Rounded` | 固定返回可能位于舍入边界的概率。 |
| ↳ `Slot` | 实例只保存已训练的次数，不提供弱引用槽。 |
| [`test_study.py`](../../tests/grading/test_study.py) | 从谱系表走完体检和判卷，用可枚举的克隆、刻意改坏的数据和留出预测核对研究流程。 |
| ↳ `Memory` | 用特征识别曾经训练过的克隆，没见过的就猜各占一半。 |

## tests/models/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`test_baselines.py`](../../tests/models/test_baselines.py) | 用独立交卷、已知信号和刻意改动的结局，核对分组、训练和留出预测。 |
| ↳ `Recorder` | 用第一列作概率，另外记下每次训练收到的样本和权重。 |
| ↳ `CheckSample` | 用克隆编号作为特征，核对训练和预测是否重叠。 |
| ↳ `Invalid` | 模拟返回非法概率的自定义模型。 |
| ↳ `Invalid` | 提交形状、类型或范围错误的预测，确保检查发生在平均之前。 |
| [`test_walk.py`](../../tests/models/test_walk.py) | 用手算、独立稠密方程和留克隆试验核对随机游走的边、吸收概率和数据边界。 |

## tests/report/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`layout_samples.py`](../../tests/report/layout_samples.py) | 计算终端示例的显示宽度，提取得分条，并生成多答卷成绩。 |
| [`test_figures.py`](../../tests/report/test_figures.py) | 检查图形的几何位置、数字和读屏文本，确保三者始终对应同一份判卷结果。 |
| [`test_html.py`](../../tests/report/test_html.py) | 从完整成绩单核对阅读顺序、结论、可选内容和不可信输入的处理，测试只用本地样例。 |
| [`test_layout.py`](../../tests/report/test_layout.py) | 检验终端的列宽、字符集、颜色、控制序列与进度计时。 |
| [`test_output.py`](../../tests/report/test_output.py) | 用公共样例核对终端参数、可选网页和两份可复现的数据文件。 |
| [`test_overview.py`](../../tests/report/test_overview.py) | 按读者看到的整份研究检查总表、体检、两条赛道、分层和条件对照。 |
| [`test_print_figures.py`](../../tests/report/test_print_figures.py) | 用已保存的汇总和小型明细核对静态图的读数、文件和可选依赖。 |
| [`test_sections.py`](../../tests/report/test_sections.py) | 检查网页章节的转义、投影内容和可信脚本摘要。 |
| ↳ `_OfflinePage` | 按浏览器会读到的标签检查可执行内容、外部资源和对输入的转义。 |
| [`test_terminal.py`](../../tests/report/test_terminal.py) | 从调用者收到的整张成绩单检验列宽、原始分数、结论及不可信输入。 |
| [`test_wording.py`](../../tests/report/test_wording.py) | 从同一份结果核对两端的提醒归属和投影时的分页。 |

## tests/scoring/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`intervals.py`](../../tests/scoring/intervals.py) | 用独立计算的抽样结果检查分数及其误差范围。 |
| [`test_breakdown.py`](../../tests/scoring/test_breakdown.py) | 对照独立的记录配对计算，核对分支拆分和逐类计分。 |
| [`test_controls.py`](../../tests/scoring/test_controls.py) | 用独立对照检查分支顺序、环境差异和打乱配对。 |
| [`test_rules.py`](../../tests/scoring/test_rules.py) | 核对结论的优先顺序和判零边界。 |
| [`test_shares.py`](../../tests/scoring/test_shares.py) | 用手算、独立实现和已知真值的模拟检验计分、配对抽样和分支标签检查。 |
