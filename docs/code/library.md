# 核心库

[阅读路线](README.md) · [生成方式](../../tools/source_map.py)

## src/splitfate/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/__init__.py) | 公开读入谱系研究、创建试题、提交答卷、读取成绩和单独计算分数的 Python 接口。 |
| [`__main__.py`](../../src/splitfate/__main__.py) | 让 python -m splitfate 和安装后的 splitfate 命令使用同一个入口。 |
| [`errors.py`](../../src/splitfate/errors.py) | 保留输入和预测错误的中英文说明及出错位置。 |
| ↳ `InputError` | 输入有误时同时保留两种说法。Python 调用者看到两句，命令行自行选用其一。 |
| ↳ `ScaleError` | 数值题的量纲超出可靠范围。可选子集可以单独停止，保留主结果。 |
| ↳ `Location` | 保留实际读到的位置。构造中英文错误时都可以引用同一行、同一张表。 |
| ↳ `PredictionError` | 保留预测输出的错误和行号，答卷名和当前步骤由判卷流程补上。 |
| [`simulation.py`](../../src/splitfate/simulation.py) | 模拟两孔的克隆谱系，写出两份最优答卷，再用高斯求积计算不依赖抽样的标准答案。 |
| [`types.py`](../../src/splitfate/types.py) | 定义读表、体检、训练、判卷和展示成绩时共用的数据类型。 |
| ↳ `Columns` | 只要求能枚举列名并按列取值，让字典和数据框都能直接作为输入。 |
| ↳ `Bench` | 一份试题的说明、数据和分组设置。读配置时在配置文件所在目录解析路径。 |
| ↳ `Exam` | 检查完毕、可以直接判卷的数据。所有类别列和克隆行分别对齐 classes 和 clones。 |
| ↳ `Model` | 每折只接触该折的训练样本，预测时按观测行返回各类概率或一个数。 |
| ↳ `Interval` | 报告一个估计值、按克隆抽样的 95% 区间和同批抽样的标准误。 |
| ↳ `Scores` | 同批评估克隆上，一份答卷的判卷结果。与基准的差按每次抽样配对计算。 |
| ↳ `TypicalErrors` | 给数值答卷提供两个参照，分别表示不看起点和看清整个起点时的典型误差。 |
| ↳ `Grade` | 一次配对抽样得到的公共指标和各份成绩，保留逐克隆数据供组装成绩单。 |
| ↳ `UndecidedParts` | 在各分支都有多条记录的成对克隆上，区分分支内混合和分支间差异。 |
| ↳ `LearningPoint` | 学习曲线上的一档，克隆数取各折实际参与训练的克隆数的平均值。 |
| ↳ `LearningCurve` | 按训练量从小到大列出四档成绩，另报最后两档的配对涨幅。 |
| ↳ `Entry` | 在判卷结果上补充答卷来源、学习曲线和用于双语报告的结论代码。 |
| ↳ `Counts` | 记录本题的各类克隆数，包括读表时忽略的克隆。 |
| ↳ `CloneResult` | 一个评估克隆的明细，供网页挑选线索和导出逐克隆表。类别题按 classes 排列，数值题每个元组只有一个数。 |
| ↳ `BenchInfo` | 只把试题说明带进结果，避免把输入路径和原始数据写入报告。 |
| ↳ `InputFile` | 用文件名、内容指纹和数据行数标识一次输入，不保存目录。 |
| ↳ `Result` | 一次判卷的全部成绩和复现信息。逐克隆明细另存。 |
| ↳ `Cells` | 一份读好并检查过的谱系表，每个数组的一项对应一个细胞，特征已按细胞编号对齐。 |
| ↳ `Question` | 一道题怎样从谱系表里取数，字段含义见 docs/specs/study.md。 |
| ↳ `Study` | 一项谱系研究：同一批细胞和从它们取数的几道题。 |
| ↳ `Check` | 一项体检的结果，供总表显示，也决定要不要继续打分。 |
| ↳ `ClassShare` | 一种类型的上限和各份答卷的得分，见 docs/specs/scoring.md。 |
| ↳ `Shuffled` | 打乱克隆后重算的起点上限，用来判断原来的上限是否来自同一个祖先。 |
| ↳ `Stratum` | 一层克隆的上限和得分，不足 20 个克隆时 ceiling 为 None。 |
| ↳ `Variant` | 换一种筛法后的上限，用来看结论是否依赖怎样选细胞。 |
| ↳ `ConditionPair` | 两个条件之间的一致程度，first 等于 second 时是同一条件的不同重复。 |
| ↳ `QuestionResult` | 一道题的全部结果。比较条件的题 result 为 None。 |
| ↳ `StudyInfo` | 只把研究的说明和规模带进结果，不含路径和逐细胞数据。 |
| ↳ `StudyResult` | 一项研究的体检和全部题目，对应 study.json。体检停止时 questions 为空。 |
| ↳ `ScoreRules` | 判卷与成绩单共用同一套判零和稀少类别规则，展示时不再另定阈值。 |

## src/splitfate/cli/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/cli/__init__.py) | 命令行入口位于 main.py，负责分发研究、演示和数据检查命令。 |
| [`check.py`](../../src/splitfate/cli/check.py) | 在判卷前显示数据体检、分组统计，按需导出训练折号。 |
| [`demo.py`](../../src/splitfate/cli/demo.py) | 生成演示题，把实测成绩与各自的已知答案对照。 |
| [`folds.py`](../../src/splitfate/cli/folds.py) | 把每次实际调用模型时的输入写成两份独立的数组文件。 |
| [`initialize.py`](../../src/splitfate/cli/initialize.py) | 展示列清单并提示补齐命令，生成配置后运行体检。 |
| [`main.py`](../../src/splitfate/cli/main.py) | 解析命令，按读者选择的语言分发读表、体检、判卷和展示。 |
| [`models.py`](../../src/splitfate/cli/models.py) | 只加载用户在命令行指定的 Python 文件，把无参工厂交给判卷入口。 |
| [`parser.py`](../../src/splitfate/cli/parser.py) | 声明双语命令和参数，把解析错误转成输入提示。 |
| ↳ `_Parser` | 将参数错误交给统一入口处理，保留错填或缺失的选项名和查阅帮助的方法。 |
| ↳ `_ChineseHelp` | 将 argparse 生成的通用标题与自定义参数说明统一为中文。 |
| [`paths.py`](../../src/splitfate/cli/paths.py) | 按输出编码和列宽显示路径、错误与结果文件清单。 |

## src/splitfate/data/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/data/__init__.py) | 从 load_study 或 load_bench 读入配置，用 make_bench 和 read_exam 把题目整理成试卷。 |
| [`bench.py`](../../src/splitfate/data/bench.py) | 根据题目选取观测和结局，组装 Bench，按早期细胞顺序对齐命运表。 |
| ↳ `StudyObservations` | 保留研究的细胞编号，读观测时只把字典中的列当成原有表头。 |
| [`cells.py`](../../src/splitfate/data/cells.py) | 从配置、谱系表和特征文件读入研究，也可从 AnnData 提取细胞表。 |
| [`config.py`](../../src/splitfate/data/config.py) | 解析配置文件，核对字段、文件位置和单题设置。 |
| ↳ `Config` | 记录配置文件或其中一段的位置，让不同配置的字段检查共用行号和报错。 |
| [`export.py`](../../src/splitfate/data/export.py) | 把读表时换算好的谱系研究导出为外部方法能直接使用的一套标准文件。 |
| [`h5ad.py`](../../src/splitfate/data/h5ad.py) | 直接读取 h5ad 里的细胞注释和坐标。列清单和判卷共用解码规则，都不打开表达矩阵。 |
| ↳ `Annotations` | 在文件打开期间按需访问 obs 和 obsm。只列坐标名时不加载坐标矩阵。 |
| [`lineage.py`](../../src/splitfate/data/lineage.py) | 把谱系列和缺失写法统一成 Cells，校验细胞编号并对齐特征。 |
| [`outcomes.py`](../../src/splitfate/data/outcomes.py) | 按克隆和分支整理结局，计算数值题的量纲和分支统计量。 |
| ↳ `Outcomes` | 保存结局表名和各克隆分支，等全表读完后再计算分支统计量。 |
| [`predictions.py`](../../src/splitfate/data/predictions.py) | 核对逐轮交回的测试细胞，按模型的观测顺序还原每个克隆的预测。 |
| [`questions.py`](../../src/splitfate/data/questions.py) | 核对研究与题目配置，保留每道题的字段位置和所需的附加列。 |
| [`sheets.py`](../../src/splitfate/data/sheets.py) | 读取文本文件和内存表，按原位置检查列名、行号与数值。 |
| ↳ `Row` | 为一行保留文件行号或内存中的数据序号，在读取具体字段时给出可定位的错误。 |
| ↳ `Sheet` | 把文件和内存表整理为同一种形式，保留列顺序和表头位置供各表检查。 |
| [`starter.py`](../../src/splitfate/data/starter.py) | 从列清单和采样日生成研究配置。 |
| ↳ `Inventory` | 逐列统计后只留下清单、候选列名、日期写法和缺失标记，避免常驻整张 obs。 |
| ↳ `Options` | 把初始化时选定的列、日期和路径传给命令建议和配置生成两个步骤。 |
| ↳ `Draft` | 配置正文和其中需要使用者确认的两项换算，写入前先展示换算。 |
| [`tables.py`](../../src/splitfate/data/tables.py) | 先检查试题配置与输入表，再按克隆对齐分支、观测和答卷，供判卷和分组共用。 |
| ↳ `_Observations` | 保留观测表名，缺少成对克隆的观测时提示核对该表。 |
| ↳ `_Predictions` | 保存一份答卷中逐克隆预测，缺克隆时用表名提示需要补交的内容。 |

## src/splitfate/grading/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/grading/__init__.py) | 从 run_study 体检并逐题判卷，也可以从 run 直接判一份 Bench。 |
| [`analysis.py`](../../src/splitfate/grading/analysis.py) | 把试题交给模型和计分模块，汇总为终端和网页共用的成绩单。 |
| [`checks.py`](../../src/splitfate/grading/checks.py) | 在打分前核对姐妹细胞的相似程度、个别文库和跨批次条码，只报告发现，不替研究者作决定。 |
| [`comparisons.py`](../../src/splitfate/grading/comparisons.py) | 用同批预测比较不同分层和筛选规则，另算条件题。 |
| [`forecasts.py`](../../src/splitfate/grading/forecasts.py) | 按克隆划折，为每份模型答卷生成留出预测和学习曲线。 |
| ↳ `TrackedModel` | 每折创建一份新模型，记录调用位置，不改变传给模型的数据。 |
| [`inputs.py`](../../src/splitfate/grading/inputs.py) | 统计评估克隆，识别训练前就能发现的数据问题。 |
| [`study.py`](../../src/splitfate/grading/study.py) | 先给谱系研究做体检，再逐题判卷，最后用同一批预测查看不同克隆和筛法的结果。 |

## src/splitfate/models/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/models/__init__.py) | 由 cross_fit 按克隆交叉拟合基础方法，fate_probabilities 单独计算随机游走。 |
| [`baselines.py`](../../src/splitfate/models/baselines.py) | 内置的线性模型和随机森林。只用当前训练集选择正则强度和拟合标准化变换。 |
| ↳ `_Classifier` | 把比例标签交给只接受离散类别的分类器，预测时再补齐训练折里没出现的类别。 |
| ↳ `_Regressor` | 只用训练折的范围缩放结局，避免回归树在大偏移或小量纲下误判分裂收益。 |
| ↳ `_Linear` | 先用内层验证选正则强度，再用整份训练折重新标准化并拟合。 |
| [`fitting.py`](../../src/splitfate/models/fitting.py) | 逐折构造模型，验证每行预测的形状和取值，先在克隆内、再跨重复求平均。 |
| [`folds.py`](../../src/splitfate/models/folds.py) | 在克隆层面分折。导出脚本和所有模型从这里领取相同的行、权重和训练目标。 |
| ↳ `Fold` | 一次模型调用的行下标和权重，训练和外部导出共用同一个顺序。 |
| [`walk.py`](../../src/splitfate/models/walk.py) | 在早期和无条码晚期细胞之间建图，用随机游走给出逐细胞的命运概率。 |

## src/splitfate/report/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/report/__init__.py) | 用 show 打印成绩，用 save 写出汇总、明细和可选的离线网页。 |
| [`checks.py`](../../src/splitfate/report/checks.py) | 给终端和网页提供体检项目、检查结果和处理建议的双语说明。 |
| [`order.py`](../../src/splitfate/report/order.py) | 让网页和印刷版用同一顺序显示克隆与分支，避免把两种图中的颜色和行读反。 |
| [`output.py`](../../src/splitfate/report/output.py) | 把同一份成绩打印到终端，或保存为汇总数据、逐克隆明细和可选的离线网页。 |
| [`wording.py`](../../src/splitfate/report/wording.py) | 按计分规则选择中英文判词和提示，供终端和网页共用。 |

## src/splitfate/report/print/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/report/print/__init__.py) | 从保存的汇总和可选的逐克隆表生成 PDF 和 PNG 插图，只在画图时载入 matplotlib。 |
| [`data.py`](../../src/splitfate/report/print/data.py) | 从保存的汇总和可选明细中读取插图所需的字段，不重建试卷或重新计分。 |
| ↳ `PlotData` | 一道预测题的绘图数据。后缀与逐克隆表共用，题面只供 PDF 元数据使用。 |
| [`figures.py`](../../src/splitfate/report/print/figures.py) | 把已保存的成绩画成论文插图。只有 figure 命令加载 matplotlib，不启动图形窗口。 |

## src/splitfate/report/text/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/report/text/__init__.py) | 终端版的研究概览、单题成绩、对照明细和中英文列宽处理。 |
| [`details.py`](../../src/splitfate/report/text/details.py) | 在终端展开判词、逐类结果、差距和各项对照。 |
| [`layout.py`](../../src/splitfate/report/text/layout.py) | 按终端列宽清洗和排版文字、表格、进度与得分条。 |
| ↳ `Progress` | 只在交互终端刷新一行计时。即使某一题很慢，也能看到已用时间在走。 |
| ↳ `Page` | 一次渲染共用同一列宽、语言和字符集，排好每一行后才加颜色。 |
| [`overview.py`](../../src/splitfate/report/text/overview.py) | 在研究总表前解释体检，再把通用成绩单与谱系研究特有的分层、筛法和条件对照排在一起。 |
| [`terminal.py`](../../src/splitfate/report/text/terminal.py) | 把已判好的成绩排成终端可直接打印的文本，分数、结论和提醒与网页共用。 |

## src/splitfate/report/web/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/report/web/__init__.py) | 由 sections 和 metadata 生成网页各节，layout 提供共用的表格与数字格式。 |
| [`figures.py`](../../src/splitfate/report/web/figures.py) | 把判好的成绩排成内嵌 SVG。坐标在写文件时确定，浏览器只负责排版和联动。 |
| [`guide.py`](../../src/splitfate/report/web/guide.py) | 为离线网页解释答卷来源、误差范围和阅读方法。 |
| [`html.py`](../../src/splitfate/report/web/html.py) | 把一项研究或一道独立试题排成一份离线网页。阅读与演示共用相同的章节。 |
| [`layout.py`](../../src/splitfate/report/web/layout.py) | 用 estimate 和 table 排版网页各节的区间和表格，输入文字由各节转义。 |
| [`metadata.py`](../../src/splitfate/report/web/metadata.py) | 把体检放在研究开头，把所有题共享的复现参数和数据指纹放在页尾。 |
| [`sections.py`](../../src/splitfate/report/web/sections.py) | 按题展示学习曲线、分层、逐类成绩、答卷比较和核对线索。 |

## src/splitfate/scoring/

| 文件和类 | 在哪一步做什么 |
|---|---|
| [`__init__.py`](../../src/splitfate/scoring/__init__.py) | 由 grade 计算上限和得分，split_shares 提供单独计算份额的入口。 |
| [`breakdown.py`](../../src/splitfate/scoring/breakdown.py) | 把起点决定不了的部分按分支拆开，并逐类计算上限和得分。 |
| [`controls.py`](../../src/splitfate/scoring/controls.py) | 比较分支顺序和环境差异，计算固定环境内打乱克隆的对照。 |
| [`rules.py`](../../src/splitfate/scoring/rules.py) | 判定得分与上限的差距，识别样本量和占比都偏低的结局。 |
| [`shares.py`](../../src/splitfate/scoring/shares.py) | 从重复结局计算起点上限和每份答卷的得分，再按克隆配对抽样。公式见 docs/specs/scoring.md。 |
| ↳ `_Clones` | 将分支归并成克隆均值、克隆内方差 D 和同一克隆差异 U。数值题另保留还原单位所需的平移量和尺度。 |
