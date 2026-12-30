# 怎样从仓库中的数字生成研究初稿

`python tools/paper.py --out out/paper` 只读取仓库中的研究汇总，写出可编辑的离线 HTML。加 `--pdf` 用本机 Chrome 或 Chromium 打印同一份 HTML 到 A4 PDF，需中文字体。用 `--root` 指定汇总所在的仓库。无需导入主包，无训练、下载和原始数据读取。

## 每张表取自哪里

| 稿件位置 | 汇总文件与字段 |
|---|---|
| 图 1、表 1、表 2 | 各实验 `culture.json` 里 `fate` 题的 `counts`、`ceiling`、`entries`，加上同一批输入的 `network.json` |
| 表 3 | 各实验 `network.json` 中平均网络减逻辑回归的 `versus_baseline`。原始计划和分差见[固定网络](network.md) |
| 表 4 | LARRY、CellTag-multi 的 `sampling.json`，分别记录五批 9,000 个细胞的得分极值。[抽样范围](sampling.md)不能当作置信区间 |
| 表 5 | STRACK 的 `network.json` 中 `metrics`。排序和概率的纳入范围不同，见[定义](metrics.md) |
| 对照与限制 | 各实验 `culture.json` 的坐标对照、LARRY 的双类别题和 STRACK 的 `fate_all`。原始文件与复算命令见[数据目录](../../benches/README.md) |

页面模板见 [paper.html](../../tools/paper.html)，数字和图由 [paper.py](../../tools/paper.py) 生成。任何结论修改后都应重新阅读打印稿。表格同步由 [test_paper.py](../../tests/test_paper.py) 核对。

## 出稿约定

1. 每页标注内部未发表初稿。摘要与核心图、定义与样本、跨研究模型对照、已发表方法与补充指标、讨论和出处各占一页。不署未经确认的人名，不写个人路径。
2. 仅使用 `benches/{larry,celltag,strack}/results/{culture,network}.json` 与前两套的 `sampling.json`。只从 `fate` 题取主成绩，网络和常规研究的输入指纹、评估数、上限、基线相符才允许出稿。缺失汇总、非有限值、两研究抽样预算不一致、各实验网络配方不一致及指标样本错配均拒绝出稿。不能用其他题或虚构数据补位。
3. 上限、得分、差距与配对分差直接取估计值和各自区间，乘百后显示一位小数。AUROC、TV 和 Brier 保持原单位。同行方法原始与校准成绩分开，展示同批抽样条件下的波动。区分开发、固定配方验证和探索分析。说明两孔前提、只用无条码细胞建坐标及研究适用边界。
4. 验收包括测试读取真实汇总、变更输入后拒绝错配、局部改数后正文同步、只读来源，检查纸张尺寸、页数、文字、链接与逐页视觉效果。
5. 主得分从原始精度直接换算到一位小数，校准游走减原始游走的主得分差需对原始游走相对校准版的区间反向取负。排序列已给出校准减原始的配对区间，保持原方向。另列 STRACK 次要问题的不同评估克隆数和上限。
