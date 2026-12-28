# 120 个模拟克隆

只看第 2 天的表达，能预测第 6 天的成熟细胞属于 A、B、C 中的哪一类吗？每个克隆来自同一个祖先，后代分到两个独立生长的孔。这里的细胞和特征全部来自[模拟规则](../../docs/design.md#91-模拟克隆每个数字都有标准答案)，没有使用真实实验数据。样例按 Apache-2.0 许可分发。

在仓库根目录运行 `uv sync --locked`，然后任选一种输入。

## 从谱系表开始

[study.toml](study.toml) 读取 `cells.csv.gz` 和 `features.npz`。谱系表每行一个细胞，特征按 `cell` 编号对齐。特征直接由模拟规则生成，未用晚期细胞拟合坐标。随机游走只看早期细胞和无条码的晚期细胞。

```sh
uv run splitfate check benches/quickstart/study.toml
uv run splitfate split benches/quickstart/study.toml --out out/splits.csv
uv run splitfate run benches/quickstart/study.toml --no-learning-curve --html --out out/clones
```

体检从早晚两天各抽 240 个无条码细胞。这份模拟数据没有批次偏移，但晚期细胞已向各自的成熟类型移动，也会触发提醒。

```text
早晚细胞相邻    提醒    第 6 天的成熟类型
  早期细胞的 15 个近邻中，晚期细胞平均占 1.58%，均匀混合时约为 50%
```

打开 `out/clones/report.html` 查看成绩。加上 `--no-walk` 可以跳过随机游走。已有逐细胞的命运概率时，在最后一条命令中加上 `--fates mine=fates.csv`。表头为 `cell,A,B,C`，每行填写一个早期细胞的编号和三类概率，评估组和训练组中的早期细胞都要覆盖。

## 从两张通用表开始

[bench.toml](bench.toml) 描述同一道题。[观测表](observations.csv) 里每行是一个带条码的早期细胞，含克隆编号和 10 个特征。[结局表](outcomes.csv) 里每行是一个带条码的成熟细胞，含克隆编号、孔号和类型。两种输入的起点上限、逻辑回归和随机森林得分完全相同。

```sh
uv run splitfate check benches/quickstart/bench.toml
uv run splitfate split benches/quickstart/bench.toml --out out/splits.csv
uv run splitfate run benches/quickstart/bench.toml --predictions trial=benches/quickstart/predictions.csv --no-learning-curve --out out/quickstart
```

120 个克隆里有 89 个在两个孔都留下了成熟细胞，用于评估。另有 26 个只在一个孔留下了成熟细胞，也能用于训练。其余 5 个只有早期观测，没有可用的结局。

[试交表](predictions.csv) 为每个评估组给出 A、B、C 的概率。它只读取早期表达，用模拟规则对看不到的祖先状态取平均，概率保留九位小数。提交自己训练的模型时，请按 `splits.csv` 逐折留出，再对每组各轮的预测取平均。

## 重新生成

在仓库根目录运行以下命令。脚本用种子 0 在临时目录生成谱系研究，再从同一批细胞导出两张通用表。它会覆盖本目录中的样例配置和数据文件。

```sh
uv run python benches/quickstart/prepare.py
uv run pytest tests/test_quickstart.py
```
