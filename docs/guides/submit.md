# 提交预测或模型

在[源码根目录](../../README.md#跑起来)运行。先用 `uv run splitfate check benches/quickstart/study.toml` 检查样例。

每个克隆的预测都必须来自训练时没见过它的模型。任何方法都不能使用带条码的晚期细胞。外部表格的生成过程由提交者负责，程序无法核验。

**每个克隆一行。** 先导出分组表。每轮依次留出一批克隆（一折），只用其他折中有观测和结局的克隆训练，再把同一克隆各轮的预测取平均。第二行用现成的[概率表](../../benches/quickstart/predictions.csv)示范交卷，第一列是 `group`，其余每列是一种命运的概率。

```sh
uv run splitfate split benches/quickstart/study.toml --out out/splits.csv
uv run splitfate run benches/quickstart/study.toml --predictions trial=benches/quickstart/predictions.csv --view terminal --no-learning-curve --out out/trial
```

**每个早期细胞一行。** 用 `--fates` 提交各类概率，覆盖训练和评估克隆的早期细胞。程序按克隆取平均，另列一份用训练克隆修正过概率的成绩。见[逐细胞命运表](method.md)。

**直接交模型。** 在 `uv run python` 里运行下面的例子。每折新建一棵决策树，从早期特征学习各类细胞的比例。

```python
from functools import partial

from sklearn.tree import DecisionTreeRegressor
from splitfate import load_study, run_study, show

study = load_study("benches/quickstart/study.toml")
tree = partial(DecisionTreeRegressor, max_depth=3, random_state=0)
result = run_study(study, models={"tree": tree}, learning_curve=False)
show(result)
```

自己的模型需实现 `fit(X, Y, weight)` 和 `predict(X)`。每行对应一个早期细胞，权重让每个克隆贡献相同。`Y` 和预测都按类别顺序给出比例，数值题则每行给一个数。

多道题要用 `--question fate` 选一题，替换为自己的题目短名。多时刻通用表还要按 `time` 区分同名组。`graded` 标出要预测的组。`--view web --out out/trial` 只看网页，`--view both` 两种都看。

[输入与报错](../specs/bench.md) · [训练与校准](../specs/models.md) · [怎样读结果](../overview.md#怎样读成绩单)
