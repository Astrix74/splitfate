# 提交预测或模型

在[源码根目录](../../README.md#跑起来)运行。已有模型时，一条命令就能参赛。

```sh
uv run --with torch splitfate run benches/quickstart/study.toml --model net=net.py:Net --no-learning-curve --out out/direct
```

## 直接交模型

把下面的例子存成 `net.py`。它用 CPU 训练一个小网络，每折重新设定随机种子。PyTorch 只在运行这个例子时需要。

```python
"""用训练克隆的结局拟合一个小网络。"""

import torch
from torch import nn


class Net:
    """类别题预测各类比例，数值题预测克隆均值。"""

    def fit(self, X, Y, weight):
        """按每个克隆等权的平方误差训练。"""
        torch.manual_seed(0)
        torch.set_num_threads(1)
        x, y, w = map(torch.from_numpy, (X, Y, weight))
        self.numeric = y.ndim == 1
        y = y.reshape(len(x), -1)
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], 16),
            nn.ReLU(),
            nn.Linear(16, y.shape[1]),
            nn.Identity() if self.numeric else nn.Softmax(dim=1),
        ).double()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.01)
        for _ in range(50):
            loss = (self.net(x) - y).square().sum(dim=1)
            optimizer.zero_grad()
            ((w * loss).sum() / w.sum()).backward()
            optimizer.step()

    def predict(self, X):
        """按输入行序返回预测，数值题去掉末尾的单列维度。"""
        with torch.no_grad():
            y = self.net(torch.from_numpy(X)).numpy()
        return y[:, 0] if self.numeric else y
```

`--model NAME=FILE.py:OBJECT` 可重复。只加载可信文件，文件中的代码会执行。类、函数或 `partial` 都可以，每次无参调用必须返回一个新模型。也可以在 Python 的 `run_study` 或 `run` 中传 `models={"net": Net}`。多道预测题共用工厂，每题重新训练。去掉 `--no-learning-curve` 会额外训练不同样本量的模型。

| 数组 | 形状和含义 |
|---|---|
| `X` | 行数 × 特征数。每行一个早期细胞，通用表中每行一条观测 |
| `Y` | 类别题为训练行数 × 类别数，每行是所属克隆各分支等权平均的类别比例。类别名按整张结局表的文本升序排列，与 `classes` 一致。数值题是一维数组，每行一个克隆均值 |
| `weight` | 长度为训练行数的一维数组。同一克隆有 n 行，每行权重 1/n |
| `predict(X)` | 行数与测试集相同，列序与 `Y` 相同。类别题每行概率非负、总和为 1，数值题返回一维数组 |

## 自己训练再交表

```sh
uv run splitfate split benches/quickstart/study.toml --out out/groups.csv --folds out/folds
```

`out/folds` 须为空或尚不存在。每个 `repeat-R-fold-F` 目录对应一次预测，轮次和折号都从 0 开始。只用该目录的 `train.npz` 训练，预测同目录的 `test.npz`。两份文件都有 `cell`、`clone`、`X`，只有训练文件有 `Y`、`weight` 和类别题的 `classes`。研究的 `cell` 是细胞编号，通用表用从 1 开始的观测数据行号。

把下面的代码存成 `train.py`，与 `net.py` 放在一起。

```python
"""每折独立训练，把各轮的测试细胞预测写到同一张表。"""

import csv
from pathlib import Path

import numpy as np
from net import Net

with open("out/cells.csv", "w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    for i, folder in enumerate(sorted(Path("out/folds").glob("repeat-*-fold-*"))):
        repeat = folder.name.split("-")[1]
        with np.load(folder / "train.npz") as train, np.load(folder / "test.npz") as test:
            if i == 0:
                writer.writerow(["cell", "repeat", *train.get("classes", ["value"])])
            model = Net()
            model.fit(train["X"], train["Y"], train["weight"])
            for cell, prediction in zip(test["cell"], model.predict(test["X"]), strict=True):
                writer.writerow([cell, repeat, *np.atleast_1d(prediction)])
```

```sh
uv run --with torch python train.py
uv run splitfate run benches/quickstart/study.toml --predictions net=out/cells.csv --no-learning-curve --out out/submitted
```

每轮的测试细胞各交一行。程序先在克隆内平均，再平均各轮。多道题时，导出和交表都加同一个 `--question`，例如 `--question fate`。

已有[逐克隆表](../../benches/quickstart/predictions.csv)时，直接用 `--predictions trial=benches/quickstart/predictions.csv`。第一列为 `clone`，每个评估克隆一行，后面每类一列概率，数值题只填 `value`。`--fates` 另用于覆盖训练和评估克隆的[逐细胞命运表](method.md)，会多给一份校准后的成绩。

每个克隆的预测必须来自训练时没见过它的模型。任何方法都不能使用带条码的晚期细胞。程序无法核验外部训练过程。

[输入与报错](../specs/bench.md) · [训练与校准](../specs/models.md) · [怎样读结果](../overview.md#怎样读成绩单)
