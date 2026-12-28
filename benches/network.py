"""在培养主问题上按克隆选择神经网络，比较五个训练种子及其平均概率。"""

import argparse
import os
import sys
import tomllib
import warnings
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # 与培养实验的 run.py 一致，在导入 NumPy 前固定矩阵运算线程数。
    for variable in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np
from sklearn.exceptions import ConvergenceWarning  # type: ignore[import-untyped]
from sklearn.neural_network import MLPClassifier  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from benches.method_comparison import point, progress, write_report
from splitfate import (
    Array,
    Interval,
    ModelFactory,
    Result,
    Study,
    Table,
    load_study,
    make_bench,
    run,
    run_study,
)

_BENCHES = Path(__file__).resolve().parent
_SEEDS = (0, 1, 2, 3, 4)
_INNER_SEED = 0
_TRAINING = {
    "activation": "tanh",
    "solver": "adam",
    "learning_rate_init": 0.03,
    "shuffle": False,
    "early_stopping": False,
}


@dataclass(frozen=True)
class Params:
    """一层隐藏单元的数量、L2 正则强度和全批次更新次数。"""

    width: int
    alpha: float
    epochs: int


# 相同误差下先取较强正则，再取较窄的网络和较短的训练。
GRID = tuple(
    Params(width, alpha, epochs)
    for alpha, width, epochs in product((20.0, 10.0), (16, 32), (36, 64))
)


def _folds(weight: Array) -> Iterator[tuple[Array, Array]]:
    """从连续观测的单位总权重恢复克隆，逐折返回验证行掩码和验证克隆的大小。"""
    sizes = []
    start = 0
    while start < len(weight):
        size = round(1 / weight[start])
        sizes.append(size)
        start += size
    if len(sizes) < 2:
        return
    order = np.random.default_rng(_INNER_SEED).permutation(len(sizes))
    counts = np.array(sizes)
    for fold in range(min(3, len(sizes))):
        held = np.zeros(len(sizes), dtype=bool)
        held[order[fold::3]] = True
        yield np.repeat(held, counts), counts[held]


def _loss(f: Array, y: Array, sizes: Array) -> float:
    """验证时先平均同一克隆的概率。候选都验证了全部克隆，省去相同的分母。"""
    starts = sizes.cumsum() - sizes
    means = np.add.reduceat(f, starts, axis=0) / sizes[:, None]
    return float(np.square(means - y[starts]).sum())


def _scaler(x: Array, weight: Array) -> StandardScaler:
    """只在本折训练行按克隆等权拟合。常数列先置零，避免加权方差舍入为负。"""
    constant = (x == x[0]).all(axis=0)
    centered = x.copy()
    centered[:, constant] = 0
    scaler = StandardScaler().fit(centered, sample_weight=weight)
    scaler.mean_[constant] = x[0, constant]
    return scaler


def _expand(x: Array, y: Array, weight: Array) -> tuple[Array, Array, Array]:
    """把每个细胞的权重按类别比例拆开，只训练权重大于零的行。"""
    rows, labels = np.nonzero(y > 0)
    return x[rows], labels, weight[rows] * y[rows, labels]


class _Ensemble:
    """在同一训练折上用五个种子各拟合一次，保留原始类别顺序。"""

    def __init__(self, x: Array, y: Array, weight: Array, params: Params) -> None:
        """整折作为一个批次，每轮更新一次，关闭按行留出和训练损失触发的提前停止。"""
        self.width = y.shape[1]
        self.columns = np.flatnonzero(y.any(axis=0))
        self.models: list[MLPClassifier] = []
        if len(self.columns) == 1:
            return
        self.scaler = _scaler(x, weight)
        rows, labels, weights = _expand(self.scaler.transform(x), y, weight)
        for seed in _SEEDS:
            model = MLPClassifier(
                hidden_layer_sizes=(params.width,),
                alpha=params.alpha,
                max_iter=params.epochs,
                n_iter_no_change=params.epochs,
                batch_size=len(rows),
                random_state=seed,
                **_TRAINING,
            )
            # 轮数是候选参数，到达指定轮数属于正常结束。保留其他数值警告。
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "Stochastic Optimizer: Maximum iterations", ConvergenceWarning
                )
                model.fit(rows, labels, sample_weight=weights)
            self.models.append(model)

    def predict(self, x: Array) -> Array:
        """返回种子 × 观测 × 类别的概率。单类折恒猜该类，缺席列保持为零。"""
        answers = np.zeros((len(_SEEDS), len(x), self.width))
        if len(self.columns) == 1:
            answers[:, :, self.columns] = 1
        else:
            rows = self.scaler.transform(x)
            for answer, model in zip(answers, self.models, strict=True):
                answer[:, self.columns] = model.predict_proba(rows)
        return answers


def _select(x: Array, y: Array, weight: Array) -> Params:
    """内层三折以五个种子的平均预测为准，累加所有验证克隆的误差。"""
    losses = np.zeros(len(GRID))
    for held, sizes in _folds(weight):
        train = ~held
        for i, params in enumerate(GRID):
            model = _Ensemble(x[train], y[train], weight[train], params)
            losses[i] += _loss(model.predict(x[held]).mean(axis=0), y[held], sizes)
    return GRID[int(np.argmin(losses))]


def _models() -> tuple[dict[str, ModelFactory], Counter[Params]]:
    """一次判卷内，六份答卷只在训练特征、结局和权重完全相同时共用拟合结果。"""
    cache: dict[tuple[bytes, bytes, bytes], tuple[Params, _Ensemble]] = {}
    counts: Counter[Params] = Counter()

    class Submission:
        """每折创建新答卷，选择平均概率或其中一个种子的概率。"""

        def __init__(self, index: int | None = None) -> None:
            """没有指定种子下标时交平均概率。"""
            self.index = index

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """同一题的列数与类型固定，行数由权重长度确定。只在平均答卷统计选参次数。"""
            key = (x.tobytes(), y.tobytes(), weight.tobytes())
            if key not in cache:
                selected = _select(x, y, weight)
                cache[key] = selected, _Ensemble(x, y, weight, selected)
            params, self.model = cache[key]
            if self.index is None:
                counts[params] += 1

        def predict(self, x: Array) -> Array:
            """逐细胞交卷，由判卷程序在克隆内和各轮间平均。"""
            answers = self.model.predict(x)
            prediction: Array = answers.mean(axis=0) if self.index is None else answers[self.index]
            return prediction

    models: dict[str, ModelFactory] = {"network": Submission}
    models.update({f"seed_{seed}": partial(Submission, i) for i, seed in enumerate(_SEEDS)})
    return models, counts


def _versus_forest(study: Study, fate: Result, names: list[str]) -> dict[str, Interval]:
    """用同一批评估克隆的原始结局和留出预测重新交表，把森林排在首位做配对参照。"""
    bench = make_bench(study, next(q for q in study.questions if q.key == "fate"))
    assert isinstance(bench.outcomes, dict)
    clones = [row.clone for row in fate.clones]
    keep = np.isin(bench.outcomes["clone"], clones)
    outcomes = {key: values[keep] for key, values in bench.outcomes.items()}
    predictions: dict[str, Table] = {
        ("trees" if name == "forest" else name): {
            "clone": clones,
            **{
                label: [row.forecasts[name][i] for row in fate.clones]
                for i, label in enumerate(fate.classes)
            },
        }
        for name in ("forest", *names)
    }
    paired = run(replace(bench, observations=None, outcomes=outcomes), predictions=predictions)
    return {name: paired.entries[name].versus_baseline for name in names}


def compare(folder: Path, destination: Path) -> None:
    """按原研究设置判培养主问题，保存可复算的参数、得分和配对区间，不写逐克隆数据。"""
    study = load_study(folder / "culture/study.toml")
    models, counts = _models()
    result = run_study(
        study, questions=["fate"], models=models, learning_curve=False, progress=progress
    )
    fate = point(result)
    entries = {name: asdict(entry) for name, entry in fate.entries.items()}
    for name, delta in _versus_forest(study, fate, list(models)).items():
        entries[name]["versus_forest"] = asdict(delta)
    write_report(
        {
            "study": asdict(result.study),
            "software": result.software,
            "settings": result.settings,
            "inputs": [asdict(item) for item in result.inputs],
            "recipe": {
                "model": "MLPClassifier",
                **_TRAINING,
                "batch_size": "full",
                "seeds": _SEEDS,
                "inner_seed": _INNER_SEED,
                "inner_folds": 3,
                "selection": "squared_error_of_clone_mean_probabilities",
            },
            "candidates": [{**asdict(p), "selected": counts[p]} for p in GRID],
            "graded": len(fate.clones),
            "ceiling": asdict(fate.ceiling),
            "entries": entries,
        },
        destination,
    )


def main() -> None:
    """对照研究配置确认数据目录，防止把两个实验的结果写反。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("larry", "celltag"))
    parser.add_argument("--data", type=Path, required=True, help="含 culture/study.toml 的工作目录")
    args = parser.parse_args()
    target = _BENCHES / args.dataset
    try:
        config = "culture/study.toml"
        if tomllib.loads((target / config).read_text()) != tomllib.loads(
            (args.data / config).read_text()
        ):
            raise ValueError(f"工作目录的研究配置与 {args.dataset} 不一致。")
        compare(args.data, target / "results/network.json")
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
