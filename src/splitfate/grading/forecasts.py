"""按组划折，为每份模型答卷生成留出预测和学习曲线。"""

from collections.abc import Callable, Mapping
from functools import partial
from statistics import fmean
from weakref import WeakValueDictionary

import numpy as np

from ..errors import InputError, PredictionError
from ..models.baselines import cross_fit, fold_numbers
from ..types import (
    Array,
    Bench,
    Exam,
    Grade,
    LearningCurve,
    LearningPoint,
    Model,
    ModelFactory,
)

TRAINING_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
LEARNING_REPEATS = 3


def training_folds(bench: Bench, exam: Exam, learning_curve: bool) -> Array:
    """检查和判卷使用同一批折号。所有观测都在同一折时，留出这一折就没有组可训。"""
    repeats = max(bench.repeats, LEARNING_REPEATS) if learning_curve else bench.repeats
    folds = fold_numbers(exam.groups, bench.folds, repeats, bench.seed)
    observed = np.unique(exam.rows)
    for repeat, assignment in enumerate(folds):
        fold = assignment[observed[0]]
        if np.all(assignment[observed] == fold):
            curve = repeat >= bench.repeats
            when = "" if exam.time is None else f"时刻 {exam.time}，"
            time = "" if exam.time is None else f" at time {exam.time}"
            raise InputError(
                f"{when}{'学习曲线' if curve else ''}第 {repeat + 1} 轮留出折号 {fold} 后没有带观测的训练组，请调整 folds 或 seed。",
                f"Change folds or seed because holding out fold {fold} in {'learning curve ' if curve else ''}round {repeat + 1}{time} leaves no training groups with observations.",
            )
    return folds


def fresh_models(factories: Mapping[str, ModelFactory]) -> dict[str, ModelFactory]:
    """让同一次判卷或整项研究中的用户工厂共用一份记录，阻止跨折、跨题复用实例。"""
    # 只按身份比较，不要求模型可哈希。实例释放后弱引用自动消失，地址也可以安全复用。
    live: WeakValueDictionary[int, Model] = WeakValueDictionary()
    retained: dict[int, Model] = {}

    def create(factory: ModelFactory) -> Model:
        """少数实例不能被弱引用，直接保留到本次判卷结束，防止隔折复用。"""
        model = factory()
        key = id(model)
        if key in live or key in retained:
            raise InputError(
                "不同折或不同题拿到了同一个模型实例，请让工厂每次创建新模型。",
                "The factory returned the same instance across folds or questions. Create a fresh model each time.",
            )
        try:
            live[key] = model
        except TypeError:
            retained[key] = model
        return model

    return {name: partial(create, factory) for name, factory in factories.items()}


def _forecast(
    exam: Exam, name: str, make_model: ModelFactory, folds: Array, seed: int, fraction: float
) -> tuple[Array, float]:
    """交叉拟合时记录实际训练组数和出错步骤。只把评估组的预测送去计分。"""
    sizes: list[int] = []
    step = ("划分训练组", "splitting training groups")

    class TrackedModel:
        """每折创建一份新模型，记录调用位置，不改变传给模型的数据。"""

        def __init__(self) -> None:
            """创建本折模型，单独标明构造函数出错的情况。"""
            nonlocal step
            step = ("创建模型", "creating the model")
            self.model = make_model()

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """每组所有观测的权重之和是 1，可据此统计每折真正送入训练的组数。"""
            nonlocal step
            step = ("训练（fit）", "training (fit)")
            sizes.append(round(float(weight.sum())))
            self.model.fit(x, y, weight)

        def predict(self, x: Array) -> Array:
            """预测只接收留出组的特征，返回值也由交叉拟合模块检查。"""
            nonlocal step
            step = ("预测（predict）", "predicting (predict)")
            return self.model.predict(x)

    try:
        predictions = cross_fit(exam, TrackedModel, folds, seed, fraction)
    except Exception as exc:
        when = "" if exam.time is None else f"时间点 {exam.time}，"
        time = "" if exam.time is None else f" at time {exam.time}"
        zh, en = (
            (exc.zh, exc.en)
            if isinstance(exc, (InputError, PredictionError))
            else (str(exc), str(exc))
        )
        raise InputError(
            f"{when}模型「{name}」在{step[0]}时出错：{zh}",
            f"Model {name} failed while {step[1]}{time}. {en}",
        ) from exc
    return predictions[exam.graded], fmean(sizes)


def _learning_curve(
    exam: Exam,
    evaluate: Callable[[Mapping[str, Array]], Grade],
    name: str,
    make_model: ModelFactory,
    folds: Array,
    seed: int,
) -> LearningCurve:
    """用同一批留出组比较四档训练量。把 75% 作为基准，直接取出最后两档的配对涨幅。"""
    forecasts: dict[str, Array] = {}
    sizes = {}
    for q in TRAINING_FRACTIONS:
        forecasts[f"{q:.0%}"], sizes[q] = _forecast(exam, name, make_model, folds, seed, q)
    # grade 把第一份当作基准，展示时仍按训练量递增。
    ordered = {"75%": forecasts.pop("75%"), **forecasts}
    paired = evaluate(ordered)
    points = tuple(
        LearningPoint(q, sizes[q], paired.entries[f"{q:.0%}"].score) for q in TRAINING_FRACTIONS
    )
    return LearningCurve(points, paired.entries["100%"].versus_baseline)


def forecasts_for(
    bench: Bench,
    exam: Exam,
    models: Mapping[str, ModelFactory],
    learning_curve: bool,
    evaluate: Callable[[Mapping[str, Array]], Grade],
) -> tuple[dict[str, Array], dict[str, LearningCurve]]:
    """汇合模型的留出预测和逐组交表的预测，只有模型能比较不同训练量。"""
    forecasts: dict[str, Array] = {}
    curves = {}
    if models:
        # 两套判卷使用相同种子，从同一串固定分组的开头取各自需要的重复次数。
        folds = training_folds(bench, exam, learning_curve)
        for name, factory in models.items():
            forecasts[name], _ = _forecast(
                exam, name, factory, folds[: bench.repeats], bench.seed, 1.0
            )
            if learning_curve:
                curves[name] = _learning_curve(
                    exam, evaluate, name, factory, folds[:LEARNING_REPEATS], bench.seed
                )
    forecasts.update({name: f[exam.graded] for name, f in exam.predictions.items()})
    return forecasts, curves
