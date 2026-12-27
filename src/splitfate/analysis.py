"""把每个时间点的试题交给模型和计分模块，汇总为终端和网页共用的成绩单。"""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from itertools import combinations
from math import fsum, isfinite
from platform import python_version
from statistics import fmean
from weakref import WeakValueDictionary

import numpy as np

from .models import CLASSIFIERS, REGRESSORS, PredictionError, cross_fit, fold_numbers
from .shares import (
    SHUFFLES,
    agreement,
    branch_order_p,
    by_class,
    grade,
    largest_share,
    shuffled,
    split_undecided,
)
from .tables import InputError, read_exams
from .types import (
    Array,
    Bench,
    BenchInfo,
    Conclusion,
    Counts,
    Entry,
    Exam,
    Grade,
    GroupResult,
    Interval,
    LearningCurve,
    LearningPoint,
    Model,
    ModelFactory,
    Result,
    Source,
    Study,
    Table,
    TimeResult,
    WarningCode,
)
from .wording import ZERO_TOLERANCE, sparse_outcomes

# 抽样次数、学习曲线的训练比例与重复次数由判卷规则固定，随成绩一起保存。
DRAWS = 2000
_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
_LEARNING_REPEATS = 3
_RESERVED = CLASSIFIERS.keys() | REGRESSORS.keys()


def training_folds(bench: Bench, exam: Exam, learning_curve: bool) -> Array:
    """检查和判卷使用同一批折号。所有观测都在同一折时，留出这一折就没有组可训。"""
    repeats = max(bench.repeats, _LEARNING_REPEATS) if learning_curve else bench.repeats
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


def count_groups(exam: Exam) -> Counts:
    """按读表时确定的评估范围统计组数，供检查命令和成绩单使用。"""
    pairs = sum(len(p) >= 2 for p in exam.branches)
    graded = int(exam.graded.sum())
    return Counts(
        graded=graded,
        training=len(np.unique(exam.rows)),
        pairs=pairs,
        single=len(exam.groups) - pairs,
        unobserved_pairs=pairs - graded,
        unmatched_observations=exam.unmatched_observations,
        ignored_predictions=exam.ignored_predictions,
    )


def _selected(exam: Exam, indices: Array) -> tuple[tuple[Array, ...], tuple[Array, ...] | None]:
    """按同一组序截取分支和对应的方差，供主成绩、学习曲线和全部成对组上限共用。"""
    branches = tuple(exam.branches[i] for i in indices)
    spreads = None if exam.spreads is None else tuple(exam.spreads[i] for i in indices)
    return branches, spreads


def _is_number(label: str) -> bool:
    """识别可读作有限数值的类别名，只提示出题人，不自动改变题型。"""
    try:
        return isfinite(float(label))
    except ValueError:
        return False


def input_warnings(exam: Exam) -> list[WarningCode]:
    """在训练前就能发现的样本量、量纲和列名问题，检查命令与成绩单用同一套判断。"""
    notices: list[WarningCode] = []
    graded = np.flatnonzero(exam.graded)
    if len(graded) < 50:
        notices.append("few_groups")
    branches, spreads = _selected(exam, graded)
    if spreads is None:
        # 每个并列第一的类别都要检查。只有纯属该类的组没有其他结局。
        proportions = np.array([p.mean(axis=0) for p in branches])
        totals = np.array([fsum(col) for col in proportions.T])
        pure = np.count_nonzero(proportions, axis=1) == 1
        common = np.flatnonzero(totals == totals.max())
        rare = min(int(np.count_nonzero(~pure | (proportions[:, k] == 0))) for k in common)
        if rare < 20 or sparse_outcomes(rare, len(graded)):
            notices.append("rare_outcomes")
    elif largest_share(branches, spreads) > 0.25:
        notices.append("dominant_group")
    if len(exam.classes) > 10 and all(map(_is_number, exam.classes)):
        notices.append("numeric_classes")
    return notices


def _conclusion(ceiling: Interval, missed: Interval) -> Conclusion:
    """先排查得分异常高的情况，避免上限接近零时漏掉可能见过答案的模型。"""
    if missed.estimate + 3 * missed.se < -ZERO_TOLERANCE:
        return "above_ceiling"
    if ceiling.low <= ZERO_TOLERANCE:
        return "no_evidence"
    if missed.low > ZERO_TOLERANCE:
        return "room_to_improve"
    return "near_ceiling"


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
    for q in _FRACTIONS:
        forecasts[f"{q:.0%}"], sizes[q] = _forecast(exam, name, make_model, folds, seed, q)
    # grade 把第一份当作基准，展示时仍按训练量递增。
    ordered = {"75%": forecasts.pop("75%"), **forecasts}
    paired = evaluate(ordered)
    points = tuple(LearningPoint(q, sizes[q], paired.entries[f"{q:.0%}"].score) for q in _FRACTIONS)
    return LearningCurve(points, paired.entries["100%"].versus_baseline)


def _groups(
    exam: Exam, graded: Array, forecasts: Mapping[str, Array], scores: Grade
) -> tuple[GroupResult, ...]:
    """把只包含评估组的成绩对应回原试卷，保留全部逐组线索供网页排序和 CSV 导出。"""

    def values(x: Array) -> tuple[float, ...]:
        """逐组文件始终用列表，单个数值也占一项。"""
        return tuple(np.atleast_1d(x))

    return tuple(
        GroupResult(
            group=exam.groups[i],
            branches=dict(zip(exam.branch_names[i], map(values, exam.branches[i]), strict=True)),
            agreement=float(scores.agreements[j]),
            forecasts={name: values(f[j]) for name, f in forecasts.items()},
            clues={name: float(clues[j]) for name, clues in scores.clues.items()},
        )
        for j, i in enumerate(graded)
    )


def _adjusted(
    branches: tuple[Array, ...], names: tuple[tuple[str, ...], ...], seed: int
) -> Interval | None:
    """将评估组按分支名对齐。用比例作单位总量的计数，同时适用于带权结局。"""
    if len(branches) < 20:
        return None
    # 有些题的分支名只在一组内使用。先排除凑不够五组的名字，避免生成巨大的空表。
    counts = Counter(name for group in names for name in group)
    columns = {key: i for i, key in enumerate(sorted(k for k, n in counts.items() if n >= 5))}
    if len(columns) < 2:
        return None
    data = np.zeros((len(names), len(columns), branches[0].shape[1]))
    for i, group in enumerate(names):
        for j, name in enumerate(group):
            if name in columns:
                data[i, columns[name]] = branches[i][j]
    pairs = list(combinations(range(len(columns)), 2))
    return agreement(data, pairs, DRAWS, seed, least=5)[1]


def _timepoint(
    bench: Bench,
    exam: Exam,
    models: Mapping[str, ModelFactory],
    learning_curve: bool,
    sources: Mapping[str, Source],
    walk: str | None,
) -> TimeResult:
    """独立判一个时间点的全部答卷，再用全部成对组补充上限、分支拆分和可交换性检查。"""
    counts = count_groups(exam)
    graded = np.flatnonzero(exam.graded)
    branches, spreads = _selected(exam, graded)
    evaluate = partial(grade, branches, draws=DRAWS, seed=bench.seed, spreads=spreads)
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
                    exam, evaluate, name, factory, folds[:_LEARNING_REPEATS], bench.seed
                )
    forecasts.update({name: f[graded] for name, f in exam.predictions.items()})
    scores = evaluate(forecasts, walk=walk)
    entries = {
        name: Entry(
            score=s.score,
            missed=s.missed,
            versus_baseline=s.versus_baseline,
            versus_walk=s.versus_walk,
            accuracy=s.accuracy,
            typical_error=s.typical_error,
            source="builtin"
            if name in _RESERVED
            else "model"
            if name in models
            else sources.get(name, "predictions"),
            learning_curve=curves.get(name),
            conclusion=_conclusion(scores.ceiling, s.missed),
        )
        for name, s in scores.entries.items()
    }

    pairs = np.flatnonzero([len(p) >= 2 for p in exam.branches])
    names = tuple(exam.branch_names[i] for i in graded)
    classes = by_class(branches, exam.classes, forecasts, DRAWS, bench.seed)
    reported = {c.name for c in classes}
    all_classes = tuple(replace(c, scores={}) for c in classes)
    all_ceiling = scores.ceiling
    if counts.unobserved_pairs:
        all_branches, all_spreads = _selected(exam, pairs)
        all_ceiling = grade(all_branches, {}, DRAWS, bench.seed, all_spreads).ceiling
        all_classes = by_class(all_branches, exam.classes, {}, DRAWS, bench.seed)
    parts = split_undecided(exam, DRAWS, bench.seed)
    notices = input_warnings(exam)
    if exam.records is None:
        notices.append("weighted")
    # 分支记录够多但筛选后只剩一类结局时也无法拆分，不能误报为组数不足。
    elif parts is None:
        # 每个分支都只有一条记录时，本来就没有分支内混合可供拆分。
        sizes = [r.reshape(len(r), -1).sum(axis=1) for r in (exam.records[i] for i in pairs)]
        enough = sum(np.all(s >= 2) for s in sizes) >= 50
        if enough and exam.spreads is not None:
            notices.append("split_unstable")
        elif not enough and any(np.any(s > 1) for s in sizes):
            notices.append("few_replicates")
    p = branch_order_p(exam, bench.seed)
    if p is None:
        notices.append("branch_order_unchecked")
    elif p < 0.01:
        notices.append("branch_order_suspect")

    return TimeResult(
        time=exam.time,
        classes=exam.classes,
        counts=counts,
        ceiling=scores.ceiling,
        undecided=scores.undecided,
        undecided_parts=parts,
        all_pairs_ceiling=all_ceiling,
        by_class=classes,
        all_pairs_by_class=all_classes,
        rare_classes=tuple(label for label in exam.classes if label not in reported),
        adjusted=_adjusted(branches, names, bench.seed) if exam.classes else None,
        shuffled=shuffled(branches, names, bench.seed, spreads),
        typical_errors=scores.typical_errors,
        entries=entries,
        warnings=tuple(notices),
        groups=_groups(exam, graded, forecasts, scores),
    )


def software() -> dict[str, str]:
    """记录运行环境，只有体检或条件对照的研究也要能复算。"""
    return {
        "splitfate": version("splitfate"),
        "python": python_version(),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "scikit-learn": version("scikit-learn"),
    }


def settings(
    task: Bench | Study, learning_curve: bool
) -> dict[str, int | float | bool | str | tuple[float, ...] | None]:
    """研究和单题共用固定的抽样、分组及学习曲线设置。"""
    return {
        "seed": task.seed,
        "folds": task.folds,
        "repeats": task.repeats,
        "draws": DRAWS,
        "permutations": 1000,
        "shuffles": SHUFFLES,
        "learning_curve": learning_curve,
        "fractions": _FRACTIONS,
        "learning_repeats": _LEARNING_REPEATS,
    }


def check_names(names: tuple[str, ...]) -> None:
    """合并答卷前检查重名，逐细胞答卷还要预留校准后的名字。"""
    reserved = _RESERVED | {"walk", "walk_fit"}
    seen = set(reserved)
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise InputError(
                "答卷名称必须是非空字符串，请给每份模型和预测表取一个名字。",
                "Give each model and prediction table a non-empty name.",
            )
        if name in seen:
            other = "内置方法" if name in reserved else "已有答卷"
            conflict = "a built-in model" if name in reserved else "another entry"
            raise InputError(
                f"答卷「{name}」与{other}重名，请换一个名字。",
                f"Choose a different name because {conflict} already uses {name}.",
            )
        seen.add(name)


def run(
    bench: Bench,
    *,
    models: Mapping[str, ModelFactory] | None = None,
    predictions: Mapping[str, Table] | None = None,
    learning_curve: bool = True,
    progress: Callable[[int, int], None] | None = None,
    sources: Mapping[str, Source] | None = None,
    walk: str | None = None,
) -> Result:
    """有观测时自动加入内置模型，没有答卷时只算起点上限。开始判各时间点时可通知调用方当前序号和总数。"""
    models = models or {}
    predictions = predictions or {}
    if models and bench.observations is None:
        raise InputError(
            "没有观测表，模型无法训练和预测，请提供 observations 或直接提交预测表。",
            "Supply observations to train a model or submit a prediction table instead.",
        )
    if walk is not None and walk not in predictions:
        raise InputError(
            f"缺少参照答卷「{walk}」，请提供对应预测表。",
            f"Supply the missing reference prediction table {walk}.",
        )
    sources = sources or {}
    check_names((*models, *(name for name in predictions if sources.get(name) != "walk")))

    exams, inputs = read_exams(bench, predictions)
    builtins = CLASSIFIERS if exams[0].classes else REGRESSORS
    factories = {**builtins, **fresh_models(models)} if bench.observations is not None else {}
    points = []
    for index, exam in enumerate(exams, 1):
        if progress is not None:
            progress(index, len(exams))
        points.append(_timepoint(bench, exam, factories, learning_curve, sources, walk))
    return Result(
        software=software(),
        bench=BenchInfo.from_bench(bench),
        settings=settings(bench, learning_curve),
        inputs=inputs,
        timepoints=tuple(points),
    )
