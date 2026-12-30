"""把试题交给模型和计分模块，汇总为终端和网页共用的成绩单。"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from itertools import combinations
from platform import python_version

import numpy as np

from ..data.tables import read_exam
from ..errors import InputError
from ..models.baselines import CLASSIFIERS, REGRESSORS, SHARED_CLASSIFIERS, SHARED_REGRESSORS
from ..scoring.breakdown import by_class, split_undecided
from ..scoring.controls import SHUFFLES, agreement, branch_order_p, shuffled
from ..scoring.rules import classify_score
from ..scoring.shares import grade
from ..types import (
    Array,
    Bench,
    BenchInfo,
    CloneResult,
    Entry,
    Exam,
    Grade,
    InputFile,
    Interval,
    LearningCurve,
    ModelFactory,
    Result,
    Source,
    Study,
    Table,
    UndecidedParts,
    WarningCode,
)
from .forecasts import (
    LEARNING_REPEATS,
    TRAINING_FRACTIONS,
    forecasts_for,
    fresh_models,
)
from .inputs import count_clones, input_warnings, selected_branches

# 抽样次数、学习曲线的训练比例与重复次数由判卷规则固定，随成绩一起保存。
DRAWS = 2000
_RESERVED = (
    CLASSIFIERS.keys() | REGRESSORS.keys() | SHARED_CLASSIFIERS.keys() | SHARED_REGRESSORS.keys()
)


def _clones(
    exam: Exam, graded: Array, forecasts: Mapping[str, Array], scores: Grade
) -> tuple[CloneResult, ...]:
    """把只包含评估克隆的成绩对应回原试卷，保留全部逐克隆线索供网页排序和 CSV 导出。"""

    def values(x: Array) -> tuple[float, ...]:
        """逐克隆文件始终用列表，单个数值也占一项。"""
        return tuple(np.atleast_1d(x))

    return tuple(
        CloneResult(
            clone=exam.clones[i],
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
    """将评估克隆按分支名对齐。用比例作单位总量的计数，同时适用于带权结局。"""
    if len(branches) < 20:
        return None
    # 有些题的分支名只在一个克隆内使用。先排除凑不够五个克隆的名字，避免生成巨大的空表。
    counts = Counter(name for clone in names for name in clone)
    columns = {key: i for i, key in enumerate(sorted(k for k, n in counts.items() if n >= 5))}
    if len(columns) < 2:
        return None
    data = np.zeros((len(names), len(columns), branches[0].shape[1]))
    for i, clone in enumerate(names):
        for j, name in enumerate(clone):
            if name in columns:
                data[i, columns[name]] = branches[i][j]
    pairs = list(combinations(range(len(columns)), 2))
    return agreement(data, pairs, DRAWS, seed, least=5)[1]


def _entries(
    scores: Grade,
    models: Mapping[str, ModelFactory],
    sources: Mapping[str, Source],
    curves: Mapping[str, LearningCurve],
) -> dict[str, Entry]:
    """按交卷顺序为每份得分附上来源、学习曲线和结论。"""
    return {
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
            conclusion=classify_score(scores.ceiling, s.missed),
        )
        for name, s in scores.entries.items()
    }


def _warnings(
    exam: Exam, pairs: Array, parts: UndecidedParts | None, seed: int
) -> tuple[WarningCode, ...]:
    """合并输入检查、分支拆分与交换性检验产生的提醒。"""
    notices = input_warnings(exam)
    if exam.records is None:
        notices.append("weighted")
    # 分支记录够多但筛选后只剩一类结局时也无法拆分，不能误报为克隆数不足。
    elif parts is None:
        # 每个分支都只有一条记录时，本来就没有分支内混合可供拆分。
        sizes = [r.reshape(len(r), -1).sum(axis=1) for r in (exam.records[i] for i in pairs)]
        enough = sum(np.all(s >= 2) for s in sizes) >= 50
        if enough and exam.spreads is not None:
            notices.append("split_unstable")
        elif not enough and any(np.any(s > 1) for s in sizes):
            notices.append("few_replicates")
    p = branch_order_p(exam, seed)
    if p is None:
        notices.append("branch_order_unchecked")
    elif p < 0.01:
        notices.append("branch_order_suspect")

    return tuple(notices)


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
        "fractions": TRAINING_FRACTIONS,
        "learning_repeats": LEARNING_REPEATS,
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
    shared_scale: bool = False,
) -> Result:
    """有观测时自动加入内置模型，没有答卷时只算起点上限。"""
    models = models or {}
    predictions = predictions or {}
    if models and bench.observations is None:
        raise InputError(
            "没有观测表，模型无法训练和预测，请提供 observations 或直接提交预测表。",
            "Supply observations to train a model or submit a prediction table instead.",
        )
    check_names((*models, *predictions))
    exam, inputs = read_exam(bench, predictions)
    return grade_exam(bench, exam, inputs, models, learning_curve, {}, shared_scale=shared_scale)


def grade_exam(
    bench: Bench,
    exam: Exam,
    inputs: tuple[InputFile, ...],
    models: Mapping[str, ModelFactory],
    learning_curve: bool,
    sources: Mapping[str, Source],
    *,
    shared_scale: bool = False,
) -> Result:
    """使用一份已对齐的试卷。只有研究内部生成的校准游走可作为第二参照。"""
    walk = "walk_fit" if sources.get("walk_fit") == "walk" else None
    if walk and walk not in exam.predictions:
        raise InputError(f"缺少参照答卷「{walk}」。", f"Missing reference prediction {walk}.")
    check_names(
        (
            *models,
            *(
                name
                for name in exam.predictions
                if not (name in ("walk", "walk_fit") and sources.get(name) == "walk")
            ),
        )
    )
    factories: dict[str, ModelFactory] = {}
    if bench.observations is not None:
        factories.update(CLASSIFIERS if exam.classes else REGRESSORS)
        if shared_scale:
            factories.update(SHARED_CLASSIFIERS if exam.classes else SHARED_REGRESSORS)
        factories.update(fresh_models(models))
    counts = count_clones(exam)
    graded = np.flatnonzero(exam.graded)
    branches, spreads = selected_branches(exam, graded)
    evaluate = partial(grade, branches, draws=DRAWS, seed=bench.seed, spreads=spreads)
    forecasts, curves = forecasts_for(bench, exam, factories, learning_curve, evaluate)
    scores = evaluate(forecasts, walk=walk)
    pairs = np.flatnonzero([len(p) >= 2 for p in exam.branches])
    names = tuple(exam.branch_names[i] for i in graded)
    classes = by_class(branches, exam.classes, forecasts, DRAWS, bench.seed)
    reported = {c.name for c in classes}
    all_classes = tuple(replace(c, scores={}) for c in classes)
    all_ceiling = scores.ceiling
    if counts.unobserved_pairs:
        all_branches, all_spreads = selected_branches(exam, pairs)
        all_ceiling = grade(all_branches, {}, DRAWS, bench.seed, all_spreads).ceiling
        all_classes = by_class(all_branches, exam.classes, {}, DRAWS, bench.seed)
    parts = split_undecided(exam, DRAWS, bench.seed)
    return Result(
        software=software(),
        bench=BenchInfo.from_bench(bench),
        settings=settings(bench, learning_curve),
        inputs=inputs,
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
        entries=_entries(scores, factories, sources, curves),
        warnings=_warnings(exam, pairs, parts, bench.seed),
        clones=_clones(exam, graded, forecasts, scores),
    )
