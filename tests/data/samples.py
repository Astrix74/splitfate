"""给各模块提供能独立使用的试题和成绩单。样例仅有两类、两个分支，每个分支恰好抽两次。"""

from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from platform import python_version

import numpy as np

from splitfate.types import (
    Array,
    BenchInfo,
    Check,
    ClassShare,
    Conclusion,
    ConditionPair,
    Counts,
    Entry,
    Exam,
    GroupResult,
    InputFile,
    Interval,
    LearningCurve,
    LearningPoint,
    QuestionResult,
    Result,
    Shuffled,
    Source,
    Stratum,
    StudyInfo,
    StudyResult,
    TimeResult,
    UndecidedParts,
    Variant,
)

# 两种试抽颜色交替出现，方便核对全体红蓝球的比例。
_GROUPS = tuple(f"bag{i + 1:02d}" for i in range(60))
_SIGNAL = np.arange(len(_GROUPS)) % 2
_DRAWS = 2000


def _forecast(confidence: float) -> Array:
    """根据试抽颜色给出固定置信度的答卷，完全不读取后两轮的结局。"""
    red = np.where(_SIGNAL, confidence, 1 - confidence)
    return np.column_stack((1 - red, red))


def example_exam(time: float | None = None) -> Exam:
    """构造两轮同色、两轮各半、两轮相反的三类袋子。末个时刻刻意增加相反的组。"""
    same = 12 if time == 1.5 else 36
    red = np.zeros((len(_GROUPS), 2), dtype=int)
    red[:same] = 2 * _SIGNAL[:same, None]
    red[same : same + 12] = 1
    red[same + 12 :, 0] = 2 * _SIGNAL[same + 12 :]
    red[same + 12 :, 1] = 2 - red[same + 12 :, 0]
    counts = np.stack((2 - red, red), axis=2)
    return Exam(
        time=time,
        classes=("blue", "red"),
        groups=_GROUPS,
        branches=tuple(counts / 2),
        records=tuple(counts),
        spreads=None,
        branch_names=(("A", "B"),) * len(_GROUPS),
        rows=np.arange(len(_GROUPS)),
        features=_SIGNAL[:, None].astype(float),
        predictions={"跟着试抽猜": _forecast(0.75)},
        graded=np.ones(len(_GROUPS), dtype=bool),
        unmatched_observations=0,
        ignored_predictions={"跟着试抽猜": 0},
    )


def _interval(values: Array) -> Interval:
    """第一项来自原样本，余下各项来自同一批有放回抽样。"""
    low, high = np.quantile(values[1:], [0.025, 0.975])
    return Interval(float(values[0]), float(low), float(high), float(values[1:].std(ddof=1)))


def _point(exam: Exam, *, study: bool = False) -> TimeResult:
    """用两类结局的简式生成可逐组复核的样例，不需要导入判卷或训练模块。"""
    n = len(exam.groups)
    draws = np.random.default_rng(0).integers(n, size=(_DRAWS, n))
    indices = np.vstack((np.arange(n), draws))

    def average(values: Array) -> Array:
        """同时求原样本和每份重抽样本的组均值，保证差值按组配对。"""
        return values[indices].mean(axis=1)

    branches = np.stack(exam.branches)
    agreement = (branches[:, 0] * branches[:, 1]).sum(axis=1)
    y = branches.mean(axis=1)
    red = y[:, 1][indices]
    p = red.mean(axis=1)
    # 两类的方差相等，合起来就是两倍的红球方差。
    total = 2 * (p * (1 - p) + red.var(axis=1, ddof=1) / n)
    undecided = (1 - average(agreement)) / total
    ceiling = 1 - undecided
    # 每轮恰有两颗球。只有一红一蓝时，轮内不一致率才是 1。
    within = average((branches[:, :, 1] == 0.5).mean(axis=1)) / total

    def score(f: Array) -> Array:
        """两类的预测损失是红球指示变量均方误差的两倍。"""
        loss = y[:, 1] * f[:, 0] ** 2 + y[:, 0] * f[:, 1] ** 2
        return np.asarray(1 - 2 * average(loss) / total)

    forecasts = {"logistic": _forecast(0.6), "forest": _forecast(0.7), **exam.predictions}
    if study:
        # 研究样例用不同置信度模拟两条赛道，所有差值都用同一批重抽样计算。
        forecasts.update(walk=_forecast(0.65), walk_fit=_forecast(0.75))
    baseline = score(forecasts["logistic"])
    entries: dict[str, Entry] = {}
    clues = {}
    for name, f in forecasts.items():
        values = score(f)
        source: Source = "predictions" if name in exam.predictions else "builtin"
        if name in ("walk", "walk_fit"):
            source = "walk"
        curve = None
        if source == "builtin":
            # 三折时每折最多用 40 组。用四份预设答卷模拟训练量增加的效果。
            fractions = (0.25, 0.5, 0.75, 1.0)
            scores = [score(_forecast(float(f[0, 0]) - 0.1 * (1 - q))) for q in fractions]
            points = tuple(
                LearningPoint(q, 40 * q, _interval(s))
                for q, s in zip(fractions, scores, strict=True)
            )
            curve = LearningCurve(points, _interval(scores[-1] - scores[-2]))

        # 这批固定样本的结论由下面的区间决定，末个时间点用于展示异常提示。
        conclusion: Conclusion = "room_to_improve" if name == "logistic" else "near_ceiling"
        if exam.time == 1.5:
            conclusion = "above_ceiling"
        entries[name] = Entry(
            source=source,
            score=_interval(values),
            missed=_interval(ceiling - values),
            versus_baseline=_interval(values - baseline),
            versus_walk=_interval(values - score(forecasts["walk_fit"])) if study else None,
            accuracy=float(y[np.arange(n), f.argmax(axis=1)].mean()),
            typical_error=None,
            learning_curve=curve,
            conclusion=conclusion,
        )
        clues[name] = agreement - (f * y).sum(axis=1)

    groups = tuple(
        GroupResult(
            group=group,
            branches=dict(zip(exam.branch_names[i], map(tuple, branches[i]), strict=True)),
            agreement=float(agreement[i]),
            forecasts={name: tuple(f[i]) for name, f in forecasts.items()},
            clues={name: float(c[i]) for name, c in clues.items()},
        )
        for i, group in enumerate(exam.groups)
    )
    # 两类的上限和得分都等于总数。两轮红球比例的样本协方差给出扣除环境差异后的分子。
    x, z = branches[:, 0, 1][indices], branches[:, 1, 1][indices]
    covariance = ((x - x.mean(1, keepdims=True)) * (z - z.mean(1, keepdims=True))).sum(1) / (n - 1)
    reference = (x.var(1, ddof=1) + z.var(1, ddof=1) + (x * (1 - x) + z * (1 - z)).mean(1)) / 2
    classes = tuple(
        ClassShare(
            label,
            int((y[:, k] > 0).sum()),
            0.5,
            _interval(ceiling),
            {name: e.score for name, e in entries.items()},
        )
        for k, label in enumerate(exam.classes)
    )
    # 按蓝球比例排序时第二轮在前。分别重排两轮，直接数红蓝不同色的概率。
    rng = np.random.default_rng(0)
    a, b = (rng.permuted(np.broadcast_to(v[0], (200, n)), axis=1) for v in (z, x))
    mix = (a + b) / 2
    permuted = 1 - (a + b - 2 * a * b).mean(1) / (2 * (0.25 + mix.var(1, ddof=1) / n))
    control = Shuffled(
        float(permuted.mean()),
        float(permuted.std(ddof=1)),
        (1 + int((permuted >= ceiling[0]).sum())) / 201,
    )
    return TimeResult(
        time=exam.time,
        classes=exam.classes,
        counts=Counts(n, n, n, 0, 0, 0, exam.ignored_predictions),
        ceiling=_interval(ceiling),
        undecided=_interval(undecided),
        undecided_parts=UndecidedParts(n, _interval(within), _interval(undecided - within)),
        all_pairs_ceiling=_interval(ceiling),
        by_class=classes,
        all_pairs_by_class=tuple(
            ClassShare(c.name, c.groups, c.share, c.ceiling, {}) for c in classes
        ),
        rare_classes=(),
        adjusted=_interval(covariance / reference),
        shuffled=control,
        typical_errors=None,
        entries=entries,
        warnings=(),
        groups=groups,
    )


def _result(times: tuple[float | None, ...]) -> Result:
    """为同一批模拟观测组装复现信息。结局和答卷直接用内存数组，只有观测表按 CSV 计算指纹。"""
    observations = "group,saw_red\n" + "".join(
        f"{group},{red}\n" for group, red in zip(_GROUPS, _SIGNAL, strict=True)
    )
    return Result(
        software={
            "splitfate": version("splitfate"),
            "python": python_version(),
            "numpy": np.__version__,
            "scipy": version("scipy"),
            "scikit-learn": version("scikit-learn"),
        },
        bench=BenchInfo(
            name="试抽一颗球",
            question="只看试抽的颜色，能预测下一颗球的颜色吗？",
            same_start="同一个袋子分两轮抽取。",
            shared="两轮共用同一个袋子，袋内的红蓝球比例不变。",
            source="程序构造的成绩单样例",
            license="Apache-2.0",
            unit=None,
        ),
        settings={
            "seed": 0,
            "folds": 3,
            "repeats": 1,
            "draws": _DRAWS,
            "permutations": 1000,
            "shuffles": 200,
            "learning_curve": True,
            "fractions": (0.25, 0.5, 0.75, 1.0),
            "learning_repeats": 3,
        },
        inputs=(
            InputFile("observations.csv", sha256(observations.encode()).hexdigest(), len(_GROUPS)),
        ),
        timepoints=tuple(_point(example_exam(t)) for t in times),
    )


def single_result() -> Result:
    """单时间点样例含三份答卷、两条学习曲线和完整的分支拆分。"""
    return _result((None,))


def multi_result() -> Result:
    """第二个时刻的上限和部分得分为负，起点决定不了的部分大于 1。"""
    return _result((0.0, 1.5))


def study_result() -> StudyResult:
    """手写一项两道题的模拟研究。用红蓝两类的抽样结果模拟两种血细胞，另一题比较两种培养条件。"""
    base = single_result()
    exam = replace(
        example_exam(),
        classes=("粒细胞", "红细胞"),
        groups=tuple(f"clone{i:02}" for i in range(1, 61)),
        predictions={},
        ignored_predictions={},
    )
    point = _point(exam, study=True)
    study = StudyInfo(
        "模拟血细胞",
        "同一个祖先的后代算一个克隆。",
        "模拟数据",
        "Apache-2.0",
        600,
        len(exam.groups),
        (2, 6),
    )
    result = replace(
        base,
        bench=BenchInfo(
            "模拟血细胞 · 成熟类型",
            "只看第 2 天的细胞，能预测第 6 天的成熟类型吗？",
            study.same_start,
            "两个孔的细胞在分开前一起培养。",
            study.source,
            study.license,
            None,
        ),
        timepoints=(point,),
    )
    # 只给达到组数门槛的层和条件对设置成绩，便于查出把缺测显示成零的错误。
    scores = {key: entry.score for key, entry in point.entries.items()}
    fate = QuestionResult(
        "fate",
        "成熟类型",
        result,
        strata=(
            Stratum("start_cells", "1", 48, point.ceiling, scores),
            Stratum("start_cells", "2", 12, None, {}),
            Stratum("batch", "A", 30, point.ceiling, scores),
            Stratum("batch", "B", 30, point.ceiling, scores),
        ),
        variants=(
            Variant("min2", 60, point.ceiling),
            Variant("min5", 0, None),
            Variant("split_batch", 60, point.ceiling),
        ),
    )
    compare = QuestionResult(
        "conditions",
        "培养条件",
        None,
        conditions=(
            ConditionPair("标准", "标准", 60, point.adjusted),
            ConditionPair("标准", "加因子", 30, point.ceiling),
            ConditionPair("加因子", "加因子", 11, None),
        ),
    )
    checks = (
        Check("similarity", "skip", day=2, values={"pairs": 12}),
        Check(
            "similarity", "pass", day=6, values={"pairs": 120, "probability": 0.71, "p": 1 / 201}
        ),
        Check("libraries", "pass", values={"checked": 2}),
        Check("collisions", "pass", question="fate", values={"phi": 0.02}),
        Check("collisions", "pass", question="conditions", values={"phi": 0.03}),
    )
    return StudyResult(
        study, base.software, base.settings, base.inputs, checks, {}, (fate, compare)
    )


def large_study_result() -> StudyResult:
    """用六道题、六份答卷和十类检验长名称与混排。故意逆序提供份额，最高分随类型变化。"""
    study = study_result()
    fate = study.questions[0]
    result = fate.result
    point = result.timepoints[0]
    entries = dict(point.entries)
    for key in ("预测方法", "预测方法_fit"):
        entries[key] = replace(entries["walk"], source="fates")
    scores = {name: e.score for name, e in entries.items()}
    layers = tuple(replace(s, scores=scores if s.ceiling else {}) for s in fate.strata)
    classes = tuple(
        replace(
            point.by_class[0],
            name=f"类型-{i:02}",
            share=i / 55,
            scores={**scores, "forest": point.ceiling} if i == 10 else scores,
        )
        for i in range(1, 11)
    )

    # 将原来的每类平均拆成五个标签，分支与答卷的概率向量同步扩展到十列。
    def expand(values: tuple[float, ...]) -> tuple[float, ...]:
        """为排版样例补齐十个概率列，保持每行总和不变。"""
        return tuple(p / 5 for p in values for _ in range(5))

    groups = tuple(
        replace(
            g,
            branches={name: expand(values) for name, values in g.branches.items()},
            forecasts={
                name: expand(g.forecasts.get(name, g.forecasts["walk"])) for name in entries
            },
            clues={name: g.clues.get(name, g.clues["walk"]) for name in entries},
        )
        for g in point.groups
    )
    point = replace(
        point,
        entries=entries,
        by_class=classes,
        classes=tuple(c.name for c in classes),
        all_pairs_by_class=tuple(replace(c, scores={}) for c in classes),
        groups=groups,
    )
    questions = tuple(
        replace(
            fate,
            key=f"fate_{i}",
            name=f"成熟类型，第 {i} 天",
            result=replace(
                result,
                bench=replace(
                    result.bench,
                    name=f"{study.study.name} · 成熟类型，第 {i} 天",
                    question=f"只看第 2 天的细胞，能预测第 {i} 天的成熟类型吗？",
                ),
                timepoints=(point,),
            ),
            strata=layers,
        )
        for i in range(4, 10)
    )
    checks = tuple(c for c in study.checks if c.question is None) + tuple(
        replace(study.checks[-2], question=q.key) for q in questions
    )
    return replace(
        study,
        study=replace(study.study, days=(2, 4, 5, 6, 7, 8, 9)),
        questions=questions,
        checks=checks,
    )
