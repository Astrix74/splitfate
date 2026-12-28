"""先给谱系研究做体检，再逐题判卷，最后用同一批预测查看不同克隆和筛法的结果。"""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import combinations, combinations_with_replacement
from typing import cast

import numpy as np

from .analysis import DRAWS, check_names, fresh_models, run, settings, software, training_folds
from .cells import make_bench, read_fates, start_cells
from .checks import inspect
from .models import CLASSIFIERS, cross_fit
from .shares import agreement, grade
from .tables import InputError, read_exams
from .types import (
    Array,
    Bench,
    Cells,
    ConditionPair,
    Exam,
    Grade,
    ModelFactory,
    Question,
    QuestionResult,
    Source,
    Stratum,
    Study,
    StudyInfo,
    StudyResult,
    Table,
    TimeResult,
    Variant,
    VariantRule,
)
from .walk import fate_probabilities


def _walk(cells: Cells, question: Question, classes: tuple[str, ...]) -> Array | None:
    """在取特征时就排除带条码的晚期细胞。建图用全部早期细胞，交卷只取有条码的观测行。"""
    early = np.flatnonzero(np.isin(cells.day, question.start_days))
    late = np.flatnonzero((cells.clone == "") & np.isin(cells.day, question.fate_days))
    labels = {name: k for k, name in enumerate(classes)}
    outcome = np.array([labels.get(name, -1) for name in cells.type[late]], dtype=int)
    if not np.any(outcome >= 0):
        return None
    assert cells.features is not None
    features = cells.features[np.concatenate((early, late))]
    probabilities = fate_probabilities(
        features, np.arange(len(early)), np.arange(len(early), len(features)), outcome, classes
    )
    return np.asarray(probabilities[cells.clone[early] != ""])


def _calibrate(
    exam: Exam, clones: Array, probabilities: Array, folds: Array, seed: int
) -> tuple[Table, Table]:
    """对齐有结局的克隆，分别交出组平均和按原折号校准的预测。单分支组也参与校准训练。"""
    # 命运表沿用谱系表行序，试卷按组排序且不含只有观测的克隆。组内再按概率排序，固定求和顺序。
    used = np.isin(clones, exam.groups)
    p = probabilities[used]
    order = np.lexsort((*p.T[::-1], clones[used]))
    p = p[order]
    sizes = np.bincount(exam.rows, minlength=len(exam.groups))
    graded = np.flatnonzero(exam.graded)
    totals = np.zeros((len(exam.groups), len(exam.classes)))
    np.add.at(totals, exam.rows, p)
    means = totals[graded] / sizes[graded, None]
    # 用每条观测的对数概率拟合，不能先把同一克隆的细胞平均。
    calibrated = cross_fit(
        replace(exam, features=np.log(p + 1e-6)), CLASSIFIERS["logistic"], folds, seed
    )

    def table(values: Array) -> Table:
        """只交评估组，列名和列序取自整张结局表。"""
        return {
            "group": np.asarray(exam.groups)[graded],
            **dict(zip(exam.classes, values.T, strict=True)),
        }

    return table(means), table(calibrated[graded])


def _votes(study: Study, question: Question, column: str) -> dict[str, str]:
    """按早期细胞数分档，或用克隆全部细胞的非空取值投票。没有有效票的克隆不进入这一列的分层。"""
    cells = study.cells
    if column == "start_cells":
        counts = Counter(cells.clone[np.isin(cells.day, question.start_days)].tolist())
        return {g: str(n) if n < 3 else "3+" for g, n in counts.items()}
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for clone, label in zip(cells.clone.tolist(), cells.columns[column].tolist(), strict=True):
        if clone and label:
            votes[clone][label] += 1
    return {g: min(v, key=lambda label: (-v[label], label)) for g, v in votes.items()}


def _subset(
    branches: Sequence[Array],
    spreads: Sequence[Array] | None,
    seed: int,
    forecasts: Mapping[str, Array],
) -> Grade | None:
    """只在这一批组上重算总变异和误差范围。组数不够或结局完全相同的子集只报组数。"""
    if len(branches) < 20:
        return None
    values = np.concatenate(branches)
    if spreads is None:
        if np.count_nonzero(values.sum(axis=0)) < 2:
            return None
    elif np.ptp(values) == 0 and not np.any(np.concatenate(spreads)):
        return None
    return grade(branches, forecasts, DRAWS, seed, spreads)


def _strata(study: Study, question: Question, exam: Exam, point: TimeResult) -> tuple[Stratum, ...]:
    """从主成绩取回各份答卷的留出预测，按每层自己的上限和总变异计分。"""
    result = []
    graded = np.flatnonzero(exam.graded)
    for column in question.strata:
        labels = _votes(study, question, column)
        levels: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(point.groups):
            if row.group in labels:
                levels[labels[row.group]].append(i)
        for value, rows in sorted(levels.items()):
            forecasts = {}
            for name in point.entries:
                f = np.array([point.groups[i].forecasts[name] for i in rows])
                forecasts[name] = f if exam.classes else f[:, 0]
            indices = graded[rows]
            branches = [exam.branches[i] for i in indices]
            spreads = None if exam.spreads is None else [exam.spreads[i] for i in indices]
            scores = _subset(branches, spreads, study.seed, forecasts)
            result.append(
                Stratum(
                    column,
                    value,
                    len(rows),
                    scores.ceiling if scores else None,
                    {name: entry.score for name, entry in scores.entries.items()} if scores else {},
                )
            )
    return tuple(result)


def _variants(bench: Bench, exam: Exam) -> tuple[Variant, ...]:
    """在全部成对组上先筛分支再筛克隆。拆分批次时也从原始结局逐条重新汇总。"""
    result = []
    assert exam.records is not None
    sizes = [r.reshape(len(r), -1).sum(axis=1) for r in exam.records]
    limits: tuple[tuple[VariantRule, int], ...] = (("min2", 2), ("min5", 5))
    for rule, minimum in limits:
        masks = [n >= minimum for n in sizes]
        selected = [i for i, mask in enumerate(masks) if mask.sum() >= 2]
        branches = tuple(exam.branches[i][masks[i]] for i in selected)
        spreads = None
        if exam.spreads is not None:
            spreads = tuple(exam.spreads[i][masks[i]] for i in selected)
        scores = _subset(branches, spreads, bench.seed, {})
        result.append(Variant(rule, len(selected), scores.ceiling if scores else None))

    outcomes = cast(dict[str, Array], bench.outcomes)
    if "batch" in outcomes:
        result.append(_by_batch(bench, outcomes))
    return tuple(result)


def _by_batch(bench: Bench, outcomes: dict[str, Array]) -> Variant:
    """用克隆与批次的二元组重新编号。按二元组排序，保持抽样次序与原始行序无关。"""
    pairs = list(zip(outcomes["group"], outcomes["batch"], strict=True))
    wells: dict[tuple[str, str], set[str]] = defaultdict(set)
    for pair, branch in zip(pairs, outcomes["branch"], strict=True):
        wells[pair].add(branch)
    paired = sorted(pair for pair, names in wells.items() if len(names) >= 2)
    n = len(paired)
    if n < 20:
        return Variant("split_batch", n, None)
    # 补零使字符串组号和整数下标的排序一致，避免分隔符恰好也出现在某个克隆名里。
    ids = {pair: str(i).zfill(len(str(n))) for i, pair in enumerate(paired)}
    used = np.array([pair in ids for pair in pairs])
    key = "outcome" if "outcome" in outcomes else "value"
    values = outcomes[key][used]
    if np.all(values == values[0]):
        return Variant("split_batch", n, None)
    data = {
        "group": [ids[pair] for pair in pairs if pair in ids],
        "branch": outcomes["branch"][used],
        key: values,
    }
    (exam,), _ = read_exams(replace(bench, observations=None, outcomes=data), {})
    scores = grade(exam.branches, {}, DRAWS, bench.seed, exam.spreads)
    return Variant("split_batch", n, scores.ceiling)


def _conditions(bench: Bench) -> tuple[ConditionPair, ...]:
    """同条件内逐对比较重复。跨条件时把记录相加，使每个细胞在自己的条件内等权。"""
    data = cast(dict[str, Array], bench.outcomes)
    clones, rows = np.unique(data["group"], return_inverse=True)
    conditions, columns = np.unique(data["branch"], return_inverse=True)
    classes, labels = np.unique(data["outcome"], return_inverse=True)
    totals = np.zeros((len(clones), len(conditions), len(classes)), dtype=int)
    np.add.at(totals, (rows, columns, labels), 1)
    present = totals.sum(axis=2) > 0
    result = []
    for a, b in combinations_with_replacement(range(len(conditions)), 2):
        if a == b:
            selected = columns == a
            # 一个重复连五条记录都没有，必然找不到五个共同克隆。
            names, sizes = np.unique(data["repeat"][selected], return_counts=True)
            selected &= np.isin(data["repeat"], names[sizes >= 5])
            repeats, index = np.unique(data["repeat"][selected], return_inverse=True)
            counts = np.zeros((len(clones), len(repeats), len(classes)), dtype=int)
            np.add.at(counts, (rows[selected], index, labels[selected]), 1)
            pairs = list(combinations(range(len(repeats)), 2))
            groups, score = agreement(counts, pairs, DRAWS, bench.seed, least=5)
        else:
            # 只有一个共同克隆时无法计算碰巧一致的概率，表里仍要列出这个克隆数。
            groups = int(np.count_nonzero(present[:, a] & present[:, b]))
            score = None
            if groups >= 20:
                _, score = agreement(totals, [(a, b)], DRAWS, bench.seed, least=20)
        result.append(ConditionPair(str(conditions[a]), str(conditions[b]), groups, score))
    return tuple(result)


def warn_coordinates(study: Study, question: Question) -> bool:
    """体检和判卷按题判断坐标是否可能带入结局，条件对照和只算上限的题不使用特征打分。"""
    return bool(question.start_days) and not question.repeat and study.coordinates in (None, "all")


def _score(
    study: Study,
    question: Question,
    bench: Bench,
    models: Mapping[str, ModelFactory],
    predictions: Mapping[str, Table],
    fates: Mapping[str, Table],
    walk: bool,
    learning_curve: bool,
    poor_mixing: bool,
) -> QuestionResult:
    """把游走和逐细胞命运转成普通预测表，连同其他答卷交给同一道题判分。"""
    (exam,), _ = read_exams(bench, {})
    inputs = list(study.inputs)
    sources: dict[str, Source] = {}
    answers: dict[str, Table] = {}
    unavailable = False
    if fates or (walk and question.start_days and exam.classes):
        folds = training_folds(bench, exam, learning_curve)[: bench.repeats]
        clones = study.cells.clone[start_cells(study, question)]

        def submit(name: str, probabilities: Array, source: Source) -> None:
            """原始与校准答卷并列，并保留二者共同的来源。"""
            fitted = name + "_fit"
            answers[name], answers[fitted] = _calibrate(
                exam, clones, probabilities, folds, study.seed
            )
            sources[name] = sources[fitted] = source

        if walk:
            probabilities = _walk(study.cells, question, exam.classes)
            if probabilities is None:
                unavailable = True
            else:
                submit("walk", probabilities, "walk")
        for name, table in fates.items():
            submit(name, read_fates(table, study, question, inputs), "fates")

    result = run(
        bench,
        models=models,
        predictions={**answers, **predictions},
        learning_curve=learning_curve,
        sources=sources,
        walk="walk_fit" if "walk_fit" in answers else None,
    )
    point = result.timepoints[0]
    if warn_coordinates(study, question):
        point = replace(point, warnings=(*point.warnings, "coordinate_leakage"))
    if unavailable:
        point = replace(point, warnings=(*point.warnings, "walk_unavailable"))
    # answers 只含实际交卷的随机游走和逐细胞命运表，普通预测表不推断其信息来源。
    if poor_mixing and answers:
        point = replace(point, warnings=(*point.warnings, "poor_mixing"))
    result = replace(
        result, inputs=tuple(dict.fromkeys((*inputs, *result.inputs))), timepoints=(point,)
    )
    return QuestionResult(
        question.key,
        question.name,
        result,
        strata=_strata(study, question, exam, point),
        variants=_variants(bench, exam),
        branch=question.branch,
    )


def run_study(
    study: Study,
    questions: Sequence[str] | None = None,
    models: Mapping[str, ModelFactory] | None = None,
    predictions: Mapping[str, Table] | None = None,
    fates: Mapping[str, Table] | None = None,
    walk: bool = True,
    learning_curve: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
) -> StudyResult:
    """先体检再依次计算选中的题。未放行的停止项只返回体检结果，不训练任何模型。"""
    if isinstance(questions, str):
        questions = (questions,)
    requested = set(questions) if questions is not None else {q.key for q in study.questions}
    selected = tuple(q for q in study.questions if q.key in requested)
    unknown = requested - {q.key for q in selected}
    if not selected or unknown:
        choices = ", ".join(q.key for q in study.questions)
        raise InputError(
            f"请核对题目短名 {', '.join(sorted(unknown))}，可选题目为 {choices}。",
            f"Check question keys {', '.join(sorted(unknown))}. Choose from {choices}.",
        )
    models, predictions, fates = models or {}, predictions or {}, fates or {}
    if (predictions or fates) and (len(selected) != 1 or selected[0].repeat):
        raise InputError(
            "预测表和命运表只能交给一道题，请选定一道不比较条件的题。",
            "Select one question without a condition comparison for prediction or fate tables.",
        )
    if fates and (not selected[0].start_days or selected[0].outcome != "type"):
        raise InputError(
            "逐细胞命运表只用于有 start_days 的类型预测题。",
            "Use a cell fate table for a type prediction question with start_days.",
        )
    if models and not any(q.start_days and not q.repeat for q in selected):
        raise InputError(
            "模型需要早期观测，请选择有 start_days 的预测题。",
            "Choose a prediction question with start_days to train models.",
        )
    check_names((*models, *predictions, *fates, *(f"{name}_fit" for name in fates)))
    # 直接构造的 Study 也先核对列名、日期和放行理由，再把所选题目交给体检。
    benches = [make_bench(study, q) for q in selected]
    checks = inspect(replace(study, questions=selected))
    poor_mixing = {c.question for c in checks if c.code == "mixing" and c.status == "warn"}
    cells = study.cells
    info = StudyInfo(
        study.name,
        study.same_start,
        study.source,
        study.license,
        len(cells.cell),
        len(set(cells.clone.tolist()) - {""}),
        tuple(map(float, np.unique(cells.day))),
    )
    results = []
    inputs = list(study.inputs)
    if not any(c.status == "stop" and c.code not in study.accepted for c in checks):
        # 不同题的克隆名单可能不同。即使种子相同，上一题的训练组也可能在下一题被留出。
        models = fresh_models(models)
        for index, (q, bench) in enumerate(zip(selected, benches, strict=True), 1):
            if progress:
                progress(index, len(selected), q.name)
            if q.repeat:
                results.append(QuestionResult(q.key, q.name, None, conditions=_conditions(bench)))
            else:
                answer = _score(
                    study,
                    q,
                    bench,
                    models if q.start_days else {},
                    predictions,
                    fates,
                    walk,
                    learning_curve,
                    poor_mixing=q.key in poor_mixing,
                )
                assert answer.result is not None
                inputs.extend(answer.result.inputs)
                results.append(answer)
    return StudyResult(
        info,
        software(),
        {**settings(study, learning_curve), "walk": walk},
        tuple(dict.fromkeys(inputs)),
        checks,
        study.accepted,
        tuple(results),
    )
