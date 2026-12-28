"""先给谱系研究做体检，再逐题判卷，最后用同一批预测查看不同克隆和筛法的结果。"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np

from ..data.bench import make_bench, read_fates, start_cells
from ..data.tables import read_exams
from ..errors import InputError
from ..models.baselines import CLASSIFIERS, cross_fit
from ..models.walk import fate_probabilities
from ..types import (
    Array,
    Bench,
    Cells,
    Exam,
    InputFile,
    ModelFactory,
    Question,
    QuestionResult,
    Source,
    Study,
    StudyInfo,
    StudyResult,
    Table,
)
from .analysis import check_names, run, settings, software
from .checks import inspect
from .comparisons import compare_conditions, score_strata, score_variants
from .forecasts import fresh_models, training_folds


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


def warn_coordinates(study: Study, question: Question) -> bool:
    """体检和判卷按题判断坐标是否可能带入结局，条件对照和只算上限的题不使用特征打分。"""
    return bool(question.start_days) and not question.repeat and study.coordinates in (None, "all")


def _fate_answers(
    study: Study,
    question: Question,
    exam: Exam,
    bench: Bench,
    fates: Mapping[str, Table],
    walk: bool,
    learning_curve: bool,
    inputs: list[InputFile],
) -> tuple[dict[str, Table], dict[str, Source], bool]:
    """把游走和逐细胞答卷按相同折号校准，返回两套预测、来源及游走是否缺少数据。"""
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

    return answers, sources, unavailable


def _score(
    study: Study,
    question: Question,
    bench: Bench,
    models: Mapping[str, ModelFactory],
    predictions: Mapping[str, Table],
    fates: Mapping[str, Table],
    walk: bool,
    learning_curve: bool,
) -> QuestionResult:
    """把游走和逐细胞命运转成普通预测表，连同其他答卷交给同一道题判分。"""
    (exam,), _ = read_exams(bench, {})
    inputs = list(study.inputs)
    answers, sources, unavailable = _fate_answers(
        study, question, exam, bench, fates, walk, learning_curve, inputs
    )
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
    result = replace(
        result, inputs=tuple(dict.fromkeys((*inputs, *result.inputs))), timepoints=(point,)
    )
    return QuestionResult(
        question.key,
        question.name,
        result,
        strata=score_strata(study, question, exam, point),
        variants=score_variants(bench, exam),
        branch=question.branch,
    )


def _select_questions(
    study: Study,
    questions: Sequence[str] | None,
    models: Mapping[str, ModelFactory],
    predictions: Mapping[str, Table],
    fates: Mapping[str, Table],
) -> tuple[Question, ...]:
    """按研究中的顺序选题，确认每种交卷方式都有明确的目标。"""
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
    return selected


def _study_info(study: Study) -> StudyInfo:
    """按整张谱系表统计细胞、克隆和采样日，保留研究说明与来源。"""
    cells = study.cells
    return StudyInfo(
        study.name,
        study.same_start,
        study.source,
        study.license,
        len(cells.cell),
        len(set(cells.clone.tolist()) - {""}),
        tuple(map(float, np.unique(cells.day))),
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
    models, predictions, fates = models or {}, predictions or {}, fates or {}
    selected = _select_questions(study, questions, models, predictions, fates)
    # 直接构造的 Study 也先核对列名、日期和放行理由，再把所选题目交给体检。
    benches = [make_bench(study, q) for q in selected]
    checks = inspect(replace(study, questions=selected))
    info = _study_info(study)
    results = []
    inputs = list(study.inputs)
    if not any(c.status == "stop" and c.code not in study.accepted for c in checks):
        # 不同题的克隆名单可能不同。即使种子相同，上一题的训练组也可能在下一题被留出。
        models = fresh_models(models)
        for index, (q, bench) in enumerate(zip(selected, benches, strict=True), 1):
            if progress:
                progress(index, len(selected), q.name)
            if q.repeat:
                results.append(
                    QuestionResult(q.key, q.name, None, conditions=compare_conditions(bench))
                )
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
