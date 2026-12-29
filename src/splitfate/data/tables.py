"""先检查试题配置与输入表，再按克隆对齐分支、观测和答卷，供判卷和分组共用。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..errors import InputError, Location
from ..types import Array, Bench, Exam, InputFile, Table
from .bench import StudyObservations
from .config import check_bench
from .outcomes import (
    Outcomes,
    branch_moments,
    check_magnitude,
    class_proportions,
    numeric_limit,
    read_outcomes,
)
from .predictions import cell_predictions
from .sheets import Sheet, check_spelling, read_sheet

# 只按特征排序。细胞编号跟随原行，同特征时保持观测表行序。
type _Observation = tuple[tuple[float, ...], str | int]


@dataclass
class _Observations:
    """保留观测表名，缺少成对克隆的观测时提示核对该表。"""

    name: Location
    clones: dict[str, list[_Observation]]


def _observations(table: Sheet, numeric: bool, cells: Array | None) -> _Observations:
    """按原列序读取数值特征，每个克隆内按特征值排序。"""
    forbidden = ("branch", "outcome", "weight") + (("value",) if numeric else ())
    check_spelling(table.header, table.columns, (*forbidden, "time"), features=True)
    features = [name for name in table.columns if name != "clone"]
    for column in features:
        if column in forbidden:
            raise InputError(
                f"{table.header.zh}，观测表含结局表的 {column} 列，模型会看到答案，请删除这列。",
                f"Remove the outcome field {column} from the observations in {table.header.en} so the model cannot see answers.",
            )
    if not features:
        raise InputError(
            f"{table.header.zh}，只有 clone 列，请添加至少一列数值特征。",
            f"Add at least one numeric feature to {table.header.en}, which contains only clone.",
        )
    observations: dict[str, list[_Observation]] = {}
    for i, row in enumerate(table.rows):
        clone = row.label("clone")
        cell = i + 1 if cells is None else str(cells[i])
        observations.setdefault(clone, []).append((tuple(row.number(c) for c in features), cell))
    for values in observations.values():
        values.sort(key=lambda pair: pair[0])
    return _Observations(table.name, observations)


@dataclass
class _Predictions:
    """保存一份答卷中逐克隆预测，缺克隆时用表名提示需要补交的内容。"""

    name: Location
    answers: dict[str, list[float] | float] = field(default_factory=dict)
    locations: dict[str, Location] = field(default_factory=dict)
    cells: Sheet | None = None  # 逐细胞表等评估范围确定后再对齐


def _predictions(
    table: Sheet,
    classes: tuple[str, ...],
) -> _Predictions:
    """校验答卷的数值，类别题按结局表的类序重排概率。"""
    check_spelling(table.header, tuple(c for c in table.columns if c not in classes), ("time",))
    if "clone" not in table.columns:
        return _Predictions(table.name, cells=table)
    if "clone" in classes or "time" in classes:
        raise InputError(
            f"{table.header.zh}，类别与 clone 或 time 列重名，请在结局表和预测表中同时更改类别名。",
            f"Rename the class that conflicts with clone or time in {table.header.en} in both the outcome and prediction tables.",
        )
    columns = set(table.columns) - {"clone"}
    if not classes and columns != {"value"}:
        check_spelling(table.header, table.columns, ("value",))
        different = sorted(columns.symmetric_difference({"value"}))
        raise InputError(
            f"{table.header.zh}，请核对 {'、'.join(different)} 列。数值预测表只能含 clone、value。",
            f"Check {', '.join(different)} in {table.header.en}. Use only clone and value for numeric predictions.",
        )
    if classes and columns != set(classes):
        different = sorted(columns.symmetric_difference(classes))
        raise InputError(
            f"{table.header.zh}，{'、'.join(different)} 列与结局类别不符，请按结局表中的全部类别各填一列概率。",
            f"Correct the mismatched columns {', '.join(different)} in {table.header.en} to supply one probability column per outcome class.",
        )

    result = _Predictions(table.name)
    for row in table.rows:
        clone = row.label("clone")
        if clone in result.answers:
            raise InputError(
                f"{row.where.zh}，clone 列的 {clone} 重复，请为同一克隆只保留一行。",
                f"Remove the duplicate prediction for clone {clone} in {row.where.en} to keep one row per clone.",
            )
        if not classes:
            result.answers[clone] = row.value()
            result.locations[clone] = row.where
            continue
        result.answers[clone] = row.probabilities(classes, cell=False)
    return result


def _clone_examples(clones: set[str]) -> tuple[str, ...]:
    """检查观测或预测时只列出前五个克隆编号，按编号排序，便于在原表里查找。"""
    return tuple(sorted(clones)[:5])


def _eligible(
    outcomes: Outcomes,
    clones: tuple[str, ...],
    classes: tuple[str, ...],
    observations: _Observations | None,
    predictions: Mapping[str, _Predictions],
) -> tuple[set[str], set[str], float]:
    """先确定成对克隆和评估克隆，再检查评估范围的变异及数值量纲。"""
    pairs = {g for g in clones if len(outcomes.clones[g]) >= 2}
    if len(pairs) < 2:
        raise InputError(
            f"{outcomes.where.zh}，clone、branch 列的成对克隆少于 2 个，"
            "没有重复就算不出起点上限，请提供至少两个克隆，每个克隆至少两个分支。",
            f"To estimate the ceiling, provide at least two clones with two or more branches each in {outcomes.where.en}.",
        )
    observed = observations.clones if observations else {}
    eligible = pairs
    if observations is not None:
        eligible = pairs.intersection(observed)
        if len(eligible) < 2:
            raise InputError(
                f"{observations.name.zh}，clone 列的评估克隆少于 2 个，成对克隆里有观测的太少，"
                "请为至少两个成对克隆补齐观测。",
                f"Add observations in {observations.name.en} for at least two repeated clones using their clone IDs.",
            )
    labels = {c for g in eligible for b in outcomes.clones[g].values() for c in b}
    if len(labels) < 2:
        if not classes:
            raise InputError(
                f"{outcomes.where.zh}，value 列的评估克隆数值全部相同，没有变异可以计分，请检查数值或补充评估克隆。",
                f"Check value in {outcomes.where.en} or add scored clones. All values are identical, leaving no variation to score.",
            )
        raise InputError(
            f"{outcomes.where.zh}，outcome 列的评估克隆只有一类结局，"
            "没有变异可以计分，请检查结局或补充其他类别的评估克隆。",
            f"Check the outcome column in {outcomes.where.en} or add scored clones with other classes because only one class is present.",
        )
    limit = 0.0
    if not classes:
        limit = numeric_limit(outcomes, eligible, float(min(labels)), float(max(labels)))
        # 没有观测的成对克隆也用于全部成对克隆的上限。单分支克隆只在有观测时参加训练。
        for clone in clones:
            if clone in pairs or clone in observed:
                peak, where = outcomes.peaks[clone]
                check_magnitude(peak, limit, where)
        for forecast in predictions.values():
            for clone, answer in forecast.answers.items():
                if clone in eligible and isinstance(answer, float):
                    check_magnitude(answer, limit, forecast.locations[clone])

    return pairs, eligible, limit


def _align(
    clones: tuple[str, ...],
    eligible: set[str],
    predictions: Mapping[str, _Predictions],
    shape: tuple[int, ...],
) -> tuple[Array, dict[str, Array], dict[str, int]]:
    """沿用试卷克隆顺序对齐每份答卷，评估克隆必须交齐，其他克隆只记录忽略数量。"""
    aligned: dict[str, Array] = {}
    ignored: dict[str, int] = {}
    graded = np.array([g in eligible for g in clones])
    for name, forecast in predictions.items():
        answers = forecast.answers
        missing = eligible.difference(answers)
        if missing:
            examples = _clone_examples(missing)
            raise InputError(
                f"{forecast.name.zh}，clone 列缺少 {len(missing)} 个评估克隆"
                f"（{'、'.join(examples)}），请补齐所有评估克隆的预测。",
                f"Add predictions for all {len(missing)} missing scored clones in {forecast.name.en} (clone IDs include {', '.join(examples)}).",
            )
        values_by_clone = np.full((len(clones), *shape), np.nan)
        values_by_clone[graded] = [answers[g] for g in clones if g in eligible]
        aligned[name] = values_by_clone
        ignored[name] = len(answers) - len(eligible)

    return graded, aligned, ignored


def _exam(
    outcomes: Outcomes,
    classes: tuple[str, ...],
    weighted: bool,
    observations: _Observations | None,
    predictions: Mapping[str, _Predictions],
    repeats: int,
) -> Exam:
    """先用试题确定评估范围，再按相同的克隆顺序排列各份答卷，保留其余克隆供训练和计算全部成对克隆上限。"""
    clones = tuple(sorted(outcomes.clones))
    names = tuple(tuple(sorted(outcomes.clones[g])) for g in clones)
    pairs, eligible, limit = _eligible(outcomes, clones, classes, observations, predictions)
    observed = observations.clones if observations else {}
    branches = []
    spreads = []
    records = []
    rows = []
    features = []
    cells = []
    for i, clone in enumerate(clones):
        ordered = [outcomes.clones[clone][b] for b in names[i]]
        if classes:
            branches.append(np.array([class_proportions(b, classes) for b in ordered]))
            if not weighted:
                records.append(np.array([[len(b.get(c, ())) for c in classes] for b in ordered]))
        else:
            means, variances, counts = zip(*map(branch_moments, ordered), strict=True)
            branches.append(np.array(means))
            spreads.append(np.array(variances))
            if not weighted:
                records.append(np.array(counts))
        for values, cell in observed.get(clone, ()):
            cells.append(cell)
            rows.append(i)
            features.append(values)

    for forecast in predictions.values():
        if forecast.cells is not None:
            scored = [clone for clone in clones if clone in eligible]
            identifiers = [str(cell) for clone in scored for _, cell in observed.get(clone, ())]
            sizes = np.array([len(observed.get(clone, ())) for clone in scored])
            averages = cell_predictions(forecast.cells, classes, identifiers, sizes, repeats, limit)
            forecast.answers = dict(zip(scored, averages.tolist(), strict=True))
    graded, aligned, ignored = _align(clones, eligible, predictions, branches[0].shape[1:])
    unmatched = observed.keys() - outcomes.clones.keys()
    return Exam(
        classes=classes,
        clones=clones,
        branches=tuple(branches),
        records=None if weighted else tuple(records),
        spreads=tuple(spreads) if spreads else None,
        branch_names=names,
        rows=np.array(rows, dtype=int),
        cells=tuple(cells),
        features=np.array(features) if features else np.empty((0, 0)),
        predictions=aligned,
        graded=graded,
        unmatched_observations=len(unmatched),
        unobserved_pair_examples=_clone_examples(pairs - eligible),
        unmatched_observation_examples=_clone_examples(unmatched),
        ignored_predictions=ignored,
    )


def _check_separate_tables(outcomes: Table, observations: Table) -> None:
    """读数据前比较文件实际路径或内存对象身份，不对数据框做逐元素比较。"""
    same = outcomes is observations
    if isinstance(outcomes, (str, Path)) and isinstance(observations, (str, Path)):
        try:
            same = Path(outcomes).resolve() == Path(observations).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InputError(
                "结局表或观测表路径无法解析，请检查路径和符号链接。",
                "Check paths and symbolic links for the unresolved outcome or observation file.",
            ) from exc
    if same:
        name = Path(outcomes).name if isinstance(outcomes, (str, Path)) else ""
        raise InputError(
            f"观测表和结局表是同一份数据（{name or '内存表'}），模型会看到答案，请单独提供观测表。",
            f"Use separate observations because the model would see answers in the shared outcome table ({name or 'in memory'}).",
        )


def read_exam(bench: Bench, predictions: Mapping[str, Table]) -> tuple[Exam, tuple[InputFile, ...]]:
    """一次读出试卷和输入文件的指纹，供检查、分组和判卷使用。只记录实际输入的 CSV，依次为结局、观测和各份答卷。"""
    check_bench(bench)
    if bench.observations is not None:
        _check_separate_tables(bench.outcomes, bench.observations)
    inputs: list[InputFile] = []
    table = read_sheet(
        bench.outcomes, Location("内存结局表", "the in-memory outcome table"), inputs, "branch"
    )
    outcomes, classes, weighted = read_outcomes(table)
    if classes and bench.unit is not None:
        raise InputError(
            f"{table.header.zh} 的 outcome 是类别，请删除 unit 或改用 value 列。",
            f"Remove unit for categorical outcomes in {table.header.en} or use the value column for numbers.",
        )
    observations = None
    if bench.observations is not None:
        observations = _observations(
            read_sheet(
                bench.observations,
                Location("内存观测表", "the in-memory observation table"),
                inputs,
            ),
            numeric=not classes,
            cells=bench.observations.cells
            if isinstance(bench.observations, StudyObservations)
            else None,
        )
    forecasts = {
        name: _predictions(
            read_sheet(
                source,
                Location(f"内存预测表「{name}」", f"the in-memory prediction table for {name}"),
                inputs,
                identifier=None,
            ),
            classes,
        )
        for name, source in predictions.items()
    }
    return _exam(outcomes, classes, weighted, observations, forecasts, bench.repeats), tuple(inputs)
