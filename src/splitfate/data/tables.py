"""先检查试题配置与输入表，再按组对齐分支、观测和答卷，供判卷和分组共用。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..errors import InputError, Location
from ..types import Array, Bench, Exam, InputFile, Table
from .config import check_bench
from .outcomes import (
    Outcomes,
    branch_moments,
    check_magnitude,
    class_proportions,
    numeric_limit,
    read_outcomes,
)
from .sheets import Sheet, check_spelling, read_sheet


@dataclass
class _Observations:
    """保留观测表名，缺少成对组的观测时提示核对该表。"""

    name: Location
    groups: dict[str, list[tuple[float, ...]]]


def _observations(table: Sheet, numeric: bool) -> _Observations:
    """按原列序读取数值特征，每组内按特征值排序。"""
    forbidden = ("branch", "outcome", "weight") + (("value",) if numeric else ())
    check_spelling(table.header, table.columns, (*forbidden, "time"), features=True)
    features = [name for name in table.columns if name != "group"]
    for column in features:
        if column in forbidden:
            raise InputError(
                f"{table.header.zh}，观测表含结局表的 {column} 列，模型会看到答案，请删除这列。",
                f"Remove the outcome field {column} from the observations in {table.header.en} so the model cannot see answers.",
            )
    if not features:
        raise InputError(
            f"{table.header.zh}，只有 group 列，请添加至少一列数值特征。",
            f"Add at least one numeric feature to {table.header.en}, which contains only group.",
        )
    observations: dict[str, list[tuple[float, ...]]] = {}
    for row in table.rows:
        group = row.label("group")
        observations.setdefault(group, []).append(tuple(row.number(c) for c in features))
    for values in observations.values():
        values.sort()
    return _Observations(table.name, observations)


@dataclass
class _Predictions:
    """保存一份答卷中逐组预测，缺组时用表名提示需要补交的内容。"""

    name: Location
    answers: dict[str, list[float] | float] = field(default_factory=dict)
    locations: dict[str, Location] = field(default_factory=dict)


def _predictions(
    table: Sheet,
    classes: tuple[str, ...],
) -> _Predictions:
    """校验答卷的数值，类别题按结局表的类序重排概率。"""
    check_spelling(table.header, tuple(c for c in table.columns if c not in classes), ("time",))
    if "group" in classes or "time" in classes:
        raise InputError(
            f"{table.header.zh}，类别与 group 或 time 列重名，请在结局表和预测表中同时更改类别名。",
            f"Rename the class that conflicts with group or time in {table.header.en} in both the outcome and prediction tables.",
        )
    columns = set(table.columns) - {"group"}
    if not classes and columns != {"value"}:
        check_spelling(table.header, table.columns, ("value",))
        different = sorted(columns.symmetric_difference({"value"}))
        raise InputError(
            f"{table.header.zh}，请核对 {'、'.join(different)} 列。数值预测表只能含 group、value。",
            f"Check {', '.join(different)} in {table.header.en}. Use only group and value for numeric predictions.",
        )
    if classes and columns != set(classes):
        different = sorted(columns.symmetric_difference(classes))
        raise InputError(
            f"{table.header.zh}，{'、'.join(different)} 列与结局类别不符，请按结局表中的全部类别各填一列概率。",
            f"Correct the mismatched columns {', '.join(different)} in {table.header.en} to supply one probability column per outcome class.",
        )

    result = _Predictions(table.name)
    for row in table.rows:
        group = row.label("group")
        if group in result.answers:
            raise InputError(
                f"{row.where.zh}，group 列的 {group} 重复，请为同一组只保留一行。",
                f"Remove the duplicate prediction for group {group} in {row.where.en} to keep one row per group.",
            )
        if not classes:
            result.answers[group] = row.value()
            result.locations[group] = row.where
            continue
        result.answers[group] = row.probabilities(classes, cell=False)
    return result


def _group_examples(groups: set[str]) -> tuple[str, ...]:
    """检查观测或预测时只列出前五个组号，按编号排序，便于在原表里查找。"""
    return tuple(sorted(groups)[:5])


def _eligible(
    outcomes: Outcomes,
    groups: tuple[str, ...],
    classes: tuple[str, ...],
    observations: _Observations | None,
    predictions: Mapping[str, _Predictions],
) -> tuple[set[str], set[str]]:
    """先确定成对组和评估组，再检查评估范围的变异及数值量纲。"""
    pairs = {g for g in groups if len(outcomes.groups[g]) >= 2}
    if len(pairs) < 2:
        raise InputError(
            f"{outcomes.where.zh}，group、branch 列的成对组少于 2 个，"
            "没有重复就算不出起点上限，请提供至少两组，每组至少两个分支。",
            f"To estimate the ceiling, provide at least two groups with two or more branches each in {outcomes.where.en}.",
        )
    observed = observations.groups if observations else {}
    eligible = pairs
    if observations is not None:
        eligible = pairs.intersection(observed)
        if len(eligible) < 2:
            raise InputError(
                f"{observations.name.zh}，group 列的评估组少于 2 个，成对组里有观测的太少，"
                "请为至少两个成对组补齐观测。",
                f"Add observations in {observations.name.en} for at least two repeated groups using their group IDs.",
            )
    labels = {c for g in eligible for b in outcomes.groups[g].values() for c in b}
    if len(labels) < 2:
        if not classes:
            raise InputError(
                f"{outcomes.where.zh}，value 列的评估组数值全部相同，没有变异可以计分，请检查数值或补充评估组。",
                f"Check value in {outcomes.where.en} or add scored groups. All values are identical, leaving no variation to score.",
            )
        raise InputError(
            f"{outcomes.where.zh}，outcome 列的评估组只有一类结局，"
            "没有变异可以计分，请检查结局或补充其他类别的评估组。",
            f"Check the outcome column in {outcomes.where.en} or add scored groups with other classes because only one class is present.",
        )
    if not classes:
        limit = numeric_limit(outcomes, eligible, float(min(labels)), float(max(labels)))
        # 没有观测的成对组也用于全部成对组的上限。单分支组只在有观测时参加训练。
        for group in groups:
            if group in pairs or group in observed:
                peak, where = outcomes.peaks[group]
                check_magnitude(peak, limit, where)
        for forecast in predictions.values():
            for group, answer in forecast.answers.items():
                if group in eligible and isinstance(answer, float):
                    check_magnitude(answer, limit, forecast.locations[group])

    return pairs, eligible


def _align(
    groups: tuple[str, ...],
    eligible: set[str],
    predictions: Mapping[str, _Predictions],
    shape: tuple[int, ...],
) -> tuple[Array, dict[str, Array], dict[str, int]]:
    """沿用试卷组序对齐每份答卷，评估组必须交齐，其他组只记录忽略数量。"""
    aligned: dict[str, Array] = {}
    ignored: dict[str, int] = {}
    graded = np.array([g in eligible for g in groups])
    for name, forecast in predictions.items():
        answers = forecast.answers
        missing = eligible.difference(answers)
        if missing:
            examples = _group_examples(missing)
            raise InputError(
                f"{forecast.name.zh}，group 列缺少 {len(missing)} 个评估组"
                f"（{'、'.join(examples)}），请补齐所有评估组的预测。",
                f"Add predictions for all {len(missing)} missing scored groups in {forecast.name.en} (group IDs include {', '.join(examples)}).",
            )
        values_by_group = np.full((len(groups), *shape), np.nan)
        values_by_group[graded] = [answers[g] for g in groups if g in eligible]
        aligned[name] = values_by_group
        ignored[name] = len(answers) - len(eligible)

    return graded, aligned, ignored


def _exam(
    outcomes: Outcomes,
    classes: tuple[str, ...],
    weighted: bool,
    observations: _Observations | None,
    predictions: Mapping[str, _Predictions],
) -> Exam:
    """先用试题确定评估范围，再按同一组序排列各份答卷，保留其余组供训练和计算全部成对组上限。"""
    groups = tuple(sorted(outcomes.groups))
    names = tuple(tuple(sorted(outcomes.groups[g])) for g in groups)
    pairs, eligible = _eligible(outcomes, groups, classes, observations, predictions)
    observed = observations.groups if observations else {}
    branches = []
    spreads = []
    records = []
    rows = []
    features = []
    for i, group in enumerate(groups):
        ordered = [outcomes.groups[group][b] for b in names[i]]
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
        for values in observed.get(group, ()):
            rows.append(i)
            features.append(values)

    graded, aligned, ignored = _align(groups, eligible, predictions, branches[0].shape[1:])
    unmatched = observed.keys() - outcomes.groups.keys()
    return Exam(
        classes=classes,
        groups=groups,
        branches=tuple(branches),
        records=None if weighted else tuple(records),
        spreads=tuple(spreads) if spreads else None,
        branch_names=names,
        rows=np.array(rows, dtype=int),
        features=np.array(features) if features else np.empty((0, 0)),
        predictions=aligned,
        graded=graded,
        unmatched_observations=len(unmatched),
        unobserved_pair_examples=_group_examples(pairs - eligible),
        unmatched_observation_examples=_group_examples(unmatched),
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
        )
    forecasts = {
        name: _predictions(
            read_sheet(
                source,
                Location(f"内存预测表「{name}」", f"the in-memory prediction table for {name}"),
                inputs,
            ),
            classes,
        )
        for name, source in predictions.items()
    }
    return _exam(outcomes, classes, weighted, observations, forecasts), tuple(inputs)
