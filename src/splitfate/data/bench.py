"""根据题目选取观测和结局，组装 Bench，按早期细胞顺序对齐命运表。"""

from collections.abc import Sequence
from dataclasses import fields

import numpy as np

from ..errors import InputError, Location
from ..types import Array, Bench, Cells, InputFile, Question, Study, Table
from .config import Config
from .lineage import cell_location, check_cells, check_features, sample_ids
from .questions import (
    check_study_settings,
    input_error,
    parse_question,
    question_sections,
    referenced_columns,
)
from .sheets import Row, Sheet, read_sheet


def _required(cells: Cells, key: str, rows: Array, sheet: Sheet | None) -> None:
    """只在实际使用一列的行上要求有值，错行仍指向筛选前的细胞。"""
    missing = rows & (cells.columns[key] == "")
    if missing.any():
        where = cell_location(int(missing.argmax()), sheet)
        raise input_error(
            where,
            f"{key} 列为空，请补上该细胞的取值。",
            f"Fill in the blank value in column {key} for this cell.",
        )


def _fate_rows(study: Study, q: Question, config: Config, sheet: Sheet | None) -> Array:
    """检查日期和类型，筛出判卷用的结局行。体检另用全部带条码的结局日细胞。"""
    cells = study.cells
    if q.start_days and cells.features is None:
        raise input_error(
            config.where("start_days"),
            "使用早期观测时请提供 features，或去掉 start_days 只算上限。",
            "Supply features for early observations or remove start_days to estimate only the ceiling.",
        )
    for key, requested, column in (
        ("fate_days", q.fate_days, cells.day),
        ("start_days", q.start_days, cells.day),
        ("keep", q.keep, cells.type),
        ("drop", q.drop, cells.type),
    ):
        if requested and not np.isin(requested, column).all():
            available = np.unique(column)
            choices = ", ".join(str(value) for value in available if str(value))
            unknown = ", ".join(str(value) for value in requested if value not in available)
            raise input_error(
                config.where(key),
                f"找不到 {unknown}，请核对可用值：{choices or '无'}。",
                f"Unknown value: {unknown}. Check the available values: {choices or 'none'}.",
            )
    late = (cells.clone != "") & np.isin(cells.day, q.fate_days)
    if study.batch:
        _required(cells, study.batch, late, sheet)
        _required(cells, q.branch, late, sheet)
    selected = late & (cells.type != "")
    if q.keep:
        selected &= np.isin(cells.type, q.keep)
    if q.drop:
        selected &= ~np.isin(cells.type, q.drop)
    if q.outcome != "type":
        values = cells.columns[q.outcome]
        selected &= values != ""
        for i in np.flatnonzero(selected):
            Row(cell_location(int(i), sheet), {q.outcome: values[i]}).value(q.outcome)
    if not study.batch:
        _required(cells, q.branch, selected, sheet)
    if q.repeat:
        if not selected.any():
            days = [f"{day:g}" for day in q.fate_days]
            raise input_error(
                config.where("fate_days"),
                f"第 {'、'.join(days)} 天筛选后没有结局，请核对克隆条码、类型和 keep、drop 的设置。",
                f"No outcomes remain after filtering days {', '.join(days)}. "
                "Check clone barcodes, types, keep and drop.",
            )
        _required(cells, q.repeat, selected, sheet)
    return np.asarray(selected)


def validate_study(
    study: Study, configs: Sequence[Config], sheet: Sheet | None = None
) -> list[Array]:
    """核对细胞、列名和各题实际要用的值，文件输入和直接构造的研究共用这一关。"""
    cells = study.cells
    if sheet is None:
        check_cells(cells, referenced_columns(study.questions, study.library, study.batch))
        if cells.features is not None:
            check_features(cells.features, len(cells.cell), "Cells.features")
    if study.library:
        usable = cells.clone != ""
        if cells.features is None:
            usable &= cells.type != ""
        _required(cells, study.library, usable, sheet)
    return [
        _fate_rows(study, q, config, sheet)
        for q, config in zip(study.questions, configs, strict=True)
    ]


def study_masks(study: Study) -> dict[str, Array]:
    """在 Python 的直接入口重新核对研究，防止构造或修改数组时绕过文件检查。"""
    config = Config("Study", [])
    check_study_settings({f.name: getattr(study, f.name) for f in fields(Study)}, config)
    keys: set[str] = set()
    configs = question_sections(config, len(study.questions))
    for q, section in zip(study.questions, configs, strict=True):
        if not isinstance(q, Question):
            raise input_error(
                section.where("questions"),
                "请使用 Question 定义题目。",
                "Supply a Question object for each question.",
            )
        # 内存题目未填写的 keep 和 drop 均默认为空元组。
        data = {f.name: getattr(q, f.name) for f in fields(Question)}
        for key in ("keep", "drop"):
            if isinstance(data[key], tuple) and not data[key]:
                del data[key]
        parse_question(data, section, keys)
    return {
        q.key: mask for q, mask in zip(study.questions, validate_study(study, configs), strict=True)
    }


def _selected(study: Study, question: Question) -> Array:
    """单题直接调用时同样检查整项研究和题目归属。"""
    masks = study_masks(study)
    if question not in study.questions:
        raise input_error(
            Config("Study", []).where("questions"),
            "请从这项研究的 questions 中选择题目。",
            "Choose a question listed in this study.",
        )
    return masks[question.key]


def _start(cells: Cells, question: Question) -> Array:
    """按谱系表行序取出有条码的观测细胞，保留只有观测而没有结局的克隆供通用表计数。"""
    return np.flatnonzero((cells.clone != "") & np.isin(cells.day, question.start_days))


def start_cells(study: Study, question: Question) -> Array:
    """返回与观测表逐行对应的细胞下标，供对齐逐细胞预测和校准模型使用。"""
    _selected(study, question)
    return _start(study.cells, question)


class StudyObservations(dict[str, Array]):
    """保留研究的细胞编号，读观测时只把字典中的列当成原有表头。"""

    def __init__(self, cells: Array, clones: Array) -> None:
        """细胞编号和克隆编号来自同一批起点行。"""
        super().__init__(clone=clones)
        self.cells = cells


def make_bench(study: Study, question: Question) -> Bench:
    """把一道题转成通用试卷，合并结局日期，每个入选的细胞各占一行。"""
    return assemble_bench(study, question, _selected(study, question))


def assemble_bench(study: Study, question: Question, selected: Array) -> Bench:
    """由已通过校验的结局行构造一道题，避免多题反复扫描全部细胞。"""
    cells = study.cells
    outcomes = {"clone": cells.clone[selected], "branch": cells.columns[question.branch][selected]}
    if question.outcome == "type":
        outcomes["outcome"] = cells.type[selected]
    else:
        outcomes["value"] = cells.columns[question.outcome][selected].astype(float)
    # 附加列与结局逐行同步筛选。判卷忽略它们，研究用它们拆分批次和比较重复。
    if study.batch:
        outcomes["batch"] = cells.columns[study.batch][selected]
    if question.repeat:
        outcomes["repeat"] = cells.columns[question.repeat][selected]
    observations = None
    if question.start_days:
        indices = _start(cells, question)
        assert cells.features is not None
        observations = StudyObservations(cells.cell[indices], cells.clone[indices])
        for i, values in enumerate(cells.features[indices].T):
            observations[f"x{i + 1}"] = values
    return Bench(
        name=f"{study.name} · {question.name}",
        question=question.question,
        shared=question.shared,
        outcomes=outcomes,
        observations=observations,
        source=study.source,
        license=study.license,
        seed=study.seed,
        folds=study.folds,
        repeats=study.repeats,
        unit=question.unit,
    )


def read_fates(table: Table, study: Study, question: Question, inputs: list[InputFile]) -> Array:
    """逐行检查命运概率，再按观测行和类别名对齐。只有观测而没有结局的克隆可不交卷，对应行留 NaN。"""
    return align_fates(table, study, question, inputs, _selected(study, question))


def align_fates(
    table: Table, study: Study, question: Question, inputs: list[InputFile], selected: Array
) -> Array:
    """按同一题的结局和起点行检查外部逐细胞命运表。"""
    cells = study.cells
    if question.outcome != "type" or not question.start_days or question.repeat:
        raise InputError(
            "逐细胞命运表只用于早期细胞的类型预测，请选择有 start_days 的类型预测题。",
            "Use a cell fate table for a type prediction question with start_days.",
        )
    sheet = read_sheet(
        table, Location("内存命运表", "the in-memory fate table"), inputs, identifier="cell"
    )
    classes = sorted(set(cells.type[selected].tolist()))
    if "cell" in classes:
        raise input_error(
            sheet.header,
            "类别名 cell 与编号列重名，请在谱系表和命运表中同时更改这个类别名。",
            "The class name cell conflicts with the ID column. Rename it in both the lineage and fate tables.",
        )
    different = sorted((set(sheet.columns) - {"cell"}).symmetric_difference(classes))
    if different:
        raise input_error(
            sheet.header,
            f"{'、'.join(different)} 列与结局类别不符，请在 cell 之外为每类填写一列概率。",
            f"Check {', '.join(different)}. Supply cell and one probability column per outcome class.",
        )
    answers = {}
    for row in sheet.rows:
        key = row.label("cell")
        if key in answers:
            raise input_error(
                row.where,
                f"cell 列的 {key} 重复，请为每个细胞只保留一行。",
                f"Duplicate ID {key} in column cell. Keep one row per cell.",
            )
        answers[key] = row.probabilities(classes, cell=True)
    start = _start(cells, question)
    required = start[np.isin(cells.clone[start], cells.clone[selected])]
    missing = set(cells.cell[required].tolist()) - answers.keys()
    if missing:
        ids = sample_ids(missing)
        raise input_error(
            sheet.name,
            f"cell 列缺少 {len(missing)} 个早期细胞（{ids}），请补上这些预测。",
            f"Supply predictions for {len(missing)} missing early cells in column cell ({ids}).",
        )
    result = np.full((len(start), len(classes)), np.nan)
    for i, key in enumerate(cells.cell[start]):
        if key in answers:
            result[i] = answers[key]
    return result
