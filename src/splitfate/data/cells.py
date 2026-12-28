"""从配置、谱系表和特征文件读入研究，也可从 AnnData 提取细胞表。"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import Location
from ..types import Cells, InputFile, Study
from .bench import validate_study
from .config import check_setting, path_inside, read_config
from .h5ad import open_h5ad
from .lineage import (
    CORE_COLUMNS,
    MEMORY_LOCATION,
    cells_from_sheet,
    check_column_names,
    check_features,
    load_features,
    read_column_mapping,
)
from .questions import (
    STUDY_FIELDS,
    check_field_placement,
    check_study_settings,
    input_error,
    parse_question,
    question_sections,
    referenced_columns,
)
from .sheets import fingerprint, read_sheet


def load_study_with_config(path: str | Path) -> tuple[Study, dict[str, Any]]:
    """读取一次研究，留一份原配置给标准格式导出，以便保留实验者填写的选项和题目。"""
    folder, config, original = read_config(path, "study")
    data = original.copy()
    check_field_placement(data, config)
    config.check_fields(data, STUDY_FIELDS, ("name", "same_start", "cells", "questions"))
    check_study_settings(data, config)
    names, days, missing = read_column_mapping(data, config)
    source = data.pop("cells")
    check_setting("cells", source, config.where("cells"))
    path = path_inside(folder, source, config.where("cells"), "study")
    features = data.pop("features", None)
    if features is not None:
        check_setting("features", features, config.where("features"))
    entries = data.pop("questions")
    configs = question_sections(config, len(entries))
    keys: set[str] = set()
    questions = []
    for entry, section in zip(entries, configs, strict=True):
        if not isinstance(entry, dict):
            raise input_error(
                section.where("questions"),
                "请用 [[questions]] 填写每道题。",
                "Define each question in a [[questions]] table.",
            )
        questions.append(parse_question(entry.copy(), section, keys))
    inputs: list[InputFile] = []
    columns = referenced_columns(questions, data.get("library"), data.get("batch"))
    if path.suffix.lower() == ".h5ad":
        role = Location(f"{path.name} 的 obs", f"obs in {path.name}")
        with open_h5ad(path) as obs:
            names["cell"] = obs.index
            requested = list(dict.fromkeys([*names.values(), *columns]))
            check_column_names(role, (obs.index, *obs.columns), requested)
            sheet = read_sheet(
                {key: obs.column(key) for key in requested}, role, inputs, identifier=obs.index
            )
            matrix = obs.features(features) if features is not None else None
        inputs.append(fingerprint(path, len(sheet.rows)))
    else:
        sheet = read_sheet(path, MEMORY_LOCATION, inputs, identifier="cell")
        matrix = None
    cells = cells_from_sheet(sheet, columns, names=names, days=days, missing=missing)
    if matrix is not None:
        cells = replace(
            cells, features=check_features(matrix, len(cells.cell), f"{path.name} obsm/{features}")
        )
    elif features is not None:
        feature_path = path_inside(folder, features, config.where("features"), "study")
        cells = replace(cells, features=load_features(feature_path, cells, inputs))
    study = Study(cells=cells, questions=tuple(questions), inputs=tuple(inputs), **data)
    validate_study(study, configs, sheet)
    return study, original


def load_study(path: str | Path) -> Study:
    """先核对配置，再按需读取谱系表和特征文件，原始文件的指纹只记录一次。"""
    study, _ = load_study_with_config(path)
    return study


def cells_from_anndata(
    adata: Any,
    *,
    clone: str,
    day: str,
    type: str,
    features: str | None = None,
    columns: Sequence[str] = (),
) -> Cells:
    """只取 AnnData 的细胞编号、指定的注释和可选坐标，完全不读取表达矩阵。"""
    role = Location("AnnData.obs", "AnnData.obs")
    try:
        requested = {"clone": clone, "day": day, "type": type}
        for key in columns:
            if key in CORE_COLUMNS:
                if key != "cell" and requested[key] == key:
                    raise input_error(
                        role,
                        f"{key} 已经读取，不必重复列出，请从 columns 删除 {key}。",
                        f"{key} is already included. Remove it from columns instead of listing it again.",
                    )
                source_name = "obs_names" if key == "cell" else f"obs[{requested[key]!r}]"
                raise input_error(
                    role,
                    f"{key} 已取自 {source_name}。请把 obs 的附加列 {key} 改名为 {key}_extra，再在 columns 中填写新列名。",
                    f"{key} comes from {source_name}. Rename the extra obs column {key} to {key}_extra and use that name in columns.",
                )
            requested[key] = key
        obs = adata.obs
        names = tuple(obs.keys())
        check_column_names(role, names, list(requested.values()))
        source = {"cell": adata.obs_names, **{key: obs[name] for key, name in requested.items()}}
    except (AttributeError, KeyError, TypeError) as exc:
        raise input_error(
            role,
            "请提供可读取的 obs_names 和 obs 列。",
            "Supply readable obs_names and obs columns.",
        ) from exc
    sheet = read_sheet(source, role, [], *CORE_COLUMNS[1:], identifier="cell")
    cells = cells_from_sheet(sheet, columns)
    if features is not None:
        try:
            values = np.asarray(adata.obsm[features])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise input_error(
                Location("AnnData.obsm", "AnnData.obsm"),
                f"无法读取 {features}，请核对特征名称和数组。",
                f"Check the feature name and array for {features}.",
            ) from exc
        cells = replace(
            cells, features=check_features(values, len(cells.cell), f"AnnData.obsm[{features}]")
        )
    return cells
