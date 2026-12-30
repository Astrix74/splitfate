"""按已公布的培养实验配置和指纹核对全日及早期坐标的克隆队列。"""

import json
import tomllib
from pathlib import Path

import numpy as np

from benches.cohort import Cohort, aligned, cohort
from benches.downloads import fingerprint
from splitfate import Study, load_study


def study_pair(name: str, folder: Path) -> tuple[Study, Cohort, Cohort]:
    """以原始配置、汇总和输入指纹为准，只允许经核对的镜像省去拟时序列。"""
    src = Path(__file__).parent / name
    config = folder / "study.toml"
    prior = json.loads((src / "results/culture.json").read_text())
    expected = tomllib.loads((src / "culture/study.toml").read_text())
    actual = tomllib.loads(config.read_text())
    geo = name == "larry" and len(actual["questions"]) == 4
    if geo:
        expected["questions"] = expected["questions"][:4]
    if expected != actual:
        raise ValueError("配置与历史主问题不符。")
    sens = prior["sensitivity"]
    early = sens.get("early_only", sens)["input"]
    for ref in [*prior["inputs"], early]:
        sha = ref["sha256"]
        if geo and ref["name"] == "cells.csv.gz":
            from benches.larry.geo import CELL_SHA

            sha = CELL_SHA
        if fingerprint(folder / "data" / ref["name"]) != sha:
            raise ValueError(f"{ref['name']} 的指纹与协议不符。")
    study = load_study(config)
    ref = prior["questions"][0]["result"]
    classes = tuple(ref["classes"])
    primary = cohort(study, classes)
    strict = cohort(aligned(study, folder / "data" / early["name"]), classes)
    if (
        not np.array_equal(primary.ids, strict.ids)
        or not np.array_equal(primary.counts, strict.counts)
        or len(primary.ids) != ref["counts"]["training"]
        or sum(primary.paired) != ref["counts"]["graded"]
        or primary.flow["all_pairs"] != ref["counts"]["pairs"]
    ):
        raise ValueError("入选群体与登记不符。")
    return study, primary, strict
