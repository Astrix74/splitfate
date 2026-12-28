"""给谱系测试提供同一份内存研究、配置和细胞表，并检查双语报错。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from splitfate.data.cells import cells_from_anndata
from splitfate.errors import InputError
from splitfate.types import Question, Study

STUDY_CONFIG = """name = "血细胞"
same_start = "来自同一祖先"
cells = "cells.csv"
"""
QUESTION_CONFIG = """
[[questions]]
key = "day_6"
name = "成熟类型"
question = "会变成什么？"
shared = "一起培养"
branch = "well"
fate_days = [4, 6]
"""
FEATURE_CONFIG = 'features = "features.npz"\n'
START_DAYS = "start_days = [2]\n"
# 01 和 1 是不同克隆。c2 没有条码，c3 只有观测，c8 没有注释，c9 没有数值结局。
CELLS_CSV = """cell,clone,day,type,well,lab,batch,progress,rep,unused
c0,01,2,,,L0,U,,, xyz
c1,1,2,,,L0,U,,,
c2,,2,,,,,,,
c3,3,2,,,L1,V,,,
c4,01,4,B,a,L2,U,0.6,m,
c5,01,6,A,a,L2,U,0.9,m,
c6,01,6,A,b,L3,U,0.8,n,
c7,1,6,B,a,L3,U,0.4,n,
c8,1,6,,a,L3,U,0.1,n,
c9,1,4,A,b,L2,U,,m,
c10,,6,C,,,,,,
c11,01,2,,,L1,U,,,
"""
CELL_IDS = np.array([f"c{i}" for i in range(12)])
FEATURE_VALUES = np.arange(24, dtype=float).reshape(12, 2)


def write_study(
    folder: Path, config: str = STUDY_CONFIG + QUESTION_CONFIG, text: str = CELLS_CSV
) -> Path:
    """在测试目录内写研究。特征文件按需另写，便于检查缺失文件和错误的编号。"""
    path = folder / "study.toml"
    path.write_text(config, encoding="utf-8")
    (folder / "cells.csv").write_text(text, encoding="utf-8")
    return path


def check_bilingual_error(error: pytest.ExceptionInfo[InputError], *keywords: str) -> None:
    """中文和英文都要指出有问题的输入，并给出可操作的说明。"""
    assert "请" in error.value.zh and "请" not in error.value.en
    for word in keywords:
        assert word in error.value.zh and word in error.value.en


def memory_study() -> Study:
    """用最少的 AnnData 属性组装内存研究。零开头的编号和空注释必须原样保留。"""
    obs = {
        "tag": ["01", "1", np.nan, "01", "1", "01", "3"],
        "time": [2, 2, 2, 4, 4, 6, 2],
        "kind": [None, None, None, "B", "A", "A", None],
        "well": ["", "", "", "x", "y", "y", ""],
    }
    adata = SimpleNamespace(obs_names=list("abcdefg"), obs=obs, obsm={"pc": FEATURE_VALUES[:7]})
    cells = cells_from_anndata(
        adata, clone="tag", day="time", type="kind", features="pc", columns=("well",)
    )
    q = Question("t", "成熟", "会变成什么？", "同孔培养", (4, 6), "well", start_days=(2,))
    return Study("实验", "姐妹", cells, (q,))
