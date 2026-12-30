"""只检查独立方法的公共入口。用可核对输入的预测函数代替三个外部包。"""

import csv
import gzip
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest

from methods.common import States, read_study, run


def _study(folder: Path, *, changed: bool = False, compressed: bool = True) -> Path:
    """写一份行序错开的研究。改动版交换带条码后代的类型，重写它们的特征并打乱表序。"""
    config = folder / "study.toml"
    table = "cells.csv.gz" if compressed else "cells.csv"
    config.write_text(
        f'''name = "测试"
cells = "{table}"
features = "features.npz"

[[questions]]
key = "fate"
name = "命运"
question = "成熟后是哪一类？"
shared = "同一次实验"
branch = "well"
start_days = [1, 2]
fate_days = [4, 6]
drop = ["未成熟"]

[[questions]]
key = "subset"
name = "部分类型"
question = "保留哪一类？"
shared = "同一次实验"
branch = "well"
start_days = [2]
fate_days = [6]
keep = ["C", "只在无条码细胞出现"]
''',
        encoding="utf-8",
    )
    # 最后一列是特征。B 只有带条码的后代，C 是唯一一个第 6 天可用的终点。
    rows = [
        ("02", "c", 2, "A", "", 2),
        ("01", "", 1, "", "", 1),
        ("s,3", "d", 2, "", "", 3),
        ("t1", "", 4, "A", "", 4),
        ("t2", "", 4, "未成熟", "", 5),
        ("t3", "", 6, "C", "", 6),
        ("t4", "", 6, "只在无条码细胞出现", "", 7),
        ("other", "", 8, "A", "", 8),
        ("a", "c", 4, "B" if changed else "A", "I", -92 if changed else 9),
        ("b", "c", 4, "A" if changed else "B", "II", 93 if changed else 10),
        ("c", "d", 6, "C", "I", -94 if changed else 11),
        ("d", "d", 6, "未成熟", "II", 95 if changed else 12),
    ]
    opener = gzip.open if compressed else open
    with opener(folder / table, "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cell", "clone", "day", "type", "well"])
        writer.writerows(row[:-1] for row in (rows[::-1] if changed else rows))
    order = rows[3:] + rows[:3]
    np.savez(
        folder / "features.npz",
        cell=np.array([row[0] for row in order]),
        values=np.array([[row[-1]] for row in order], dtype=float),
    )
    return config


def test_isolation_and_submission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """直接检查方法收到了哪些行，再核对输出表中带逗号的编号、缺终点列和概率。"""
    output = tmp_path / "fates.csv"

    def predict(states: States) -> np.ndarray:
        """只凭早期和无条码晚期的特征就能确定应收到哪几行，其他信息不得混进来。"""
        assert states.n_start == 3
        assert states.n_types == 2
        assert states.features.base is None
        np.testing.assert_array_equal(states.features[:, 0], np.arange(1, 8))
        np.testing.assert_array_equal(states.day, [1, 2, 2, 4, 4, 6, 6])
        np.testing.assert_array_equal(states.outcome, [-1, -1, -1, 0, -1, 1, -1])
        return np.array([[0, 1], [0.25, 0.75], [1, 0]])

    path = _study(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["test", str(path), "--question", "fate", "--out", str(output)]
    )
    run(predict)
    before = output.read_bytes()
    with output.open(encoding="utf-8", newline="") as file:
        header, *rows = csv.reader(file)
    assert header == ["cell", "A", "B", "C"]
    assert [row[0] for row in rows] == ["01", "02", "s,3"]
    np.testing.assert_array_equal(
        np.array([row[1:] for row in rows], float), [[0, 0, 1], [0.25, 0, 0.75], [1, 0, 0]]
    )
    _study(tmp_path, changed=True, compressed=False)
    run(predict)
    assert output.read_bytes() == before


def test_class_list_and_days(tmp_path: Path) -> None:
    """keep 中只有无条码的类型也不能成为结局，其他日期的细胞不能进入模型。"""
    states, cells, names, columns = read_study(_study(tmp_path), "subset")
    assert [r.cell for r in cells] == ["02", "s,3"]
    assert names == ["C"] and columns == [0]
    np.testing.assert_array_equal(states.features[:, 0], [2, 3, 6, 7])
    np.testing.assert_array_equal(states.outcome, [-1, -1, 0, -1])


def test_sample_keeps_all_required_cells(tmp_path: Path) -> None:
    """抽样不依赖表序，也不能让任何带条码的早期细胞缺卷。"""
    before, cells, _, _ = read_study(_study(tmp_path), "fate", 6)
    after, _, _, _ = read_study(_study(tmp_path, changed=True), "fate", 6)
    assert {"02", "s,3"} <= {r.cell for r in cells if r.required}
    assert len(before.day) == 6
    np.testing.assert_array_equal(before.features, after.features)
    with pytest.raises(ValueError, match="max-cells"):
        read_study(tmp_path / "study.toml", "fate", 2)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("features.npz", "../features.npz", "相对路径"),
        ("start_days = [1, 2]", "start_days = [2, 4]", "晚于"),
        ("drop =", "keep = ['A']\ndrop =", "只能填一个"),
        ("drop =", "outcome = 'maturity'\ndrop =", "类型题"),
        ("drop =", "repeat = 'batch'\ndrop =", "类型题"),
        ("drop =", "drpo =", "drpo"),
        ('drop = ["未成熟"]', "keep = []", "keep"),
        ('drop = ["未成熟"]', "drop = []", "drop"),
        ('drop = ["未成熟"]', 'keep = ["B"]', "没有可用"),
    ],
)
def test_bad_configuration(tmp_path: Path, old: str, new: str, message: str) -> None:
    """题型不符、可能暴露答案的日期和没有终点等错误必须在预测前拦住。"""
    path = _study(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_study(path, "fate")


@pytest.mark.parametrize("fault", ["duplicate", "different", "pickle", "nonfinite"])
def test_bad_features(tmp_path: Path, fault: str) -> None:
    """特征必须能按编号一一对应，不能加载对象或把非有限值交给方法。"""
    config = _study(tmp_path)
    path = tmp_path / "features.npz"
    with np.load(path) as saved:
        ids, values = saved["cell"], saved["values"]
    if fault == "pickle":
        ids = ids.astype(object)
    elif fault == "nonfinite":
        values[0] = np.inf
    else:
        ids[0] = ids[1] if fault == "duplicate" else "new"
    np.savez(path, cell=ids, values=values)
    with pytest.raises(ValueError):
        read_study(config, "fate")


def test_sample_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """默认按研究种子抽样。命令行显式传 0 仍能复现原来未设置种子的表。"""
    path = _study(tmp_path)
    output = tmp_path / "fates.csv"
    args = ["test", str(path), "--question", "fate", "--out", str(output), "--max-cells", "6"]
    monkeypatch.setattr(sys, "argv", args)

    def predict(states: States) -> np.ndarray:
        """用均匀概率让抽样保留的早期细胞直接体现在行数上。"""
        return np.full((states.n_start, states.n_types), 1 / states.n_types)

    run(predict)
    original = output.read_bytes()
    path.write_text("seed = 1\n" + path.read_text())
    run(predict)
    assert output.read_bytes() != original
    monkeypatch.setattr(sys, "argv", [*args, "--sample-seed", "0"])
    run(predict)
    assert output.read_bytes() == original


def test_cospar_zero_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    """到题目终点的总权重为零才缺答，有权重的行仍按原式归一化。"""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "methods"))
    from run_cospar import _probabilities

    mass = np.array([[0.0, 0.0], [0.1, 0.3], [0.4, 0.0]])
    with np.errstate(all="raise"):
        result = _probabilities(mass)
    assert np.isnan(result[0]).all()
    np.testing.assert_array_equal(result[1:], mass[1:] / mass[1:].sum(axis=1, keepdims=True))


def test_missing_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """只允许跳过无条码的整行缺答。带条码细胞缺答必须在写表前拒绝。"""
    path = _study(tmp_path)
    output = tmp_path / "fates.csv"
    monkeypatch.setattr(
        sys, "argv", ["test", str(path), "--question", "fate", "--out", str(output)]
    )
    values = np.array([[np.nan, np.nan], [0.25, 0.75], [1, 0]])
    run(lambda states: values)
    assert "1 个无条码早期细胞" in capsys.readouterr().err
    assert output.read_text().splitlines() == [
        "cell,A,B,C",
        "02,0.25,0.0,0.75",
        '"s,3",1.0,0.0,0.0',
    ]
    before = output.read_bytes()
    values[1] = np.nan
    with pytest.raises(SystemExit):
        run(lambda states: values)
    error = capsys.readouterr().err
    assert "带条码" in error and "02" in error
    assert output.read_bytes() == before


@pytest.mark.parametrize("row", [[1], [1, 1], [-0.1, 1.1], [0, np.nan], [np.inf, np.inf]])
def test_reject_bad_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: list[float]
) -> None:
    """方法返回的概率不合规时退出，不能写出看起来能用的答卷。"""
    path = _study(tmp_path)
    output = tmp_path / "invalid.csv"
    monkeypatch.setattr(
        sys, "argv", ["test", str(path), "--question", "fate", "--out", str(output)]
    )
    with pytest.raises(SystemExit) as error:
        run(lambda states: np.tile(row, (states.n_start, 1)))
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("source", ["unbarcoded", "early", "fixed", "all"])
def test_coordinates_do_not_change_inputs(tmp_path: Path, source: str) -> None:
    """坐标来源只作说明，不能改变方法看到的细胞、特征和结局。"""
    path = _study(tmp_path)
    before, *labels = read_study(path, "fate")
    path.write_text(f'coordinates = "{source}"\n' + path.read_text())
    after, *actual = read_study(path, "fate")
    assert actual == labels
    np.testing.assert_array_equal(after.features, before.features)
    np.testing.assert_array_equal(after.day, before.day)
    np.testing.assert_array_equal(after.outcome, before.outcome)


@pytest.mark.parametrize(
    "field",
    ['columns = {day="time"}', 'days = {"Day 2"=2}', 'missing = ["NA"]', "cells.h5ad", "cells.tsv"],
)
def test_unsupported_input_format(tmp_path: Path, field: str) -> None:
    """核心能处理的新格式在独立脚本需先整理，不能忽略配置或误报未知字段。"""
    folder = tmp_path / "my data"
    folder.mkdir()
    path = _study(folder)
    text = path.read_text()
    path.write_text(field + "\n" + text if "=" in field else text.replace("cells.csv.gz", field))
    with pytest.raises(ValueError) as error:
        read_study(path, "fate")
    assert "不认识" not in str(error.value)
    for name in ("cell", "clone", "day", "type", "CSV", ".npz"):
        assert name in str(error.value)
    assert shlex.split(str(error.value).splitlines()[-1]) == [
        "uv",
        "run",
        "splitfate",
        "export",
        str(path),
        "--out",
        str(folder / "standard"),
    ]
