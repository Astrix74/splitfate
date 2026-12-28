"""先在四个格子上手算转移和最高分，再把小世界当作普通试题读回判卷。"""

from pathlib import Path

import numpy as np
import pytest

from splitfate.data.config import load_bench
from splitfate.data.tables import read_exams
from splitfate.demos import world
from splitfate.scoring.shares import grade


def test_four_cells() -> None:
    """在 2×2 的冰面上向上走一步。每格就是一个区，撞墙的概率要累加到原格。"""
    # 行列都按左上、右上、左下、右下排序。左上角向上和向左都会撞墙。
    up = np.array([[17, 3, 0, 0], [3, 17, 0, 0], [14, 0, 3, 3], [0, 14, 3, 3]]) / 20
    moves, _ = world._grid(2)
    np.testing.assert_allclose(world._transitions(moves)[0], up)

    # 第二步向右。从左下格出发，核对四个落点的概率，检查两步的相乘次序。
    (_, start, _), (_, full, half), (_, end, _) = world._forecasts(np.array([[0, 1]]), side=2)
    np.testing.assert_array_equal(start.reshape(4, 4), np.eye(4))
    np.testing.assert_allclose(full.reshape(4, 4), up)
    np.testing.assert_allclose(half[0], np.array([[10, 10, 0, 0], [7, 7, 3, 3]]) / 20)
    np.testing.assert_allclose(end[0, 1, 0], np.array([51, 205, 51, 93]) / 400)

    # 四个起点等可能，总体比例为 (17,17,3,3)/40，碰巧一致率为 149/400。
    # 同格出发的一致率是 256/400，只固定行号则是 158/400，总变异为 251/400。
    assert world._best_score(full) == pytest.approx(107 / 251)
    assert world._best_score(half) == pytest.approx(9 / 251)


def test_independent_slips() -> None:
    """从第 5 行第 4 列向上走一步。两次落点的联合概率应为各自概率的乘积。"""
    # 走对就进左上区，向左偏仍在左下区，向右偏进右下区。
    starts = np.full(50_000, 4 * 8 + 3)
    up = np.zeros((len(starts), 1), dtype=int)
    first, second = world._walk(starts, up, np.random.default_rng(0))[1].T
    pairs = np.bincount(4 * first + second, minlength=16).reshape(4, 4)
    probabilities = [0.70, 0.0, 0.15, 0.15]
    np.testing.assert_allclose(
        pairs / len(starts), np.outer(probabilities, probabilities), atol=0.01
    )


def test_reference_scores() -> None:
    """与 docs/specs/demos.md 逐项核对，允许成绩单保留一位小数产生的舍入误差。"""
    scores = world.exact_scores(0)
    assert list(scores) == [0, 1, 2, 4, 8, 16, 32]
    expected = [
        (100, 33.3),
        (85.4, 30.6),
        (77.0, 29.2),
        (66.3, 26.6),
        (53.1, 28.0),
        (38.8, 27.2),
        (30.0, 26.5),
    ]
    np.testing.assert_allclose(np.array(list(scores.values())) * 100, expected, rtol=0, atol=0.05)
    assert scores != world.exact_scores(1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bench_and_forecasts(tmp_path: Path, seed: int) -> None:
    """通过公开接口读表和判卷，检查每个步数的两份答卷只使用各自允许的信息。"""
    folder = tmp_path / "world"
    path = world.write_bench(folder, seed)
    assert path == folder / "bench.toml"
    bench = load_bench(path)
    assert (bench.seed, bench.folds, bench.repeats) == (seed, 5, 1)
    exams, _ = read_exams(
        bench, {name: folder / f"{name}.csv" for name in ("full_start", "row_only")}
    )
    scores = world.exact_scores(seed)
    assert [exam.time for exam in exams] == list(scores)
    for exam in exams:
        assert len(exam.groups) == 1_500 and exam.graded.all()
        branches = np.stack(exam.branches)
        assert branches.shape == (1_500, 2, 4)
        np.testing.assert_array_equal(exam.rows, np.arange(1_500))
        assert exam.features.shape == (1_500, 17)
        rows, plans = exam.features[:, 0], exam.features[:, 1:]
        assert set(rows) == set(range(1, 9))
        assert np.isin(plans, (0, 1)).all() and (plans.sum(axis=1) == 1).all()

        # 同一行、同一套指令的所有组，隐藏列号后都应给出相同的预测。
        _, first, index = np.unique(exam.features, axis=0, return_index=True, return_inverse=True)
        assert len(first) == 8 * 16
        half = exam.predictions["row_only"]
        np.testing.assert_array_equal(half, half[first][index])
        if exam.time == 0:
            full = exam.predictions["full_start"]
            for branch in (0, 1):
                np.testing.assert_array_equal(full, branches[:, branch])
            for i, area in enumerate(exam.classes):
                np.testing.assert_array_equal(
                    half[:, i], np.where((rows <= 4) == ("上" in area), 0.5, 0)
                )

        assert exam.time is not None
        ceiling, visible = scores[exam.time]
        result = grade(exam.branches, exam.predictions, draws=20, seed=seed)
        assert result.ceiling.estimate == pytest.approx(ceiling, abs=0.06)
        assert result.entries["full_start"].score.estimate == pytest.approx(ceiling, abs=0.06)
        assert result.entries["row_only"].score.estimate == pytest.approx(visible, abs=0.06)


def test_reproducible_files(tmp_path: Path) -> None:
    """更换目录后同一种子的五个文件逐字节相同，换种子时各表都应随之改变。"""
    first = world.write_bench(tmp_path / "first", 17)
    again = world.write_bench(tmp_path / "again", 17)
    changed = world.write_bench(tmp_path / "changed", 18)
    for file in first.parent.iterdir():
        assert file.read_bytes() == (again.parent / file.name).read_bytes()
        assert file.read_bytes() != (changed.parent / file.name).read_bytes()


def test_language_preserves_exam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """切换语言只换题目和类别的说法，不改变模拟、特征、类别顺序和两份参考答卷。"""
    monkeypatch.setattr(world, "_GROUPS", 64)
    exams = []
    for lang in ("zh", "en"):
        folder = tmp_path / lang
        config = world.write_bench(folder, 0, lang)
        if lang == "en":
            assert config.read_text(encoding="utf-8").isascii()
        files = {name: folder / f"{name}.csv" for name in ("full_start", "row_only")}
        exams.append(read_exams(load_bench(config), files)[0])
    for zh, en in zip(*exams, strict=True):
        assert all(name.isascii() for name in en.classes)
        np.testing.assert_array_equal(zh.features, en.features)
        np.testing.assert_array_equal(zh.branches, en.branches)
        for name in files:
            np.testing.assert_array_equal(zh.predictions[name], en.predictions[name])
