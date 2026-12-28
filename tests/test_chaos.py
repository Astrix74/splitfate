"""用已知的一步运动、可逐点核对的近邻和完整的演示试卷检查混沌 Bench。"""

from collections.abc import Mapping
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from splitfate.data.config import load_bench
from splitfate.data.tables import read_exams
from splitfate.demos import chaos
from splitfate.models.baselines import CLASSIFIERS, cross_fit, fold_numbers
from splitfate.types import Array


def _grade(branches: tuple[Array, ...], forecasts: Mapping[str, Array]) -> dict[str, float]:
    """按 docs/specs/scoring.md 独立核对上限和得分。这里每组分支数相同，可以一起计算。"""
    n = len(branches)
    p = np.stack(branches)
    b = p.shape[1]
    ybar = p.mean(axis=1)
    agree = ((p.sum(1) ** 2).sum(1) - (p * p).sum((1, 2))).mean() / (b * (b - 1))
    pi = ybar.mean(0)
    chance = pi @ pi - ((ybar - pi) ** 2).sum() / (n * (n - 1))
    total = 1 - chance
    result = {"ceiling": (agree - chance) / total}
    for name, f in forecasts.items():
        result[name] = 1 - np.mean(1 - 2 * (f * ybar).sum(1) + (f * f).sum(1)) / total
    return result


def test_lorenz_step() -> None:
    """用有理数算出从 (1, 2, 3) 走 0.01 的结果，核对方程参数和四阶积分。"""
    expected = [1.106680184362552, 2.242172319207657, 2.9430909215849472]
    actual = chaos._advance(np.array([[1.0], [2.0], [3.0]]), 1)
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-14, rtol=0)


def test_independent_offsets_at_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """小球从中线右侧一个标准差处出发。刚分开时，两份都越过中线的概率应是单份的平方。"""
    monkeypatch.setattr(chaos, "_TIMES", (0.0,))
    starts = np.zeros((3, 20_000))
    starts[0] = 0.05
    left = chaos._branches(starts, 2, np.random.default_rng(0))[0]
    probability = NormalDist().cdf(-1)
    np.testing.assert_allclose(left.mean(axis=0), probability, atol=0.01)
    assert left.all(axis=1).mean() == pytest.approx(probability**2, abs=0.005)


def test_reference_tracks_each_neighbor_into_the_future(monkeypatch: pytest.MonkeyPatch) -> None:
    """小样本上穷举距离，沿每位近邻自己的轨迹核对全部结局，特别是最后一个起点的未来。"""
    monkeypatch.setattr(chaos, "_TRAJECTORIES", 3)
    monkeypatch.setattr(chaos, "_STARTS_PER_TRAJECTORY", 2)
    monkeypatch.setattr(chaos, "_NEIGHBORS", 2)
    rng = np.random.default_rng(17)
    positions = [chaos._starts(rng, 3).T]
    for _ in range(11):
        positions.append(chaos._advance(positions[-1].T, 150).T)
    train = np.vstack(positions[:2]) + rng.normal(0, 1.5, size=(6, 3))
    queries = np.random.default_rng(0).uniform([-20, -30, 0], [20, 30, 50], size=(32, 3))
    forecasts = chaos._reference(queries, np.random.default_rng(17))
    for g, point in enumerate(queries):
        nearest = np.argsort(np.linalg.norm(train - point, axis=1))[:2]
        for i in range(11):
            left = [positions[i + j // 3][j % 3, 0] < 0 for j in nearest]
            assert forecasts[i, g] == np.mean(left)


def test_seed_and_independent_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """缩小规模后重复出题。记录三批起点，检查训练轨迹与考题、对照没有重用同一批位置。"""
    monkeypatch.setattr(chaos, "_WARMUP", 10)
    monkeypatch.setattr(chaos, "_STRIDE", 10)
    monkeypatch.setattr(chaos, "_GROUPS", 64)
    monkeypatch.setattr(chaos, "_TRAJECTORIES", 64)
    monkeypatch.setattr(chaos, "_STARTS_PER_TRAJECTORY", 10)
    starts = chaos._starts
    batches = []

    def record(rng: np.random.Generator, count: int) -> Array:
        """保留分开前的准确位置，便于区分起点相同和恰好落在同一边。"""
        points = starts(rng, count)
        batches.append(points.copy())
        return points

    monkeypatch.setattr(chaos, "_starts", record)
    config = chaos.write_bench(tmp_path / "first", 17)
    copies = chaos.many_copies(17)
    assert np.unique(np.hstack(batches), axis=1).shape == (3, 3 * 64)
    bench = load_bench(config)
    assert bench.seed == 17
    exam = read_exams(bench, {})[0][0]
    assert np.std(exam.features - batches[0].T) == pytest.approx(1.5, abs=0.25)
    # 远离中线时，微小偏移几乎不可能改变左右，能直接检查对照的类别列序。
    x = batches[-1][0]
    far = abs(x) > 0.5
    left = np.stack(copies[0.0])[:, :, exam.classes.index("左边")]
    assert (left[far] == (x[far, None] < 0)).all()

    # 语言选择不能改变左右的定义、参考模型的概率和观测噪声。
    english = chaos.write_bench(tmp_path / "english", 17, "en")
    assert english.read_text(encoding="utf-8").isascii()
    original, _ = read_exams(bench, {"ref": config.parent / "reference.csv"})
    translated, _ = read_exams(load_bench(english), {"ref": english.parent / "reference.csv"})
    for zh, en in zip(original, translated, strict=True):
        assert all(name.isascii() for name in en.classes)
        np.testing.assert_array_equal(zh.features, en.features)
        np.testing.assert_array_equal(zh.branches, en.branches)
        np.testing.assert_array_equal(zh.predictions["ref"], en.predictions["ref"])

    again = chaos.write_bench(tmp_path / "again", 17)
    changed = chaos.write_bench(tmp_path / "changed", 18)
    for file in config.parent.iterdir():
        assert file.read_bytes() == (again.parent / file.name).read_bytes()
        assert file.read_bytes() != (changed.parent / file.name).read_bytes()
    for time, groups in chaos.many_copies(17).items():
        np.testing.assert_array_equal(copies[time], groups)


def test_full_bench(tmp_path: Path) -> None:
    """按默认规模从文件判卷，核对 docs/specs/demos.md 的混沌演示量级和阈值。"""
    config = chaos.write_bench(tmp_path, 0)
    assert config == tmp_path / "bench.toml"
    bench = load_bench(config)
    assert (bench.folds, bench.repeats) == (5, 1)
    exams, _ = read_exams(bench, {"reference": tmp_path / "reference.csv"})
    copies = chaos.many_copies(0)
    assert list(copies) == [exam.time for exam in exams] == [1.5 * i for i in range(11)]

    # 依次为参考答卷得分、两份上限和 24 份上限。独立模拟与 docs/specs/demos.md 中的样本会有抽样波动。
    expected = {
        0.0: (0.88, 1.00, 0.99),
        1.5: (0.30, 0.97, 0.95),
        3.0: (0.06, 0.83, 0.83),
        4.5: (0.01, 0.42, 0.40),
        6.0: (0.00, 0.08, 0.08),
        9.0: (0.00, -0.04, 0.01),
    }
    for exam in exams:
        time = exam.time
        assert time is not None
        assert len(exam.groups) == exam.graded.sum() == 1_500
        assert exam.features.shape == (1_500, 3)
        assert exam.classes == ("右边", "左边")
        for groups, count in ((exam.branches, 2), (copies[time], 24)):
            p = np.stack(groups)
            assert p.shape == (1_500, count, 2)
            assert ((p == 0) | (p == 1)).all() and (p.sum(axis=2) == 1).all()
        votes = exam.predictions["reference"] * 400
        np.testing.assert_allclose(votes, votes.round(), atol=1e-12, rtol=0)
        scores = _grade(exam.branches, exam.predictions)
        ceiling = scores["ceiling"]
        control = _grade(copies[time], {})["ceiling"]
        assert abs(ceiling - control) <= 0.10
        if time in expected:
            actual = scores["reference"], ceiling, control
            np.testing.assert_allclose(actual, expected[time], atol=0.06, rtol=0)
        if time == 0:
            folds = fold_numbers(exam.groups, bench.folds, bench.repeats, bench.seed)
            forecasts = {
                name: cross_fit(exam, factory, folds, bench.seed)
                for name, factory in CLASSIFIERS.items()
            }
            builtin = _grade(exam.branches, forecasts)
            assert builtin["forest"] > 0.7
            for name in ("forest", "logistic"):
                assert builtin[name] == pytest.approx(0.86, abs=0.06)
        if time == 1.5:
            assert ceiling > 0.9 and scores["reference"] < 0.4
        if time >= 9:
            assert abs(ceiling) <= 0.10 and abs(control) <= 0.10
