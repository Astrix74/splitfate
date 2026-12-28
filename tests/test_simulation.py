"""独立抽样核对模拟真值，再只凭写出的谱系表、表达和答卷重算得分并检查三种故障。"""

import csv
import gzip
import tomllib
from pathlib import Path

import numpy as np
import pytest

from splitfate import simulation
from splitfate.models.walk import fate_probabilities
from splitfate.types import Array


def _sample_scores(rng: np.random.Generator) -> Array:
    """同一个表达配两份独立的隐藏量，两次命运概率的内积就能估计只看表达时的一致率。"""
    x, h, other = rng.normal(size=(3, 10_000))

    def probabilities(hidden: Array) -> Array:
        """按题面直接算指数再归一化，不使用演示的求积或概率函数。"""
        weights = np.exp(np.stack([2.5 * x + 2 * hidden, -2.5 * x + 2 * hidden, x * 0], axis=1))
        return weights / weights.sum(axis=1, keepdims=True)

    p, q = probabilities(h), probabilities(other)
    marginal = p.mean(axis=0)
    chance = marginal @ marginal
    total = 1 - chance
    ceiling = ((p * p).sum(axis=1).mean() - chance) / total
    seen = ((p * q).sum(axis=1).mean() - chance) / total
    # 独立抽一次孔内比例，直接量出同孔混合度和比例相对祖先的波动。
    gamma = rng.standard_gamma(8 * p)
    well = gamma / gamma.sum(axis=1, keepdims=True)
    within = (1 - (well**2).sum(axis=1).mean()) / total
    between = ((well - p) ** 2).sum(axis=1).mean() / total
    return np.array([*marginal, ceiling, seen, within, between])


def test_quadrature_matches_sampling() -> None:
    """用 64 批独立抽样估计各项标准误，并核对 docs/specs/demos.md 公布的舍入值。"""
    exact = simulation.exact_scores()
    values = np.array(
        [exact[k] for k in ("A", "B", "C", "ceiling", "seen_only", "within", "between")]
    )
    expected = [0.379, 0.379, 0.241, 0.557, 0.389, 0.394, 0.049]
    np.testing.assert_allclose(values, expected, rtol=0, atol=0.0005)
    rng = np.random.default_rng(0)
    batches = np.stack([_sample_scores(rng) for _ in range(64)])
    error = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))
    assert (np.abs(values - batches.mean(axis=0)) < 4 * error).all()


def _read(folder: Path) -> tuple[dict[str, Array], Array]:
    """独立读回配置引用的文件，按细胞编号对齐特征，保留未交给判卷程序的祖先编号。"""
    config = tomllib.loads((folder / "study.toml").read_text(encoding="utf-8"))
    with gzip.open(folder / config["cells"], "rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        table = dict(zip(header, np.asarray(list(reader)).T, strict=True))
    with np.load(folder / config["features"], allow_pickle=False) as features:
        cells = features["cell"]
        order = cells.argsort()
        np.testing.assert_array_equal(cells[order], np.unique(table["cell"]))
        values = features["values"][order[np.searchsorted(cells[order], table["cell"])]]
    return table, values


def _records(table: dict[str, Array]) -> tuple[Array, Array]:
    """只数两个孔里成熟的带条码细胞，保留空孔，让每项检验各自选择符合条件的克隆。"""
    names = np.unique(table["clone"][table["clone"] != ""])
    counts = np.zeros((len(names), 2, 3), dtype=int)
    eligible = (table["clone"] != "") & np.isin(table["type"], ["A", "B", "C"])
    clones = np.searchsorted(names, table["clone"][eligible])
    wells = table["well"][eligible].astype(int) - 1
    labels = np.searchsorted(["A", "B", "C"], table["type"][eligible])
    np.add.at(counts, (clones, wells, labels), 1)
    return names, counts


def _forecast(folder: Path, name: str, names: Array) -> Array:
    """按条码取答卷，不依赖写入的克隆次序。"""
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        assert next(reader) == ["clone", "A", "B", "C"]
        rows = {clone: list(map(float, values)) for clone, *values in reader}
    assert set(rows) == set(names)
    return np.array([rows[clone] for clone in names])


def _score(counts: Array, forecasts: Array) -> Array:
    """把 docs/specs/scoring.md 的两孔参考实现按克隆向量化，同时给多份答卷计分。"""
    paired = (counts.sum(axis=2) > 0).all(axis=1)
    records = counts[paired]
    p = records / records.sum(axis=2, keepdims=True)
    n = len(p)
    y = p.mean(axis=1)
    agree = (((p.sum(axis=1) ** 2).sum(axis=1) - (p * p).sum(axis=(1, 2))) / 2).mean()
    pi = y.mean(axis=0)
    chance = pi @ pi - ((y - pi) ** 2).sum() / (n * (n - 1))
    total = 1 - chance
    f = forecasts[:, paired]
    scores = 1 - (1 - 2 * (f * y).sum(axis=2) + (f * f).sum(axis=2)).mean(axis=1) / total
    return np.r_[(agree - chance) / total, scores]


def _split(counts: Array) -> Array:
    """按 docs/specs/scoring.md 另选两个孔各有至少两个成熟细胞的克隆，在这批克隆上重算分母。"""
    records = counts[(counts.sum(axis=2) >= 2).all(axis=1)]
    n = len(records)
    sizes = records.sum(axis=2)
    first, second = (records / sizes[:, :, None]).transpose(1, 0, 2)
    y = (first + second) / 2
    chance = ((y.sum(axis=0) ** 2).sum() - (y**2).sum()) / (n * (n - 1))
    undecided = (1 - (first * second).sum(axis=1).mean()) / (1 - chance)
    same = (records * (records - 1)).sum(axis=2) / (sizes * (sizes - 1))
    within = (1 - same.mean()) / (1 - chance)
    return np.array([within, undecided - within])


def test_scores_from_files(tmp_path: Path) -> None:
    """按多个种子的文件分别估计上限、两份答卷得分和拆分，另核对默认演示的单次误差。"""
    exact = simulation.exact_scores()
    expected = [exact[key] for key in ("ceiling", "ceiling", "seen_only", "within", "between")]
    estimates = []
    for seed in range(10):
        simulation.write_study(tmp_path, seed)
        table, _ = _read(tmp_path)
        names, counts = _records(table)
        full = _forecast(tmp_path, "full_start", names)
        seen = _forecast(tmp_path, "seen_only", names)
        estimates.append(np.r_[_score(counts, np.stack([full, seen])), _split(counts)])
    np.testing.assert_allclose(estimates[0], expected, atol=0.05, rtol=0)
    np.testing.assert_allclose(np.mean(estimates, axis=0), expected, atol=0.02, rtol=0)


def test_study_and_expression(tmp_path: Path) -> None:
    """核对批次、条码、孔和特征，验证每个克隆的预测只用了应当可见的信息。"""
    path = simulation.write_study(tmp_path, 0)
    assert path == tmp_path / "study.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    (question,) = config["questions"]
    assert "ancestor" not in path.read_text(encoding="utf-8")
    assert config["batch"] == "batch" and config["library"] == "library"
    assert question["key"] == "fate" and question["branch"] == "well"
    assert question["start_days"] == [2] and question["fate_days"] == [6]
    assert question["drop"] == ["未分化"]
    table, values = _read(tmp_path)
    assert values.shape == (len(table["cell"]), 10)
    early = table["day"] == "2"
    tagged = table["clone"] != ""
    assert set(table["day"]) == {"2", "6"}
    assert len(np.unique(table["library"])) == 6
    assert set(table["type"][~early]) == {"A", "B", "C", "未分化"}
    assert np.mean(table["type"][~early] == "未分化") == pytest.approx(4 / 7, abs=0.02)
    np.testing.assert_allclose(values[:, 2:].std(axis=0), 0.3, atol=0.01)
    assert values[early, 1].std() == pytest.approx(0.3, abs=0.01)
    names, index = np.unique(table["clone"][early & tagged], return_inverse=True)
    assert len(names) == 1500
    assert len(np.unique(table["ancestor"][~tagged])) == (early & ~tagged).sum() == 3000
    for batch in ("1", "2"):
        assert len(np.unique(table["clone"][(table["batch"] == batch) & tagged])) == 750
    for well in ("1", "2"):
        np.testing.assert_array_equal(
            np.unique(table["clone"][(table["well"] == well) & tagged]), names
        )
    # 由完整概率的对数比可消去隐藏量。只看表达时，再对 C 的概率单独做一维数值积分。
    x = values[early & tagged, 0].astype(float)
    full = _forecast(tmp_path, "full_start", names)[index]
    np.testing.assert_allclose(np.log(full[:, 0] / full[:, 1]), 5 * x, atol=1e-12)
    seen = _forecast(tmp_path, "seen_only", names)[index]
    h = np.linspace(-9, 9, 1000)
    prior = np.exp(-0.5 * h**2)
    c = 1 / (1 + 2 * np.cosh(2.5 * x[::50, None]) * np.exp(2 * h))
    np.testing.assert_allclose(seen[::50, 2], (c @ prior) / prior.sum(), rtol=0, atol=1e-10)


def test_walk_score_and_excluded_cells(tmp_path: Path) -> None:
    """只把允许的细胞交给游走，按克隆取均值计分。改写全部带条码的晚期细胞后逐位复查。"""
    simulation.write_study(tmp_path, 0)
    table, values = _read(tmp_path)
    names, counts = _records(table)
    early = table["day"] == "2"
    tagged = table["clone"] != ""
    allowed = early | ~tagged

    def predict() -> Array:
        """早期细胞全部入图，只把无条码晚期细胞中的成熟类型设为终点。"""
        start = np.flatnonzero(early[allowed])
        late = np.flatnonzero(~early[allowed])
        labels = {"A": 0, "B": 1, "C": 2}
        outcome = np.array([labels.get(t, -1) for t in table["type"][allowed][late]])
        return fate_probabilities(values[allowed], start, late, outcome, tuple(labels))

    probabilities = predict()
    clone = np.searchsorted(names, table["clone"][early & tagged])
    forecast = np.zeros((len(names), 3))
    np.add.at(forecast, clone, probabilities[tagged[early]])
    forecast /= np.bincount(clone)[:, None]
    _, score = _score(counts, forecast[None])
    assert 0 < score <= simulation.exact_scores()["seen_only"] + 0.04
    values[~allowed] = np.random.default_rng(1).normal(0, 1e4, size=values[~allowed].shape)
    table["type"][~allowed] = "C"
    np.testing.assert_array_equal(predict(), probabilities)


def test_small_study_and_reproducibility(tmp_path: Path) -> None:
    """小研究按克隆数缩放，换目录仍逐字节相同，换语言只影响题目和类型的写法。"""
    first = simulation.write_study(tmp_path / "first", 0, clones=120)
    second = simulation.write_study(tmp_path / "second", 0, clones=120)
    english = simulation.write_study(tmp_path / "english", 0, "en", clones=120)
    assert english.read_text(encoding="utf-8").isascii()
    assert sum(file.stat().st_size for file in first.parent.iterdir()) <= 200_000
    for file in first.parent.iterdir():
        assert file.read_bytes() == (second.parent / file.name).read_bytes()
        if file.suffix in (".npz", ".csv"):
            assert file.read_bytes() == (english.parent / file.name).read_bytes()
    table, _ = _read(first.parent)
    assert len(np.unique(table["ancestor"][table["clone"] == ""])) == 240


@pytest.mark.parametrize("fault", ["shift", "collisions"])
def test_barcode_faults(tmp_path: Path, fault: str) -> None:
    """核对两种故障只改克隆号。撞车真值逐个条码数跨孔细胞对，不按克隆大小加权。"""
    simulation.write_study(tmp_path / "clean", 0)
    clean, original = _read(tmp_path / "clean")
    simulation.write_study(tmp_path / fault, 0, fault=fault)
    changed, features = _read(tmp_path / fault)
    np.testing.assert_array_equal(features, original)
    for key in clean.keys() - {"clone"}:
        np.testing.assert_array_equal(changed[key], clean[key])
    if fault == "shift":
        late = clean["day"] == "6"
        np.testing.assert_array_equal(changed["clone"][~late], clean["clone"][~late])
        np.testing.assert_array_equal(changed["clone"][late], np.roll(clean["clone"][late], 1))
        return

    wells: dict[str, tuple[list[str], list[str]]] = {}
    for name, well, ancestor in zip(
        changed["clone"], changed["well"], changed["ancestor"], strict=True
    ):
        if name and well:
            wells.setdefault(name, ([], []))[int(well) - 1].append(ancestor)
    truth = []
    for left, right in wells.values():
        assert left and right and set(left) == set(right)
        truth.append(np.mean(np.not_equal.outer(left, right)))
    assert np.mean(truth) == pytest.approx(0.08, abs=0.01)


def test_environment(tmp_path: Path) -> None:
    """偏好让打乱后的上限为负。扣掉偏好后应恢复到两孔仍由祖先决定的那部分真值。"""
    simulation.write_study(tmp_path, 0, fault="environment")
    table, _ = _read(tmp_path)
    _, counts = _records(table)
    records = counts[(counts.sum(axis=2) > 0).all(axis=1)]
    left, right = (records / records.sum(axis=2, keepdims=True)).transpose(1, 0, 2)
    a, b = left.mean(axis=0), right.mean(axis=0)
    assert a[0] - b[0] > 0.2 and b[1] - a[1] > 0.2
    pooled = (a + b) / 2
    assert (a @ b - pooled @ pooled) / (1 - pooled @ pooled) < -0.03
    adjusted = ((left * right).sum(axis=1).mean() - a @ b) / (1 - (a @ a + b @ b) / 2)
    # 两孔共同的概率波动各缩为原先的 3/4，协方差缩为 9/16。
    exact = simulation.exact_scores()
    pi = np.array([exact[k] for k in ("A", "B", "C")])
    marginal = 0.75 * pi + [0.25, 0, 0]
    expected = 0.75**2 * (1 - pi @ pi) * exact["ceiling"] / (1 - marginal @ marginal)
    assert adjusted == pytest.approx(expected, abs=0.05)
