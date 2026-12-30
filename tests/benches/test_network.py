"""用小型模拟克隆核对网络的选参、留出预测和配对汇总。"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from benches import network
from splitfate import Array, Bench, run, write_clone_study


def test_inner_clones() -> None:
    """相邻克隆即使大小相同也应分开计数，每个克隆恰好验证一次。"""
    sizes = np.array([2, 2, 1, 4, 3, 3, 1, 1, 1])
    weight = np.repeat(1 / sizes, sizes)
    seen = np.zeros(len(weight))
    folds = list(network._folds(weight))
    assert len(folds) == 3
    for held, counts in folds:
        seen += held
        starts = sizes.cumsum() - sizes
        np.testing.assert_array_equal(held, np.repeat(held[starts], sizes))
        np.testing.assert_array_equal(counts, sizes[held[starts]])
        assert len(counts) == 3
    np.testing.assert_array_equal(seen, 1)


def test_clone_loss() -> None:
    """第一个克隆两行预测平均后正好命中，只有第二个克隆贡献误差。"""
    f = np.array([[1, 0], [0, 1], [0.25, 0.75]])
    y = np.array([[0.5, 0.5], [0.5, 0.5], [1, 0]])
    assert network._loss(f, y, np.array([2, 1])) == 2 * 0.75**2


def test_network_scaling() -> None:
    """一个克隆有两行，训练均值按克隆等权。常数特征在验证时可以变化。"""
    x = np.array([[0, 0.1], [2, 0.1], [5, 0.1]])
    scaler = network._scaler(x, np.array([0.5, 0.5, 1]))
    np.testing.assert_array_equal(scaler.mean_, [3, 0.1])
    np.testing.assert_allclose(scaler.scale_, [np.sqrt(4.5), 1])
    np.testing.assert_array_equal(scaler.transform([[3, 2.1]]), [[0, 2]])


def test_expansion() -> None:
    """两行观测均分一个克隆的权重，按命运比例拆分后不保留零权重。"""
    y = np.array([[0.25, 0, 0.75], [0.25, 0, 0.75], [0, 1, 0]])
    x, labels, weights = network._expand(np.arange(3)[:, None], y, np.array([0.5, 0.5, 1]))
    np.testing.assert_array_equal(x[:, 0], [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(labels, [0, 2, 0, 2, 1])
    np.testing.assert_array_equal(weights, [0.125, 0.375, 0.125, 0.375, 1])


def test_missing_classes() -> None:
    """两类和单类训练折都按原列号给出预测，固定种子重训逐位一致。"""
    x = np.arange(8.0)[:, None]
    y = np.eye(4)[[1, 3] * 4]
    params = network.Params(4, 1.0, 3)

    def predict(target: Array) -> Array:
        """每次从新模型开始，避免复用缓存掩盖随机差异。"""
        model = network._Ensemble(x, target, np.ones(len(x)), params)
        return model.predict(x)

    answers = predict(y)
    np.testing.assert_array_equal(answers, predict(y))
    assert answers.shape == (5, 8, 4)
    np.testing.assert_array_equal(answers[:, :, [0, 2]], 0)
    np.testing.assert_allclose(answers.sum(axis=2), 1)
    assert not np.array_equal(answers[0], answers[1])
    single = np.tile(y[1], (len(x), 1))
    np.testing.assert_array_equal(predict(single), np.stack([single] * 5))


@pytest.fixture
def small_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """只缩小候选参数和轮数，保留三折选参与全部五个种子。"""
    monkeypatch.setattr(network, "GRID", (network.Params(3, 2.0, 1), network.Params(5, 1.0, 2)))


def test_network_holdout(small_grid: None) -> None:
    """交给公开判卷接口，改变第一个克隆的全部结局，逐一检查它的六份答卷。"""
    names = [f"g{i}" for i in range(12)]
    observations = {"clone": np.repeat(names, 2), "x": np.arange(24)}

    def forecasts(first: str) -> dict[str, Array]:
        """让同一份训练数据在平均答卷和五份单种子答卷间共享。"""
        outcomes = {
            "clone": np.repeat(names, 2),
            "branch": np.array(["a", "b"] * 12),
            "outcome": np.array([first] * 2 + ["A", "B", "B", "B"] * 5 + ["A", "A"]),
        }
        bench = Bench("试题", "类型", "同孔", outcomes, observations, folds=2, repeats=1)
        models, counts = network._models()
        result = run(bench, models=models, learning_curve=False)
        assert counts.total() == 2
        answers = {c.clone: c.forecasts for c in result.clones}
        for row in answers.values():
            seeds = [row[f"seed_{i}"] for i in range(5)]
            np.testing.assert_allclose(row["network"], np.mean(seeds, axis=0), atol=1e-15, rtol=0)
        return {name: np.asarray(answers["g0"][name]) for name in models}

    before, after = forecasts("A"), forecasts("B")
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])


def test_network_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """样本过少或主分析数据被替换时，网络不得开始选参。"""
    write_clone_study(tmp_path / "culture", seed=7, clones=60)
    monkeypatch.setattr(network, "_models", lambda: pytest.fail("提前建模"))
    dest = tmp_path / "network.json"
    with pytest.raises(ValueError, match="100"):
        network.compare(tmp_path, dest, strack=True)
    monkeypatch.setattr(network, "preflight", lambda study: None)
    (tmp_path / "culture.json").write_text('{"inputs": []}')
    with pytest.raises(ValueError, match="指纹"):
        network.compare(tmp_path, dest, strack=True)


@pytest.mark.parametrize("dataset", ["larry", "strack"])
@pytest.mark.usefixtures("small_forest")
def test_network_report(
    dataset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_grid: None
) -> None:
    """从模拟谱系生成汇总，核对三种配对方向、选参次数和可复算信息。"""
    folder = tmp_path / dataset
    config = write_clone_study(folder / "culture", seed=7, clones=60)
    config.write_text("folds = 2\nrepeats = 1\n" + config.read_text())
    monkeypatch.setattr(network, "_BENCHES", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["network.py", dataset, "--data", str(folder), "--details", str(tmp_path / "details")],
    )
    if dataset == "strack":
        inputs = [asdict(item) for item in network.load_study(config).inputs]
        (folder / "results").mkdir()
        (folder / "results/culture.json").write_text(json.dumps({"inputs": inputs}))
        called = []
        monkeypatch.setattr(network, "preflight", lambda study: called.append(study))
    network.main()
    assert (tmp_path / "details/clones-fate.csv").is_file()
    text = (folder / "results/network.json").read_text()
    report = json.loads(text)
    assert str(tmp_path) not in text and "forecasts" not in text
    assert report["software"]["scikit-learn"] and len(report["inputs"]) == 2
    assert report["settings"]["seed"] == 7
    if dataset == "strack":
        assert len(called) == 1
        assert set(report["metrics"]["entries"]) == set(report["entries"])
    assert report["recipe"]["seeds"] == list(range(5))
    assert sum(p["selected"] for p in report["candidates"]) == 2
    entries = report["entries"]
    for name in ["network", *(f"seed_{i}" for i in range(5))]:
        for key, reference in (
            ("baseline", "logistic"),
            ("walk", "walk_fit"),
            ("forest", "forest"),
        ):
            delta = entries[name][f"versus_{key}"]
            expected = entries[name]["score"]["estimate"] - entries[reference]["score"]["estimate"]
            assert delta["estimate"] == pytest.approx(expected, abs=1e-14)
            assert delta["low"] < delta["high"]


@pytest.mark.parametrize(
    ("dataset", "label"), [("larry", "2"), ("celltag", "神经网络"), ("strack", "STRACK")]
)
def test_network_record(dataset: str, label: str) -> None:
    """把锁定的参数、内置答卷和文中的分差逐项对回三套实验的程序输出。"""
    root = Path(__file__).parents[2]
    folder = root / f"benches/{dataset}/results"
    original = json.loads((folder / "culture.json").read_bytes())
    report = json.loads((folder / "network.json").read_bytes())
    assert report["inputs"] == original["inputs"]
    for field in ("seed", "folds", "repeats", "draws", "walk"):
        assert report["settings"][field] == original["settings"][field]
    assert report["settings"]["learning_curve"] is False
    assert report["recipe"]["seeds"] == list(network._SEEDS) == list(range(5))
    assert report["recipe"]["inner_seed"] == network._INNER_SEED
    for key, value in network._TRAINING.items():
        assert report["recipe"][key] == value
    fate = next(q["result"] for q in original["questions"] if q["key"] == "fate")
    assert report["graded"] == fate["counts"]["graded"]
    assert report["ceiling"] == fate["ceiling"]
    for key, entry in fate["entries"].items():
        assert report["entries"][key] == {**entry, "learning_curve": None}
    candidates = report["candidates"]
    assert (
        sum(c["selected"] for c in candidates)
        == original["settings"]["folds"] * original["settings"]["repeats"]
    )
    for params, candidate in zip(network.GRID, candidates, strict=True):
        assert candidate == {**asdict(params), "selected": candidate["selected"]}
    text = (root / "docs/research/network.md").read_text()
    row = f"| {label} |"
    for field in ("score", "versus_baseline", "versus_forest", "versus_walk"):
        interval = report["entries"]["network"][field]
        estimate, low, high = (100 * interval[k] for k in ("estimate", "low", "high"))
        row += f" {estimate:.1f} [{low:.1f}, {high:.1f}] |"
    assert row in text.splitlines()
