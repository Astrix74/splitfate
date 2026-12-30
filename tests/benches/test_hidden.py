"""用已知噪声和命运分布检验协方差、上限校准、模拟计分与判断表。"""

import json

import numpy as np
import pytest

from benches.cohort import Cohort
from benches.dose import draws
from benches.hidden import (
    calibrate,
    ceiling,
    covariance,
    directions,
    experiment,
    interpret,
    signal,
    simulate,
    summarize,
)


def test_covariance() -> None:
    """枚举独立状态与细胞噪声，克隆大小交替变化，估计均值应精确等于生成协方差。"""
    from itertools import product

    states = np.array([[2.0, 1.0], [-1.0, 2.0]])
    noise = np.array([[1.0, 0.0], [0.5, 1.0]])
    estimates = []
    for signs in product((-1, 1), repeat=7):
        a, b, *eps = signs
        xs = [
            a * states[0] + np.outer(eps[:2], noise[0]),
            b * states[1] + np.outer(eps[2:], noise[1]),
        ]
        estimates.append(covariance(xs))
    np.testing.assert_allclose(
        np.mean(estimates, axis=0), [states.T @ states / 2, noise.T @ noise / 2], atol=1e-13
    )


def test_directions() -> None:
    """最弱十维仍须有正信号，广义排序受噪声影响，三类方向各自单位信号方差。"""
    s = np.diag([0, *range(1, 26)])
    e = np.diag(np.arange(1, 27) ** 3)
    axes = directions(s, e)
    for name, basis in axes.items():
        np.testing.assert_allclose(basis.T @ s @ basis, np.eye(basis.shape[1]), atol=1e-12)
        assert (
            set(np.flatnonzero(basis.any(1)))
            == {"high": set(range(1, 11)), "low": set(range(16, 26)), "all": set(range(1, 26))}[
                name
            ]
        )


def test_calibration() -> None:
    """隐藏份额为零时删去独立量不影响命运，改变份额后仍校准到同一双孔上限。"""
    rng = np.random.default_rng(2)
    u, v = rng.normal(size=(2, 300, 3))
    base = np.log([0.15, 0.55, 0.3])
    paired = np.arange(300) % 3 != 0
    np.testing.assert_array_equal(signal(u, v, 0), signal(u, -v, 0))
    for h in (0, 0.25, 0.5, 0.75):
        x = signal(u, v, h)
        np.testing.assert_allclose(x, np.sqrt(1 - h) * u + np.sqrt(h) * v)
        strength, p, actual = calibrate(base, x, paired, 42)
        assert strength > 0
        assert actual == pytest.approx(42, abs=1e-8)
        q = p[paired]
        t = (1 - q @ q.T)[~np.eye(len(q), dtype=bool)].mean()
        assert 100 * (1 - (1 - (q * q).sum(1)).mean() / t) == pytest.approx(42, abs=1e-8)
    assert calibrate(base, np.zeros_like(u), paired, 42)[0] is None


def test_calibration_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟跳过目标的阶跃，检查上界和四十五次二分后仍需拒绝超差的模拟。"""
    calls = []

    def jump(p, _):
        """让目标夹在两个可取值之间。"""
        calls.append(p)
        return 40.2 if p[0, 0] > 0.75 else 39.8

    monkeypatch.setattr("benches.hidden.ceiling", jump)
    result = calibrate(np.zeros(2), np.eye(2), np.ones(2, dtype=bool), 40)
    assert len(calls) == 46 and result[0] is None


@pytest.mark.parametrize("values,expected", [([0, 0.5], 1), ([0.25], 2), ([0, 0.25], 3), ([], 4)])
def test_table(values, expected) -> None:
    """判断顺序按规格表行号，只有小份额相容时区分是否包含零。"""
    assert interpret(values) == expected


def test_summary() -> None:
    """未校准重复不入分位数，超过五次整组不参与判断，边界值仍相容。"""
    rows = [{"strength": 1, "truth": 20, "one": i, "gain": 0} for i in range(95)]
    failed = {"strength": None, "truth": 19}
    observed = {"one": 47, "gain": 0}
    report = summarize(rows + [failed] * 5, observed)
    assert report["compatible"] and report["uncalibrated"] == 5
    m = report["metrics"]["one"]
    assert m["mean"] == 47 and m["se"] == pytest.approx(np.std(range(95), ddof=1) / np.sqrt(95))
    np.testing.assert_allclose([m["low"], m["high"]], np.quantile(range(95), [0.005, 0.995]))
    assert summarize(rows[:-1] + [failed] * 6, observed)["compatible"] is None
    assert summarize([failed] * 100, observed)["compatible"] is None
    assert not summarize(rows, {"one": -1, "gain": 0})["compatible"]


def test_draws() -> None:
    """用抽出前的原式核对不同克隆大小下五个分折及其有序样本。"""
    sizes = np.arange(40) % 5 + 4
    owner = np.repeat(np.arange(len(sizes)), sizes)
    for seed in range(5):
        rng = np.random.default_rng([seed, 1])
        batches = list(draws(sizes, seed, 20, 4))
        assert len(batches) == 20
        for fold, rows in batches:
            order = np.lexsort((rng.random(len(owner)), owner))
            np.testing.assert_array_equal(
                fold, np.random.default_rng(seed).permutation(len(sizes)) % 5
            )
            np.testing.assert_array_equal(
                rows, order[np.cumsum(sizes) - sizes + np.arange(4)[:, None]]
            )


def test_simulation() -> None:
    """从虚构孔计数走完整模拟，单早只作补充训练，公开摘要不含编号。"""
    rng = np.random.default_rng(98)
    xs = tuple(rng.normal(size=50) + rng.normal(size=(1 + i % 3, 50)) for i in range(180))
    counts = rng.integers(1, 6, size=(len(xs), 2, 3))
    counts[::4, 1] = 0
    c = Cohort(
        np.array([f"private-{i}" for i in range(len(xs))]),
        xs,
        tuple(np.full(len(x), "cell-private") for x in xs),
        counts,
        ("a", "b", "c"),
        ("A", "B"),
    )
    dose = {
        "n": 120,
        "primary": {"estimate": 2},
        "scores": {"one": {"estimate": 3}, "one_extra": {"estimate": 4}},
        "extra": {"estimate": 5},
        "paired": {"ceiling": {"estimate": 35}},
    }
    model = experiment(c, dose)
    assert model.observed == {"ceiling": 35, "one": 3, "gain": 2, "one_extra": 4, "gain_extra": 5}
    rows = [simulate(model, "high", 0, rng) for _ in range(2)]
    assert all(set(row) == set(model.observed) | {"strength", "truth"} for row in rows)
    assert "private" not in json.dumps(summarize(rows, model.observed))
    paired = c.take((c.sizes >= 2) & c.paired).proportions()
    wm = experiment(
        c, {"n": 120, "primary": dose["primary"], "scores": {"one": dose["scores"]["one"]}}
    )
    assert wm.observed["ceiling"] == pytest.approx(ceiling(*paired.transpose(1, 0, 2)))
    assert set(wm.observed) == {"one", "gain", "ceiling"}
    assert len(wm.sizes) == 120


def test_default_bytes(tmp_path, monkeypatch):
    """用合成条目重建原循环的全部文件，核对默认种子、行序、字段和序列化。"""
    import sys
    from types import SimpleNamespace

    from benches import hidden
    from benches.research import write_report

    def load(name, folder, width=10):
        """仅提供虚构的观测值和可区分的命运方向。"""
        axes = directions(np.diag(np.arange(1, 31)), np.eye(30), width)
        return SimpleNamespace(axes=axes, observed={"ceiling": 29, "one": 3, "gain": 1})

    def sample(model, direction, h, rng):
        """以快速的随机量代替拟合，使默认的一千二百次都可核对。"""
        return {
            "strength": rng.random(),
            "truth": 29,
            "ceiling": rng.normal(29),
            "one": rng.normal(3),
            "gain": rng.normal(1) + h + model.axes[direction].shape[1] / 100,
        }

    monkeypatch.setattr(hidden, "load", load)
    monkeypatch.setattr(hidden, "simulate", sample)
    old, new = tmp_path / "old", tmp_path / "new"
    new.mkdir()
    model = load("", "")
    worlds = []
    for i, direction in enumerate(("high", "low", "all")):
        for j, h in enumerate((0, 0.25, 0.5, 0.75)):
            rows = [
                sample(model, direction, h, np.random.default_rng([i, j, k])) for k in range(100)
            ]
            write_report({"repeats": rows}, old / "private" / f"{direction}-{h}.json")
            worlds.append(dict(direction=direction, h=h, **summarize(rows, model.observed)))
    decision = interpret([w["h"] for w in worlds if w["compatible"]])
    write_report(
        {"ceiling_source": "component 双早双孔计数", "worlds": worlds, "decision": decision},
        old / "summary.json",
    )
    monkeypatch.setattr(sys, "argv", ["hidden", "watermelon", ".", str(new)])
    hidden.main()
    assert files(new) == files(old)


def files(folder):
    """按相对路径比较原始字节，不能只比较舍入后的汇总。"""
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*.json")}


def test_post_hoc(tmp_path, monkeypatch):
    """同一世界串并行结果逐位相同，改变宽度即使用独立种子，事后结果不进判断表。"""
    import sys

    from benches import hidden

    def load(name, folder, width=10):
        """即使模拟用 all 方向时基底不变，宽度仍应分开随机流。"""
        return hidden.Experiment(
            np.full(25, 2),
            np.full((25, 2), 10),
            np.ones(25, dtype=bool),
            np.log([0.35, 0.65]),
            np.eye(20),
            np.eye(20),
            directions(np.diag(np.arange(1, 21)), np.eye(20), width),
            {"ceiling": 40, "one": 2, "gain": 1},
        )

    monkeypatch.setattr(hidden, "load", load)

    def run(name, width, jobs):
        """只选非相邻的两个世界，不能用子集序号重编种子。"""
        out = tmp_path / name
        out.mkdir()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hidden",
                "watermelon",
                ".",
                str(out),
                "--width",
                str(width),
                "--repeats",
                "2",
                "--jobs",
                str(jobs),
                "--worlds",
                "high:0.25",
                "all:0.75",
            ],
        )
        hidden.main()
        summary = json.loads((out / "summary.json").read_text())
        assert summary["decision"] is None and summary["post_hoc"]
        assert (summary["width"], summary["repeats"]) == (width, 2)
        assert len(summary["worlds"]) == 2
        return out

    a = run("serial", 10, 1)
    b = run("parallel", 10, 2)
    c = run("narrow", 5, 1)
    assert files(a) == files(b)
    world = "private/all-0.75.json"
    assert (a / world).read_bytes() != (c / world).read_bytes()
    first = json.loads((a / world).read_text())["repeats"][0]
    assert first == simulate(load("", ""), "all", 0.75, np.random.default_rng([2, 3, 0]))
    for width in (0, 21):
        with pytest.raises(ValueError):
            load("", "", width)
    for key, value in [("--width", "0"), ("--repeats", "-1"), ("--worlds", "high:1")]:
        monkeypatch.setattr(sys, "argv", ["hidden", "watermelon", ".", str(tmp_path), key, value])
        with pytest.raises(SystemExit):
            hidden.main()
