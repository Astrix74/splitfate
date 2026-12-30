"""用同一份答卷检查命令行加载、留出数据导出和逐轮交表。"""

import csv
import json
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from splitfate import Array, load_bench, load_study, run
from splitfate.cli.main import main
from splitfate.cli.models import load_models
from splitfate.data.tables import read_exam
from splitfate.errors import InputError
from tests.cli.examples import read_csv, write_tiny_bench
from tests.data.paths import HAND


class Probe:
    """记录每折实收数组，预测同时依赖训练标签、权重和留出特征。"""

    calls: ClassVar[list[tuple[Array, ...]]] = []

    def fit(self, x: Array, y: Array, weight: Array) -> None:
        """按权重计算训练均值，保留每折调用参数以便独立核对。"""
        self.train = x, y, weight
        self.mean = np.average(y, axis=0, weights=weight)

    def predict(self, x: Array) -> Array:
        """让同克隆的不同观测和同细胞的不同轮次都能改变预测。"""
        self.calls.append((*self.train, x))
        p = x[:, 0] / (1 + x[:, 0])
        if np.ndim(self.mean) == 0:
            return self.mean + p
        return (self.mean + np.column_stack([p, 1 - p])) / 2


def _bench(folder: Path, numeric: bool = False) -> Path:
    """故意打乱观测，加入同特征行、只训练的克隆和缺结局的观测。"""
    column = "value" if numeric else "outcome"
    config = write_tiny_bench(
        folder, f"clone,branch,{column}\na,1,0\na,2,1\nb,1,1\nb,2,1\nc,1,0\nc,2,0\nd,1,1\n"
    )
    (folder / "x.csv").write_text("clone,x\nc,8\nz,9\na,3\nd,6\nb,1\na,2\nc,7\na,3\n")
    return config


def _split(config: Path, folder: Path, *options: str) -> None:
    """保留原有分组表，同时导出模型输入。"""
    assert (
        main(
            [
                "split",
                str(config),
                "--out",
                str(config.parent / "groups.csv"),
                "--folds",
                str(folder),
                *options,
            ]
        )
        == 0
    )


def _bits(a: Array, b: Array) -> None:
    """同时比较形状、类型和全部字节。"""
    assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.usefixtures("small_forest")
def test_model_routes(tmp_path: Path, numeric: bool) -> None:
    """逐折对照实收数组，逆序交表后逐克隆比较三种入口的预测和得分。"""
    config = _bench(tmp_path, numeric)
    Probe.calls.clear()
    direct = run(load_bench(config), models={"probe": Probe}, learning_curve=False)
    calls = Probe.calls.copy()
    folder = tmp_path / "folds"
    _split(config, folder)
    paths = sorted(folder.iterdir())
    rows = []
    observations = read_csv(tmp_path / "x.csv")
    for path, (x, y, weight, test_x) in zip(paths, calls, strict=True):
        repeat = int(path.name.split("-")[1])
        with np.load(path / "train.npz") as train, np.load(path / "test.npz") as test:
            assert set(test) == {"cell", "clone", "X"}
            assert set(train) == set(test) | {"Y", "weight"} | (set() if numeric else {"classes"})
            if not numeric:
                assert train["classes"].tolist() == ["0", "1"]
            for actual, expected in zip(
                (train["X"], train["Y"], train["weight"], test["X"]),
                (x, y, weight, test_x),
                strict=True,
            ):
                _bits(actual, expected)
            for data in (train, test):
                for cell, clone, features in zip(
                    data["cell"], data["clone"], data["X"], strict=True
                ):
                    assert observations[int(cell) - 1] == {
                        "clone": clone,
                        "x": str(int(features[0])),
                    }
            model = Probe()
            model.fit(train["X"], train["Y"], train["weight"])
            for cell, value in zip(test["cell"], model.predict(test["X"]), strict=True):
                rows.append([cell, repeat, *np.atleast_1d(value)[::-1]])
    answer = tmp_path / "answer.csv"
    with answer.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cell", "repeat", *(["value"] if numeric else ["1", "0"])])
        writer.writerows(reversed(rows))
    out = tmp_path / "out"
    assert (
        main(
            [
                "run",
                str(config),
                "--out",
                str(out),
                "--no-learning-curve",
                "--model",
                f"model={__file__}:Probe",
                "--predictions",
                f"table={answer}",
            ]
        )
        == 0
    )
    entries = json.loads((out / "result.json").read_bytes())["entries"]
    assert entries["model"]["score"] == entries["table"]["score"]
    assert entries["table"]["score"]["estimate"] == direct.entries["probe"].score.estimate
    for clone, record in zip(direct.clones, read_csv(out / "clones.csv"), strict=True):
        assert record["clone"] == clone.clone
        forecasts = json.loads(record["forecasts"])
        assert forecasts["model"] == forecasts["table"] == list(clone.forecasts["probe"])


@pytest.mark.parametrize("numeric", [False, True])
def test_fold_holdout(tmp_path: Path, numeric: bool) -> None:
    """只改 a 的结局。逐轮检查它被留出时所有字段不变，并确认训练用到它时标签有变。"""
    config = _bench(tmp_path, numeric)
    _split(config, tmp_path / "before")
    outcomes = tmp_path / "outcomes.csv"
    outcomes.write_text(outcomes.read_text().replace("a,1,0", "a,1,1"))
    _split(config, tmp_path / "after")
    held, changed = 0, 0
    for path in (tmp_path / "before").iterdir():
        other = tmp_path / "after" / path.name
        with np.load(path / "test.npz") as test:
            if "a" not in test["clone"]:
                with np.load(path / "train.npz") as left, np.load(other / "train.npz") as right:
                    changed += int(not np.array_equal(left["Y"], right["Y"]))
                continue
        held += 1
        for filename in ("train.npz", "test.npz"):
            with np.load(path / filename) as left, np.load(other / filename) as right:
                assert set(left) == set(right)
                for key in left:
                    _bits(left[key], right[key])
    assert held == 5 and changed > 0


def test_fold_destination(tmp_path: Path) -> None:
    """空目录可用，已有内容时分组表和折目录都不覆盖，无观测不能导出。"""
    config = _bench(tmp_path)
    folder = tmp_path / "folds"
    folder.mkdir()
    _split(config, folder)
    conflict = tmp_path / "conflict"
    reserved = conflict / "repeat-0-fold-0" / "test.npz"
    assert main(["split", str(config), "--out", str(reserved), "--folds", str(conflict)]) == 2
    assert not reserved.exists()
    target = tmp_path / "groups.csv"
    original = target.read_bytes()
    args = ["split", str(config), "--out", str(target)]
    assert main(args) == 0 and target.read_bytes() == original
    target.write_text("keep")
    assert main([*args, "--folds", str(folder)]) == 2 and target.read_text() == "keep"
    assert (
        main(
            [
                "split",
                str(HAND / "bench.toml"),
                "--out",
                str(target),
                "--folds",
                str(tmp_path / "empty"),
            ]
        )
        == 2
    )


def test_study_factories(study_path: Path, tmp_path: Path) -> None:
    """核对研究细胞编号、同目录导入、两道题的无参函数和 partial，并回交逐细胞表。"""
    text = study_path.read_text().split("[[questions]]")
    study_path.write_text(
        text[0]
        + "[[questions]]"
        + text[1]
        + "[[questions]]"
        + text[1].replace('"fate"', '"second"')
    )
    study = load_study(study_path)
    features = dict(zip(study.cells.cell, study.cells.features, strict=True))
    folder = tmp_path / "folds"
    _split(study_path, folder, "--question", "fate")
    answer = tmp_path / "pred.csv"
    with answer.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cell", "repeat", "A", "B", "C"])
        for path in folder.iterdir():
            with np.load(path / "test.npz") as data:
                for cell, x in zip(data["cell"], data["X"], strict=True):
                    _bits(x, features[cell].astype(float))
                    writer.writerow([cell, 0, 1, 0, 0])
    out = tmp_path / "out"
    args = ["run", str(study_path), "--out", str(out), "--no-walk", "--no-learning-curve"]
    assert main([*args, "--question", "fate", "--predictions", f"trial={answer}"]) == 0
    (tmp_path / "neighbor.py").write_text(
        "from sklearn.tree import DecisionTreeRegressor as Tree\n"
    )
    model = tmp_path / "model.py"
    model.write_text(
        "from neighbor import Tree\nfrom functools import partial\ndef make(): return Tree(random_state=0)\nsmall = partial(Tree, max_depth=1)\n"
    )
    before = sys.path.copy()
    assert main([*args, "--model", f"tree={model}:make", "--model", f"simple={model}:small"]) == 0
    assert before == sys.path
    for key in ("fate", "second"):
        forecasts = json.loads(read_csv(out / f"clones-{key}.csv")[0]["forecasts"])
        assert {"tree", "simple"} <= forecasts.keys()


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_model_input_errors(tmp_path: Path, lang: str, capsys: pytest.CaptureFixture[str]) -> None:
    """拒绝坏文件、无效工厂、重名、复用和配置中的模型，输入问题只显示所选语言。"""
    config = _bench(tmp_path)
    model = tmp_path / "bad.py"
    args = [
        "run",
        str(config),
        "--lang",
        lang,
        "--out",
        str(tmp_path / "out"),
        "--no-learning-curve",
    ]
    option = ["--model", f"trial={model}:make"]
    for code in (
        None,
        "other = 1",
        "make = 1",
        "import missing_dependency_for_trial",
        "def make(x): return x",
    ):
        if code:
            model.write_text(code)
        assert main([*args, *option]) == 2
        error = capsys.readouterr().err
        assert "trial" in error and "Traceback" not in error
        assert ("请" in error) if lang == "zh" else error.isascii()
    model.write_text(
        "from sklearn.tree import DecisionTreeRegressor\none=DecisionTreeRegressor()\ndef make(): return one\n"
    )
    for extra, zh, en in (
        (option, "重名", "name"),
        (["--predictions", "trial=missing"], "重名", "name"),
        ([], "实例", "instance"),
    ):
        assert main([*args, *option, *extra]) == 2
        assert (zh if lang == "zh" else en) in capsys.readouterr().err
    model.write_text("raise AssertionError('executed')")
    config.write_text(config.read_text() + f'model = "trial={model}:make"\n')
    assert main(args) == 2
    assert "executed" not in capsys.readouterr().err


@pytest.mark.parametrize("method", ["fit", "predict"])
@pytest.mark.usefixtures("small_forest")
def test_model_traceback(tmp_path: Path, method: str, capsys: pytest.CaptureFixture[str]) -> None:
    """模型自身抛错时保留用户文件、方法和原始异常。"""
    config = _bench(tmp_path)
    model = tmp_path / "bug.py"
    model.write_text(
        f"class Broken:\n    def fit(self, *args): pass\n    def {method}(self, *args): raise RuntimeError('oops')\n"
    )
    assert (
        main(["run", str(config), "--out", str(tmp_path), "--model", f"broken={model}:Broken"]) == 2
    )
    error = capsys.readouterr().err
    assert (
        "Traceback" in error
        and "bug.py" in error
        and f"in {method}" in error
        and "RuntimeError: oops" in error
    )


@pytest.mark.parametrize("kind", ["missing", "duplicate", "repeat", "cell", "probability"])
def test_cell_prediction_errors(tmp_path: Path, kind: str) -> None:
    """每类问题构造六行，两种语言都给出数量、轮次和前五个编号。"""
    config = _bench(tmp_path)
    ids = ["1", "3", "5", "6", "7", "8"]
    rows = [f"{cell},{repeat},1,0" for repeat in range(5) for cell in ids]
    if kind == "missing":
        rows = rows[6:]
    elif kind == "duplicate":
        rows += rows[:6]
    elif kind == "repeat":
        rows += [f"{cell},5,1,0" for cell in ids]
    elif kind == "cell":
        ids = [f"extra{i}" for i in range(6)]
        rows += [f"{cell},0,1,0" for cell in ids]
    else:
        rows[:6] = [f"{cell},0,-1,2" for cell in ids]
    answer = tmp_path / "trial.csv"
    answer.write_text("cell,repeat,0,1\n" + "\n".join(rows))
    with pytest.raises(InputError) as caught:
        read_exam(load_bench(config), {"trial": answer})
    for message in (caught.value.zh, caught.value.en):
        assert "6" in message and "repeat" in message and "trial.csv" in message
        assert ", ".join(ids[:5]) in message and ", ".join(ids) not in message


@pytest.mark.parametrize("lazy", [False, True])
def test_sibling_imports(tmp_path: Path, lazy: bool) -> None:
    """同次交卷的两个模型可分别导入各自目录里的同名辅助文件。"""
    entries = []
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "settings_for_trial.py").write_text(f"label = '{name}'\n")
        source = folder / "net.py"
        source.write_text(
            "class Net:\n    def __init__(self):\n        from settings_for_trial import label\n        self.origin = label\n"
            if lazy
            else "from settings_for_trial import label\nclass Net:\n    origin = label\n"
        )
        entries.append(f"{name}={source}:Net")
    with load_models(entries) as models:
        assert [factory().origin for factory in models.values()] == ["first", "second"]
    assert "settings_for_trial" not in sys.modules
