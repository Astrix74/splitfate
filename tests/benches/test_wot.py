"""用可手算的稀疏运输矩阵核对 WOT 的输入隔离、回传次序和拒绝条件。"""

import logging
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from methods.common import States, read_study


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """按独立脚本的导入环境读取适配代码，日常离线测试不依赖外部软件。"""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "methods"))
    import run_wot

    return run_wot


class _NoDense(csr_matrix):
    """拒绝把稀疏运输矩阵整体转为稠密，避免对结果重复分配大矩阵。"""

    def toarray(self, *args: object, **kwargs: object) -> np.ndarray:
        """意外调用转稠密接口应直接中断测试。"""
        raise AssertionError("适配层不应展开稀疏运输矩阵。")


class _Model:
    """给出两个采样时段的手算矩阵，按匿名编号故意颠倒两根轴。"""

    def __init__(self, defect: str = "") -> None:
        """记录调用日期，缺陷开关只用于逐个注入无效返回。"""
        self.pairs: list[tuple[float, float]] = []
        self.defect = defect

    def compute_transport_map(self, early: float, late: float) -> SimpleNamespace:
        """模拟每对日期的非平衡运输，含一个中间采样日已经达到的终点。"""
        self.pairs.append((early, late))
        if early == 2:
            return SimpleNamespace(
                X=_NoDense([[3.0, 1.0], [4.0, 0.0]]),
                obs_names=["3", "2"],
                var_names=["5", "4"],
            )
        values = np.array([[2.0, 2.0], [4.0, 0.0]])
        if self.defect == "zero":
            values[0] = 0
        if self.defect == "negative":
            values[0, 0] = -1
        if self.defect == "nan":
            values[0, 0] = np.nan
        if self.defect == "warning":
            logging.getLogger("wot").warning(
                "Reached max_iter with duality gap still above threshold. Returning"
            )
        return SimpleNamespace(
            X=_NoDense(values[:1] if self.defect == "shape" else values),
            obs_names=["0", "0"] if self.defect == "duplicate" else ["1", "0"],
            var_names=["8", "2"] if self.defect == "foreign" else ["3", "2"],
        )


def _states() -> States:
    """前两个细胞待预测，末日非终点和更晚的细胞都不参与匹配。"""
    return States(
        np.arange(8.0)[:, None],
        np.array([1, 1, 2, 2, 3, 3, 3, 5]),
        2,
        np.array([-1, -1, 0, -1, 0, 1, -1, -1]),
    )


def test_wot_sparse_alignment(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """按编号而非返回顺序回传，途中已知终点不被后续矩阵改写。"""
    model = _Model()

    def check(x: np.ndarray, day: np.ndarray) -> _Model:
        """确认只把合规坐标和日期送入作者包，保持原有细胞顺序。"""
        np.testing.assert_array_equal(x[:, 0], np.arange(6.0))
        np.testing.assert_array_equal(day, [1, 1, 2, 2, 3, 3])
        return model

    monkeypatch.setattr(adapter, "_model", check)
    predicted = adapter.predict(_states())
    assert model.pairs == [(2, 3), (1, 2)]
    np.testing.assert_allclose(predicted, [[0.25, 0.75], [0.625, 0.375]], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "defect", ["zero", "negative", "nan", "duplicate", "foreign", "shape", "warning"]
)
def test_wot_rejects_inconsistent_map(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """有错的矩阵、迭代上限返回值必须拒绝，异常后恢复原日志接收者。"""
    logger = logging.getLogger("wot")
    handlers = list(logger.handlers)
    monkeypatch.setattr(adapter, "_model", lambda x, day: _Model(defect))
    with pytest.raises(ValueError):
        adapter.predict(_states())
    assert logger.handlers == handlers


def test_wot_disabled_warning(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """不能捕获作者的未收敛警告时，不把静默的矩阵当作成功结果。"""
    monkeypatch.setattr(logging.getLogger("wot"), "disabled", True)
    monkeypatch.setattr(adapter, "_model", lambda x, day: _Model())
    with pytest.raises(ValueError):
        adapter.predict(_states())


def test_wot_no_terminal(adapter: ModuleType) -> None:
    """单独调用时若无终点，也应在拟合前拒绝。"""
    states = _states()
    states.outcome[:] = -1
    with pytest.raises(ValueError):
        adapter.predict(states)


def test_wot_isolation(
    adapter: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """把伪条码后代换成极端坐标且交换答案，早期细胞的预测不变。"""
    config = tmp_path / "study.toml"
    config.write_text(
        """name = "合成"
cells = "cells.csv"
features = "features.npz"
[[questions]]
key = "fate"
name = "命运"
question = "预测终点"
shared = "同批"
branch = "well"
start_days = [1]
fate_days = [2, 3, 5]
"""
    )
    permitted = [
        f"c{i},{'p' if i < 2 else ''},{day},{label},a"
        for i, (day, label) in enumerate(
            zip(_states().day, ["", "", "A", "", "A", "B", "", ""], strict=True)
        )
    ]
    observed = []

    def capture(x: np.ndarray, day: np.ndarray) -> _Model:
        """记录适配层送给外部方法的全部信息，不让测试只检查最终汇总。"""
        observed.append((x.copy(), day.copy()))
        return _Model()

    monkeypatch.setattr(adapter, "_model", capture)
    answers = []
    for change in (False, True):
        labels = ["A", "B"] if change else ["B", "A"]
        rows = permitted + [f"c8,p,3,{labels[0]},a", f"c9,p,3,{labels[1]},b"]
        if change:
            rows.reverse()
        (tmp_path / "cells.csv").write_text("cell,clone,day,type,well\n" + "\n".join(rows))
        values = np.arange(10.0)[:, None]
        if change:
            values[8:] = -1e8
        np.savez(
            tmp_path / "features.npz",
            cell=[f"c{i}" for i in reversed(range(10))],
            values=values[::-1],
        )
        states, cells, names, columns = read_study(config, "fate", max_cells=8)
        assert [cell.cell for cell in cells] == ["c0", "c1"]
        assert names == ["A", "B"] and columns == [0, 1]
        answers.append(adapter.predict(states))
    np.testing.assert_array_equal(answers[0], answers[1])
    for coordinates, days in observed:
        np.testing.assert_array_equal(coordinates[:, 0], np.arange(6.0))
        np.testing.assert_array_equal(days, [1, 1, 2, 2, 3, 3])
    assert len(observed) == 2


def test_wot_declares_import_dependencies() -> None:
    """作者 wheel 漏列导入时需要的 statsmodels，独立脚本必须显式固定它。"""
    import tomllib

    source = (Path(__file__).parents[2] / "methods/run_wot.py").read_text()
    header = source.split("# /// script\n")[1].split("# ///\n")[0]
    config = tomllib.loads("\n".join(line.removeprefix("# ") for line in header.splitlines()))
    assert {"wot==1.0.8.post2", "statsmodels==0.14.5"} <= set(config["dependencies"])
