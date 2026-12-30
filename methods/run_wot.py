# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "wot==1.0.8.post2", "POT==0.9.6.post1", "anndata==0.10.9", "numpy==1.26.4",
#   "pandas==2.2.3", "scipy==1.13.1", "scikit-learn==1.6.0", "h5py==3.16.0",
#   "matplotlib==3.11.2", "statsmodels==0.14.5",
# ]
# ///
"""调用 Waddington-OT 作者包求相邻日期的运输矩阵，再按共同的多日期终点规则回传。

Schiebinger 等，Cell 2019，https://doi.org/10.1016/j.cell.2019.01.006
wot 1.0.8.post2（BSD-3-Clause），https://pypi.org/project/wot/1.0.8.post2/
沿用研究坐标，取消局部降维。增长初值均为 1，保留默认边际约束和求解器。
"""

import logging
from typing import Any

import numpy as np
from common import States, run
from scipy.sparse import issparse


class _SolverWarning(logging.Handler):
    """作者求解器到达迭代上限只会记警告，不能直接使用其返回矩阵。"""

    def emit(self, record: logging.LogRecord) -> None:
        """保留警告原文，拒绝本次计算。"""
        raise ValueError(f"WOT 计算出现警告，已停止。{record.getMessage()}")


def _model(features: np.ndarray, day: np.ndarray) -> Any:
    """只用匿名行号、合规特征和实验日期构建作者模型，类型和条码不进入匹配。"""
    import pandas as pd
    from anndata import AnnData
    from wot.ot import OTModel

    obs = pd.DataFrame({"day": day}, index=np.arange(len(day)).astype(str))
    return OTModel(AnnData(features, obs=obs), local_pca=0)


def _indices(names: Any, expected: np.ndarray) -> np.ndarray:
    """作者包可重排细胞，必须逐一核对匿名编号，禁止漏行、重复或跨日串行。"""
    index = {str(i): i for i in expected}
    ids = list(names)
    if len(ids) != len(index) or set(ids) != index.keys():
        raise ValueError("WOT 返回的细胞编号与对应采样日不一致。")
    return np.array([index[name] for name in ids])


def _pull(
    model: Any, day: np.ndarray, terminal: np.ndarray, fate: np.ndarray, early: float, late: float
) -> None:
    """沿一对日期的运输矩阵回传，已达到终点的细胞保留原概率。"""
    result = model.compute_transport_map(early, late)
    if result is None:
        raise ValueError("WOT 没有返回跨日运输矩阵。")
    rows = _indices(result.obs_names, np.flatnonzero(day == early))
    columns = _indices(result.var_names, np.flatnonzero(day == late))
    weights = result.X
    if weights.shape != (len(rows), len(columns)):
        raise ValueError("WOT 运输矩阵形状与编号不一致。")
    values = weights.data if issparse(weights) else weights
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("WOT 运输矩阵必须有限且非负。")
    # 只重排小型的类别概率表，避免复制或展开可能很大的稀疏运输矩阵。
    onward = ~terminal[rows]
    mass = np.asarray(weights @ fate[columns])[onward]
    total = mass.sum(axis=1, keepdims=True)
    if not np.isfinite(total).all() or np.any(total <= 0):
        raise ValueError("WOT 存在未到达有效终点的细胞。")
    fate[rows[onward]] = mass / total


def predict(states: States) -> np.ndarray:
    """选取到末次有效终点为止的状态，从后向前求早期细胞的类别分布。"""
    terminal = states.outcome >= 0
    if not terminal.any() or terminal[: states.n_start].any():
        raise ValueError("WOT 需要晚期终点，早期不能含终点。")
    use = (states.day < states.day[terminal].max()) | terminal
    day, outcome = states.day[use], states.outcome[use]
    terminal = outcome >= 0
    days = np.unique(day)
    if len(days) < 2 or not np.all(use[: states.n_start]):
        raise ValueError("WOT 至少需要两个日期，且所有早期细胞须早于末次终点。")
    fate = np.zeros((len(day), states.n_types))
    fate[terminal, outcome[terminal]] = 1
    logger = logging.getLogger("wot")
    if not logger.isEnabledFor(logging.WARNING):
        raise ValueError("无法捕获 WOT 未收敛警告，请开启 wot 日志的 WARNING 级别。")
    guard = _SolverWarning(level=logging.WARNING)
    logger.addHandler(guard)
    try:
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            model = _model(states.features[use], day)
            for i in reversed(range(len(days) - 1)):
                _pull(model, day, terminal, fate, days[i], days[i + 1])
    except (FloatingPointError, RuntimeError) as error:
        raise ValueError(f"WOT 数值求解失败。{error}") from error
    finally:
        logger.removeHandler(guard)
        guard.close()
    return fate[: states.n_start]


if __name__ == "__main__":
    run(predict)
