# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "moscot==0.5.3", "ott-jax==0.6.0", "jax==0.12.2",
#   "anndata==0.13.5", "numpy==2.3.5", "pandas==2.3.3",
# ]
# ///
"""用 moscot 0.5.3（BSD-3-Clause）的最优传输连接相邻采样日，再把终点类型的概率传回早期。

Klein 等，Nature 2025，https://doi.org/10.1038/s41586-024-08453-2
https://moscot.readthedocs.io/en/latest/user/genapi/moscot.problems.time.TemporalProblem.solve.html
两份答卷共用 CellRank 时间序列教程的 moscot 设置，平方欧氏距离除以均值，
epsilon=0.05，tau_a=0.95，tau_b=1。没有增殖和凋亡数据，使用均匀的初始权重。
https://cellrank.readthedocs.io/en/stable/notebooks/tutorials/kernels/500_real_time.html
"""

import numpy as np
from anndata import AnnData
from common import States, run
from moscot.problems.time import TemporalProblem


def match_days(states: States) -> tuple[TemporalProblem, np.ndarray]:
    """按研究给的坐标匹配相邻日期。最后一个有终点的日期只保留终点，避免把概率送到无处可去的细胞。"""
    terminal = states.outcome >= 0
    use = (states.day < states.day[terminal].max()) | terminal
    data = AnnData(states.features[use])
    data.obsm["X_pca"] = data.X
    data.obs["day"] = states.day[use]
    data.obs["day"] = data.obs["day"].astype("category")
    problem = TemporalProblem(data).prepare(time_key="day", joint_attr="X_pca")
    problem.solve(epsilon=0.05, tau_a=0.95, scale_cost="mean")
    for pair, solution in problem.solutions.items():
        if not solution.converged:
            raise ValueError(f"采样日 {pair} 之间的最优传输未收敛，请检查特征尺度。")
    return problem, states.outcome[use]


def predict(states: States) -> np.ndarray:
    """终点固定为自己的类型。其他细胞按送往下一天各细胞的质量，求它们命运概率的加权平均。"""
    problem, outcome = match_days(states)
    days = problem.adata.obs["day"].to_numpy()
    fate = np.zeros((len(days), states.n_types))
    terminal = outcome >= 0
    fate[terminal, outcome[terminal]] = 1
    for early, late in sorted(problem.solutions, reverse=True):
        mass = np.asarray(problem.solutions[early, late].pull(fate[days == late]), dtype=float)
        start = days == early
        # 中间采样日已经到达的终点也算结局，不再继续往后走。
        onward = ~terminal[start]
        mass = mass[onward]
        fate[start & ~terminal] = mass / mass.sum(axis=1, keepdims=True)
    return fate[: states.n_start]


if __name__ == "__main__":
    run(predict)
