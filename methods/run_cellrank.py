# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "cellrank==2.4.0", "scanpy==1.12.6",
#   "moscot==0.5.3", "ott-jax==0.6.0", "jax==0.12.2",
#   "anndata==0.13.5", "numpy==2.3.5", "pandas==2.3.3",
# ]
# ///
"""用 CellRank 2.4.0（BSD-3-Clause）的 RealTimeKernel 连接跨日和同日的细胞，再算到达已知终点的概率。

Weiler 等，Nature Methods 2024，https://doi.org/10.1038/s41592-024-02303-9
https://cellrank.readthedocs.io/en/stable/notebooks/tutorials/kernels/500_real_time.html
按教程用 moscot 0.5.3（epsilon=0.05、tau_a=0.95、其余默认），同日连接权重 0.2，
自动筛去小权重，已知终点直接交给 GPCCA，默认用 GMRES 求解。
"""

import numpy as np
from cellrank.estimators import GPCCA
from cellrank.kernels import RealTimeKernel
from common import States, run
from transport import match_days


def predict(states: States) -> np.ndarray:
    """让已知类型的晚期细胞成为吸收态，再按类型编号对齐 CellRank 返回的列。"""
    problem, outcome = match_days(states)
    kernel = RealTimeKernel.from_moscot(problem)
    kernel.compute_transition_matrix(
        self_transitions="all", conn_weight=0.2, threshold="auto", conn_kwargs={"use_rep": "X_pca"}
    )
    estimator = GPCCA(kernel)
    terminals = {
        str(i): problem.adata.obs_names[outcome == i].tolist() for i in range(states.n_types)
    }
    estimator.set_terminal_states(terminals)
    estimator.compute_fate_probabilities()
    fate = estimator.fate_probabilities
    columns = [list(fate.names).index(name) for name in terminals]
    # CellRank 检查过求解误差后再归一化，保证命运表满足更严格的行和要求。
    probabilities = np.asarray(fate, dtype=float)[: states.n_start, columns]
    return probabilities / probabilities.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    run(predict)
