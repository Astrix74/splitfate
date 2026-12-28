# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "cospar==0.6.0", "anndata==0.10.9", "scanpy==1.10.4", "pynndescent==0.5.13",
#   "numpy==1.26.4", "scipy==1.13.1", "pandas==2.2.3", "fastcluster==1.2.6",
# ]
# ///
"""用 CoSpar 0.6.0（MIT）只从细胞状态推断早晚两批细胞之间的转移，再按终点类型求和。

Wang 等，Nature Biotechnology 2022，https://doi.org/10.1038/s41587-022-01209-1
https://cospar.readthedocs.io/en/latest/cospar.tmap.infer_Tmap_from_state_info_alone.html
使用默认的最优传输初始化（SPD、5 近邻、epsilon=0.02），20 近邻平滑 15、10、5 轮，
稀疏阈值 0.2。命运概率取从早期细胞出发的 sum，见
https://cospar.readthedocs.io/en/latest/cospar.tl.fate_map.html
大样本时 Scanpy 会切换到 PyNNDescent，固定返回稀疏矩阵的版本以配合 AnnData 0.10。
"""

from tempfile import TemporaryDirectory

import numpy as np
from common import States, run


def _probabilities(mass: np.ndarray) -> np.ndarray:
    """只在允许的终点间归一化。没有权重的行留给写表端判断能否跳过。"""
    if not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("CoSpar 的终点权重必须有限且非负。")
    total = mass.sum(axis=1, keepdims=True)
    return np.divide(mass, total, out=np.full_like(mass, np.nan), where=total != 0)


def predict(states: States) -> np.ndarray:
    """把题目合并计算的各结局日视作同一晚期批次，让 CoSpar 自行生成伪克隆。"""
    import cospar as cs
    from anndata import AnnData

    time = np.where(np.arange(len(states.day)) < states.n_start, "early", "late")
    # CoSpar 会在磁盘缓存近邻图和代价矩阵，每次独立计算，不能借用其他研究的文件。
    with TemporaryDirectory() as folder:
        cs.settings.data_path = cs.settings.figure_path = folder
        cs.settings.verbosity = 1
        data = cs.pp.initialize_adata_object(
            adata=AnnData(states.features), time_info=time, X_pca=states.features
        )
        result = cs.tmap.infer_Tmap_from_state_info_alone(data)

    early = result.uns["Tmap_cell_id_t1"]
    late = result.uns["Tmap_cell_id_t2"]
    labels = states.outcome[late]
    mass = result.uns["transition_map"] @ (labels[:, None] == np.arange(states.n_types))
    return _probabilities(mass[early.argsort()])


if __name__ == "__main__":
    run(predict)
