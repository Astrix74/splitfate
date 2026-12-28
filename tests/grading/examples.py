"""给交叉拟合和判卷测试提供能跑完全部训练步骤的两组试题。"""

from splitfate import Bench


def two_groups() -> Bench:
    """两类各一组，第一组有多条观测。每折只剩一类，可快速跑完整默认训练和学习曲线。"""
    return Bench(
        "双组试题",
        "能猜出颜色吗？",
        "同一个袋子",
        "抽完放回",
        outcomes={"group": list("aabb"), "branch": list("ABAB"), "outcome": list("0011")},
        observations={"group": list("aab"), "x": [1, 0, 1]},
    )
