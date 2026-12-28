"""给交叉拟合和判卷测试提供能跑完全部训练步骤的两道试题。"""

from splitfate import Bench


def two_clones() -> Bench:
    """两类各一个克隆，第一个克隆有多条观测。每折只剩一类，可快速跑完整默认训练和学习曲线。"""
    return Bench(
        "双克隆试题",
        "能猜出颜色吗？",
        "两孔条件相同",
        outcomes={"clone": list("aabb"), "branch": list("ABAB"), "outcome": list("0011")},
        observations={"clone": list("aab"), "x": [1, 0, 1]},
    )
