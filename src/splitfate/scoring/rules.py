"""判定得分与上限的差距，识别样本量和占比都偏低的结局。"""

from ..types import Conclusion, Interval, ScoreRules

# 仅判词和说明忽略零附近的舍入误差，结果文件保留原始数值。
ZERO_TOLERANCE = 1e-9


def sparse_outcomes(clones: int, total: int) -> bool:
    """总表和逐类表都提醒读者，克隆数和占比同时偏低时误差范围可能过窄。"""
    return clones < 50 and 5 * clones < total


def classify_score(ceiling: Interval, missed: Interval) -> Conclusion:
    """先排查得分异常高的情况，避免上限接近零时漏掉可能见过答案的模型。"""
    if missed.estimate + 3 * missed.se < -ZERO_TOLERANCE:
        return "above_ceiling"
    if ceiling.low <= ZERO_TOLERANCE:
        return "no_evidence"
    if missed.low > ZERO_TOLERANCE:
        return "room_to_improve"
    return "near_ceiling"


RULES = ScoreRules(ZERO_TOLERANCE, sparse_outcomes)
