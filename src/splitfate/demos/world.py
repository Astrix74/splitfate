"""模拟机器人在冰面上走两遍，用全部起始格和指令算出两份最优答卷和标准答案。"""

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..types import Array, Language

_SIDE = 8
_PLANS = 16
_GROUPS = 1_500
_STEPS = (0, 1, 2, 4, 8, 16, 32)
_AREAS = ("左上", "右上", "左下", "右下")

# 从上开始顺时针编号。方向编号减一是向左偏，加一是向右偏。
_DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
_TURNS = (-1, 0, 1)
_PROBABILITIES = (0.15, 0.70, 0.15)


def _streams(seed: int) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    """用主随机数流生成指令，给抽题和打滑各分配一条独立的子流。"""
    plans = np.random.default_rng(seed)
    exam, slips = plans.spawn(2)
    return plans, exam, slips


def _instructions(rng: np.random.Generator) -> Array:
    """出题和计算标准答案时都从头生成同一批指令，每行是一套。"""
    return rng.integers(len(_DIRECTIONS), size=(_PLANS, _STEPS[-1]))


def _grid(side: int) -> tuple[Array, Array]:
    """格子从左到右、从上到下编号。查表即可知道每个方向的下一格，以及每格所在的区。"""
    row, col = np.divmod(np.arange(side * side), side)
    # 一步只改变一个坐标，越界时把它限制在边线上，机器人就留在原格。
    moves = np.array(
        [
            np.clip(row + dr, 0, side - 1) * side + np.clip(col + dc, 0, side - 1)
            for dr, dc in _DIRECTIONS
        ]
    )
    areas = 2 * (row >= side // 2) + (col >= side // 2)
    return moves, areas


def _transitions(moves: Array) -> Array:
    """每个指令方向对应一个转移矩阵。行是出发格，列是落脚格，落在同一格的概率相加。"""
    straight = np.eye(moves.shape[1])[moves]
    matrices = np.zeros_like(straight)
    for turn, probability in zip(_TURNS, _PROBABILITIES, strict=True):
        matrices += probability * straight[(np.arange(4) + turn) % 4]
    return matrices


def _forecasts(instructions: Array, side: int) -> Iterator[tuple[int, Array, Array]]:
    """沿每套指令逐步更新所有起点的落脚概率，到指定步数时汇总成四个区的概率。"""
    moves, areas = _grid(side)
    transitions = _transitions(moves)
    membership = np.eye(len(_AREAS))[areas]
    # 每套指令共用相同的初始分布。每一行都从自己的格子出发，随后按指令右乘。
    initial = np.eye(side * side)
    positions = np.broadcast_to(initial, (len(instructions), *initial.shape))
    for step in range(instructions.shape[1] + 1):
        if step:
            positions = positions @ transitions[instructions[:, step - 1]]
        if step in _STEPS:
            full = (positions @ membership).reshape(len(instructions), side, side, len(_AREAS))
            # 给定指令和起始行，所有列仍等可能。按列平均就得到这份观测下的真实分布。
            yield step, full, full.mean(axis=2)


def _best_score(forecasts: Array) -> float:
    """对等可能的起点或观测求总体分数。最优预测能解释的变异就是各区概率的方差之和。"""
    # 这里枚举了整个总体，分母直接用总体比例计算，无须估计碰巧一致率或做小样本修正。
    probabilities = forecasts.reshape(-1, len(_AREAS))
    marginal = probabilities.mean(axis=0)
    return float(probabilities.var(axis=0).sum() / (1 - marginal @ marginal))


def exact_scores(seed: int) -> dict[float, tuple[float, float]]:
    """按步数给出起点上限和只知道指令、起始行时的最高分。种子只用来确定指令。"""
    plans, _, _ = _streams(seed)
    return {
        float(step): (_best_score(full), _best_score(half))
        for step, full, half in _forecasts(_instructions(plans), _SIDE)
    }


def _walk(starts: Array, instructions: Array, rng: np.random.Generator) -> dict[int, Array]:
    """每组走两遍，每一步独立决定两次走向。沿各自的轨迹记录指定步数时所在的区域。"""
    moves, areas = _grid(_SIDE)
    cells = np.column_stack((starts, starts))
    outcomes = {0: areas[cells]}
    for step, directions in enumerate(instructions.T, start=1):
        turns = rng.choice(_TURNS, size=cells.shape, p=_PROBABILITIES)
        cells = moves[(directions[:, None] + turns) % 4, cells]
        if step in _STEPS:
            outcomes[step] = areas[cells]
    return outcomes


def _configuration(seed: int, lang: Language) -> str:
    """为模拟数据写明共同条件、随机种子和交叉拟合次数。"""
    description = (
        '''name = "小世界里的滑冰机器人"
question = "只知道机器人从第几行出发、用哪套指令，能猜出它会停在冰面的哪个区吗？"
same_start = "冰面有 8 行 8 列，分成四个区。走完一遍，把机器人放回原来的格子再走一遍。"
shared = "两次都从同一个格子出发，按同一套指令走。只有每一步会不会打滑、往哪边滑是随机的，两次互不影响。"'''
        if lang == "zh"
        else '''name = "Skating robot"
question = "Given the starting row and the instructions, which quadrant will the robot reach?"
same_start = "The ice is an 8 by 8 grid with four quadrants. The robot returns to the same square for a second run."
shared = "Both runs start on the same square with the same instructions. Each step can slip at random, independently in each run."'''
    )
    return f"""{description}
observations = "observations.csv"
outcomes = "outcomes.csv"
seed = {seed}
repeats = 1
"""


def write_bench(folder: str | Path, seed: int, lang: Language = "zh") -> Path:
    """抽取考题并模拟两次行走，写出普通试题和两份预测表，返回配置文件路径。"""
    plans, exam, slips = _streams(seed)
    instructions = _instructions(plans)
    starts = exam.integers(_SIDE * _SIDE, size=_GROUPS)
    selected = exam.integers(_PLANS, size=_GROUPS)
    rows, cols = np.divmod(starts, _SIDE)
    outcomes = _walk(starts, instructions[selected], slips)
    forecasts = list(_forecasts(instructions, _SIDE))

    # 读表按名称排序，英文编号沿用中文的类别顺序，避免改变森林训练时的抽样行序。
    areas = (
        _AREAS
        if lang == "zh"
        else ("3. Top left", "1. Top right", "4. Bottom left", "2. Bottom right")
    )
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    with (
        (path / "observations.csv").open("w", encoding="utf-8", newline="") as obs,
        (path / "outcomes.csv").open("w", encoding="utf-8", newline="") as out,
        (path / "full_start.csv").open("w", encoding="utf-8", newline="") as full_start,
        (path / "row_only.csv").open("w", encoding="utf-8", newline="") as row_only,
    ):
        questions = csv.writer(obs, lineterminator="\n")
        answers = csv.writer(out, lineterminator="\n")
        known = csv.writer(full_start, lineterminator="\n")
        visible = csv.writer(row_only, lineterminator="\n")
        # 一套指令占一列，避免模型把编号接近误当成走法相似。给读者看的编号从 1 开始。
        indicators = np.eye(_PLANS, dtype=int)
        columns = [f"instruction_set_{i + 1:02d}" for i in range(_PLANS)]
        questions.writerow(["group", "start_row", *columns])
        answers.writerow(["group", "branch", "time", "outcome"])
        for writer in (known, visible):
            writer.writerow(["group", "time", *areas])
        for g, plan in enumerate(selected):
            group = f"g{g + 1:04d}"
            questions.writerow([group, rows[g] + 1, *indicators[plan]])
            for step, full, half in forecasts:
                for branch, area in enumerate(outcomes[step][g], 1):
                    answers.writerow([group, branch, step, areas[area]])
                known.writerow([group, step, *full[plan, rows[g], cols[g]]])
                visible.writerow([group, step, *half[plan, rows[g]]])

    config = path / "bench.toml"
    config.write_text(_configuration(seed, lang), encoding="utf-8")
    return config
