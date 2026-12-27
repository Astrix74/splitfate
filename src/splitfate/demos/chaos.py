"""复制洛伦兹系统的起点，生成演示用的考题、独立的多份对照和只看模糊观测的参考答卷。"""

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from sklearn.neighbors import KDTree  # type: ignore[import-untyped]

from ..types import Array, Language

_GROUPS = 1_500
_STEP = 0.01
_WARMUP = 1_500  # 从随机位置出发，先运行这些步，再选取正式起点。
_STRIDE = 150  # 考题记录结局和参考轨迹选取训练起点的间隔相同。
_TIMES = tuple(i * _STRIDE * _STEP for i in range(11))
_TRAJECTORIES = 2_000
_STARTS_PER_TRAJECTORY = 200
_NEIGHBORS = 400

# 读表时按字符串排序，“右”排在“左”之前。以下用 x < 0 表示是否在左边。
_SIDES = ("右边", "左边")


def _streams(seed: int) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    """分别给考题、对照和参考答卷分配随机数流。单独重算对照也能取回它自己的那一条。"""
    exam, control, reference = np.random.default_rng(seed).spawn(3)
    return exam, control, reference


def _velocity(state: Array) -> Array:
    """按洛伦兹方程同时计算所有轨迹的变化率。第一维依次是 x、y、z。"""
    x, y, z = state
    return np.array([10 * (y - x), x * (28 - z) - y, x * y - (8 / 3) * z])


def _advance(state: Array, steps: int) -> Array:
    """用四阶 Runge–Kutta 法逐步推进整批轨迹，保留传入的起点供其他时刻使用。"""
    for _ in range(steps):
        k1 = _velocity(state)
        k2 = _velocity(state + (_STEP / 2) * k1)
        k3 = _velocity(state + (_STEP / 2) * k2)
        k4 = _velocity(state + _STEP * k3)
        state = state + (_STEP / 6) * (k1 + 2 * (k2 + k3) + k4)
    return state


def _starts(rng: np.random.Generator, count: int) -> Array:
    """在覆盖小球常见位置的长方体内均匀选点，先模拟一段时间，减小初始分布的影响。"""
    initial = rng.uniform([-20, -30, 0], [20, 30, 50], size=(count, 3))
    return _advance(initial.T, _WARMUP)


def _snapshots(state: Array, count: int) -> Iterator[Array]:
    """从给定起点本身算起，每隔 1.5 个时间单位记录一次整批位置。"""
    yield state
    for _ in range(count - 1):
        state = _advance(state, _STRIDE)
        yield state


def _branches(starts: Array, copies: int, rng: np.random.Generator) -> Array:
    """分开时每份独立偏移一次，随后按相同规则运动。按时刻、组、分支记录是否在左边。"""
    offsets = rng.normal(0, 0.05, size=(*starts.shape, copies))
    state = starts[:, :, None] + offsets
    return np.stack([point[0] < 0 for point in _snapshots(state, len(_TIMES))])


def _observe(points: Array, rng: np.random.Generator) -> Array:
    """给每个起点的三个坐标加上相同强度的观测噪声，供考题和近邻查找使用。"""
    return points + rng.normal(0, 1.5, size=points.shape)


def _reference(observations: Array, rng: np.random.Generator) -> Array:
    """从独立的训练轨迹里找观测最接近的 400 个起点，按各时刻在左边的比例作答。"""
    # 训练起点不加分支扰动。末尾多跑十个间隔，让最后一个起点也有完整的未来。
    count = _STARTS_PER_TRAJECTORY + len(_TIMES) - 1
    history = np.empty((count, _TRAJECTORIES, 3))
    for i, state in enumerate(_snapshots(_starts(rng, _TRAJECTORIES), count)):
        history[i] = state.T
    # 起点和结局都先按采样时刻、再按轨迹编号展开，同一行始终来自同一条轨迹。
    points = history[:_STARTS_PER_TRAJECTORY].reshape(-1, 3)
    tree = KDTree(_observe(points, rng))
    neighbors = tree.query(observations, k=_NEIGHBORS, return_distance=False)
    forecasts = []
    for i in range(len(_TIMES)):
        left = history[i : i + _STARTS_PER_TRAJECTORY, :, 0] < 0
        forecasts.append(left.ravel()[neighbors].mean(axis=1))
    return np.stack(forecasts)


def write_bench(folder: str | Path, seed: int, lang: Language = "zh") -> Path:
    """把两份结局、分开前的观测和参考答卷写成普通 CSV，返回可直接交给读表模块的配置路径。"""
    exam, _, reference = _streams(seed)
    starts = _starts(exam, _GROUPS)
    left = _branches(starts, 2, exam)
    observations = _observe(starts.T, exam)
    forecasts = _reference(observations, reference)

    # 读表按名称排序，英文编号沿用中文的类别顺序，避免改变森林训练时的抽样行序。
    sides = _SIDES if lang == "zh" else ("1. Right", "2. Left")
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    with (
        (path / "observations.csv").open("w", encoding="utf-8", newline="") as obs,
        (path / "outcomes.csv").open("w", encoding="utf-8", newline="") as out,
        (path / "reference.csv").open("w", encoding="utf-8", newline="") as ref,
    ):
        questions = csv.writer(obs, lineterminator="\n")
        answers = csv.writer(out, lineterminator="\n")
        predictions = csv.writer(ref, lineterminator="\n")
        questions.writerow(["group", "x", "y", "z"])
        answers.writerow(["group", "branch", "time", "outcome"])
        predictions.writerow(["group", "time", *sides])
        for g, position in enumerate(observations):
            group = f"g{g + 1:04d}"
            questions.writerow([group, *position])
            for i, time in enumerate(_TIMES):
                for branch, side in enumerate(left[i, g], 1):
                    answers.writerow([group, branch, time, sides[int(side)]])
                p = forecasts[i, g]
                # 400 个近邻里每票占 0.0025，四位小数能保留每一票。
                predictions.writerow([group, time, f"{1 - p:.4f}", f"{p:.4f}"])

    config = path / "bench.toml"
    description = (
        '''name = "小球会跑到哪一边？"
question = "只知道小球出发时的大概位置，能猜出它过一会儿会在中线的左边还是右边吗？"
same_start = "在模拟中，把一颗小球复制成两颗，分开前它们的位置完全相同。"
shared = "两颗小球按相同的规则运动。它们分开时各自随机偏移了一点点，后来的差别都源于这次偏移。"'''
        if lang == "zh"
        else '''name = "A ball in a chaotic system"
question = "With a blurry view of the starting position, can you predict which side of the center line the ball will reach?"
same_start = "We copy a simulated ball so both copies start at exactly the same position."
shared = "Both balls follow the same rules. Each gets a tiny independent random displacement at the split. All later differences come from that displacement."'''
    )
    config.write_text(
        f"""{description}
observations = "observations.csv"
outcomes = "outcomes.csv"
seed = {seed}
repeats = 1
""",
        encoding="utf-8",
    )
    return config


def many_copies(seed: int) -> dict[float, tuple[Array, ...]]:
    """另取 1,500 个起点各复制 24 份，按试卷的类别顺序给出每份的独热比例，用于核对上限。"""
    _, control, _ = _streams(seed)
    left = _branches(_starts(control, _GROUPS), 24, control)
    return {
        time: tuple(np.stack((~side, side), axis=-1, dtype=float))
        for time, side in zip(_TIMES, left, strict=True)
    }
