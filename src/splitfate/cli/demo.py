"""生成演示题，把实测成绩与各自的已知答案对照。"""

from pathlib import Path

from ..data.cells import load_study
from ..data.config import load_bench
from ..demos import chaos, clones, world
from ..report.layout import pad
from ..report.wording import points
from ..scoring.shares import grade
from ..types import Bench, Language, Result, Study, StudyResult, Table, time_label

# 演示的试题和独立对照使用同一种子，便于重新生成整套结果。
_DEMO_SEED = 0


def prepare_demo(
    folder: Path, example: str, lang: Language
) -> tuple[Bench | Study, dict[str, Table]]:
    """生成演示试题，返回配置和参考答卷，随后走与普通试题相同的判卷流程。"""
    zh = lang == "zh"
    answers: dict[str, Table]
    folder.mkdir(parents=True, exist_ok=True)
    if example == "clones":
        config = clones.write_study(folder, _DEMO_SEED, lang)
        answers = {
            "看清起点" if zh else "Full start": folder / "full_start.csv",
            "只看表达" if zh else "Expression only": folder / "seen_only.csv",
        }
        return load_study(config), answers
    if example == "world":
        config = world.write_bench(folder, _DEMO_SEED, lang)
        answers = {
            "看清起点" if zh else "Full start": folder / "full_start.csv",
            "只知道行号" if zh else "Row only": folder / "row_only.csv",
        }
    else:
        config = chaos.write_bench(folder, _DEMO_SEED, lang)
        answers = {"参考模型" if zh else "Reference": folder / "reference.csv"}
    return load_bench(config), answers


def clone_comparison(result: StudyResult, zh: bool, answers: dict[str, Table]) -> list[str]:
    """把同一批模拟克隆的上限、两份最优答卷和孔内外差异与总体真值并排显示。"""
    scored = result.questions[0].result
    assert scored is not None
    point = scored.timepoints[0]
    parts = point.undecided_parts
    exact = clones.exact_scores()
    full, seen = answers
    rows = [
        ("起点上限" if zh else "Ceiling", point.ceiling, "ceiling"),
        ("看清起点" if zh else "Full start", point.entries[full].score, "ceiling"),
        (
            "只看表达的最高分" if zh else "Best from expression",
            point.entries[seen].score,
            "seen_only",
        ),
        ("同一孔内的混合" if zh else "Within wells", parts.within if parts else None, "within"),
        (
            "两个孔之间的差异" if zh else "Between wells",
            parts.between if parts else None,
            "between",
        ),
    ]
    header = ("模拟克隆", "估计值", "标准答案") if zh else ("Simulated clones", "Estimate", "Exact")
    lines = [pad(header[0], 22) + pad(header[1], 10, right=True) + pad(header[2], 12, right=True)]
    for name, estimate, key in rows:
        value = points(estimate.estimate) if estimate else "-"
        lines.append(
            pad(name, 22) + pad(value, 10, right=True) + pad(points(exact[key]), 12, right=True)
        )
    return lines


def world_comparison(result: Result, zh: bool, answers: dict[str, Table]) -> list[str]:
    """逐步对照小世界的已知规则，比较完整和部分观测下的得分。"""
    exact = world.exact_scores(_DEMO_SEED)
    # 用交卷时的原名取分。非 UTF-8 终端显示英文，写出的答卷仍按指定语言命名。
    known, row = answers
    rows = [
        "步数     上限     看清起点  标准答案  只知道行号  标准答案"
        if zh
        else "Step  Ceiling   Full start     Exact    Row only     Exact"
    ]
    for point in result.timepoints:
        assert point.time is not None
        ceiling, half = exact[point.time]
        full = point.entries[known].score
        score = point.entries[row].score
        rows.append(
            f"{time_label(point.time):>4}  {100 * point.ceiling.estimate:z7.1f}  {100 * full.estimate:z11.1f}"
            f"  {100 * ceiling:z8.1f}  {100 * score.estimate:z10.1f}  {100 * half:z8.1f}"
        )
    rows.append(
        "两个标准答案的差距，只换模型补不上。"
        if zh
        else "No model can close the exact gap with these inputs."
    )
    return rows


def chaos_comparison(result: Result, zh: bool) -> list[str]:
    """并排显示同一时刻两份和独立生成的 24 份结局估计出的上限。"""
    copies = chaos.many_copies(_DEMO_SEED)
    rows = [
        "时刻    起点上限（两份）    起点上限（24 份）"
        if zh
        else "Time    Ceiling (2 copies)    Ceiling (24 copies)"
    ]
    for point in result.timepoints:
        assert point.time is not None
        other = grade(copies[point.time], {}, 2000, _DEMO_SEED).ceiling
        rows.append(
            f"{time_label(point.time):>4}    {100 * point.ceiling.estimate:z8.1f}              {100 * other.estimate:z8.1f}"
        )
    rows.extend(
        (
            "参考模型用另外 40 万个起点训练。"
            if zh
            else "The reference model trained on 400,000 other starts.",
            "另取 1,500 个起点各跑 24 次，核对两次的估计。"
            if zh
            else "24 runs at 1,500 new starts check the two-run estimate.",
        )
    )
    return rows
