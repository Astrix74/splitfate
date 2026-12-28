"""生成演示题，把实测成绩与各自的已知答案对照。"""

from pathlib import Path

from .. import simulation
from ..data.cells import load_study
from ..report.layout import pad
from ..report.wording import points
from ..types import Language, Study, StudyResult, Table

# 固定种子，便于复算。
_DEMO_SEED = 0


def prepare_demo(folder: Path, lang: Language) -> tuple[Study, dict[str, Table]]:
    """生成演示试题，返回配置和参考答卷，随后走与普通试题相同的判卷流程。"""
    zh = lang == "zh"
    answers: dict[str, Table]
    folder.mkdir(parents=True, exist_ok=True)
    config = simulation.write_study(folder, _DEMO_SEED, lang)
    answers = {
        "看清起点" if zh else "Full start": folder / "full_start.csv",
        "只看表达" if zh else "Expression only": folder / "seen_only.csv",
    }
    return load_study(config), answers


def clone_comparison(result: StudyResult, zh: bool, answers: dict[str, Table]) -> list[str]:
    """把同一批模拟克隆的上限、两份最优答卷和孔内外差异与总体真值并排显示。"""
    scored = result.questions[0].result
    assert scored is not None
    point = scored.timepoints[0]
    parts = point.undecided_parts
    exact = simulation.exact_scores()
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
