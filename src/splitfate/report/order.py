"""让网页和印刷版用同一顺序显示克隆与分支，避免把两种图中的颜色和行读反。"""

from collections.abc import Iterable

from ..types import CloneResult


def branch_labels(
    clones: list[CloneResult], branch: str | None, total: int, zh: bool
) -> tuple[tuple[str, ...], str, str]:
    """按各克隆实际的分支名选择列标题，注明省略的克隆数。"""
    n = len(clones)
    branch_names = max((tuple(g.branches) for g in clones), key=len)
    constant = all(tuple(g.branches) == branch_names for g in clones)
    cols = len(branch_names)
    # 名称不统一时，列序仅表示每个克隆内的次序，各克隆原值保留在浮层里。
    prefix = "分支" if zh else "Branch"
    if branch in ("well", "culture", "mouse"):
        prefix = (
            {"well": "孔", "culture": "培养", "mouse": "小鼠"}[branch] if zh else branch.title()
        )
    elif constant and branch:
        prefix = branch
    branches = tuple(
        f"{prefix} {name if constant else i}" for i, name in enumerate(branch_names, 1)
    )
    heading = (
        ("同一克隆的两份结局" if cols == 2 else "同一克隆的多份结局")
        if zh
        else (
            "Two outcomes from the same clone"
            if cols == 2
            else "Repeated outcomes from the same clone"
        )
    )
    caption = (
        f"每行一个克隆，越靠上，各分支的结局越一致。共 {total:,} 个克隆。"
        if zh
        else f"Each row is one clone. The closest matches are at the top. {total:,} clones in all."
    )
    if total > n:
        caption += f"图中等距选取了 {n} 个克隆。" if zh else f" Showing {n} evenly spaced clones."
    return branches, heading, caption


def ordered_clones(clones: Iterable[CloneResult]) -> list[CloneResult]:
    """网页和论文插图共用一致程度降序，同分时按分支结局和克隆编号确定顺序。"""
    return sorted(clones, key=lambda g: (-g.agreement, tuple(g.branches.values()), g.clone))
