"""只从各时点的谱系编号和分支覆盖筛选候选克隆，分开记录两种防串折规则的损耗。"""

import hashlib
from collections import Counter, defaultdict

from benches.watermelon.quality import Record


def _components(records: list[Record]) -> tuple[dict[str, str], set[str]]:
    """按同一细胞内共现的标签连边。中间时点也能揭示跨分支的多标签关系。"""
    parents = {}
    mixed = set()

    def root(tag: str) -> str:
        """压缩路径并返回分量代表，其标签仅用来分组。"""
        parents.setdefault(tag, tag)
        while parents[tag] != tag:
            parents[tag] = parents[parents[tag]]
            tag = parents[tag]
        return tag

    for cell in records:
        tags = cell.tags
        if len(tags) > 1:
            mixed.update(tags)
            for tag in tags[1:]:
                parents[root(tag)] = root(tags[0])
    return {tag: root(tag) for tag in mixed}, mixed


def select(records: list[Record], cohort: str) -> tuple[set[str], dict[str, int]]:
    """固定克隆资格，按早期观测与分支覆盖排序，绝不读取或合并各分选层的数量。"""
    if cohort not in ("strict", "component"):
        raise ValueError("未知 Watermelon 群体。")
    parents, mixed = _components(records)
    early = Counter()
    branches = defaultdict(set)
    single = set()
    for r in records:
        if len(r.tags) != 1:
            continue
        tag = r.tags[0]
        single.add(tag)
        if r.day == 0:
            early[tag] += 1
        elif r.day == 14:
            branches[tag].add(r.branch)

    def priority(tag: str) -> tuple[bool, bool, bytes]:
        """同级时用预设前缀的摘要固定选择，不受表格行序影响。"""
        return (
            early[tag] < 2,
            len(branches[tag]) < 2,
            hashlib.sha256(("sf20261229:" + tag).encode("ascii")).digest(),
        )

    linked = early.keys() & branches.keys()
    groups = defaultdict(list)
    for tag in linked:
        groups[parents.get(tag, tag)].append(tag)
    selected = (
        linked - mixed
        if cohort == "strict"
        else {min(group, key=priority) for group in groups.values()}
    )
    paired = {tag for tag in selected if len(branches[tag]) == 2}
    two = {tag for tag in selected if early[tag] >= 2}
    stats = {
        "metadata_rows": len(records),
        "missing_tags": sum(not r.tags for r in records),
        "multiple_tags": sum(len(r.tags) > 1 for r in records),
        "reference_cells": sum(r.day == 0 and not r.tags for r in records),
        "single_tags": len(single),
        "ever_coobserved_single_tags": len(single & mixed),
        "early_single_tags": len(early),
        "late_single_tags": len(branches),
        "late_paired_single_tags": sum(len(wells) == 2 for wells in branches.values()),
        "linked_single_tags": len(linked),
        "linked_paired_single_tags": sum(len(branches[tag]) == 2 for tag in linked),
        "linked_two_early_paired": sum(
            len(branches[tag]) == 2 and early[tag] >= 2 for tag in linked
        ),
        "linked_groups": len(groups),
        "largest_linked_group": max(map(len, groups.values()), default=0),
        "not_selected_linked": len(linked - selected),
        "eligible": len(selected),
        "paired": len(paired),
        "eligible_two_early": len(two),
        "eligible_two_early_paired": len(two & paired),
        "early_cells": sum(early[tag] for tag in selected),
        "late_cells": sum(
            r.day == 14 and len(r.tags) == 1 and r.tags[0] in selected for r in records
        ),
    }
    return selected, stats
