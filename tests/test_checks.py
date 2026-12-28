"""用已知祖先的细胞核对体检，分别注入错行、异常文库和条码撞车。"""

from dataclasses import replace

import numpy as np
import pytest

from splitfate.checks import inspect
from splitfate.shares import split_shares
from splitfate.types import Cells, Check, Question, Study

_FATE = Question("fate", "命运", "会变成什么？", "一起培养", (6,), "well")


def _study(seed: int, groups: int = 120, shift: int = 0) -> Study:
    """每个克隆在第 2 天和两个孔各采两次。打散细胞后，只把第 6 天的条码错开。"""
    rng = np.random.default_rng(seed)
    rows = rng.permutation(groups * 6)
    ancestor = rows // 6
    well = np.array(["", "A", "B"])[rows % 6 // 2]
    late = well != ""
    batch = (ancestor % 2).astype(str)
    clone = ancestor.astype(str)
    clone[late] = np.roll(clone[late], shift)
    features = rng.normal(size=(groups, 3))[ancestor] + rng.normal(0, 0.3, (len(rows), 3))
    cells = Cells(
        rows.astype(str),
        clone,
        np.where(late, 6.0, 2.0),
        (ancestor % 3).astype(str),
        {"well": well, "batch": batch, "library": np.char.add(batch, well)},
        features,
    )
    return Study("模拟", "同一祖先", cells, (_FATE,), seed=seed, library="library", batch="batch")


@pytest.mark.parametrize("shift", [1, 5, 222])
def test_shift(shift: int) -> None:
    """体检应定位到发生错位的那一天。即使事先写了放行理由，也不改变体检的结果。"""
    study = _study(0, 500, shift)
    checks = inspect(study)
    early, late, libraries, collisions = checks
    assert (early.day, early.status, late.day, late.status) == (2, "pass", 6, "stop")
    assert early.values["p"] < 0.01 <= late.values["p"]
    assert early.values["probability"] > 0.85
    assert abs(late.values["probability"] - 0.5) < 0.06
    assert libraries.status == "warn" and collisions.status == "stop"
    assert checks == inspect(replace(study, accepted={"similarity": "已核对"}))


def test_clean() -> None:
    """100 份独立的正常研究，每份都有两个可检验的日期、四个晚期文库和两个批次。"""
    stops = 0
    for seed in range(100):
        checks = inspect(_study(seed))
        assert all(check.status != "skip" for check in checks)
        stops += any(check.status == "stop" for check in checks)
    assert stops <= 2


def test_order_and_limit() -> None:
    """文库内超过两千对时只抽两千对，逆转谱系表不改变任何一次抽样的结果。"""
    study = replace(_study(3, 2100), library=None)
    checks = inspect(study)
    early, late, libraries, _ = checks
    assert early.values["pairs"] == late.values["pairs"] == 2000
    assert libraries.status == "skip"
    cells = study.cells
    reverse = Cells(
        cells.cell[::-1],
        cells.clone[::-1],
        cells.day[::-1],
        cells.type[::-1],
        {name: values[::-1] for name, values in cells.columns.items()},
        cells.features[::-1],
    )
    assert inspect(replace(study, cells=reverse)) == checks


def test_library() -> None:
    """一个文库有 40 对完全相同的特征，平局算一半。当天不足 100 对仍须列出这个文库。"""
    study = _study(11, 80)
    cells = study.cells
    cells.features[cells.columns["library"] == "0"] = 1
    early, late, libraries, collisions = inspect(study)
    assert early.status == "skip" and early.values["pairs"] == 80
    assert 0.65 < early.values["probability"] < 0.75
    assert late.status == collisions.status == "pass"
    assert libraries.status == "warn" and libraries.names == ("0",)
    assert libraries.values["checked"] == 6
    assert inspect(_study(11, 78))[2].status == "skip"


def test_types_and_missing_barcodes() -> None:
    """没有特征时按类型比，平局按一半算。没有条码或类型的细胞都不能凑足最低对数。"""
    study = _study(8, 100)
    cells = replace(study.cells, features=None)
    study = replace(study, cells=cells)
    early, late, _, _ = inspect(study)
    assert early.status == late.status == "pass"
    assert early.values["pairs"] == 100
    assert early.values["probability"] == pytest.approx(1 - early.values["same_type"] / 2)
    cells.clone[cells.cell == "0"] = ""
    assert inspect(study)[0].values["pairs"] == 99
    cells.type[cells.day == 2] = ""
    cells.type[cells.day == 6] = "a"
    early, late, libraries, _ = inspect(study)
    assert early.values == {"pairs": 0}
    assert late.status == "skip" and late.values["same_type"] == 1
    assert late.values["probability"] == 0.5 and "p" not in late.values
    assert libraries.names == ("0A", "0B", "1A", "1B")


def _barcodes(seed: int, singles: int) -> Study:
    """让全部祖先从同一条码库抽签。前 1500 个祖先在两孔都有后代，其余只在随机一个孔出现。"""
    rng = np.random.default_rng(seed)
    n = 1500 + singles
    ancestors = np.r_[np.arange(1500), np.arange(n)]
    wells = np.repeat(["A", "B"], [1500, n])
    if singles:
        wells[-singles:] = rng.choice(["A", "B"], singles)
    counts = 1 + rng.poisson(3, len(wells))
    ancestor = np.repeat(ancestors, counts)
    barcode = rng.integers(3 * n, size=n)
    cells = Cells(
        np.arange(len(ancestor)).astype(str),
        barcode[ancestor].astype(str),
        np.full(len(ancestor), 6.0),
        rng.integers(2, size=n)[ancestor].astype(str),
        {
            "ancestor": ancestor.astype(str),
            "batch": (ancestor % 2).astype(str),
            "well": np.repeat(wells, counts),
        },
    )
    return Study("条码抽签", "同一祖先", cells, (_FATE,), seed=seed, batch="batch")


def _truth(cells: Cells) -> tuple[float, float]:
    """对每个同名克隆枚举跨孔的细胞对，直接数祖先不同的比例，再用真实类型计算撞车后的上限。"""
    ancestors = cells.columns["ancestor"]
    names, indices = np.unique(cells.clone, return_inverse=True)
    well = (cells.columns["well"] == "B").astype(int)
    totals = np.zeros((len(names), 2, 2))
    np.add.at(totals, (indices, well, cells.type.astype(int)), 1)
    pairs = totals[(totals.sum(axis=2) > 0).all(axis=1)]
    branches = pairs / pairs.sum(axis=2, keepdims=True)
    # 未撞车时每个祖先的后代类型完全相同，因此上限为 1。
    _, _, undecided = split_shares(branches, np.full((len(pairs), 2), 0.5))
    order = indices.argsort()
    fractions = []
    for group in np.split(order, np.flatnonzero(np.diff(indices[order])) + 1):
        left = ancestors[group[well[group] == 0]]
        right = ancestors[group[well[group] == 1]]
        if len(left) and len(right):
            fractions.append((left[:, None] != right).mean())
    return float(np.mean(fractions)), 1 - undecided


@pytest.mark.parametrize("singles", [0, 6000])
def test_collision_estimate(singles: int) -> None:
    """分别让全部或两成祖先在两孔都有后代，核对假姐妹比例及上限的实际降幅。"""
    differences = []
    for seed in range(5):
        study = _barcodes(seed, singles)
        check = inspect(study)[-1]
        truth, ceiling = _truth(study.cells)
        phi = check.values["phi"]
        assert check.question == "fate"
        assert check.status == ("stop" if phi >= 0.30 else "warn")
        assert 0.05 < truth <= 0.30
        assert abs(phi - truth) < 0.03
        differences.append(ceiling - (1 - phi))
    # 每次只有一批随机的细胞类型。跨种子检查上限的平均降幅。
    assert abs(np.mean(differences)) < 0.03


@pytest.mark.parametrize(
    ("total", "shared", "expected"), [(42, 1, "pass"), (42, 2, "warn"), (26, 6, "stop")]
)
def test_thresholds(total: int, shared: int, expected: str) -> None:
    """两批等大且每个祖先都在两孔出现时，估计占比等于跨批同名数除以去重后的名字数。"""
    study = _study(2, total)
    cells = study.cells
    for i in range(shared):
        cells.clone[cells.clone == str(2 * i + 1)] = str(2 * i)
    cells.type[:] = ""
    check = inspect(study)[-1]
    assert check.status == expected
    assert check.values["phi"] == shared / (total - shared)


def test_collision_scope() -> None:
    """只在不同分支、不同批次间估计同名率。缺少批次、分支或同名克隆时没有可报告的占比。"""
    study = _study(0)
    assert inspect(replace(study, batch=None))[-1].status == "skip"
    cells = study.cells
    cells.clone[cells.columns["well"] == "A"] = "x"
    assert inspect(study)[-1].status == "skip"
    cells.clone[:] = "x"
    check = inspect(study)[-1]
    assert check.values == {"rate": 1, "overlap": 1, "phi": 1}
    assert check.status == "stop"
    cells.columns["batch"][:] = "0"
    assert inspect(study)[-1].status == "skip"


def test_three_branches() -> None:
    """三对孔的可比数为 3、3、2，同名数为 2、2、0。重复测到同一个克隆不能增加权重。"""
    cells = Cells(
        np.arange(8).astype(str),
        np.array(list("xxyxyxyy")),
        np.full(8, 6.0),
        np.full(8, "a"),
        {"well": np.array(list("AAABBCCC")), "batch": np.array(list("01001011"))},
    )
    study = Study("三孔", "条码", cells, (_FATE,), batch="batch")
    check = inspect(study)[-1]
    assert check.values == {"rate": 0.5, "overlap": 6, "phi": 17 / 24}


def test_ties_and_odd_groups() -> None:
    """每组三个细胞只凑一对。特征全相同时每一轮都平局，观察值也计入置换检验。"""
    group = np.arange(300) // 3
    cells = Cells(
        np.arange(300).astype(str),
        group.astype(str),
        np.full(300, 6.0),
        np.full(300, "a"),
        {"well": np.full(300, "A")},
        np.full((300, 2), 1e300),
    )
    check = inspect(Study("三细胞", "条码", cells, (_FATE,)))[0]
    assert check.status == "stop"
    assert check.values == {"pairs": 100, "probability": 0.5, "p": 1.0}


def _unbarcoded(early: np.ndarray, late: np.ndarray) -> Study:
    """构造两天的无条码细胞，编号和日期相关，不能按编号优先挑选等距邻居。"""
    n = len(early) + len(late)
    cells = Cells(
        np.arange(n).astype(str),
        np.full(n, ""),
        np.repeat([2, 6], [len(early), len(late)]),
        np.full(n, ""),
        {"well": np.full(n, "")},
        np.vstack((early, late)),
    )
    return Study("早晚相邻", "同一祖先", cells, (replace(_FATE, start_days=(2,)),), seed=11)


@pytest.mark.parametrize(("clusters", "status"), [(4, "warn"), (5, "pass")])
def test_mixing_threshold(clusters: int, status: str) -> None:
    """每团 15 个早期细胞和 1 个晚期细胞，余下的早期细胞各自只挨着早期。正好 5% 时通过。"""
    early = np.minimum(np.arange(100) // 15, clusters)
    late = np.r_[np.arange(clusters), np.full(100 - clusters, clusters + 1)]
    study = _unbarcoded(early[:, None] * 1e290, late[:, None] * 1e290)
    assert inspect(study)[-1] == Check(
        "mixing",
        status,
        "fate",
        values={"early": 100, "late": 100, "sample": 100, "late_fraction": clusters / 100},
    )


def test_mixing_scope_and_ties() -> None:
    """全部重合时除自身外每个邻居机会相同。只数无条码细胞，早晚任一侧不足 100 个都跳过。"""
    study = _unbarcoded(np.zeros((100, 2)), np.zeros((120, 2)))
    (q,) = study.questions
    questions = (q, replace(_FATE, key="ceiling"), replace(q, key="numeric", outcome="size"))
    checks = [c for c in inspect(replace(study, questions=questions)) if c.code == "mixing"]
    assert checks == [
        Check(
            "mixing",
            "pass",
            "fate",
            values={
                "early": 100,
                "late": 120,
                "sample": 100,
                "late_fraction": pytest.approx(100 / 199),
            },
        )
    ]
    for day, other in [(2, 120), (6, 100)]:
        clone = study.cells.clone.copy()
        clone[np.flatnonzero(study.cells.day == day)[99:]] = "t"
        check = inspect(replace(study, cells=replace(study.cells, clone=clone)))[-1]
        assert check.code == "mixing" and check.status == "skip"
        assert sorted(check.values.values()) == [99, other]


def test_mixing_sample_and_order() -> None:
    """对照独立的逐行全排序。抽样不受行序、其他题目、条码细胞的坐标或类型筛选影响。"""
    rng = np.random.default_rng(4)
    study = _unbarcoded(rng.normal(size=(2003, 2)), rng.normal(size=(2050, 2)))
    cells = study.cells
    cells.clone[[3, 2050]] = "tag"
    rng = np.random.default_rng(study.seed)
    sample = []
    for day in (2, 6):
        rows = np.flatnonzero((cells.day == day) & (cells.clone == ""))
        sample.extend(rng.choice(sorted(rows, key=cells.cell.__getitem__), 2000, replace=False))
    points = cells.features[sample]
    hits = 0
    for i, row in enumerate(points[:2000]):
        distances = np.linalg.norm(points - row, axis=1)
        distances[i] = np.inf
        hits += np.count_nonzero(distances.argsort()[:15] >= 2000)
    check = inspect(study)[-1]
    assert check.values == {
        "early": 2002,
        "late": 2049,
        "sample": 2000,
        "late_fraction": hits / 30000,
    }
    cells.features[cells.clone != ""] = 1e300
    cells.type[:] = "x"
    reverse = Cells(
        cells.cell[::-1],
        cells.clone[::-1],
        cells.day[::-1],
        cells.type[::-1],
        {"well": cells.columns["well"][::-1]},
        cells.features[::-1],
    )
    q = replace(study.questions[0], drop=("x",))
    assert (
        inspect(replace(study, cells=reverse, questions=(replace(q, key="first"), q)))[-1] == check
    )
