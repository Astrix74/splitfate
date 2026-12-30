"""核对公开研究汇总，将同一份数字和两幅图填入中英文论文，可用本机浏览器打印。"""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from typing import Any

from benches.larry.geo import CELL_SHA

NAMES = {"larry": "LARRY", "celltag": "CellTag-multi", "strack": "STRACK", "iep": "iEP"}
# 正式成绩单按克隆重抽的次数，论文方法一节写明了这个数。
REPORT_DRAWS = 2000
type Band = tuple[float, float, float]
type Report = dict[str, Any]
# 单套数据的抽样预算和校准后各方法相对逻辑回归的分差。
type Sampling = tuple[int, list[float]]


def finite(value: Any, field: str) -> None:
    """沿字段路径检查整份汇总，包括论文未引用的数值。"""
    if isinstance(value, (list, dict)):
        for key, child in enumerate(value) if isinstance(value, list) else value.items():
            finite(child, f"{field}.{key}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} 不是有限值")


def band(item: Report, *, family: bool = False, factor: int = 1) -> Band:
    """读取点估计与指定区间，比例在这里换成分或百分比。"""
    prefix = "family_" if family else ""
    return item["estimate"] * factor, item[prefix + "low"] * factor, item[prefix + "high"] * factor


def check(ok: bool, item: str) -> None:
    """核对汇总之间应当一致的项目，数据名由读取方补上。"""
    if not ok:
        raise ValueError(f"核对失败：{item}")


def sister_scaling(sister: Report, scaling: Report, contrast: Report | None) -> Report:
    """提取姐妹网络和缩放比较，按各方法的得分复核分差。开发数据另有对比学习。"""
    check(scaling.get("post_hoc") is True, "scaling.post_hoc")
    check(sister["n"] == scaling["n"], "sister 与 scaling 克隆数")
    d: Report = {"n": sister["n"], "unlinked": sum(sister["unlinked"])}
    for k in "ABCDE":
        d[k.lower()] = sister["methods"][k]["score"]["estimate"]
    for k in "ABE":
        d["hit_" + k.lower()] = sister["methods"][k]["hit"] * 100
    for k in "ABC":
        d["e_" + k.lower()] = band(sister["E_minus"][k], family=True)
    for k, key in (("C-B", "c_b"), ("D-B", "d_b"), ("E-E_only", "e_only")):
        d[key] = band(sister["secondary"][k])
    for k in ("builtin", "shared"):
        d[k] = scaling["scores"][k]["estimate"]
    diffs = scaling["differences"]
    d.update(shared_builtin=band(diffs["shared-builtin"]), e_builtin=band(diffs["E-builtin"]))
    check(abs(d["b"] - d["a"] - diffs["B-A"]["estimate"]) <= 1e-6, "scaling B-A")
    check(abs(d["e"] - d["builtin"] - d["e_builtin"][0]) <= 1e-6, "scaling E-builtin")
    if contrast is not None:
        check(contrast.get("development") is True, "contrastive.development")
        check(d["n"] == contrast["n"], "contrastive 克隆数")
        d["f"] = contrast["score"]["estimate"]
        for k in "AE":
            diff = band(contrast["F_minus"][k])
            check(abs(d["f"] - d[k.lower()] - diff[0]) <= 1e-6, f"contrastive F-{k}")
            d["f_" + k.lower()] = diff
    return d


def paired_network(sister: Report, culture: Report, net: Report) -> tuple[Report, Report]:
    """核对双孔研究与早先网络，返回论文用值及供抽样比较核对的主问题结果。"""
    (fate,) = [q["result"] for q in culture["questions"] if q["key"] == "fate"]
    pair = sister["paired"]
    check(sister["n"] == fate["counts"]["training"], "culture 训练克隆数")
    check(pair["n"] == net["graded"] == fate["counts"]["graded"], "双孔克隆数")
    check(net["inputs"] == culture["inputs"], "network 与 culture 输入指纹")
    ceiling = band(pair["ceiling"])
    first, second = band(net["ceiling"], factor=100), band(fate["ceiling"], factor=100)
    estimates = [ceiling[0], first[0], second[0]]
    check(max(estimates) - min(estimates) <= 1e-6, "双孔上限")
    check(first[1:] == second[1:], "network 与 culture 上限区间")
    b = pair["methods"]["B"]
    return {
        "classes": len(fate["classes"]),
        "pairs": pair["n"],
        "ceiling": ceiling,
        "pair_b": band(b["score"]),
        "gap_b": band(b["gap"]),
        "network": band(net["entries"]["network"]["versus_baseline"], factor=100),
    }, fate


def shared_scale(
    official: Report, early: Report, culture: Report, fate: Report, mirror: str | None
) -> Report:
    """核对两种坐标上的共用尺度结果与正式成绩单同源，取各自的配对分差。

    正式坐标对照主要结果，早期坐标对照只用早期细胞的检查。mirror 是登记过的备用来源的
    细胞表指纹，它没有拟时序列，坐标仍须与正式成绩单相同。
    """
    cells, features = culture["inputs"]
    tables = [cells, cells | {"sha256": mirror}] if mirror else [cells]
    strict = culture["sensitivity"]
    strict = strict.get("early_only", strict)
    d: Report = {}
    for key, file, report, coordinates, reference in (
        ("official", "shared_scale", official, features, fate["entries"]["logistic"]),
        ("early", "shared_scale_early", early, strict["input"], strict.get("logistic", strict)),
    ):
        (result,) = [q["result"] for q in report["questions"] if q["key"] == "fate"]
        entries = result["entries"]
        check(report["inputs"] in [[t, coordinates] for t in tables], f"{file} 输入指纹")
        check(result["counts"]["graded"] == fate["counts"]["graded"], f"{file} 克隆数")
        check(entries["logistic"]["score"] == reference["score"], f"{file} 逻辑回归得分")
        d[key + "_shared"] = band(entries["logistic_shared"]["versus_baseline"], factor=100)
    return d


def second_cell(name: str, dose: Report, shared: Report, depth: Report | None) -> Report:
    """核对第二个细胞的两种缩放设置，按实验设计选区间并补充等深度比较。"""
    check(shared.get("post_hoc") is True, "dose_shared.post_hoc")
    check(dose["n"] == shared["n"], "dose 与 dose_shared 克隆数")
    d: Report = {
        "second_n": dose["n"],
        "one": dose["scores"]["one"]["estimate"],
        "two": dose["scores"]["two"]["estimate"],
        "gain": band(dose["primary"], family=name != "watermelon"),
        "gain_shared": band(shared["gains"]["100"]),
    }
    if name != "watermelon":
        d["share"] = band(dose["paired"]["fraction"], factor=100)
    if depth is not None:
        d["split"] = band(depth["two_half_minus_one"])
    return d


def sampling_comparisons(sampling: Report, fate: Report) -> Sampling:
    """逐次核对抽样的逻辑回归基线，返回细胞预算和各方法的分差。"""
    peers = []
    for sample in sampling["samples"]:
        entries = sample["entries"]
        check(
            entries["logistic"]["score"] == fate["entries"]["logistic"]["score"],
            f"抽样 {sample['sample_seed']} 逻辑回归得分",
        )
        for k in ("cellrank_fit", "cospar_fit", "transport_fit"):
            peers.append(entries[k]["versus_baseline"]["estimate"] * 100)
    return sampling["max_cells"], peers


def dataset(root: Path, name: str) -> tuple[Report, Sampling | None]:
    """按数据集选择已有的实验，分别返回论文用值和跨数据汇总所需的抽样结果。"""

    def read(file: str) -> Report:
        """仅读取公开汇总，逐项检查数值是否有限。"""
        path = root / "benches" / name / "results" / f"{file}.json"
        if not path.is_file():
            raise ValueError(f"缺少 {path.name}")
        result: Report = json.loads(path.read_text(encoding="utf-8"))
        finite(result, file)
        return result

    values: Report = {}
    if name != "iep":
        depth = read("dose_depth") if name in ("celltag", "strack") else None
        values = second_cell(name, read("dose"), read("dose_shared"), depth)
    if name == "watermelon":
        return values, None
    sister = read("sister")
    contrast = read("contrastive") if name == "larry" else None
    values.update(sister_scaling(sister, read("scaling"), contrast))
    if name == "iep":
        return values, None
    culture, net = read("culture"), read("network")
    paired, fate = paired_network(sister, culture, net)
    values.update(paired)
    mirror = CELL_SHA if name == "larry" else None
    official, early = read("shared_scale"), read("shared_scale_early")
    values.update(shared_scale(official, early, culture, fate, mirror))
    sampling = read("sampling") if name in ("larry", "celltag") else None
    for report in (culture, net, official, early, sampling):
        check(report is None or report["settings"]["draws"] == REPORT_DRAWS, "正式成绩单重抽次数")
    return values, sampling_comparisons(sampling, fate) if sampling else None


def display(value: float | Band) -> str:
    """统一处理分值和百分比的负零与接近零的区间端点。"""

    def number(x: float, endpoint: bool = False) -> str:
        """保留非零端点的方向，点估计不显示负零。"""
        if round(x, 1) == 0:
            if endpoint and x:
                return f"{x:.2f}".replace("-", "−")
            return "0.0"
        return f"{x:.1f}".replace("-", "−")

    if isinstance(value, tuple):
        point, low, high = value
        return f"{number(point)} [{number(low, True)},\u00a0{number(high, True)}]"
    return number(value)


def forest(groups: dict[str, dict[str, Band]], ticks: range) -> str:
    """按组绘制森林图，共用横轴；开发数据在主要比较中用空心圆。"""

    def x(value: float) -> float:
        """将分值线性映射到标签与数字列之间。"""
        return 136 + (value - ticks[0]) * 277 / (ticks[-1] - ticks[0])

    rows = sum(map(len, groups.values()))
    axis = rows * 18 + 9 * len(groups)
    parts = [
        f'<svg viewBox="0 0 560 {axis + 23}" font-size="11" fill="#222">',
        f'<path d="M{x(0)} 1V{axis} M136 {axis}H413" stroke="#777" fill="none"/>',
    ]
    for t in ticks:
        label = str(t).replace("-", "−")
        parts.append(
            f'<path d="M{x(t)} {axis}v4" stroke="#777"/>'
            f'<text x="{x(t)}" y="{axis + 17}" text-anchor="middle">{label}</text>'
        )
    top = 0
    for title, group in groups.items():
        if top:
            parts.append(f'<path d="M0 {top}H560" stroke="#ccc" stroke-width=".6"/>')
        parts.append(f'<text y="{top + 9 * len(group) + 8}" font-weight="bold">{title}</text>')
        for i, (label, (point, low, high)) in enumerate(group.items()):
            y = top + 14 + i * 18
            fill = "white" if label == "LARRY" else "#1f3f66"
            parts.append(
                f'<g transform="translate(0 {y})">'
                f'<text x="{104 if label == "B" else 58}" y="4">{label}</text>'
                f'<path d="M{x(low):.3f} 0H{x(high):.3f}" stroke="#333" stroke-width="1.2"/>'
                f'<circle cx="{x(point):.3f}" r="3.3" stroke="#1f3f66" fill="{fill}"/>'
                f'<text x="558" y="4" text-anchor="end">{display((point, low, high))}</text></g>'
            )
        top += 18 * len(group) + 9
    return "".join(parts) + "</svg>"


def load_reports(root: Path) -> dict[str, str]:
    """一次读完论文汇总，在舍入前计算跨数据结果和两张图。"""
    peers: list[float] = []
    budgets: set[int] = set()
    data = {}
    for name in (*NAMES, "watermelon"):
        try:
            data[name], sampling = dataset(root, name)
        except KeyError as exc:
            raise ValueError(f"{name} 缺少字段 {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"{name} {exc}") from exc
        if sampling is not None:
            budget, differences = sampling
            budgets.add(budget)
            peers.extend(differences)
    if len(budgets) != 1:
        raise ValueError("larry 与 celltag 抽样预算不同")
    main = {
        f"E − {k.upper()}": {label: data[n]["e_" + k] for n, label in NAMES.items()} for k in "abc"
    }
    paired = {
        label: {"": data[n]["ceiling"], "B": data[n]["pair_b"]}
        for n, label in NAMES.items()
        if n != "iep"
    }
    counts = {"n", "second_n", "pairs", "unlinked", "classes"}
    values = {
        f"{n}_{k}": f"{v:,}" if k in counts else display(v[0] if k == "pair_b" else v)
        for n, d in data.items()
        for k, v in d.items()
    }
    bounds = [v for group in main.values() for row in group.values() for v in row]
    ticks = range(math.floor(min(0, *bounds)), math.ceil(max(1, *bounds)) + 1)
    values.update(
        max_e_b=display(max(d["e_b"][2] for n, d in data.items() if n in NAMES and n != "larry")),
        peer_count=str(len(peers)),
        peer_wins=str(sum(v > 0 for v in peers)),
        figure_main=forest(main, ticks),
        figure_ceiling=forest(paired, range(0, 101, 20)),
    )
    return values


def generate(root: Path, out: Path) -> list[Path]:
    """两份模板全部填好后才写入离线网页，返回可供打印的路径。"""
    values = load_reports(root)
    folder = root / "docs/paper"
    values.update(
        style=(folder / "style.css").read_text(encoding="utf-8"),
        references=(folder / "references.html").read_text(encoding="utf-8"),
    )
    pages = {}
    for lang in ("zh", "en"):
        template = Template((folder / f"{lang}.html").read_text(encoding="utf-8"))
        try:
            pages[out.resolve() / f"splitfate-{lang}.html"] = template.substitute(values)
        except KeyError as exc:
            raise ValueError(f"{lang} 未定义占位符 {exc}") from exc
    out.mkdir(parents=True, exist_ok=True)
    for path, html in pages.items():
        path.write_text(html, encoding="utf-8")
    return list(pages)


def _print(html: Path) -> None:
    """使用一次性浏览器配置打印本地页面，避免页眉泄露文件路径。"""
    browser = (
        shutil.which("chromium")
        or shutil.which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    with TemporaryDirectory(dir=html.parent) as temp:
        pdf = Path(temp) / "paper.pdf"
        command = [
            browser,
            "--headless",
            "--renderer-process-limit=2",
            "--num-raster-threads=1",
            "--no-first-run",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            "--disable-gpu",
            f"--user-data-dir={temp}/profile",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf}",
            html.as_uri(),
        ]
        # Chrome 可能在写完 PDF 后才退出超时，用本次打印文件的首尾判断是否成功。
        try:
            result = subprocess.run(
                command, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60
            )
            output = result.stdout
        except subprocess.TimeoutExpired as exc:
            output = exc.output or b""
        content = pdf.read_bytes() if pdf.is_file() else b""
        if not (content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")):
            raise RuntimeError(f"Chrome 未完整打印 {html.name}\n{output.decode(errors='replace')}")
        pdf.replace(html.with_suffix(".pdf"))


def main() -> None:
    """从源码根目录运行；默认只生成离线网页，可选择一并打印。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    for html in generate(args.root, args.out):
        if args.pdf:
            _print(html)


if __name__ == "__main__":
    main()
