"""只读研究汇总，生成带数据图和出处的中文研究稿。打印需要本地 Chrome 或 Chromium。"""

import argparse
import json
import shutil
import subprocess
from html import escape
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from typing import Any

# 顺序与文稿中的数据列、图例和引用保持一致。
_STUDIES = {"larry": "LARRY", "celltag": "CellTag-multi", "strack": "STRACK"}
_MODELS = {
    "logistic": "逻辑回归",
    "forest": "随机森林",
    "network": "神经网络",
    "walk": "原始游走",
    "walk_fit": "校准游走",
}
type Report = dict[str, Any]


def _reject(value: str) -> None:
    """不把非有限值写成论文中的成绩。"""
    raise ValueError(f"汇总文件包含无效数值 {value}")


def _main(study: Report) -> Report:
    """各实验都有多道题，按固定主问题的键选取评估克隆。"""
    matches: list[Report] = [
        q["result"] for q in study["culture"]["questions"] if q["key"] == "fate"
    ]
    (answer,) = matches
    return answer


def load_reports(root: Path) -> dict[str, Report]:
    """核对数据指纹、评估范围及对照结果，再把三套实验交给排版。"""
    reports = {}
    for name in _STUDIES:
        path = root / "benches" / name / "results"
        files = ["culture", "network"] if name == "strack" else ["culture", "network", "sampling"]
        study = {
            key: json.loads((path / f"{key}.json").read_bytes(), parse_constant=_reject)
            for key in files
        }
        main = _main(study)
        source, net = study["culture"], study["network"]
        if (
            source["inputs"] != net["inputs"]
            or main["counts"]["graded"] != net["graded"]
            or main["ceiling"] != net["ceiling"]
            or main["entries"]["logistic"]["score"] != net["entries"]["logistic"]["score"]
            or any(
                source["settings"][key] != net["settings"][key]
                for key in ("seed", "folds", "repeats", "draws")
            )
        ):
            raise ValueError(f"{name} 主分析与网络研究不一致。")
        if name == "strack":
            metrics = net["metrics"]
            if (
                metrics["clones"] != net["graded"]
                or metrics["ranked"] + metrics["ties"] != net["graded"]
                or sum(metrics["positives"].values()) != metrics["ranked"]
            ):
                raise ValueError("STRACK 指标与评估克隆数不符。")
        else:
            samples = study["sampling"]["samples"]
            if [sample["sample_seed"] for sample in samples] != list(range(5)) or any(
                item not in sample["inputs"] for sample in samples for item in source["inputs"]
            ):
                raise ValueError(f"{name} 的五次抽样与主分析不一致。")
        reports[name] = study
    if reports["celltag"]["sampling"]["max_cells"] != reports["larry"]["sampling"]["max_cells"]:
        raise ValueError("两项实验的抽样预算不同。")
    original = reports["larry"]["network"]
    for study in reports.values():
        net = study["network"]
        if net["recipe"] != original["recipe"] or any(
            net["settings"][key] != original["settings"][key]
            for key in ("folds", "repeats", "draws")
        ):
            raise ValueError("网络训练方案或重抽设置不一致。")
    return reports


def _row(*cells: object) -> str:
    """表内只允许文字和数字，防止把数据文件里的内容解释成标记。"""
    return "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in cells) + "</tr>"


def _interval(value: Report) -> str:
    """用配对重抽所得区间，不对两份成绩的区间端点做减法。"""
    point, low, high = (value[k] * 100 for k in ("estimate", "low", "high"))
    return f"{point:.1f} [{low:.1f}, {high:.1f}]"


def _comparison(value: Report) -> str:
    """按登记的配对区间方向判断网络表现，跨零只说明分不出。"""
    if value["low"] > 0:
        return "高于逻辑回归"
    if value["high"] < 0:
        return "低于逻辑回归"
    return "与逻辑回归分不出高低"


def _plot(reports: dict[str, Report]) -> str:
    """在同一横轴逐行画评估克隆的上限、逻辑回归得分和各自的区间。"""
    parts = []
    for tick in range(0, 101, 20):
        x = 134 + 4 * tick
        parts.append(f'<path d="M{x} 0V175" stroke="#dadfe2"/>')
        parts.append(f'<text x="{x}" y="193" text-anchor="middle">{tick}</text>')
    for index, (key, label) in enumerate(_STUDIES.items()):
        answer = _main(reports[key])
        y = 29 + 58 * index
        parts.append(f'<text x="0" y="{y + 4}" font-weight="600">{label}</text>')
        for offset, color, value in (
            (-10, "#193655", answer["ceiling"]),
            (10, "#006f66", answer["entries"]["logistic"]["score"]),
        ):
            low, mid, high = (134 + 400 * value[k] for k in ("low", "estimate", "high"))
            h = y + offset
            parts.append(
                f'<g stroke="{color}" stroke-width="1.7" fill="{color}">'
                f'<path d="M{low} {h}H{high}M{low} {h - 4}v8M{high} {h - 4}v8"/>'
                f'<circle cx="{mid}" cy="{h}" r="3.4"/></g>'
                f'<text x="558" y="{h + 4}" fill="{color}">{value["estimate"] * 100:.1f}</text>'
            )
    return "".join(parts)


def _ranges(reports: dict[str, Report]) -> str:
    """相同细胞预算下按五次抽样给出范围，保留原始与校准两套结果。"""
    rows = []
    for method, label in (
        ("walk", "随机游走"),
        ("cellrank", "CellRank"),
        ("cospar", "CoSpar"),
        ("transport", "最优传输"),
    ):
        ranges = []
        for key in ("larry", "celltag"):
            samples = reports[key]["sampling"]["samples"]
            for variant in (method, method + "_fit"):
                scores = [s["entries"][variant]["score"]["estimate"] * 100 for s in samples]
                ranges.append(f"{min(scores):.1f} 至 {max(scores):.1f}")
        rows.append(_row(label, *ranges))
    return "".join(rows)


def _auc_interval(auc: Report | None) -> str:
    """排序指标和配对差均保留三位，不乘百。"""
    if auc is None:
        return "不可估"
    return f"{auc['estimate']:.3f} [{auc['low']:.3f}, {auc['high']:.3f}]"


def _peer_rows(metrics: Report) -> str:
    """补充指标沿用六类主问题的同次留出预测，排序缺值不补零。"""
    rows = []
    for key, label in _MODELS.items():
        item = metrics["entries"][key]
        rank = _auc_interval(item["macro_auc"])
        rows.append(_row(label, f"{item['brier']:.3f}", f"{item['tv']:.3f}", rank))
    return "".join(rows)


def render(reports: dict[str, Report]) -> str:
    """汇总各页数字与图表，用旁边的中文模板生成独立 HTML。"""
    main = [_main(r) for r in reports.values()]
    # 所有抽样逐次比较，避免分别选取最高分再作判断。
    comparisons = [
        s["entries"][method + "_fit"]["versus_baseline"]["estimate"]
        for dataset in ("larry", "celltag")
        for s in reports[dataset]["sampling"]["samples"]
        for method in ("cellrank", "cospar", "transport")
    ]
    nets = [r["network"] for r in reports.values()]
    setting = nets[0]["settings"]
    logistic = [q["entries"]["logistic"] for q in main]
    gaps = [entry["missed"] for entry in logistic]
    differences = [n["entries"]["network"]["versus_baseline"] for n in nets]
    metrics = nets[-1]["metrics"]
    fate = reports["larry"]["culture"]["fatescore"]
    (all_fates,) = (
        q["result"] for q in reports["strack"]["culture"]["questions"] if q["key"] == "fate_all"
    )
    # 主得分的参照是校准游走，排序的参照是原始游走。统一为校准减原始。
    raw = nets[-1]["entries"]["walk"]["versus_walk"]
    controls = []
    for key, label in _STUDIES.items():
        check = reports[key]["culture"]["sensitivity"]
        delta = (
            check["all_days_minus_day2"]
            if key == "larry"
            else check["early_only"]["logistic"]["all_days_minus_early"]
        )
        controls.append(f"{label} 为 {_interval(delta)}")
    template = Template(Path(__file__).with_suffix(".html").read_text(encoding="utf-8"))
    return template.substitute(
        plot=_plot(reports),
        abstract="、".join(f"{g['estimate'] * 100:.1f}" for g in gaps),
        positive=sum(e["score"]["low"] > 0 for e in logistic),
        clear=sum(g["low"] > 0 for g in gaps),
        first=_interval(differences[1]),
        second=_interval(differences[2]),
        validation=_comparison(differences[1]),
        extension=_comparison(differences[2]),
        cohort="".join(
            _row(
                label,
                len(q["classes"]),
                *(q["counts"][k] for k in ("training", "pairs", "graded")),
            )
            for label, q in zip(_STUDIES.values(), main, strict=True)
        ),
        folds=setting["folds"],
        repeats=setting["repeats"],
        draws=f"{setting['draws']:,}",
        seeds=len(nets[0]["recipe"]["seeds"]),
        inner=nets[0]["recipe"]["inner_folds"],
        scores=_row("起点上限", *(_interval(q["ceiling"]) for q in main))
        + "".join(
            _row(label, *(_interval(n["entries"][key]["score"]) for n in nets))
            for key, label in _MODELS.items()
        )
        + _row("上限减逻辑回归", *map(_interval, gaps)),
        delta="".join(
            _row(label, _interval(value), _comparison(value))
            for label, value in zip(_STUDIES.values(), differences, strict=True)
        ),
        controls="，".join(controls),
        budget=f"{reports['larry']['sampling']['max_cells']:,}",
        sampled=_ranges(reports),
        comparisons=len(comparisons),
        wins=sum(delta > 0 for delta in comparisons),
        eligible=fate["eligible"],
        overlap=fate["clones"],
        auc=f"{fate['auroc']:.3f}",
        metrics=_peer_rows(metrics),
        walk_score=_interval(
            {"estimate": -raw["estimate"], "low": -raw["high"], "high": -raw["low"]}
        ),
        walk_auc=_auc_interval(metrics["entries"]["walk_fit"]["versus_walk"]),
        secondary=all_fates["counts"]["graded"],
        secondary_ceiling=_interval(all_fates["ceiling"]),
        secondary_score=_interval(all_fates["entries"]["logistic"]["score"]),
        total=metrics["clones"],
        ties=metrics["ties"],
        ranked=metrics["ranked"],
        classes=len(metrics["auc_classes"]),
        positives="、".join(f"{escape(k)} {v}" for k, v in metrics["positives"].items()),
    )


def _print(html: Path) -> None:
    """使用一次性浏览器配置打印本地页面，避免页眉泄露文件路径。"""
    browser = (
        shutil.which("chromium")
        or shutil.which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    with TemporaryDirectory(dir=html.parent) as temp:
        pdf = Path(temp) / "paper.pdf"
        subprocess.run(
            [
                browser,
                "--headless",
                "--no-first-run",
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-sync",
                "--disable-gpu",
                f"--user-data-dir={temp}/profile",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}",
                html.as_uri(),
            ],
            check=True,
            timeout=60,
        )
        pdf.replace(html.with_suffix(".pdf"))


def main() -> None:
    """从源码根目录运行；默认只生成离线网页，可选择一并打印。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    content = render(load_reports(args.root))
    html = args.out.resolve() / "splitfate.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    html.write_text(content, encoding="utf-8")
    if args.pdf:
        _print(html)


if __name__ == "__main__":
    main()
