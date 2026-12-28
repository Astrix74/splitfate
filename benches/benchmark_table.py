"""从两份培养主问题的抽样成绩单生成双语首页总表。运行 python benches/benchmark_table.py 更新。"""

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
START = "<!-- splitfate:mouse-scores -->"
END = "<!-- /splitfate:mouse-scores -->"
_METHODS = (
    ("logistic", "逻辑回归", "Logistic regression"),
    ("forest", "随机森林", "Random forest"),
    ("walk", "随机游走", "Random walk"),
    ("cellrank", "CellRank", "CellRank"),
    ("cospar", "CoSpar", "CoSpar"),
    ("transport", "最优传输", "Optimal transport"),
)


def _scores(bench: str) -> dict[str, str]:
    """同一列的上限和所有答卷取自同一次判卷。只在显示时把比例转为分数，保留一位小数。"""
    path = _ROOT / "benches" / bench / "results/methods.json"
    (question,) = json.loads(path.read_bytes())["questions"]
    if question["key"] != "fate":
        raise ValueError(f"{path} 不是培养主问题的成绩单。")
    result = question["result"]
    intervals = {"ceiling": result["ceiling"]}
    intervals.update({key: row["score"] for key, row in result["entries"].items()})
    return {
        key: f"{100 * v['estimate']:.1f} [{100 * v['low']:.1f}, {100 * v['high']:.1f}]"
        for key, v in intervals.items()
    }


def table(english: bool) -> str:
    """两种语言沿用相同的列和答卷顺序，漏掉任何一份原始或校准答卷都会停止。"""
    left, right = _scores("larry"), _scores("celltag")
    rows = {"ceiling": "Starting-state ceiling" if english else "起点上限"}
    for key, zh, en in _METHODS:
        name = en if english else zh
        if key in {"logistic", "forest"}:
            rows[key] = name
        else:
            rows[key] = f"{name}, direct" if english else f"{name}，直接使用"
            rows[key + "_fit"] = f"{name}, calibrated" if english else f"{name}，校准后"
    if left.keys() != rows.keys() or right.keys() != rows.keys():
        raise ValueError("两份成绩单的答卷与首页总表不一致。")
    label = "Score [95% interval]" if english else "得分 [95% 区间]"
    lines = [
        f"| {label} | [LARRY](benches/larry/results/methods.json) | [CellTag-multi](benches/celltag/results/methods.json) |",
        "|:---|---:|---:|",
        *(f"| {name} | {left[key]} | {right[key]} |" for key, name in rows.items()),
    ]
    return "\n".join(lines)


def main() -> None:
    """仅替换首页标记之间的表格。缺少标记或标记重复时停止，保留原文。"""
    for name in ("README.md", "README.en.md"):
        path = _ROOT / name
        before, rest = path.read_text(encoding="utf-8").split(START)
        _, after = rest.split(END)
        rendered = table(english=name == "README.en.md")
        path.write_text(f"{before}{START}\n\n{rendered}\n\n{END}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()
