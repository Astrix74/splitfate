"""逐段核对双语模板，用公开汇总和单项反例验证论文的数字、图和离线输出。"""

import json
import re
import shutil
import sys
import tomllib
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from benches.larry.geo import CELL_SHA
from tools import paper

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path):
    """只复制公开汇总与论文模板，每个反例只改自己的副本。"""
    for name in ("larry", "celltag", "strack", "iep", "watermelon"):
        folder = Path("benches") / name / "results"
        shutil.copytree(ROOT / folder, tmp_path / folder)
    shutil.copytree(ROOT / "docs/paper", tmp_path / "docs/paper")
    return tmp_path


def change(root, name, key, value):
    """按字段路径替换一个值，也可删去整个文件。"""
    dataset, file = name.split("/")
    path = root / "benches" / dataset / "results" / (file + ".json")
    if not key:
        path.unlink()
        return
    obj = parent = json.loads(path.read_text())
    *parts, last = key.split(".")
    for part in parts:
        parent = parent[int(part) if part.isdigit() else part]
    parent[last] = value
    path.write_text(json.dumps(obj))


@pytest.mark.parametrize(
    "name,key,value,error",
    [
        ("iep/sister", "", None, "sister"),
        ("iep/scaling", "scores.shared.high", float("nan"), "high"),
        ("strack/network", "ceiling.low", float("inf"), "low"),
        ("larry/scaling", "n", 1, "克隆"),
        ("larry/contrastive", "n", 1, "克隆"),
        ("iep/sister", "n", 1, "克隆"),
        ("strack/culture", "questions.0.result.counts.training", 1, "克隆"),
        ("iep/scaling", "differences.B-A.estimate", 0, "B-A"),
        ("celltag/scaling", "differences.E-builtin.estimate", 0, "E-builtin"),
        ("larry/contrastive", "F_minus.A.estimate", 0, "F-A"),
        ("larry/contrastive", "F_minus.E.estimate", 0, "F-E"),
        ("strack/sister", "paired.n", 1, "双孔"),
        ("strack/network", "graded", 1, "双孔"),
        ("celltag/culture", "questions.0.result.counts.graded", 1, "双孔"),
        ("larry/sister", "paired.ceiling.estimate", 0, "上限"),
        ("strack/network", "ceiling.estimate", 0, "上限"),
        ("celltag/culture", "questions.0.result.ceiling.estimate", 0, "上限"),
        ("celltag/network", "ceiling.high", 0, "区间"),
        ("celltag/network", "inputs", [], "指纹"),
        ("larry/shared_scale", "inputs", [], "指纹"),
        ("larry/shared_scale", "inputs.0.sha256", "0" * 64, "指纹"),
        ("larry/shared_scale", "inputs.1.sha256", "0" * 64, "指纹"),
        ("strack/shared_scale", "inputs.0.sha256", CELL_SHA, "指纹"),
        ("larry/shared_scale_early", "inputs.1.sha256", "0" * 64, "指纹"),
        ("celltag/shared_scale_early", "questions.0.result.counts.graded", 1, "克隆"),
        (
            "strack/shared_scale_early",
            "questions.0.result.entries.logistic.score.estimate",
            0,
            "得分",
        ),
        ("larry/shared_scale_early", "settings.draws", 10000, "重抽"),
        ("celltag/network", "settings.draws", 10000, "重抽"),
        ("larry/sampling", "settings.draws", 10000, "重抽"),
        ("celltag/shared_scale", "questions.0.result.counts.graded", 1, "克隆"),
        ("strack/shared_scale", "questions.0.result.entries.logistic.score.estimate", 0, "得分"),
        ("watermelon/dose_shared", "n", 1, "克隆"),
        ("strack/scaling", "post_hoc", False, "post_hoc"),
        ("larry/dose_shared", "post_hoc", False, "post_hoc"),
        ("larry/contrastive", "development", False, "development"),
        ("celltag/sampling", "max_cells", 12, "预算"),
        ("larry/sampling", "samples.4.entries.logistic.score.estimate", 0, "逻辑回归"),
    ],
)
def test_invalid_summary(repo, name, key, value, error):
    """任一不一致都应给出数据和条目，不能留下半份论文。"""
    change(repo, name, key, value)
    out = repo / "out"
    with pytest.raises(ValueError, match=f"{name.split('/')[0]}.*{error}"):
        paper.generate(repo, out)
    assert not out.exists()


def test_templates():
    """逐标题、段落、图注及单元格比较占位符和手写数字，保留表格行列边界。"""

    def structure(lang):
        """逐个检查块内的文字，避免相邻表格单元的数字被拼接。"""
        source = (ROOT / f"docs/paper/{lang}.html").read_text()
        body = ET.fromstring(source[source.index("<body>") : source.index("</html>")])
        parts = [
            re.findall(r"\$[a-z_]+", source),
            re.findall(r"\d+", source.split("<title>")[1].split("</title>")[0]),
        ]
        for node in body.iter():
            text = (node.text or "") + " " + (node.tail or "")
            parts.append(
                (
                    node.tag,
                    node.attrib,
                    re.findall(r"\$[a-z_]+|\d+(?:[.,]\d+)*|[⁻⁰¹²³⁴⁵⁶⁷⁸⁹₀-₉]+", text),
                )
            )
        return parts

    assert structure("zh") == structure("en")


def test_format():
    """非零端点靠近零时多保留一位，点估计消除负零，区间内不换行。"""
    assert paper.display((-0.019, -0.022, 0.048)) == "0.0 [−0.02,\u00a00.05]"
    assert paper.display((-1.234, -1.77, 0.0)) == "−1.2 [−1.8,\u00a00.0]"


def test_values(repo):
    """核对跨数据汇总、图中使用的双孔值和正文尚未直接引用的比较。"""
    values = paper.load_reports(repo)
    assert (values["peer_count"], values["peer_wins"], values["max_e_b"]) == ("30", "0", "1.5")
    assert values["larry_n"] == "1,407"
    assert values["larry_pair_b"] == "39.3"
    assert values["larry_f_a"] == "2.7 [1.8,\u00a03.6]"
    assert values["iep_e_only"] == "0.8 [−0.4,\u00a02.1]"
    change(repo, "larry/dose", "scores.one.estimate", 20)
    change(
        repo, "celltag/sampling", "samples.0.entries.cospar_fit.versus_baseline.estimate", 0.0001
    )
    values = paper.load_reports(repo)
    assert values["larry_one"] == "20.0"
    assert (values["peer_count"], values["peer_wins"]) == ("30", "1")


def test_manuscript(repo):
    """核对两版初稿的署名、单位、图、文献和离线限制。"""
    out = repo / "out"
    paper.generate(repo, out)
    assert sorted(p.name for p in out.iterdir()) == ["splitfate-en.html", "splitfate-zh.html"]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    author = project["authors"][0]["name"]
    figures = []
    for page in out.iterdir():
        html = page.read_text()
        assert f'<p class="author">{author}</p>' in html
        draft = "未发表初稿" if page.stem.endswith("-zh") else "Unpublished draft"
        assert f'content: "{draft}"' in html
        assert not re.search(r"\[−?\d+\.\d+, ", html)
        html = html.replace("\u00a0", " ")
        assert "$" not in html and str(repo) not in html and "file:" not in html
        assert not re.search(r"<(script|link|img|iframe)|\bsrc=|url\(|@import", html, re.IGNORECASE)
        references = (repo / "docs/paper/references.html").read_text()
        assert references in html
        assert not re.search(r"https?:|href=|/Users/|/home/", html.replace(references, ""))
        # LARRY 网络分差 0.0130813 乘百，姐妹网络 E 得分 43.1310 已是分。
        for value in (
            "1.3 [0.4, 2.2]",
            "<td>43.1</td>",
            "68.0 [62.5, 73.1]",
            "0.0 [−1.2, 1.2]",
            "0.6 [−0.02, 1.2]",
            "11.5 [8.3, 15.4]",
            "2.1 [1.5, 2.7]",
            "0.3 [−0.2, 0.7]",
            "1.3 [0.7, 1.9]",
            "3.8 [3.2, 4.4]",
            "3,360",
            "82.7%",
        ):
            assert value in html
        unit = "按百分比计" if page.stem.endswith("-zh") else "As a percentage"
        assert unit in html and "11.5 [8.3, 15.4]%" not in html
        main, ceiling = re.findall(r"<svg.*?</svg>", html, re.DOTALL)
        assert main.count("<circle") == 12 and ceiling.count("<circle") == 6
        assert main.count('fill="white"') == 3
        assert main.index("E − A") < main.index("E − B") < main.index("E − C")
        figures.append((main, ceiling))
    assert figures[0] == figures[1]
    change(repo, "larry/sister", "paired.ceiling.low", 61.123)
    paper.generate(repo, out)
    for page in out.iterdir():
        html = page.read_text().replace("\u00a0", " ")
        assert "68.0 [61.1, 73.1]" in html and "68.0 [62.5, 73.1]" not in html


def test_unknown(repo):
    """第二种语言的未知占位符也应阻止两份文件生成。"""
    path = repo / "docs/paper/en.html"
    path.write_text(path.read_text().replace("$larry_a", "$undefined"))
    with pytest.raises(ValueError, match="undefined"):
        paper.generate(repo, repo / "out")
    assert not (repo / "out").exists()


@pytest.mark.parametrize(
    "content,status",
    [(b"%PDF-1.4\n%%EOF\n", 2), (None, 2), (b"%PDF-1.4\n", 0), (b"invalid\n%%EOF", 0)],
)
def test_print(tmp_path, monkeypatch, content, status):
    """模拟浏览器写完才退出超时、未写文件和首尾残缺，失败时保留旧稿并显示日志。"""
    browser = tmp_path / "chromium"
    browser.write_text(
        f"""#!{sys.executable}
import sys
from pathlib import Path

pdf = next(arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--print-to-pdf="))
content = {content!r}
if content is not None:
    Path(pdf).write_bytes(content)
print("print log")
print("exit log", file=sys.stderr)
sys.exit({status})
"""
    )
    browser.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    html = tmp_path / "paper.html"
    html.write_text("<p>test</p>")
    pdf = html.with_suffix(".pdf")
    pdf.write_bytes(b"old")
    if content == b"%PDF-1.4\n%%EOF\n":
        paper._print(html)
        assert pdf.read_bytes() == content
    else:
        with pytest.raises(RuntimeError) as error:
            paper._print(html)
        assert "print log" in str(error.value) and "exit log" in str(error.value)
        assert pdf.read_bytes() == b"old"
