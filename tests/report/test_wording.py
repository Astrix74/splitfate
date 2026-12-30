"""从同一份结果核对两端的提醒归属和投影时的分页。"""

import json
import shutil
import subprocess
from dataclasses import replace
from html import escape, unescape
from pathlib import Path
from threading import Timer
from typing import get_args

import pytest

from splitfate.report import wording
from splitfate.report.text import overview, terminal
from splitfate.report.web import html as report
from splitfate.scoring.rules import RULES
from splitfate.types import Language, WarningCode
from tests.data.samples import single_result, study_result


def _section(html: str, slide: str) -> str:
    """只读投影会取走的章节，防止提醒虽在网页上却进不了演示。"""
    return html.split(f'<section data-slide="{slide}">', 1)[1].split("</section>", 1)[0]


def test_warning_targets() -> None:
    """每条提醒都要同时声明归属和两种语言的原文，新增代码不能无声地漏掉。"""
    assert set(wording._WARNINGS) == set(get_args(WarningCode.__value__))
    for target, zh, en in wording._WARNINGS.values():
        assert target in {"ceiling", "scores"} and zh and en


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("scored", [True, False])
def test_warning_positions(lang: Language, scored: bool) -> None:
    """得分提醒跟随横条，上限提醒跟随上限。没有答卷时两类都要紧跟上限。"""
    p = single_result()
    result = replace(
        p,
        entries=p.entries if scored else {},
        warnings=("branch_order_suspect", "coordinate_leakage", "walk_unavailable"),
    )
    zh = lang == "zh"
    html = report.render(RULES, result, lang)
    plain = terminal.render(RULES, result, lang, 140, False)
    ceiling = _section(html, "ceiling")
    branch, coordinates, walk = (wording.warning(c, zh) for c in result.warnings)
    assert branch in ceiling
    block = _section(html, "scores") if scored else ceiling
    assert coordinates in block and walk in block
    assert html.count(coordinates) == plain.count(coordinates[:20]) == 1
    if scored:
        assert branch not in block and coordinates not in ceiling
        assert block.index('class="entry"') < block.index(coordinates)
        assert plain.index(branch[:15]) < plain.index("forest") < plain.index(coordinates[:15])
        assert plain.index(walk[:15]) < plain.index("├ ┤" if zh else "├ and ┤")
    else:
        assert plain.index(coordinates[:15]) < plain.index(
            "没有提交答卷" if zh else "No predictions"
        )


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_overview_notices(lang: Language) -> None:
    """总览标出有提醒的题，并说明原因。"""
    study = study_result()
    q, other = study.questions
    assert q.result
    p = q.result
    study = replace(
        study, questions=(replace(q, result=replace(p, warnings=("few_clones",))), other)
    )
    zh = lang == "zh"
    html = report.render(RULES, study, lang)
    nav = _section(html, "overview").split("<nav>")[1]
    message = wording.warning("few_clones", zh)
    assert nav.count("! 提醒" if zh else "! Note") == 1 and message in nav
    plain = overview.render(RULES, study, lang, 140, False)
    assert ("[提醒] 成熟类型" if zh else "[Note] 成熟类型") in plain


def test_presenter_paginates_notices(tmp_path: Path) -> None:
    """用本机 Chrome 在窄屏逐屏翻到底，核对提醒原文、图表和页脚不重叠。"""
    chrome = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    if not Path(chrome).is_file():
        pytest.skip("本机没有 Chrome 或 Chromium")
    result = single_result()
    point = replace(result, warnings=get_args(WarningCode.__value__))
    html = report.render(RULES, point, "en")
    # 外层页面仅负责点按真实控件和读取几何位置，不改变内层报告的脚本与内容安全策略。
    harness = tmp_path / "slides.html"
    harness.write_text(
        f'<iframe width="390" height="844" srcdoc="{escape(html)}"></iframe>'
        + """
<script>
window.onload = () => {
  const doc = document.querySelector("iframe").contentDocument;
  const pages = [];
  doc.getElementById("present").click();
  for (let i = 0; i < 80; ++i) {
    const s = doc.querySelector("#stage section");
    doc.getAnimations().forEach(a => a.finish());
    const messages = [...s.querySelectorAll("p.warn")];
    const bottom = doc.querySelector("footer").getBoundingClientRect().top;
    pages.push([s.dataset.slide, messages.map(p => p.textContent),
      messages.every(p => p.getBoundingClientRect().bottom <= bottom),
      Number(s.style.zoom || 1)]);
    const next = doc.getElementById("next");
    if (next.disabled) break;
    next.click();
  }
  // 浏览器不发合成点击时，横滑回上一页，下一次独立点击仍须能回到末页。
  const stage = doc.getElementById("stage");
  const gesture = (type, key, x) => {
    const event = new Event(type, {cancelable: true});
    Object.defineProperty(event, key, {value: [{clientX: x, clientY: 100}]});
    return stage.dispatchEvent(event);
  };
  gesture("touchstart", "touches", 70);
  const defaultAllowed = gesture("touchend", "changedTouches", 300);
  const returned = !doc.getElementById("next").disabled;
  stage.dispatchEvent(new MouseEvent("click", {clientX: 350, bubbles: true}));
  const last = doc.getElementById("next").disabled;
  document.body.textContent = JSON.stringify({pages, returned, last, defaultAllowed});
};
</script>""",
        encoding="utf-8",
    )
    with subprocess.Popen(
        [
            chrome,
            "--headless",
            "--no-first-run",
            "--disable-gpu",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            harness.as_uri(),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        # 读到完整页面就结束。Chrome 退出时可能卡住，与网页是否正确无关。
        limit = Timer(30, process.kill)
        limit.start()
        assert process.stdout is not None
        lines = []
        for line in process.stdout:
            lines.append(line)
            if "</html>" in line:
                break
        limit.cancel()
        process.kill()
    dom = "".join(lines)
    assert "<body>" in dom, "Chrome 未返回完整测试页，请检查本机浏览器权限。"
    output = json.loads(unescape(dom.split("<body>")[1].split("</body>")[0]))
    assert output["returned"] and output["last"] and not output["defaultAllowed"]
    pages = output["pages"]
    assert pages[-1][0] == "limits"
    target = "ceiling"
    assert sum(kind == target for kind, *_ in pages) > 1
    for kind, messages, fits, zoom in pages:
        if kind == target or kind == "scores":
            assert fits and zoom >= 0.98 and messages
        if kind == "scores":
            assert wording.warning("coordinate_leakage", False) in messages
    assert {m for _, messages, *_ in pages for m in messages} == {
        wording.warning(c, False) for c in point.warnings
    }
