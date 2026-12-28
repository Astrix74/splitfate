"""从同一份结果核对两端的提醒归属、时刻范围和投影时的分页。"""

import json
import shutil
import subprocess
from dataclasses import replace
from html import escape, unescape
from pathlib import Path
from typing import get_args

import pytest

from splitfate import overview, report, terminal, wording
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
    result = single_result()
    p = result.timepoints[0]
    p = replace(
        p,
        entries=p.entries if scored else {},
        warnings=("branch_order_suspect", "coordinate_leakage", "walk_unavailable", "poor_mixing"),
    )
    result = replace(result, timepoints=(p,))
    zh = lang == "zh"
    html = report.render(result, lang)
    plain = terminal.render(result, lang, 140, False)
    ceiling = _section(html, "ceiling")
    branch, coordinates, walk, mixing = (wording.warning(c, zh) for c in p.warnings)
    assert branch in ceiling
    block = _section(html, "scores") if scored else ceiling
    assert coordinates in block and walk in block and mixing in block
    assert html.count(coordinates) == plain.count(coordinates[:20]) == 1
    if scored:
        assert branch not in block and coordinates not in ceiling
        assert block.index('class="entry"') < block.index(coordinates)
        assert plain.index(branch[:15]) < plain.index("forest") < plain.index(coordinates[:15])
        assert plain.index(walk[:15]) < plain.index("├ ┤" if zh else "├ and ┤")
        assert (
            plain.index("forest")
            < plain.index(mixing[:15])
            < plain.index("├ ┤" if zh else "├ and ┤")
        )
        assert mixing not in ceiling
    else:
        assert plain.index(coordinates[:15]) < plain.index(
            "没有提交答卷" if zh else "No predictions"
        )


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_time_and_overview_notices(lang: Language) -> None:
    """中间时刻缺少的提醒不能合并成连续范围，总览也要标出仅在后期出现提醒的题。"""
    study = study_result()
    q, other = study.questions
    assert q.result
    p = q.result.timepoints[0]
    moments = tuple(
        replace(p, time=i, warnings=("few_groups",) if i in (1, 3) else ()) for i in range(4)
    )
    study = replace(
        study, questions=(replace(q, result=replace(q.result, timepoints=moments)), other)
    )
    zh = lang == "zh"
    html = report.render(study, lang)
    nav = _section(html, "overview").split("<nav>")[1]
    trend = _section(html, "trend")
    message = wording.warning("few_groups", zh)
    assert nav.count("! 提醒" if zh else "! Note") == 1 and message in nav
    assert trend.count(message) == 1
    plain = overview.render(study, lang, 140, False)
    scope = "时刻 1, 3" if zh else "Time 1, 3"
    assert scope in trend and scope in plain
    assert ("[提醒] 成熟类型" if zh else "[Note] 成熟类型") in plain


@pytest.mark.parametrize("multiple", [False, True])
def test_presenter_paginates_notices(tmp_path: Path, multiple: bool) -> None:
    """用本机 Chrome 在窄屏逐屏翻到底，核对提醒原文、图表和页脚不重叠。"""
    chrome = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    if not Path(chrome).is_file():
        pytest.skip("本机没有 Chrome 或 Chromium")
    result = single_result()
    point = replace(result.timepoints[0], warnings=get_args(WarningCode.__value__))
    times = (
        (replace(point, time=0, warnings=()), replace(point, time=1.5)) if multiple else (point,)
    )
    html = report.render(replace(result, timepoints=times), "en")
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
  document.body.textContent = JSON.stringify(pages);
};
</script>""",
        encoding="utf-8",
    )
    dom = subprocess.run(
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
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    pages = json.loads(unescape(dom.split("<body>")[1].split("</body>")[0]))
    assert pages[-1][0] == "limits"
    target = "trend" if multiple else "ceiling"
    assert sum(kind == target for kind, *_ in pages) > 1
    for kind, messages, fits, zoom in pages:
        if kind == target or kind == "scores":
            assert fits and zoom >= 0.98 and messages
        if kind == "scores":
            assert wording.warning("coordinate_leakage", False) in messages
            assert wording.warning("poor_mixing", False) in messages
    if multiple:
        assert all(m.startswith("Time 1.5  ") for _, messages, *_ in pages for m in messages)
    assert {m.removeprefix("Time 1.5  ") for _, messages, *_ in pages for m in messages} == {
        wording.warning(c, False) for c in point.warnings
    }
