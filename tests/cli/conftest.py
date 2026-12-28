"""给命令行测试提供终端替身和可选题的研究配置。"""

from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.data.paths import QUICKSTART


@pytest.fixture
def render(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """单独核对传给终端的成绩和显示参数，排版由终端模块的测试检查。"""
    display = Mock(return_value="Scores")
    monkeypatch.setattr("splitfate.report.output.render_text", display)
    return display


@pytest.fixture
def study_path(tmp_path: Path) -> Path:
    """故意把三道题的研究命名为 bench.toml，覆盖预测、只算上限和比较条件三种题。"""
    for name in ["cells.csv.gz", "features.npz"]:
        (tmp_path / name).write_bytes((QUICKSTART / name).read_bytes())
    config = tmp_path / "bench.toml"
    config.write_text(
        "folds = 2\nrepeats = 1\n"
        + (QUICKSTART / "study.toml").read_text(encoding="utf-8")
        + """
[[questions]]
key = "limit"
name = "只算上限"
question = "起点能决定多少？"
shared = "同一个祖先"
fate_days = [6]
branch = "well"
drop = ["未分化"]

[[questions]]
key = "pair"
name = "比较两孔"
question = "两个孔的结局有多相似？"
shared = "同一个祖先"
fate_days = [6]
branch = "well"
repeat = "library"
drop = ["未分化"]
""",
        encoding="utf-8",
    )
    return config


@pytest.fixture(autouse=True)
def browser(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """对所有命令行测试拦下系统浏览器，允许单独核对调用次数和文件地址。"""
    launch = Mock(return_value=True)
    monkeypatch.setattr("webbrowser.open", launch)
    return launch
