"""用小型本地进程核对研究锁定副本、失败留存与复算前的完整性检查。"""

import json
from pathlib import Path

import pytest

from tools.record_run import record, verify


def _trial(tmp_path: Path, script: str) -> Path:
    """为每个反例创建独立输入和固定种子的本地方案。"""
    protocol = tmp_path / "protocol.md"
    protocol.write_text("seed 0")
    data = tmp_path / "raw.csv"
    data.write_text("small")
    root = tmp_path / "runs"
    record(root, "trial", protocol, [data], ["@python", "-c", script, "@out"])
    return root / "trial"


def test_sealed_run(tmp_path: Path) -> None:
    """已登记数据仅存指纹，锁定的源码可独立导入且协议只读。"""
    run = _trial(
        tmp_path,
        "import sys,splitfate,pathlib; pathlib.Path(sys.argv[1],'path').write_text(splitfate.__file__)",
    )
    verify(run)
    assert str(run / "snapshot" / "src") in (run / "outputs/path").read_text()
    assert (run / "protocol.md").stat().st_mode & 0o222 == 0
    assert not list((run / "snapshot").rglob("raw.csv"))
    assert (run / "snapshot/uv.lock").exists()
    with pytest.raises(FileExistsError):
        record(run.parent, "trial", run / "protocol.md", [], ["@python", "-V"])


def test_failed_run(tmp_path: Path) -> None:
    """失败时保留退出状态和日志，不把中间输出当结果。"""
    run = _trial(tmp_path, "print('failed'); raise SystemExit(3)")
    assert json.loads((run / "status.json").read_text())["exit"] == 3
    assert "failed" in (run / "run.log").read_text()
    with pytest.raises(ValueError, match="未完成"):
        verify(run)


@pytest.mark.parametrize("filename", ["outputs/result", "outputs/extra", "../..//raw.csv"])
def test_changed_product(tmp_path: Path, filename: str) -> None:
    """调换输入、截断结果或混入其他结果都不能通过复用核验。"""
    run = _trial(tmp_path, "import sys,pathlib; pathlib.Path(sys.argv[1],'result').write_text('a')")
    verify(run)
    (run / filename).write_text("changed")
    with pytest.raises(ValueError, match="指纹"):
        verify(run)


def test_review_snapshot(tmp_path: Path) -> None:
    """在隔离副本里也必须能验证固定计数缺额，不能依赖原项目的清单。"""
    run = _trial(tmp_path, "import sys,pathlib; pathlib.Path(sys.argv[1],'x').write_text('ok')")
    audit = run / "snapshot/benches/watermelon/review.json"
    assert audit.is_file()
    assert json.loads(audit.read_text())["status"] == "review"
    verify(run)


def test_iep_snapshot(tmp_path: Path) -> None:
    """源码副本应自带 iEP 的授权数据清单，实际输入另外登记。"""
    run = _trial(tmp_path, "import sys,pathlib; pathlib.Path(sys.argv[1],'x').write_text('ok')")
    assert (run / "snapshot/benches/iep/sources.json").is_file()
    verify(run)
