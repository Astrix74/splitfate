"""为命令行测试写入小型试题并读取导出的 CSV。"""

import csv
from pathlib import Path

from tests.data.paths import HAND


def read_csv(path: Path) -> list[dict[str, str]]:
    """按照 CSV 表头读取试题或命令导出的文件，不依赖框架内部的克隆编号。"""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_tiny_bench(folder: Path, outcomes: str) -> Path:
    """复用手算题的描述，创建含三个克隆观测、两折五轮的临时试题。"""
    config = folder / "bench.toml"
    text = (HAND / "bench.toml").read_text(encoding="utf-8")
    config.write_text(text + '\nobservations = "x.csv"\nfolds = 2\nrepeats = 5\n', encoding="utf-8")
    (folder / "x.csv").write_text("clone,x\na,1\nb,2\nc,3\n", encoding="utf-8")
    (folder / "outcomes.csv").write_text(outcomes, encoding="utf-8")
    return config
