"""定位手算题和随仓库分发的快速入门研究，供各包测试从任意目录读取。"""

from pathlib import Path

HAND = Path(__file__).parent / "hand"
QUICKSTART = Path(__file__).parents[2] / "benches" / "quickstart"
