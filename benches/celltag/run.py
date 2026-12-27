"""先体检，再判 CellTag-multi 的两道题。仓库只保留汇总，逐组结果随临时目录清除。"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    # 在载入 NumPy 前固定矩阵运算线程数，避免并行求和改变末位。
    for variable in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[variable] = "1"

from splitfate import load_study, run_study, save, show


def progress(index: int, total: int, name: str) -> None:
    """体检通过后，在每道题开始时显示进度。"""
    print(f"正在计算第 {index}/{total} 题，{name}", flush=True)


def run(folder: Path, destination: Path) -> None:
    """通过公开接口生成成绩单。体检停止时展示原因并保留上次的结果文件。"""
    result = run_study(load_study(folder / "culture/study.toml"), progress=progress)
    if not result.questions:
        show(result)
        raise SystemExit(3)
    with TemporaryDirectory() as tmp:
        save(result, tmp)
        summary = (Path(tmp) / "study.json").read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(summary)
    print(f"已保存 results/{destination.name}", flush=True)


def main() -> None:
    """从工作目录中的谱系表和特征复算仓库内的汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="制表时指定的工作目录")
    args = parser.parse_args()
    try:
        run(args.data, Path(__file__).parent / "results/culture.json")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
