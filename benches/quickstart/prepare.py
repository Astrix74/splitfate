"""用同一份模拟谱系重建入门研究、通用试卷和一份只看早期表达的预测表。"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from splitfate import Array, load_study, make_bench, write_clone_study


def _write(path: Path, columns: dict[str, Array]) -> None:
    """按列序写出通用表，浮点特征保留能还原原值的全部有效位。"""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def prepare(folder: Path) -> None:
    """只拷贝研究用到的文件。参考答卷中没有两个成熟分支的克隆无需提交。"""
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        generated = Path(scratch)
        study = load_study(write_clone_study(generated, 0, groups=120))
        for name in ("study.toml", "cells.csv.gz", "features.npz"):
            copyfile(generated / name, folder / name)
        bench = make_bench(study, study.questions[0])
        _write(folder / "observations.csv", bench.observations)
        outcomes = {key: bench.outcomes[key] for key in ("group", "branch", "outcome")}
        _write(folder / "outcomes.csv", outcomes)
        branches = defaultdict(set)
        for group, branch in zip(outcomes["group"], outcomes["branch"], strict=True):
            branches[group].add(branch)
        with (
            (generated / "seen_only.csv").open(encoding="utf-8", newline="") as source,
            (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as target,
        ):
            reader = csv.reader(source)
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(next(reader))
            for group, *values in reader:
                if len(branches[group]) >= 2:
                    # 忽略不同平台求积产生的末位舍入差异，仍远小于概率和的读表容差。
                    writer.writerow([group, *(f"{float(p):.9f}" for p in values)])

    fields = {key: getattr(bench, key) for key in ("name", "question", "same_start", "shared")}
    fields.update(observations="observations.csv", outcomes="outcomes.csv", license="Apache-2.0")
    config = "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in fields.items()
    )
    (folder / "bench.toml").write_text(config, encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).parent)
