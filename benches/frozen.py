"""锁定同一批培养克隆，复算历史表、单支训练估计和分孔单位对照。"""

import argparse
import csv
import json
import tomllib
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from benches.cohort import Cohort, aligned, cohort, describe
from benches.contrasts import fixed_holdout, heldout, pooling
from benches.downloads import fingerprint
from benches.metrics import prediction_metrics
from benches.reliability import audit
from splitfate import Study, load_study, run_study, save


def historical(c: Cohort, path: Path) -> dict[str, np.ndarray]:
    """拒绝漏答、多答、重复和不一致的孔比例，再按实际评估名单对齐。"""
    probabilities = c.proportions()
    seen = set()
    positions = {s: i for i, s in enumerate(c.ids)}
    result = {}
    with path.open(encoding="utf-8", newline="") as file:
        for item in csv.DictReader(file):
            name = item["clone"]
            if name not in positions or name in seen:
                raise ValueError("留出表有未知或重复克隆。")
            i = positions[name]
            obs = json.loads(item["branches"])
            if set(obs) != set(c.branches) or not np.allclose(
                np.array([obs[b] for b in c.branches]), probabilities[i], atol=1e-12, rtol=0
            ):
                raise ValueError("留出表与独立提取的分支结局不符。")
            answers = json.loads(item["forecasts"])
            if (seen and set(answers) != set(result)) or not answers:
                raise ValueError("方法名单不一致或缺答。")
            for k, v in answers.items():
                if np.shape(v) != (len(c.classes),):
                    raise ValueError("答卷类别数错误。")
                if k not in result:
                    result[k] = np.empty((len(positions), len(c.classes)))
                result[k][i] = v
            seen.add(name)
    if len(seen) != len(positions):
        raise ValueError("预测表不完整。")
    return result


def study_pair(name: str, folder: Path) -> tuple[Study, Cohort, Cohort]:
    """以原始配置、汇总和输入指纹为准，只允许经核对的镜像省去拟时序列。"""
    src = Path(__file__).parent / name
    config = folder / "study.toml"
    prior = json.loads((src / "results/culture.json").read_text())
    expected = tomllib.loads((src / "culture/study.toml").read_text())
    actual = tomllib.loads(config.read_text())
    geo = name == "larry" and len(actual["questions"]) == 4
    if geo:
        expected["questions"] = expected["questions"][:4]
    if expected != actual:
        raise ValueError("配置与历史主问题不符。")
    sens = prior["sensitivity"]
    early = sens.get("early_only", sens)["input"]
    for ref in [*prior["inputs"], early]:
        sha = ref["sha256"]
        if geo and ref["name"] == "cells.csv.gz":
            from benches.larry.geo import CELL_SHA

            sha = CELL_SHA
        if fingerprint(folder / "data" / ref["name"]) != sha:
            raise ValueError(f"{ref['name']} 的指纹与协议不符。")
    study = load_study(config)
    ref = prior["questions"][0]["result"]
    classes = tuple(ref["classes"])
    primary = cohort(study, classes)
    strict = cohort(aligned(study, folder / "data" / early["name"]), classes)
    if (
        not np.array_equal(primary.ids, strict.ids)
        or not np.array_equal(primary.counts, strict.counts)
        or len(primary.ids) != ref["counts"]["training"]
        or sum(primary.paired) != ref["counts"]["graded"]
        or primary.flow["all_pairs"] != ref["counts"]["pairs"]
    ):
        raise ValueError("入选群体与登记不符。")
    return study, primary, strict


def planning(c: Cohort, comparisons: int = 3) -> dict[str, Any]:
    """按预设的克隆配对差标准差规划 80% 检出量，单位为归一化得分。"""
    normal = NormalDist()
    factor = normal.inv_cdf(1 - 0.025 / comparisons) + normal.inv_cdf(0.8)
    return {
        **describe(c),
        "mde80": {str(sd): factor * sd / np.sqrt(c.paired.sum()) for sd in (0.15, 0.30)},
    }


def verify_history(stats: dict, ref: dict, tol: float) -> dict[str, float]:
    """与独立保存的汇总比较全部可对齐的主效应和重抽端点。"""
    errors = {}
    for name, block in [("R", stats["R"]), *[(k, v["score"]) for k, v in stats["models"].items()]]:
        target = ref["ceiling"] if name == "R" else ref["entries"][name]["score"]
        for key in ("estimate", "low", "high", "se"):
            error = abs(block[key] - target[key])
            errors[name + "." + key] = error
            if error > (tol if key == "estimate" else max(tol, 1e-8)):
                raise ValueError(f"历史汇总 {name}.{key} 偏差 {error}，须另行核查。")
    if set(ref["entries"]) != set(stats["models"]):
        raise ValueError("历史方法清单未完全覆盖。")
    return errors


def history(study: Study, c: Cohort, out: Path, answers: Path | None) -> dict[str, Any]:
    """固定表优先，首次重建也要保留所有内置答卷，禁止重做一次性旧验证。"""
    if answers is None:
        result = run_study(study, questions=["fate"], learning_curve=False)
        save(result, out / "private")
        path = out / "private"
    else:
        path = answers
    forecasts = historical(c, path / "clones-fate.csv")
    stats = audit(c.proportions(), forecasts, 0)
    stats["metrics"] = prediction_metrics(c.classes, c.targets, forecasts, 0)
    ref = json.loads((path / "study.json").read_text())["questions"][0]["result"]
    stats["precision"] = verify_history(stats, ref, 1e-10)
    return stats


def main() -> None:
    """各步骤独立记录，资格检查不拟合，带明细的本地运行只公开汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["larry", "celltag", "strack"])
    parser.add_argument("step", choices=["counts", "history", "heldout"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--answers", type=Path)
    args = parser.parse_args()
    study, original, early = study_pair(args.name, args.folder)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = {"name": args.name, "step": args.step, "flow": planning(early)}
    pair = original.take(original.paired)
    if args.step == "history":
        if args.name == "strack" and args.answers is None:
            raise ValueError("已有原始留出表，不得重新训练。")
        data["history"] = history(study, pair, out, args.answers)
        if args.answers is None:
            path = Path(__file__).parent / args.name / "results/culture.json"
            ref = json.loads(path.read_text())["questions"][0]["result"]
            data["original_difference"] = verify_history(data["history"], ref, 1e-6)
    if args.step == "heldout" and min(early.paired.sum(), (~early.paired).sum()) >= 50:
        private = out / "private"
        private.mkdir()
        for tag, c in (("strict", early), ("mixed", original)):
            forecasts = fixed_holdout(c)
            test = c.take(c.paired)
            np.savez_compressed(private / (tag + ".npz"), clone=test.ids, **forecasts)
            if tag == "strict":
                result = heldout(test, forecasts)
                data["pooling"] = pooling(test, forecasts["logistic"], 0, 3)
            else:
                result = audit(test.proportions(), forecasts, 0)
            result["metrics"] = prediction_metrics(test.classes, test.targets, forecasts, 0)
            data[tag] = result
    with (out / (args.step + ".json")).open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
