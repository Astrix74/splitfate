"""给终端和网页提供体检项目、检查结果和处理建议的双语说明。"""

from collections.abc import Mapping

CHECK_NAMES = {
    "similarity": ("姐妹细胞更相像", "Sister similarity"),
    "libraries": ("个别文库", "Individual libraries"),
    "collisions": ("条码撞车", "Barcode collisions"),
}
CHECK_STATES = {
    "pass": ("通过", "Pass"),
    "warn": ("提醒", "Warning"),
    "stop": ("停止", "Stop"),
    "skip": ("未检查", "Skipped"),
}
SIMILARITY = (
    "同一克隆的姐妹与随机配对相比，若亲缘没有影响，姐妹更像的概率是 50%。",
    "Chance that sisters are more alike than a random pair (50% if unrelated).",
)


def check_detail(
    code: str, status: str, values: Mapping[str, float], names: tuple[str, ...], zh: bool
) -> str:
    """按体检提供的证据解释结果。未检查时列出缺失条件，避免把缺失当作零。"""
    if code == "similarity":
        pairs = values.get("pairs")
        if status == "skip":
            if pairs is not None and pairs < 100:
                return (
                    f"只有 {pairs:,g} 对姐妹，少于 100 对"
                    if zh
                    else f"{pairs:,g} sister pairs, fewer than 100"
                )
            if "same_type" in values:
                fraction = f"{values['same_type']:.1%}"
                return (
                    f"随机配对已有 {fraction} 同类型"
                    if zh
                    else f"{fraction} of random pairs share a type"
                )
            return "可比的姐妹对不足" if zh else "Too few comparable pairs"
        items = []
        if "probability" in values:
            items.append(f"{values['probability']:.1%}")
        if pairs is not None:
            items.append(f"{pairs:,g} 对姐妹" if zh else f"{pairs:,g} sister pairs")
        if status == "stop" and "p" in values:
            p = f"{values['p']:.2%}"
            items.append(
                f"打乱后追平或超过原值的机会 {p}"
                if zh
                else f"Chance of matching or beating this after shuffling {p}"
            )
        return ("，" if zh else ", ").join(items)
    if code == "libraries":
        if status == "skip":
            return (
                "没有可检查的文库，需至少 40 对姐妹"
                if zh
                else "No eligible library with at least 40 sister pairs"
            )
        if names:
            return ("姐妹更相像的概率低于 55%  " if zh else "Below 55%  ") + ", ".join(names)
        if "checked" in values:
            count = f"{values['checked']:,g}"
            return f"已查 {count} 个文库" if zh else f"Libraries checked  {count}"
        return ""
    if "phi" in values:
        if values["phi"] > 1:
            return (
                "估计超过 100%，同名克隆大多来自不同祖先"
                if zh
                else "The estimate exceeds 100%. Most clones with matching names come from different ancestors."
            )
        phi = f"{values['phi']:.1%}"
        return f"不同祖先的假姐妹约占 {phi}" if zh else f"Estimated false sister pairs  {phi}"
    if "rate" in values:
        return "分支之间没有同名克隆" if zh else "No matching clone names across branches"
    return "没有两个独立批次可比" if zh else "No two independent batches to compare"


def stop_advice(code: str, zh: bool) -> str:
    """分别说明相似性和撞车异常的可能原因，以及回到原表核对的办法。"""
    if code == "similarity":
        return (
            "姐妹细胞没有明显更相像。克隆编号可能与细胞错行，请按细胞编号逐一核对原始条码和谱系表。"
            if zh
            else "Sisters were not clearly more alike. Clone labels may be out of alignment. Match the original barcodes to the lineage table by cell ID."
        )
    return (
        "假姐妹过多会压低上限。不同祖先可能共用条码，也可能串样或填错了 batch。请核对原始条码，确认各批次确实独立加了条码。"
        if zh
        else "False pairs can lower the ceiling. Ancestors may share barcodes, samples may be mixed, or batch may be wrong. Check the original barcodes and confirm batches were barcoded independently."
    )
