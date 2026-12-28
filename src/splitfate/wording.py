"""统一结论与补充说明的判零尺度和双语原文，不包含标记或布局。"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

# 仅判词和说明忽略零附近的舍入误差，结果文件保留原始数值。
ZERO_TOLERANCE = 1e-9

# 判卷时已经按优先级选好结论。这里仅把同一结论写给两种语言的读者。
_CONCLUSIONS: dict[str, tuple[str, str]] = {
    "above_ceiling": (
        "得分超过了起点上限。请检查观测是否取自分开之后、模型是否见过答案，以及各分支的条件是否相同。",
        (
            "The score exceeds the estimated ceiling. Check whether observations were made after "
            "the split, whether the model saw the answers and whether the branches had the same conditions."
        ),
    ),
    "no_evidence": (
        "没有证据表明起点能决定结局，也可能是样本太少。",
        (
            "There is no clear evidence that the starting conditions predict the outcome. "
            "The sample may simply be too small."
        ),
    ),
    "room_to_improve": (
        "起点里还有信息没有预测到。可能是模型没学会、训练数据太少，也可能是观测根本没有记录这些信息。",
        (
            "The model missed some information about the start. It may need a different approach "
            "or more training data, or the observations may lack that information entirely."
        ),
    ),
    "near_ceiling": (
        "得分已经接近起点上限，或者现有样本不足以看出差别。",
        "The score is close to the ceiling, or the sample is too small to tell the difference.",
    ),
}
# 提醒与受影响的数字一起登记。只有上限的题在上限下方显示全部提醒。
type WarningTarget = Literal["scores", "ceiling"]
_WARNINGS: dict[str, tuple[WarningTarget, str, str]] = {
    "coordinate_leakage": (
        "scores",
        "特征坐标可能用到了带条码的晚期细胞，得分可能偏高。起点上限不受影响。请核对 coordinates。",
        (
            "The feature coordinates may include information from barcoded late cells. "
            "This can inflate scores without affecting the ceiling. Check coordinates."
        ),
    ),
    "few_groups": (
        "ceiling",
        "评估组不足 50 个，误差范围可能很宽。",
        "Fewer than 50 groups qualify for scoring. The estimates may be imprecise.",
    ),
    "rare_outcomes": (
        "ceiling",
        (
            "出现过少见结局的组不足 20 个，或不足 50 个且不到评估组的五分之一。"
            "起点上限和误差范围可能很不准，范围也可能过窄。请增加组数。"
        ),
        (
            "Less common outcomes occur in fewer than 20 groups, or in fewer than 50 groups "
            "and less than one fifth of all scored groups. The ceiling and its interval may be "
            "unreliable, and the interval may be too narrow. Add more groups."
        ),
    ),
    "dominant_group": (
        "ceiling",
        "有一组占总差异的四分之一以上，上限可能偏高，误差范围可能偏窄。请检查这组数值，结局跨好几个数量级时，先取对数再出题。",
        "One group accounts for over a quarter of the variation. The ceiling may be too high and intervals too narrow. Check that group, and take logs first if outcomes span several orders of magnitude.",
    ),
    "numeric_classes": (
        "ceiling",
        "结局超过 10 类且全是数字。若有大小之分，请把 outcome 改为 value。",
        "There are more than 10 classes and all are numbers. If their magnitudes matter, rename outcome to value.",
    ),
    "weighted": (
        "ceiling",
        "记录的权重并非都为 1，无法按记录条数拆分起点决定不了的部分。",
        "Some records have weights other than one, so we cannot break down uncertainty by counting records.",
    ),
    "few_replicates": (
        "ceiling",
        "每个分支都有至少两条记录的组不足 50 个，无法拆分起点决定不了的部分。",
        "Fewer than 50 groups had at least two records in every branch, too few to break down uncertainty.",
    ),
    "split_unstable": (
        "ceiling",
        "符合拆分条件的组数值变化太小，无法可靠地区分分支内混合和分支间差异。",
        "Outcomes vary too little among eligible groups to reliably separate variation within and between branches.",
    ),
    "walk_unavailable": (
        "scores",
        "没有可以当作终点的无条码晚期细胞，随机游走没有参加。",
        "The random walk did not take part because no unbarcoded late cells could serve as end points.",
    ),
    "poor_mixing": (
        "scores",
        "随机游走、最优传输等靠相似性连接早晚细胞的方法可能得分偏低，因为早期细胞附近很少有晚期细胞。只学早期细胞的方法和起点上限不受影响。",
        (
            "Random walks, optimal transport and similar methods may score poorly because early "
            "cells have few late neighbors. Methods trained only on early cells and the ceiling "
            "are unaffected."
        ),
    ),
    "branch_order_unchecked": (
        "ceiling",
        "使用相同分支名称的组太少，没有检查各分支的条件是否相同。",
        "Too few groups used the same branch labels to check for systematic differences.",
    ),
    "branch_order_suspect": (
        "ceiling",
        "各分支的条件可能不同，起点上限可能偏低。",
        "Conditions may differ across branches. This could make the ceiling look too low.",
    ),
}

ERROR_GUIDE = (
    "把每次猜测与实际值的差平方，取平均后再开平方。",
    "Square each prediction error, take the mean, then take the square root.",
)
NEGATIVE_BETWEEN = (
    "重复抽样会有波动，分支间差异为负表示这次没有测出稳定的分支间差异。",
    "Sampling varies. A negative value means we found no clear difference between branches.",
)
MISSED = (
    "“还没预测到”是得分与上限的差距。有些线索可能没被记录下来，换模型或加数据也未必补得上。",
    "Missed is the gap to the ceiling. More training or a better model may never close it if key clues went unrecorded.",
)
UNCERTAIN = (
    "“起点决定不了”指起点完全相同时结局仍可能有的差异，看清起点也猜不准。",
    "Uncertain means the variation that can remain even with identical, fully known starts.",
)
INTERVAL = (
    "方括号内是 95% 误差范围，只反映换一批评估组的波动，不含重新训练带来的变化。",
    "Brackets show 95% intervals. They reflect variation in which groups were scored, without retraining the model.",
)
NEGATIVE = (
    "同一起点的结果比随机配对的结果差别还大，所以算出的上限为负。这个数不能当作真正的上限。",
    "Outcomes from the same start differed more than expected by chance. The resulting negative estimate is not a meaningful limit.",
)
GAIN = ("训练量从 75% 增至 100% 的涨幅", "Gain from 75% to 100% of training data")


def scale(numeric: bool, zh: bool) -> str:
    """按题型解释零分对应的猜法，提醒读者上限也是估计值。"""
    if zh:
        guess = "每次都猜平均值" if numeric else "每组都猜总体比例"
        return (
            f"分数衡量预测误差减少了多少，不能当作命中率。长期看，{guess}得 0 分，完全猜中得 100 分。"
            "起点上限假设能看清整个起点，模型只能看观测。上限由重复结局估计，有误差，答卷偶尔略高也正常。"
        )
    guess = "the mean" if numeric else "the overall mix"
    return (
        "Scores measure how much you reduce prediction error. They differ from accuracy. "
        f"Guessing {guess} averages 0. A perfect forecast earns 100. "
        "Models see only observations. Repeats estimate the ceiling for a fully known start, "
        "so scores can edge above it."
    )


def error_label(unit: str | None, zh: bool) -> str:
    """给典型误差一行起标题。单位写在标题里，后面的数字折到下一行时也知道单位。"""
    if zh:
        return "通常差多少" + (f"（{unit}）" if unit else "")
    return "Typical error" + (f" ({unit})" if unit else "")


def errors(
    mean_guess: float,
    entries: Iterable[tuple[str, float | None]],
    full_start: float,
    zh: bool,
) -> list[str]:
    """按读者的比较顺序列出典型误差，数字都保留三位有效数字。单位见 error_label。"""

    def value(x: float) -> str:
        """保留有意义的小数末尾零，三位整数无需小数点。"""
        return f"{x:#.3g}".removesuffix(".")

    mean = "每次猜平均" if zh else "Mean guess"
    full = "看清整个起点" if zh else "Full start"
    return [
        f"{mean} {value(mean_guess)}",
        *(f"{name} {value(error)}" for name, error in entries if error is not None),
        f"{full} {value(full_start)}",
    ]


def time_label(value: float) -> str:
    """保留能区分不同时刻的精度，只去掉整数后多余的小数点和零。"""
    return str(value).removesuffix(".0")


def points(value: float) -> str:
    """网页和终端统一用百分制，保留一位小数，舍入到零时不显示负号。"""
    return f"{value * 100:z.1f}"


def span(low: float, high: float) -> str:
    """终端与网页都按百分制列出误差范围两端，保留负号和越过 100 分的值。"""
    return f"[{points(low)}, {points(high)}]"


def text(pair: tuple[str, str], zh: bool) -> str:
    """从一对中英文原文中选出本次使用的说法。"""
    return pair[0] if zh else pair[1]


def conclusion(code: str, zh: bool) -> str:
    """将已判定的结论代码译成给读者的完整解释。"""
    return text(_CONCLUSIONS[code], zh)


def warning(code: str, zh: bool) -> str:
    """解释判卷发出的提醒，包括跳过某项检查的原因。"""
    return _WARNINGS[code][1 if zh else 2]


def warning_sections(
    codes: Iterable[str], ceiling: float, zh: bool, *, has_entries: bool
) -> dict[WarningTarget, list[str]]:
    """把原文分到上限和得分两处。负上限的解释来自估计值，不是结果文件中的提醒代码。"""
    sections: dict[WarningTarget, list[str]] = {"scores": [], "ceiling": []}
    for code in codes:
        target = _WARNINGS[code][0] if has_entries else "ceiling"
        sections[target].append(warning(code, zh))
    if ceiling < -ZERO_TOLERANCE:
        sections["ceiling"].append(text(NEGATIVE, zh))
    return sections


def time_scope(times: Sequence[str], indices: list[int], zh: bool) -> str:
    """相邻时刻合成起止范围，不把中间出现别的结论的时刻也算进去。"""
    if len(times) == 1:
        return ""
    if len(indices) == len(times):
        return "所有时刻" if zh else "All times"
    spans: list[tuple[int, int]] = []
    for i in indices:
        if spans and spans[-1][1] + 1 == i:
            spans[-1] = spans[-1][0], i
        else:
            spans.append((i, i))
    sep = " 至 " if zh else " to "
    return ("时刻 " if zh else "Time ") + ", ".join(
        times[a] if a == b else times[a] + sep + times[b] for a, b in spans
    )


def timed_warnings(
    moments: Iterable[tuple[float | None, Iterable[str], float]], zh: bool
) -> list[str]:
    """曲线和时间表同时列出两类数字，逐条合并相同提醒并标明实际出现的时刻。"""
    labels = []
    grouped: dict[str, list[int]] = {}
    for i, (value, codes, ceiling) in enumerate(moments):
        labels.append("" if value is None else time_label(value))
        sections = warning_sections(codes, ceiling, zh, has_entries=True)
        for messages in sections.values():
            for message in messages:
                grouped.setdefault(message, []).append(i)
    return [
        "  ".join(filter(None, [time_scope(labels, indices, zh), message]))
        for message, indices in grouped.items()
    ]


def gain_note(improved: bool, zh: bool) -> str:
    """按是否测出涨幅选择说明，保留对样本不足的谨慎表述。"""
    if improved:
        return (
            "增加训练数据仍在提高得分。"
            if zh
            else "More training data is still improving the score."
        )
    return (
        "这次没有测出涨幅，不能说明增加数据没有用。"
        if zh
        else "We could not detect a gain this time. More data may still help."
    )


CHECK_NAMES = {
    "similarity": ("姐妹细胞更相像", "Sister similarity"),
    "libraries": ("个别文库", "Individual libraries"),
    "collisions": ("条码撞车", "Barcode collisions"),
    "mixing": ("早晚细胞相邻", "Early-late mixing"),
}
CHECK_STATES = {
    "pass": ("通过", "Pass"),
    "warn": ("提醒", "Warning"),
    "stop": ("停止", "Stop"),
    "skip": ("未检查", "Skipped"),
}
VARIANTS = {
    "min2": ("每个分支至少 2 个细胞", "At least 2 cells per branch"),
    "min5": ("每个分支至少 5 个细胞", "At least 5 cells per branch"),
    "split_batch": ("同名按批次拆分", "Separate matching names across batches"),
}
SIMILARITY = (
    "同一克隆的姐妹与随机配对相比，若亲缘没有影响，姐妹更像的概率是 50%。",
    "Chance that sisters are more alike than a random pair (50% if unrelated).",
)
WALK = (
    "walk 沿相似细胞随机游走，walk_fit 用训练组校准它给出的概率。",
    "walk follows similar cells at random. walk_fit calibrates its probabilities on training groups.",
)
LATE_CELLS = (
    "无条码细胞中可能混有漏测条码的后代，无法排除间接影响。",
    "Some descendants may have lost their barcode signal and indirectly affected predictions.",
)
FATES = (
    "逐细胞命运表由提交者提供，程序无法核验是否用过带条码的晚期细胞。",
    "For submitted cell fate tables we cannot verify that barcoded late cells were excluded.",
)
REFERENCE = ("参照", "reference")
ALL_ENTRIES = ("全部答卷", "All entries")
STRATA = (
    "各层的零分标准不同，只能在同一层内比较。",
    "Each subgroup has its own zero point. Compare scores within a subgroup only.",
)
UNEXPLAINED = ("其余差距未能归因。", "The rest of the gap remains unexplained.")


def sparse_outcomes(groups: int, total: int) -> bool:
    """总表和逐类表都提醒读者，组数和占比同时偏低时误差范围可能过窄。"""
    return groups < 50 and 5 * groups < total


def class_warning(counts: Iterable[tuple[str, int]], total: int, zh: bool) -> str:
    """只列出逐类表中已有估计且样本占比偏低的类型。未达 20 组的类型另列。"""
    names = [name for name, groups in counts if sparse_outcomes(groups, total)]
    if not names:
        return ""
    if zh:
        return f"{'、'.join(names)} 出现的组数较少，误差范围可能过窄。"
    return f"Few groups include {', '.join(names)}. Their intervals may be too narrow."


def class_share(partial: bool, zh: bool) -> str:
    """说明怎样从逐类结果得到总数。表里省略了少见类型时，提醒读者它们也计入总数。"""
    guide = (
        "份额是该类占总差异的比例。各类上限按份额加权平均，就是总上限，得分也是这样。"
        if zh
        else "The overall ceiling is the average of the class ceilings, weighted by each "
        "class's share of total variation. Scores work the same way."
    )
    if partial:
        guide += (
            "表中只列出部分类型，加权平均用的是全部类型。"
            if zh
            else " The averages include all classes, even those omitted from the table."
        )
    return guide


def missing_ceiling(groups: int, zh: bool) -> str:
    """筛选后没有上限时，区分组数不够和结局相同这两种原因。"""
    if groups < 20:
        return "不足 20 组，未计算" if zh else "not calculated (fewer than 20 groups)"
    return "结局没有差异，未计算" if zh else "not calculated (identical outcomes)"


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
    if code == "mixing":
        if status == "skip":
            early, late = values["early"], values["late"]
            return (
                f"无条码细胞早期 {early:,g} 个、晚期 {late:,g} 个，两边各需至少 100 个"
                if zh
                else f"Found {early:,g} early and {late:,g} late cells without barcodes. At least 100 of each are needed."
            )
        fraction = f"{values['late_fraction']:.2%}"
        # 舍入到门槛时仍要看出实际占比为什么触发提醒。
        if status == "warn" and fraction == "5.00%":
            fraction = "<5%"
        return (
            f"早期细胞的 15 个近邻中，晚期细胞平均占 {fraction}，均匀混合时约为 50%"
            if zh
            else f"Late cells make up {fraction} of the 15 nearest neighbors of early cells "
            "on average (about 50% if well mixed)."
        )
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


def track_titles(sources: Mapping[str, str], zh: bool, study: bool) -> dict[str, str]:
    """只在赛道起始行加标题。无法核验观测范围的预测表单列，不擅自归入任一赛道。"""
    if not study and not any(source in ("walk", "fates") for source in sources.values()):
        return {}
    early = (
        "只学早期细胞 · 用训练组的早期特征和已知结局"
        if zh
        else "Early cells only - train on early features and known outcomes"
    )
    late = (
        "看得到晚期细胞 · 还可以使用无条码的晚期细胞"
        if zh
        else "Late cells available - only those without barcodes"
    )
    external = "提交的预测表" if zh else "Submitted predictions"
    titles = {}
    previous = ""
    for name, source in sources.items():
        title = (
            late if source in ("walk", "fates") else external if source == "predictions" else early
        )
        if title != previous:
            titles[name] = title
        previous = title
    return titles


def control(mean: float, sd: float, p: float, zh: bool) -> str:
    """用百分制显示打乱后的均值和标准差，把 p 解释为追平或超过原上限的机会。"""
    if zh:
        return f"平均上限 {points(mean)}，标准差 {points(sd)}，追平或超过原值的机会 {p:.2%}"
    return f"Mean ceiling {points(mean)}, standard deviation {points(sd)}, chance of matching or beating the original {p:.2%}"
