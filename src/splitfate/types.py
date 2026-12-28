"""定义读表、体检、训练、判卷和展示成绩时共用的数据类型。"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from numpy.typing import NDArray

# 同一个接口会传递概率、组下标和掩码，具体形状和元素类型由各字段约定。
type Array = NDArray[Any]
type Coordinates = Literal["unbarcoded", "early", "all", "fixed"]
type Language = Literal["zh", "en"]
type Source = Literal["builtin", "model", "predictions", "walk", "fates"]
# 顺序与 docs/specs/grading.md 一致。判卷只选一次结论，终端和网页按语言取对应的文字。
type Conclusion = Literal["above_ceiling", "no_evidence", "room_to_improve", "near_ceiling"]
type WarningCode = Literal[
    "few_groups",
    "rare_outcomes",
    "weighted",
    "few_replicates",
    "split_unstable",
    "walk_unavailable",
    "coordinate_leakage",
    "branch_order_unchecked",
    "branch_order_suspect",
    "dominant_group",
    "numeric_classes",
]
# 体检的三个项目依次核对克隆编号是否对错行、个别文库是否异常、条码是否撞车。
type CheckCode = Literal["similarity", "libraries", "collisions"]
# stop 时不打分，skip 表示数据不足以检查。
type CheckStatus = Literal["pass", "warn", "stop", "skip"]
# 前两种要求每个分支至少有 2 个或 5 个细胞，最后一种把不同批次的同名克隆拆开。
type VariantRule = Literal["min2", "min5", "split_batch"]


class Columns(Protocol):
    """只要求能枚举列名并按列取值，让字典和数据框都能直接作为输入。"""

    def keys(self) -> Iterable[str]:
        """列出表中的列名。"""
        ...

    def __getitem__(self, name: str, /) -> Iterable[object]:
        """按原始行序读出指定列。"""
        ...


type Table = str | Path | Columns


@dataclass(frozen=True)
class Bench:
    """一份试题的说明、数据和分组设置。读配置时在配置文件所在目录解析路径。"""

    name: str
    question: str
    same_start: str
    shared: str
    outcomes: Table
    observations: Table | None = None
    source: str | None = None
    license: str | None = None
    seed: int = 0
    folds: int = 5
    repeats: int = 5
    unit: str | None = None  # 数值结局的单位，供成绩单解释典型误差


@dataclass(frozen=True)
class Exam:
    """一个时间点上检查完毕、可以直接判卷的数据。所有类别列和组行分别对齐 classes 和 groups。"""

    time: float | None
    classes: tuple[str, ...]  # 数值题为空，分支、记录和预测数组都没有类别这一维
    groups: tuple[str, ...]  # 有结局的全部组，按编号排序
    branches: tuple[Array, ...]  # 每组一个 [分支数, 类别数] 的比例数组，或一维的分支平均
    records: tuple[Array, ...] | None  # 同形的计数数组，只要有非单位权重就为 None
    spreads: tuple[Array, ...] | None  # 数值题各分支的加权总体方差，类别题为 None
    branch_names: tuple[tuple[str, ...], ...]  # 与各组分支逐行对应
    rows: Array  # 每条观测在 groups 中的整数下标，从 0 开始
    features: Array  # [观测数, 特征数]，无观测表时为 [0, 0]
    predictions: Mapping[str, Array]  # 逐组预测，评估组以外为 NaN
    graded: Array  # [组数] 的布尔掩码
    # 这些组在读表时已被滤掉，判卷时不能再从数组推回数量。
    unmatched_observations: int = 0
    ignored_predictions: Mapping[str, int] = field(default_factory=dict)
    # 读表时留下两类不匹配的组号供 check 定位，成绩单仍只记录数量。
    unobserved_pair_examples: tuple[str, ...] = ()
    unmatched_observation_examples: tuple[str, ...] = ()


class Model(Protocol):
    """每折只接触该折的训练样本，预测时按观测行返回各类概率或一个数。"""

    def fit(self, X: Array, Y: Array, weight: Array, /) -> object:
        """用特征、组均值和每条观测的权重训练，调用方忽略返回值。"""
        ...

    def predict(self, X: Array, /) -> Array:
        """返回 [观测数, 类别数] 的概率或 [观测数] 的数值预测。"""
        ...


type ModelFactory = Callable[[], Model]


@dataclass(frozen=True)
class Interval:
    """报告一个估计值、按组抽样的 95% 区间和同批抽样的标准误。"""

    estimate: float
    low: float
    high: float
    se: float


@dataclass(frozen=True)
class Scores:
    """同批评估组上，一份答卷的判卷结果。与基准的差按每次抽样配对计算。"""

    score: Interval
    missed: Interval
    versus_baseline: Interval
    versus_walk: Interval | None  # 与校准后的随机游走配对比较，没有这份答卷时留空
    accuracy: float | None  # 类别题中取预测概率最大那一类的实际占比，再对组平均
    typical_error: float | None  # 数值题中以原单位表示的均方根误差


@dataclass(frozen=True)
class TypicalErrors:
    """给数值答卷提供两个参照，分别表示不看起点和看清整个起点时的典型误差。"""

    mean_guess: float
    full_start: float


@dataclass(frozen=True)
class Grade:
    """一次配对抽样得到的公共指标和各份成绩，保留逐组数据供组装成绩单。"""

    ceiling: Interval
    undecided: Interval
    entries: Mapping[str, Scores]  # 第一份为基准，没有答卷时为空
    typical_errors: TypicalErrors | None
    agreements: Array  # 每组的分支一致率，数值题为 1 − 同组差异 / 总变异
    clues: Mapping[str, Array]  # 每份答卷一组线索分数，越高越值得检查该组


@dataclass(frozen=True)
class UndecidedParts:
    """在各分支都有多条记录的成对组上，区分分支内混合和分支间差异。"""

    groups: int
    within: Interval
    between: Interval


@dataclass(frozen=True)
class LearningPoint:
    """学习曲线上的一档，组数取各折实际参与训练的组数的平均值。"""

    fraction: float
    groups: float
    score: Interval


@dataclass(frozen=True)
class LearningCurve:
    """按训练量从小到大列出四档成绩，另报最后两档的配对涨幅。"""

    points: tuple[LearningPoint, ...]
    gain: Interval


@dataclass(frozen=True)
class Entry(Scores):
    """在判卷结果上补充答卷来源、学习曲线和用于双语报告的结论代码。"""

    source: Source
    learning_curve: LearningCurve | None
    conclusion: Conclusion


@dataclass(frozen=True)
class Counts:
    """记录该时间点的各类组数，包括读表时忽略的组。"""

    graded: int
    training: int
    pairs: int  # 全部成对组，包括没有观测的组
    single: int  # 只有一个分支的组
    unobserved_pairs: int  # 有观测表时，成对组中缺少观测的组
    unmatched_observations: int
    ignored_predictions: Mapping[str, int]


@dataclass(frozen=True)
class GroupResult:
    """一个评估组的明细，供网页挑选线索和导出逐组表。类别题按 classes 排列，数值题每个元组只有一个数。"""

    group: str
    branches: Mapping[str, tuple[float, ...]]  # 分支名到结局比例或分支平均
    agreement: float
    forecasts: Mapping[str, tuple[float, ...]]  # 答卷名到预测
    clues: Mapping[str, float]  # 答卷名到线索得分


@dataclass(frozen=True)
class TimeResult:
    """一个时间点的完整成绩。汇总文件只写统计量，逐组明细另存。"""

    time: float | None
    classes: tuple[str, ...]
    counts: Counts
    ceiling: Interval
    undecided: Interval
    undecided_parts: UndecidedParts | None
    all_pairs_ceiling: Interval
    by_class: tuple["ClassShare", ...]  # 评估组上的逐类上限和成绩
    all_pairs_by_class: tuple["ClassShare", ...]  # 全部成对组上的逐类上限
    rare_classes: tuple[str, ...]  # 出现在不足 20 个评估组中的类别
    adjusted: Interval | None  # 扣除环境差异后的参考上限，不参与计分
    shuffled: "Shuffled | None"  # 在每个分支名内打乱组号的对照
    typical_errors: TypicalErrors | None
    entries: Mapping[str, Entry]
    warnings: tuple[WarningCode, ...]
    groups: tuple[GroupResult, ...]


@dataclass(frozen=True)
class BenchInfo:
    """只把试题说明带进结果，避免把输入路径和原始数据写入报告。"""

    name: str
    question: str
    same_start: str
    shared: str
    source: str | None
    license: str | None
    unit: str | None

    @classmethod
    def from_bench(cls, bench: Bench) -> "BenchInfo":
        """从文件和内存两种来源的试题中提取相同的公开字段。"""
        return cls(
            bench.name,
            bench.question,
            bench.same_start,
            bench.shared,
            bench.source,
            bench.license,
            bench.unit,
        )


@dataclass(frozen=True)
class InputFile:
    """用文件名、内容指纹和数据行数标识一次输入，不保存目录。"""

    name: str
    sha256: str
    rows: int

    def __post_init__(self) -> None:
        """在生成报告之前丢弃路径中的目录部分。"""
        object.__setattr__(self, "name", self.name.replace("\\", "/").rsplit("/", 1)[-1])


@dataclass(frozen=True)
class Result:
    """一次判卷的全部成绩和复现信息。时间点按时间升序排列。"""

    software: Mapping[str, str]
    bench: BenchInfo
    settings: Mapping[str, int | float | bool | str | tuple[float, ...] | None]
    inputs: tuple[InputFile, ...]
    timepoints: tuple[TimeResult, ...]
    schema_version: Literal[2] = 2

    def _only_timepoint(self) -> TimeResult:
        """只在时间点唯一时允许省略选择步骤。"""
        if len(self.timepoints) != 1:
            raise ValueError("只有一个时间点时才能使用简写，请从 result.timepoints 选择时间点。")
        return self.timepoints[0]

    @property
    def ceiling(self) -> Interval:
        """取单个时间点在评估组上的起点上限。"""
        return self._only_timepoint().ceiling

    @property
    def entries(self) -> Mapping[str, Entry]:
        """取单个时间点按提交顺序排列的全部答卷。"""
        return self._only_timepoint().entries


@dataclass(frozen=True)
class Cells:
    """一份读好并检查过的谱系表，每个数组的一项对应一个细胞，特征已按细胞编号对齐。"""

    cell: Array
    clone: Array  # 没有条码时为空字符串
    day: Array  # 浮点数
    type: Array  # 没有注释时为空字符串
    columns: Mapping[str, Array]  # 配置引用到的其他列，原样保存文字
    features: Array | None = None  # [细胞数, 特征数]


@dataclass(frozen=True)
class Question:
    """一道题怎样从谱系表里取数，字段含义见 docs/specs/study.md。"""

    key: str
    name: str
    question: str
    shared: str
    fate_days: tuple[float, ...]
    branch: str
    start_days: tuple[float, ...] = ()  # 为空时只算起点上限
    outcome: str = "type"  # 其他取值是谱系表里一个数值列的名字
    keep: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()
    unit: str | None = None
    strata: tuple[str, ...] = ()
    repeat: str | None = None  # 填写后改为比较条件，branch 是条件，这一列是同一条件内的重复


@dataclass(frozen=True)
class Study:
    """一项谱系研究：同一批细胞和从它们取数的几道题。"""

    name: str
    same_start: str
    cells: Cells
    questions: tuple[Question, ...]
    source: str | None = None
    license: str | None = None
    library: str | None = None  # 测序文库所在的列
    batch: str | None = None  # 各自独立加条码的批次所在的列
    accepted: Mapping[str, str] = field(default_factory=dict)  # 体检项目到放行理由
    seed: int = 0
    folds: int = 5
    repeats: int = 5
    inputs: tuple[InputFile, ...] = ()  # 从文件读入时的名称和指纹
    coordinates: Coordinates | None = None  # 建立特征坐标用的细胞，fixed 表示在本研究之外确定


@dataclass(frozen=True)
class Check:
    """一项体检的结果，供总表显示，也决定要不要继续打分。"""

    code: CheckCode
    status: CheckStatus
    question: str | None = None  # 只与某一道题有关时写它的 key
    day: float | None = None
    values: Mapping[str, float] = field(default_factory=dict)
    names: tuple[str, ...] = ()  # 需要列出的文库名


@dataclass(frozen=True)
class ClassShare:
    """一种类型的上限和各份答卷的得分，见 docs/specs/scoring.md。"""

    name: str
    groups: int  # 出现过这一类的组数
    share: float  # 占总变异的份额
    ceiling: Interval
    scores: Mapping[str, Interval]  # 只算上限时为空


@dataclass(frozen=True)
class Shuffled:
    """打乱克隆后重算的起点上限，用来判断原来的上限是否来自同一个祖先。"""

    mean: float
    sd: float
    p: float


@dataclass(frozen=True)
class Stratum:
    """一层克隆的上限和得分，不足 20 组时 ceiling 为 None。"""

    column: str
    value: str
    groups: int
    ceiling: Interval | None
    scores: Mapping[str, Interval]


@dataclass(frozen=True)
class Variant:
    """换一种筛法后的上限，用来看结论是否依赖怎样选细胞。"""

    rule: VariantRule
    groups: int
    ceiling: Interval | None


@dataclass(frozen=True)
class ConditionPair:
    """两个条件之间的一致程度，first 等于 second 时是同一条件的不同重复。"""

    first: str
    second: str
    groups: int
    agreement: Interval | None


@dataclass(frozen=True)
class QuestionResult:
    """一道题的全部结果。比较条件的题 result 为 None。"""

    key: str
    name: str
    result: Result | None
    strata: tuple[Stratum, ...] = ()
    variants: tuple[Variant, ...] = ()
    conditions: tuple[ConditionPair, ...] = ()
    branch: str | None = None  # 给网页的分支值补上原列名，不改变逐组表或汇总格式。


@dataclass(frozen=True)
class StudyInfo:
    """只把研究的说明和规模带进结果，不含路径和逐细胞数据。"""

    name: str
    same_start: str
    source: str | None
    license: str | None
    cells: int
    clones: int
    days: tuple[float, ...]


@dataclass(frozen=True)
class StudyResult:
    """一项研究的体检和全部题目，对应 study.json。体检停止时 questions 为空。"""

    study: StudyInfo
    software: Mapping[str, str]
    settings: Mapping[str, int | float | bool | str | tuple[float, ...] | None]
    inputs: tuple[InputFile, ...]
    checks: tuple[Check, ...]
    accepted: Mapping[str, str]
    questions: tuple[QuestionResult, ...]
    schema_version: Literal[2] = 2


def time_label(value: float) -> str:
    """保留能区分不同时刻的精度，只去掉整数后多余的小数点和零。"""
    return str(value).removesuffix(".0")


@dataclass(frozen=True)
class ScoreRules:
    """判卷与成绩单共用同一组判零和稀少类别规则，展示时不再另定阈值。"""

    zero_tolerance: float
    sparse_outcomes: Callable[[int, int], bool]
