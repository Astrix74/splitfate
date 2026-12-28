"""检验谱系研究、内存数组与通用表使用同一套输入规则，按真实细胞编号核对打分。"""

import gzip
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from splitfate.data.bench import make_bench, read_fates, start_cells
from splitfate.data.cells import cells_from_anndata, load_study
from splitfate.data.config import load_bench
from splitfate.errors import InputError
from splitfate.grading.analysis import run
from splitfate.grading.checks import inspect
from splitfate.types import InputFile, Question, Study

_CONFIG = """name = "血细胞"
same_start = "来自同一祖先"
cells = "cells.csv"
"""
_QUESTION = """
[[questions]]
key = "day_6"
name = "成熟类型"
question = "会变成什么？"
shared = "一起培养"
branch = "well"
fate_days = [4, 6]
"""
_FEATURES = 'features = "features.npz"\n'
_START = "start_days = [2]\n"
# 01 和 1 是不同克隆。c2 没有条码，c3 只有观测，c8 没有注释，c9 没有数值结局。
_CSV = """cell,clone,day,type,well,lab,batch,progress,rep,unused
c0,01,2,,,L0,U,,, xyz
c1,1,2,,,L0,U,,,
c2,,2,,,,,,,
c3,3,2,,,L1,V,,,
c4,01,4,B,a,L2,U,0.6,m,
c5,01,6,A,a,L2,U,0.9,m,
c6,01,6,A,b,L3,U,0.8,n,
c7,1,6,B,a,L3,U,0.4,n,
c8,1,6,,a,L3,U,0.1,n,
c9,1,4,A,b,L2,U,,m,
c10,,6,C,,,,,,
c11,01,2,,,L1,U,,,
"""
_IDS = np.array([f"c{i}" for i in range(12)])
_X = np.arange(24, dtype=float).reshape(12, 2)


def _files(folder: Path, config: str = _CONFIG + _QUESTION, text: str = _CSV) -> Path:
    """在测试目录内写研究。特征文件按需另写，便于检查缺失文件和错误的编号。"""
    path = folder / "study.toml"
    path.write_text(config, encoding="utf-8")
    (folder / "cells.csv").write_text(text, encoding="utf-8")
    return path


def _both(error: pytest.ExceptionInfo[InputError], *keywords: str) -> None:
    """中文和英文都要指出有问题的输入，并给出可操作的说明。"""
    assert "请" in error.value.zh and "请" not in error.value.en
    for word in keywords:
        assert word in error.value.zh and word in error.value.en


def _memory() -> Study:
    """用最少的 AnnData 属性组装内存研究。零开头的编号和空注释必须原样保留。"""
    obs = {
        "tag": ["01", "1", np.nan, "01", "1", "01", "3"],
        "time": [2, 2, 2, 4, 4, 6, 2],
        "kind": [None, None, None, "B", "A", "A", None],
        "well": ["", "", "", "x", "y", "y", ""],
    }
    adata = SimpleNamespace(obs_names=list("abcdefg"), obs=obs, obsm={"pc": _X[:7]})
    cells = cells_from_anndata(
        adata, clone="tag", day="time", type="kind", features="pc", columns=("well",)
    )
    q = Question("t", "成熟", "会变成什么？", "同孔培养", (4, 6), "well", start_days=(2,))
    return Study("实验", "姐妹", cells, (q,))


def test_gzip_and_questions(tmp_path: Path) -> None:
    """核对原始压缩文件的指纹及一项研究中三道题各自的筛法、观测、说明和分组设置。"""
    config = (
        _CONFIG.replace("cells.csv", "cells.csv.gz")
        + _FEATURES
        + """
batch = "batch"
library = "lab"
accepted = { similarity = "核对过原始记录" }
source = "实验记录"
license = "Apache-2.0"
seed = 7
folds = 3
repeats = 2
"""
    )
    config += _QUESTION + _START + 'drop = ["C"]\nstrata = ["batch","start_cells"]\n'
    config += (
        _QUESTION.replace("day_6", "progress")
        + 'outcome = "progress"\nunit = "小时"\nkeep = ["A"]\n'
    )
    config += _QUESTION.replace("day_6", "condition") + 'repeat = "rep"\n'
    path = _files(tmp_path, config)
    csv = tmp_path / "cells.csv.gz"
    csv.write_bytes(gzip.compress(_CSV.encode("utf-8-sig")))
    npz = tmp_path / "features.npz"
    np.savez_compressed(npz, cell=_IDS[::-1], values=_X[::-1])
    study = load_study(path)
    assert study.inputs == tuple(
        InputFile(p.name, sha256(p.read_bytes()).hexdigest(), 12) for p in (csv, npz)
    )
    assert study.accepted == {"similarity": "核对过原始记录"}
    assert study.batch == "batch" and study.library == "lab"
    assert set(study.cells.columns) == {"lab", "batch", "well", "progress", "rep"}
    np.testing.assert_array_equal(study.cells.features, _X)
    first, numeric, condition = study.questions
    assert first.strata == ("batch", "start_cells") and first.fate_days == (4, 6)
    assert condition.repeat == "rep"
    bench = make_bench(study, first)
    assert bench.name == "血细胞 · 成熟类型"
    assert (bench.question, bench.shared, bench.same_start) == (
        "会变成什么？",
        "一起培养",
        "来自同一祖先",
    )
    assert (bench.source, bench.license, bench.seed, bench.folds, bench.repeats) == (
        "实验记录",
        "Apache-2.0",
        7,
        3,
        2,
    )
    np.testing.assert_array_equal(bench.outcomes["group"], ["01", "01", "01", "1", "1"])
    np.testing.assert_array_equal(bench.outcomes["branch"], ["a", "a", "b", "a", "b"])
    np.testing.assert_array_equal(bench.outcomes["outcome"], ["B", "A", "A", "B", "A"])
    np.testing.assert_array_equal(start_cells(study, first), [0, 1, 3, 11])
    np.testing.assert_array_equal(bench.observations["group"], ["01", "1", "3", "01"])
    np.testing.assert_array_equal(bench.observations["x1"], [0, 2, 6, 22])
    second = make_bench(study, numeric)
    assert second.observations is None and second.unit == "小时"
    assert not len(start_cells(study, numeric))
    np.testing.assert_array_equal(second.outcomes["value"], [0.9, 0.8])


def test_minimal_study(tmp_path: Path) -> None:
    """只填写必填项时按类型算上限。观测为空，额外列不读也不校验。"""
    study = load_study(str(_files(tmp_path)))
    (q,) = study.questions
    assert q.outcome == "type"
    assert (study.seed, study.folds, study.repeats) == (0, 5, 5)
    assert set(study.cells.columns) == {"well"}
    assert study.cells.features is None and study.accepted == {}
    assert make_bench(study, q).observations is None


def test_bitwise_equivalence(tmp_path: Path) -> None:
    """独立写两张通用表和同内容的谱系表。特征次序改变后，体检、上限、所有得分和区间仍逐位一致。"""
    groups = np.arange(16)
    features = np.column_stack([groups % 2, groups % 3]).astype(float)
    cells, observations, outcomes = (
        ["cell,clone,day,type,well"],
        ["group,z,w"],
        ["group,branch,outcome"],
    )
    for i in groups:
        observations.append(f"{i},{i % 2},{i % 3}")
        cells.append(f"e{i},{i},2,,")
        for j, well in enumerate(["x", "y"]):
            label = "AB"[(i + j * (i % 5 == 0)) % 2]
            cells.append(f"{well}{i},{i},4,{label},{well}")
            outcomes.append(f"{i},{well},{label}")
    for name, lines in [("o", observations), ("f", outcomes)]:
        (tmp_path / f"{name}.csv").write_text("\n".join(lines))
    direct = tmp_path / "bench.toml"
    direct.write_text("""name="试卷"
same_start="同一祖先"
question="会变成什么？"
shared="一起培养"
observations="o.csv"
outcomes="f.csv"
folds=2
repeats=1
""")
    config = (
        _CONFIG + _FEATURES + "folds=2\nrepeats=1\n" + _QUESTION.replace("[4, 6]", "[4]") + _START
    )
    path = _files(tmp_path, config, "\n".join(cells))
    ids = np.array([line.split(",")[0] for line in cells[1:]])
    matrix = np.repeat(features, 3, axis=0)
    answers = {"各半": {"group": groups.astype(str), "A": [0.5] * 16, "B": [0.5] * 16}}
    expected = run(load_bench(direct), predictions=answers, learning_curve=False)
    assert set(expected.entries) == {"logistic", "forest", "各半"}
    checks = []
    for order in (np.arange(len(ids)), np.random.default_rng(0).permutation(len(ids))):
        np.savez(tmp_path / "features.npz", cell=ids[order], values=matrix[order])
        study = load_study(path)
        checks.append(inspect(study))
        actual = run(
            make_bench(study, study.questions[0]), predictions=answers, learning_curve=False
        )
        assert actual.ceiling == expected.ceiling
        assert actual.entries == expected.entries
    assert checks[0] == checks[1]


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "same_start",
        "cells",
        "questions",
        "key",
        "title",
        "question",
        "shared",
        "branch",
        "fate_days",
    ],
)
def test_required(tmp_path: Path, field: str) -> None:
    """研究名和题名各自必填，不能相互替代。"""
    if field == "questions":
        text = _CONFIG
    elif field in ("name", "same_start", "cells"):
        text = (
            "\n".join(line for line in _CONFIG.splitlines() if not line.startswith(field + " "))
            + _QUESTION
        )
    else:
        field = "name" if field == "title" else field
        text = _CONFIG + "\n".join(
            line for line in _QUESTION.splitlines() if not line.startswith(field + " ")
        )
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, text))
    _both(error, "study.toml", field)
    assert "missing required" in error.value.en


@pytest.mark.parametrize(
    ("setting", "field"),
    [
        ("namex='x'", "namex"),
        ("seed=-1", "seed"),
        ("folds=1", "folds"),
        ("folds=1001", "folds"),
        ("repeats=true", "repeats"),
        ("repeats=1001", "repeats"),
        ("source=''", "source"),
        ("license=3", "license"),
        ("batch=[]", "batch"),
        ("library=' '", "library"),
        ("accepted=['x']", "accepted"),
        ("accepted={fake='x'}", "fake"),
        ("accepted={similarity=' '}", "similarity"),
        ("inputs=[]", "inputs"),
        ("features=0", "features"),
    ],
)
def test_study_settings(tmp_path: Path, setting: str, field: str) -> None:
    """未知配置、空放行理由和错误的分组参数都应指向配置行。"""
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + setting + "\n" + _QUESTION))
    _both(error, "study.toml", field)
    assert "line 4" in error.value.en


@pytest.mark.parametrize(
    ("before", "after", "field"),
    [
        ("key =", "keys =", "keys"),
        ("day_6", "D-6", "key"),
        ('"成熟类型"', '""', "name"),
        ("[4, 6]", "[]", "fate_days"),
        ("[4, 6]", "4", "fate_days"),
        ("[4, 6]", "[nan]", "fate_days"),
        ("[4, 6]", "[true]", "fate_days"),
        ("[4, 6]", "[4]\nstart_days=[2,4]", "fate_days"),
        ("[4, 6]", "[4]\nstart_days=[2]", "start_days"),
        ("[4, 6]", "[4]\nunit='h'", "unit"),
        ("[4, 6]", "[4]\nkeep=['B']\ndrop=['A']", "drop"),
        ("[4, 6]", "[4]\nstrata='lab'", "strata"),
        ("[4, 6]", "[4]\nstrata=['start_cells']", "strata"),
        ("[4, 6]", "[4]\nkeep=[1]", "keep"),
        ("[4, 6]", "[4]\ndrop=[false]", "drop"),
        ("[4, 6]", "[4]\noutcome='progress'\nrepeat='rep'", "repeat"),
    ],
)
def test_question_fields(tmp_path: Path, before: str, after: str, field: str) -> None:
    """两道题有同名字段时，错误应定位到第二道题的实际配置行。"""
    second = _QUESTION.replace(before, after).replace("day_6", "second")
    config = _CONFIG + _QUESTION + second
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, config))
    _both(error, "study.toml", field, "questions[2]")
    line = max(i for i, text in enumerate(config.splitlines(), 1) if text.startswith(field))
    assert f"line {line}" in error.value.en


@pytest.mark.parametrize(
    "questions", ["questions=[]", "questions=1", "questions=[1]", _QUESTION + _QUESTION]
)
def test_question_list(tmp_path: Path, questions: str) -> None:
    """研究必须有题目，每题是一个表，短名在整项研究中唯一。"""
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + questions))
    _both(error, "study.toml", "questions")


@pytest.mark.parametrize(
    ("setting", "field", "available"),
    [
        ("keep=['bad']", "bad", "B"),
        ("drop=['bad']", "bad", "A"),
        ("strata=['bad']", "bad", "batch"),
        ("repeat='bad'", "bad", "rep"),
        ("outcome='bad'", "bad", "progress"),
        ("start_days=[1]", "1.0", "2.0"),
    ],
)
def test_available(tmp_path: Path, setting: str, field: str, available: str) -> None:
    """配错列名、日期或类型时列出实际可选项。"""
    np.savez(tmp_path / "features.npz", cell=_IDS, values=_X)
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + _FEATURES + _QUESTION + setting))
    _both(error, field, available)


def test_unsafe_and_code(tmp_path: Path) -> None:
    """配置只能引用目录内文件，来源中的代码样文字仍是文字。"""
    folder = tmp_path / "study"
    folder.mkdir()
    outside = tmp_path / "elsewhere"
    outside.write_text("outside")
    (folder / "external").symlink_to(outside)
    for path in ("../elsewhere", str(outside), "external", "C:/data/x"):
        for key in ("cells", "features"):
            config = (
                _CONFIG.replace("cells.csv", path)
                if key == "cells"
                else _CONFIG + f"features='{path}'\n"
            )
            with pytest.raises(InputError) as error:
                load_study(_files(folder, config + _QUESTION))
            _both(error, "study.toml", key)
            assert "unsafe path" in error.value.en and "study folder" in error.value.en
    code = "open('anything')"
    assert load_study(_files(folder, _CONFIG + f'source="{code}"\n' + _QUESTION)).source == code
    with pytest.raises(InputError) as error:
        load_study(_files(folder, _CONFIG + f'run="{code}"\n' + _QUESTION))
    _both(error, "study.toml", "run")


@pytest.mark.parametrize(
    ("before", "after", "field", "line", "setting"),
    [
        ("cell,clone", "cell,clnoe", "clone", 1, ""),
        ("cell,clone", "cell,cell", "cell", 1, ""),
        ("cell,clone", "cell,id", "clone", 1, ""),
        ("type,well", "note,well", "type", 1, ""),
        ("c1,1", "c0,1", "cell", 3, ""),
        ("c1,1", ",1", "cell", 3, ""),
        ("c1,1", "c1,1 ", "clone", 3, ""),
        ("c1,1,2", "c1,1,inf", "day", 3, ""),
        ("c1,1,2", "c1,1,", "day", 3, ""),
        ("c4,01,4,B,a", "c4,01,4,B,", "well", 6, ""),
        ("L2,U,0.6", "L2,,0.6", "batch", 6, "batch='batch'\n"),
        ("L2,U,0.6", ",U,0.6", "lab", 6, "library='lab'\n"),
        ("0.6,m", "0.6,", "rep", 6, "repeat='rep'"),
        ("0.6,m", "NaN,m", "progress", 6, "outcome='progress'"),
        ("0.6,m", "1e101,m", "progress", 6, "outcome='progress'"),
    ],
)
def test_csv_errors(
    tmp_path: Path, before: str, after: str, field: str, line: int, setting: str
) -> None:
    """数值列、分支、批次和文库的错误行号都从原始 CSV 的表头算起。"""
    config = _CONFIG + (setting + _QUESTION if setting.endswith("\n") else _QUESTION + setting)
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, config, _CSV.replace(before, after)))
    _both(error, "cells.csv", field)
    assert f"第 {line} 行" in error.value.zh and f"line {line}" in error.value.en


def test_optional_rows(tmp_path: Path) -> None:
    """分支在被过滤的行可空，但如果要估计撞车，所有带条码的结局行都需要分支。"""
    text = _CSV.replace("4,B,a", "4,B,")
    config = _QUESTION + "keep=['A']"
    load_study(_files(tmp_path, _CONFIG + config, text))
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + "batch='batch'\n" + config, text))
    _both(error, "cells.csv", "well")


def test_broken_inputs(tmp_path: Path) -> None:
    """报错应指出是配置文件、谱系表还是压缩格式出了问题。"""
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + "x=["))
    _both(error, "study.toml", "TOML")
    for text in ("", "cell,clone,day,type,well\n"):
        with pytest.raises(InputError) as error:
            load_study(_files(tmp_path, text=text))
        _both(error, "cells.csv", "cell")
        assert "group" not in error.value.en
    config = _CONFIG.replace("cells.csv", "cells.csv.gz") + _QUESTION
    (tmp_path / "cells.csv.gz").write_bytes(gzip.compress(_CSV.encode())[:-5])
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, config))
    _both(error, "cells.csv.gz", "gzip")


@pytest.mark.parametrize(
    ("ids", "reason", "first"),
    [
        (_IDS[6:], "missing", "c0, c1, c2, c3, c4"),
        (np.r_[_IDS, _IDS[:6]], "duplicate", "c0, c1, c2, c3, c4"),
        (np.r_[_IDS, ["z5", "z4", "z3", "z2", "z1", "z0"]], "extra", "z0, z1, z2, z3, z4"),
    ],
)
def test_feature_ids(tmp_path: Path, ids: np.ndarray, reason: str, first: str) -> None:
    """编号不匹配时，即使有六项错误，也只列出按编号排序的前五项。"""
    np.savez(tmp_path / "features.npz", cell=ids, values=np.ones((len(ids), 1)))
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + _FEATURES + _QUESTION))
    _both(error, "features.npz", "cell", "6", first)
    assert reason in error.value.en and "z5" not in error.value.en and "c5" not in error.value.en


@pytest.mark.parametrize(
    "values",
    [_X.ravel(), _X[:-1], _X[:, :0], _X.astype(int), _X.astype(object), _X.astype(complex)],
)
def test_feature_shape(tmp_path: Path, values: np.ndarray) -> None:
    """每个细胞有一行浮点特征。对象数组即使只装数字也不能启用 pickle。"""
    np.savez(tmp_path / "features.npz", cell=_IDS, values=values)
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + _FEATURES + _QUESTION))
    _both(error, "features.npz", "values")


def test_bad_features(tmp_path: Path) -> None:
    """依次核对缺文件、非压缩包、缺数组、错误的编号形状和非有限特征。"""
    path = _files(tmp_path, _CONFIG + _FEATURES + _QUESTION)
    file = tmp_path / "features.npz"
    for data in (
        None,
        b"bad",
        {"cell": _IDS},
        {"cell": _IDS[:, None], "values": _X},
        {"cell": _IDS.astype(object), "values": _X},
    ):
        if isinstance(data, bytes):
            file.write_bytes(data)
        elif data:
            np.savez(file, **data)
        with pytest.raises(InputError) as error:
            load_study(path)
        _both(error, "features.npz")
    values = _X.copy()
    values[3, 1] = np.nan
    np.savez(file, cell=_IDS, values=values)
    with pytest.raises(InputError) as error:
        load_study(path)
    _both(error, "features.npz", "values", "4", "2")


def test_anndata() -> None:
    """只有 obs_names 和 obs 时也能读表，有坐标时按原次序配给每个细胞。"""
    study = _memory()
    cells = study.cells
    assert cells.clone.tolist() == ["01", "1", "", "01", "1", "01", "3"]
    assert cells.type.tolist()[:3] == ["", "", ""]
    np.testing.assert_array_equal(cells.features, _X[:7])
    assert start_cells(study, study.questions[0]).tolist() == [0, 1, 6]
    data = SimpleNamespace(obs_names=["e"], obs={"x": ["01"], "y": [1], "z": [""]})
    assert cells_from_anndata(data, clone="x", day="y", type="z").features is None
    with pytest.raises(InputError) as error:
        cells_from_anndata(data, clone="bad", day="y", type="z")
    _both(error, "bad", "x", "AnnData.obs")
    with pytest.raises(InputError) as error:
        cells_from_anndata(data, clone="x", day="y", type="z", features="bad")
    _both(error, "bad", "AnnData.obsm")


def test_anndata_cannot_replace_clone() -> None:
    """24 个克隆的两孔结局本来完全一致。错用另一列会把每个克隆配给相反类型。"""
    ids = np.arange(24)
    obs = {
        "barcode": np.tile(ids, 2).astype(str),
        "clone": np.r_[ids, ids ^ 1].astype(str),
        "well": np.repeat(["a", "b"], 24),
        "day": np.full(48, 6),
        "type": np.tile(["A", "B"], 24),
    }
    adata = SimpleNamespace(obs_names=np.arange(48).astype(str), obs=obs)
    question = Question("fate", "类型", "成熟类型是什么？", "同一祖先", (6,), "well")

    def ceiling(source: str, *extra: str) -> float:
        """直接用转换后的细胞组装题目，检查判卷实际使用的克隆。"""
        cells = cells_from_anndata(
            adata, clone=source, day="day", type="type", columns=("well", *extra)
        )
        study = Study("两孔", "同一祖先", cells, (question,))
        return run(make_bench(study, question)).ceiling.estimate

    assert ceiling("barcode") == 1
    assert ceiling("clone") == -1
    with pytest.raises(InputError) as error:
        ceiling("barcode", "clone")
    _both(error, "AnnData.obs", "barcode", "clone", "columns")
    assert "改名" in error.value.zh and "rename" in error.value.en.lower()


@pytest.mark.parametrize("key", ["cell", "clone", "day", "type"])
def test_anndata_reserved_columns(key: str) -> None:
    """细胞编号只取 obs_names。其余三列即使指定的是同一个来源，也要提示去掉重复项。"""
    obs = {"cell": ["x"], "clone": ["g"], "day": [6], "type": ["A"]}
    adata = SimpleNamespace(obs_names=["c"], obs=obs)
    with pytest.raises(InputError) as error:
        cells_from_anndata(adata, clone="clone", day="day", type="type", columns=(key,))
    _both(error, "AnnData.obs", "columns", key)
    if key == "cell":
        _both(error, "obs_names")
        assert "改名" in error.value.zh
    else:
        assert "不必重复" in error.value.zh and "again" in error.value.en


@pytest.mark.parametrize("field", ["keep", "drop"])
def test_empty_filter(tmp_path: Path, field: str) -> None:
    """省略筛选项才表示不筛选，写空数组要指明哪一题需要修改。"""
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + _QUESTION + f"{field} = []\n"))
    _both(error, "study.toml", "questions[1]", field)


def test_empty_comparison(tmp_path: Path) -> None:
    """C 是存在的类型，但只出现在无条码细胞里。条件对照不能把空结果当作成功。"""
    config = _CONFIG + _QUESTION + 'repeat = "rep"\nkeep = ["C"]\n'
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, config))
    _both(error, "study.toml", "questions[1]", "4", "6")
    assert "筛选后没有结局" in error.value.zh and "no outcomes" in error.value.en.lower()


@pytest.mark.parametrize(
    ("field", "setting", "top"),
    [
        ("fate_days", "[4, 6]", True),
        ("branch", '"well"', True),
        ("features", '"features.npz"', False),
        ("cells", '"cells.csv"', False),
    ],
)
def test_misplaced_setting(tmp_path: Path, field: str, setting: str, top: bool) -> None:
    """把字段整行挪错段，连必填项也要优先指出正确位置，并给出两行示例。"""
    line = f"{field} = {setting}\n"
    text = (_CONFIG + _QUESTION).replace(line, "")
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, line + text if top else text + line))
    _both(error, "study.toml", field, "[[questions]]")
    for message in (error.value.zh, error.value.en):
        example = message.splitlines()[-2:]
        assert example[int(top)].startswith(f"{field} = ")
        assert example[int(not top)] == "[[questions]]"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", ""),
        ("same_start", None),
        ("source", 7),
        ("license", False),
        ("seed", True),
        ("folds", 1001),
        ("repeats", 0),
        ("library", "missing"),
        ("batch", "missing"),
        ("questions", ()),
        ("accepted", {"libraries": ""}),
    ],
)
def test_direct_study(field: str, value: object) -> None:
    """绕过配置文件也不能放宽研究字段的检查。"""
    study = _memory()
    with pytest.raises(InputError) as error:
        make_bench(replace(study, **{field: value}), study.questions[0])
    _both(error, "missing" if value == "missing" else field)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("key", "A"),
        ("name", ""),
        ("question", None),
        ("shared", {}),
        ("branch", "bad"),
        ("start_days", (4,)),
        ("fate_days", (4, float("inf"))),
        ("outcome", "bad"),
        ("keep", ("bad",)),
        ("drop", ("bad",)),
        ("repeat", "bad"),
        ("strata", ("bad",)),
        ("unit", "cm"),
    ],
)
def test_direct_question(field: str, value: object) -> None:
    """直接创建题目同样检查日期、类型、单位、列名和必填说明。"""
    study = _memory()
    q = replace(study.questions[0], **{field: value})
    with pytest.raises(InputError) as error:
        start_cells(replace(study, questions=(q,)), q)
    _both(
        error,
        "bad" if value in ("bad", ("bad",)) else "fate_days" if field == "start_days" else field,
    )


@pytest.mark.parametrize(
    ("field", "value"), [("cell", "a"), ("clone", " 1"), ("day", float("inf")), ("type", "B ")]
)
def test_memory_location(field: str, value: object) -> None:
    """内存错误从第一个细胞开始数，不把 CSV 的表头算进去。"""
    study = _memory()
    column = getattr(study.cells, field)
    if field != "day":
        column = column.astype("U5")
    column[1] = value
    study = replace(study, cells=replace(study.cells, **{field: column}))
    with pytest.raises(InputError) as error:
        make_bench(study, study.questions[0])
    _both(error, field)
    assert "第 2 个细胞" in error.value.zh and "cell 2" in error.value.en


def test_direct_cells() -> None:
    """内存列也不能缺行、缺特征或在结局行缺少分支。"""
    study = _memory()
    for key, change in [
        ("day", {"day": np.array([2.0])}),
        ("features", {"features": None}),
        ("values", {"features": _X}),
        ("type", {"type": np.zeros(7)}),
    ]:
        with pytest.raises(InputError) as error:
            make_bench(replace(study, cells=replace(study.cells, **change)), study.questions[0])
        _both(error, key)
    study.cells.columns["well"][4] = ""
    with pytest.raises(InputError) as error:
        make_bench(study, study.questions[0])
    _both(error, "well", "5")


def test_read_fates() -> None:
    """按细胞和类别同时调序。只有观测的组可以缺席，单分支训练组必须有预测。"""
    study = _memory()
    table = {"cell": ["b", "a"], "B": [0.25, 0.7], "A": [0.75, 0.3]}
    actual = read_fates(table, study, study.questions[0], [])
    np.testing.assert_array_equal(actual, [[0.3, 0.7], [0.75, 0.25], [np.nan, np.nan]])


@pytest.mark.parametrize(
    ("text", "field", "reason"),
    [
        ("cell,A,B\na,0,1", "b", "missing"),
        ("cell,A,B\na,0,1\na,1,0", "cell", "Duplicate"),
        ("cell,A,C\na,0,1", "B", "probability"),
        ("cell,A,B\na,inf,1", "A", "finite"),
        ("cell,A,B\na,-1,2", "A", "nonnegative"),
        ("cell,A,B\na,0,0.9", "1e-6", "sum"),
        ("cel,A,B\na,0,1", "cell", "spelling"),
    ],
)
def test_fate_errors(tmp_path: Path, text: str, field: str, reason: str) -> None:
    """逐细胞答卷和预测表遵守相同的概率规则，文件错误要保留实际位置。"""
    study = _memory()
    file = tmp_path / "fates.csv"
    file.write_text(text)
    with pytest.raises(InputError) as error:
        read_fates(file, study, study.questions[0], [])
    _both(error, "fates.csv", field)
    assert reason in error.value.en


def test_fates_require_prediction_question() -> None:
    """只算上限、比较条件或按数值判卷的题目不能提交类型概率，也不能让类别占用编号列。"""
    study = _memory()
    q = study.questions[0]
    study.cells.columns["number"] = np.full(len(study.cells.cell), "1")
    for change in ({"start_days": ()}, {"repeat": "well"}, {"outcome": "number"}):
        question = replace(q, **change)
        with pytest.raises(InputError) as error:
            read_fates({}, replace(study, questions=(question,)), question, [])
        _both(error, "start_days")
    labels = study.cells.type.astype("U4")
    labels[3] = "cell"
    with pytest.raises(InputError) as error:
        read_fates(
            {"cell": ["a"], "A": [1]},
            replace(study, cells=replace(study.cells, type=labels)),
            q,
            [],
        )
    _both(error, "cell")


def test_missing_column_hint_and_fate_day(tmp_path: Path) -> None:
    """按配置取不到列或日期时列出原表可选项，错拼列名再给出拼写提示。"""
    for original, new, label, option in [
        ("well", "wel", "wel", "well"),
        ("[4, 6]", "[9]", "9.0", "6.0"),
    ]:
        with pytest.raises(InputError) as error:
            load_study(_files(tmp_path, _CONFIG + _QUESTION.replace(original, new)))
        _both(error, label, option)
        if label == "wel":
            assert "spelling" in error.value.en and "progress" in error.value.en


def test_duplicate_cell_before_features(tmp_path: Path) -> None:
    """两个文件都出现同名细胞时，优先提示修正谱系表里的编号。"""
    ids = _IDS.copy()
    ids[1] = ids[0]
    np.savez(tmp_path / "features.npz", cell=ids, values=_X)
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + _FEATURES + _QUESTION, _CSV.replace("c1,1", "c0,1")))
    _both(error, "cells.csv", "c0", "cell")
    assert "line 3" in error.value.en


@pytest.mark.parametrize(
    "setting",
    [
        "columns = 1",
        'columns = { cell = "id" }',
        'columns = { clone = "" }',
        "columns = { day = 2 }",
        'days = ["2"]',
        'days = { "2" = "2" }',
        'days = { "2" = false }',
        'days = { "2" = inf }',
        'days = { "" = 2 }',
        'missing = "NA"',
        "missing = [1]",
        'missing = [""]',
        'coordinates = "everything"',
        "coordinates = 1",
    ],
)
def test_mapping_settings(tmp_path: Path, setting: str) -> None:
    """配置本身有误时，应在读表之前指出字段和所在行。"""
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + setting + _QUESTION))
    _both(error, "study.toml", "4", setting.split()[0])


@pytest.mark.parametrize(
    "setting", ["columns = {}", "days = {}", "missing = []", 'coordinates = "all"']
)
def test_mapping_at_top_level(tmp_path: Path, setting: str) -> None:
    """题目段里的读表规则要移到研究顶层，示例也要给出正确的位置。"""
    with pytest.raises(InputError) as error:
        load_study(_files(tmp_path, _CONFIG + _QUESTION + setting))
    _both(error, setting.split()[0], "[[questions]]")


@pytest.mark.parametrize("marker", ["nan", "NaN", "NA", "N/A", "null", "None", "unassigned", "-1"])
def test_undeclared_missing(tmp_path: Path, marker: str) -> None:
    """只对未声明的可疑克隆报错，建议的配置要保留先前已经确认的缺失写法。"""
    csv = _CSV.replace("cell,clone", "cell,tag").replace("c2,,", f"c2,{marker},")
    config = _CONFIG + 'columns = {clone="tag"}\nmissing = ["empty"]\n'
    path = _files(tmp_path, config + _QUESTION, csv)
    with pytest.raises(InputError) as error:
        load_study(path)
    suggestion = f'missing = ["empty", "{marker}"]'
    _both(error, "cells.csv", "4", "tag", suggestion)
    path.write_text(config.replace('missing = ["empty"]', suggestion) + _QUESTION)
    assert load_study(path).cells.clone[2] == ""


def test_csv_aliases_and_days(tmp_path: Path) -> None:
    """列名映射支持只填部分列，漏写的日期要一次列全，缺失规则不能清空分支名。"""
    text = (
        _CSV.replace("day,type", "time,kind")
        .replace(",2,", ",Day 2,")
        .replace(",4,", ",Day 4,")
        .replace(",6,", ",Day 6,")
    )
    text = text.replace("Day 4,B,a", "Day 4,NA,a")
    config = (
        _CONFIG + 'columns = {day="time",type="kind"}\nmissing = ["NA","a"]\ndays = {"Day 2"=2}\n'
    )
    path = _files(tmp_path, config + _QUESTION, text)
    with pytest.raises(InputError) as error:
        load_study(path)
    _both(error, "cells.csv", "time", "days", "Day 4", "Day 6")
    path.write_text(config.replace('"Day 2"=2', '"Day 2"=2,"Day 4"=4,"Day 6"=6') + _QUESTION)
    cells = load_study(path).cells
    assert cells.day[4] == 4 and cells.day[5] == 6
    assert cells.type[4] == "" and cells.columns["well"][4] == "a"
