"""用合成克隆核对四臂预测、按克隆计分、删组重训和判据。"""

from dataclasses import replace

import numpy as np
import pytest

from benches.cohort import Cohort
from benches.dose import predict, repeated
from benches.dose_report import change, decisions, losses, summarize
from benches.observations import design, evaluation
from benches.refit import delete_groups, jackknife


def synthetic(n: int = 50, *, single: bool = False) -> Cohort:
    """制造独立可变答案和两细胞早期观测，排除答案改变入选资格的情形。"""
    rng = np.random.default_rng(66)
    xs = tuple(rng.normal(size=(2,5)) for _ in range(n))
    y = rng.multinomial(2, [.2, .5, .3], (n, 2))
    y[::4, 1] = 0
    return Cohort(np.arange(n).astype(str), xs, (np.array(["s","s"]),)*n,
                  y[:,:1] if single else y, ("a","b","c"), ("a",) if single else ("a","b"))


@pytest.mark.parametrize("single", [False, True])
def test_dose_holdout(single: bool) -> None:
    """替换留出答案不能改变自身的九个预测，跨折训练仍能感知替换。"""
    c = synthetic(single=single)
    v = design(c,rounds=1,draws=1)[0]
    y = c.counts.copy()
    own = np.flatnonzero(evaluation(c))[0]
    y[own] = [0,0,4]
    d = replace(c,counts=y)
    f = predict(c,v)
    g = predict(d,design(d,rounds=1,draws=1)[0])
    assert set(f) == {"A","B","C","D","A_B","A_D","B_A","A_second","A_mean"}
    held = v.fold[evaluation(c)] == v.fold[own]
    for name in f:
        assert np.array_equal(f[name][held],g[name][held])
        assert not np.allclose(f[name][~held],g[name][~held])
        assert np.allclose(f[name].sum(1),1)
        assert np.all(f[name] >= 0)
    assert np.array_equal(f["A"],f["C"])
    assert np.array_equal((f["A"]+f["A_second"])/2,f["A_mean"])


def test_dose_duplicate() -> None:
    """注入有意偏差，逐个观测的 C 核对必须发现异常。"""
    c=synthetic()
    plans=design(c,rounds=1,draws=1)
    f=repeated(c,plans)
    altered=f["C"].copy()
    altered[0,0]=[.1,.2,.7]
    with pytest.raises(ValueError, match="重复"):
        summarize(c,{**f,"C":altered},draws=100)
    with pytest.raises(ValueError):
        losses(c.targets[c.paired],np.full_like(altered,np.nan))
    with pytest.raises(ValueError):
        losses(c.targets[c.paired],altered[:,:,:2])


def test_prediction_average() -> None:
    """对称地比较随机单个预测和两个预测的均值，恒等式逐克隆成立。"""
    c = synthetic()
    f = repeated(c, design(c,rounds=1,draws=2))
    summary=summarize(c,f,draws=100)
    z=c.targets[c.paired]
    one=(losses(z,f["A"])+losses(z,f["A_second"]))/2
    both=losses(z,f["A_mean"])
    diff=((f["A"]-f["A_second"])**2).sum(-1)/4
    assert np.allclose(one-both,diff,rtol=0,atol=1e-14)
    assert summary["identity_error"] < 1e-14
    assert summary["changes"]["symmetry"]["estimate"] == pytest.approx(diff.mean()/summary["T"])


def test_dose_estimand() -> None:
    """通过显式枚举不同克隆和所有标签，核对先平均损失再等权计分的顺序。"""
    c=synthetic()
    f=repeated(c,design(c,rounds=2,draws=2))
    out=summarize(c,f,draws=200)
    p=c.take(c.paired).proportions()
    z=p.mean(1)
    t=np.mean([1-u@v for i,u in enumerate(z) for j,v in enumerate(z) if i!=j])
    eye=np.eye(z.shape[-1])
    actual={}
    for name,values in f.items():
        ls=np.array([[sum(u[k]*np.sum((v-eye[k])**2) for k in range(len(u)))
                    for u,v in zip(z,row,strict=True)] for row in values])
        actual[name]=ls.mean()
        assert out["models"][name]["loss"]["estimate"]==pytest.approx(ls.mean())
        assert out["models"][name]["score"]["estimate"]==pytest.approx(1-ls.mean()/t)
        assert len(out["models"][name]["per_draw"])==4
    assert out["T"]==pytest.approx(t)
    assert out["R"]==pytest.approx(1-(1-(p[:,0]*p[:,1]).sum(1)).mean()/t)
    for ref in ("A","D"):
        item=out["changes"]["B-"+ref]
        assert item["estimate"]==pytest.approx((actual[ref]-actual["B"])/t)
        assert item["valid"]==200
        assert item["alpha"]==pytest.approx(.05/6)
        assert item["estimate"]==pytest.approx(change(z,f["B"],f[ref]))
    assert out["n"]==c.paired.sum()
    assert out["duplicate_error"]==0


def test_dose_one_branch() -> None:
    """一支的差值仍可求，不能给出上限、绝对得分或差距。"""
    c=synthetic(single=True)
    f=repeated(c,design(c,rounds=1,draws=1))
    out=summarize(c,f,draws=100)
    assert out["n"]==len(c.ids) and "R" not in out
    assert "score" not in out["models"]["A"] and "gap" not in out["models"]["B"]
    assert out["changes"]["B-A"]["estimate"]==pytest.approx(change(c.targets,f["B"],f["A"]))


def test_dose_refit() -> None:
    """删去整组后由独立一次拟合复核前一组结果，重训分差进入删组标准误。"""
    c=synthetic()
    plans=design(c,rounds=1,draws=1,groups=5)
    f=repeated(c,plans)
    y=c.targets[c.paired]
    changes=delete_groups(c,plans,groups=5)
    another=predict(c,plans[0],drop=0)
    keep=c.paired & (plans[0].deletion!=0)
    assert set(another)=={"A","B","D"}
    assert changes.shape==(5,2)
    assert changes[0,0]==pytest.approx(change(c.targets[keep],another["B"][None],another["A"][None]))
    item=jackknife(change(y,f["B"],f["A"]),changes[:,0],6)
    assert item["se"]==pytest.approx(np.std(changes[:,0])*2)
    assert item["family_low"]<=item["low"]<=item["estimate"]<=item["high"]<=item["family_high"]
    with pytest.raises(ValueError):
        jackknife(0,np.array([0,np.nan,1]),6)


def test_dose_gate() -> None:
    """两个校正区间都须支持方向，未显著不能充当精确排除。"""
    fixed={"estimate":.021,"family_low":.001,"family_high":.05,"valid":10000}
    no={**fixed,"family_low":-.01}
    small={**no,"estimate":.005,"family_high":.019999}
    a={"B-A":fixed,"B-D":fixed}
    assert decisions(a,a,10000)=="support"
    assert decisions(a,{**a,"B-D":no},10000)=="uncertain"
    assert decisions({**a,"B-A":no},a,10000)=="uncertain"
    assert decisions({**a,"B-A":small},{**a,"B-A":small},10000)=="exclude"
    assert decisions({**a,"B-A":{**small,"family_high":.02}},{**a,"B-A":small},10000)=="uncertain"
    assert decisions({**a,"B-A":{**fixed,"valid":9899}},a,10000)=="uncertain"
