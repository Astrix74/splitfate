"""用可精确表示的极不平衡类别触发分母消去，防止修正时替换最初的锁定测试。"""

import numpy as np
import pytest

from benches.reliability import audit


@pytest.mark.parametrize("exponent", [15, 40, 53, 60])
@pytest.mark.parametrize("n", [2, 300])
def test_rare_probabilities(exponent: int, n: int) -> None:
    """克隆均值全相同时 U 为零，某个孔与预测相同时分差恰为零。"""
    d = 2.0 ** (-exponent)
    p = np.tile([[1 - d, d], [1, 0]], (n, 1, 1))
    f = np.tile([1.0, 0], (n, 1))
    for x in (p, p[:, ::-1], p[:, :, ::-1]):
        y = f if x[0, 1, 0] >= 0.5 else f[:, ::-1]
        result = audit(x, {"logistic": y}, 0)
        model = result["models"]["logistic"]
        assert result["T"]["estimate"] == pytest.approx(d * (1 - d / 2), rel=1e-10, abs=0)
        for key in (result["R"], model["score"]):
            assert key["estimate"] == pytest.approx(-d / (2 - d), abs=1e-10)
        assert model["gap"]["estimate"] == 0.0
        assert result["U"]["estimate"] == pytest.approx(0.0, abs=1e-10)
        assert model["threshold"]["estimate"] == 0.0


def test_probability_range() -> None:
    """总和的舍入容差不能放宽各概率的合法取值。"""
    p = np.repeat(np.eye(2)[:, None, :], 2, axis=1)
    with pytest.raises(ValueError):
        audit(p, {"logistic": np.tile([1.0 + 1e-11, 0.0], (2, 1))}, 0)
    d = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError):
        audit(np.tile([[1.0, d], [1.0, 0]], (2, 1, 1)), {"logistic": np.eye(2)}, 0)
