# 数据集

| 数据与复算 | 问题和结果 |
|---|---|
| [quickstart](quickstart/README.md) | [模拟克隆](../docs/specs/demos.md#quickstart)，两种输入 |
| [LARRY](larry/README.md) | [培养、移植和换环境](../docs/research/larry.md) |
| [CellTag-multi](celltag/README.md) | [早期表达](../docs/research/celltag.md)、[跨日近邻](../docs/research/mixing.md) |
| [STRACK](strack/README.md) | [造血干细胞培养](../docs/research/strack.md)、[概率与排序](../docs/research/metrics.md) |
| [Watermelon](watermelon/README.md) | [独立验证与技术检查](../docs/research/watermelon.md) |
| [iEP](iep/README.md) | [直接重编程的单支验证](../docs/research/iep.md) |
| [dose.py](dose.py) | [多测一个早期姐妹细胞能补回多少差距](../docs/research/dose.md) |
| [sister.py](sister.py) | [用姐妹方向和小网络预测命运比例](../docs/research/sister-network.md)，包括 [iEP](iep/README.md) 两个独立重复 |
| [FateMap](fatemap/README.md) | [耐药状态](../docs/research/fatemap.md) |

[换成自己的数据](../docs/guides/data.md) · [添加数据集](../docs/guides/dataset.md) · [提交答卷](../docs/guides/submit.md)

## 共用尺度的两项事后比较

- `python -m benches.scaling 数据名 制表目录 姐妹预测文件 输出目录`。在 LARRY、CellTag-multi、STRACK 和 iEP 上，按自带逻辑回归的规则逐细胞拟合，每个克隆等权，克隆内平均预测。两种缩放共用拟合和选参函数。内层按种子 0 打乱克隆，按位置轮流分三折，按克隆平方误差从 1000、100、10、1 中选正则强度，同分取靠前的一项。对照只把内外层训练折的逐维标准差换成各维加权方差均值的平方根。沿用姐妹网络的五种分折和配对重抽，从同一队列的 `SISTER-*-01/outputs/private/predictions.npz` 读取 A、B、E 的损失。双孔子集沿用全部克隆的留出预测。iEP 两个重复各自训练、重抽，再按克隆数合并。
- `python -m benches.dose 数据名 制表目录 输出目录 --shared`。沿用姐妹抽样和分折，在 LARRY、CellTag-multi、STRACK 和 Watermelon 的 component 群体中，用共用尺度分别在正则强度 30、100 下比较一个和两个细胞。

两项的 `summary.json` 都标记 `post_hoc: true`，逐克隆明细仅存入 `private/`。
