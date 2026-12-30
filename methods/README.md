# 已发表的方法

| 脚本 | 输入如何变成命运概率 |
|---|---|
| [最优传输](transport.py) | 在采样日之间匹配细胞 |
| [CellRank](run_cellrank.py) | 在跨日匹配上加入同日近邻 |
| [CoSpar](run_cospar.py) | 仅用细胞状态估计转移 |

[共用入口](common.py) · [运行脚本和添加方法](../docs/guides/method.md) · [交表或交模型](../docs/guides/submit.md) · [两条赛道](../docs/specs/models.md)

[在 LARRY 上的比较](../docs/research/larry.md) · [在 CellTag-multi 上的比较](../docs/research/celltag.md)

## Waddington-OT

[适配器](run_wot.py)调用[作者的非平衡最优传输](https://doi.org/10.1016/j.cell.2019.01.006)及 [wot 1.0.8.post2](https://pypi.org/project/wot/1.0.8.post2/)，沿用共用坐标和抽样，排除带条码的晚期细胞。相邻日期之间计算运输矩阵，从最后一个有终点的日期向前传递各类概率，途中已到终点的细胞固定为对应类别。
[合成测试](../tests/benches/test_wot.py)核对输入隔离、行列对齐和收敛检查。该适配器未参加[五次抽样比较](../docs/research/sampling.md)。[LARRY 的 335 个测试细胞复算](../docs/research/larry-published.md)使用已发表的固定预测。
