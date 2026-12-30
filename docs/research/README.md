# 研究结果

## 1. 两孔姐妹细胞给出的上限，早期表达能达到多少？

给定起点后，两孔独立且可互换时，姐妹细胞的一致程度可以估计[起点上限](../method.md)。上限和得分要在同一批克隆上比较。

- [LARRY](larry.md) 比较分孔培养、移植和换环境，另有[已发表的 335 个测试细胞复算](larry-published.md)。
- [CellTag-multi](celltag.md) 和 [STRACK](strack.md#首次正式结果) 检验另两套造血实验。[FateMap](fatemap.md) 只有晚期观测，能估计重复性，不能评估早期预测。
- [五次抽样](sampling.md) 比较已发表的方法和游走。[双向近邻](mixing.md) 检查跨日坐标的影响。[概率和排序](metrics.md) 比较同一批预测在不同指标下的表现。

## 2. 多测一个早期姐妹细胞有帮助吗？

[一个与两个细胞的比较](dose.md)在三套造血实验中都有提高，在 [Watermelon](watermelon.md) 上重现。相同测序量的对照只在 CellTag-multi 和 STRACK 上做过。

## 3. 剩余差距来自哪里？

[按真实姐妹细胞的噪声模拟](hidden.md)表明，现有数据分不清剩余差距是否来自转录组之外。

## 4. 换模型能更准吗？

[固定配方的神经网络](network.md)没有明显超过逻辑回归。[姐妹网络](sister-network.md)在三套验证数据上都未显示出相对共用尺度逻辑回归的优势，其中 [iEP](iep.md) 只有一个晚期分支，只比较预测损失。

## 复核与写作

[与同行的比较](related.md) · [数据与复算](../../benches/README.md) · [锁定一次运行](../guides/record.md) · [论文初稿](manuscript.md) · [风险和核对](../review.md) · [后续计划](../roadmap.md) · [分数怎样读](../overview.md)
