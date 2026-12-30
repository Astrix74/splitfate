# 更新记录

## [0.1.0](https://github.com/Astrix74/splitfate/releases/tag/v0.1.0)（2026-12-30）

首个版本。用谱系追踪数据估计细胞命运能被预测到什么程度，再在同一批克隆上给各种方法打分。需要 Python 3.12 或更新版本。

### 建立研究

- `splitfate init` 从 h5ad 或 CSV 生成并检查研究配置，支持指定列名、采样日和缺失写法。坐标可能泄漏结局信息时会提醒。
- `splitfate export` 把研究导出为标准文件，供独立的方法脚本读取。
- 研究可以来自每行一个细胞的谱系表、AnnData 对象，或已按克隆汇总的结局表。同一研究可以同时考察成熟类型、成熟进度和不同培养条件，每个采样日各出一道题。
- 打分前检查姐妹细胞是否更相似、测序文库是否异常、不同祖先是否共用条码。遇到严重问题时停止打分。

### 估计上限和打分

- 用独立分支的重复结局估计起点上限。按克隆留出预测，报告每份答卷的得分、离上限的差距和按克隆重抽样得到的 95% 误差范围。
- 内置线性模型、随机森林和随机游走。加 `--shared-scale` 时多比较一份各列共用尺度的线性模型，适合主成分等单位相同的特征。
- 接受 Python 模型、逐克隆预测表和逐细胞命运表。`--model` 加载外部模型，`split --folds` 导出各折的训练和预测数组。
- 成绩单可在终端或离线网页里看，支持中文和英文，另存 JSON 汇总和逐克隆 CSV。`figure` 从保存的结果生成论文插图。
- `splitfate demo` 离线运行模拟克隆，核对标准答案。

### 数据和研究

- 收录 LARRY、CellTag-multi、STRACK、iEP 重编程、Watermelon 肺癌细胞和 FateMap 黑色素瘤细胞的汇总结果与复算步骤，见[数据集说明](benches/README.md)。
- 提供 CellRank、CoSpar 和最优传输的[独立脚本](methods/README.md)。
- 完成[神经网络与逻辑回归的比较](docs/research/network.md)、[姐妹网络](docs/research/sister-network.md)、[多测一个早期细胞](docs/research/dose.md)和[剩余差距来源](docs/research/hidden.md)四项研究。每页写明哪些规则先于结果定下。
- [中英文论文初稿](docs/research/manuscript.md)的数字和图由结果文件生成。
