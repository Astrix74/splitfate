# 独立核对 LARRY 已发表的 335 个测试细胞

[复算汇总](../../benches/larry/results/published.json)显示，WOT 和 FateID 的相关系数与 AUROC 均能复现论文报告值。四份固定预测的八个指标都与作者笔记本一致。平滑参照的相关系数为 0.4854，论文报告 0.487，差异超过三位小数的舍入范围。这里核对历史报告，不能用于选模型。

## 问题与出处

按 [Weinreb 等，Science 2020，图 5c–d](https://pmc.ncbi.nlm.nih.gov/articles/PMC7608074/) 和 [Yeo 等，Nature Communications 2021，图 2e–g](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163769/) 的定义，从公开固定预测和结局表，能否重建两个方法的 Pearson 相关系数与 AUROC？另查 PBA 和作者的留出克隆平滑参照。作者的[分析笔记本，执行格 11–13](https://github.com/gifford-lab/prescient-analysis/blob/6696054f863ab72bd1984ca91cd4bf85cb8e7b27/notebooks/03d-weinreb2020-fate-results.ipynb)是筛选、标签和未舍入数值的依据。该笔记本未包含原始输入。

[第三方 scDiffEq 的 LARRY 数据档案](https://github.com/scDiffEq/LARRY-dataset/tree/3966ea5ee85057a4bb9b19e6f2e21d95ee5304be)提供[掩码与预测](https://github.com/scDiffEq/LARRY-dataset/tree/3966ea5ee85057a4bb9b19e6f2e21d95ee5304be/assets/files/Figure5_Weinreb2020)、[结局矩阵与列名](https://github.com/scDiffEq/LARRY-dataset/tree/3966ea5ee85057a4bb9b19e6f2e21d95ee5304be/fate_bias_files)和[读取说明](https://github.com/scDiffEq/LARRY-dataset/blob/3966ea5ee85057a4bb9b19e6f2e21d95ee5304be/larry/tasks/fate_prediction/_weinreb_test_set.py)。仓库标注 [MIT 软件许可](https://github.com/scDiffEq/LARRY-dataset/blob/3966ea5ee85057a4bb9b19e6f2e21d95ee5304be/LICENSE)，原始实验的[数据页](https://github.com/AllonKleinLab/paper-data/blob/d8c4a6a3d13678869377f8ea4dda1d2c3f0771c1/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation/README.md)没有另列数据许可。只在本地核对公开材料。本项目仅分发独立写成的代码、校验值和汇总，不分发原始数组。上述来源均于 2026-12-29 访问。

## 规格

1. 在[输入清单](../../benches/larry/published.toml)中固定提交、文件 SHA-256、预期样本数和外部报告值。先做体检。按文件指纹、掩码形状和类型、结局矩阵的列名与非负有限数核对输入。固定输入只用数字数组，禁用 pickle。不下载表达矩阵，不运行同行代码或模型。所有方法均须覆盖全部测试细胞，缺失、非有限或无变异则拒绝。见 `test_published_integrity`、`test_published_invalid`。
2. 对全表先取第 2 天，再取中性粒和单核分化路线上的细胞。早期标记与结局矩阵按第 2 天位置读取，作者保留的另一半标记和预测按第 2 天路线内位置读取。保留早期、未被作者的 heldout_mask 标记、且中性粒与单核后代之和大于零的细胞。逐步报告数量，不按模型增删。见 `test_published_alignment`。
3. 结局为中性粒占中性粒与单核后代总数的比例。每个早期细胞一票，同克隆多个细胞不合并。用 Pearson 相关系数比较预测与比例，用 AUROC 比较比例严格大于一半和其余细胞。预测同分各计半次。PBA、WOT、FateID 和留出克隆平滑参照均报告。原论文未给出这些固定预测的抽样区间。本次仅核算算术，无总体外推、抽样检验、效应阈值、分折、随机种子或选参。不得将 335 个细胞视为 335 个独立克隆。见 `test_published_threshold_and_ties`。
4. 复算一次，两种算法相互核验。主计算显式中心化并枚举正负对。另用 SciPy 与 scikit-learn 复查，绝对差不得超过 1e-12。核对笔记本八个数字时也用 1e-12。要求精确选出 335 个细胞，逐项记录与论文三位小数比较时是否在 0.0005 内。首要核对是 Yeo 正文 WOT、FateID 两项各自的两个指标。额外核对平滑参照和 Weinreb 正文三个方法相关系数都低于 0.26、参照舍入到一位为 0.5。必须保留差异，不能以修改范围、调换预测、剔除样本或放宽容差求一致。见 `test_published_references`。
5. 公开下载只取该版本所列十份小文件，总体不足 5 MB。单文件最多两次下载请求，任一指纹不符即停。运行中断时重新核对指纹，保留失败记录，重新编号。若所用文件无法证实或没有复算出论文数值，就标记相应结果未验证。

## 复算

在仓库根目录运行。第一步需要访问公开源，第二步离线执行。原始文件只保存在不进版本库的目录。

```sh
uv run --locked python benches/larry/published.py fetch --data out/published335
uv run --locked python benches/larry/published.py score --data out/published335
```

完整复算仅证明从第三方存档的固定输出可以重建这些数字，无法审计原始训练或证明该副本就是作者当年的文件。外部结果不进入本项目的按克隆留出榜单。该参照使用留出克隆平滑结果，与两孔等权的结局重复性估计含义不同。
