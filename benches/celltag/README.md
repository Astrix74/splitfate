# CellTag-multi 数据与复算

[研究设计和结果](../../docs/research/celltag.md) · [双向近邻对照](../../docs/research/mixing.md)

## 数据来源与许可

- [克隆表所在仓库的固定版本](https://github.com/morris-lab/CellTag-multi-2023/tree/dc6da79353c59ec4947dea3ddfcda7c53d9cc85e)未找到许可证文件或克隆表单独的许可说明。
- [GSE216606](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE216606) 的系列和九个样本记录未注明数据许可证。
- [Kunal Jindal，LSK - CCE objects，2024，版本 1](https://doi.org/10.6084/m9.figshare.26367055.v1) 的 [DataCite 登记](https://api.datacite.org/dois/10.6084/m9.figshare.26367055.v1)标为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，[Figshare 条目 API](https://api.figshare.com/v2/articles/26367055) 的许可字段为空。这里只取细胞注释，合并上述两类后用于体检核对和随机游走。

引用数据请注明 [Jindal 等，Nature Biotechnology，2024](https://doi.org/10.1038/s41587-023-01931-4) 和以上来源。仓库只提供脚本、配置、指纹和汇总。原始数据、逐细胞派生文件和逐克隆明细留在本机。代码采用 [Apache-2.0](../../LICENSE)。


## 文库如何对应

[GEO 的样本记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE216606)把前四个第 5 天文库归为第一份，后四个归为第二份。[制表脚本](prepare.py)去掉单库细胞条码末尾的 `-1`，分别与克隆表各样本的条码序列求交集。指定样本的重合数必须等于下表且严格高于其余各样本，否则停止。合表用样本、序列和尾号一起定位，同一序列可以出现在不同文库。

| GEO | 克隆表样本 | 尾号 | 重合数 / 克隆表 RNA 行数 | 其余样本最大重合数 |
|---|---|---:|---:|---:|
| d2_5 | d2_5 | 1 | 2409 / 2409 | 17 |
| d5_1 | d5r1 | 1 | 4953 / 4959 | 21 |
| d5_2 | d5r1 | 2 | 4108 / 4120 | 17 |
| d5_3 | d5r1 | 3 | 3794 / 3800 | 16 |
| d5_4 | d5r1 | 4 | 4331 / 4336 | 20 |
| d5_5 | d5r2 | 1 | 4008 / 4021 | 17 |
| d5_6 | d5r2 | 2 | 4258 / 4265 | 16 |
| d5_7 | d5r2 | 3 | 4693 / 4699 | 20 |
| d5_8 | d5r2 | 4 | 4826 / 4832 | 20 |

三份公开数据的细胞名单有几处差异。

- 克隆表共 44,349 行，其中 37,441 个 RNA 细胞来自 5,973 个克隆，与[论文正文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11180607/)一致。ATAC 有 6,908 个不同的细胞编号，正文写的是 6,098 个。两边都是 3,012 个 ATAC 克隆，细胞数差异原因未查明，不影响 RNA 题。
- 第 5 天有 61 条 RNA 克隆记录在对应的 GEO 过滤矩阵里找不到，原因未查明。其中 53 行是 `uns`，6 行是 `Unk_2`，另有 1 行 MPP 和 1 行 MEP。对齐后剩下 5,970 个克隆，未保留的三个克隆都只有 `uns`。
- 作者注释中第 2.5 天有 5,161 个 RNA 细胞，第 5 天有 56,534 个，和论文质控后的数量相同。33 个有注释的 RNA 细胞未在 GEO 矩阵中找到，与前述 61 行重合 14 行。

只纳入有表达矩阵的细胞，不推测缺失的表达量。七类成熟结局全部保留，缺少的两条未成熟记录都来自没有早期 RNA 观测的克隆。把这两条加回单算十类结局的全部成对上限，变化小于 0.01 分，评估克隆不变。

## 怎样复算

在仓库根目录运行，工作目录放在仓库外。按锁文件安装的开发环境包含读 HDF5 的 h5py，三条命令共用同一个目录。

```sh
uv sync --locked
work=$(mktemp -d)
uv run python benches/celltag/fetch.py --data "$work"
uv run python benches/celltag/prepare.py --data "$work"
uv run python benches/celltag/run.py --data "$work"
```

[下载脚本](fetch.py)取克隆表、九个 GEO 表达矩阵和一份 Figshare 注释，合计约 561 MiB。若已有原文件，可在下载前创建 `"$work/raw"`，按脚本中的文件名放进去，克隆表命名为 `clones.csv`。下载时逐文件核对 SHA-256，只下载缺少或校验失败的文件。网络中断时最多尝试六次，保留 `.part` 文件。重新运行同一命令即可续传，服务器不支持续传时会从头下载。制表前再校验一遍，任何指纹不符都会停止。

[制表脚本](prepare.py)写出 `"$work/culture/study.toml"` 和 `"$work/culture/data/"` 下约 64 MiB 的谱系表和两套坐标。正式坐标保存在 `features.npz`，只用早期细胞建立的坐标保存在 `features_early.npz`。只做体检可运行 `uv run splitfate check "$work/culture/study.toml"`。

[判卷脚本](run.py)先体检，通过后才替换 [results/culture.json](results/culture.json)。汇总含制表产物的指纹、软件版本、训练设置、各份答卷和学习曲线，1 表示 100 分。两项对照只重跑主问题，不重复计算学习曲线。结果分别写入 `sensitivity.early_only` 和 `sensitivity.day_shift`。逐克隆明细随临时目录清除。若还要复算已发表的方法，请保留工作目录。

在 Apple M1 Pro、Python 3.12.13 上复用已核验的原文件，按顺序运行。用 `/usr/bin/time -l` 测得制表用时 83 秒，最大常驻内存 5.87 GiB。两道正式题连同学习曲线和两项对照共用时 10 分 47 秒，最大常驻内存 0.55 GiB。其中早期坐标对照用时 72.5 秒，游走诊断用时 74.2 秒。加入对照前后，谱系表、正式坐标和汇总中原有的两道题逐字节一致。

### 复算已发表的方法

以下比较只判主问题 `fate`。依次运行三个独立脚本，使用各自的默认参数，抽样种子为 0。每种方法和随机游走都从 47,813 个可用细胞里取同一批 9,000 个，保留全部有克隆编号的早期细胞。带编号的晚期细胞只供体检和判卷。抽样及校准步骤见[方法说明](../../methods/README.md)。

```sh
study="$work/culture/study.toml"
fates="$work/fates"
uv run splitfate check "$study" --question fate
uv run methods/run_cellrank.py "$study" --question fate --max-cells 9000 --out "$fates/cellrank.csv"
uv run methods/run_cospar.py "$study" --question fate --max-cells 9000 --out "$fates/cospar.csv"
uv run methods/transport.py "$study" --question fate --max-cells 9000 --out "$fates/transport.csv"
uv run python benches/celltag/run.py --data "$work" --fates "$fates"
```

指定 `--fates` 时，[判卷脚本](run.py)只写 [results/methods.json](results/methods.json)。它保留校准前后的全部答卷，`versus_raw_walk` 给出各方法直接使用时相对未校准游走的配对分差。研究记录中的坐标对照仍用全部可用细胞。核对汇总后可删除本次新建的工作目录。
