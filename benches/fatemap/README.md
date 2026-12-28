# FateMap 数据与复算

[Goyal 等人](https://doi.org/10.1038/s41586-023-06342-8)的人类黑色素瘤研究。见[原定规则、结果和事后对照](../../docs/research/fatemap.md)。

## 数据来源、许可和已知问题

- [Figshare](https://doi.org/10.6084/m9.figshare.22798952.v1) 的 `Processed_All.zip` 按范围下载，核对成员 CRC 和[原文指纹](fetch.py)。逐行读取各样本的条码表，按细胞和 `BC50StarcodeD8` 分组。FM01 没有 UMI，按行数筛选，其他实验按不同 UMI 数筛选。再依[作者脚本](https://github.com/arjunrajlaboratory/FateMap_Goyal2023/tree/afbf29cc0288dcb10f33854b62ac24d17e8884af/plotScripts/FM01_to_FM05)跨两份培养排除多重命中的细胞编号。
- [GSE233766](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE233766) 的[逐文件指纹](geo.sha256)、样本对应、条码下限和[表达质控](barcodes.py)均在制表前核对。FM06 的条码下限仅见于[作者汇总脚本的注释](https://github.com/arjunrajlaboratory/FateMap_Goyal2023/blob/afbf29cc0288dcb10f33854b62ac24d17e8884af/plotScripts/FM01_to_FM05/FM010304_all_CloneStats_UMI.R)。未找到独立质控脚本，沿用同一细胞系 FM01 的上界，不能保证与原文逐细胞相同。[MIT 许可](https://github.com/arjunrajlaboratory/FateMap_Goyal2023/blob/afbf29cc0288dcb10f33854b62ac24d17e8884af/LICENSE)适用于代码，[Figshare 条目](https://api.figshare.com/v2/articles/22798952)未列数据许可，只发布汇总。

## 怎样复算

在仓库根目录运行，工作目录放在仓库外。只复算单项时，下载和制表加 `--experiment FM05`，计算加 `--only wm983b`。其他两项分别用 `FM01` 和 `wm989`、`FM06` 和 `untreated`。完整筛选表还需要 FM04。

```sh
uv sync --locked
work=$(mktemp -d)
uv run benches/fatemap/fetch.py --data "$work"
uv run benches/fatemap/prepare.py --data "$work"
uv run benches/fatemap/run.py --data "$work" --out "$work/results"
```

FM06 的 VCAM1 没有变异，通用检查可指定 `--question fate`。`run.py` 在没有变异时保留空值和原因。两种参考口径分别见 `sensitivity` 的 `no_qualifying_barcode` 和 `no_reads`。其中 `profile` 用全部质控后细胞，`composition` 只用成对克隆，按 `cultures` 顺序列出克隆等权和细胞等权的占比。`total_variation` 为各类克隆平均占比差的绝对值之和的一半。`alternatives` 列出其余分类，`seed_range` 按种子顺序记录上限，仅用有变异的重复求范围。

### 耗时和指纹

macOS 上用 Python 3.12.13 分实验运行，从已下载的文件开始，含启动、指纹核对和读写。[实测记录](results/reproduction.tsv)中时间为墙钟秒数，内存为 `/usr/bin/time -l` 测得的单进程峰值常驻内存（MiB）。原实验两次制表和两次汇总分别逐字节一致。耗时沿用原实验记录，指纹对应格式转换后的汇总。

| 实验 | 制表秒数 | 制表峰值 | 计算秒数 | 计算峰值 |
|---|---:|---:|---:|---:|
| FM01 | 14.23 | 2709.5 | 9.27 | 311.2 |
| FM05 | 21.12 | 4137.3 | 22.47 | 411.5 |
| FM06 | 15.19 | 2801.8 | 14.86 | 353.3 |

三份研究汇总已重新生成，筛选表沿用原文件。可用以下 SHA-256 核对。

```text
ef31f331ad31dba3f8f79f40223a0efe05084ea402386c7716f569cc88a63f9b  results/screening.json
96c4a1537810f097ae05b4b0d97bf1cf32ab99a3a639bc63d231f38b3a6751ba  results/untreated.json
3dec009ff4c759655dcb027a39f732579011e607de6bc7acb63a413bd4cc83cd  results/wm983b.json
84d9fe8861628a08ac5f466e8389c4cecc5f06f412f75a173926f890d1d23214  results/wm989.json
```
