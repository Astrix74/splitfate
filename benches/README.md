# 数据集和研究程序

每个数据目录都有下载、制表和判卷脚本，`results/` 只放汇总。原始文件、逐细胞和逐克隆数据留在本机。

## 数据集

| 数据与复算 | 问题和结果 |
|---|---|
| [quickstart](quickstart/README.md) | [模拟克隆](../docs/specs/demos.md#quickstart)，两种输入 |
| [LARRY](larry/README.md) | [培养、移植和换环境](../docs/research/larry.md) |
| [CellTag-multi](celltag/README.md) | [早期表达](../docs/research/celltag.md)、[跨日近邻](../docs/research/mixing.md) |
| [STRACK](strack/README.md) | [造血干细胞培养](../docs/research/strack.md)、[概率与排序](../docs/research/metrics.md) |
| [Watermelon](watermelon/README.md) | [独立验证与技术检查](../docs/research/watermelon.md) |
| [iEP](iep/README.md) | [直接重编程的单支验证](../docs/research/iep.md) |
| [FateMap](fatemap/README.md) | [耐药状态](../docs/research/fatemap.md) |

[换成自己的数据](../docs/guides/data.md) · [添加数据集](../docs/guides/dataset.md) · [提交答卷](../docs/guides/submit.md)

## 每份结果由哪条命令生成

先按上表的说明下载和制表，再从仓库根目录运行。**工作目录**指含 `culture/study.toml` 的文件夹，**制表目录**指其中的 `culture`（Watermelon 为 `component` 或 `strict`，iEP 为含 `r1`、`r2` 的文件夹）。命令中的“数据”写 larry、celltag、strack、iep 或 watermelon。

**直接写进 `results/` 的研究。**

| 结果 | 命令 |
|---|---|
| LARRY 的 `culture`、`transplant`、`cytokines` | `python benches/larry/run.py` |
| CellTag-multi、STRACK 的 `culture` | `python benches/celltag/run.py --data 工作目录`，`python benches/strack/run.py --data 工作目录` |
| `methods` | 先算[三种方法的命运表](../docs/guides/method.md)。LARRY 用 `python benches/larry/run.py --study methods`，CellTag-multi 在上一行加 `--fates 命运表目录` |
| `sampling` | `python benches/sampling.py 数据 --data 工作目录 --fates 五次命运表目录` |
| `network` | `python benches/network.py 数据 --data 工作目录` |
| LARRY 的 `published` | `python benches/larry/published.py score --data 下载目录`，[步骤](../docs/research/larry-published.md) |
| FateMap 的 `wm989`、`wm983b`、`untreated`、`screening` | `python benches/fatemap/run.py --data 工作目录 --out 结果目录`。`reproduction` 是手工记录的耗时 |

**写到输出目录的研究。** 程序写出 `summary.json`，核对后按下表的名称存进 `results/`。逐克隆预测留在输出目录的 `private/`。

| 结果 | 命令 |
|---|---|
| `dose` | `python -m benches.dose 数据 制表目录 输出目录`。Watermelon 用 `component`，换成 `strict` 得到 `dose_strict` |
| `dose_depth` | `dose` 的命令加 `--raw 原始文件目录`，只有 CellTag-multi 和 STRACK |
| `dose_shared` | `dose` 的命令加 `--shared` |
| `hidden` | `python -m benches.hidden 数据 制表目录 输出目录` |
| `hidden_narrow` | `hidden` 的命令加 `--width 5 --repeats 300 --worlds high:0 high:0.25 high:0.5 high:0.75` |
| STRACK 的 `hidden_repeats` | `hidden` 的命令加 `--repeats 1000 --worlds high:0 high:0.25 high:0.5` |
| `sister` | `python -m benches.sister 数据 制表目录 输出目录` |
| LARRY 的 `contrastive` | `uv run --with torch==2.16.0 python -m benches.contrastive 制表目录 姐妹预测文件 输出目录 --jobs 3`。PyTorch 只在这条命令里临时安装。每完成一折就存盘，可以续跑，改过程序后要换新的输出目录 |
| `scaling` | `python -m benches.scaling 数据 制表目录 姐妹预测文件 输出目录`，姐妹预测文件是 `sister` 输出的 `private/predictions.npz` |
| `shared_scale` | `splitfate run 制表目录/study.toml --question fate --shared-scale --no-walk --no-learning-curve --out 输出目录`，取其中的 `study.json` |
| `shared_scale_early` | 同上，先把 `study.toml` 的 `features` 改为只用早期细胞的坐标，LARRY 为 `features_day2.npz`，另两套为 `features_early.npz` |

`dose_shared`、`scaling` 和两份 `shared_scale` 是看过主要结果后追加的比较，方法见[姐妹网络](../docs/research/sister-network.md#只换缩放的事后比较)和[多测一个细胞](../docs/research/dose.md)。论文引用了哪些量见[论文的数字来源](../docs/research/manuscript.md#数字从哪里来)。

**核对姐妹网络。** `python -m benches.recheck 数据 制表目录 姐妹预测文件` 另行实现读表、分折、选参和拟合，与正式预测逐克隆比较，相差超过 1e-6 就报错。iEP 加 `--iep-table 作者原表`。

新增结果时在这里登记命令，并用[记录器](../docs/guides/record.md)锁定运行。测试会检查 `results/` 里的每个文件都在表中。
