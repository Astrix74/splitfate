# 怎样锁定一次运行

[记录器](../../tools/record_run.py)把方案、代码和环境保存在独立目录，按文件记录输入和输出的 SHA-256。它提供本地复核依据，不能证明公开注册或时间戳的真实性。

## 运行与核验

在仓库根目录为每次运行选一个新编号。下面用一条只写 Python 版本的命令演示，实际研究应换成自己的方案、输入和命令。

```sh
python tools/record_run.py example-01 --protocol docs/guides/record.md \
  --input pyproject.toml -- @python -c \
  'import pathlib, sys; pathlib.Path(sys.argv[1], "version.txt").write_text(sys.version)' @out
python tools/record_run.py example-01 --verify
```

默认目录是 `out/persistent/runs/编号`。自选目录时，运行和核验都加 `--runs 目录`。每份外部输入用一个 `--input` 登记，目录会递归记录文件。输入原件留在原处，复核时仍须能按原路径读取。

双横线后是研究命令，工作目录为 `snapshot/`。用 `@python` 调用记录器的解释器，用 `@out` 指向本次的 `outputs/`，用 `@root` 定位原仓库中的输入。研究脚本从快照运行。外部输入应同时在双横线前登记、在研究命令中传给脚本。

## 保存和复用规则

- **RUN-01** 在一次性目录中保存方案 `protocol.md`、源码与配置快照和 `lock.json`。锁文件记录指纹、命令、解释器、依赖、线程设置和 UTC 时间。种子写在方案或脚本里。原始数据、逐细胞和逐克隆明细不进源码。见 `test_sealed_run`。
- **RUN-02** `run.log` 保存标准输出和错误，`status.json` 记录退出码、耗时、CPU 秒和峰值常驻内存。失败产物只供排错。中断后若状态仍是 `running`，先确认进程是否结束。重做用新编号，保留原记录。见 `test_failed_run`。
- **RUN-03** 没有非空输出、登记输入或锁定文件发生变化时拒收。复用前执行 `--verify`，检查成功状态和锁文件、快照、输入、输出的指纹。文件增删、截断或改写都须查明原因。见 `test_changed_product`。
- **RUN-04** 快照包含 Watermelon 适配器读取的[技术复核清单](../../benches/watermelon/review.json)，不自动收录其他工作目录中的 JSON。见 `test_review_snapshot`。
- **RUN-05** 快照还包含 iEP 的[公开输入指纹表](../../benches/iep/sources.json)，不包含行级原件。见 `test_iep_snapshot`。
