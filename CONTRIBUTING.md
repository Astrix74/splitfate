# 参与 splitfate

splitfate 用姐妹细胞的结局估计命运有多少可以从起点预测，再用同一批克隆给各个方法打分。可以从一套谱系数据、一种预测方法或一份能复现问题的小样本开始。

## 在本地运行

准备好 uv 和 Python 3.12 或更新版本，在源码根目录检查并运行[模拟克隆](benches/quickstart/README.md)。

```sh
uv sync --locked
uv run splitfate check benches/quickstart/study.toml
uv run splitfate run benches/quickstart/study.toml --no-learning-curve --view both --out out/clones
```

测试离线运行，只用 CPU。真实数据的测试从仓库里的汇总核对结果，不需要原始文件。完整复算见 [LARRY 实验说明](benches/larry/README.md#数据与复算)。

## 先改规格，再写测试，最后改实现

1. 读[四层架构](docs/architecture.md)，在[规格索引](docs/specs/README.md)找到负责的模块。写清预期和实际，给出最小反例。新增行为先定输入、输出和边界，更新规格。重要取舍写进[决策记录](docs/decisions/README.md)。
2. 列出可能的底层原因，用能区分它们的测试复现问题。保留原实现失败的证据，规格旁标出实际断言的测试函数名。没有断言写“未覆盖”。
3. 在问题源头修正，不按数据集或样例加特判，不放宽验收标准。先跑相关测试和直接受影响的调用者。并行工作各用一个工作副本，合并前请未参与实现的人复查。

修改模块或类的职责后，用 `uv run python tools/source_map.py` 更新[源码索引](docs/code/README.md)。

[添加数据集](docs/guides/dataset.md) · [接入已发表的方法](docs/guides/method.md) · [提交预测或模型](docs/guides/submit.md)

## 用测试守住哪些结果

- 每个克隆的预测必须来自训练时没见过它的模型。改变留出克隆的结局，它自己的预测应保持不变。任何方法都不能接触带条码的晚期细胞。
- 加入答卷不能改变评估克隆、起点上限和已有答卷的得分。成绩单列出所有答卷。文档中的数字取自程序输出或汇总文件。
- 每个文件、类型和函数用一两句中文说明用途和所在步骤。标识符用英文。对名称没说清的字段、常量和不直观的做法另作解释。

## 提交前检查

跑一次完整检查。演示要对照[验收标准](docs/specs/demos.md)，用新环境安装构建的 wheel 后重跑默认演示。网页用真实浏览器核对桌面和 390 像素窄屏、深浅色、离线显示、键盘操作、控制台错误和外部请求。

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run python tools/source_map.py --check
uv run pytest
uv build
```

用 `git diff --cached` 检查暂存内容。实验原始文件、逐细胞特征和命运表、逐克隆明细、个人信息与本机路径都不进仓库。提交说明采用 Conventional Commits，例如 `fix(cli): clear progress when input validation fails`。报告问题或提交改动时附上最小模拟样例、复现命令、预期与实际结果，以及尚未验证的部分。

改动通过 Pull Request 提交，自动测试通过后由维护者合并。
