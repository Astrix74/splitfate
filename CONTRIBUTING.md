# 参与 splitfate

splitfate 用姐妹细胞的结局估计命运有多少可以从起点预测，再用同一批克隆给各个方法打分。可以从一套谱系数据、一种预测方法或一份能复现问题的小样本开始。

## 在本地运行

准备好 uv 和 Python 3.12 或更新版本，在源码根目录检查并运行[模拟克隆](benches/quickstart/README.md)。

```sh
uv sync --locked
uv run splitfate check benches/quickstart/study.toml
uv run splitfate run benches/quickstart/study.toml --no-learning-curve --html --out out/clones
```

测试离线运行，只用 CPU。真实数据的测试从仓库里的汇总核对结果，不需要原始文件。完整复算见 [LARRY 实验说明](benches/larry/README.md#数据与复算)。

## 改动放在哪里

- **新数据集**放进 [`benches/`](benches/README.md)。写清哪些细胞来自同一祖先，哪些条件相同，分开后各份能否独立生长。先体检再计分。数据修正写在该数据集的整理脚本里，核对原始文件指纹后才应用。题库脚本只从 `splitfate` 顶层使用公开接口。
- **已发表的方法**放进 [`methods/`](methods/README.md#加入一个新方法)。用独立脚本固定依赖和参数，注明出处和许可证。通过公共入口读取允许使用的细胞，输出逐细胞命运概率。只想在本地试模型时，见[提交答卷](README.md#交自己的答卷)。
- **核心程序**按[设计稿第 10 节](docs/design.md#10-工程结构)分五层。层间只向下依赖，同层引用的三处例外由[架构测试](tests/test_architecture.py)检查。若现有字段无法描述实验，先举一个最小例子，更新设计稿和共用类型，再改实现。核对[计分公式](docs/method.md)和对应测试。

## 用测试守住哪些结果

- 每个克隆的预测必须来自训练时没见过它的模型。改变留出克隆的结局，它自己的预测应保持不变。任何方法都不能接触带条码的晚期细胞。
- 加入答卷不能改变评估克隆、起点上限和已有答卷的得分。成绩单列出所有答卷。文档中的数字取自程序输出或汇总文件。
- 每个文件、类型和函数用一两句中文说明用途和所在步骤。标识符用英文。对名称没说清的字段、常量和不直观的做法另作解释。

## 提交前检查

先运行覆盖改动的测试，再做完整检查。演示要核对[端到端验收标准](docs/design.md#114-端到端)。网页改动要在浏览器里检查窄屏、深浅两种模式和离线显示。

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
uv build
```

用 `git diff --cached` 检查暂存内容。实验原始文件、逐细胞特征和命运表、逐克隆明细、个人信息与本机路径都不进仓库。提交说明采用 Conventional Commits，例如 `fix(cli): clear progress when input validation fails`。报告问题或提交改动时附上最小模拟样例、复现命令、预期与实际结果，以及尚未验证的部分。

## 发布到 PyPI

首次发布前，在 GitHub 仓库的 Settings → Environments 创建 `pypi`，建议限制为发布标签并设置人工审批。在 [PyPI 账号的 Publishing 页面](https://pypi.org/manage/account/publishing/)选择 GitHub，按下表添加 pending publisher。首次上传成功后，PyPI 会自动将它关联到新项目，无需保存 API 令牌。

| 字段 | 填写内容 |
|---|---|
| PyPI Project Name | `splitfate` |
| Owner | `Astrix74` |
| Repository name | `splitfate` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

每次发布时，同步 `pyproject.toml` 和 `CITATION.cff` 的版本，填好 [更新记录](CHANGELOG.md) 的日期，核对中英文安装说明并运行 `uv lock`。等目标提交的 CI 通过后，在 GitHub 用 `v` 加版本号（如 `v0.1.0`）作为标签发布 Release。仅创建标签或保存草稿不会触发发布。

[发布工作流](.github/workflows/release.yml)核对标签、构建并检查两个包，再从 wheel 安装运行离线演示。如设置了审批，核对构建结果后批准 `pypi` 部署。发布任务只上传这次检查过的文件。最后在 [PyPI](https://pypi.org/project/splitfate/) 核对版本、说明和下载文件。
