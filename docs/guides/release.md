# 发布到 PyPI

先取得项目负责人发布授权，按[贡献指南](../../CONTRIBUTING.md)做完整检查。PyPI 的项目介绍取自英文首页。检查构建出的包里，说明链接是否已指向本次发布标签下的文件。

首次发布前，在 GitHub 仓库的 Settings → Environments 创建 `pypi`，建议限制为发布标签并设置人工审批。在 [PyPI 账号的 Publishing 页面](https://pypi.org/manage/account/publishing/)选择 GitHub，按下表添加 pending publisher。首次上传成功后，PyPI 会自动将它关联到新项目，无需保存 API 令牌。

| 字段 | 填写内容 |
|---|---|
| PyPI Project Name | `splitfate` |
| Owner | `Astrix74` |
| Repository name | `splitfate` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

每次发布时，同步 `pyproject.toml` 和 `CITATION.cff` 的版本，填好 [更新记录](../../CHANGELOG.md) 的日期，核对中英文安装说明并运行 `uv lock`。等目标提交的 CI 通过后，在 GitHub 用 `v` 加版本号（如 `v0.1.0`）作为标签发布 Release。仅创建标签或保存草稿不会触发发布。

[发布工作流](../../.github/workflows/release.yml)核对标签、构建并检查两个包，再从 wheel 安装运行离线演示。如设置了审批，核对构建结果后批准 `pypi` 部署。发布任务只上传这次检查过的文件。最后在 [PyPI](https://pypi.org/project/splitfate/) 核对版本、说明和下载文件。
