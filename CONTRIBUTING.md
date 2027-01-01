# 提交改动

从最新版 `main` 建立短期分支，每个分支只处理一件事。在独立源码副本中工作，使用自制的测试素材。不要从日常使用的便携目录直接提交。

## 推送前

先用 `git add` 指定要提交的文件，再在仓库根目录检查暂存区。以下命令需要 Git 和 Python 3.12。

```powershell
git diff --cached --stat
git diff --cached --check
python .github/check_source.py
```

检查脚本读取 Git 暂存区，提示可疑文件、个人目录路径和几种常见凭据格式。它还会检查被强制添加的忽略文件、未经确认的图像或 JSON、超过 5 MiB 的文件。已有的 Noto 字体按文件内容放行。新增合法资源时，请先确认来源与许可，再按具体文件调整检查规则。

脚本只检查当前快照，无法识别所有隐私信息。推送前请检查分支上的每个提交。GitHub 上的检查发生在上传之后。不要在 PR 或日志中粘贴真实漫画、译文、配置、令牌或私人路径。

## 复现自动检查

在独立的 Windows x64 Python 3.12 虚拟环境中，从仓库根目录执行。安装检查依赖需要访问包源，也可以使用预先准备好的本地 wheel。测试使用临时文件和模拟服务，无需模型或 GPU。

```powershell
python -m unittest discover -s .github -p test_check_source.py -v
python -m pip install --only-binary=:all: --no-deps -r .github/requirements-ci.txt
python -m ruff check --isolated --target-version py312 --select E9,F63,F7,F82,F601,F602 app tools .github
Push-Location app
try {
    python -B -X utf8 -m tests.run_suite -j 2 test_import_model test_translator_glossary test_portable_chapter_list test_text_effect_domain test_text_engine_cache test_keep_original_files
} finally {
    Pop-Location
}
```

Ruff 检查语法、未定义名称及部分常见逻辑错误。回归测试覆盖模型导入、术语表、章节列表、文字效果、缓存和保留原图的工程文件。涉及界面、保存、离线策略或推理的改动，还应在本地隔离副本运行相关测试，按需执行[核心或全量验证](docs/BUILD.md#verification)。

## 发起与合并 Pull Request

1. 推送分支，向 `main` 发起 PR，按模板写明改动、验证结果、未测内容和回退方法。
2. 检查 Files changed 和 Checks。新建、重新打开 PR 或推送后续提交时，GitHub Actions 会检查拟合并的版本。若失败，在同一分支修正后重新推送。
3. 复审人核对实际改动和回归风险。作者处理意见，确认最新检查通过后，由维护者手动合并。合并到 `main` 后会再次运行检查。

工作流只做验证，不会自动发布或上传构建产物。检查通过只说明已列出的项目通过，不能代替完整工作流实测。
