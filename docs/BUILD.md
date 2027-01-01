# Windows 便携版的源码与构建

当前提供的是源码，尚未发布同版便携包。没有同版运行环境时，请按下方步骤手动准备。`app/ballontranslator/` 是编辑器，`tools/` 是启动、章节调度和模型导入工具，`app/tests/` 是回归测试。此版本的上游基线为 BallonsTranslator 1.5.25。上游版本号只标明开发基线。

## 准备目录

从干净的源码副本开始。以下命令均在根目录用 PowerShell 执行。所有运行时文件都放在该副本里。

**使用同版运行环境**　从同一版本全新解压且未经使用的便携包，复制 `app/ballontrans_pylibs_win/` 和 `ollama/` 两个目录到源码的相同位置。不要带入其他目录。如果已有便携包，直接在其副本中编辑 Python 源文件也可以，无需重新编译 Python。

**自行准备运行环境**　可以在另一台联网设备上准备好以下组件，再转至离线机器。参考环境如下。

1. [Python 3.12.10 Windows embeddable package (64-bit)](https://www.python.org/downloads/release/python-31210/) 放入 `app/ballontrans_pylibs_win/`。`python312._pth` 的有效行依次为 `python312.zip`、`.`、`..`、`import site`。这样解释器可以找到应用和本地依赖。
2. [PACKAGES.tsv](PACKAGES.tsv) 是 Windows x64 运行库清单，前两列是包名和版本。`app/requirements.txt` 仅供核心依赖检查。用同架构的 CPython 3.12 和自己的离线 wheel 目录，按清单将各依赖安装到上述嵌入式目录的 `Lib/site-packages/`。PyTorch 和 torchvision 选择对应的 [cu128 构建](https://download.pytorch.org/whl/cu128/)。下面的示例要求所有 wheel 已备齐，且目标目录为空。它不会下载包。许可和项目网址列来自本地元数据，打包前请核对[第三方说明](../THIRD_PARTY.md)。
3. 取 [Ollama v0.40.16](https://github.com/ollama/ollama/releases/tag/v0.40.16) 的 Windows x64 文件，使 `ollama/ollama.exe` 与 `ollama/lib/ollama/` 存在。保留许可及对应 NVIDIA 运行库。无需安装系统服务。不要把不同组件的同名 DLL 混用。

```powershell
$packages = Import-Csv .\docs\PACKAGES.tsv -Delimiter "`t"
# Scope 为 vendored 的包已包含在其他 wheel 里。
# 若上游只提供源码包，先在构建机上生成兼容 CPython 3.12 x64 的 wheel。
$specs = $packages | Where-Object Scope -eq 'installed' | ForEach-Object { "$($_.Package)==$($_.Version)" }
py -3.12 -m pip install --no-index --only-binary=:all: --find-links 'D:\wheelhouse' --no-deps --target .\app\ballontrans_pylibs_win\Lib\site-packages @specs
```

手工准备的 wheel、运行库与开发参考环境可能有差异。请先执行下面的测试。按照[模型准备](MODELS.md)补齐模型后，才能执行实际的翻译任务。

## 启动和编译

从源码进入便携模式时，使用同一套私有服务和离线限制。

```powershell
.\app\ballontrans_pylibs_win\python.exe -X utf8 .\tools\gui.py gui
```

请勿直接使用上游 `python -m ballontranslator` 作为离线入口。它会跳过便携启动环境。

构建图形启动器需要本机 Windows .NET Framework 4.x 的 x64 `csc.exe` 和环境中的 PyQt6。构建脚本从 `tools/icon.svg` 生成多尺寸资源，编译 `tools/window_entry.cs`，在根目录生成 `ComiShift.exe`。原安装目录可以保留原名。升级后请从新启动器重新创建桌面快捷方式或任务栏固定项。如果已有同名 EXE，脚本会拒绝覆盖。请使用单独的干净源码目录构建。

```powershell
.\app\ballontrans_pylibs_win\python.exe -B -X utf8 .\tools\build_launcher.py
```

<a id="verification"></a>
## 验证

关闭同一目录的程序，在独立副本运行全量测试。日常核心测试在命令尾添加 `--core`。

```powershell
Push-Location .\app
try {
    .\ballontrans_pylibs_win\python.exe -B -X utf8 -m tests.run_suite -j 4
} finally {
    Pop-Location
}
```

日常核心测试覆盖手画框补翻、叠字排版、保留原图、擦字记录和样式撤销等操作。清单见 [CORE_MODULES](../app/tests/run_suite.py)。执行时按模块隔离，检查定义、收集和执行数量，整项跳过与子项跳过分开统计。

[GitHub 自动检查](../.github/workflows/checks.yml)在 Windows 和 Python 3.12 下运行源码检查、检查工具自测、Ruff 和轻量离线回归。回归包含保留原图的工程判定和成品导出，所需依赖见 [requirements-ci.txt](../.github/requirements-ci.txt)。涉及 Qt 窗口、图像处理和翻译运行库的测试请在本地运行。发布前仍须跑完整套件。

发布前还要验证分卷完整性，在全新目录实测双击启动、模型缺失提示、离线导入、单页试译、精修保存、续跑和退出后释放服务。测试用自制素材，测试生成的配置、工程和日志只保存在测试副本内。公开发行时附上可取得对应源码的地址，并逐一核对第三方权利和通知。
