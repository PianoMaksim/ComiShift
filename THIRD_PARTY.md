# 第三方组件与许可

ComiShift 基于上游项目修改，由本项目独立维护。[BallonsTranslator v1.5.25](https://github.com/dmMaze/BallonsTranslator/blob/be540461690543811eb439c2854c3b494e274349/pyproject.toml) 的上游声明为 GPL-3.0-or-later。本项目组合了按 GPLv3 授权的第三方代码，组合程序按 [GPLv3](LICENSE) 分发。各部分原有的许可不变。随包提供的运行库、字体、图标和另行取得的模型分别适用各自许可。

源码包含下列字体和图标。Windows GPU 便携版另含运行环境。模型权重另行取得，其许可和使用范围见[模型准备](docs/MODELS.md)。

## 源码里的第三方代码

下表两处代码由上游 BallonsTranslator 改编并随本项目继续维护，原有的来源注释保留在文件开头。两处原始代码都适用 [Apache License 2.0 正文](licenses/Apache-2.0.txt)。

| 使用位置 | 来源及署名 | 主要改动 |
| --- | --- | --- |
| [registry.py](app/ballontranslator/utils/registry.py) | [OpenMMLab MMCV](https://github.com/open-mmlab/mmcv/blob/v1.7.2/mmcv/utils/registry.py) · [许可](https://github.com/open-mmlab/mmcv/blob/v1.7.2/LICENSE) · Copyright (c) OpenMMLab. All rights reserved. Copyright 2018-2020 Open-MMLab. All rights reserved. | 适配翻译模块注册、延迟载入和离线选择。 |
| [ocr_manga.py](app/ballontranslator/modules/ocr/ocr_manga.py) | [manga-ocr](https://github.com/kha-white/manga-ocr/blob/master/manga_ocr/ocr.py) · [项目作者](https://github.com/kha-white/manga-ocr/blob/master/pyproject.toml) Maciej Budyś（kha-white）及贡献者 · [许可](https://github.com/kha-white/manga-ocr/blob/master/LICENSE) | 接入 OCR 模块、图像预处理和本地模型目录检查。 |

### 其他继承和改编的代码

这些文件经 [BallonsTranslator v1.5.25](https://github.com/dmMaze/BallonsTranslator/tree/be540461690543811eb439c2854c3b494e274349) 引入。表中的同期版本用于说明代码来源和许可，原项目没有逐项锁定第三方提交。

| 本项目文件 | 来源与修改 | 适用声明 |
| --- | --- | --- |
| [图像修补的频域卷积](app/ballontranslator/modules/inpaint/ffc.py) | [LaMa 的 FFC 模块](https://github.com/advimman/lama/blob/88b83eb686e51449a7f243db7e74b6056c3bb40a/saicinpainting/training/modules/ffc.py) 和 [FFC 原实现](https://github.com/pkumivision/FFC/blob/39dcc992c373b0705f64d0204c4c04669381b8ea/model_zoo/ffc.py)。上游裁剪网络模块，并加入设备不支持 FFT 时转用 CPU 的处理。 | [Apache License 2.0](licenses/Apache-2.0.txt) · [Copyright \[2021\] Samsung Research](https://github.com/advimman/lama/blob/88b83eb686e51449a7f243db7e74b6056c3bb40a/LICENSE) · [Copyright 2022 Lu Chi](https://github.com/pkumivision/FFC/blob/39dcc992c373b0705f64d0204c4c04669381b8ea/LICENSE) |
| [文字行合并](app/ballontranslator/utils/textlines_merge.py) 和 [文字框转换](app/ballontranslator/utils/textblock.py) | zyddnys 及贡献者的 manga-image-translator，参见[文字行合并](https://github.com/zyddnys/manga-image-translator/blob/a66c5b695ce8d0da5ce9ab9028b32aed1465bbc2/manga_translator/textline_merge/__init__.py)和[几何计算](https://github.com/zyddnys/manga-image-translator/blob/a66c5b695ce8d0da5ce9ab9028b32aed1465bbc2/manga_translator/utils/generic.py)。适配文字框、方向、颜色和对齐。 | [GPLv3](LICENSE) · [同期许可](https://github.com/zyddnys/manga-image-translator/blob/a66c5b695ce8d0da5ce9ab9028b32aed1465bbc2/LICENSE) · [GPL-3.0-only 声明](https://github.com/zyddnys/manga-image-translator/blob/b57b9d1aaed09f4eab796716172ffa4bc47ca486/pyproject.toml) |
| [滑块](app/ballontranslator/ui/custom_widget/slider.py)、[滚动条](app/ballontranslator/ui/custom_widget/scrollbar.py)和[流式布局](app/ballontranslator/ui/custom_widget/flow_layout.py) | zhiyiYo 及贡献者的 [PyQt-Fluent-Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets)，适配 Qt 接口、绘制和交互。 | [GPLv3](LICENSE) · [同期 1.3.8 版的许可和源码](https://pypi.org/project/PyQt-Fluent-Widgets/1.3.8/#files) |
| [无边框窗口](app/ballontranslator/ui/framelesswindow/) | 改编自 zhiyiYo 的 PyQt-Frameless-Window，适配不同平台与 Qt 版本。[上游 2022 年引入](https://github.com/dmMaze/BallonsTranslator/commit/fc28dc8874cf39e5bf74a180b37c4fd81c3efe77)时项目采用 [MIT 许可](https://github.com/zhiyiYo/PyQt-Frameless-Window/blob/7fda6f2ddf1421a20f0b7756109ced398759558f/LICENSE)，后于 [2023 年调整许可](https://github.com/zhiyiYo/PyQt-Frameless-Window/commit/9b6e9739d6f98c230bf272dfc5c919bec53b2273)。 | Copyright (c) 2021 Zhengzhi Huang · [保留的 MIT 原文](licenses/PyQt-Frameless-Window-MIT.txt)。该声明覆盖原 MIT 代码，后续 GPLv3 代码仍适用 [GPLv3](LICENSE)。 |
| [Photoshop 桥接脚本](app/scripts/export%20to%20photoshop/BallonTranslator_PS_Bridge.jsx) | 内嵌的 JSON2 解析及序列化片段，参见 Douglas Crockford 的 [json2.js](https://github.com/douglascrockford/JSON-js/blob/7e83f38a2312429fd4933169c1f6a27fd65e889c/json2.js)。 | 参考实现标注 Public Domain，不提供担保。该标注仅涉及 JSON2 片段。 |

[分词评分表](app/data/pkusegscores.json)沿用 BallonsTranslator [2022 年加入的数据文件](https://github.com/dmMaze/BallonsTranslator/commit/b9d173c50ab44a4cd9042ce578cbf82f6f897bd5)，与需另行取得的分词模型分开。

## 源码和便携版共用的资源

| 资源 | 权利人、来源及改动 | 许可 |
| --- | --- | --- |
| Noto Sans CJK SC Regular 2.004 | Copyright 2014-2021 Adobe (http://www.adobe.com/). Noto is a trademark of Google Inc. [上游版本](https://github.com/notofonts/noto-cjk/releases/tag/Sans2.004) | [SIL OFL 1.1](app/fonts/Noto-OFL.txt) |
| Abel Regular 1.003 | Copyright (c) 2011, Matthew Desmond. 保留字体名 Abel。用于刷新 Qt 字体注册。[来源与校验值](app/ballontranslator/assets/font_refresh/README.md) | [SIL OFL 1.1](app/ballontranslator/assets/font_refresh/OFL.txt) |
| 字体刷新图标 | Fonticons, Inc. 的 [Font Awesome Free 5 Solid](https://github.com/FortAwesome/Font-Awesome/blob/5.x/LICENSE.txt) `redo-alt`。适配时缩进并简化轮廓，使用主题色。两份 SVG 均保留署名和改动说明 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Visual Studio Code Codicons | Microsoft Corporation 及贡献者 · [上游图标库](https://github.com/microsoft/vscode-codicons) · [许可及署名](https://github.com/microsoft/vscode-codicons#legal-notices) | [CC BY 4.0](licenses/CC-BY-4.0.txt) |

Font Awesome 刷新图标为 `app/resources/icons/fontfmt_reload.svg` 和 `app/resources/icons/fontfmt_reload_activate.svg`。转发字体时请一并保留版权声明及 OFL 许可。

### Codicons 文件

以下图标由 Microsoft Corporation 及贡献者提供，按照 [CC BY 4.0](licenses/CC-BY-4.0.txt) 使用。文件在 [app/resources/icons/](app/resources/icons/) 下。各状态的主题色、尺寸、裁剪范围或路径精度经过适配。Microsoft 未为本项目提供背书。

原有图标对照 [Codicons 0.0.24](https://www.npmjs.com/package/@vscode/codicons/v/0.0.24) 和 [0.0.33](https://www.npmjs.com/package/@vscode/codicons/v/0.0.33) 的同名基础图形核对，文件名中的后缀表示颜色或状态。

- `add.svg`、`arrow-down.svg`、`arrow-left.svg`、`arrow-right.svg`、`arrow-up.svg`
- `case-sensitive.svg`、`case-sensitive_activated.svg`、`chevron-down-white.svg`、`chevron-down.svg`、`chevron-right.svg`
- `chevron-up.svg`、`chrome-close.svg`、`files.svg`、`heart.svg`、`regex.svg`
- `regex_activate.svg`、`replace-all.svg`、`replace.svg`、`search.svg`、`search_activate.svg`
- `whole-word.svg`、`whole-word_activate.svg`
- `run.svg` 改编自 `run-all`，保留转引来源注释，使用双色圆头描边。

下表列出直接从 [Codicons 0.0.33](https://github.com/microsoft/vscode-codicons/tree/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons) 引入的图标。保留上游路径数据，适配填充色、尺寸及可见区域。

| 上游图标 | 项目文件 |
| --- | --- |
| [chevron-down](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/chevron-down.svg) | `combobox_arrow.svg`、`incre_down.svg` |
| [chevron-up](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/chevron-up.svg) | `incre_up.svg` |
| [chrome-close](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/chrome-close.svg) | `titlebar_close.svg`、`titlebar_close_activate.svg` |
| [chrome-maximize](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/chrome-maximize.svg) | `titlebar_max.svg` |
| [chrome-minimize](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/chrome-minimize.svg) | `titlebar_min.svg` |
| [chrome-restore](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/chrome-restore.svg) | `titlebar_windowmode.svg` |
| [edit](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/edit.svg) | `drawingtools_pen.svg`、`drawingtools_pen_activate.svg`、`edit.svg` |
| [folder-opened](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/folder-opened.svg) | `openbtn.svg`、`openbtn_activate.svg` |
| [gear](https://github.com/microsoft/vscode-codicons/blob/31b33da05aab662f1973ba5667dad672c8e20fbc/src/icons/gear.svg) | `leftbar_config.svg`、`leftbar_config_activate.svg` |

### 项目绘制的图标

项目使用基础几何图形绘制以下图标，随项目按 [GPLv3](LICENSE) 分发。[窗口标志](app/resources/icons/logo.svg)与[启动器标志](tools/icon.svg)使用同一份气泡和字母 C 图形。其余文件列在下方。

- `bottombar_textblock.svg`、`bottombar_textblock_activate.svg`、`bottombar_translate.svg`、`bottombar_translate_activate.svg`
- `drawingtools_hand.svg`、`drawingtools_hand_activate.svg`、`fontfmt_alignb.svg`、`fontfmt_alignb_activate.svg`
- `fontfmt_alignc.svg`、`fontfmt_alignc_activate.svg`、`fontfmt_alignl.svg`、`fontfmt_alignl_activate.svg`
- `fontfmt_alignlevel.svg`、`fontfmt_alignlevel_activate.svg`、`fontfmt_alignm.svg`、`fontfmt_alignm_activate.svg`
- `fontfmt_alignr.svg`、`fontfmt_alignr_activate.svg`、`fontfmt_alignt.svg`、`fontfmt_alignt_activate.svg`
- `fontfmt_bold.svg`、`fontfmt_bold_activate.svg`、`fontfmt_italic.svg`、`fontfmt_italic_activate.svg`
- `fontfmt_letterspacing.svg`、`fontfmt_linespacing.svg`、`fontfmt_underline.svg`、`fontfmt_underline_activate.svg`
- `fontfmt_vertical.svg`、`fontfmt_vertical_activate.svg`、`text.svg`、`text_disabled.svg`

### 随上游继承的图标和光标

以下文件与 [BallonsTranslator 1.5.25 的图标目录](https://github.com/dmMaze/BallonsTranslator/tree/be540461690543811eb439c2854c3b494e274349/resources/icons)中的同名文件逐字节一致。来源为 dmMaze 与 BallonsTranslator 贡献者，沿用[上游项目许可声明](https://github.com/dmMaze/BallonsTranslator/blob/be540461690543811eb439c2854c3b494e274349/pyproject.toml)，文件自带的声明一并保留。

- `checkbox_checked.svg`、`drawingtools_inpaint.svg`、`drawingtools_inpaint_activate.svg`、`drawingtools_shape.svg`
- `drawingtools_shape_activate.svg`、`eye.svg`、`eye_disabled.svg`、`fontfmt_bubble_shape.svg`
- `fontfmt_bubble_shape_activate.svg`、`fontfmt_roman_alignment.svg`、`fontfmt_roman_alignment_activate.svg`、`fontfmt_size.svg`
- `fontfmt_tate_chu_yoko.svg`、`fontfmt_tate_chu_yoko_activate.svg`、`image.svg`、`image_disabled.svg`
- `llm_context.svg`、`llm_context_activate.svg`、`small_ocr.svg`、`text-effect-alpha-mask.svg`
- `text-effect-filter.svg`、`text-effect-glow.svg`、`text-effect-gradient.svg`、`text-effect-hollow.svg`
- `text-effect-image.svg`、`text-effect-shadow.svg`、`text-effect-stroke.svg`、`text-effect-texture.svg`
- `text-effect-visibility-closed.svg`、`text-effect-visibility-open.svg`、`text_transform_bend.svg`、`text_transform_grid.svg`
- `text_transform_projective.svg`、`text_transform_sine.svg`、`textdetect.svg`、`textdetect_activate.svg`
- `rotate_cursor0.png`、`rotate_cursor1.png`、`rotate_cursor2.png`、`rotate_cursor3.png`
- `rotate_cursor4.png`、`rotate_cursor5.png`、`rotate_cursor6.png`、`rotate_cursor7.png`

## Windows GPU 便携版

嵌入式 Python 目录为 `app/ballontrans_pylibs_win/`。下文 Python 包的路径均相对该目录下的 `Lib/site-packages/`。便携版附有 `docs/PACKAGES.tsv` 方便按包名查找版本。请同时阅读各包的 `.dist-info` 目录、`LICENSE`、`NOTICE` 以及其他随包声明。Python 包的元数据不涵盖所有随附 DLL。

**便携包中的补充声明**　下列目录随对应的运行库提供。纯源码包仅附上源码和资源对应的许可。目录均从便携版根目录起算。

| 便携包索引 | 主要内容 |
| --- | --- |
| `licenses/qt/README.md` | Qt 模块自带的 Mesa、Assimp、PhysX、OpenXR、FFmpeg 等第三方归属和许可。 |
| `licenses/media/README.md` | torchvision 的图片解码库、pillow-jxl-plugin 所用的 libjxl 和 Highway、OpenCV 的 FFmpeg 构建及 OpenH264 支持。 |
| `licenses/runtime/README.md` | Ollama 所用 LLVM 的 libc++、libc++abi、libunwind、OpenMP 和 MinGW-w64 winpthreads，PyTorch 的 Intel OpenMP，以及 kernels、ordered-set、tokenizers 的补充声明。 |

### Python 和图形界面

| 组件和上游源码 | 许可与本地说明 |
| --- | --- |
| [CPython 3.12.10](https://www.python.org/downloads/release/python-31210/) | PSF 许可及历史和第三方声明，见嵌入式 Python 根目录的 `LICENSE.txt`。另有 `torchvision/python312.dll` 标注 [3.12.12](https://www.python.org/downloads/release/python-31212/)，见 [Python 许可](https://docs.python.org/3.12/license.html) |
| [PyQt6 6.12.1](https://pypi.org/project/PyQt6/6.12.1/#files) | Riverbank Computing Limited，GPL-3.0-only。见 `pyqt6-6.12.1.dist-info/licenses/LICENSE` |
| [Qt 6.12.1](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/) | 由 [PyQt6-Qt6 6.12.1](https://pypi.org/project/PyQt6-Qt6/6.12.1/) 提供。包声明为 LGPLv3，见 `pyqt6_qt6-6.12.1.dist-info/LICENSE`。模块另有许可，见下文 |
| PyQt6_sip 13.13.1、QtPy 2.4.3 | 分别使用 BSD-2-Clause、MIT |

**Qt 模块**　[Qt 的模块许可表](https://doc.qt.io/qt-6/licensing.html)将 [Qt Quick 3D](https://doc.qt.io/qt-6/qtquick3d-index.html)、Qt Quick 3D Physics 和 Qt Quick Timeline 的开源许可列为 GPLv3。便携环境中包含这些库。Qt 动态库位于 `PyQt6/Qt6/bin/`。用户可依适用许可修改和替换兼容的库，并为调试所作修改进行逆向工程。请先保留原副本。[Qt 的 GPL 和 LGPL 说明](https://www.qt.io/development/open-source-lgpl-obligations)

**取得上游源码**　PyQt6 的下载页中选择 `pyqt6-6.12.1.tar.gz`，Qt 的目录中选择 `qt-everywhere-src-6.12.1.tar.xz`。上游公布的 SHA-256 如下。

```text
17bb18b3ae953ab54b23026291ecea2579b028597b56c281a752c8ed66dd1a58  pyqt6-6.12.1.tar.gz
cedb7a6dd4aec5d1c9d03df46028a523c9a274869528a6f3041667f47d14966f  qt-everywhere-src-6.12.1.tar.xz
```

### 图像、压缩与几何运算

- [pillow-jxl-plugin 1.3.8](https://pypi.org/project/pillow-jxl-plugin/1.3.8/#files) 使用 GPL-3.0-or-later。
- [py7zr 1.1.4](https://pypi.org/project/py7zr/1.1.4/#files)、[pybcj 1.0.8](https://pypi.org/project/pybcj/1.0.8/#files)、[pyppmd 1.3.1](https://pypi.org/project/pyppmd/1.3.1/#files)、[inflate64 1.0.4](https://pypi.org/project/inflate64/1.0.4/#files) 和 [multivolumefile 0.2.3](https://pypi.org/project/multivolumefile/0.2.3/#files) 使用 LGPL-2.1-or-later。各链接指向对应版本的下载区。
- Qt 多媒体库使用 [FFmpeg 9.0.2](https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz)，见 [Qt 对 FFmpeg 的署名与构建说明](https://doc.qt.io/qt-6/qtmultimedia-attribution-ffmpeg.html)。OpenCV Python 5.1.0.95 另带 `cv2/opencv_videoio_ffmpeg510_64.dll`，随包说明见 `opencv_python-5.1.0.95.dist-info/LICENSE-3RD-PARTY.txt`。[OpenCV 构建脚本](https://github.com/opencv/opencv_3rdparty/blob/11bef4e1575a7f3c1577e726c1d7845ea02bce45/ffmpeg/download_src.sh)采用 FFmpeg n9.0.2，含 OpenH264 加载接口。本包未含独立的 Cisco OpenH264 DLL。两处 FFmpeg 均标注 LGPL 2.1 或更高版本。[FFmpeg 许可](https://ffmpeg.org/legal.html)
- Shapely 2.2.0 随附 [GEOS 3.14.1](https://github.com/libgeos/geos/releases/tag/3.14.1)。见 `shapely-2.2.0.dist-info/licenses/LICENSE_GEOS` 中的 LGPL 2.1。
- pypdfium2 5.15.2 的许可正文位于 `pypdfium2-5.15.2.dist-info/licenses/LICENSES/`。PDFium 及其依赖逐项列在 `pypdfium2-5.15.2.dist-info/licenses/BUILD_LICENSES/`，其中 `pdfium.txt` 是 PDFium 的声明。
- Matplotlib 的 DejaVu、STIX 字体声明见 `matplotlib/mpl-data/fonts/ttf/LICENSE_DEJAVU` 和 `LICENSE_STIX`。
- NumPy 与 SciPy 的 OpenBLAS 许可分别见 `numpy-2.5.5.dist-info/licenses/LICENSE.txt`、`scipy-1.18.1.dist-info/LICENSE.txt`。
- MeCab 与 UniDic 的许可分别见 `fugashi-1.5.2.dist-info/licenses/LICENSE.mecab`、`unidic_lite-1.0.8.dist-info/licenses/LICENSE.unidic`。

### 推理和本地翻译服务

- [PyTorch 2.10.0](https://github.com/pytorch/pytorch/tree/v2.10.0) 与 [torchvision 0.25.0](https://github.com/pytorch/vision/tree/v0.25.0) 均使用 CUDA 12.8 构建版，主项目为 BSD-3-Clause。保留 `torch-2.10.0+cu128.dist-info/` 中的 `LICENSE`、`NOTICE` 以及 `torchvision-0.25.0+cu128.dist-info/LICENSE`。
- [Ollama v0.40.16](https://github.com/ollama/ollama/releases/tag/v0.40.16) 使用 MIT 许可，Copyright (c) Ollama。根目录中的 `ollama/LICENSE` 和 `ollama/lib/ollama/` 下的 `CPP_HTTPLIB_LICENSE`、`GO_LICENSE`、`LLAMA_CPP_LICENSE`、`LLAMA_CPP_VENDORS_LICENSE` 提供相应许可与署名。

### NVIDIA 和 Microsoft 运行库

| 组件 | 位置与用途 | 适用条款 |
| --- | --- | --- |
| NVIDIA CUDA，PyTorch 副本 | `torch/lib/` 中包括 CUDA Runtime、cuBLAS、cuFFT、cuRAND、cuSOLVER、cuSPARSE、NVRTC 等。`torchvision/` 另带 CUDA Runtime、nvJPEG | [CUDA 12.8 Update 1 许可及可分发组件表](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html) |
| NVIDIA CUDA，Ollama 副本 | `ollama/lib/ollama/cuda_v12/` 中的 `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` | [CUDA 12.8 许可及可分发组件表](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html) |
| NVIDIA cuDNN 9.10.2.21 | `torch/lib/cudnn64_9.dll` 及同目录的 `cudnn_*64_9.dll` | [cuDNN 9.10.2 独立许可及补充条款](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/eula.html) |
| Microsoft Visual C++ 运行库 | Ollama 的 `cuda_v12/` 和 Qt 的 `bin/` 中含 `msvcp140*.dll`、`vcruntime140*.dll`、`concrt140.dll`、`vccorlib140.dll`。嵌入式 Python、NumPy、llvmlite、Shapely 也带有运行库文件 | [Microsoft 分发说明](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files?view=msvc-170)及[对应版本的可分发文件清单](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution) |

两套 CUDA 库有同名但版本不同的文件，请保留各自目录。NVIDIA 和 Microsoft 的二进制组件由相应厂商授权，应用程序的 GPL 许可不授予这些文件额外的再分发权。

## 重新分发前

请保留各组件的许可和署名，并根据实际分发的版本提供相应源码、补丁及构建说明。上面的上游链接用于定位版本。修改、替换或重新打包组件时，应重新核对对应版本的许可、源代码和分发条件。
