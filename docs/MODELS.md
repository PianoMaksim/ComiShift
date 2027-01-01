# 离线模型准备

整章翻译需要检测、识别、修补和一个翻译模型。按默认设置使用时，先准备 Koharu、Manga OCR、LaMa 512、中文分词和 Sakura 7B 即可。需要比较多个模型时再补齐其他模型。准备 Qwen 的用户请先看[可选的 Qwen 步骤](#qwen)。

便携版不含这些权重，也不会自动下载。请在联网设备上手动获取文件，保留发布者的许可说明，再转入离线电脑。使用原始文件下载按钮，避免保存网页或 Git LFS 指针。关闭 ComiShift 后再放入模型。下文所有相对路径和 PowerShell 命令均以 `ComiShift.exe` 所在目录为起点。

## 1. 放置图像模型和中文分词文件

不存在的目录可以手动新建。下面的目标路径均相对于 `app/data/models/`，解压时不要多套一层同名目录。Koharu 设置中沿用的「自动下载」提示不适用于便携模式，请手动准备文件。

| 功能和来源 | 目标路径 | 需要的文件 |
| --- | --- | --- |
| 检测 · [Koharu Layout HighRes](https://huggingface.co/mayocream/koharu-layout-highres) · [对应版本](https://huggingface.co/mayocream/koharu-layout-highres/tree/68077eb09401a46e548190ff2786bd405113ea8b) | `koharu-layout-highres/` | `model.safetensors`、`config.json`。另请保留 `LICENSE` 和 `NOTICE` |
| 日文识别 · [Manga OCR](https://huggingface.co/kha-white/manga-ocr-base/tree/aa6573bd10b0d446cbf622e29c3e084914df9741) | `manga-ocr-base/` | `pytorch_model.bin`、`config.json`、`preprocessor_config.json`、`README.md`、`special_tokens_map.json`、`tokenizer_config.json`、`vocab.txt`，共 7 个文件 |
| 默认修补 · [LaMa 512](https://huggingface.co/dreMaz/AnimeMangaInpainting/tree/2953a4e935bf01ad1471f6cbfd26ab81abeeb92d) | 直接放在 `app/data/models/` 下 | `lama_large_512px.ckpt`。改用 OpenCV 修补时可省略 |
| 中文分词 · [分词模型文件列表](https://huggingface.co/dreMaz/mit_models/tree/a80f1d534b6e4b296967bc751107cc42eb17c900) | `pkuseg/postag/` | 解压 `postag.zip`，放入 `features.pkl` 和 `weights.npz` |
| 中文分词 · [分词模型文件列表](https://huggingface.co/dreMaz/mit_models/tree/a80f1d534b6e4b296967bc751107cc42eb17c900) | `pkuseg/spacy_ontonotes/` | 解压 `spacy_ontonotes.zip`，放入 `features.msgpack` 和 `weights.npz` |

Koharu 和 Manga OCR 的模型卡标注 Apache-2.0。LaMa 下载仓库标注 MIT。分词文件所在[仓库的许可](https://huggingface.co/dreMaz/mit_models/blob/a80f1d534b6e4b296967bc751107cc42eb17c900/LICENSE)为 GPLv3，具体模型的使用和再分发条件请向原发布者核实。中文分词还会读取随程序提供的 `app/data/pkusegscores.json`。分词文件缺失时，程序会临时按单字换行。

分词压缩包可在解压前核对 SHA-256。解压后的四个文件另见文末校验表。

```text
afdf15f4e39bc47a39be4c37e3761b0c8f6ad1783f3cd3aff52984aebc0a1da9  postag.zip
b216e7f92de7ae285aeab8feba2faa8ea8216e5995ff6fb3d391cc8356db1bfe  spacy_ontonotes.zip
```

只使用可信来源的权重。加载前可在 PowerShell 运行下面的命令，对照文末的 SHA-256 校验表，尤其要检查 `.bin`、`.ckpt` 和 `.pkl` 文件。

```powershell
Get-ChildItem -LiteralPath .\app\data\models -Recurse -File | Get-FileHash -Algorithm SHA256 | Format-List Path,Hash
```

## 2. 导入 Sakura 或 GalTransl

两个模型均由 SakuraLLM 发布，模型卡标注 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode)，仅供非商业用途，请遵守署名和相同方式共享等条款。随包保留[许可正文](CC-BY-NC-SA-4.0.txt)。

| 模型 | 发布者下载页和文件名 | 本机模型名 |
| --- | --- | --- |
| 默认 Sakura 7B IQ4_XS | [Sakura 7B Qwen2.5 v1.0](https://huggingface.co/SakuraLLM/Sakura-7B-Qwen2.5-v1.0-GGUF/tree/24393225dfab4750c6fb9ec2468fb76ad3d2dd1d) · `sakura-7b-qwen2.5-v1.0-iq4xs.gguf` | `sakura-local:7b-iq4-xs` |
| 可选 GalTransl 4B Q6_K | [GalTransl v4 4B 2601](https://huggingface.co/SakuraLLM/GalTransl-v4-4B-2601/tree/d56c8770a37d93b2bd408a13ddd24d55c53f8578) · `Galtransl-v4-4B-2601.gguf` | `galtransl-local:4b-q6-k` |

把下载的 GGUF 放到本机磁盘。导入会在 `models/ollama/` 里保存一份，Sakura 需要约 4.25 GB 额外空间，GalTransl 约 3.31 GB。请为临时文件留足余量。

在程序根目录打开 PowerShell，把下列命令中的 `D:\Models\` 改成实际文件夹，只运行已下载模型对应的那一行。

```powershell
.\app\ballontrans_pylibs_win\python.exe -X utf8 .\tools\import_model.py 'D:\Models\sakura-7b-qwen2.5-v1.0-iq4xs.gguf'
.\app\ballontrans_pylibs_win\python.exe -X utf8 .\tools\import_model.py 'D:\Models\Galtransl-v4-4B-2601.gguf'
```

脚本按文件大小和 SHA-256 识别版本，启动本目录的私有 Ollama，通过本机地址 `127.0.0.1:18434` [注册模型](https://docs.ollama.com/api/create)，完成后关闭该服务。脚本不覆盖已有同名模型。若提示端口占用，请先关闭正在运行的 ComiShift，保留其他服务的设置。

看到「已导入」后，双击 `ComiShift.exe`，从左上角模型菜单选中已导入的模型。建议先用一页有权使用的图片试译，确认检测、识别、翻译和修补都能完成。

<a id="qwen"></a>
## 可选的 Qwen 步骤

[Qwen3.5 4B Q4_K_M](https://ollama.com/library/qwen3.5:4b-q4_K_M) 使用 Ollama 官方标签 `qwen3.5:4b-q4_K_M`，模型页标注 Apache-2.0。此版本包括主权重和视觉投影文件。它需要完整的 Ollama 模型库结构，不能用上面的单文件导入命令。

以下操作仅供需要 Qwen 的用户手动执行。请在**另一台可联网的设备**上使用相同版本的 Ollama 单独准备一个空库，再离线移入新解压的便携版。联网设备上无需放入任何漫画或工程。

1. 在联网设备的 Ollama 程序目录打开 PowerShell，选择尚不存在的本地文件夹。确认 `18435` 端口空闲后，运行下面的命令。环境变量仅作用于当前窗口和它启动的进程。[Ollama 模型目录说明](https://docs.ollama.com/faq)

   ```powershell
   $env:OLLAMA_HOST = '127.0.0.1:18435'
   $env:OLLAMA_MODELS = 'D:\CC-Qwen\ollama'
   if (Test-Path -LiteralPath $env:OLLAMA_MODELS) {
       throw '请改为一个尚不存在的模型目录。'
   } else {
       New-Item -ItemType Directory -Path $env:OLLAMA_MODELS -ErrorAction Stop
       .\ollama.exe serve
   }
   ```

2. 先确认第一个窗口的服务已成功监听指定端口。保持该窗口运行，在同一程序目录再打开一个 PowerShell 窗口，手动下载并确认模型 ID 前缀为 `d8b0f5e9760c`。标签将来可能更新，若 ID 不同，请先核对官方版本。

   ```powershell
   $env:OLLAMA_HOST = '127.0.0.1:18435'
   .\ollama.exe pull qwen3.5:4b-q4_K_M
   .\ollama.exe list
   ```

3. 下载完成后，在第一个窗口按 Ctrl+C，等待该服务退出。将 `D:\CC-Qwen\ollama` 整个目录复制到离线电脑的全新便携版 `models/` 下，确认最终能看到 `models/ollama/blobs/` 和模型清单目录。若目标已有模型，请保留原库，用新解压的副本操作，避免覆盖。
4. 核对下面的 SHA-256，再按需导入 Sakura 或 GalTransl。启动后从模型菜单选中 Qwen。

## SHA-256 校验表

图像模型和中文分词的路径相对于 `app/data/models/`。分词校验值对应**解压后的文件**。

```text
03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255  koharu-layout-highres/model.safetensors
ef4697d18fcdab4e9237e1e6890ea6e7efe4efa063f0088e3600e43fb72a7c29  koharu-layout-highres/config.json
c63e0bb5b3ff798c5991de18a8e0956c7ee6d1563aca6729029815eda6f5c2eb  manga-ocr-base/pytorch_model.bin
8c0e395de8fa699daaac21aee33a4ba9bd1309cfbff03147813d2a025f39f349  manga-ocr-base/config.json
af4eb4d79cf61b47010fc0bc9352ee967579c417423b4917188d809b7e048948  manga-ocr-base/preprocessor_config.json
32f413afcc4295151e77d25202c5c5d81ef621b46f947da1c3bde13256dc0d5f  manga-ocr-base/README.md
303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3  manga-ocr-base/special_tokens_map.json
d775ad1deac162dc56b84e9b8638f95ed8a1f263d0f56f4f40834e26e205e266  manga-ocr-base/tokenizer_config.json
344fbb6b8bf18c57839e924e2c9365434697e0227fac00b88bb4899b78aa594d  manga-ocr-base/vocab.txt
11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935  lama_large_512px.ckpt
17d734c186a0f6e76d15f4990e766a00eed5f72bea099575df23677435ee749d  pkuseg/postag/features.pkl
2bbd53b366be82a1becedb4d29f76296b36ad7560b6a8c85d54054900336d59a  pkuseg/postag/weights.npz
fd4322482a7018b9bce9216173ae9d2848efe6d310b468bbb4383fb55c874a18  pkuseg/spacy_ontonotes/features.msgpack
5ada075eb25a854f71d6e6fa4e7d55e7be0ae049255b1f8f19d05c13b1b68c9e  pkuseg/spacy_ontonotes/weights.npz
```

翻译模型的前两项是下载文件。Qwen 的两份权重位于 `models/ollama/blobs/`，文件名是 `sha256-` 加上各自的摘要。清单路径相对于 `models/ollama/`。

```text
30e82ca13bc1e321f4f7b77459d533d483d46200522dc5c31eef9d2f2a6335d6  sakura-7b-qwen2.5-v1.0-iq4xs.gguf
875d5f1f44981fce3c99a032c180cb0d66563bdd39aa27c0ee6a17676bc9e2cd  Galtransl-v4-4B-2601.gguf
a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50  Qwen 主权重
e56a899b1540860385465756dd308c84417410b94dbc1c380adffd20a921ca60  Qwen 视觉投影
d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04  manifests-v2/ollama.com/library/qwen3.5/4b-q4_K_M
```
