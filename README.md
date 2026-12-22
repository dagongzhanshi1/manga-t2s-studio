# Manga T2S Studio（本地漫画繁转简工作台）

一款 **100% 纯本地运行、零 API 费用** 的漫画繁体转简体桌面 Web 工具。专为 Kindle / 墨水屏看日漫（港版、台版繁体单行本）打造，精准替换白底气泡内的繁体字，完整保留原画、网点、音效与英文专有名词，支持直接导出高清满屏 **Kindle KFX** 格式。

---

## 核心特性

- **白底气泡精准识别**：基于轻量化 ONNX 检测模型（内置 `models/detector-v4-s_int8.onnx`），只锁定白底对话气泡，绝不误伤原画、网点、拟声词和艺术字。
- **单字级无损替换（不重排、不毁原意）**：
  - 仅在原始单字坐标处精准覆盖繁体字，保留原有竖排对齐与字距。
  - **简繁同形字、标点符号、英文单词（如 `King`）自动跳过**，保持原图像素零改动。
- **双引擎严格审查（宁可保守，绝不乱改）**：
  - 在 macOS 上优先调用 **Apple Vision 神经引擎（`zh-Hant`）** 做整气泡上下文语境识别；若气泡内无繁体字直接极速跳过。
  - 若识别字数与候选块存在偏差，自动切入 **单字严格双核复核模式（RapidOCR 初筛 + Apple Vision 一致性/高置信度复核）**，最大限度杜绝错别字。
  - 非 macOS 环境自动回退至 RapidOCR 本地运行。
- **270° 旋转合页自动扶正**：自动检测横向跨页/旋转页面中的横排或旋转气泡，扶正识别并按原方向精准回填。
- **气泡边缘保护**：贴字前自动检测气泡描边与安全边距，避免简体字溢出或遮挡气泡黑框。
- **批量排队 & 效果对比**：支持一次性拖入几十本 `.kfx` / `.epub` / `.mobi` / `.azw3` / `.cbz` / `.zip`，自动排队逐本转换，并提供原版 vs 简体版逐页可视化对比。
- **直出 Kindle KFX + 元数据同步转简**：配合 Calibre 与 KFX Output 插件，直接生成 Kindle 满屏高清 KFX，并自动将书名与作者元数据同步转换为简体中文。

---

## 快速开始

### macOS（推荐，启用 Apple Vision 双引擎）

```bash
git clone https://github.com/dagongzhanshi1/manga-t2s-studio.git
cd manga-t2s-studio

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8765
```

或者在 macOS 中直接双击根目录下的 `start.command`（首次运行如有权限提示，可执行 `chmod +x start.command`）。

### Windows（自动切换纯本地 RapidOCR 模式）

```powershell
git clone https://github.com/dagongzhanshi1/manga-t2s-studio.git
cd manga-t2s-studio

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8765
```

> **Windows 兼容性说明**：Windows 上无法调用苹果的 Apple Vision，程序会自动回退到纯本地 **RapidOCR 高置信度严格模式**（阈值 `>= 0.90`，同样遵循「宁可保守不乱改」原则），自动调用 Windows 系统字体（微软雅黑 / 黑体）以及 Windows 版 Calibre（`C:\Program Files\Calibre2\ebook-convert.exe`）。

启动后浏览器打开：`http://127.0.0.1:8765`

默认导出目录为 `~/Downloads/Manga_Simplified_KFX`，**支持在网页界面直接点击「选择文件夹」或手动输入路径随时修改**（自动持久化保存）。

---

## 可选：启用 Kindle KFX 原生导出

如果你需要直接导出 `.kfx` 格式（Kindle 满屏高清无白边）：

1. 安装 [Calibre](https://calibre-ebook.com/)（macOS 默认路径 `/Applications/calibre.app`）。
2. 在 Calibre 中安装 **KFX Output** 插件，并安装 Amazon **Kindle Previewer 3**（KFX Output 插件依赖）。
3. 重启本工具，界面右上角状态亮起 **`KFX 原生导出已就绪`** 即可直接导出 KFX。

> 如未安装 Calibre / KFX Output，也可选择导出 **EPUB** 或 **CBZ**，同样完全离线可用。

---

## 可选：推荐嵌字字体

程序会自动检测系统内置中文字体（macOS 默认回退 `STHeiti Medium` / `PingFang`）。如需与墨水屏阅读体验最搭的 **思源黑体（Noto Sans CJK SC）**，可将 `NotoSansCJK.ttc` 放入以下任一路径：

- `~/.local/share/fonts/NotoSansCJK.ttc`
- `~/Library/Fonts/NotoSansCJK.ttc`

---

## 项目结构

```text
manga-t2s-studio/
├── server.py               # FastAPI 后端服务与批量任务队列
├── engine.py               # 气泡检测、Apple Vision + RapidOCR 双引擎识别与单字回填核心
├── converter.py            # KFX/EPUB/MOBI/CBZ 解包、重组与元数据繁转简
├── batch_convert.py        # 命令行批量转换脚本
├── fix_kfx_metadata.py     # KFX 书名/作者元数据批量修复工具
├── start.command           # macOS 一键双击启动脚本
├── static/
│   └── index.html          # 本地 Web 操作界面（拖拽队列 + 前后对比器）
├── models/
│   └── detector-v4-s_int8.onnx  # 轻量化漫画气泡检测模型（11MB）
├── requirements.txt
└── LICENSE
```

---

## 免责声明

本工具仅用于个人已购电子书与本地漫画文件的离线繁简字体转换与阅读体验优化，不提供任何漫画资源下载。请尊重原作者与出版社版权。

## License

[MIT License](LICENSE)
