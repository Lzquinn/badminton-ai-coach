# Badminton AI Coach / 羽毛球训练助手

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey.svg)]()
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange.svg)](https://developers.google.com/mediapipe)

> **AI-powered real-time badminton training assistant with pose detection and biomechanical analysis.**
> **基于 AI 姿态检测的羽毛球实时训练助手，生物力学标准基于 PubMed 研究。**

---

## Features / 功能特性

- **45 movements across 7 categories** — grips, footwork, serves, forecourt, rearcourt, tactics, fitness
- **Real-time pose detection** — powered by MediaPipe Pose Landmarker
- **Biomechanical angle analysis** — elbow, knee, shoulder angles scored against research-backed standards
- **Combo system** — consecutive correct poses build combos with streak tracking
- **Achievement badges** — bronze, silver, gold, platinum, diamond tiers
- **Dark Sport Pro HUD** — professional-looking overlay with angle readouts, score bars, and stats
- **One-click packaging** — build a standalone `.exe` with PyInstaller

---

## Quick Start / 快速开始

### Prerequisites

- Python 3.9+
- Webcam
- Windows (for packaging; runs on any OS with Python)

### Install & Run

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/badminton-ai-coach.git
cd badminton-ai-coach

# Install dependencies
pip install -r requirements.txt

# Download the model file
# See "Model Setup" section below

# Run
python badminton_trainer.py
```

### Build Executable / 打包为 exe

```bash
# One-click build
打包.bat

# Or manually
pip install pyinstaller
pyinstaller build.spec --noconfirm --clean
```

Output: `dist/羽毛球训练助手.exe` (~150-200 MB)

---

## Model Setup / 模型文件

The app requires `model.task` (MediaPipe Pose Landmarker model). Download it:

```bash
# Option 1: Download from MediaPipe
curl -L -o model.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task

# Option 2: Copy from an existing MediaPipe installation
```

Place `model.task` in the project root directory.

---

## Keyboard Shortcuts / 快捷键

| Key | Action |
|-----|--------|
| `M` | Open training menu / 打开训练菜单 |
| `1`-`7` | Select training category / 选择训练类别 |
| `Enter` | Confirm selection / 确认选择 |
| `F` | Toggle fullscreen / 全屏切换 |
| `S` | Save screenshot / 截图保存 |
| `R` | Reset current training / 重置训练 |
| `Q` / `Esc` | Quit / 退出 |

---

## Training Categories / 训练分类

| # | Category | Movements |
|---|----------|-----------|
| 1 | 握拍与球感 (Grip & Feel) | 正手握拍, 反手握拍, 正反手颠球, 正反手停球 |
| 2 | 步伐体系 (Footwork) | 启动步, 并步移动, 交叉步, 跨步上网, 蹬转步, 击球后回位 |
| 3 | 发球技术 (Serve) | 正手发高远球, 反手发网前球 |
| 4 | 前场技术 (Forecourt) | 挑球, 放网, 收搓, 展搓, 扑球, 推球, 勾对角, 封网 |
| 5 | 后场技术 (Rearcourt) | 高远球, 杀球, 吊球, 抽球, 接杀挡网, 接杀挑后场 |
| 6 | 战术意识 (Tactics) | 站位意识, 技术运用 |
| 7 | 运动素质 (Fitness) | 反应速度, 跑动耐力 |

---

## Biomechanical Standards / 生物力学标准

Angle standards are based on peer-reviewed research:

| PMID | Year | Topic |
|------|------|-------|
| [41766275](https://pubmed.ncbi.nlm.nih.gov/41766275/) | 2026 | Knee flexion angle in athletes (110.4° ± 10.1°) |
| [33663330](https://pubmed.ncbi.nlm.nih.gov/33663330/) | 2024 | Kinematic determinants of jump smash speed |
| [41725953](https://pubmed.ncbi.nlm.nih.gov/41725953/) | 2026 | Fatigue effects on lower-limb kinematics during lunges |

---

## Tech Stack / 技术栈

- **Python 3.9+** — core language
- **OpenCV** — video capture and frame processing
- **MediaPipe** — pose landmark detection
- **Pillow** — Chinese text rendering on HUD
- **NumPy** — angle calculation
- **PyInstaller** — executable packaging

---

## Project Structure / 项目结构

```
badminton-ai-coach/
├── badminton_trainer.py   # Main application
├── requirements.txt       # Python dependencies
├── 打包.bat               # One-click build script
├── build.spec             # PyInstaller config
├── 使用说明.txt            # User guide (Chinese)
├── model.task             # MediaPipe model (git-ignored)
└── README.md
```

---

## License / 许可证

[MIT](LICENSE) — free for personal and commercial use.

---

## Contributing / 贡献

Issues and pull requests are welcome. For major changes, please open an issue first.

欢迎提交 Issue 和 PR。重大改动请先开 Issue 讨论。
