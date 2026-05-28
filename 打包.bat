@echo off
chcp 65001 >nul
echo.
echo ╔══════════════════════════════════════╗
echo ║   羽毛球训练助手 — 一键打包工具      ║
echo ╚══════════════════════════════════════╝
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.9+
    echo 下载地址：https://www.python.org/downloads/
    pause
    exit /b 1
)

:: Install dependencies
echo [1/3] 安装依赖...
pip install -r requirements.txt -q
if errorlevel 1 (
    echo [错误] 依赖安装失败
    pause
    exit /b 1
)

:: Build
echo [2/3] 正在打包（可能需要 2-5 分钟）...
pyinstaller build.spec --noconfirm --clean >nul 2>&1
if errorlevel 1 (
    echo [错误] 打包失败，正在显示详细日志...
    pyinstaller build.spec --noconfirm --clean
    pause
    exit /b 1
)

copy 使用说明.txt dist\ >nul 2>&1
echo [3/3] 打包完成！
echo.
echo ╔══════════════════════════════════════╗
echo ║  文件位置：dist\羽毛球训练助手.exe    ║
echo ║  大小约 150-200 MB                    ║
echo ║                                      ║
echo ║  发给家长：                           ║
echo ║  1. 把 dist 文件夹里的 exe 文件       ║
echo ║  2. 通过微信/网盘发给对方             ║
echo ║  3. 对方双击即可使用                  ║
echo ╚══════════════════════════════════════╝
echo.
pause
