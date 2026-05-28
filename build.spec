# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec — 羽毛球训练助手

a = Analysis(
    ['badminton_trainer.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('model.task', '.'),
    ],
    hiddenimports=[
        'mediapipe',
        'mediapipe.tasks.python',
        'mediapipe.tasks.python.vision',
        'cv2',
        'numpy',
        'PIL',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='羽毛球训练助手',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,          # No terminal window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,              # Add an .ico file here if you have one
)
