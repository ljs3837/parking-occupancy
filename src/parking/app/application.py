from __future__ import annotations

import sys

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import QApplication, QMessageBox

from parking.app.paths import DATA_DIR
from parking.app.shell import AppShell


def _ui_font() -> QFont:
    """Windows는 Segoe/맑은 고딕, Mac은 Apple 고딕. 없는 글꼴은 다음 후보를 쓴다."""
    families = set(QFontDatabase.families())
    for name in ("Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo", "Helvetica Neue"):
        if name in families:
            return QFont(name, 10)
    font = QFont()
    font.setPointSize(10)
    return font


def run() -> int:
    scene_flags = {"--carla-large": "market", "--carla-neighborhood": "neighborhood", "--carla-live": "town04"}
    scene = next((name for flag, name in scene_flags.items() if flag in sys.argv[1:]), None)
    app = QApplication([arg for arg in sys.argv if arg not in scene_flags])
    app.setStyle("Fusion")
    app.setApplicationName("Parking Occupancy")
    app.setFont(_ui_font())

    win = AppShell()
    if scene:
        win.showMaximized()
        win.goto("monitor")
        win.monitor.live_scene.setCurrentIndex(win.monitor.live_scene.findData(scene))
        if scene != "town04":
            win.monitor.detect_box.setChecked(False)
        QTimer.singleShot(0, win.monitor.connect_carla_live)
    else:
        win.show()

    if not DATA_DIR.exists():
        QMessageBox.warning(win, "알림", f"data 폴더가 없습니다.\n{DATA_DIR}")

    return app.exec()
