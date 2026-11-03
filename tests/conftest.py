"""CompPost 回归测试套件的共享配置。"""
import os
import sys

# 无头环境：Qt 走 offscreen 平台插件；matplotlib 默认 Agg。
# 个别模块（如 PDOStools.view）在 import 时会显式切到 qtagg，offscreen 下同样可用。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest  # noqa: E402  (must come after env setup)


@pytest.fixture(scope="session")
def qapp():
    """整个测试会话共用一个 QApplication（Qt 要求进程内单例）。"""
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
