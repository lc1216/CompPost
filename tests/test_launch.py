"""Shared standalone launcher: top-level worker cleanup and PDF action."""
import threading

from PyQt6.QtWidgets import QMessageBox, QWidget

from comppost_core.worker import ComputeWorker, shutdown_workers
from comppost_launch import ToolWindow


class _Spinner(ComputeWorker):
    def __init__(self, started_event=None):
        super().__init__()
        self._started = started_event

    def run(self):
        if self._started is not None:
            self._started.set()
        while not self.isInterruptionRequested():
            self.msleep(2)


class _DummyWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None


def test_tool_window_close_stops_child_worker(qapp):
    w = ToolWindow("DemoTool", _DummyWidget, "Demo", size=(300, 200))
    started = threading.Event()
    worker = _Spinner(started)
    worker.setParent(w.tool_widget)
    w.tool_widget.worker = worker
    try:
        worker.start()
        assert started.wait(2.0), "worker thread did not start"
        w.close()
        assert not worker.isRunning(), "top-level closeEvent did not stop child worker"
    finally:
        w.deleteLater()


def test_tool_window_exposes_pdf_report_action(qapp):
    w = ToolWindow("DemoTool", _DummyWidget, "Demo", size=(300, 200))
    try:
        assert w.btn_pdf is not None
        assert "PDF" in w.btn_pdf.text()
    finally:
        w.deleteLater()


def test_tool_window_empty_pdf_report_shows_message(qapp, monkeypatch):
    calls = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda *args, **kwargs: calls.append(args)))
    w = ToolWindow("DemoTool", _DummyWidget, "Demo", size=(300, 200))
    try:
        w.export_pdf_report()
        assert calls, "expected an informative message when there is nothing to export"
    finally:
        w.deleteLater()


def test_workspace_builds_first_module_on_startup(qapp):
    """统一主窗口启动时必须显式构建首个 tab，否则首屏空白。"""
    from comppost_workspace import CompPostWorkspaceWindow

    window = CompPostWorkspaceWindow()
    try:
        assert window.routes[0]["instance"] is not None
        assert window.main_stack.currentIndex() == 0
    finally:
        window.close()
        window.deleteLater()


def test_shutdown_workers_reports_still_running_after_timeout(qapp):
    class _SlowStop(ComputeWorker):
        def __init__(self, started_event):
            super().__init__()
            self._started = started_event

        def run(self):
            self._started.set()
            self.msleep(200)

    started = threading.Event()
    root = QWidget()
    worker = _SlowStop(started)
    worker.setParent(root)
    worker.start()
    try:
        assert started.wait(2.0), "worker thread did not start"
        remaining = shutdown_workers(root, timeout_ms=10)
        assert worker in remaining
        assert worker.wait(3000), "worker did not finish"
    finally:
        root.deleteLater()
