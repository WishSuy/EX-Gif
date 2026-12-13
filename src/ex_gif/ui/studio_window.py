from __future__ import annotations

import ctypes
import hashlib
import json
import sys
from pathlib import Path

from PySide6 import QtCore, QtGui, QtNetwork, QtWebChannel, QtWebEngineCore, QtWebEngineWidgets, QtWidgets

from ex_gif.config import ASSETS_DIR, PROJECT_ROOT, AppConfig
from ex_gif.server import StudioServer

SUPPORTED_EXTS = {".gif", ".webp", ".png", ".apng", ".jpg", ".jpeg", ".bmp"}


def _enable_windows_dark_titlebar(win: QtWidgets.QWidget) -> None:
    """Enable native Windows 10/11 dark titlebar via DWM."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(win.winId())
        val = ctypes.c_int(1)
        dwmapi = ctypes.windll.dwmapi
        # Attribute 20 on Windows 11 / 20H1+, fallback 19 on older Win10
        res = dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
        if res != 0:
            dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


class DesktopBridge(QtCore.QObject):
    """QWebChannel bridge exposing native Windows file and folder pickers to JS."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self._parent = parent

    @QtCore.Slot(result=list)
    def pickFiles(self) -> list[str]:
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self._parent,
            "选择表情包或动图文件",
            str(Path.home() / "Desktop"),
            "图像与动图 (*.gif *.webp *.png *.apng *.jpg *.jpeg *.bmp);;所有文件 (*.*)",
        )
        return files

    @QtCore.Slot(str, result=str)
    def pickFolder(self, current_dir: str) -> str:
        start = current_dir if current_dir and Path(current_dir).exists() else str(PROJECT_ROOT)
        return QtWidgets.QFileDialog.getExistingDirectory(self._parent, "选择目录", start)


def _inject_qwebchannel_script(page: QtWebEngineCore.QWebEnginePage) -> None:
    """Inject Qt's bundled qwebchannel.js at document creation (bypasses qrc:// block on http://)."""
    qfile = QtCore.QFile(":/qtwebchannel/qwebchannel.js")
    if not qfile.open(QtCore.QIODevice.OpenModeFlag.ReadOnly):
        return
    try:
        js_code = bytes(qfile.readAll()).decode("utf-8", errors="replace")
    finally:
        qfile.close()
    if not js_code:
        return
    script = QtWebEngineCore.QWebEngineScript()
    script.setName("qwebchannel")
    script.setSourceCode(js_code)
    script.setInjectionPoint(QtWebEngineCore.QWebEngineScript.InjectionPoint.DocumentCreation)
    script.setWorldId(QtWebEngineCore.QWebEngineScript.ScriptWorldId.MainWorld)
    script.setRunsOnSubFrames(False)
    page.scripts().insert(script)


class StudioWebPage(QtWebEngineCore.QWebEnginePage):
    """Custom page blocking accidental navigation to dropped external file URLs."""

    def acceptNavigationRequest(self, url: QtCore.QUrl, nav_type, is_main_frame: bool) -> bool:
        if url.scheme() == "file":
            return False
        return super().acceptNavigationRequest(url, nav_type, is_main_frame)


class StudioWebView(QtWebEngineWidgets.QWebEngineView):
    """QWebEngineView with native drag-and-drop forwarded cleanly to JS."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setPage(StudioWebPage(self))
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.NoContextMenu)
        self.setAcceptDrops(True)
        self.page().setBackgroundColor(QtGui.QColor("#090b10"))
        self._install_proxy_filter()

    def _install_proxy_filter(self) -> None:
        proxy = self.focusProxy()
        if proxy is not None:
            proxy.setAcceptDrops(True)
            proxy.installEventFilter(self)

    def _extract_supported_paths(self, mime: QtCore.QMimeData) -> list[str]:
        if not mime.hasUrls():
            return []
        paths: list[str] = []
        for url in mime.urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                paths.append(str(p))
        return paths

    def _set_js_drag_overlay(self, active: bool) -> None:
        self.page().runJavaScript(
            f"window.exSetDragOverlay && window.exSetDragOverlay({str(active).lower()});"
        )

    def _forward_drop(self, paths: list[str]) -> None:
        self._set_js_drag_overlay(False)
        if paths:
            payload = json.dumps(paths, ensure_ascii=False)
            self.page().runJavaScript(
                f"window.exOnNativeDrop && window.exOnNativeDrop({payload});"
            )

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        et = event.type()
        if et in (QtCore.QEvent.Type.DragEnter, QtCore.QEvent.Type.DragMove):
            drop_ev = event  # QDragEnterEvent / QDragMoveEvent
            if self._extract_supported_paths(drop_ev.mimeData()):
                drop_ev.acceptProposedAction()
                self._set_js_drag_overlay(True)
                return True
        elif et == QtCore.QEvent.Type.DragLeave:
            self._set_js_drag_overlay(False)
            return True
        elif et == QtCore.QEvent.Type.Drop:
            paths = self._extract_supported_paths(event.mimeData())
            if paths:
                event.acceptProposedAction()
                self._forward_drop(paths)
                return True
            self._set_js_drag_overlay(False)
        return super().eventFilter(watched, event)

    def childEvent(self, event: QtCore.QChildEvent) -> None:
        super().childEvent(event)
        if event.added():
            QtCore.QTimer.singleShot(0, self._install_proxy_filter)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if self._extract_supported_paths(event.mimeData()):
            event.acceptProposedAction()
            self._set_js_drag_overlay(True)
            return
        event.ignore()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        self._set_js_drag_overlay(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        paths = self._extract_supported_paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self._forward_drop(paths)
            return
        self._set_js_drag_overlay(False)
        event.ignore()


class StudioWindow(QtWidgets.QMainWindow):
    """Desktop shell window embedding EX-Gif Studio frontend and local server."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.setWindowTitle("EX-Gif Studio")
        self.resize(1360, 840)
        self.setMinimumSize(1080, 680)
        self.setStyleSheet("QMainWindow { background-color: #090b10; }")

        ico_path = ASSETS_DIR / "ex_gif.ico"
        if ico_path.exists():
            self.setWindowIcon(QtGui.QIcon(str(ico_path)))

        self.server = StudioServer(config)
        self.base_url = self.server.start()

        self.webview = StudioWebView(self)
        self.setCentralWidget(self.webview)

        self.channel = QtWebChannel.QWebChannel(self.webview.page())
        self.bridge = DesktopBridge(self)
        self.channel.registerObject("exBridge", self.bridge)
        self.webview.page().setWebChannel(self.channel)
        _inject_qwebchannel_script(self.webview.page())
        self.webview.load(QtCore.QUrl(f"{self.base_url}/"))

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        _enable_windows_dark_titlebar(self)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.server.stop()
        super().closeEvent(event)


SINGLE_INSTANCE_NAME = (
    f"EX-Gif-Studio-{hashlib.md5(str(PROJECT_ROOT).lower().encode('utf-8')).hexdigest()[:10]}"
)


def _bring_to_front(win: QtWidgets.QMainWindow) -> None:
    """Restore, raise, and activate an existing StudioWindow (even if started with SW_HIDE)."""
    state = (win.windowState() & ~QtCore.Qt.WindowState.WindowMinimized) | QtCore.Qt.WindowState.WindowActive
    win.setWindowState(state)
    win.setVisible(True)
    win.showNormal()
    win.raise_()
    win.activateWindow()
    if sys.platform == "win32":
        try:
            hwnd = int(win.winId())
            ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


def launch_studio_gui() -> int:
    """Launch EX-Gif Studio desktop application with single-instance foreground activation."""
    probe = QtNetwork.QLocalSocket()
    probe.connectToServer(SINGLE_INSTANCE_NAME)
    if probe.waitForConnected(300):
        probe.write(b"RAISE")
        probe.flush()
        probe.waitForBytesWritten(300)
        probe.disconnectFromServer()
        return 0

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setApplicationName("EX-Gif Studio")
    ico_path = ASSETS_DIR / "ex_gif.ico"
    if ico_path.exists():
        app.setWindowIcon(QtGui.QIcon(str(ico_path)))

    QtNetwork.QLocalServer.removeServer(SINGLE_INSTANCE_NAME)
    local_server = QtNetwork.QLocalServer(app)
    local_server.listen(SINGLE_INSTANCE_NAME)

    win = StudioWindow()

    def _on_new_instance() -> None:
        while local_server.hasPendingConnections():
            sock = local_server.nextPendingConnection()
            if sock is not None:
                sock.waitForReadyRead(100)
                sock.close()
        _bring_to_front(win)

    local_server.newConnection.connect(_on_new_instance)
    app.aboutToQuit.connect(local_server.close)

    _bring_to_front(win)
    return app.exec()
