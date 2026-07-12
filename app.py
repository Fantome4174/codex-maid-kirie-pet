from __future__ import annotations

import ctypes
import html
import json
import logging
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from ctypes import wintypes
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from PIL import Image, ImageFilter
from PySide6.QtCore import QPoint, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QPainter,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

try:
    from variant_config import (
        ENABLE_QWEN,
        ENABLED_CHARACTERS,
        VARIANT_APP_NAME,
        VARIANT_TITLE,
    )
except ImportError:
    ENABLE_QWEN = True
    ENABLED_CHARACTERS = ("milk-dragon", "maid-kirie")
    VARIANT_APP_NAME = "CodexFloatingPet"
    VARIANT_TITLE = "Codex 悬浮宠物"


APP_NAME = VARIANT_APP_NAME
WINDOW_WIDTH = 144
WINDOW_HEIGHT = 178
FRAME_SIZE = 128
FRAME_LEFT = 8
MONITOR_INTERVAL_SECONDS = 0.45
USAGE_REFRESH_SECONDS = 30.0
IDLE_ANIMATIONS = ("idle", "book", "sleep")
EMOTION_ANIMATIONS = {
    "happy": "开心",
    "sad": "悲伤",
    "angry": "愤怒",
}
EMOTION_MODES = {"auto": "自动切换", "neutral": "关闭情绪", **EMOTION_ANIMATIONS}
ANIMATION_FPS = {
    "idle": 24,
    "book": 24,
    "sleep": 24,
    "thinking": 24,
    "completed": 24,
    "drag": 24,
}
TRANSITION_DURATION_SECONDS = 0.28
FPS_OPTIONS = (2, 3, 8, 12, 24)
DEFAULT_FPS = 24
IMAGE_SET_OPTIONS = {
    "smooth24": ("总状态图（二十四帧）", "assets/frames"),
    "original8": ("原始八帧", "assets/frames_original"),
}
DEFAULT_IMAGE_SET = "smooth24"
CHARACTER_MILK_DRAGON = "milk-dragon"
CHARACTER_MAID_KIRIE = "maid-kirie"
OLLAMA_MODEL = "qwen3:4b-instruct"
OLLAMA_API = "http://127.0.0.1:11434"
OLLAMA_MODELS_DIR = Path("D:/OllamaModels")
SYSTEM_PROMPT = (
    "你是桌面宠物奶龙，正在陪伴用户使用电脑。"
    "请用简短、自然、友善的中文回答，通常不超过三句话。"
)


def build_chat_payload(history: list[dict[str, str]], text: str) -> bytes:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history[-10:],
        {"role": "user", "content": text},
    ]
    return json.dumps(
        {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "keep_alive": "5m",
            "options": {"num_ctx": 4096, "temperature": 0.8},
        },
        ensure_ascii=False,
    ).encode("utf-8")


def resource_path(relative: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return root / relative


def data_directory() -> Path:
    preferred = Path(os.environ.get("CODEX_PET_DATA_ROOT", "D:/CodexPetData")) / APP_NAME
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / APP_NAME
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


LOG_PATH = data_directory() / "pet.log"
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    encoding="utf-8",
)


def classify_record(record: dict) -> str | None:
    record_type = record.get("type")
    payload = record.get("payload") or {}
    if record_type == "event_msg":
        event_type = payload.get("type")
        if event_type == "task_started":
            return "working"
        if event_type == "task_complete":
            return "completed"
        if event_type in {"turn_aborted", "task_aborted", "turn_cancelled"}:
            return "aborted"

    if record_type == "response_item" and payload.get("type") == "message":
        if payload.get("role") == "developer":
            text = " ".join(
                str(item.get("text", ""))
                for item in payload.get("content", [])
                if isinstance(item, dict)
            )
            if "<turn_aborted>" in text:
                return "aborted"
    return None


@dataclass(frozen=True)
class TokenUsage:
    context_tokens: int
    context_window: int
    cumulative_tokens: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    primary_used_percent: float | None = None
    secondary_used_percent: float | None = None
    primary_resets_at: int | None = None
    secondary_resets_at: int | None = None

    @property
    def context_percent(self) -> float:
        if self.context_window <= 0:
            return 0.0
        return min(100.0, self.context_tokens * 100.0 / self.context_window)


def parse_token_usage(record: dict) -> TokenUsage | None:
    if record.get("type") != "event_msg":
        return None
    payload = record.get("payload") or {}
    if payload.get("type") != "token_count":
        return None
    info = payload.get("info") or {}
    current = info.get("last_token_usage") or {}
    cumulative = info.get("total_token_usage") or {}

    def number(mapping: dict, key: str) -> int:
        try:
            return max(0, int(mapping.get(key, 0) or 0))
        except (TypeError, ValueError):
            return 0

    return TokenUsage(
        context_tokens=number(current, "total_tokens"),
        context_window=number(info, "model_context_window"),
        cumulative_tokens=number(cumulative, "total_tokens"),
        input_tokens=number(current, "input_tokens"),
        output_tokens=number(current, "output_tokens"),
        cached_input_tokens=number(current, "cached_input_tokens"),
    )


def compact_tokens(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.0f}K"
    return str(value)


def latest_token_usage_from_file(path: Path) -> TokenUsage | None:
    """Read the newest recorded quota snapshot without loading a whole session."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - 2 * 1024 * 1024))
            data = handle.read()
        if size > len(data):
            _, _, data = data.partition(b"\n")
        for line in reversed(data.splitlines()):
            try:
                usage = parse_token_usage(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if usage is not None:
                return usage
    except OSError:
        return None
    return None


_OFFICIAL_USAGE_CACHE_LOCK = threading.Lock()
_OFFICIAL_USAGE_CACHE: tuple[float, TokenUsage] | None = None


def _codex_app_server_executable() -> Path | None:
    npm_root = Path(os.environ.get("APPDATA", "")) / "npm/node_modules/@openai"
    if npm_root.exists():
        candidates = sorted(
            npm_root.glob("**/vendor/x86_64-pc-windows-msvc/bin/codex.exe"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return None


def _wait_json_rpc_response(
    output: queue.Queue[str], request_id: int, timeout: float
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            line = output.get(timeout=min(0.5, deadline - time.monotonic()))
        except queue.Empty:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("id") == request_id:
            return message
    raise TimeoutError(f"Codex app-server request {request_id} timed out")


def read_official_codex_usage() -> TokenUsage | None:
    """Read the same account rate-limit snapshot used by the Codex app."""
    global _OFFICIAL_USAGE_CACHE
    with _OFFICIAL_USAGE_CACHE_LOCK:
        now = time.monotonic()
        if _OFFICIAL_USAGE_CACHE and now - _OFFICIAL_USAGE_CACHE[0] < 10.0:
            return _OFFICIAL_USAGE_CACHE[1]
        executable = _codex_app_server_executable()
        if executable is None:
            return None
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        process = subprocess.Popen(
            [str(executable), "app-server", "--stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=creationflags,
        )
        output: queue.Queue[str] = queue.Queue()

        def read_output() -> None:
            if process.stdout is None:
                return
            for line in process.stdout:
                output.put(line.rstrip())

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()

        def send(message: dict) -> None:
            if process.stdin is None:
                raise RuntimeError("Codex app-server stdin unavailable")
            process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
            process.stdin.flush()

        try:
            send(
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "clientInfo": {
                            "name": "codex-floating-pet",
                            "version": "1.0.1",
                        },
                        "capabilities": {"experimentalApi": True},
                    },
                }
            )
            initialized = _wait_json_rpc_response(output, 1, 10.0)
            if "error" in initialized:
                raise RuntimeError(str(initialized["error"]))
            send({"method": "initialized", "params": {}})
            send({"id": 2, "method": "account/rateLimits/read", "params": {}})
            response = _wait_json_rpc_response(output, 2, 15.0)
            if "error" in response:
                raise RuntimeError(str(response["error"]))
            snapshot = (response.get("result") or {}).get("rateLimits") or {}
            primary = snapshot.get("primary") or {}
            secondary = snapshot.get("secondary") or {}
            usage = TokenUsage(
                context_tokens=0,
                context_window=0,
                cumulative_tokens=0,
                input_tokens=0,
                output_tokens=0,
                cached_input_tokens=0,
                primary_used_percent=float(primary.get("usedPercent", 0)),
                secondary_used_percent=float(secondary.get("usedPercent", 0)),
                primary_resets_at=primary.get("resetsAt"),
                secondary_resets_at=secondary.get("resetsAt"),
            )
            _OFFICIAL_USAGE_CACHE = (time.monotonic(), usage)
            return usage
        except Exception:
            logging.exception("Official Codex usage query failed")
            return None
        finally:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()


class CodexUsageMonitor(threading.Thread):
    def __init__(self, events: queue.Queue[tuple[str, object]], stop_event: threading.Event):
        super().__init__(name="CodexUsageMonitor", daemon=True)
        self.events = events
        self.stop_event = stop_event

    def run(self) -> None:
        while not self.stop_event.is_set():
            usage = read_official_codex_usage()
            if usage is not None:
                self.events.put(("tokens", usage))
                logging.info(
                    "Official Codex limits: five_hour=%s weekly=%s",
                    usage.primary_used_percent,
                    usage.secondary_used_percent,
                )
            self.stop_event.wait(USAGE_REFRESH_SECONDS)


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(wintypes.ULONG)),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def codex_process_running() -> bool:
    if os.name != "nt":
        return False
    kernel32 = ctypes.windll.kernel32
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snapshot in (0, -1):
        return False
    entry = PROCESSENTRY32W()
    entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
    found = False
    try:
        success = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while success:
            if entry.szExeFile.lower() in {"codex.exe", "codex"}:
                found = True
                break
            success = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return found


class CodexSessionMonitor(threading.Thread):
    def __init__(self, events: queue.Queue[tuple[str, object]], stop_event: threading.Event):
        super().__init__(name="CodexSessionMonitor", daemon=True)
        self.events = events
        self.stop_event = stop_event
        self.sessions_root = Path.home() / ".codex" / "sessions"
        self.current_file: Path | None = None
        self.position = 0
        self.buffer = b""
        self.last_emitted: str | None = None
        self.last_scan = 0.0
        self.last_usage_refresh = 0.0
        self.alive = False

    def _newest_session(self) -> Path | None:
        newest: tuple[float, Path] | None = None
        if not self.sessions_root.exists():
            return None
        for path in self.sessions_root.rglob("*.jsonl"):
            try:
                modified = path.stat().st_mtime
            except OSError:
                continue
            if newest is None or modified > newest[0]:
                newest = (modified, path)
        return newest[1] if newest else None

    def _baseline(self, path: Path) -> None:
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                start = max(0, size - 1024 * 1024)
                handle.seek(start)
                data = handle.read()
            if start:
                _, _, data = data.partition(b"\n")
            latest: str | None = None
            latest_usage: TokenUsage | None = None
            for line in data.splitlines():
                try:
                    record = json.loads(line)
                    event = classify_record(record)
                    usage = parse_token_usage(record)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if event:
                    latest = event
                if usage:
                    latest_usage = usage
            if latest_usage:
                self._emit_token_usage(latest_usage)
                self.last_usage_refresh = time.monotonic()
            if latest == "working":
                self._emit("working")
            elif self.alive:
                self._emit("idle")
            self.position = size
            self.buffer = b""
        except OSError:
            self.position = 0

    def _emit(self, state: str) -> None:
        if state == self.last_emitted and state not in {"completed", "aborted"}:
            return
        self.last_emitted = state
        self.events.put((state, time.time()))
        logging.info("Codex state: %s", state)

    def _emit_token_usage(self, usage: TokenUsage) -> None:
        self.events.put(("tokens", usage))
        logging.info(
            "Token usage: context=%s/%s cumulative=%s",
            usage.context_tokens,
            usage.context_window,
            usage.cumulative_tokens,
        )

    def _read_appended(self) -> None:
        if self.current_file is None:
            return
        try:
            size = self.current_file.stat().st_size
            if size < self.position:
                self.position = 0
                self.buffer = b""
            if size == self.position:
                return
            with self.current_file.open("rb") as handle:
                handle.seek(self.position)
                data = self.buffer + handle.read()
            self.position = size
            lines = data.split(b"\n")
            self.buffer = lines.pop() if lines else b""
            for line in lines:
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    state = classify_record(record)
                    usage = parse_token_usage(record)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if state:
                    self._emit(state)
                if usage:
                    self._emit_token_usage(usage)
        except OSError:
            return

    def run(self) -> None:
        while not self.stop_event.is_set():
            is_alive = codex_process_running()
            if is_alive != self.alive:
                self.alive = is_alive
                self._emit("idle" if is_alive else "offline")
            now = time.monotonic()
            if is_alive and now - self.last_scan >= 2.0:
                self.last_scan = now
                newest = self._newest_session()
                if newest is not None and newest != self.current_file:
                    self.current_file = newest
                    self._baseline(newest)
            if is_alive:
                self._read_appended()
                if (
                    self.current_file is not None
                    and now - self.last_usage_refresh >= USAGE_REFRESH_SECONDS
                ):
                    self.last_usage_refresh = now
                    usage = latest_token_usage_from_file(self.current_file)
                    if usage is not None:
                        self._emit_token_usage(usage)
            self.stop_event.wait(MONITOR_INTERVAL_SECONDS)


@dataclass
class AnimationState:
    name: str
    frames: list[QPixmap]
    fps: int
    loop: bool
    started_at: float
    on_finished: Callable[[], None] | None = None


class ChatDialog(QDialog):
    def __init__(self, pet: "FloatingPet") -> None:
        super().__init__(pet)
        self.pet = pet
        self.drag_offset = QPoint()
        self.setWindowTitle("奶龙 · 本地 Qwen")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(350, 430)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 14, 14, 14)
        self.card = QFrame()
        self.card.setObjectName("chatCard")
        root_layout.addWidget(self.card)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 7)
        shadow.setColor(QColor(38, 32, 20, 90))
        self.card.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(10)
        header = QHBoxLayout()
        avatar = QLabel()
        avatar.setFixedSize(38, 38)
        avatar.setPixmap(
            pet.animations["idle"][0].scaled(
                36,
                36,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title = QLabel("奶龙助手")
        title.setObjectName("chatTitle")
        self.model_status = QLabel("Qwen 本地模型 · 就绪")
        self.model_status.setObjectName("modelStatus")
        title_box.addWidget(title)
        title_box.addWidget(self.model_status)
        close_button = QPushButton("×")
        close_button.setObjectName("closeButton")
        close_button.setFixedSize(30, 30)
        close_button.clicked.connect(self.close)
        header.addWidget(avatar)
        header.addLayout(title_box, 1)
        header.addWidget(close_button)

        self.history = QTextBrowser()
        self.history.setObjectName("chatHistory")
        self.history.setFrameShape(QFrame.Shape.NoFrame)
        self.history.setPlaceholderText("在这里和奶龙聊聊天吧……")
        self.history.document().setDefaultStyleSheet(
            "body{font-family:'Microsoft YaHei UI';font-size:13px;color:#29251f;}"
        )

        privacy = QLabel("仅在本机处理 · 不启用麦克风")
        privacy.setObjectName("privacyText")
        privacy.setAlignment(Qt.AlignmentFlag.AlignCenter)
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.input = QLineEdit()
        self.input.setObjectName("chatInput")
        self.input.setPlaceholderText("和奶龙说点什么……")
        self.input.setMinimumHeight(38)
        self.send_button = QPushButton("发送")
        self.send_button.setObjectName("sendButton")
        self.send_button.setFixedSize(64, 38)
        input_row.addWidget(self.input, 1)
        input_row.addWidget(self.send_button)
        layout.addLayout(header)
        layout.addWidget(self.history, 1)
        layout.addWidget(privacy)
        layout.addLayout(input_row)
        self.send_button.clicked.connect(self._send)
        self.input.returnPressed.connect(self._send)
        self.setStyleSheet(
            """
            QFrame#chatCard {
                background: #fffaf0;
                border: 1px solid #eadbb9;
                border-radius: 20px;
            }
            QLabel#chatTitle {
                color: #2d281f;
                font-family: 'Microsoft YaHei UI';
                font-size: 15px;
                font-weight: 700;
            }
            QLabel#modelStatus, QLabel#privacyText {
                color: #8b7b5e;
                font-family: 'Microsoft YaHei UI';
                font-size: 10px;
            }
            QTextBrowser#chatHistory {
                background: #fffdf8;
                border: 1px solid #eee1c6;
                border-radius: 14px;
                padding: 9px;
                selection-background-color: #f2c84b;
            }
            QLineEdit#chatInput {
                background: white;
                color: #2d281f;
                border: 1px solid #e5d6b7;
                border-radius: 18px;
                padding: 0 13px;
                font-family: 'Microsoft YaHei UI';
                font-size: 12px;
            }
            QLineEdit#chatInput:focus { border: 1px solid #e0ad2f; }
            QPushButton#sendButton {
                background: #f4c542;
                color: #302813;
                border: none;
                border-radius: 18px;
                font-family: 'Microsoft YaHei UI';
                font-weight: 700;
            }
            QPushButton#sendButton:hover { background: #ffd65d; }
            QPushButton#sendButton:pressed { background: #dda921; }
            QPushButton#sendButton:disabled { background: #e5dcc7; color: #9c927e; }
            QPushButton#closeButton {
                background: transparent;
                color: #8b7b5e;
                border: none;
                border-radius: 15px;
                font-size: 20px;
            }
            QPushButton#closeButton:hover { background: #f2e6cc; color: #4d4332; }
            QScrollBar:vertical {
                background: transparent;
                width: 7px;
                margin: 4px 0;
            }
            QScrollBar::handle:vertical {
                background: #d8c59f;
                min-height: 28px;
                border-radius: 3px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            """
        )

    def _message_html(self, role: str, text: str) -> str:
        safe = html.escape(text).replace("\n", "<br>")
        if role == "user":
            return (
                "<table width='100%' cellspacing='4'><tr>"
                "<td width='18%'></td><td bgcolor='#f5ce59' style='padding:8px;'>"
                f"{safe}</td></tr></table>"
            )
        if role == "error":
            return (
                "<table width='100%' cellspacing='4'><tr>"
                "<td bgcolor='#f9dddd' style='padding:8px;color:#9c2f2f;'>"
                f"{safe}</td><td width='18%'></td></tr></table>"
            )
        return (
            "<table width='100%' cellspacing='4'><tr>"
            "<td bgcolor='#f1eadc' style='padding:8px;'>"
            f"{safe}</td><td width='18%'></td></tr></table>"
        )

    def _send(self) -> None:
        text = self.input.text().strip()
        if not text or not self.input.isEnabled():
            return
        self.history.append(self._message_html("user", text))
        self.input.clear()
        self.set_busy(True, "Qwen 正在思考……")
        self.pet._send_chat_message(text)

    def set_busy(self, busy: bool, status: str) -> None:
        self.model_status.setText(status)
        self.input.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        if not busy:
            self.input.setFocus()

    def add_response(self, text: str) -> None:
        self.history.append(self._message_html("assistant", text))
        self.history.verticalScrollBar().setValue(self.history.verticalScrollBar().maximum())
        self.set_busy(False, "Qwen 本地模型 · 就绪")

    def add_error(self, text: str) -> None:
        self.history.append(self._message_html("error", text))
        self.set_busy(False, "模型暂时不可用")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 68:
            self.drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton and not self.drag_offset.isNull():
            self.move(event.globalPosition().toPoint() - self.drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self.drag_offset = QPoint()
        super().mouseReleaseEvent(event)


class FloatingPet(QWidget):
    chat_response_ready = Signal(str)
    chat_error_ready = Signal(str)

    def __init__(self, character_id: str = CHARACTER_MILK_DRAGON) -> None:
        super().__init__()
        self.character_id = character_id
        self.is_maid = character_id == CHARACTER_MAID_KIRIE
        self.setWindowTitle("雾枝少女" if self.is_maid else "奶龙悬浮宠物")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFixedSize(WINDOW_WIDTH, WINDOW_HEIGHT)

        self.config_path = data_directory() / "config.json"
        self.config = self._load_config()
        configured_fps = int(self.config.get("animation_fps", DEFAULT_FPS))
        self.animation_fps = configured_fps if configured_fps in FPS_OPTIONS else DEFAULT_FPS
        configured_image_set = str(self.config.get("image_set", DEFAULT_IMAGE_SET))
        self.image_set = (
            configured_image_set
            if configured_image_set in IMAGE_SET_OPTIONS
            else DEFAULT_IMAGE_SET
        )
        self.monitor_events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.stop_event = threading.Event()
        self.monitor = CodexSessionMonitor(self.monitor_events, self.stop_event)
        self.monitor.start()
        self.usage_monitor = CodexUsageMonitor(self.monitor_events, self.stop_event)
        self.usage_monitor.start()

        if self.is_maid:
            maid_animations = self._load_maid_animations()
            self.animation_sets = {
                set_id: maid_animations for set_id in IMAGE_SET_OPTIONS
            }
        else:
            self.animation_sets = {
                set_id: self._load_animations(relative_path)
                for set_id, (_, relative_path) in IMAGE_SET_OPTIONS.items()
            }
        self.animations = self.animation_sets[self.image_set]
        self.animation: AnimationState | None = None
        self.current_monitor_state = "offline"
        self.dragging = False
        self.drag_offset = QPoint()
        self.next_idle_switch = time.monotonic() + random.uniform(16, 28)
        self.current_idle = "idle"
        configured_emotion = str(self.config.get("emotion_mode", "auto"))
        self.emotion_mode = (
            configured_emotion if configured_emotion in EMOTION_MODES else "auto"
        )
        self._last_displayed_index = -1
        self.transition_from: QPixmap | None = None
        self.transition_started_at = 0.0
        self.status_text = "Codex 状态检测中"
        self.show_status = bool(self.config.get("show_status", True))
        self.show_token_usage = bool(self.config.get("show_token_usage", True))
        self.token_usage: TokenUsage | None = None
        self.token_usage_text = "5H USAGE --"
        self.token_usage_refreshed_at: datetime | None = None
        self.official_usage_refreshed_at: datetime | None = None
        self.dialogue_model_enabled = ENABLE_QWEN and bool(
            self.config.get("dialogue_model_enabled", False)
        )
        self.chat_dialog: ChatDialog | None = None
        self.chat_messages: list[dict[str, str]] = []
        self.ollama_process: subprocess.Popen | None = None
        self.chat_response_ready.connect(self._show_chat_response)
        self.chat_error_ready.connect(self._show_chat_error)

        screen = QApplication.primaryScreen().availableGeometry()
        right_margin = 210 if self.is_maid else 42
        default_x = max(screen.left(), screen.right() - WINDOW_WIDTH - right_margin)
        default_y = max(screen.top(), screen.bottom() - WINDOW_HEIGHT - 86)
        position_prefix = "maid_" if self.is_maid else ""
        self.position_x_key = f"{position_prefix}x"
        self.position_y_key = f"{position_prefix}y"
        x = int(self.config.get(self.position_x_key, default_x))
        y = int(self.config.get(self.position_y_key, default_y))
        x = min(max(screen.left(), x), screen.right() - WINDOW_WIDTH + 1)
        y = min(max(screen.top(), y), screen.bottom() - WINDOW_HEIGHT + 1)
        self.move(x, y)

        self._build_menu()
        self._play("sleep", loop=True)

        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(50)
        self.animation_timer.timeout.connect(self._tick)
        self.animation_timer.start()
        self.monitor_timer = QTimer(self)
        self.monitor_timer.setInterval(100)
        self.monitor_timer.timeout.connect(self._drain_monitor_events)
        self.monitor_timer.start()

    def _load_config(self) -> dict:
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"show_status": True, "animation_fps": DEFAULT_FPS}

    def _save_config(self) -> None:
        try:
            latest = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(latest, dict):
                self.config.update(latest)
        except (OSError, json.JSONDecodeError):
            pass
        self.config[self.position_x_key] = self.x()
        self.config[self.position_y_key] = self.y()
        self.config["show_status"] = self.show_status
        self.config["show_token_usage"] = self.show_token_usage
        self.config["animation_fps"] = self.animation_fps
        self.config["image_set"] = self.image_set
        self.config["dialogue_model_enabled"] = self.dialogue_model_enabled
        self.config["emotion_mode"] = self.emotion_mode
        self.config_path.write_text(
            json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _smooth_image(image: Image.Image, *, remove_purple_spill: bool) -> QPixmap:
        image = image.convert("RGBA")
        image = image.convert("RGBa").resize(
            (FRAME_SIZE, FRAME_SIZE), Image.Resampling.LANCZOS
        ).convert("RGBA")
        alpha = image.getchannel("A")
        sharpened = image.convert("RGB").filter(
            ImageFilter.UnsharpMask(radius=0.6, percent=75, threshold=3)
        )
        sharpened.putalpha(alpha)
        if remove_purple_spill:
            pixels = sharpened.load()
            for y in range(sharpened.height):
                for x in range(sharpened.width):
                    red, green, blue, _pixel_alpha = pixels[x, y]
                    purple_spill = red > 70 and blue > 70 and green * 1.35 < min(red, blue)
                    if purple_spill:
                        pixels[x, y] = (red, green, blue, 0)
        raw = sharpened.tobytes("raw", "RGBA")
        qimage = QImage(
            raw,
            FRAME_SIZE,
            FRAME_SIZE,
            FRAME_SIZE * 4,
            QImage.Format.Format_RGBA8888,
        ).copy()
        return QPixmap.fromImage(qimage)

    @classmethod
    def _smooth_pixmap(cls, path: Path) -> QPixmap:
        return cls._smooth_image(Image.open(path), remove_purple_spill=True)

    def _load_maid_animations(self) -> dict[str, list[QPixmap]]:
        atlas = Image.open(resource_path("assets/maid-kirie.webp")).convert("RGBA")
        if atlas.size != (1536, 2288):
            raise RuntimeError(f"Unexpected maid atlas size: {atlas.size}")
        state_rows = {
            "idle": (0, 6),
            "book": (8, 6),
            "sleep": (6, 6),
            "thinking": (7, 6),
            "completed": (3, 4),
            "drag": (1, 8),
        }
        animations: dict[str, list[QPixmap]] = {}
        for state, (row, frame_count) in state_rows.items():
            frames = []
            for column in range(frame_count):
                cell = atlas.crop(
                    (column * 192, row * 208, (column + 1) * 192, (row + 1) * 208)
                )
                frames.append(self._smooth_image(cell, remove_purple_spill=False))
            animations[state] = frames
        return animations

    def _load_animations(self, relative_path: str) -> dict[str, list[QPixmap]]:
        result: dict[str, list[QPixmap]] = {}
        frame_root = resource_path(relative_path)
        for state_dir in sorted(path for path in frame_root.iterdir() if path.is_dir()):
            frames = [self._smooth_pixmap(path) for path in sorted(state_dir.glob("*.png"))]
            if frames:
                result[state_dir.name] = frames
        required = {
            "idle",
            "book",
            "sleep",
            "thinking",
            "completed",
            "drag",
            *EMOTION_ANIMATIONS,
        }
        missing = sorted(required.difference(result))
        if missing:
            raise RuntimeError(f"Missing animation assets: {', '.join(missing)}")
        return result

    def _build_menu(self) -> None:
        self.menu = QMenu(self)
        switch_action = self.menu.addAction("立即切换待机动作")
        switch_action.triggered.connect(self._choose_idle)
        self.status_action = QAction("显示状态文字", self, checkable=True)
        self.status_action.setChecked(self.show_status)
        self.status_action.toggled.connect(self._toggle_status)
        self.menu.addAction(self.status_action)
        self.token_action = QAction("显示令牌用量", self, checkable=True)
        self.token_action.setChecked(self.show_token_usage)
        self.token_action.toggled.connect(self._toggle_token_usage)
        self.menu.addAction(self.token_action)

        emotion_menu = self.menu.addMenu("奶龙情绪")
        emotion_menu.setEnabled(not self.is_maid)
        self.emotion_group = QActionGroup(self)
        self.emotion_group.setExclusive(True)
        self.emotion_actions: dict[str, QAction] = {}
        for mode, label in EMOTION_MODES.items():
            action = QAction(label, self, checkable=True)
            action.setChecked(mode == self.emotion_mode)
            action.triggered.connect(
                lambda checked=False, selected_mode=mode: self._set_emotion_mode(
                    selected_mode
                )
            )
            self.emotion_group.addAction(action)
            emotion_menu.addAction(action)
            self.emotion_actions[mode] = action

        if ENABLE_QWEN:
            self.dialogue_action = QAction("启用本地 Qwen 对话", self, checkable=True)
            self.dialogue_action.setChecked(self.dialogue_model_enabled)
            self.dialogue_action.toggled.connect(self._toggle_dialogue_model)
            self.menu.addAction(self.dialogue_action)
            self.open_chat_action = self.menu.addAction("打开文字对话")
            self.open_chat_action.setEnabled(self.dialogue_model_enabled)
            self.open_chat_action.triggered.connect(self._open_chat_dialog)

        image_set_menu = self.menu.addMenu("状态图组")
        image_set_menu.setEnabled(not self.is_maid)
        self.image_set_group = QActionGroup(self)
        self.image_set_group.setExclusive(True)
        self.image_set_actions: dict[str, QAction] = {}
        for set_id, (label, _) in IMAGE_SET_OPTIONS.items():
            action = QAction(label, self, checkable=True)
            action.setChecked(set_id == self.image_set)
            action.triggered.connect(
                lambda checked=False, selected_set=set_id: self._set_image_set(selected_set)
            )
            self.image_set_group.addAction(action)
            image_set_menu.addAction(action)
            self.image_set_actions[set_id] = action

        frame_rate_menu = self.menu.addMenu("动画帧率")
        self.frame_rate_group = QActionGroup(self)
        self.frame_rate_group.setExclusive(True)
        self.frame_rate_actions: dict[int, QAction] = {}
        for fps in FPS_OPTIONS:
            action = QAction(f"每秒 {fps} 帧", self, checkable=True)
            action.setChecked(fps == self.animation_fps)
            action.triggered.connect(
                lambda checked=False, selected_fps=fps: self._set_animation_fps(selected_fps)
            )
            self.frame_rate_group.addAction(action)
            frame_rate_menu.addAction(action)
            self.frame_rate_actions[fps] = action

        self.autostart_action = QAction("开机自动启动", self, checkable=True)
        self.autostart_action.setChecked(self._autostart_enabled())
        self.autostart_action.toggled.connect(self._toggle_autostart)
        self.menu.addAction(self.autostart_action)
        log_action = self.menu.addAction("打开运行日志")
        log_action.triggered.connect(self._open_log)
        self.menu.addSeparator()
        exit_action = self.menu.addAction("退出")
        exit_action.triggered.connect(self.close)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        if self.animation is not None:
            index = max(0, min(self._last_displayed_index, len(self.animation.frames) - 1))
            current_frame = self.animation.frames[index]
            if self.transition_from is not None:
                progress = min(
                    1.0,
                    (time.monotonic() - self.transition_started_at)
                    / TRANSITION_DURATION_SECONDS,
                )
                painter.setOpacity(1.0 - progress)
                painter.drawPixmap(FRAME_LEFT, 0, self.transition_from)
                painter.setOpacity(progress)
                painter.drawPixmap(FRAME_LEFT, 0, current_frame)
                painter.setOpacity(1.0)
            else:
                painter.drawPixmap(FRAME_LEFT, 0, current_frame)
        if self._status_visible():
            font = QFont("Microsoft YaHei UI", 8)
            painter.setFont(font)
            metrics = QFontMetrics(font)
            text_width = metrics.horizontalAdvance(self.status_text)
            left = max(2.0, (WINDOW_WIDTH - text_width - 12) / 2)
            width = min(WINDOW_WIDTH - 4.0, text_width + 12.0)
            status_rect = QRectF(left, 130.0, width, 21.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(32, 33, 36, 225))
            painter.drawRoundedRect(status_rect, 7.0, 7.0)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(status_rect, Qt.AlignmentFlag.AlignCenter, self.status_text)
        if self.show_token_usage:
            font = QFont("Arial", 7)
            painter.setFont(font)
            metrics = QFontMetrics(font)
            text_width = metrics.horizontalAdvance(self.token_usage_text)
            left = max(2.0, (WINDOW_WIDTH - text_width - 10) / 2)
            width = min(WINDOW_WIDTH - 4.0, text_width + 10.0)
            token_rect = QRectF(left, 153.0, width, 20.0)
            painter.setPen(Qt.PenStyle.NoPen)
            color = QColor(64, 125, 88, 230)
            limit_percent = (
                self.token_usage.primary_used_percent
                if self.token_usage is not None
                else None
            )
            if limit_percent is not None and limit_percent >= 80:
                color = QColor(174, 78, 62, 235)
            elif limit_percent is not None and limit_percent >= 60:
                color = QColor(175, 124, 44, 235)
            painter.setBrush(color)
            painter.drawRoundedRect(token_rect, 7.0, 7.0)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(token_rect, Qt.AlignmentFlag.AlignCenter, self.token_usage_text)

    def _play(
        self,
        name: str,
        *,
        loop: bool,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        if self.animation is not None and self.animation.name != name:
            old_index = max(
                0,
                min(self._last_displayed_index, len(self.animation.frames) - 1),
            )
            self.transition_from = self.animation.frames[old_index]
            self.transition_started_at = time.monotonic()
        self.animation = AnimationState(
            name=name,
            frames=self.animations[name],
            fps=self.animation_fps,
            loop=loop,
            started_at=time.monotonic(),
            on_finished=on_finished,
        )
        self._last_displayed_index = 0
        self.update()

    def _tick(self) -> None:
        animation = self.animation
        if animation is None:
            return
        raw_index = int(max(0.0, time.monotonic() - animation.started_at) * animation.fps)
        if animation.loop:
            index = raw_index % len(animation.frames)
        elif raw_index >= len(animation.frames):
            callback = animation.on_finished
            animation.on_finished = None
            if callback:
                callback()
            return
        else:
            index = raw_index
        if index != self._last_displayed_index:
            self._last_displayed_index = index
            self.update()
        if self.transition_from is not None:
            if time.monotonic() - self.transition_started_at >= TRANSITION_DURATION_SECONDS:
                self.transition_from = None
            self.update()
        if (
            not self.dragging
            and self.current_monitor_state == "idle"
            and time.monotonic() >= self.next_idle_switch
        ):
            self._choose_idle()

    def _drain_monitor_events(self) -> None:
        latest: str | None = None
        while True:
            try:
                event_type, payload = self.monitor_events.get_nowait()
            except queue.Empty:
                break
            if event_type == "tokens" and isinstance(payload, TokenUsage):
                self._apply_token_usage(payload)
            else:
                latest = event_type
        if latest is not None:
            self._apply_monitor_state(latest)

    def _apply_token_usage(self, usage: TokenUsage) -> None:
        incoming_has_official_limits = usage.primary_used_percent is not None
        previous = self.token_usage
        if previous is not None:
            if usage.context_window <= 0:
                usage = replace(
                    usage,
                    context_tokens=previous.context_tokens,
                    context_window=previous.context_window,
                    cumulative_tokens=previous.cumulative_tokens,
                    input_tokens=previous.input_tokens,
                    output_tokens=previous.output_tokens,
                    cached_input_tokens=previous.cached_input_tokens,
                )
            if usage.primary_used_percent is None:
                usage = replace(
                    usage,
                    primary_used_percent=previous.primary_used_percent,
                    secondary_used_percent=previous.secondary_used_percent,
                    primary_resets_at=previous.primary_resets_at,
                    secondary_resets_at=previous.secondary_resets_at,
                )
        self.token_usage = usage
        self.token_usage_refreshed_at = datetime.now()
        if incoming_has_official_limits:
            self.official_usage_refreshed_at = self.token_usage_refreshed_at
        if usage.primary_used_percent is None:
            self.token_usage_text = "5H USAGE --"
        else:
            self.token_usage_text = f"5H USED {usage.primary_used_percent:.0f}%"
        details = (
            "五小时额度只提供使用百分比，不提供绝对令牌上限。\n"
        )
        if usage.primary_used_percent is not None:
            details += (
                f"五小时额度：已用 {usage.primary_used_percent:.1f}%，"
                f"剩余 {100.0 - usage.primary_used_percent:.1f}%"
            )
            if usage.primary_resets_at:
                reset = datetime.fromtimestamp(usage.primary_resets_at)
                details += f"，{reset:%H:%M} 重置"
            details += "\n"
        if usage.secondary_used_percent is not None:
            details += f"每周额度：已用 {usage.secondary_used_percent:.1f}%"
            if usage.secondary_resets_at:
                reset = datetime.fromtimestamp(usage.secondary_resets_at)
                details += f"，{reset:%m-%d %H:%M} 重置"
            details += "\n"
        details += (
            f"当前上下文：{usage.context_tokens:,}/{usage.context_window:,} "
            f"({usage.context_percent:.1f}%)\n"
            f"本任务累计：{usage.cumulative_tokens:,}\n"
            f"本次输入：{usage.input_tokens:,}，输出：{usage.output_tokens:,}\n"
            f"缓存输入：{usage.cached_input_tokens:,}"
        )
        if self.official_usage_refreshed_at is not None:
            details += f"\n官方额度刷新：{self.official_usage_refreshed_at:%H:%M:%S}"
        details += "\n每 30 秒从 Codex 官方本地接口刷新"
        self.setToolTip(details)
        self.update()

    def _set_status(self, text: str) -> None:
        self.status_text = text
        self.update()

    def _status_visible(self) -> bool:
        return self.show_status

    def _apply_monitor_state(self, state: str) -> None:
        self.current_monitor_state = state
        if self.dragging:
            return
        if not self.is_maid and self.emotion_mode in EMOTION_ANIMATIONS:
            self._set_status(f"奶龙情绪：{EMOTION_ANIMATIONS[self.emotion_mode]}")
            self._play(self.emotion_mode, loop=True)
            return
        if state == "offline":
            self._set_status("Codex 未运行")
            self._play("sleep", loop=True)
        elif state == "working":
            self._set_status("Codex 正在思考")
            self._play("thinking", loop=True)
        elif state == "completed":
            self._set_status("问题已解决")
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                pass
            self._play("completed", loop=False, on_finished=self._after_completed)
        elif state == "aborted":
            self._set_status("任务已中止")
            self._play("sleep", loop=True)
            QTimer.singleShot(3000, self._after_aborted)
        else:
            self._set_status("Codex 已待机")
            self._choose_idle()

    def _after_completed(self) -> None:
        if self.current_monitor_state == "completed":
            self.current_monitor_state = "idle"
            self._set_status("Codex 已待机")
            self._choose_idle()

    def _after_aborted(self) -> None:
        if self.current_monitor_state == "aborted" and not self.dragging:
            self.current_monitor_state = "idle"
            self._set_status("Codex 已待机")
            self._choose_idle()

    def _choose_idle(self) -> None:
        if not self.is_maid and self.emotion_mode in EMOTION_ANIMATIONS:
            self.current_idle = self.emotion_mode
        else:
            candidates = list(IDLE_ANIMATIONS)
            if not self.is_maid and self.emotion_mode == "auto":
                candidates.extend(EMOTION_ANIMATIONS)
            choices = [name for name in candidates if name != self.current_idle]
            self.current_idle = random.choice(choices or candidates)
        self.next_idle_switch = time.monotonic() + random.uniform(18, 34)
        if not self.dragging:
            self._play(self.current_idle, loop=True)

    def _set_emotion_mode(self, mode: str) -> None:
        if self.is_maid or mode not in EMOTION_MODES:
            return
        self.emotion_mode = mode
        for option, action in self.emotion_actions.items():
            action.setChecked(option == mode)
        if not self.dragging and self.current_monitor_state != "working":
            if mode in EMOTION_ANIMATIONS:
                self.current_idle = mode
                self._set_status(f"奶龙情绪：{EMOTION_ANIMATIONS[mode]}")
                self._play(mode, loop=True)
            else:
                self._choose_idle()
        self._save_config()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = True
            self.drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self._set_status("正在拖拽宠物")
            self._play("drag", loop=True)
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self.dragging and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self.drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.dragging:
            return
        self.dragging = False
        self._save_config()
        if not self.is_maid and self.emotion_mode in EMOTION_ANIMATIONS:
            self._set_status(f"奶龙情绪：{EMOTION_ANIMATIONS[self.emotion_mode]}")
            self._play(self.emotion_mode, loop=True)
        elif self.current_monitor_state == "working":
            self._set_status("Codex 正在思考")
            self._play("thinking", loop=True)
        elif self.current_monitor_state == "offline":
            self._set_status("Codex 未运行")
            self._play("sleep", loop=True)
        else:
            self.current_monitor_state = "idle"
            self._set_status("Codex 已待机")
            self._choose_idle()
        event.accept()

    def contextMenuEvent(self, event) -> None:
        self.menu.exec(event.globalPos())

    def mouseDoubleClickEvent(self, event) -> None:
        if (
            ENABLE_QWEN
            and event.button() == Qt.MouseButton.LeftButton
            and self.dialogue_model_enabled
        ):
            self._open_chat_dialog()
            event.accept()

    @staticmethod
    def _ollama_executable() -> str | None:
        on_path = shutil.which("ollama")
        if on_path:
            return on_path
        local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe"
        d_drive = Path("D:/Ollama/ollama.exe")
        for candidate in (local, d_drive):
            if candidate.exists():
                return str(candidate)
        return None

    def _toggle_dialogue_model(self, checked: bool) -> None:
        self.dialogue_model_enabled = checked
        self.open_chat_action.setEnabled(checked)
        self._save_config()
        if checked:
            self._open_chat_dialog()
        else:
            if self.chat_dialog is not None:
                self.chat_dialog.close()
            threading.Thread(target=self._unload_model, daemon=True).start()

    def _open_chat_dialog(self) -> None:
        if not self.dialogue_model_enabled:
            return
        if self.chat_dialog is None:
            self.chat_dialog = ChatDialog(self)
        self.chat_dialog.show()
        self.chat_dialog.raise_()
        self.chat_dialog.activateWindow()

    def _ensure_ollama_server(self) -> None:
        try:
            with urllib.request.urlopen(f"{OLLAMA_API}/api/tags", timeout=1):
                return
        except (OSError, urllib.error.URLError):
            pass
        executable = self._ollama_executable()
        if not executable:
            raise RuntimeError("未找到 Ollama，请重新运行安装程序")
        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(OLLAMA_MODELS_DIR)
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.ollama_process = subprocess.Popen(
            [executable, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        for _ in range(40):
            time.sleep(0.25)
            try:
                with urllib.request.urlopen(f"{OLLAMA_API}/api/tags", timeout=1):
                    return
            except (OSError, urllib.error.URLError):
                continue
        raise RuntimeError("Ollama 服务启动超时")

    def _send_chat_message(self, text: str) -> None:
        threading.Thread(
            target=self._chat_worker,
            args=(text,),
            name="QwenChatWorker",
            daemon=True,
        ).start()

    def _chat_worker(self, text: str) -> None:
        try:
            self._ensure_ollama_server()
            payload = build_chat_payload(self.chat_messages, text)
            request = urllib.request.Request(
                f"{OLLAMA_API}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))
            answer = str(result.get("message", {}).get("content", "")).strip()
            if not answer:
                raise RuntimeError("模型没有返回文字")
            self.chat_messages.extend(
                [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": answer},
                ]
            )
            self.chat_response_ready.emit(answer)
        except Exception as exc:
            logging.exception("Qwen chat failed")
            self.chat_error_ready.emit(str(exc))

    def _show_chat_response(self, text: str) -> None:
        if self.chat_dialog is not None:
            self.chat_dialog.add_response(text)

    def _show_chat_error(self, text: str) -> None:
        if self.chat_dialog is not None:
            self.chat_dialog.add_error(text)

    def _unload_model(self) -> None:
        try:
            payload = json.dumps(
                {"model": OLLAMA_MODEL, "keep_alive": 0}
            ).encode("utf-8")
            request = urllib.request.Request(
                f"{OLLAMA_API}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(request, timeout=15).close()
        except Exception:
            logging.info("Qwen was not loaded or could not be unloaded")

    def _toggle_status(self, checked: bool) -> None:
        self.show_status = checked
        self.update()
        self._save_config()

    def _toggle_token_usage(self, checked: bool) -> None:
        self.show_token_usage = checked
        self.update()
        self._save_config()

    def _set_animation_fps(self, fps: int) -> None:
        if fps not in FPS_OPTIONS:
            return
        self.animation_fps = fps
        if self.animation is not None:
            current_index = max(
                0,
                min(self._last_displayed_index, len(self.animation.frames) - 1),
            )
            self.animation.fps = fps
            self.animation.started_at = time.monotonic() - current_index / fps
        for option, action in self.frame_rate_actions.items():
            action.setChecked(option == fps)
        self._save_config()

    def _set_image_set(self, set_id: str) -> None:
        if set_id not in IMAGE_SET_OPTIONS or set_id == self.image_set:
            return
        current_name = self.animation.name if self.animation is not None else "idle"
        current_loop = self.animation.loop if self.animation is not None else True
        current_callback = self.animation.on_finished if self.animation is not None else None
        self.image_set = set_id
        self.animations = self.animation_sets[set_id]
        for option, action in self.image_set_actions.items():
            action.setChecked(option == set_id)
        self._play(current_name, loop=current_loop, on_finished=current_callback)
        self._save_config()

    def _autostart_command(self) -> str:
        executable = Path(sys.executable).resolve()
        if getattr(sys, "frozen", False):
            return f'"{executable}" --autostart'
        return f'"{executable}" "{Path(__file__).resolve()}" --autostart'

    def _autostart_enabled(self) -> bool:
        if os.name != "nt":
            return False
        import winreg
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run"
            ) as key:
                value, _ = winreg.QueryValueEx(key, APP_NAME)
                return bool(value)
        except OSError:
            return False

    def _toggle_autostart(self, checked: bool) -> None:
        import winreg
        key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            if checked:
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, self._autostart_command())
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                except FileNotFoundError:
                    pass

    @staticmethod
    def _open_log() -> None:
        os.startfile(LOG_PATH)

    def closeEvent(self, event) -> None:
        self._save_config()
        self.stop_event.set()
        if ENABLE_QWEN:
            threading.Thread(target=self._unload_model, daemon=True).start()
        event.accept()


def acquire_single_instance() -> object | None:
    if os.name != "nt":
        return object()
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, f"Local\\{APP_NAME}.SingleInstance")
    if ctypes.windll.kernel32.GetLastError() == 183:
        return None
    return handle


def main() -> int:
    mutex = acquire_single_instance()
    if mutex is None:
        return 0
    try:
        application = QApplication(sys.argv)
        application.setApplicationName(VARIANT_TITLE)
        icon_path = resource_path("assets/pet.ico")
        if icon_path.exists():
            application.setWindowIcon(QIcon(str(icon_path)))
        pets = [FloatingPet(character_id) for character_id in ENABLED_CHARACTERS]
        for pet in pets:
            pet.show()
        return application.exec()
    except Exception:
        logging.exception("Unhandled floating-pet error")
        if not getattr(sys, "frozen", False):
            raise
        ctypes.windll.user32.MessageBoxW(
            None,
            f"悬浮宠物启动失败，请查看日志：\n{LOG_PATH}",
            "Codex 悬浮宠物",
            0x10,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
