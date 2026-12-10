"""Zero-dependency Win32 desktop awareness.

Pure ``ctypes`` into ``user32``/``kernel32``. Every call is bounded and every
failure degrades to an honest stub: this module must never raise into the
conversation loop and must never cost more than a couple of MiB.

Nothing here mutates the filesystem. Clipboard access happens only when the
owner explicitly asks about it (``R0``).
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
CF_UNICODETEXT = 13
MAX_PATH_LONG = 32768
GW_HWNDNEXT = 2
SHELL_TRAY_CLASS = "Shell_TrayWnd"

# Home folders we may *read* when the owner explicitly refers to them.
DISCOVERABLE = ("Desktop", "Documents", "Downloads")


@dataclass
class DesktopSnapshot:
    foreground_title: str = ""
    foreground_process: str = ""
    workspace_root: str = ""
    files: dict[str, list[str]] = field(default_factory=dict)
    clipboard_preview: str | None = None
    captured_ms: float = 0.0

    @property
    def heading(self) -> str:
        if not self.foreground_process and not self.foreground_title:
            return ""
        return f"{self.foreground_process}: {self.foreground_title}".strip(": ")


WINDOW_RE = re.compile(
    r"\b(?:what|which)\s+(?:window|app|application)\b"
    r"|\bwhich app is focused\b"
    r"|\bwhat am i looking at\b"
    r"|\bwhat window\b",
    re.I,
)
CLIPBOARD_RE = re.compile(
    r"\bclipboard\b|\bwhat did i (?:just )?copy\b|\bwhat i copied\b|\bcopied earlier\b",
    re.I,
)
FOLDER_RE = re.compile(
    r"\bwhat'?s in this folder\b|\bwhat is in this folder\b"
    r"|\bfolder contents\b|\bwhat'?s in here\b|\bwhat is in here\b",
    re.I,
)


def context_kind(text: str) -> str | None:
    """Classify an owner utterance as a local desktop question, if it is one."""
    value = text or ""
    if CLIPBOARD_RE.search(value):
        return "clipboard"
    if WINDOW_RE.search(value):
        return "window"
    if FOLDER_RE.search(value):
        return "folder"
    return None


# -- Win32 primitives ------------------------------------------------------
def _libraries():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
    return user32, kernel32


def _title_process_for_hwnd(user32, kernel32, handle) -> tuple[str, str]:
    """``(title, process_exe)`` for one HWND; never raises."""
    if not handle:
        return "", ""
    length = max(0, user32.GetWindowTextLengthW(handle))
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(handle, buffer, length + 1)
    title = buffer.value.strip()

    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
    process = ""
    if pid.value:
        process_handle = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value
        )
        if process_handle:
            try:
                size = wintypes.DWORD(MAX_PATH_LONG)
                path_buffer = ctypes.create_unicode_buffer(MAX_PATH_LONG)
                if kernel32.QueryFullProcessImageNameW(
                    process_handle, 0, path_buffer, ctypes.byref(size)
                ):
                    process = Path(path_buffer.value).name
            finally:
                kernel32.CloseHandle(process_handle)
    return title, process


def foreground_window() -> tuple[str, str]:
    """Return ``(title, process_exe)`` for the focused window."""
    if not IS_WINDOWS:
        return "", ""
    try:
        user32, kernel32 = _libraries()
        handle = user32.GetForegroundWindow()
        if not handle:
            return "", ""
        return _title_process_for_hwnd(user32, kernel32, handle)
    except Exception:
        return "", ""


def window_title_process(hwnd: int) -> tuple[str, str]:
    """Return ``(title, process_exe)`` for ``hwnd``; ``("", "")`` on any failure."""
    if not IS_WINDOWS or not hwnd:
        return "", ""
    try:
        user32, kernel32 = _libraries()
        return _title_process_for_hwnd(user32, kernel32, hwnd)
    except Exception:
        return "", ""


def window_class_name(hwnd: int) -> str:
    """Return the Win32 class name for ``hwnd`` (e.g. ``Shell_TrayWnd``)."""
    if not IS_WINDOWS or not hwnd:
        return ""
    try:
        user32, _kernel32 = _libraries()
        buffer = ctypes.create_unicode_buffer(256)
        length = user32.GetClassNameW(hwnd, buffer, 256)
        return buffer.value.strip() if length > 0 else ""
    except Exception:
        return ""


def next_window(hwnd: int) -> int:
    """Return the next HWND in Z-order below ``hwnd`` (``GW_HWNDNEXT``)."""
    if not IS_WINDOWS or not hwnd:
        return 0
    try:
        user32, _kernel32 = _libraries()
        return int(user32.GetWindow(hwnd, GW_HWNDNEXT) or 0)
    except Exception:
        return 0


def is_window_visible(hwnd: int) -> bool:
    """Whether ``hwnd`` is a visible top-level window."""
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        user32, _kernel32 = _libraries()
        return bool(user32.IsWindowVisible(hwnd))
    except Exception:
        return False


def walk_z_order(
    start_hwnd: int,
    *,
    next_hwnd_fn,
    class_fn,
    title_process_fn,
    visible_fn=None,
    ignore_hwnds=(),
    exclude_titles=(),
    max_steps: int = 64,
) -> tuple[int, str, str, str]:
    """Walk Z-order from ``start_hwnd`` to the first real external window.

    Skips ignored HWNDs (the HUD/tray's own), the Windows taskbar
    (``Shell_TrayWnd``), excluded titles, invisible windows (when a
    ``visible_fn`` is supplied), and windows with neither title nor process.
    Returns ``(hwnd, title, process, window_class)`` or ``(0, "", "", "")``.
    Every injected callable failure degrades to "skip this window".
    """
    ignore = {int(h) for h in (ignore_hwnds or ()) if h}
    excluded = {str(t) for t in (exclude_titles or ()) if t}
    hwnd = int(start_hwnd or 0)
    for _ in range(max(1, int(max_steps))):
        if not hwnd:
            break
        try:
            window_class = str(class_fn(hwnd) or "")
        except Exception:
            window_class = ""
        skip = hwnd in ignore or window_class == SHELL_TRAY_CLASS
        if not skip and visible_fn is not None:
            try:
                skip = not bool(visible_fn(hwnd))
            except Exception:
                skip = False
        if not skip:
            try:
                title, process = title_process_fn(hwnd)
            except Exception:
                title, process = "", ""
            title, process = str(title or ""), str(process or "")
            if title not in excluded and (title or process):
                return hwnd, title, process, window_class
        try:
            hwnd = int(next_hwnd_fn(hwnd) or 0)
        except Exception:
            break
    return 0, "", "", ""


def external_foreground(
    ignore_hwnds=(),
    *,
    exclude_titles=(),
    max_steps: int = 64,
) -> tuple[int, str, str, str]:
    """Capture the last real external window behind the foreground window.

    Used when the HUD opens while its own window (or the taskbar) owns the
    foreground: walk Z-order via ``GetWindow(GW_HWNDNEXT)`` until a genuine
    external top-level window is found. Returns
    ``(hwnd, title, process, window_class)``; all-zero on any failure.
    """
    if not IS_WINDOWS:
        return 0, "", "", ""
    try:
        user32, _kernel32 = _libraries()
        start = int(user32.GetForegroundWindow() or 0)
    except Exception:
        return 0, "", "", ""
    return walk_z_order(
        start,
        next_hwnd_fn=next_window,
        class_fn=window_class_name,
        title_process_fn=window_title_process,
        visible_fn=is_window_visible,
        ignore_hwnds=ignore_hwnds,
        exclude_titles=exclude_titles,
        max_steps=max_steps,
    )


def clipboard_text(limit: int = 240) -> str | None:
    """Read the clipboard as text. Returns ``None`` when unavailable."""
    if not IS_WINDOWS:
        return None
    try:
        user32, kernel32 = _libraries()
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        if not user32.OpenClipboard(None):
            return None
        try:
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if not handle:
                return None
            pointer = kernel32.GlobalLock(handle)
            if not pointer:
                return None
            try:
                value = ctypes.wstring_at(pointer)
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
        cleaned = re.sub(r"\s+", " ", value).strip()
        return cleaned[:limit] if cleaned else None
    except Exception:
        return None


# -- context provider ------------------------------------------------------
class DesktopContext:
    """Bounded, read-only view of the desktop and the approved workspaces."""

    def __init__(
        self,
        root,
        *,
        extra_roots=None,
        max_files: int = 120,
        max_depth: int = 2,
        discover_home: bool = False,
    ):
        self.root = Path(root)
        self.max_files = max_files
        self.max_depth = max_depth
        self.roots: list[Path] = [self.root]
        if extra_roots:
            for candidate in extra_roots:
                path = Path(candidate)
                if path not in self.roots:
                    self.roots.append(path)
        if discover_home:
            for name in DISCOVERABLE:
                candidate = Path.home() / name
                if candidate.is_dir() and candidate not in self.roots:
                    self.roots.append(candidate)

    # -- indexing --------------------------------------------------------
    def _index_root(self, root: Path) -> list[str]:
        """Breadth-first, depth- and count-bounded. Never follows junctions."""
        found: list[str] = []
        try:
            frontier = [(root, 0)]
            while frontier and len(found) < self.max_files:
                current, depth = frontier.pop(0)
                if depth > self.max_depth:
                    continue
                try:
                    entries = list(os.scandir(current))
                except OSError:
                    continue
                for entry in entries:
                    if len(found) >= self.max_files:
                        break
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name.startswith("."):
                                continue
                            found.append(entry.name + "/")
                            frontier.append((Path(entry.path), depth + 1))
                        elif entry.is_file(follow_symlinks=False):
                            found.append(entry.name)
                    except OSError:
                        continue
        except Exception:
            pass
        return found

    def snapshot(self, include_clipboard: bool = False) -> DesktopSnapshot:
        started = time.perf_counter()
        title, process = foreground_window()
        files: dict[str, list[str]] = {}
        for root in self.roots:
            files[str(root)] = self._index_root(root)
        preview = clipboard_text() if include_clipboard else None
        return DesktopSnapshot(
            foreground_title=title,
            foreground_process=process,
            workspace_root=str(self.root),
            files=files,
            clipboard_preview=preview,
            captured_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    # -- natural answers --------------------------------------------------
    def describe(self, query: str) -> str | None:
        kind = context_kind(query or "")
        if kind is None:
            return None
        if kind == "window":
            return self._describe_window()
        if kind == "clipboard":
            return self._describe_clipboard()
        return self._describe_folder()

    def _describe_window(self) -> str:
        title, process = foreground_window()
        if not process and not title:
            return "I couldn't read the foreground window on this machine."
        if process and title:
            return f'You are in {process} - the window is "{title}".'
        return f"You are in {process or title}."

    def _describe_clipboard(self) -> str:
        text = clipboard_text()
        if not text:
            return "I couldn't read anything text-shaped from the clipboard right now."
        return f'Your clipboard starts with: "{text[:180]}"'

    def _describe_folder(self) -> str:
        try:
            entries = []
            for entry in sorted(self.root.iterdir(), key=lambda item: item.name.lower()):
                if entry.name.startswith("."):
                    continue
                entries.append(entry.name + ("/" if entry.is_dir() else ""))
                if len(entries) >= 20:
                    break
        except OSError:
            return "I couldn't read this folder."
        if not entries:
            return "This folder is empty."
        return "In this folder: " + ", ".join(entries) + "."

    # -- masking context --------------------------------------------------
    def context_hint(self) -> dict:
        """Small structured context for the Cortex prompt (already public data)."""
        title, process = foreground_window()
        return {
            "foreground_app": process,
            "foreground_title": title[:120],
            "workspace": str(self.root),
        }
