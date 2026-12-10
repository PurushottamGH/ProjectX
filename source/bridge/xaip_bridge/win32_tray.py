"""Zero-dependency Win32 system tray icon, global hotkey, and message pump.

Pure ``ctypes`` bindings over ``user32``, ``shell32``, and ``kernel32`` with a
64-bit-safe ``NOTIFYICONDATAW`` layout and an injectable adapter for fast
headless testing.
"""

from __future__ import annotations

import atexit
import ctypes
import itertools
import signal
import sys
import threading
import time
import weakref
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Callable

from xaip_bridge import win32_context

IS_WINDOWS = sys.platform == "win32"

DEFAULT_HOTKEY = "Ctrl+Alt+Space"
FALLBACK_HOTKEY = "Ctrl+Alt+Shift+P"
DEFAULT_TOOLTIP = "ProjectX v32.1.1 | Rules active | Voice cold"
MAX_TOOLTIP_CHARS = 127

# -- Win32 constants --------------------------------------------------------
NIM_ADD = 0x00000000
NIM_MODIFY = 0x00000001
NIM_DELETE = 0x00000002

NIF_MESSAGE = 0x00000001
NIF_ICON = 0x00000002
NIF_TIP = 0x00000004
NIF_STATE = 0x00000008
NIF_INFO = 0x00000010

WM_NULL = 0x0000
WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WM_QUIT = 0x0012
WM_CONTEXTMENU = 0x007B
WM_COMMAND = 0x0111
WM_LBUTTONDBLCLK = 0x0203
WM_RBUTTONUP = 0x0205
WM_HOTKEY = 0x0312
WM_USER = 0x0400
WM_TRAY_CALLBACK = WM_USER + 1

PM_REMOVE = 0x0001
QS_ALLINPUT = 0x04FF

MF_STRING = 0x00000000
MF_SEPARATOR = 0x00000800

TPM_LEFTALIGN = 0x0000
TPM_RIGHTBUTTON = 0x0002
TPM_BOTTOMALIGN = 0x0020
TPM_RETURNCMD = 0x0100

IDI_APPLICATION = 32512

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

MENU_OPEN_HUD = 1001
MENU_VOICE_TURN = 1002
MENU_TOGGLE_VOICE = 1003
MENU_DIAGNOSTICS = 1004
MENU_QUIT = 1005

_CLASS_SEQ = itertools.count(1)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)

_MODIFIER_ALIASES: dict[str, tuple[int, str]] = {
    "ctrl": (MOD_CONTROL, "Ctrl"),
    "control": (MOD_CONTROL, "Ctrl"),
    "alt": (MOD_ALT, "Alt"),
    "shift": (MOD_SHIFT, "Shift"),
    "win": (MOD_WIN, "Win"),
    "super": (MOD_WIN, "Win"),
}

_VK_TABLE: dict[str, tuple[int, str]] = {
    "space": (0x20, "Space"),
    "enter": (0x0D, "Enter"),
    "return": (0x0D, "Enter"),
    "esc": (0x1B, "Esc"),
    "escape": (0x1B, "Esc"),
    "tab": (0x09, "Tab"),
    "backspace": (0x08, "Backspace"),
    "back": (0x08, "Backspace"),
    "delete": (0x2E, "Delete"),
    "del": (0x2E, "Delete"),
    "insert": (0x2D, "Insert"),
    "ins": (0x2D, "Insert"),
    "home": (0x24, "Home"),
    "end": (0x23, "End"),
    "pageup": (0x21, "PageUp"),
    "pgup": (0x21, "PageUp"),
    "pagedown": (0x22, "PageDown"),
    "pgdn": (0x22, "PageDown"),
    "left": (0x25, "Left"),
    "up": (0x26, "Up"),
    "right": (0x27, "Right"),
    "down": (0x28, "Down"),
    "`": (0xC0, "`"),
    "grave": (0xC0, "`"),
    "tilde": (0xC0, "`"),
}
for _fn in range(1, 25):
    _VK_TABLE[f"f{_fn}"] = (0x70 + (_fn - 1), f"F{_fn}")


# -- Win32 ctypes structures (64-bit safe) ----------------------------------
class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _NOTIFYICONDATAW_TIMEOUT_UNION(ctypes.Union):
    _fields_ = [
        ("uTimeout", wintypes.UINT),
        ("uVersion", wintypes.UINT),
    ]


class NOTIFYICONDATAW(ctypes.Structure):
    _anonymous_ = ("_timeout_union",)
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("_timeout_union", _NOTIFYICONDATAW_TIMEOUT_UNION),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", GUID),
        ("hBalloonIcon", wintypes.HICON),
    ]


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


@dataclass(frozen=True)
class ForegroundSnapshot:
    """Foreground window snapshot captured before the HUD claims focus."""

    hwnd: int = 0
    title: str = ""
    process: str = ""
    window_class: str = ""

    @property
    def heading(self) -> str:
        if not self.process and not self.title:
            return ""
        return f"{self.process}: {self.title}".strip(": ")


@dataclass(frozen=True)
class HotkeySpec:
    """Parsed Win32 global hotkey specification."""

    label: str
    modifiers: int
    vk: int


def parse_hotkey(spec: str) -> HotkeySpec:
    """Parse a human hotkey string like ``Ctrl+Alt+Space`` into Win32 flags."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("hotkey specification cannot be empty")
    parts = [part.strip() for part in raw.split("+") if part.strip()]
    if not parts:
        raise ValueError(f"invalid hotkey specification: {spec!r}")

    modifiers = 0
    mod_labels: list[str] = []
    seen_mods: set[int] = set()
    for token in parts[:-1]:
        entry = _MODIFIER_ALIASES.get(token.casefold())
        if entry is None:
            raise ValueError(f"unknown hotkey modifier {token!r} in {spec!r}")
        flag, canonical = entry
        modifiers |= flag
        if flag not in seen_mods:
            seen_mods.add(flag)
            mod_labels.append(canonical)

    if modifiers == 0:
        raise ValueError(f"global hotkey must include a modifier: {spec!r}")

    key_token = parts[-1]
    lower = key_token.casefold()
    if lower in _VK_TABLE:
        vk, key_label = _VK_TABLE[lower]
    elif len(key_token) == 1 and key_token.isalnum():
        upper = key_token.upper()
        vk, key_label = ord(upper), upper
    else:
        raise ValueError(f"unknown hotkey key {key_token!r} in {spec!r}")

    # Canonicalize modifier ordering while keeping any custom order readable.
    order = {"Ctrl": 0, "Alt": 1, "Shift": 2, "Win": 3}
    mod_labels.sort(key=lambda item: order.get(item, 99))
    label = "+".join([*mod_labels, key_label])
    return HotkeySpec(label=label, modifiers=modifiers, vk=vk)


def format_tooltip(
    router_label: str = "Rules active",
    voice_state: str = "cold",
    *,
    version: str = "ProjectX v32.1.1",
) -> str:
    """Format a tray tooltip clamped strictly to <= 127 WCHARs."""
    text = f"{version} | {router_label} | Voice {str(voice_state).lower()}"
    return text[:MAX_TOOLTIP_CHARS]


class CtypesWin32API:
    """Live 64-bit-safe Win32 ctypes backend for ``Win32Tray``."""

    def __init__(self) -> None:
        if not IS_WINDOWS:
            raise RuntimeError("Win32 tray API requires Windows")
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE

        user32.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
        user32.LoadIconW.restype = wintypes.HICON

        user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wintypes.ATOM

        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.UnregisterClassW.restype = wintypes.BOOL

        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND

        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL

        user32.DefWindowProcW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.DefWindowProcW.restype = LRESULT

        shell32.Shell_NotifyIconW.argtypes = [
            wintypes.DWORD,
            ctypes.POINTER(NOTIFYICONDATAW),
        ]
        shell32.Shell_NotifyIconW.restype = wintypes.BOOL

        user32.CreatePopupMenu.argtypes = []
        user32.CreatePopupMenu.restype = wintypes.HMENU

        user32.AppendMenuW.argtypes = [
            wintypes.HMENU,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPCWSTR,
        ]
        user32.AppendMenuW.restype = wintypes.BOOL

        user32.DestroyMenu.argtypes = [wintypes.HMENU]
        user32.DestroyMenu.restype = wintypes.BOOL

        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.restype = wintypes.BOOL

        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL

        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND

        user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetWindow.restype = wintypes.HWND

        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int

        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL

        user32.TrackPopupMenu.argtypes = [
            wintypes.HMENU,
            wintypes.UINT,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            ctypes.c_void_p,
        ]
        user32.TrackPopupMenu.restype = ctypes.c_int

        user32.PostMessageW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.PostMessageW.restype = wintypes.BOOL

        user32.RegisterHotKey.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.RegisterHotKey.restype = wintypes.BOOL

        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.UnregisterHotKey.restype = wintypes.BOOL

        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.PeekMessageW.restype = wintypes.BOOL

        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.TranslateMessage.restype = wintypes.BOOL

        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.restype = LRESULT

        user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
        user32.RegisterWindowMessageW.restype = wintypes.UINT

        user32.MsgWaitForMultipleObjects.argtypes = [
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        user32.MsgWaitForMultipleObjects.restype = wintypes.DWORD

        self._user32 = user32
        self._shell32 = shell32
        self._kernel32 = kernel32

    def get_module_handle(self) -> int:
        return int(self._kernel32.GetModuleHandleW(None) or 0)

    def load_default_icon(self) -> int:
        return int(self._user32.LoadIconW(None, ctypes.c_void_p(IDI_APPLICATION)) or 0)

    def register_class(self, wc: WNDCLASSEXW) -> int:
        return int(self._user32.RegisterClassExW(ctypes.byref(wc)) or 0)

    def unregister_class(self, class_name: str, hinstance: int) -> bool:
        return bool(self._user32.UnregisterClassW(class_name, hinstance))

    def create_window(self, class_name: str, title: str, hinstance: int) -> int:
        hwnd = self._user32.CreateWindowExW(
            0, class_name, title, 0, 0, 0, 0, 0, None, None, hinstance, None
        )
        return int(hwnd or 0)

    def destroy_window(self, hwnd: int) -> bool:
        return bool(self._user32.DestroyWindow(hwnd))

    def def_window_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        return int(self._user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def shell_notify_icon(self, message: int, data: NOTIFYICONDATAW) -> bool:
        return bool(self._shell32.Shell_NotifyIconW(message, ctypes.byref(data)))

    def create_popup_menu(self) -> int:
        return int(self._user32.CreatePopupMenu() or 0)

    def append_menu(
        self, hmenu: int, flags: int, item_id: int, text: str | None
    ) -> bool:
        return bool(self._user32.AppendMenuW(hmenu, flags, item_id, text))

    def destroy_menu(self, hmenu: int) -> bool:
        return bool(self._user32.DestroyMenu(hmenu))

    def get_cursor_pos(self) -> tuple[int, int]:
        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            return (0, 0)
        return (int(point.x), int(point.y))

    def set_foreground_window(self, hwnd: int) -> bool:
        return bool(self._user32.SetForegroundWindow(hwnd))

    def get_foreground_window(self) -> int:
        return int(self._user32.GetForegroundWindow() or 0)

    def get_window_next(self, hwnd: int) -> int:
        """Next HWND in Z-order below ``hwnd`` (``GW_HWNDNEXT``)."""
        if not hwnd:
            return 0
        return int(self._user32.GetWindow(hwnd, win32_context.GW_HWNDNEXT) or 0)

    def get_window_class(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        buffer = ctypes.create_unicode_buffer(256)
        length = self._user32.GetClassNameW(hwnd, buffer, 256)
        return buffer.value.strip() if length > 0 else ""

    def is_window_visible(self, hwnd: int) -> bool:
        if not hwnd:
            return False
        return bool(self._user32.IsWindowVisible(hwnd))

    def window_title_process(self, hwnd: int) -> tuple[str, str]:
        return win32_context.window_title_process(int(hwnd or 0))

    def track_popup_menu(
        self, hmenu: int, flags: int, x: int, y: int, hwnd: int
    ) -> int:
        return int(self._user32.TrackPopupMenu(hmenu, flags, x, y, 0, hwnd, None))

    def post_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> bool:
        return bool(self._user32.PostMessageW(hwnd, msg, wparam, lparam))

    def register_hotkey(self, hwnd: int, hotkey_id: int, modifiers: int, vk: int) -> bool:
        return bool(self._user32.RegisterHotKey(hwnd, hotkey_id, modifiers, vk))

    def unregister_hotkey(self, hwnd: int, hotkey_id: int) -> bool:
        return bool(self._user32.UnregisterHotKey(hwnd, hotkey_id))

    def peek_message(
        self, msg_ptr: Any, hwnd: int, min_filter: int, max_filter: int, remove_flag: int
    ) -> bool:
        return bool(
            self._user32.PeekMessageW(msg_ptr, hwnd, min_filter, max_filter, remove_flag)
        )

    def translate_message(self, msg_ptr: Any) -> bool:
        return bool(self._user32.TranslateMessage(msg_ptr))

    def dispatch_message(self, msg_ptr: Any) -> int:
        return int(self._user32.DispatchMessageW(msg_ptr))

    def register_window_message(self, name: str) -> int:
        return int(self._user32.RegisterWindowMessageW(name) or 0)

    def msg_wait(self, timeout_ms: int) -> int:
        return int(
            self._user32.MsgWaitForMultipleObjects(0, None, False, timeout_ms, QS_ALLINPUT)
        )


def _atexit_close(tray_ref: weakref.ReferenceType[Win32Tray]) -> None:
    tray = tray_ref()
    if tray is not None:
        tray.close()


class Win32Tray:
    """Win32 notification-area host, global hotkey listener, and popup menu."""

    def __init__(
        self,
        *,
        api: Any | None = None,
        hotkey: str = DEFAULT_HOTKEY,
        fallback_hotkey: str = FALLBACK_HOTKEY,
        tooltip: str = DEFAULT_TOOLTIP,
        class_name: str | None = None,
        title: str = "ProjectX Tray",
        icon_id: int = 1,
        hotkey_id: int = 1,
        foreground_fn: Callable[[], tuple[str, str]] | None = None,
        is_voice_warm: Callable[[], bool] | None = None,
        on_open_hud: Callable[[ForegroundSnapshot], Any] | None = None,
        on_voice_turn: Callable[[], Any] | None = None,
        on_toggle_voice: Callable[[], Any] | None = None,
        on_diagnostics: Callable[[], Any] | None = None,
        on_quit: Callable[[], Any] | None = None,
        ignore_hwnds: set[int] | None = None,
    ) -> None:
        self._api = api if api is not None else CtypesWin32API()
        self._primary_hotkey = hotkey
        self._fallback_hotkey = fallback_hotkey
        self._tooltip = str(tooltip or DEFAULT_TOOLTIP)[:MAX_TOOLTIP_CHARS]
        self._class_name = class_name or f"ProjectXTray_{next(_CLASS_SEQ)}"
        self._title = title
        self._icon_id = int(icon_id)
        self._hotkey_id = int(hotkey_id)
        self._foreground_fn = foreground_fn or win32_context.foreground_window
        self._is_voice_warm = is_voice_warm or (lambda: False)
        self._on_open_hud = on_open_hud
        self._on_voice_turn = on_voice_turn
        self._on_toggle_voice = on_toggle_voice
        self._on_diagnostics = on_diagnostics
        self._on_quit = on_quit
        self._ignore_hwnds: set[int] = set(ignore_hwnds or set())

        self._lock = threading.RLock()
        self._hinstance = 0
        self._hicon = 0
        self._class_atom = 0
        self._hwnd = 0
        self._taskbar_created_msg = 0
        self._tray_added = False
        self._ever_added = False
        self._tray_cleaned = False
        self._hotkey_registered = False
        self._hotkey_label = ""
        self._hotkey_error = ""
        self._stop_requested = False
        self._pending_menu_snapshot: ForegroundSnapshot | None = None
        self._pending_exception: BaseException | None = None
        self._wndproc_ref = WNDPROC(self._wnd_proc)
        self._atexit_hook: Callable[[], None] | None = None

    # -- properties ---------------------------------------------------------
    @property
    def hwnd(self) -> int:
        return self._hwnd

    @property
    def tooltip(self) -> str:
        return self._tooltip

    @property
    def tray_registered(self) -> bool:
        return self._tray_added

    @property
    def tray_cleaned(self) -> bool:
        return self._tray_cleaned

    @property
    def hotkey_registered(self) -> bool:
        return self._hotkey_registered

    @property
    def hotkey_label(self) -> str:
        return self._hotkey_label

    @property
    def hotkey_error(self) -> str:
        return self._hotkey_error

    def add_ignored_hwnd(self, hwnd: int) -> None:
        if hwnd:
            self._ignore_hwnds.add(int(hwnd))

    # -- lifecycle ----------------------------------------------------------
    def __enter__(self) -> Win32Tray:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _make_nid(self, flags: int, tip: str = "") -> NOTIFYICONDATAW:
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self._hwnd
        nid.uID = self._icon_id
        nid.uFlags = flags
        nid.uCallbackMessage = WM_TRAY_CALLBACK
        nid.hIcon = self._hicon
        if tip:
            nid.szTip = tip[:MAX_TOOLTIP_CHARS]
        return nid

    def start(self) -> Win32Tray:
        """Create hidden tray window, register icon (`NIM_ADD`), and bind hotkey."""
        with self._lock:
            if self._hwnd:
                return self
            self._stop_requested = False
            self._tray_cleaned = False
            try:
                self._hinstance = int(self._api.get_module_handle() or 0)
                self._hicon = int(self._api.load_default_icon() or 0)

                wc = WNDCLASSEXW()
                wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
                wc.lpfnWndProc = self._wndproc_ref
                wc.hInstance = self._hinstance
                wc.hIcon = self._hicon
                wc.hIconSm = self._hicon
                wc.lpszClassName = self._class_name

                self._class_atom = int(self._api.register_class(wc) or 0)
                if not self._class_atom:
                    raise OSError(f"RegisterClassExW failed for {self._class_name!r}")

                self._hwnd = int(
                    self._api.create_window(self._class_name, self._title, self._hinstance)
                    or 0
                )
                if not self._hwnd:
                    raise OSError("CreateWindowExW failed for tray host")

                if hasattr(self._api, "register_window_message"):
                    try:
                        self._taskbar_created_msg = int(
                            self._api.register_window_message("TaskbarCreated") or 0
                        )
                    except Exception:
                        self._taskbar_created_msg = 0

                nid = self._make_nid(
                    NIF_MESSAGE | NIF_ICON | NIF_TIP, self._tooltip
                )
                added = bool(self._api.shell_notify_icon(NIM_ADD, nid))
                self._tray_added = added
                if added:
                    self._ever_added = True

                self._register_hotkey_with_fallback()

                ref = weakref.ref(self)
                hook = lambda: _atexit_close(ref)
                self._atexit_hook = hook
                atexit.register(hook)
                return self
            except Exception:
                self.close()
                raise

    def _register_hotkey_with_fallback(self) -> None:
        self._hotkey_registered = False
        self._hotkey_label = ""
        self._hotkey_error = ""

        candidates: list[str] = []
        if self._primary_hotkey:
            candidates.append(self._primary_hotkey)
        if self._fallback_hotkey and self._fallback_hotkey not in candidates:
            candidates.append(self._fallback_hotkey)

        errors: list[str] = []
        for raw in candidates:
            try:
                spec = parse_hotkey(raw)
            except ValueError as error:
                errors.append(str(error))
                continue
            try:
                if self._api.register_hotkey(
                    self._hwnd, self._hotkey_id, spec.modifiers, spec.vk
                ):
                    self._hotkey_registered = True
                    self._hotkey_label = spec.label
                    self._hotkey_error = ""
                    return
                errors.append(f"{spec.label} busy")
            except Exception as error:
                errors.append(f"{spec.label}: {error}")

        self._hotkey_error = "; ".join(errors) if errors else "hotkey unavailable"

    def update_tooltip(self, text: str) -> bool:
        """Update the tray hover tooltip dynamically (`<= 127` chars)."""
        cleaned = str(text or "")[:MAX_TOOLTIP_CHARS]
        with self._lock:
            self._tooltip = cleaned
            if not self._tray_added or not self._hwnd:
                return False
            nid = self._make_nid(NIF_TIP, cleaned)
            return bool(self._api.shell_notify_icon(NIM_MODIFY, nid))

    def stop(self) -> None:
        """Signal the message loop to exit cleanly."""
        self._stop_requested = True
        hwnd = self._hwnd
        if hwnd:
            try:
                self._api.post_message(hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass

    def close(self) -> bool:
        """Idempotently unregister hotkey, delete tray icon, and destroy window."""
        with self._lock:
            hook = self._atexit_hook
            self._atexit_hook = None
            if hook is not None:
                try:
                    atexit.unregister(hook)
                except Exception:
                    pass

            self._stop_requested = True
            hwnd = self._hwnd

            if self._hotkey_registered and hwnd:
                try:
                    self._api.unregister_hotkey(hwnd, self._hotkey_id)
                finally:
                    self._hotkey_registered = False

            deleted_ok = True
            if self._tray_added:
                nid = self._make_nid(0)
                try:
                    deleted_ok = bool(self._api.shell_notify_icon(NIM_DELETE, nid))
                except Exception:
                    deleted_ok = False
                finally:
                    self._tray_added = False

            if hwnd:
                self._hwnd = 0
                try:
                    self._api.destroy_window(hwnd)
                except Exception:
                    pass

            if self._class_atom:
                atom_name = self._class_name
                hinst = self._hinstance
                self._class_atom = 0
                try:
                    self._api.unregister_class(atom_name, hinst)
                except Exception:
                    pass

            self._tray_cleaned = (not self._ever_added) or deleted_ok
            return self._tray_cleaned

    # -- focus capture & menu -----------------------------------------------
    def capture_foreground(self) -> ForegroundSnapshot:
        """Capture active external foreground window BEFORE showing/focusing HUD.

        When the Win32 adapter exposes Z-order primitives, walks
        ``GetWindow(GW_HWNDNEXT)`` from the foreground window so an own-HUD
        or ``Shell_TrayWnd`` (taskbar) foreground recovers the real previous
        external app instead of ``(no external window)``. Title/process are
        read for the *same* HWND the walk selected (never a second racy
        foreground query). Adapters without the primitives keep the legacy
        single-query path used by headless doubles.
        """
        hwnd = 0
        try:
            hwnd = int(self._api.get_foreground_window() or 0)
        except Exception:
            hwnd = 0
        if (
            hwnd
            and hasattr(self._api, "get_window_next")
            and hasattr(self._api, "get_window_class")
            and hasattr(self._api, "window_title_process")
        ):
            ignore = set(self._ignore_hwnds)
            if self._hwnd:
                ignore.add(int(self._hwnd))
            found_hwnd, title, process, window_class = win32_context.walk_z_order(
                hwnd,
                next_hwnd_fn=self._api.get_window_next,
                class_fn=self._api.get_window_class,
                title_process_fn=self._api.window_title_process,
                visible_fn=getattr(self._api, "is_window_visible", None),
                ignore_hwnds=ignore,
                exclude_titles={"ProjectX HUD", self._title},
            )
            if found_hwnd:
                return ForegroundSnapshot(
                    hwnd=found_hwnd,
                    title=str(title or ""),
                    process=str(process or ""),
                    window_class=str(window_class or ""),
                )
            # Walk found nothing external: fall through to the legacy read so
            # a genuine foreground read (e.g. headless doubles) still surfaces.
        title, process = "", ""
        try:
            title, process = self._foreground_fn()
        except Exception:
            title, process = "", ""
        return ForegroundSnapshot(hwnd=hwnd, title=str(title or ""), process=str(process or ""))

    def open_hud(self, snapshot: ForegroundSnapshot | None = None) -> ForegroundSnapshot:
        """Capture active window (if not supplied) and invoke ``on_open_hud``."""
        snap = snapshot if snapshot is not None else self.capture_foreground()
        if self._on_open_hud is not None:
            self._on_open_hud(snap)
        return snap

    def build_menu_items(self) -> list[tuple[int, str]]:
        """Return ordered ``(command_id, label)`` entries for the right-click menu."""
        open_label = (
            f"Open HUD ({self._hotkey_label})" if self._hotkey_label else "Open HUD"
        )
        voice_model_label = (
            "Unload Voice Models" if self._is_voice_warm() else "Warm Voice Models"
        )
        return [
            (MENU_OPEN_HUD, open_label),
            (MENU_VOICE_TURN, "Voice Turn (Push-to-Talk)"),
            (MENU_TOGGLE_VOICE, voice_model_label),
            (MENU_DIAGNOSTICS, "Diagnostics (/cortex)"),
            (MENU_QUIT, "Quit ProjectX"),
        ]

    def show_context_menu(self) -> int:
        """Display Win32 popup context menu using SetForegroundWindow + WM_NULL."""
        if not self._hwnd:
            return 0
        pre_snap = self.capture_foreground()
        if pre_snap.hwnd and pre_snap.hwnd != self._hwnd and pre_snap.hwnd not in self._ignore_hwnds:
            self._pending_menu_snapshot = pre_snap

        hmenu = int(self._api.create_popup_menu() or 0)
        if not hmenu:
            return 0
        cmd = 0
        try:
            items = self.build_menu_items()
            for item_id, label in items:
                if item_id == MENU_QUIT:
                    self._api.append_menu(hmenu, MF_SEPARATOR, 0, None)
                self._api.append_menu(hmenu, MF_STRING, item_id, label)

            x, y = self._api.get_cursor_pos()
            self._api.set_foreground_window(self._hwnd)
            cmd = int(
                self._api.track_popup_menu(
                    hmenu,
                    TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON | TPM_RETURNCMD,
                    x,
                    y,
                    self._hwnd,
                )
                or 0
            )
            self._api.post_message(self._hwnd, WM_NULL, 0, 0)
        finally:
            self._api.destroy_menu(hmenu)

        if cmd:
            self._handle_menu_command(cmd)
        return cmd

    def _handle_menu_command(self, cmd: int) -> None:
        if cmd == MENU_OPEN_HUD:
            snap = self._pending_menu_snapshot
            self._pending_menu_snapshot = None
            self.open_hud(snap)
        elif cmd == MENU_VOICE_TURN:
            if self._on_voice_turn is not None:
                self._on_voice_turn()
        elif cmd == MENU_TOGGLE_VOICE:
            if self._on_toggle_voice is not None:
                self._on_toggle_voice()
        elif cmd == MENU_DIAGNOSTICS:
            if self._on_diagnostics is not None:
                self._on_diagnostics()
        elif cmd == MENU_QUIT:
            self._stop_requested = True
            if self._on_quit is not None:
                self._on_quit()

    # -- window procedure & message pump ------------------------------------
    def handle_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        """Dispatch a single Win32 window message."""
        if msg == WM_HOTKEY and int(wparam) == self._hotkey_id:
            self.open_hud()
            return 0

        if msg == WM_TRAY_CALLBACK:
            event = int(lparam) & 0xFFFF
            if event == WM_LBUTTONDBLCLK:
                self.open_hud()
                return 0
            if event in {WM_RBUTTONUP, WM_CONTEXTMENU}:
                self.show_context_menu()
                return 0
            return 0

        if msg == WM_COMMAND:
            cmd = int(wparam) & 0xFFFF
            self._handle_menu_command(cmd)
            return 0

        if self._taskbar_created_msg and msg == self._taskbar_created_msg:
            if self._hwnd:
                nid = self._make_nid(NIF_MESSAGE | NIF_ICON | NIF_TIP, self._tooltip)
                if self._api.shell_notify_icon(NIM_ADD, nid):
                    self._tray_added = True
                    self._ever_added = True
            return 0

        if msg == WM_CLOSE:
            self._stop_requested = True
            self.close()
            return 0

        if msg == WM_DESTROY:
            self._stop_requested = True
            return 0

        return int(self._api.def_window_proc(hwnd, msg, wparam, lparam))

    def _wnd_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        try:
            return self.handle_message(int(hwnd or 0), int(msg), int(wparam), int(lparam))
        except BaseException as error:  # pragma: no cover - re-raised in pump_once
            self._pending_exception = error
            return 0

    def pump_once(self, max_messages: int = 64) -> bool:
        """Process queued Win32 messages without blocking. Returns False on quit."""
        if self._stop_requested or not self._hwnd:
            return False
        msg = wintypes.MSG()
        msg_ptr = ctypes.byref(msg)
        count = 0
        while count < max_messages and not self._stop_requested and self._hwnd:
            if not self._api.peek_message(msg_ptr, 0, 0, 0, PM_REMOVE):
                break
            count += 1
            if msg.message == WM_QUIT:
                self._stop_requested = True
                return False
            self._api.translate_message(msg_ptr)
            self._api.dispatch_message(msg_ptr)
            if self._pending_exception is not None:
                exc = self._pending_exception
                self._pending_exception = None
                raise exc
        return not self._stop_requested

    def run(
        self,
        *,
        duration_s: float | None = None,
        on_tick: Callable[[], Any] | None = None,
        poll_sleep_s: float = 0.015,
        install_sigint: bool = True,
    ) -> None:
        """Run the tray message loop until quit, timeout, SIGINT, or error."""
        self.start()
        deadline = (
            time.monotonic() + max(0.0, float(duration_s))
            if duration_s is not None
            else None
        )
        previous_sigint = None
        installed = False
        if install_sigint and threading.current_thread() is threading.main_thread():
            def _on_sigint(signum, frame):
                self._stop_requested = True
                raise KeyboardInterrupt

            previous_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_sigint)
            installed = True

        try:
            while not self._stop_requested:
                if not self.pump_once():
                    break
                if on_tick is not None:
                    on_tick()
                    if self._stop_requested:
                        break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if hasattr(self._api, "msg_wait"):
                    self._api.msg_wait(max(1, int(poll_sleep_s * 1000)))
                else:
                    time.sleep(poll_sleep_s)
        except KeyboardInterrupt:
            self._stop_requested = True
        finally:
            if installed:
                signal.signal(signal.SIGINT, previous_sigint)
            self.close()
