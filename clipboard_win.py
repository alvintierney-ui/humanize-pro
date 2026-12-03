"""64-bit-safe Win32 clipboard helpers (set + get Unicode text).

Every function that returns a handle declares proper argtypes/restypes.
Without them ctypes truncates HGLOBAL/HANDLE values to 32-bit ints on
64-bit Python, which caused NULL-pointer access violations.
"""

from __future__ import annotations

import time

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002


def _win32():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.restype = wintypes.BOOL

    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]

    return user32, kernel32, ctypes


def _open_with_retry(user32, attempts: int = 10):
    """The clipboard can be briefly held by another process; retry."""
    for _ in range(attempts):
        if user32.OpenClipboard(None):
            return True
        time.sleep(0.05)
    return False


def set_text(text: str) -> tuple[bool, str | None]:
    user32, kernel32, ctypes = _win32()
    data = text.encode("utf-16-le") + b"\x00\x00"
    if not _open_with_retry(user32):
        return False, "Clipboard is busy -- try again."
    try:
        user32.EmptyClipboard()
        h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not h:
            return False, "GlobalAlloc failed."
        p = kernel32.GlobalLock(h)
        if not p:
            kernel32.GlobalFree(h)
            return False, "GlobalLock failed."
        ctypes.memmove(p, data, len(data))
        kernel32.GlobalUnlock(h)
        if not user32.SetClipboardData(CF_UNICODETEXT, h):
            kernel32.GlobalFree(h)
            return False, "SetClipboardData failed."
    finally:
        user32.CloseClipboard()
    return True, None


def get_text() -> tuple[str | None, str | None]:
    user32, kernel32, ctypes = _win32()
    if not _open_with_retry(user32):
        return None, "Clipboard is busy -- try again."
    try:
        h = user32.GetClipboardData(CF_UNICODETEXT)
        if not h:
            return None, "Clipboard is empty or not text."
        p = kernel32.GlobalLock(h)
        if not p:
            return None, "GlobalLock failed."
        try:
            return ctypes.c_wchar_p(p).value, None
        finally:
            kernel32.GlobalUnlock(h)
    finally:
        user32.CloseClipboard()
