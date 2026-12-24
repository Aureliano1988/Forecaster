"""Support email fields and Windows' default Simple MAPI attachment composer.

mailto has no portable attachment parameter (RFC 6068). Simple MAPI is only
used with MAPI_DIALOG, so delivery is always reviewed in the mail client.
"""

from __future__ import annotations

import ctypes
from enum import Enum
import os
from pathlib import Path
import sys
from urllib.parse import quote, urlencode

SUPPORT_ADDRESS = "support@advantage-en.com"
SUPPORT_SUBJECT = "Forecaster"
MAPI_DIALOG = 0x00000008
MAPI_LOGON_UI = 0x00000001
MAPI_FORCE_UNICODE = 0x00040000


def support_body(version: str) -> str:
    return (
        "Здравствуйте!\r\n\r\n"
        "Пожалуйста, опишите проблему в Forecaster.\r\n\r\n"
        "Действия для воспроизведения:\r\n\r\n"
        "Ожидаемый результат:\r\n\r\n"
        "Фактический результат / сообщение об ошибке:\r\n\r\n"
        f"Версия Forecaster: {version}\r\n"
    )


def support_mailto(body: str) -> str:
    query = urlencode({"subject": SUPPORT_SUBJECT, "body": body}, quote_via=quote)
    return f"mailto:{SUPPORT_ADDRESS}?{query}"


def find_support_log(local_app_data=None) -> Path | None:
    """Only the log actually written by this application; never collect user data."""
    directory = local_app_data if local_app_data is not None else os.environ.get("LOCALAPPDATA")
    if not directory:
        return None
    path = Path(directory) / "Forecaster" / "update.log"
    try:
        if not path.is_symlink() and not path.parent.is_symlink() and not path.parent.is_junction():
            if path.is_file() and path.stat().st_size > 0:
                return path.absolute()
    except OSError:
        pass
    return None


class ComposeResult(Enum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    UNAVAILABLE = "unavailable"


# ULONG/FLAGS remain 32-bit even in a 64-bit process; pointers are pointer-sized.
ULONG = ctypes.c_uint32
PWSTR = ctypes.c_wchar_p


class MapiRecipDescW(ctypes.Structure):
    _fields_ = [
        ("ulReserved", ULONG), ("ulRecipClass", ULONG),
        ("lpszName", PWSTR), ("lpszAddress", PWSTR),
        ("ulEIDSize", ULONG), ("lpEntryID", ctypes.c_void_p),
    ]


class MapiFileDescW(ctypes.Structure):
    _fields_ = [
        ("ulReserved", ULONG), ("flFlags", ULONG), ("nPosition", ULONG),
        ("lpszPathName", PWSTR), ("lpszFileName", PWSTR), ("lpFileType", ctypes.c_void_p),
    ]


class MapiMessageW(ctypes.Structure):
    _fields_ = [
        ("ulReserved", ULONG), ("lpszSubject", PWSTR), ("lpszNoteText", PWSTR),
        ("lpszMessageType", PWSTR), ("lpszDateReceived", PWSTR),
        ("lpszConversationID", PWSTR), ("flFlags", ULONG),
        ("lpOriginator", ctypes.POINTER(MapiRecipDescW)), ("nRecipCount", ULONG),
        ("lpRecips", ctypes.POINTER(MapiRecipDescW)), ("nFileCount", ULONG),
        ("lpFiles", ctypes.POINTER(MapiFileDescW)),
    ]


def _mapi_send():
    if sys.platform != "win32":
        raise OSError("Simple MAPI is available only on Windows")
    # Absolute system path avoids searching the project / executable directory.
    library = ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "mapi32.dll"))
    send = library.MAPISendMailW
    send.argtypes = [
        ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(MapiMessageW), ULONG, ULONG,
    ]
    send.restype = ULONG
    return send


def compose_with_log(body: str, log: Path, parent_handle: int = 0) -> ComposeResult:
    """Show the default desktop mail client's modal compose UI, never silent send.

    The native dialog owns the interaction until closed, like a native file
    chooser. MAPI copies attachments before returning, so no temporary-file
    cleanup can invalidate a draft.
    """
    try:
        if not log.is_file():
            return ComposeResult.UNAVAILABLE
        recipient = MapiRecipDescW()
        recipient.ulRecipClass = 1  # MAPI_TO
        recipient.lpszName = SUPPORT_ADDRESS
        recipient.lpszAddress = f"SMTP:{SUPPORT_ADDRESS}"
        attachment = MapiFileDescW()
        attachment.nPosition = 0xFFFFFFFF
        attachment.lpszPathName = str(log.absolute())
        attachment.lpszFileName = log.name
        message = MapiMessageW()
        message.lpszSubject = SUPPORT_SUBJECT
        message.lpszNoteText = body
        message.nRecipCount = 1
        message.lpRecips = ctypes.pointer(recipient)
        message.nFileCount = 1
        message.lpFiles = ctypes.pointer(attachment)
        result = _mapi_send()(
            0, parent_handle, ctypes.byref(message),
            MAPI_DIALOG | MAPI_LOGON_UI | MAPI_FORCE_UNICODE, 0,
        )
    except (OSError, AttributeError, KeyError):
        return ComposeResult.UNAVAILABLE
    if result == 0:
        return ComposeResult.COMPLETED
    if result == 1:  # MAPI_E_USER_ABORT must not trigger a second draft.
        return ComposeResult.CANCELLED
    return ComposeResult.UNAVAILABLE
