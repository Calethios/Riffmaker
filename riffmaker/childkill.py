"""Ties the helper programs Riffmaker starts (Forge, FramePack) to Riffmaker itself, using a Windows
"job object": when Riffmaker's window is closed (or it crashes), Windows ends them too, so nothing keeps
the graphics card busy in the background. Their own child processes are included automatically."""
import ctypes
from ctypes import wintypes

_job = None


class _BASIC(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _IO(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _EXTENDED(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BASIC), ("IoInfo", _IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _get_job():
    global _job
    if _job is None:
        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        h = k32.CreateJobObjectW(None, None)
        info = _EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(wintypes.HANDLE(h), 9, ctypes.byref(info), ctypes.sizeof(info))
        _job = h
    return _job


def adopt(pid):
    """End this process (and what it starts) when Riffmaker ends. Never raises."""
    try:
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = wintypes.HANDLE
        ph = k32.OpenProcess(0x0001 | 0x0100, False, int(pid))  # TERMINATE | SET_QUOTA
        if ph:
            k32.AssignProcessToJobObject(wintypes.HANDLE(_get_job()), wintypes.HANDLE(ph))
            k32.CloseHandle(wintypes.HANDLE(ph))
    except Exception:
        pass
