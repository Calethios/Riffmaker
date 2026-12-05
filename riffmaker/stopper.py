"""The Stop and Pause buttons. Long jobs call check() between steps; request() also kills the video AI,
the LoRA trainer and interrupts the picture AI so the current step ends right away.
Pause is the same as Stop, but the job is remembered so it can be continued later (after a shutdown)."""
import threading

_EVENT = threading.Event()
_REASON = {"why": "stop"}
_KILLERS = []  # extra functions to call on stop (e.g. the LoRA trainer)


class Stopped(Exception):
    def __init__(self, why="stop"):
        super().__init__("Paused." if why == "pause" else "Stopped.")
        self.why = why


def reset():
    _EVENT.clear()
    _REASON["why"] = "stop"


def requested():
    return _EVENT.is_set()


def reason():
    return _REASON["why"]


_HOLD = {"why": None}  # set by the overnight guard: graphics card too hot / disk full -> wait, don't stop


def hold(why):
    """Make jobs wait at their next check() until release() (why = text for the status panel)."""
    _HOLD["why"] = why


def release():
    _HOLD["why"] = None


def holding():
    return _HOLD["why"]


def check():
    if _EVENT.is_set():
        raise Stopped(_REASON["why"])
    if _HOLD["why"]:
        import time
        from . import jobstatus
        jobstatus.update(desc=f"⏸ Waiting: {_HOLD['why']}")
        while _HOLD["why"] and not _EVENT.is_set():
            time.sleep(5)
        jobstatus.touch()
        if _EVENT.is_set():
            raise Stopped(_REASON["why"])


def on_stop(fn):
    if fn not in _KILLERS:
        _KILLERS.append(fn)


def request(why="stop"):
    _REASON["why"] = why
    _EVENT.set()
    from . import forge, motion  # (late import: avoids import loops)
    motion._kill()
    for fn in _KILLERS:
        try:
            fn()
        except Exception:
            pass
    try:
        if why != "watchdog" or forge.URL == forge.OWN_URL:  # the guard never touches the band's own Forge
            forge.interrupt()
    except Exception:
        pass
