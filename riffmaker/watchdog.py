"""The overnight guard (keep-alive), the part inside Riffmaker. On for every long job, nothing to tick.

- Watches that a long job really makes progress. No progress for a while (20 min, longer for very slow steps)
  = stuck: the stuck part is stopped and started again (the job continues where it was).
- If the job doesn't react to that within 3 minutes (e.g. an endless loop), it asks the outside helper
  (riffmaker/guard.py, started by Riffmaker itself) to restart Riffmaker; Riffmaker then continues by itself.
- Restarts: at most 3 in a row; an hour of good running gives 3 fresh tries (shared with the helper).
- A piece (one shot) that gets stuck twice is skipped and named in the report, so the rest still gets done.
- Graphics card too hot / disk almost full: the job WAITS (pause, not restart) and goes on when it's OK again.
- Never touches the band's own Forge or Ollama.
- Everything goes into a morning report shown at the top of the page.
Files (per port, in logs/): heartbeat_<port>.json, guard_state_<port>.json, night_report_<port>.json,
resume_<port>.json.
"""
import atexit
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import guard, jobstatus, stopper

NO_PROGRESS = 20 * 60   # seconds without progress = stuck
SOFT_GRACE = 180        # the stuck part was asked to stop: wait this long before restarting Riffmaker
HOT, COOL = 90, 80      # graphics card °C: wait above HOT until it is back at COOL
DISK_LOW, DISK_OK = 2.0, 4.0  # GB free: wait below DISK_LOW until DISK_OK
REPORT_AFTER = 30 * 60  # jobs this long (or with events) get a morning report

_port = None
_lock = threading.Lock()
_s = {"job": None, "spec": None, "fn": None, "piece": None, "stuck": None, "hard": None, "closing": False,
      "hold": None, "hold_t": 0, "resuming": False}
_skip_cache = {"t": 0, "keys": set()}


def _files():
    return guard.files(_port or 0)


# ---------------- the report ----------------
def event(text):
    if _port is None:
        return
    guard.report(_port, text)


def _new_report(name, project):
    guard.write(_files()["night_report"], {"job": name, "project": Path(project).name if project else "",
                                           "started": time.time(), "events": [], "result": None, "seen": False})


def report_md():
    """(show?, markdown) for the morning report banner."""
    rep = guard.read(_files()["night_report"]) if _port else None
    if not rep or rep.get("seen") or not rep.get("result"):
        return False, ""
    took = rep.get("ended", rep["started"]) - rep["started"]
    if not rep.get("events") and took < REPORT_AFTER:
        return False, ""
    res = {"done": "✅ finished", "stopped": "⏹ stopped by you", "paused": "⏸ paused by you",
           "failed": "❌ ended with an error", "gave up": "❌ the guard gave up"}.get(rep["result"], rep["result"])
    when = time.strftime("%a %H:%M", time.localtime(rep["started"]))
    end = time.strftime("%H:%M", time.localtime(rep.get("ended", rep["started"])))
    lines = [f"### 🌙 Report: {rep.get('title') or rep['job']}" + (f" — {rep['project']}" if rep.get("project") else ""),
             f"Started {when} · ended {end} ({jobstatus.fmt(took)}) · **{res}**"
             + (f": {rep['msg']}" if rep.get("msg") else "")]
    if rep.get("events"):
        lines.append("")
        for e in rep["events"]:
            lines.append(f"- {time.strftime('%H:%M', time.localtime(e['t']))} {e['text']}")
    else:
        lines.append("\nNo problems: the guard didn't have to step in.")
    skipped = guard.state(_port).get("skip", [])
    if skipped:
        lines.append("\n**Skipped because they got stuck twice:** "
                     + ", ".join(f"shot #{int(k.split('|')[2]) + 1} ({k.split('|')[1]})" for k in skipped)
                     + ". Open the project and draw / check them again.")
    return True, "\n".join(lines)


def report_seen():
    f = _files()["night_report"]
    rep = guard.read(f)
    if rep:
        rep["seen"] = True
        guard.write(f, rep)


# ---------------- jobs ----------------
def job_started(name, project=None):
    """Called by the app when a long job starts (also when it continues after a restart)."""
    if _port is None:
        return
    with _lock:
        resumed = _s["resuming"]
        _s.update(job=name, spec=None, fn=None, piece=None, stuck=None, hard=None, resuming=False)
    if resumed:
        event("▶ Riffmaker started again and continued the job.")
    else:  # started by the band: fresh restart budget, nothing skipped, a new report
        guard.save_state(_port, dict(guard.state(_port), streak=0, last=0, strikes={}, skip=[]))
        _new_report(name, project)
        _files()["resume"].unlink(missing_ok=True)


def job_ended(result, msg=""):
    if _port is None:
        return
    with _lock:
        _s.update(job=None, spec=None, fn=None, piece=None, stuck=None, hard=None)
    f = _files()["night_report"]
    rep = guard.read(f)
    if rep:
        snap = jobstatus.snapshot() or {}
        rep.update(result=result, ended=time.time(), msg=(msg or "")[:200], title=snap.get("title") or rep["job"])
        guard.write(f, rep)
    _files()["resume"].unlink(missing_ok=True)
    stopper.release()


def set_resume(spec=None, fn=None):
    """How to continue this job. spec (JSON) = after a restart of Riffmaker; fn = for a retry inside the
    running app (else the job simply runs again with the same inputs, which continues where it was)."""
    with _lock:
        _s["spec"], _s["fn"] = spec, fn


def resume_fn():
    return _s["fn"]


def retry(why):
    """The job got stuck or failed: may it try again? (counts as a restart)."""
    with _lock:
        _s["stuck"] = _s["hard"] = None
    if _port is None or not guard.take_restart(_port):
        if _port is not None:
            event(f"❌ {why}. It was already restarted {guard.MAX_RESTARTS} times in a row, so the guard stopped "
                  f"trying. Everything finished before this is kept.")
        return False
    event(f"🔁 {why}. The stuck part was started again.")
    stopper.reset()
    jobstatus.touch()
    return True


# ---------------- pieces (one shot), skipped when they get stuck twice ----------------
def _key(project, kind, sid):
    return f"{Path(project).name}|{kind}|{sid}"


def piece(project, kind, sid):
    with _lock:
        _s["piece"] = _key(project, kind, sid) if kind else None


def skipped(project, kind, sid):
    if _port is None:
        return False
    now = time.time()
    if now - _skip_cache["t"] > 5:
        _skip_cache.update(t=now, keys=set(guard.state(_port).get("skip", [])))
    return _key(project, kind, sid) in _skip_cache["keys"]


def _strike(piece_key):
    """The piece being made when the job got stuck; the second time it is skipped."""
    if not piece_key:
        return
    st = guard.state(_port)
    strikes = st.setdefault("strikes", {})
    strikes[piece_key] = strikes.get(piece_key, 0) + 1
    if strikes[piece_key] >= 2 and piece_key not in st.setdefault("skip", []):
        st["skip"].append(piece_key)
        _, kind, sid = piece_key.split("|")
        event(f"⏭ Shot #{int(sid) + 1} ({kind}) got stuck twice: it is skipped so the rest can be done.")
    guard.save_state(_port, st)
    _skip_cache["t"] = 0


# ---------------- the watcher ----------------
def _heartbeat():
    snap = jobstatus.progress_info()
    with _lock:
        hb = {"pid": os.getpid(), "t": time.time(), "port": _port, "job": bool(_s["job"]) and snap is not None,
              "desc": snap[2] if snap else "", "resume": _s["spec"], "hard_restart": _s["hard"],
              "closing": _s["closing"], "exe": sys.executable, "argv": sys.argv, "cwd": os.getcwd(),
              "bat": _s.get("bat"), "console_pid": _s.get("console_pid")}
    guard.write(_files()["heartbeat"], hb)


def _health_holds():
    h = jobstatus.health()
    temp, free = h.get("gpu_temp"), h.get("disk_free", 99)
    why = stopper.holding()
    if not why:
        if temp and temp >= HOT:
            stopper.hold(f"the graphics card is very hot ({temp} °C); it goes on at {COOL} °C")
            _s["hold_t"] = time.time()
            event(f"🌡 The graphics card reached {temp} °C: the job waited to cool down.")
        elif free < DISK_LOW:
            stopper.hold(f"the disk is almost full ({free:.1f} GB left); free some space (Clean up)")
            _s["hold_t"] = time.time()
            event(f"💾 Only {free:.1f} GB disk space left: the job waits until there is space again.")
    elif ("hot" in why and (not temp or temp <= COOL)) or ("disk" in why and free >= DISK_OK):
        stopper.release()
        event(f"▶ Going on after waiting {jobstatus.fmt(time.time() - _s['hold_t'])}.")


def _check_stuck():
    info = jobstatus.progress_info()
    if not info or not _s["job"] or stopper.holding():
        return
    title, stage, desc, since, per_unit = info
    limit = max(NO_PROGRESS, 4 * per_unit)
    now = time.time()
    if _s["stuck"] is None and since > limit:
        _s["stuck"] = now
        _strike(_s["piece"])
        event(f"⚠ No progress for {int(since // 60)} min while: {desc}.")
        stopper.request("watchdog")  # the job stops its stuck part at the next check and starts it again
    elif _s["stuck"] and now - _s["stuck"] > SOFT_GRACE and not _s["hard"]:
        # the job didn't react (endless loop or a hung call): the outside helper restarts Riffmaker
        _s["hard"] = f"The job was stuck ({desc}) and didn't react"


def _helper_alive():
    """Is the small helper outside Riffmaker running? (cached 30 s: it only changes on a restart)"""
    c = _s.setdefault("helper", {"t": 0, "ok": None})
    if time.time() - c["t"] > 30:
        gp = guard.state(_port).get("guard_pid") if _port else None
        c.update(t=time.time(), ok=guard.alive(gp) if gp else None)
    return c["ok"]


def panel_html():
    """The live guard panel (bottom left): only shown while a long job runs."""
    import html
    info = jobstatus.progress_info()
    if _port is None or not _s["job"] or not info:
        return '<div class="rm-panel rm-guard idle"></div>'
    title, stage, desc, since, per_unit = info
    limit = max(NO_PROGRESS, 4 * per_unit)
    h = jobstatus.health()
    temp, free = h.get("gpu_temp"), h.get("disk_free", 99)
    st = guard.state(_port)
    rep = guard.read(_files()["night_report"]) or {}
    events = rep.get("events", [])
    hold = stopper.holding()
    helper = _helper_alive()
    ok, warn = '<span class="ok">✓</span>', '<span class="warn">⚠</span>'

    if _s["hard"]:
        head = f'{warn} <b>Restarting Riffmaker</b>: the stuck part didn\'t react.'
    elif _s["stuck"]:
        head = f'{warn} <b>No progress for {int(since // 60)} min</b>: the stuck part is being started again.'
    elif hold:
        head = f'⏸ <b>Waiting</b>: {html.escape(hold)}.'
    elif events:
        head = f'{ok} <b>Going fine now</b> (the guard stepped in {len(events)}× this job, see below).'
    else:
        head = f'{ok} <b>All fine</b>: nothing to do so far.'

    rows = [
        (since < limit * 0.5, f"Work moving: last progress {jobstatus.fmt(since)} ago "
                              f"(counts as stuck after {int(limit // 60)} min)"),
        (helper is not False, "Helper outside Riffmaker: " + ("running" if helper else
                              "not running (it can't restart a frozen Riffmaker)" if helper is False else "checking…")),
    ]
    if temp:
        rows.append((temp < HOT - 5, f"Graphics card: {temp} °C (waits at {HOT} °C)"))
    rows.append((free >= DISK_LOW * 3, f"Disk: {free:.0f} GB free (waits below {DISK_LOW:.0f} GB)"))
    used = st.get("streak", 0)
    rows.append((used == 0, f"Restarts: {used} of {guard.MAX_RESTARTS} used"))
    skip = st.get("skip", [])
    if skip:
        rows.append((False, f"Skipped because stuck twice: {len(skip)} (named in the report)"))

    out = ['<div class="rm-panel rm-guard">', '<div class="t">🛡 Overnight guard — watching</div>',
           f'<div class="do">{head}</div>', '<div class="health">']
    out += [f'<div>{ok if good else warn} {html.escape(text)}</div>' for good, text in rows]
    out.append('</div>')
    if events:
        out.append('<div class="st">')
        out += [f'<div>{time.strftime("%H:%M", time.localtime(e["t"]))} {html.escape(e["text"])}</div>'
                for e in events[-4:]]
        out.append('</div>')
    out.append('<div class="muted">The full report appears at the top of the page when the job ends.</div></div>')
    return "".join(out)


def _loop():
    while True:
        try:
            if _s["job"]:
                _health_holds()
                _check_stuck()
            _heartbeat()
        except Exception:
            pass
        time.sleep(10)


def _start_guard():
    st = guard.state(_port)
    gp = st.get("guard_pid")
    try:
        import psutil
        if gp and psutil.pid_exists(gp) and "guard.py" in " ".join(psutil.Process(gp).cmdline()):
            return  # already running (e.g. it just restarted Riffmaker)
    except Exception:
        pass
    pyw = Path(sys.executable).with_name("pythonw.exe")
    cmd = [str(pyw if pyw.exists() else sys.executable), str(Path(guard.__file__)), str(_port)]
    # started through "cmd /c start", which ends right away: the helper is then not Riffmaker's child, so
    # closing a frozen Riffmaker together with everything it started doesn't close the helper too
    flags = subprocess.CREATE_NO_WINDOW
    for extra in (subprocess.CREATE_BREAKAWAY_FROM_JOB, 0):
        try:
            subprocess.Popen(["cmd", "/c", "start", "", *cmd], creationflags=flags | extra, close_fds=True,
                             cwd=str(guard.ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
        except OSError:
            continue


def _closing(*_):
    _s["closing"] = True
    try:
        _heartbeat()
    except Exception:
        pass
    return 0


_handler = None


def start(port):
    """Called once when Riffmaker starts. Returns the job to continue after a restart by the guard, or None."""
    global _port, _handler
    _port = int(port)
    try:  # started with "Start Riffmaker.bat": a restart opens that same window again
        import psutil
        parent = psutil.Process(os.getppid())
        line = " ".join(parent.cmdline())
        if parent.name().lower() == "cmd.exe" and ".bat" in line.lower():
            bat = next((a.strip('"') for a in parent.cmdline() if a.lower().strip('"').endswith(".bat")), None)
            _s["bat"] = bat if bat and Path(bat).exists() else None
            _s["console_pid"] = parent.pid
    except Exception:
        pass
    # closing the window / Ctrl+C = closed on purpose (the helper must not restart it)
    try:
        import ctypes
        HandlerRoutine = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
        _handler = HandlerRoutine(_closing)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_handler, True)
    except Exception:
        pass
    atexit.register(_closing)
    spec = None
    if os.environ.pop("RIFF_RESUMED", "") == "1":
        spec = guard.read(_files()["resume"])
        if not spec:
            event("Riffmaker started again, but this job can't continue by itself: start it again in the morning.")
    else:
        _files()["resume"].unlink(missing_ok=True)
    _heartbeat()
    threading.Thread(target=_loop, daemon=True, name="riffmaker-watchdog").start()
    _start_guard()
    return spec


def resuming():
    """The next job_started() is the continuation after a restart."""
    _s["resuming"] = True
