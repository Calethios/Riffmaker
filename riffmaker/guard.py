"""The outside part of the overnight guard: a small hidden helper that Riffmaker starts by itself. It runs as its
own process, so it still works when Riffmaker freezes or crashes. When Riffmaker stops responding during a long
job (or asks for it), the helper closes it, starts it again and Riffmaker continues the job where it was.

Rules (the band's choice, 2026-12-05): at most 3 restarts in a row; an hour of good running since the last
restart gives 3 fresh tries. It never touches the band's own Forge or Ollama (only Riffmaker and what Riffmaker
itself started). Everything it does goes into the morning report.

Run: pythonw guard.py <port>   (only standard Python + psutil, no Riffmaker imports)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
MAX_RESTARTS = 3
GOOD_RUN = 3600         # an hour without trouble since the last restart = a fresh count
FROZEN_AFTER = 180      # no heartbeat for this long during a job = Riffmaker is frozen
GRACE = int(os.environ.get("RIFF_GUARD_GRACE", 240))  # after (re)starting, give Riffmaker this long to come up


def files(port):
    return {k: LOGS / f"{k}_{port}.json" for k in ("heartbeat", "guard_state", "night_report", "resume")}


def read(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return default


def write(p, data):
    p = Path(p)
    p.parent.mkdir(exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, p)


# ---------------- restart budget (shared with the app's own watcher) ----------------
def state(port):
    return read(files(port)["guard_state"], {}) or {}


def save_state(port, st):
    write(files(port)["guard_state"], st)


def take_restart(port):
    """True if one more restart is allowed (and counts it)."""
    st = state(port)
    now = time.time()
    if now - st.get("last", 0) >= GOOD_RUN:
        st["streak"] = 0
    if st.get("streak", 0) >= MAX_RESTARTS:
        return False
    st["streak"] = st.get("streak", 0) + 1
    st["last"] = now
    save_state(port, st)
    return True


def report(port, text):
    """Add a line to the morning report."""
    f = files(port)["night_report"]
    rep = read(f, None) or {"job": "", "started": time.time(), "events": [], "result": None, "seen": False}
    rep.setdefault("events", []).append({"t": time.time(), "text": text})
    write(f, rep)


# ---------------- processes ----------------
def _ps():
    import psutil
    return psutil


def alive(pid):
    try:
        ps = _ps()
        return bool(pid) and ps.pid_exists(pid) and ps.Process(pid).status() != ps.STATUS_ZOMBIE
    except Exception:
        return False


def kill_tree(pid):
    if pid and alive(pid):
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)


def start_app(hb):
    env = dict(os.environ, RIFF_RESUMED="1")
    if hb.get("bat") and Path(hb["bat"]).exists():  # the way the band starts it: the same window as always
        subprocess.Popen(["cmd", "/c", "start", "", hb["bat"]], cwd=str(Path(hb["bat"]).parent), env=env,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        subprocess.Popen([hb["exe"], *hb["argv"]], cwd=hb.get("cwd") or str(ROOT), env=env,
                         creationflags=subprocess.CREATE_NEW_CONSOLE)


def restart(port, hb, why):
    """Close the frozen Riffmaker and start it again (if the budget allows). Returns False when it gives up."""
    desc = f" (it was busy with: {hb['desc']})" if hb.get("desc") else ""
    pid = hb.get("pid")
    if not take_restart(port):
        report(port, f"❌ {why}{desc}. Riffmaker was already restarted {MAX_RESTARTS} times in a row, so the guard "
                     f"stopped trying. Everything finished before this is kept.")
        kill_tree(hb.get("console_pid") or pid)  # a frozen Riffmaker only keeps the graphics card busy
        return False
    if hb.get("resume"):
        write(files(port)["resume"], hb["resume"])
    report(port, f"🔁 {why}{desc}. The guard restarted Riffmaker and it continued the job.")
    kill_tree(hb.get("console_pid") or pid)
    for _ in range(30):
        if not alive(pid):
            break
        time.sleep(1)
    time.sleep(5)  # let Windows free the port
    hb2 = dict(hb, closing=False, hard_restart=None, t=time.time())
    write(files(port)["heartbeat"], hb2)
    start_app(hb)
    return True


def main(port):
    st = state(port)
    st["guard_pid"] = os.getpid()
    save_state(port, st)
    hb_file = files(port)["heartbeat"]
    grace_until = time.time() + GRACE
    while True:
        time.sleep(15)
        hb = read(hb_file)
        if not hb:
            if time.time() > grace_until + 600:
                return
            continue
        pid = hb.get("pid")
        now = time.time()
        if not alive(pid):
            if hb.get("closing") or not hb.get("job"):
                if now > grace_until:
                    return  # Riffmaker was closed normally: the guard's work is done
                continue
            if now < grace_until:
                continue
            # gone in the middle of a job, without being closed: it crashed
            if not restart(port, hb, "Riffmaker closed unexpectedly in the middle of the job"):
                return
            grace_until = time.time() + GRACE
            continue
        if now < grace_until or not hb.get("job"):
            continue
        frozen = now - hb.get("t", now) > FROZEN_AFTER
        if frozen or hb.get("hard_restart"):
            why = "Riffmaker stopped responding" if frozen else hb["hard_restart"]
            if not restart(port, hb, why):
                return
            grace_until = time.time() + GRACE


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7870)
