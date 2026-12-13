"""Resource guard: our training must never disturb work already running on this Mac.

Rules (any one => our job must stop / not start):
  * a protected process is running (patterns in guard.json, e.g. your own long-running jobs)
  * macOS memory pressure level is not "normal"
  * free memory below `min_free_pct`
  * the system is actively swapping out (swap-outs above `max_swapout_pages_per_min`)
  * a STOP file exists in the project root
"""
import json
import os
import re
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CFG_PATH = os.path.join(ROOT, "guard.json")
STOP_FILE = os.path.join(ROOT, "STOP")
NO_ALONGSIDE_FILE = os.path.join(ROOT, "NO_ALONGSIDE")  # created if running alongside slowed protected work
DEFAULTS = dict(
    protected_patterns=[],  # process-name patterns of your own jobs that training must never slow down (set in guard.json)
    min_free_pct=30,
    max_swapout_pages_per_min=2000,
    check_every_s=30,
    # "alongside" mode: train with fewer workers while protected work runs, under stricter limits
    alongside=dict(enabled=True, workers=4, min_free_pct=35, max_swapout_pages_per_min=500, check_every_s=10),
)


def alongside_allowed(cfg):
    return cfg["alongside"].get("enabled", False) and not os.path.exists(NO_ALONGSIDE_FILE)


def load_cfg():
    cfg = dict(DEFAULTS)
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH) as f:
            cfg.update(json.load(f))
    return cfg


def _sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout


def swapouts():
    m = re.search(r"Swapouts:\s+(\d+)", _sh(["vm_stat"]))
    return int(m.group(1)) if m else 0


def pressure_level():
    try:
        return int(_sh(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip())
    except ValueError:
        return 1


def free_pct():
    m = re.search(r"free percentage:\s+(\d+)%", _sh(["memory_pressure"]))
    return int(m.group(1)) if m else 100


def protected_running(patterns):
    me = os.getpid()
    out = _sh(["ps", "-Ao", "pid=,command="])
    hits = []
    for line in out.splitlines():
        line = line.strip()
        pid, _, cmd = line.partition(" ")
        if not pid.isdigit() or int(pid) == me or "legged-locomotion-rl" in cmd:
            continue
        if any(p in cmd for p in patterns):
            hits.append(cmd[:80])
    return hits


class Guard:
    """mode = "normal" (protected work must be absent) or "alongside" (protected work allowed, stricter limits)."""

    def __init__(self, mode="normal"):
        self.mode = mode
        self.cfg = load_cfg()
        self.last_t = time.time()
        self.last_so = swapouts()
        self.strikes = 0

    def problems(self):
        """List of reasons we must not run right now (empty = OK)."""
        cfg = self.cfg = load_cfg()
        lim = {**cfg, **cfg["alongside"]} if self.mode == "alongside" else cfg
        why = []
        if os.path.exists(STOP_FILE):
            why.append("STOP file present")
        hits = protected_running(cfg["protected_patterns"])
        if hits and self.mode != "alongside":
            why.append(f"protected process running: {hits[0]}")
        if self.mode == "alongside" and not alongside_allowed(cfg):
            why.append("protected: alongside mode disabled")
        lvl = pressure_level()
        if lvl > 1:
            why.append(f"memory pressure level {lvl}")
        fp = free_pct()
        if fp < lim["min_free_pct"]:
            why.append(f"free memory {fp}% < {lim['min_free_pct']}%")
        now, so = time.time(), swapouts()
        rate = (so - self.last_so) / max(now - self.last_t, 1) * 60
        self.last_t, self.last_so = now, so
        if rate > lim["max_swapout_pages_per_min"]:
            why.append(f"system swapping out {rate:.0f} pages/min")
        return why

    def must_stop(self):
        """Called periodically by the trainer. Two consecutive bad checks => stop (avoids one-off blips),
        except STOP file / protected process, which stop immediately."""
        why = self.problems()
        hard = [w for w in why if w.startswith(("STOP", "protected"))]
        self.strikes = self.strikes + 1 if why else 0
        if hard or self.strikes >= (1 if self.mode == "alongside" else 2):
            return why
        return []

    def check_every(self):
        return self.cfg["alongside"]["check_every_s"] if self.mode == "alongside" else self.cfg["check_every_s"]
