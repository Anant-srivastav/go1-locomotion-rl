"""Supervisor: runs training only when the guard allows it, restarts it after it yields.

Modes:
  normal    - no protected work running: full worker count
  alongside - protected work (e.g. another long-running job of yours) is running: fewer workers, stricter guard
When protected work ends, an alongside run is restarted in normal mode (more workers) right away.

Run detached at lowest priority:  nohup nice -n 19 uv run python scripts/supervisor.py -- <train args> &
Stop everything:                  scripts/stop.sh
"""
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from locomotion.guard import STOP_FILE, Guard, alongside_allowed, load_cfg, protected_running  # noqa: E402

PIDFILE = os.path.join(ROOT, "supervisor.pid")
TRAIN_PID = os.path.join(ROOT, "train.pid")
LOG = os.path.join(ROOT, "runs", "supervisor.log")


def log(msg):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def with_workers(args, n):
    args = list(args)
    if "--workers" in args:
        args[args.index("--workers") + 1] = str(n)
    else:
        args += ["--workers", str(n)]
    return args


def main():
    script = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".py") else "scripts/train_teacher.py"
    train_args = [x for x in sys.argv[1:] if x not in ("--", script)]
    full_workers = int(train_args[train_args.index("--workers") + 1]) if "--workers" in train_args else 8
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))
    failures, last_reason = 0, None
    log(f"supervisor started: {script} {' '.join(train_args)}")
    try:
        while True:
            if os.path.exists(STOP_FILE):
                log("STOP file present -> supervisor exiting")
                return
            cfg = load_cfg()
            prot = protected_running(cfg["protected_patterns"])
            mode = "alongside" if prot and alongside_allowed(cfg) else "normal"
            why = Guard(mode).problems()
            if why:
                if why[0] != last_reason:
                    log(f"waiting ({mode}): " + "; ".join(why))
                    last_reason = why[0]
                time.sleep(60)
                continue
            last_reason = None
            workers = cfg["alongside"]["workers"] if mode == "alongside" else full_workers
            log(f"starting training: mode={mode} workers={workers}")
            env = dict(os.environ, GUARD_MODE=mode)
            p = subprocess.Popen(["nice", "-n", "19", sys.executable, script, *with_workers(train_args, workers)],
                                 cwd=ROOT, env=env)
            with open(TRAIN_PID, "w") as f:
                f.write(str(p.pid))
            upgrade = False
            while p.poll() is None:
                time.sleep(15)
                if mode == "alongside" and not upgrade and not protected_running(load_cfg()["protected_patterns"]):
                    log("protected work finished -> restarting with full workers")
                    upgrade = True
                    p.send_signal(signal.SIGTERM)
            rc = p.returncode
            if rc == 0:
                log("training finished (budget reached)")
                return
            if rc == 75:
                failures = 0
                if upgrade:
                    continue
                log("training yielded to protect other work; cooling down 3 min")
                time.sleep(180)
                continue
            failures += 1
            log(f"training crashed rc={rc} (failure {failures}/3)")
            if failures >= 3:
                log("too many crashes -> supervisor exiting")
                return
            time.sleep(60)
    finally:
        for f in (PIDFILE, TRAIN_PID):
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    main()
