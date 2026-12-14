"""Background checker for student distillation. Exits (waking Claude) on any problem or milestone."""
import json, os, subprocess, sys, time

RUN = "runs/student"
STATE = f"{RUN}/watch_state.json"
TOTAL = 60e6


def recent(L, n=30, key=None):
    rs = [r for r in L if key is None or key in r][-n:]
    return sum(r[key] for r in rs) / max(len(rs), 1) if key else rs


st = json.load(open(STATE)) if os.path.exists(STATE) else {"next_report": 10e6, "beta0_seen": False}
while True:
    time.sleep(60)
    L = [json.loads(l) for l in open(f"{RUN}/log.jsonl")] if os.path.exists(f"{RUN}/log.jsonl") else []
    if not L:
        continue
    s, beta = L[-1]["steps"], L[-1]["beta"]
    spd, la = recent(L, key="speed_ratio"), recent(L, key="loss_act")
    fell = recent(L, key="fell_frac")
    print(f"{time.strftime('%H:%M')} steps={s/1e6:.1f}M beta={beta:.2f} loss_a={la:.3f} speed={spd:.2f} fell={fell:.2f}", flush=True)
    why = None
    if subprocess.run(["pgrep", "-if", "python.*supervisor.py"], capture_output=True).returncode:
        why = "SUPERVISOR NOT RUNNING"
    elif s >= TOTAL - 1e5:
        why = "DONE"
    elif beta == 0 and not st["beta0_seen"]:
        st["beta0_seen"], st["beta0_steps"], st["beta0_loss"] = True, s, la
        why = "BETA ZERO: student now drives alone"
    elif st["beta0_seen"] and s > st["beta0_steps"] + 2e6 and (spd < 0.3 or fell > 0.5):
        why = f"STUDENT FAILING: speed {spd:.2f} fell {fell:.2f}"
    elif la > 0.6 or fell > 0.6 or (fell > 0.4 and st["beta0_seen"] and s > st["beta0_steps"] + 3e6):
        why = f"DEGRADING: loss_act {la:.3f} fell {fell:.2f}"
    elif st["beta0_seen"] and s > st["beta0_steps"] + 6e6 and la > st.get("beta0_loss", 1) * 1.05:
        why = f"NOT IMPROVING after hand-off: loss_act {la:.3f} vs {st['beta0_loss']:.3f} at beta=0"
    elif s >= st.get("check_at", 1e18):
        st.pop("check_at")
        lv = recent(L, key="level_mean")
        why = f"SCHEDULED CHECK: level {lv:.2f} fell {fell:.2f} loss_a {la:.3f}"
    elif s >= st["next_report"]:
        st["next_report"] += 10e6
        why = f"MILESTONE {s/1e6:.0f}M"
    if why:
        json.dump(st, open(STATE, "w"))
        print(why, flush=True)
        sys.exit(0)
