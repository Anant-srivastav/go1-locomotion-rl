"""Long-run checker for runs/teacher. Exit 0 (= wake Claude) on anything wrong or at each 25M-step milestone.
Usage: python scripts/watch_main.py   (loops; checks every 60 s)"""
import json, os, subprocess, sys, time
import numpy as np
RUN, STATE = "runs/teacher", "runs/teacher/watch_state.json"
st = json.load(open(STATE)) if os.path.exists(STATE) else {}
start = st.get("start_steps"); n_alerts = st.get("alerts", 0); next_report = st.get("next_report")
goal = st.get("level_goal")  # [by_steps, min_level]: wake if the curriculum hasn't reached it in time
while True:
    L = [json.loads(l) for l in open(f"{RUN}/log.jsonl") if "rew_per_step" in l]
    if start is None: start = L[0]["steps"]
    if next_report is None: next_report = (L[-1]["steps"] // 25e6 + 1) * 25e6
    S = L[-100:]; f = lambda k: float(np.nanmean([r.get(k, np.nan) for r in S]))
    steps, rel = L[-1]["steps"], (L[-1]["steps"] - start) / 1e6
    lv = float(np.nanmean([r["level_mean"] for r in L[-300:] if "level_mean" in r][-30:] or [np.nan]))
    alerts = open(f"{RUN}/alerts.log").read().splitlines() if os.path.exists(f"{RUN}/alerts.log") else []
    sup = subprocess.run(["pgrep", "-if", "python.*supervisor.py"], capture_output=True).returncode == 0
    why = []
    if rel > 2 and f("speed_ratio") < 0.3: why.append("REGRESSED: speed ratio < 0.3")
    if rel > 1 and f("fell_frac") > 0.85: why.append("BROKE: falling > 85%")
    # curriculum trend: mean level over the last ~1.4M steps vs ~15M steps earlier must rise by >= 0.3
    lvl_recs = [(r["steps"], r["level_mean"]) for r in L if "level_mean" in r]
    old = [l for s_, l in lvl_recs if steps - 16.5e6 <= s_ <= steps - 15e6]
    if old and lv < 6 and lv - float(np.mean(old)) < 0.3 and steps >= st.get("trend_ok_after", 0):
        why.append(f"CURRICULUM FLAT: level {lv:.2f} vs {np.mean(old):.2f} 15M steps ago")
        st["trend_ok_after"] = steps + 10e6  # don't re-fire for 10M steps
    if len(alerts) > n_alerts: why.append("WATCHDOG ALERT: " + alerts[-1])
    if not sup and not os.path.exists("STOP"): why.append("SUPERVISOR NOT RUNNING")
    if goal and steps >= goal[0]:
        why.append(f"LEVEL GOAL {'MET' if lv >= goal[1] else 'MISSED'}: level {lv:.2f} vs {goal[1]} by {goal[0]/1e6:.0f}M")
        goal = None
    if st.get("wake_at") and steps >= st["wake_at"]:
        why.append(f"SCHEDULED CHECK at {st['wake_at']/1e6:.0f}M"); st["wake_at"] = None
    if steps >= next_report: why.append(f"MILESTONE {steps/1e6:.0f}M"); next_report += 25e6
    if why:
        json.dump(dict(start_steps=start, alerts=len(alerts), next_report=next_report, level_goal=goal,
                       trend_ok_after=st.get("trend_ok_after", 0), wake_at=st.get("wake_at")), open(STATE, "w"))
        print(f"{time.strftime('%H:%M')} steps={steps/1e6:.1f}M (+{rel:.1f}M) speed={f('speed_ratio'):.2f} "
              f"fell={f('fell_frac'):.2f} level={lv:.2f} fps={f('fps'):.0f}\n" + "\n".join(why))
        sys.exit(0)
    time.sleep(60)
