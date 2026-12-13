"""Train the privileged teacher policy with PPO. CPU only. Resumable; exits with code 75 when the guard
asks it to yield (supervisor restarts it later), 0 when the step budget is reached."""
import argparse
import json
import os
import signal
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"  # inherited by env workers
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from locomotion.guard import STOP_FILE, Guard
from locomotion.ppo import PPO, Teacher
from locomotion.terrain import DEFAULT_COLS
from locomotion.vec_env import SubprocVec

YIELD = 75

# Collapse watchdog: if the mean reward of the last WIN iterations stays below COLLAPSE_FRAC of the best
# seen for PATIENCE iterations, roll back to the last healthy snapshot. After MAX_ROLLBACKS, stop + alert.
# Reward alone is not enough: it falls naturally as the curriculum gets harder (a false rollback at 77M steps
# undid 26M steps). A collapse needs BOTH reward and walking speed to fall far below their bests.
WIN, COLLAPSE_FRAC, SPEED_COLLAPSE_FRAC, PATIENCE, MAX_ROLLBACKS = 200, 0.35, 0.5, 300, 3


def health_from_log(path, upto_it):
    """Rebuild the watchdog state from log.jsonl (for checkpoints saved before the watchdog existed)."""
    rps, best = [], 0.0
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if "rew_per_step" in r and r["it"] <= upto_it:
                rps = (rps + [r["rew_per_step"]])[-WIN:]
                if len(rps) == WIN:
                    best = max(best, float(np.mean(rps)))
    return dict(rps=rps, best=best, low=0, rollbacks=0)


def save(path, net, ppo, it, steps, health, levels=None):
    tmp = path + ".tmp"
    torch.save(dict(net=net.state_dict(), opt=ppo.opt.state_dict(), lr=ppo.lr, it=it, steps=steps,
                    health=health, levels=levels), tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/teacher")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs-per-worker", type=int, default=48)
    ap.add_argument("--steps-per-env", type=int, default=24)
    ap.add_argument("--total-steps", type=float, default=500e6)
    ap.add_argument("--max-iters", type=int, default=0, help="stop after N iterations this session (smoke tests)")
    ap.add_argument("--threads", type=int, default=2, help="torch threads for the learner")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--cfg", default="{}", help='env config overrides as JSON, e.g. \'{"flat": true}\'')
    ap.add_argument("--init-std", type=float, default=1.0)
    ap.add_argument("--ent", type=float, default=0.01)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.run, exist_ok=True)
    ckpt = os.path.join(a.run, "latest.pt")
    logf = open(os.path.join(a.run, "log.jsonl"), "a")

    net = Teacher(init_std=a.init_std)
    ppo = PPO(net, ent=a.ent)
    it, steps, saved_levels = 0, 0, None
    health = dict(rps=[], best=0.0, low=0, rollbacks=0)
    healthy = os.path.join(a.run, "healthy.pt")
    alerts = os.path.join(a.run, "alerts.log")
    if os.path.exists(ckpt):
        s = torch.load(ckpt, weights_only=False)
        net.load_state_dict(s["net"]); ppo.opt.load_state_dict(s["opt"])
        ppo.lr, it, steps = s["lr"], s["it"], s["steps"]
        saved_levels = s.get("levels")
        health = s.get("health") or health_from_log(os.path.join(a.run, "log.jsonl"), it)
        print(f"resumed it={it} steps={steps:,} best_rps={health['best']:.2e} rollbacks={health['rollbacks']}",
              flush=True)

    def alert(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} it={it} steps={steps/1e6:.1f}M {msg}"
        print("WATCHDOG:", line, flush=True)
        with open(alerts, "a") as f:
            f.write(line + "\n")
        try:  # macOS notification so the user sees it without asking
            import subprocess
            subprocess.run(["osascript", "-e", f'display notification "{msg[:180]}" with title "Robot training watchdog"'],
                           timeout=10, capture_output=True)
        except Exception:
            pass

    guard = None if a.no_guard else Guard(os.environ.get("GUARD_MODE", "normal"))
    if guard and guard.problems():
        print("guard: not starting:", guard.problems(), flush=True)
        sys.exit(YIELD)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    venv = SubprocVec(a.workers, a.envs_per_worker, seed=a.seed * 7919 + it, cfg=json.loads(a.cfg))
    N, T = venv.n, a.steps_per_env
    if saved_levels is not None and len(saved_levels):
        # restore the terrain curriculum (worker count may differ between restarts: resample to fit)
        lv = np.random.default_rng(it).choice(np.asarray(saved_levels), venv.n)
        venv.set_levels(lv)
        print(f"restored curriculum: mean level {lv.mean():.2f}", flush=True)
    obs = torch.from_numpy(venv.obs)
    last_guard = time.time()
    session_iters = 0
    exit_code = 0
    print(f"envs={N} batch={N * T} workers={a.workers} guard={guard.mode if guard else None}", flush=True)
    try:
        while steps < a.total_steps:
            t0 = time.time()
            B_obs = torch.zeros(T, N, obs.shape[1]); B_act = torch.zeros(T, N, 12)
            B_logp = torch.zeros(T, N); B_val = torch.zeros(T, N)
            B_rew = torch.zeros(T, N); B_done = torch.zeros(T, N)
            infos = []
            with torch.no_grad():
                for t in range(T):
                    d = net.dist(obs)
                    act = d.sample()
                    B_obs[t], B_act[t] = obs, act
                    B_logp[t], B_val[t] = d.log_prob(act).sum(-1), net.value(obs)
                    o, r, dn, to, inf = venv.step(act.numpy())
                    r = torch.from_numpy(r) + ppo.gamma * B_val[t] * torch.from_numpy(to).float()
                    B_rew[t], B_done[t] = r, torch.from_numpy(dn).float()
                    obs = torch.from_numpy(o)
                    infos += inf
                last_val = net.value(obs)
            t_coll = time.time() - t0
            st = ppo.update(B_obs, B_act, B_logp, B_val, B_rew, B_done, last_val)
            it += 1; session_iters += 1; steps += N * T
            dt = time.time() - t0

            # walking metric: achieved body velocity along the commanded direction / commanded speed
            cmd, vel = B_obs[..., 6:8] / 2.0, B_obs[..., 45:47] / 2.0
            mov = cmd.norm(dim=-1) > 0.2
            speed_ratio = ((cmd * vel).sum(-1)[mov].mean() / (cmd.norm(dim=-1)[mov] ** 2).mean()).item()
            rec = dict(it=it, steps=steps, fps=N * T / dt, coll_s=t_coll, upd_s=dt - t_coll, speed_ratio=speed_ratio,
                       rew_per_step=B_rew.mean().item(), std=net.log_std.exp().mean().item(), time=time.time(), **st)
            if infos:
                rec["episodes"] = len(infos)
                rec["ep_len"] = float(np.mean([i["_len"] for i in infos]))
                rec["fell_frac"] = float(np.mean([i["_fell"] for i in infos]))
                for ci, kind in enumerate(DEFAULT_COLS):  # per terrain column: falls and progress vs command
                    ep = [i for i in infos if i["_col"] == ci]
                    if ep:
                        rec[f"col{ci}_{kind}_fell"] = float(np.mean([i["_fell"] for i in ep]))
                        rec[f"col{ci}_{kind}_prog"] = float(np.mean([i["_prog"] for i in ep]))
                        rec[f"col{ci}_{kind}_lvl"] = float(np.mean([i["_level"] for i in ep]))
                for k in infos[0]:
                    if not k.startswith("_") or k == "_return":
                        rec["r_" + k.lstrip("_")] = float(np.mean([i.get(k, 0.0) for i in infos]))
            if it % 10 == 0:
                lv = venv.levels()
                rec["level_mean"], rec["level_max"] = float(lv.mean()), int(lv.max())

            logf.write(json.dumps(rec) + "\n"); logf.flush()
            if it % 10 == 0 or session_iters <= 3:
                print(f"it {it:5d} steps {steps/1e6:7.1f}M fps {rec['fps']:6.0f} "
                      f"ret {rec.get('r_return', float('nan')):6.2f} len {rec.get('ep_len', float('nan')):5.0f} "
                      f"fell {rec.get('fell_frac', float('nan')):.2f} lvl {rec.get('level_mean', float('nan')):.2f} "
                      f"track {rec.get('r_tracking_lin_vel', float('nan')):.2f} speed {speed_ratio:.2f} std {rec['std']:.2f}", flush=True)

            # not-walking watchdog: after 5M steps the robot should follow commands at least a little
            health["spd"] = (health.get("spd", []) + [speed_ratio])[-WIN:]
            if steps > 5e6 and not health.get("walk_alerted") and np.mean(health["spd"]) < 0.2:
                alert(f"robot is not walking (speed ratio {np.mean(health['spd']):.2f} after {steps/1e6:.0f}M steps)")
                health["walk_alerted"] = True
            # collapse watchdog
            health["rps"] = (health["rps"] + [rec["rew_per_step"]])[-WIN:]
            if len(health["rps"]) == WIN:
                roll = float(np.mean(health["rps"]))
                spd = float(np.mean(health["spd"]))
                health["best"] = max(health["best"], roll)
                health["best_spd"] = max(health.get("best_spd", 0.0), spd)
                collapsed = roll < COLLAPSE_FRAC * health["best"] and spd < SPEED_COLLAPSE_FRAC * health["best_spd"]
                health["low"] = health["low"] + 1 if collapsed else 0
                if health["low"] >= PATIENCE:
                    if health["rollbacks"] >= MAX_ROLLBACKS or not os.path.exists(healthy):
                        alert(f"collapse again (reward {roll:.2e} vs best {health['best']:.2e}); "
                              "STOPPING training - needs a human/Claude look")
                        open(STOP_FILE, "w").close()
                        exit_code = YIELD
                        break
                    h = torch.load(healthy, weights_only=False)
                    net.load_state_dict(h["net"]); ppo.opt.load_state_dict(h["opt"])
                    ppo.lr, it, steps = h["lr"], h["it"], h["steps"]
                    for g in ppo.opt.param_groups:
                        g["lr"] = ppo.lr
                    health["rollbacks"] += 1
                    alert(f"collapse detected (reward {roll:.2e} vs best {health['best']:.2e}); rolled back to "
                          f"it={it} (rollback {health['rollbacks']}/{MAX_ROLLBACKS})")
                    health["rps"], health["low"] = [], 0
                    logf.write(json.dumps(dict(it=it, steps=steps, rollback=health["rollbacks"])) + "\n")
                    continue

            if it % 25 == 0:
                save(ckpt, net, ppo, it, steps, health, venv.levels())
            if it % 250 == 0:
                save(os.path.join(a.run, f"it{it:06d}.pt"), net, ppo, it, steps, health)
                if (len(health["rps"]) == WIN and np.mean(health["rps"]) >= 0.5 * health["best"]
                        and np.mean(health["spd"]) >= 0.7 * health.get("best_spd", 0.0)):
                    save(healthy, net, ppo, it, steps, health)
            if stop["flag"]:
                print("signal: saving and yielding", flush=True)
                exit_code = YIELD
                break
            if guard and time.time() - last_guard > guard.check_every():
                last_guard = time.time()
                why = guard.must_stop()
                if why:
                    print("guard: yielding ->", "; ".join(why), flush=True)
                    exit_code = YIELD
                    break
            if a.max_iters and session_iters >= a.max_iters:
                break
    finally:
        try:
            lv_now = venv.levels()
        except Exception:
            lv_now = saved_levels
        save(ckpt, net, ppo, it, steps, health, lv_now)
        venv.close()
        logf.close()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
