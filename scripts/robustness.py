"""Robustness sweep on flat ground: pushes, added load, low friction, weak motors.
64 robots per setting, 10 s each, command 0.8 m/s forward. Reports % of robots that fell and speed tracking.
Training randomization (for reference): friction 0.3-1.25, added mass -1..+2 kg, kp x0.8-1.2, push 0.5 m/s / 8 s.
usage: robustness.py [--workers 4]   -> prints a table and writes results/robustness.json
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, ".")
from locomotion.vec_env import SubprocVec
from locomotion.env import N_PROPRIO
from locomotion.ppo import Teacher, Student, HIST

NOMINAL = dict(friction=(0.8, 0.8), added_mass=(0.0, 0.0), kp_scale=(1.0, 1.0), push_vel=0.0)
TESTS = [("nominal", {})]
TESTS += [(f"push {v} m/s every 2 s", dict(push_vel=v, push_every=100)) for v in (0.5, 1.0, 1.5, 2.0)]
TESTS += [(f"load +{m} kg", dict(added_mass=(m, m))) for m in (2, 4, 6)]
TESTS += [(f"friction {f}", dict(friction=(f, f))) for f in (0.5, 0.3, 0.15)]
TESTS += [(f"motors x{k}", dict(kp_scale=(k, k))) for k in (0.8, 0.6)]
CMD = 0.8


def run(policy, T, S, extra, workers, epw):
    cfg = dict(NOMINAL, flat=True, episode_steps=10 ** 6, cmd_resample_steps=10 ** 6,
               cmd_vx=(CMD, CMD), cmd_vy=(0.0, 0.0), cmd_yaw=(0.0, 0.0), **extra)
    v = SubprocVec(workers, epw, seed=11, cfg=cfg)
    obs = torch.from_numpy(v.obs)
    hist = obs[:, None, :N_PROPRIO].repeat(1, HIST, 1)
    fell = np.zeros(v.n, bool); vx = []; n_falls = 0
    with torch.no_grad():
        for t in range(500):
            a = T.act_mean(obs) if policy == "teacher" else S(hist)[0]
            o, _, dn, _, inf = v.step(a.numpy())
            n_falls += sum(bool(i["_fell"]) for i in inf)
            obs = torch.from_numpy(o)
            hist = torch.cat([hist[:, 1:], obs[:, None, :N_PROPRIO]], 1)
            if dn.any():
                fell |= dn  # any reset (fall or leaving the terrain): drop from speed stats
                hist[torch.from_numpy(dn)] = obs[dn][:, None, :N_PROPRIO]
            if t >= 50:  # skip the first second (standing up from spawn)
                vx.append(o[~fell, 45] / 2.0)
    v.close()
    vx = np.concatenate(vx) if vx else np.zeros(1)
    return min(n_falls / v.n, 1.0), float(vx.mean() / CMD)  # falls per robot in 10 s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--envs-per-worker", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(2)
    T = Teacher(); T.load_state_dict(torch.load("runs/teacher/teacher_final.pt", weights_only=False)["net"]); T.eval()
    S = Student(T); S.load_state_dict(torch.load("runs/student/student_final.pt", weights_only=False)["net"]); S.eval()
    res = []
    print(f"{'test':26s} {'teacher fell':>12s} {'speed':>6s} {'student fell':>13s} {'speed':>6s}", flush=True)
    for name, extra in TESTS:
        row = {"test": name}
        for p in ("teacher", "student"):
            row[f"{p}_fell"], row[f"{p}_speed"] = run(p, T, S, extra, a.workers, a.envs_per_worker)
        res.append(row)
        print(f"{name:26s} {row['teacher_fell']:11.0%} {row['teacher_speed']:6.2f} "
              f"{row['student_fell']:12.0%} {row['student_speed']:6.2f}", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/robustness.json", "w"), indent=1)


if __name__ == "__main__":
    main()
