"""Quick walking test of a teacher checkpoint: fixed forward commands, no pushes, deterministic policy.
Reports achieved forward speed vs command and fall rate. CPU only, single process.
Usage: python scripts/eval_teacher.py [ckpt] [--flat]"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from locomotion.env import Go1Batch
from locomotion.ppo import Teacher

torch.set_num_threads(1)
ckpt = next((a for a in sys.argv[1:] if not a.startswith("--")), "runs/teacher/latest.pt")
flat = "--flat" in sys.argv
net = Teacher()
net.load_state_dict(torch.load(ckpt, weights_only=False)["net"])
print(f"{ckpt}  terrain={'flat' if flat else 'level 0-2'}")

for vx, vy, yaw in [(0.5, 0, 0), (1.0, 0, 0), (0, 0.5, 0), (0, 0, 1.0)]:
    cfg = dict(cmd_vx=(vx, vx), cmd_vy=(vy, vy), cmd_yaw=(yaw, yaw), push_vel=0.0, cmd_resample_steps=10**9)
    env = Go1Batch(32, seed=1, cfg=cfg, flat=flat)
    env.t[:] = 0
    obs = torch.from_numpy(env.obs)
    vel, falls = [], 0
    for _ in range(300):  # 6 s
        with torch.no_grad():
            a = net.act_mean(obs).numpy()
        o, r, done, tout, infos = env.step(a)
        falls += sum(i["_fell"] for i in infos)
        for d in env.datas:
            R = d.xmat[env.trunk].reshape(3, 3)
            vb = R.T @ d.qvel[:3]
            vel.append([vb[0], vb[1], d.qvel[5]])
        obs = torch.from_numpy(o)
    v = np.mean(vel[32 * 50:], 0)  # skip first second
    print(f"cmd vx={vx:.1f} vy={vy:.1f} yaw={yaw:.1f} -> got vx={v[0]:.2f} vy={v[1]:.2f} yaw={v[2]:.2f}  "
          f"falls={falls}/32 robots in 6 s")
