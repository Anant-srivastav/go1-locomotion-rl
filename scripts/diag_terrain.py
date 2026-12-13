"""Diagnose falls on one terrain column type: run the current teacher on that terrain at given levels and
record why each robot's first episode ended. Usage: python scripts/diag_terrain.py <col_index> <level>..."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mujoco
import numpy as np
import torch

from locomotion.env import Go1Batch
from locomotion.ppo import Teacher
from locomotion.terrain import DEFAULT_COLS

col, levels = int(sys.argv[1]), [int(x) for x in sys.argv[2:]]
net = Teacher(); net.load_state_dict(torch.load("runs/teacher/latest.pt", weights_only=False)["net"])
cfg = dict(cmd_vx=(0.5, 1.0), cmd_vy=(0.0, 0.0), cmd_yaw=(0.0, 0.0), push_vel=0.0, cmd_resample_steps=10**9)
for lv in levels:
    env = Go1Batch(32, seed=lv, cfg=cfg)
    env.col[:] = col
    env.set_levels(np.full(32, lv)); env.t[:] = 0
    done_once = np.zeros(32, bool); causes = {}
    orig_reset = env._reset

    def rec_reset(i, update_curriculum=True, fell=False, _o=orig_reset):
        if update_curriculum and not done_once[i]:
            done_once[i] = True
            d = env.datas[i]
            if fell:
                R = d.xmat[env.trunk].reshape(3, 3)
                g = R.T @ np.array([0, 0, -1.0])
                hits = []
                for k in range(d.ncon):
                    c = d.contact[k]
                    for gid in (c.geom1, c.geom2):
                        if env.is_trunk[gid]:
                            local = R.T @ (c.pos - d.xpos[env.trunk])
                            hits.append(f"g{gid}")
                why = ("trunk-" + "/".join(sorted(set(hits)))) if hits else ("tilt" if g[2] > -0.5 else "other")
            else:
                why = "survived"
            causes[why] = causes.get(why, 0) + 1
        return _o(i, update_curriculum, fell)
    env._reset = rec_reset
    obs = torch.from_numpy(env.obs)
    for _ in range(1000):
        with torch.no_grad():
            o, *_ = env.step(net.act_mean(obs).numpy())
        obs = torch.from_numpy(o)
        if done_once.all():
            break
    print(f"{DEFAULT_COLS[col]} level {lv}: {dict(sorted(causes.items(), key=lambda x: -x[1]))}", flush=True)
