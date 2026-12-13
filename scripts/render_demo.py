"""Render a demo GIF of the teacher walking on several terrains (tracking camera). CPU, single process.
Usage: MUJOCO_GL=cgl python scripts/render_demo.py [ckpt] [out.gif]"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from locomotion.env import Go1Batch
from locomotion.ppo import Teacher
from locomotion.terrain import DEFAULT_COLS

torch.set_num_threads(1)
ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/teacher/teacher_final.pt"
out = sys.argv[2] if len(sys.argv) > 2 else "results/demo.gif"
net = Teacher()
net.load_state_dict(torch.load(ckpt, weights_only=False)["net"])

W, H, SECONDS, EVERY = 400, 260, 5, 2           # 50 Hz control, keep every 2nd frame -> 25 fps
CLIPS = [("stairs_up", 5), ("stairs_down", 5), ("obstacles", 4)]
cfg = dict(cmd_vx=(0.7, 0.7), cmd_vy=(0, 0), cmd_yaw=(0, 0), push_vel=0.0, cmd_resample_steps=10**9)

frames = []
for name, level in CLIPS:
    env = Go1Batch(1, seed=3, cfg=cfg)
    env.col[:] = DEFAULT_COLS.index(name)
    env.set_levels([level]); env.t[:] = 0
    m = env.m  # render-only look: light terrain, brighter headlight (physics untouched)
    m.geom_rgba[env.terrain_gid] = (0.72, 0.66, 0.55, 1)
    m.vis.headlight.ambient[:] = 0.45; m.vis.headlight.diffuse[:] = 0.7
    r = mujoco.Renderer(m, H, W)
    start, resets = env.datas[0].qpos[:2].copy(), 0
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.trunk
    cam.distance, cam.elevation = 2.2, -32
    yaw0 = None
    obs = torch.from_numpy(env.obs)
    for k in range(SECONDS * 50):
        with torch.no_grad():
            o, *_ = env.step(net.act_mean(obs).numpy())
        obs = torch.from_numpy(o)
        resets += int(env.t[0] == 0)
        if k % EVERY:
            continue
        d = env.datas[0]
        q = d.qpos[3:7]
        yaw = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        yaw0 = yaw if yaw0 is None else yaw0 + 0.1 * (yaw - yaw0)  # smoothed side view
        cam.azimuth = yaw0 + 120
        r.update_scene(d, cam)
        img = Image.fromarray(r.render())
        dr = ImageDraw.Draw(img)
        dr.rectangle((0, 0, W, 20), fill=(20, 20, 20))
        dr.text((8, 5), f"{name.replace('_', ' ')}  level {level}  |  cmd 0.7 m/s",
                                 fill=(255, 255, 255))
        frames.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    r.close()
    dist = np.linalg.norm(env.datas[0].qpos[:2] - start)
    print(f"{name}: {len(frames)} frames, walked {dist:.2f} m in {SECONDS}s, resets {resets}", flush=True)

os.makedirs(os.path.dirname(out), exist_ok=True)
frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0, optimize=True)
print(out, os.path.getsize(out) // 1024, "KB")
