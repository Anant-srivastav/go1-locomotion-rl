"""Render demo clips of a trained policy to JPEG frames: renders/<clip>/00000.jpg ...

usage: render_demo.py [clip ...]   (default: all clips)   --policy student|teacher
Frames are encoded to MP4 by scripts/encode_mp4.swift (macOS AVFoundation).
"""
import argparse, os, sys
import numpy as np, torch, mujoco
from PIL import Image
sys.path.insert(0, ".")
from locomotion.env import Go1Batch, N_PROPRIO
from locomotion.ppo import Teacher, Student, HIST
from locomotion.terrain import DEFAULT_COLS

# name: (terrain column or None for flat, level, command (vx, vy, yaw), extra cfg, seconds)
CLIPS = {
    "flat_forward":  (None, 0, (1.0, 0.0, 0.0), {}, 10),
    "flat_turn":     (None, 0, (0.5, 0.0, 0.8), {}, 10),
    "flat_sideways": (None, 0, (0.0, 0.5, 0.0), {}, 8),
    "smooth_slope":  ("smooth_slope", 5, (0.6, 0.0, 0.0), {}, 6),
    "rough_slope":   ("rough_slope", 5, (0.6, 0.0, 0.0), {}, 6),
    "stairs_up":     ("stairs_up", 4, (0.6, 0.0, 0.0), {}, 10),
    "stairs_down":   ("stairs_down", 4, (0.6, 0.0, 0.0), {}, 10),
    "obstacles":     ("obstacles", 5, (0.8, 0.0, 0.0), {"_dx": -3.4}, 8),
    "push_recovery": (None, 0, (0.6, 0.0, 0.0), {"push_vel": 1.0, "push_every": 100}, 10),
}
W, H, FPS_DIV = 1280, 720, 2  # control runs at 50 Hz; keep every 2nd frame -> 25 fps


def add_grid(scn, c, half=5.0, step=0.5):
    """thin grid lines on flat ground so forward motion is visible"""
    eye = np.eye(3).flatten()
    for k in np.arange(-half, half + 1e-6, step):
        for size, pos in (((half, 0.006, 0.0005), (np.round(c[0] / step) * step, np.round(c[1] / step) * step + k, 0.001)),
                          ((0.006, half, 0.0005), (np.round(c[0] / step) * step + k, np.round(c[1] / step) * step, 0.001))):
            if scn.ngeom >= scn.maxgeom:
                return
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array(size), np.array(pos), eye,
                                np.array([0.35, 0.38, 0.42, 1.0], np.float32))
            scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--policy", default="student")
    ap.add_argument("--out", default="renders")
    a = ap.parse_args()
    torch.set_num_threads(2)
    T = Teacher(); T.load_state_dict(torch.load("runs/teacher/teacher_final.pt", weights_only=False)["net"]); T.eval()
    S = Student(T); S.load_state_dict(torch.load("runs/student/student_final.pt", weights_only=False)["net"]); S.eval()

    for spec in a.clips or CLIPS:
        name, _, lv_override = spec.partition(":")  # e.g. stairs_up:2 renders at level 2
        col, lv, cmd, extra, secs = CLIPS[name]
        if lv_override:
            lv, name = int(lv_override), f"{name}_L{lv_override}"
        extra = dict(extra); dx = extra.pop("_dx", 0.0)  # start offset along x from the tile centre
        cfg = {"episode_steps": 10 ** 6, "cmd_resample_steps": 10 ** 6, "push_vel": 0.0, **extra}
        e = Go1Batch(1, seed=3, cfg=cfg, flat=col is None)
        e.col[0], e.level[0] = (DEFAULT_COLS.index(col) if col else 0), lv
        e._reset(0, update_curriculum=False)
        d = e.datas[0]
        d.qpos[3:7] = (1, 0, 0, 0)  # face +x
        if dx:
            cx, cy = e.terrain.tile_center(e.level[0], e.col[0])
            d.qpos[:3] = (cx + dx, cy, float(e.terrain.height_at(cx + dx, cy)) + 0.30)
        mujoco.mj_forward(e.m, d)
        e.cmd[0] = cmd
        e.obs[0] = e._observe(0, np.zeros(4, bool))

        e.m.vis.global_.offwidth, e.m.vis.global_.offheight = W, H
        r = mujoco.Renderer(e.m, H, W)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.elevation, cam.azimuth = 2.4, -28, 135
        cam.lookat[:] = d.xpos[e.trunk]
        e.m.vis.headlight.ambient[:] = 0.45
        e.m.vis.headlight.diffuse[:] = 0.65
        e.m.vis.headlight.specular[:] = 0.1
        e.m.geom_rgba[e.terrain_gid] = (0.72, 0.76, 0.80, 1)

        out = os.path.join(a.out, f"{a.policy}_{name}")
        os.makedirs(out, exist_ok=True)
        obs = torch.from_numpy(e.obs)
        hist = obs[:, None, :N_PROPRIO].repeat(1, HIST, 1)
        falls, frame, p0 = 0, 0, d.xpos[e.trunk].copy()
        with torch.no_grad():
            for t in range(secs * 50):
                act = T.act_mean(obs) if a.policy == "teacher" else S(hist)[0]
                e.cmd[0] = cmd
                o, _, dn, _, inf = e.step(act.numpy())
                if dn[0]:
                    falls += int(bool(inf and inf[0]["_fell"]))
                    e.cmd[0] = cmd
                obs = torch.from_numpy(o)
                hist = torch.cat([hist[:, 1:], obs[:, None, :N_PROPRIO]], 1)
                if dn[0]:
                    hist[:] = obs[:, None, :N_PROPRIO]
                if t % FPS_DIV == 0:
                    cam.lookat[:] = 0.85 * cam.lookat + 0.15 * d.xpos[e.trunk]  # smooth follow
                    r.update_scene(d, cam)
                    if col is None:
                        add_grid(r.scene, cam.lookat)
                    Image.fromarray(r.render()).save(os.path.join(out, f"{frame:05d}.jpg"), quality=90)
                    frame += 1
        r.close()
        p1 = d.xpos[e.trunk]
        print(f"{name}: {frame} frames, falls {falls}, moved {np.linalg.norm(p1[:2] - p0[:2]):.1f} m, "
              f"height change {p1[2] - p0[2]:+.2f} m", flush=True)


if __name__ == "__main__":
    main()
