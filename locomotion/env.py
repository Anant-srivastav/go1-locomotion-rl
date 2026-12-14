"""Go1 quadruped locomotion environment (CPU, MuJoCo).

A `Go1Batch` simulates many robots inside one process. They share a single MjModel (memory-cheap);
per-robot domain-randomization parameters are written into the model right before that robot is stepped.

Observation (per robot) = [proprio 45 | privileged 11 | height scan 187] = 243 floats.
  proprio    : what a real robot's own sensors give (IMU + joint encoders + last action + command)
  privileged : true velocity, friction, payload, motor strength, foot contacts, body height (teacher only)
  height scan: terrain heights on a 17x11 grid around the robot (teacher only)
"""
import os

import mujoco
import numpy as np

from .terrain import Terrain

GO1_DIR = os.path.join(os.path.dirname(__file__), "..", "third_party", "menagerie", "unitree_go1")
N_PROPRIO, N_PRIV, N_SCAN = 45, 11, 187
OBS_DIM = N_PROPRIO + N_PRIV + N_SCAN
N_ACT = 12

DEFAULT_CFG = dict(
    decimation=10,            # 500 Hz physics, 50 Hz control
    kp=35.0,                  # PD stiffness (Menagerie default 100 is too stiff for RL exploration)
    action_scale=0.25,
    episode_steps=1000,       # 20 s
    cmd_resample_steps=500,
    cmd_vx=(-1.0, 1.0), cmd_vy=(-0.6, 0.6), cmd_yaw=(-1.0, 1.0),
    push_every=400, push_vel=0.5,
    friction=(0.3, 1.25), added_mass=(-1.0, 2.0), kp_scale=(0.8, 1.2),
    noise=1.0,
    init_max_level=2,
    only_positive_rewards=True,
    air_time_positive_only=True,  # punishing short steps taught the robot to stand still (run 2)
    rewards=dict(
        tracking_lin_vel=1.0, tracking_ang_vel=0.5, lin_vel_z=-2.0, ang_vel_xy=-0.05,
        orientation=-0.2, torques=-2e-4, dof_acc=-2.5e-7, action_rate=-0.01,
        feet_air_time=1.0, collision=-1.0, dof_pos_limits=-10.0,
    ),
)

# height-scan grid (robot-yaw frame)
_SX, _SY = np.meshgrid(np.linspace(-0.8, 0.8, 17), np.linspace(-0.5, 0.5, 11))
SCAN_OFFSETS = np.stack([_SX.ravel(), _SY.ravel()], 1)  # (187, 2)


def build_model(terrain: Terrain):
    asset, geom = terrain.hfield_xml()
    xml = f"""<mujoco model="go1 terrain">
  <include file="go1.xml"/>
  <asset>{asset}</asset>
  <worldbody>{geom}</worldbody>
</mujoco>"""
    path = os.path.join(GO1_DIR, f"_scene_terrain_{os.getpid()}.xml")
    with open(path, "w") as f:
        f.write(xml)
    try:
        m = mujoco.MjModel.from_xml_path(path)
    finally:
        os.remove(path)
    m.hfield_data[:] = terrain.normalized()
    return m


class Go1Batch:
    def __init__(self, n_envs, seed=0, cfg=None, terrain_seed=0, flat=False):
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.n = n_envs
        self.rng = np.random.default_rng(seed)
        self.terrain = Terrain(seed=terrain_seed, flat=flat)
        self.m = build_model(self.terrain)
        m = self.m
        self.datas = [mujoco.MjData(m) for _ in range(n_envs)]
        self.dt = m.opt.timestep * self.cfg["decimation"]

        # ids
        self.trunk = m.body("trunk").id
        self.terrain_gid = m.geom("terrain").id
        self.foot_gids = np.array([m.geom(n).id for n in ("FR", "FL", "RR", "RL")])
        body_of = m.geom_bodyid
        names = [m.body(i).name for i in range(m.nbody)]
        trunk_all = [g for g in range(m.ngeom) if body_of[g] == self.trunk and m.geom_contype[g]]
        # the small head/face sensor geoms stick out in front (x > 0.2): touching a step with them is a
        # penalised collision, not a fall (they caused most stair "falls" at 78M steps)
        self.head_gids = np.array([g for g in trunk_all if m.geom_pos[g][0] > 0.2])
        self.trunk_gids = np.array([g for g in trunk_all if m.geom_pos[g][0] <= 0.2])
        leg_bodies = {i for i, nm in enumerate(names) if nm.endswith(("_thigh", "_calf"))}
        self.leg_gids = np.array([g for g in range(m.ngeom) if body_of[g] in leg_bodies
                                  and m.geom_contype[g] and g not in set(self.foot_gids)])
        self.is_trunk = np.zeros(m.ngeom, bool); self.is_trunk[self.trunk_gids] = True
        self.is_leg = np.zeros(m.ngeom, bool); self.is_leg[self.leg_gids] = True
        self.is_head = np.zeros(m.ngeom, bool); self.is_head[self.head_gids] = True
        self.foot_index = -np.ones(m.ngeom, int); self.foot_index[self.foot_gids] = np.arange(4)

        self.default_q = m.key_qpos[0][7:].copy()
        self.base_mass = float(m.body_mass[self.trunk])
        self.kp0 = float(self.cfg["kp"])
        jr = m.jnt_range[1:13]
        mid, half = jr.mean(1), (jr[:, 1] - jr[:, 0]) / 2
        self.soft_lo, self.soft_hi = mid - 0.9 * half, mid + 0.9 * half

        n = n_envs
        self.cmd = np.zeros((n, 3), np.float32)
        self.last_action = np.zeros((n, N_ACT), np.float32)
        self.air_time = np.zeros((n, 4))
        self.last_contact = np.zeros((n, 4), bool)
        self.t = np.zeros(n, int)
        self.params = np.zeros((n, 3))  # friction, added mass, kp scale
        self.level = self.rng.integers(0, self.cfg["init_max_level"] + 1, n)
        self.col = self.rng.integers(0, len(self.terrain.cols), n)
        self.origin = np.zeros((n, 2))
        self.path = np.zeros(n)       # distance actually walked this episode
        self.exp_path = np.zeros(n)   # distance the commands asked for
        self.ep_sums = [dict() for _ in range(n)]
        self.obs = np.zeros((n, OBS_DIM), np.float32)
        for i in range(n):
            self._reset(i, update_curriculum=False)
            self.obs[i] = self._observe(i, np.zeros(4, bool))
        # stagger episode clocks so robots don't all time out on the same step
        self.t[:] = self.rng.integers(0, self.cfg["episode_steps"], n)

    # ---------------- randomization helpers ----------------
    def _apply_params(self, i):
        f, dm, kps = self.params[i]
        m = self.m
        m.geom_friction[self.foot_gids, 0] = f
        m.geom_friction[self.terrain_gid, 0] = f
        m.body_mass[self.trunk] = self.base_mass + dm
        m.actuator_gainprm[:, 0] = self.kp0 * kps
        m.actuator_biasprm[:, 1] = -self.kp0 * kps

    def _sample_cmd(self, i):
        c, r = self.cfg, self.rng
        cmd = np.array([r.uniform(*c["cmd_vx"]), r.uniform(*c["cmd_vy"]), r.uniform(*c["cmd_yaw"])])
        if np.linalg.norm(cmd[:2]) < 0.2:
            cmd[:2] = 0
        self.cmd[i] = cmd

    def set_levels(self, levels):
        """Put each robot on the given curriculum level (used to restore the curriculum after a restart)."""
        t = self.t.copy()
        for i, lv in enumerate(levels):
            self.level[i] = int(lv)
            self._reset(i, update_curriculum=False)
            self.obs[i] = self._observe(i, np.zeros(4, bool))
        self.t[:] = t  # keep the staggered episode clocks

    def _reset(self, i, update_curriculum=True, fell=False):
        c, r, T = self.cfg, self.rng, self.terrain
        d = self.datas[i]
        if update_curriculum:
            # Judge by path length vs commanded path, not straight-line distance: with turning / sideways /
            # slow commands a perfect robot never gets tile/2 from its start (the curriculum stalled at ~1).
            walked, asked = self.path[i], self.exp_path[i]
            # thresholds: best flat-ground tracking is ~80% (forward) / 66% (sideways), so 0.8 almost never
            # promoted on terrain (level stuck ~4 at 60-74M steps)
            if not fell and asked > 3.0 and walked > 0.65 * asked:
                self.level[i] += 1
            elif walked < 0.4 * asked or (fell and self.cfg.get("demote_on_fall", False)):
                self.level[i] = max(self.level[i] - 1, 0)
            if self.level[i] >= T.n_levels:
                self.level[i] = r.integers(0, T.n_levels)
            self.col[i] = r.integers(0, len(T.cols))
        cx, cy = T.tile_center(self.level[i], self.col[i])
        x, y = cx + r.uniform(-0.8, 0.8), cy + r.uniform(-0.8, 0.8)
        self.origin[i] = (x, y)
        self.params[i] = (r.uniform(*c["friction"]), r.uniform(*c["added_mass"]), r.uniform(*c["kp_scale"]))

        mujoco.mj_resetData(self.m, d)
        yaw = r.uniform(-np.pi, np.pi)
        d.qpos[:3] = (x, y, float(T.height_at(x, y)) + 0.30)
        d.qpos[3:7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        d.qpos[7:] = self.default_q + r.uniform(-0.1, 0.1, 12)
        d.qvel[:6] = r.uniform(-0.2, 0.2, 6)
        d.ctrl[:] = d.qpos[7:]
        self._apply_params(i)
        mujoco.mj_forward(self.m, d)

        self.t[i] = 0
        self.path[i] = self.exp_path[i] = 0.0
        self.last_action[i] = 0
        self.air_time[i] = 0
        self.last_contact[i] = False
        self._sample_cmd(i)
        self.ep_sums[i] = {}

    # ---------------- observation ----------------
    def _contacts(self, d):
        """foot contact flags, trunk-touch flag, number of leg (non-foot) touches."""
        feet = np.zeros(4, bool)
        if d.ncon == 0:
            return feet, False, 0
        g = d.contact.geom[:d.ncon]
        other = np.where(g[:, 0] == self.terrain_gid, g[:, 1], np.where(g[:, 1] == self.terrain_gid, g[:, 0], -1))
        other = other[other >= 0]
        fi = self.foot_index[other]
        feet[fi[fi >= 0]] = True
        leg_bodies = np.unique(self.m.geom_bodyid[other[self.is_leg[other]]])  # count each body once
        head = int(self.is_head[other].any())
        return feet, bool(self.is_trunk[other].any()), len(leg_bodies) + head

    def _observe(self, i, feet):
        d, c, r = self.datas[i], self.cfg, self.rng
        R = d.xmat[self.trunk].reshape(3, 3)
        v_body = R.T @ d.qvel[:3]
        w_body = d.qvel[3:6]
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        q, qd = d.qpos[7:] - self.default_q, d.qvel[6:]
        nz = c["noise"]
        prop = np.concatenate([
            (w_body + nz * r.uniform(-0.2, 0.2, 3)) * 0.25,
            grav + nz * r.uniform(-0.05, 0.05, 3),
            self.cmd[i] * np.array([2.0, 2.0, 0.25]),
            q + nz * r.uniform(-0.01, 0.01, 12),
            (qd + nz * r.uniform(-1.5, 1.5, 12)) * 0.05,
            self.last_action[i],
        ])
        T = self.terrain
        base_h = d.qpos[2] - float(T.height_at(d.qpos[0], d.qpos[1]))
        priv = np.concatenate([v_body * 2.0, self.params[i, :1], self.params[i, 1:2] * 0.5,
                               self.params[i, 2:3] - 1.0, feet.astype(float), [base_h - 0.3]])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        cy, sy = np.cos(yaw), np.sin(yaw)
        px = d.qpos[0] + cy * SCAN_OFFSETS[:, 0] - sy * SCAN_OFFSETS[:, 1]
        py = d.qpos[1] + sy * SCAN_OFFSETS[:, 0] + cy * SCAN_OFFSETS[:, 1]
        scan = np.clip(d.qpos[2] - 0.3 - T.height_at(px, py) + nz * r.uniform(-0.05, 0.05, N_SCAN), -1, 1) * 5
        return np.concatenate([prop, priv, scan]).astype(np.float32)

    # ---------------- step ----------------
    def step(self, actions):
        c = self.cfg
        W = c["rewards"]
        actions = np.clip(actions, -4.0, 4.0)
        rew = np.zeros(self.n, np.float32)
        done = np.zeros(self.n, bool)
        timeout = np.zeros(self.n, bool)
        infos = []
        T = self.terrain
        for i in range(self.n):
            d = self.datas[i]
            a = actions[i]
            self._apply_params(i)
            d.ctrl[:] = self.default_q + c["action_scale"] * a
            for _ in range(c["decimation"]):
                mujoco.mj_step(self.m, d)
            self.t[i] += 1

            # periodic command resample + pushes
            if self.t[i] % c["cmd_resample_steps"] == 0:
                self._sample_cmd(i)
            if c["push_vel"] > 0 and self.t[i] % c["push_every"] == 0:
                d.qvel[:2] += self.rng.uniform(-c["push_vel"], c["push_vel"], 2)

            feet, trunk_hit, leg_hits = self._contacts(d)
            R = d.xmat[self.trunk].reshape(3, 3)
            v = R.T @ d.qvel[:3]
            w = d.qvel[3:6]
            g = R.T @ np.array([0.0, 0.0, -1.0])
            q, qd = d.qpos[7:], d.qvel[6:]
            cmd = self.cmd[i]
            cn = np.linalg.norm(cmd[:2])
            if cn > 0:  # only progress in the commanded direction counts
                self.path[i] += max(float(v[:2] @ cmd[:2]) / cn, 0.0) * self.dt
            self.exp_path[i] += cn * self.dt

            contact_filt = feet | self.last_contact[i]
            first = (self.air_time[i] > 0) & contact_filt
            self.air_time[i] += self.dt
            air_gain = self.air_time[i] - 0.5
            if c.get("air_time_positive_only"):  # don't punish short steps (it teaches the robot to stand still)
                air_gain = np.maximum(air_gain, 0.0)
            air = np.sum(air_gain * first) * (np.linalg.norm(cmd[:2]) > 0.1)
            self.air_time[i] *= ~contact_filt
            self.last_contact[i] = feet

            terms = dict(
                tracking_lin_vel=np.exp(-np.sum((cmd[:2] - v[:2]) ** 2) / 0.25),
                tracking_ang_vel=np.exp(-(cmd[2] - w[2]) ** 2 / 0.25),
                lin_vel_z=v[2] ** 2,
                ang_vel_xy=np.sum(w[:2] ** 2),
                orientation=np.sum(g[:2] ** 2),
                torques=np.sum(d.actuator_force ** 2),
                dof_acc=np.sum(d.qacc[6:] ** 2),
                action_rate=np.sum((a - self.last_action[i]) ** 2),
                feet_air_time=air,
                collision=float(leg_hits),
                dof_pos_limits=np.sum(np.maximum(self.soft_lo - q, 0) + np.maximum(q - self.soft_hi, 0)),
            )
            r = sum(W[k] * val for k, val in terms.items()) * self.dt
            if c["only_positive_rewards"]:
                r = max(r, 0.0)
            rew[i] = r
            es = self.ep_sums[i]
            for k, val in terms.items():
                es[k] = es.get(k, 0.0) + W[k] * val * self.dt
            es["_return"] = es.get("_return", 0.0) + r

            self.last_action[i] = a
            fell = trunk_hit or g[2] > -0.5 or not np.isfinite(d.qpos).all()
            if fell and c.get("fall_penalty"):  # applied after positive-clipping so falling always costs
                rew[i] -= c["fall_penalty"]
                es["_return"] -= c["fall_penalty"]
            out = abs(d.qpos[0]) > T.half_x - 1 or abs(d.qpos[1]) > T.half_y - 1
            tout = self.t[i] >= c["episode_steps"] or out
            if fell or tout:
                done[i] = True
                timeout[i] = tout and not fell
                infos.append(dict(es, _len=int(self.t[i]), _level=int(self.level[i]), _fell=bool(fell),
                                  _col=int(self.col[i]), _prog=float(self.path[i] / max(self.exp_path[i], 1e-6))))
                self._reset(i, fell=bool(fell))
                feet = np.zeros(4, bool)
            self.obs[i] = self._observe(i, feet)
        return self.obs.copy(), rew, done, timeout, infos
