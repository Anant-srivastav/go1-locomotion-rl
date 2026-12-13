"""CPU-only speed test for Go1 locomotion RL. Never touches the GPU.

Measures:
  1. raw MuJoCo physics steps/s on one core
  2. realistic env control steps/s (10 physics substeps + obs + reward + MLP policy) on 1 core
  3. the same with 4 and 8 parallel worker processes (scaling)
  4. PPO update throughput (PyTorch on CPU, 8 threads)
Then estimates wall-clock time for typical training budgets.
"""
import json
import multiprocessing as mp
import os
import subprocess
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

SCENE = os.path.join(os.path.dirname(__file__), "..", "third_party/menagerie/unitree_go1/scene.xml")
DECIMATION = 10  # 500 Hz physics -> 50 Hz control
OBS_DIM = 48 + 187 + 20  # proprio + height scan + privileged (teacher-sized)
HIDDEN = (512, 256, 128)


class Go1Env:
    def __init__(self, seed):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.default = self.m.key_qpos[0][7:].copy()
        self.reset()

    def reset(self):
        self.mj.mj_resetDataKeyframe(self.m, self.d, 0)
        self.t = 0

    def step(self, action):
        self.d.ctrl[:] = self.default + 0.25 * action
        for _ in range(DECIMATION):
            self.mj.mj_step(self.m, self.d)
        self.t += 1
        q, v = self.d.qpos, self.d.qvel
        quat = q[3:7]
        # projected gravity + proprio + fake height scan/privileged of realistic size
        grav = np.array([2 * (quat[1] * quat[3] - quat[0] * quat[2]),
                         2 * (quat[2] * quat[3] + quat[0] * quat[1]),
                         1 - 2 * (quat[1] ** 2 + quat[2] ** 2)])
        obs = np.concatenate([v[:6], grav, q[7:] - self.default, v[6:], action, np.zeros(3),
                              np.full(187, q[2]), np.zeros(20)]).astype(np.float32)
        reward = v[0] - 0.01 * np.sum(np.square(self.d.actuator_force)) * 1e-3
        done = q[2] < 0.18 or self.t >= 1000
        if done:
            self.reset()
        return obs, reward, done


def mlp_weights(rng):
    dims = (OBS_DIM, *HIDDEN, 12)
    return [(rng.standard_normal((a, b)).astype(np.float32) * 0.05, np.zeros(b, np.float32))
            for a, b in zip(dims[:-1], dims[1:])]


def policy(ws, obs):
    x = obs
    for i, (w, b) in enumerate(ws):
        x = x @ w + b
        if i < len(ws) - 1:
            x = np.maximum(x, 0) + 0.01 * np.minimum(x, 0)
    return np.tanh(x)


def worker(seed, seconds, envs_per_worker, out):
    rng = np.random.default_rng(seed)
    envs = [Go1Env(seed * 100 + i) for i in range(envs_per_worker)]
    ws = mlp_weights(rng)
    obs = np.zeros((envs_per_worker, OBS_DIM), np.float32)
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        acts = policy(ws, obs) + 0.3 * rng.standard_normal((envs_per_worker, 12)).astype(np.float32)
        for i, e in enumerate(envs):
            obs[i], _, _ = e.step(np.clip(acts[i], -1, 1))
        n += envs_per_worker
    out.put(n / (time.perf_counter() - t0))


def cpu_snapshot():
    try:
        txt = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "2"], capture_output=True, text=True).stdout
        return [l for l in txt.splitlines() if l.startswith("CPU usage")][-1]
    except Exception as ex:  # noqa
        return f"n/a ({ex})"


def parallel(n_workers, seconds, envs_per_worker=16):
    q = mp.Queue()
    ps = [mp.Process(target=worker, args=(i + 1, seconds, envs_per_worker, q)) for i in range(n_workers)]
    for p in ps:
        p.start()
    time.sleep(min(20, seconds / 2))
    snap = cpu_snapshot()
    rates = [q.get() for _ in ps]
    for p in ps:
        p.join()
    return sum(rates), snap


def raw_physics(seconds=20):
    import mujoco
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.ctrl[:] = m.key_qpos[0][7:]
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(1000):
            mujoco.mj_step(m, d)
        n += 1000
    return n / (time.perf_counter() - t0)


def ppo_update(seconds=120, threads=8):
    import torch
    torch.set_num_threads(threads)
    dev = torch.device("cpu")  # explicitly CPU, never MPS
    def net(out):
        layers, a = [], OBS_DIM
        for h in HIDDEN:
            layers += [torch.nn.Linear(a, h), torch.nn.ELU()]
            a = h
        return torch.nn.Sequential(*layers, torch.nn.Linear(a, out)).to(dev)
    actor, critic = net(12), net(1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    batch, minibatch = 98304, 24576  # e.g. 4096 envs x 24 steps
    obs = torch.randn(batch, OBS_DIM)
    act = torch.randn(batch, 12)
    adv, ret, oldlp = torch.randn(batch), torch.randn(batch), torch.randn(batch)
    logstd = torch.zeros(12, requires_grad=True)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        idx = torch.randint(0, batch, (minibatch,))
        mu = actor(obs[idx])
        lp = (-0.5 * ((act[idx] - mu) / logstd.exp()) ** 2 - logstd).sum(-1)
        ratio = (lp - oldlp[idx]).exp()
        pl = -torch.min(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
        vl = (critic(obs[idx]).squeeze(-1) - ret[idx]).pow(2).mean()
        opt.zero_grad()
        (pl + vl).backward()
        opt.step()
        n += minibatch
    return n / (time.perf_counter() - t0)


def main():
    res = {"cpu_cores": os.cpu_count()}
    t_start = time.time()
    print("[1/5] raw physics, 1 core ...", flush=True)
    res["raw_physics_steps_per_s_1core"] = raw_physics()
    print(f"      {res['raw_physics_steps_per_s_1core']:,.0f} physics steps/s", flush=True)

    for nw, secs in [(1, 60), (4, 60), (8, 180)]:
        print(f"[{2 if nw == 1 else 3 if nw == 4 else 4}/5] env control steps, {nw} worker(s), {secs}s ...", flush=True)
        rate, snap = parallel(nw, secs)
        res[f"env_steps_per_s_{nw}w"] = rate
        res[f"cpu_during_{nw}w"] = snap
        print(f"      {rate:,.0f} control steps/s   | {snap}", flush=True)

    print("[5/5] PPO update on CPU, 8 threads, 120s ...", flush=True)
    res["ppo_update_samples_per_s"] = ppo_update()
    print(f"      {res['ppo_update_samples_per_s']:,.0f} samples/s per gradient pass", flush=True)

    # Estimate: collection on 8 workers + 5 PPO epochs over each sample, run sequentially
    coll = res["env_steps_per_s_8w"]
    upd = res["ppo_update_samples_per_s"] / 5
    eff = 1 / (1 / coll + 1 / upd)
    res["effective_train_steps_per_s"] = eff
    res["estimates_hours"] = {f"{b // 1_000_000}M steps": b / eff / 3600 for b in
                              (20_000_000, 50_000_000, 100_000_000, 200_000_000, 300_000_000)}
    res["test_seconds"] = time.time() - t_start
    print(json.dumps(res, indent=2), flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/speed_test.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
