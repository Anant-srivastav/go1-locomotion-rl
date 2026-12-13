"""Run many Go1Batch simulators in parallel worker processes (CPU only)."""
import multiprocessing as mp
import os

import numpy as np


def _worker(conn, n_envs, seed, cfg):
    os.environ["OMP_NUM_THREADS"] = "1"
    from .env import Go1Batch
    cfg = dict(cfg or {})
    env = Go1Batch(n_envs, seed=seed, cfg=cfg, flat=cfg.pop("flat", False))
    conn.send(env.obs.copy())
    while True:
        cmd, arg = conn.recv()
        if cmd == "step":
            conn.send(env.step(arg))
        elif cmd == "levels":
            conn.send(env.level.copy())
        elif cmd == "cols":
            conn.send(env.col.copy())
        elif cmd == "set_levels":
            env.set_levels(arg)
            conn.send(env.obs.copy())
        elif cmd == "close":
            conn.close()
            return


class SubprocVec:
    def __init__(self, n_workers, envs_per_worker, seed=0, cfg=None):
        ctx = mp.get_context("spawn")
        self.k = envs_per_worker
        self.conns, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, envs_per_worker, seed * 1000 + w, cfg), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.obs = np.concatenate([c.recv() for c in self.conns])
        self.n = len(self.obs)

    def step(self, actions):
        for w, c in enumerate(self.conns):
            c.send(("step", actions[w * self.k:(w + 1) * self.k]))
        outs = [c.recv() for c in self.conns]
        obs = np.concatenate([o[0] for o in outs])
        rew = np.concatenate([o[1] for o in outs])
        done = np.concatenate([o[2] for o in outs])
        tout = np.concatenate([o[3] for o in outs])
        infos = [i for o in outs for i in o[4]]
        return obs, rew, done, tout, infos

    def levels(self):
        for c in self.conns:
            c.send(("levels", None))
        return np.concatenate([c.recv() for c in self.conns])

    def cols(self):
        for c in self.conns:
            c.send(("cols", None))
        return np.concatenate([c.recv() for c in self.conns])

    def set_levels(self, levels):
        """Restore curriculum levels (e.g. after a restart); returns the new observations."""
        for w, c in enumerate(self.conns):
            c.send(("set_levels", levels[w * self.k:(w + 1) * self.k]))
        self.obs = np.concatenate([c.recv() for c in self.conns])
        return self.obs

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
