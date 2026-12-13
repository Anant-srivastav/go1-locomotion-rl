"""Distil the privileged teacher into a proprioception-only student (DAgger). CPU only. Resumable; exits with
code 75 when the guard asks it to yield, like train_teacher.py.

Each iteration: roll out (the student acts, except with probability beta the teacher acts - beta decays to 0),
label every visited state with the teacher's latent z and action, then regress the student onto them from a
replay buffer. Loss = |a_student - a_teacher|^2 + |z_student - z_teacher|^2."""
import argparse
import json
import os
import signal
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from locomotion.env import N_PROPRIO
from locomotion.guard import Guard
from locomotion.ppo import HIST, Student, Teacher
from locomotion.vec_env import SubprocVec

YIELD = 75


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="runs/teacher/latest.pt")
    ap.add_argument("--run", default="runs/student")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs-per-worker", type=int, default=48)
    ap.add_argument("--steps-per-env", type=int, default=24)
    ap.add_argument("--total-steps", type=float, default=60e6)
    ap.add_argument("--beta-steps", type=float, default=5e6, help="teacher-mixing prob decays 1->0 over this")
    ap.add_argument("--buffer", type=int, default=100_000)
    ap.add_argument("--grad-steps", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-iters", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--no-guard", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    os.makedirs(a.run, exist_ok=True)
    ckpt = os.path.join(a.run, "latest.pt")
    logf = open(os.path.join(a.run, "log.jsonl"), "a")

    teacher = Teacher()
    tck = torch.load(a.teacher, weights_only=False)
    teacher.load_state_dict(tck["net"])
    saved_levels = tck.get("levels")  # first run: start on the teacher's terrain levels
    teacher.eval()
    student = Student(teacher)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    it, steps = 0, 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, weights_only=False)
        student.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); it, steps = s["it"], s["steps"]
        if s.get("levels") is not None: saved_levels = s["levels"]
        print(f"resumed it={it} steps={steps:,}", flush=True)

    def save(path):
        torch.save(dict(net=student.state_dict(), opt=opt.state_dict(), it=it, steps=steps,
                        teacher=a.teacher, levels=venv.levels()), path + ".tmp")
        os.replace(path + ".tmp", path)

    guard = None if a.no_guard else Guard(os.environ.get("GUARD_MODE", "normal"))
    if guard and guard.problems():
        print("guard: not starting:", guard.problems(), flush=True)
        sys.exit(YIELD)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    venv = SubprocVec(a.workers, a.envs_per_worker, seed=12345 + it, cfg=json.loads(a.cfg))
    N, T = venv.n, a.steps_per_env
    obs = torch.from_numpy(venv.obs)
    if saved_levels is not None and len(saved_levels):
        obs = torch.from_numpy(venv.set_levels(np.random.default_rng(it).choice(np.asarray(saved_levels), venv.n)))
        print(f"restored curriculum: mean level {venv.levels().mean():.2f}", flush=True)
    hist = obs[:, None, :N_PROPRIO].repeat(1, HIST, 1)  # pad a fresh episode with its first frame
    buf_h = torch.zeros(a.buffer, HIST, N_PROPRIO, dtype=torch.float16); buf_a = torch.zeros(a.buffer, 12)
    buf_z = torch.zeros(a.buffer, 32); n_buf, ptr = 0, 0
    last_guard, session_iters, exit_code = time.time(), 0, 0
    print(f"student envs={N} workers={a.workers} guard={guard.mode if guard else None}", flush=True)
    try:
        while steps < a.total_steps:
            t0 = time.time()
            beta = max(0.0, 1.0 - steps / a.beta_steps)
            infos, spd_num, spd_den = [], 0.0, 0.0
            with torch.no_grad():
                for t in range(T):
                    a_t = teacher.act_mean(obs)
                    z_t = teacher.latent(obs)
                    a_s, _ = student(hist)
                    use_t = (torch.rand(N, 1) < beta).float()
                    act = use_t * a_t + (1 - use_t) * a_s
                    idx = (torch.arange(N) + ptr) % a.buffer
                    buf_h[idx], buf_a[idx], buf_z[idx] = hist.half(), a_t, z_t
                    ptr = (ptr + N) % a.buffer; n_buf = min(n_buf + N, a.buffer)
                    cmd, vel = obs[:, 6:8] / 2.0, obs[:, 45:47] / 2.0
                    mov = cmd.norm(dim=-1) > 0.2
                    spd_num += (cmd * vel).sum(-1)[mov].sum().item(); spd_den += (cmd.norm(dim=-1)[mov] ** 2).sum().item()
                    o, r, dn, to, inf = venv.step(act.numpy())
                    obs = torch.from_numpy(o)
                    hist = torch.cat([hist[:, 1:], obs[:, None, :N_PROPRIO]], 1)
                    d = torch.from_numpy(dn)
                    if d.any():
                        hist[d] = obs[d, None, :N_PROPRIO].repeat(1, HIST, 1)
                    infos += inf
            t_coll = time.time() - t0
            la = lz = 0.0
            for _ in range(a.grad_steps):
                j = torch.randint(0, n_buf, (min(a.batch, n_buf),))
                pa, pz = student(buf_h[j].float())
                loss_a = ((pa - buf_a[j]) ** 2).mean(); loss_z = ((pz - buf_z[j]) ** 2).mean()
                opt.zero_grad(); (loss_a + loss_z).backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
                la += loss_a.item() / a.grad_steps; lz += loss_z.item() / a.grad_steps
            it += 1; session_iters += 1; steps += N * T
            rec = dict(it=it, steps=steps, fps=N * T / (time.time() - t0), coll_s=t_coll, beta=beta,
                       loss_act=la, loss_z=lz, speed_ratio=spd_num / max(spd_den, 1e-6), time=time.time())
            if infos:
                rec["episodes"] = len(infos)
                rec["ep_len"] = float(np.mean([i["_len"] for i in infos]))
                rec["fell_frac"] = float(np.mean([i["_fell"] for i in infos]))
            if it % 10 == 0:
                rec["level_mean"] = float(venv.levels().mean())
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            if it % 10 == 0 or session_iters <= 3:
                print(f"it {it:5d} steps {steps/1e6:6.1f}M beta {beta:.2f} loss_a {la:.4f} loss_z {lz:.4f} "
                      f"speed {rec['speed_ratio']:.2f} fell {rec.get('fell_frac', float('nan')):.2f} "
                      f"lvl {rec.get('level_mean', float('nan')):.2f}", flush=True)
            if it % 25 == 0:
                save(ckpt)
            if it % 250 == 0:
                save(os.path.join(a.run, f"it{it:06d}.pt"))
            if stop["flag"]:
                exit_code = YIELD; break
            if guard and time.time() - last_guard > guard.check_every():
                last_guard = time.time()
                why = guard.must_stop()
                if why:
                    print("guard: yielding ->", "; ".join(why), flush=True)
                    exit_code = YIELD; break
            if a.max_iters and session_iters >= a.max_iters:
                break
    finally:
        save(ckpt)
        venv.close()
        logf.close()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
