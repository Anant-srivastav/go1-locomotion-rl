# Go1 Quadruped Locomotion: Teacher→Student RL on a Laptop CPU

PPO locomotion for the **Unitree Go1** quadruped in MuJoCo, trained entirely on a laptop CPU (Apple M4 Pro, 14 cores, no GPU)
with a privileged **teacher → blind student** distillation pipeline, a rough-terrain curriculum and domain randomization.

![Go1 teacher policy climbing stairs up, stairs down and crossing obstacles](results/demo.gif)

*Teacher policy at a commanded 0.7 m/s: stairs up (level 5), stairs down (level 5), obstacles (level 4), with no falls.*

- **Technical report (draft):** [`report/main.tex`](report/main.tex), covering what failed, what fixed it, and why
- **Weights and model card:** [huggingface.co/ANANT786/go1-locomotion-teacher-student](https://huggingface.co/ANANT786/go1-locomotion-teacher-student)

## Method

**Teacher (privileged).** The actor sees proprioception (45) plus a 32-d latent `z` from an encoder over privileged state
(true velocity, friction, payload, motor strength, foot contacts, body height: 11) and a 17×11 terrain height scan (187).
The critic sees the full 243-d observation. It is trained with PPO and an adaptive-KL learning rate.

**Student (deployable).** It sees only the last 50 frames of proprioception. A 1-D conv encoder predicts the teacher's `z`.
The actor is initialized from the teacher and trained with DAgger (teacher-mixing β decays to 0 over 5M steps).

**Environment.** 500 Hz physics and 50 Hz control, PD joints (kp = 35), random pushes, and domain randomization (friction, payload,
motor strength). A heightfield terrain curriculum covers smooth and rough slopes, stairs up and down, and obstacles, over 10 difficulty levels.
Many robots share one `MjModel` per worker process, which gives about 6.5k env steps/s end-to-end on 8 workers.

## Results (teacher: flat terrain, deterministic, 32 robots × 6 s)

| Command | Achieved | Falls |
|---|---|---|
| forward 0.5 m/s | 0.49 m/s | 0 |
| forward 1.0 m/s | 0.96 m/s | 0 |
| sideways 0.5 m/s | 0.29 m/s | 0 |
| yaw 1.0 rad/s | 0.99 rad/s | 0 |

The curriculum plateaued at terrain level ~6 of 10 after ~75M steps (100.5M total). Student results will be added when training finishes.

## What didn't work (ablations)

| Exp | Change | Outcome |
|---|---|---|
| run 1 | entropy 0.01, low init std | collapsed at 16M (negative reward clipped to 0, std blew up) |
| run 2 | conservative exploration | learned to **stand still** |
| B | positive-only reward clip off | learned to fall immediately |
| D | PD kp 20 | no improvement |
| E | fall penalty 2 | stands still |
| **C** | init std 1.0, ent 0.01, positive-only air-time reward, forward-only commands first | **walks: 89% speed tracking, 7% falls at 3M steps** |

Two other fixes mattered. The first counts head-sensor geoms brushing stair edges as a collision penalty instead of a fall, which raised stairs-down survival
from 6/32 to 27/32. The second persists curriculum levels across trainer restarts.

## Repository layout

```
locomotion/      env.py (Go1 env, rewards, termination), terrain.py (heightfield curriculum),
                 ppo.py (actor-critic, PPO), vec_env.py (subprocess vector env), guard.py (resource guard)
scripts/         train_teacher.py, train_student.py, eval_teacher.py, compare_student.py,
                 render_demo.py, speed_test.py, supervisor.py, upload_to_hf.py, ...
report/          technical report (LaTeX) + figures
results/         demo GIF, speed test
hf/              Hugging Face model card
```

## Setup

Python ≥ 3.12. Dependencies are in `pyproject.toml` (`mujoco`, `numpy`, `torch`), locked with `uv`.

```bash
git clone https://github.com/Anant-srivastav/go1-locomotion-rl.git && cd go1-locomotion-rl
uv sync                                    # or: python -m venv .venv && pip install mujoco numpy torch
mkdir -p third_party
git clone https://github.com/google-deepmind/mujoco_menagerie.git third_party/menagerie
```

## Usage

```bash
# train the teacher (CPU; resumable; checkpoints go to runs/teacher/)
uv run python scripts/train_teacher.py --workers 8

# distil into the blind student
uv run python scripts/train_student.py --teacher runs/teacher/latest.pt

# evaluate / compare / render
uv run python scripts/eval_teacher.py runs/teacher/latest.pt --flat
uv run python scripts/compare_student.py
MUJOCO_GL=cgl uv run python scripts/render_demo.py runs/teacher/latest.pt results/demo.gif
```

`scripts/supervisor.py` runs training at low priority and pauses it when the machine is busy (see `locomotion/guard.py`; copy `guard.example.json` to `guard.json` to set its limits).

## Limitations

This is simulation only and has not been tested on a real robot. Sideways tracking is weaker than forward and yaw tracking. The blind student falls more than
the teacher on the hardest stairs because it cannot see them.

## License

MIT. The Go1 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under its own license and is not included here.
