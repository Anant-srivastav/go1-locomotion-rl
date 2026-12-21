---
license: mit
library_name: pytorch
tags:
  - reinforcement-learning
  - robotics
  - legged-locomotion
  - mujoco
  - ppo
  - unitree-go1
pipeline_tag: reinforcement-learning
model-index:
  - name: go1-locomotion-teacher-student
    results:
      - task:
          type: reinforcement-learning
          name: Go1 velocity tracking under disturbances, Blind student (proprioception only)
        dataset:
          type: mujoco-go1-robustness
          name: MuJoCo Go1 on flat ground, 64 robots x 10 s per test, 0.8 m/s forward command
        metrics:
          - type: fall_rate
            name: Falls per robot in 10 s, push 1.5 m/s every 2 s
            value: 0.047
          - type: fall_rate
            name: Falls per robot in 10 s, push 2.0 m/s every 2 s
            value: 0.344
          - type: fall_rate
            name: Falls per robot in 10 s, payload +6 kg
            value: 0.0
          - type: fall_rate
            name: Falls per robot in 10 s, friction 0.15
            value: 0.0
          - type: fall_rate
            name: Falls per robot in 10 s, motor strength x0.6
            value: 0.016
      - task:
          type: reinforcement-learning
          name: Go1 velocity tracking under disturbances, Privileged teacher
        dataset:
          type: mujoco-go1-robustness
          name: MuJoCo Go1 on flat ground, 64 robots x 10 s per test, 0.8 m/s forward command
        metrics:
          - type: fall_rate
            name: Falls per robot in 10 s, push 1.5 m/s every 2 s
            value: 0.219
          - type: fall_rate
            name: Falls per robot in 10 s, push 2.0 m/s every 2 s
            value: 0.5
          - type: fall_rate
            name: Falls per robot in 10 s, payload +6 kg
            value: 0.0
          - type: fall_rate
            name: Falls per robot in 10 s, friction 0.15
            value: 0.0
          - type: fall_rate
            name: Falls per robot in 10 s, motor strength x0.6
            value: 0.0
---

# Go1 Quadruped Locomotion — Teacher→Student RL (CPU-only)

A PPO locomotion policy for the **Unitree Go1** quadruped (MuJoCo Menagerie model), trained entirely on a laptop CPU
with a privileged **teacher → blind student** distillation pipeline, rough-terrain curriculum and domain randomization.

![Go1 teacher policy climbing stairs up, stairs down and crossing obstacles](demo.gif)

*Teacher policy, commanded 0.7 m/s forward: stairs up (level 5), stairs down (level 5), obstacles (level 4); no falls.*

In a separate single-robot test at 0.6 m/s (8 headings per level), the teacher got across every stairs-up level up to 4 (9 cm steps) and got stuck, without falling, from level 5 (11 cm); the blind student got stuck from level 4. Try it in the [live demo](https://huggingface.co/spaces/ANANT786/go1-live-in-browser).

**Code:** [github.com/Anant-srivastav/go1-locomotion-rl](https://github.com/Anant-srivastav/go1-locomotion-rl) · **Write-up:** [what failed, and why](https://huggingface.co/spaces/ANANT786/go1-stairs-on-a-cpu) · **Try it live:** [push it, or put student and teacher on stairs, in your browser](https://huggingface.co/spaces/ANANT786/go1-live-in-browser)

## What's in this repo

| File | What it is |
|---|---|
| `teacher.safetensors` | Teacher actor-critic weights (100.5M env steps) |
| `student.safetensors` | Proprioception-only (blind) student, distilled from the teacher (20.2M env steps) |

## Method

**Teacher** (privileged): actor sees proprioception (45) + a 32-d latent `z` from an encoder over privileged state
(true velocity, friction, payload, motor strength, foot contacts, body height — 11) and a 17×11 terrain height scan (187).
Critic sees the full 243-d observation. Trained with PPO, adaptive-KL learning rate.

**Student** (deployable): sees only the last 50 frames of proprioception; a 1-D conv encoder predicts the teacher's `z`,
actor initialized from the teacher, trained with DAgger (β decayed to 0 over 5M steps; 20M steps total).
During distillation every fall demotes the robot one terrain level, so the blind student trains on terrain it can handle.

**Environment**: 500 Hz physics / 50 Hz control, PD joints (kp=35), random pushes, domain randomization
(friction, payload, motor strength), terrain curriculum over slopes, rough ground and stairs up/down.

## Results (teacher, flat terrain, deterministic, 32 robots × 6 s)

| Command | Achieved | Falls |
|---|---|---|
| forward 0.5 m/s | 0.49 m/s | 0 |
| forward 1.0 m/s | 0.96 m/s | 0 |
| sideways 0.5 m/s | 0.29 m/s | 0 |
| yaw 1.0 rad/s | 0.99 rad/s | 0 |

Curriculum plateaued at terrain level ~6 (of the hardest stair/slope settings) after ~75M steps.

## Results: blind student vs teacher

Falls per episode, averaged over all six terrain columns (five types, as rough slope appears twice; ~45 episodes per level, identical start states):

| Terrain level | Teacher | Student |
|---|---|---|
| 0 | 5% | 9% |
| 3 | 7% | 7% |
| 4 | 11% | 27% |
| 6 | 10% | 26% (stairs up/down 55% / 50%) |

Off stairs the student matches the teacher. It climbs a full level-3 staircase but stalls on level-4 steps the teacher climbs: it can't see them.

**Robustness beyond training** (flat ground, 64 robots × 10 s, 0.8 m/s forward; falls / achieved-to-commanded speed):

| Test | Teacher | Student |
|---|---|---|
| nominal | 0% / 1.00 | 0% / 1.02 |
| push 1.5 m/s every 2 s (training: 0.5 m/s every 8 s) | 22% / 0.85 | 5% / 0.83 |
| push 2.0 m/s every 2 s | 50% / 0.70 | 34% / 0.70 |
| payload +6 kg (training max +2 kg) | 0% / 0.94 | 0% / 1.02 |
| friction 0.15 (training min 0.3) | 0% / 0.98 | 0% / 0.99 |
| motors ×0.6 (training min ×0.8) | 0% / 0.85 | 2% / 0.63 |

The blind student falls less than the privileged teacher under hard pushes and keeps full speed with a 6 kg payload and near-ice friction.
Its weak spot is very weak motors, which the teacher observes directly and the student must infer.

## What didn't work (ablations)

| Exp | Change | Outcome |
|---|---|---|
| run 1 | entropy 0.01, low init std | collapsed: reward fell to ~0 between 14M and 21M (negative reward clipped to 0), then action std blew up 0.50 → 1.09 by 33.6M |
| run 2 | conservative exploration | learned to **stand still** (0.00 m/s every command) |
| B | positive-only reward clip off | robot learned to fall immediately |
| D | PD kp 20 | no improvement |
| E | fall penalty 2 | stands still |
| **C** | init std 1.0, ent 0.01, positive-only air-time reward, forward-only commands first | **walks: 89% speed tracking, 6% falls at 3.3M steps** |

Other fixes that mattered: counting head-sensor geoms brushing stairs as a collision penalty instead of a fall
(stairs-down survival 6/32 → 27/32), persisting curriculum levels across trainer restarts, and, for the student, demoting
on every fall (falls 31% → 21–27%; without it, robots that fell after covering 40% of their path were never moved to easier terrain).

## Usage

```python
import torch
from safetensors.torch import load_file
from locomotion.ppo import Teacher   # from the project code

from locomotion.ppo import Student, HIST

net = Teacher()
net.load_state_dict(load_file("teacher.safetensors"))
action = net.act_mean(obs)   # obs: (N, 243) float32 → (N, 12) joint targets (scaled by 0.25)

# blind student: only the last HIST=50 frames of proprioception (45 values each)
student = Student(Teacher())
student.load_state_dict(load_file("student.safetensors"))
action, z_hat = student(history)   # history: (N, 50, 45) → (N, 12) actions, (N, 32) estimated latent
```

## Limitations

Simulation only; not tested on a real robot. Sideways tracking is weaker than forward/yaw.
The blind student falls much more than the teacher on stairs above level 3 (it can't see them) and slows to 0.63 of the
commanded speed with motors at 60% strength. Per-terrain fall rates come from ~45 episodes per level; single training seed.
