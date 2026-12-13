---
license: mit
library_name: pytorch
tags:
  - reinforcement-learning
  - robotics
  - legged-locomotion
  - mujoco
  - ppo
  - sim-to-real
  - unitree-go1
pipeline_tag: reinforcement-learning
---

# Go1 Quadruped Locomotion — Teacher→Student RL (CPU-only)

A PPO locomotion policy for the **Unitree Go1** quadruped (MuJoCo Menagerie model), trained entirely on a laptop CPU
with a privileged **teacher → blind student** distillation pipeline, rough-terrain curriculum and domain randomization.

![Go1 teacher policy climbing stairs up, stairs down and crossing obstacles](demo.gif)

*Teacher policy, commanded 0.7 m/s forward: stairs up (level 5), stairs down (level 5), obstacles (level 4); no falls.*

**Code:** [github.com/Anant-srivastav/go1-locomotion-rl](https://github.com/Anant-srivastav/go1-locomotion-rl)

## What's in this repo

| File | What it is |
|---|---|
| `teacher.safetensors` | Teacher actor-critic weights (100.5M env steps) |
| `student.safetensors` | Proprioception-only student (*training in progress, added when done*) |

## Method

**Teacher** (privileged): actor sees proprioception (45) + a 32-d latent `z` from an encoder over privileged state
(true velocity, friction, payload, motor strength, foot contacts, body height — 11) and a 17×11 terrain height scan (187).
Critic sees the full 243-d observation. Trained with PPO, adaptive-KL learning rate.

**Student** (deployable): sees only the last 50 frames of proprioception; a 1-D conv encoder predicts the teacher's `z`,
actor initialized from the teacher, trained with DAgger (β decayed to 0 over 5M steps).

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

## What didn't work (ablations)

| Exp | Change | Outcome |
|---|---|---|
| run 1 | entropy 0.01, low init std | collapsed at 16M (negative reward clipped to 0, std blew up) |
| run 2 | conservative exploration | learned to **stand still** (0.00 m/s every command) |
| B | positive-only reward clip off | robot learned to fall immediately |
| D | PD kp 20 | no improvement |
| E | fall penalty 2 | stands still |
| **C** | init std 1.0, ent 0.01, positive-only air-time reward, forward-only commands first | **walks: 89% speed tracking, 7% falls at 3M steps** |

Other fixes that mattered: counting head-sensor geoms brushing stairs as a collision penalty instead of a fall
(stairs-down survival 6/32 → 27/32), persisting curriculum levels across trainer restarts.

## Usage

```python
import torch
from safetensors.torch import load_file
from locomotion.ppo import Teacher   # from the project code

net = Teacher()
net.load_state_dict(load_file("teacher.safetensors"))
action = net.act_mean(obs)   # obs: (N, 243) float32 → (N, 12) joint targets (scaled by 0.25)
```

## Limitations

Simulation only; not tested on a real robot. Sideways tracking is weaker than forward/yaw.
The blind student falls much more than the teacher on the hardest stairs (it can't see them).
