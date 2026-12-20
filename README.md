# Go1 Quadruped Locomotion: Teacher→Student RL on a Laptop CPU

PPO locomotion for the **Unitree Go1** quadruped in MuJoCo, trained entirely on a laptop CPU (Apple M4 Pro, 14 cores, no GPU)
with a privileged **teacher → blind student** distillation pipeline, a rough-terrain curriculum and domain randomization.

![Go1 teacher policy climbing stairs up, stairs down and crossing obstacles](results/demo.gif)

*Teacher policy at a commanded 0.7 m/s: stairs up (level 5), stairs down (level 5), obstacles (level 4), with no falls.*

- **Video (60 s, captioned):** [`videos/reel.mp4`](videos/reel.mp4): the blind student on flat ground, under pushes, on slopes, obstacles and stairs, plus a teacher-vs-student stairs comparison
- **Technical report (draft):** [`report/main.tex`](report/main.tex), covering what failed, what fixed it, and why
- **Weights and model card:** [huggingface.co/ANANT786/go1-locomotion-teacher-student](https://huggingface.co/ANANT786/go1-locomotion-teacher-student)

## Method

**Teacher (privileged).** The actor sees proprioception (45) plus a 32-d latent `z` from an encoder over privileged state
(true velocity, friction, payload, motor strength, foot contacts, body height: 11) and a 17×11 terrain height scan (187).
The critic sees the full 243-d observation. It is trained with PPO and an adaptive-KL learning rate.

**Student (deployable).** It sees only the last 50 frames of proprioception. A 1-D conv encoder predicts the teacher's `z`.
The actor is initialized from the teacher and trained with DAgger (teacher-mixing β decays to 0 over 5M steps; 20M steps total).
Loss = MSE to the teacher's actions + MSE to the teacher's latent. During distillation a fall always demotes the robot one terrain level, so the
blind student settles on terrain it can handle instead of collecting mostly falls on stairs it cannot see.

**Environment.** 500 Hz physics and 50 Hz control, PD joints (kp = 35), random pushes, and domain randomization (friction, payload,
motor strength). A heightfield terrain curriculum covers smooth and rough slopes, stairs up and down, and obstacles, over 10 difficulty levels.
Many robots share one `MjModel` per worker process, which gives about 6.5k env steps/s end-to-end on 8 workers.

## Results

### Teacher command tracking (flat terrain, deterministic, 32 robots × 6 s)

| Command | Achieved | Falls |
|---|---|---|
| forward 0.5 m/s | 0.49 m/s | 0 |
| forward 1.0 m/s | 0.96 m/s | 0 |
| sideways 0.5 m/s | 0.29 m/s | 0 |
| yaw 1.0 rad/s | 0.99 rad/s | 0 |

The curriculum plateaued at terrain level ~6 of 10 after ~75M steps (100.5M total).

### Blind student vs teacher across terrain difficulty

Falls per episode, averaged over all six terrain columns (five types, as rough slope appears twice; ~45 episodes per level, same start positions for both policies;
`scripts/compare_student.py <level>`). The student plateaued at curriculum level ~5 after 12M of its 20M steps.

| Terrain level | Teacher falls | Student falls |
|---|---|---|
| 0 (easiest) | 5% | 9% |
| 3 | 7% | 7% |
| 4 | 11% | 27% |
| 6 | 10% | 26% (stairs up/down: 55% / 50%, teacher 12% / 29%) |

On slopes, rough ground and obstacles the student matches the teacher up to the hardest levels tested. The gap is stairs: the student climbs a
full level-3 staircase (+0.75 m in 10 s) but stalls on level-4 steps that the teacher climbs (+0.80 m), because it cannot see the next step.

### Robustness beyond the training distribution

Flat ground, 64 robots × 10 s, commanded 0.8 m/s forward; speed is achieved/commanded (`scripts/robustness.py`, `results/robustness.json`).
Training randomized friction 0.3–1.25, payload −1…+2 kg, motor strength ×0.8–1.2 and pushes of 0.5 m/s every 8 s.

| Test | Teacher falls / speed | Student falls / speed |
|---|---|---|
| nominal | 0% / 1.00 | 0% / 1.02 |
| push 1.0 m/s every 2 s | 2% / 0.92 | 0% / 0.99 |
| push 1.5 m/s every 2 s | 22% / 0.85 | 5% / 0.83 |
| push 2.0 m/s every 2 s | 50% / 0.70 | 34% / 0.70 |
| payload +6 kg (3× training max, ~50% of body mass) | 0% / 0.94 | 0% / 1.02 |
| friction 0.15 (half the training min) | 0% / 0.98 | 0% / 0.99 |
| motor strength ×0.8 | 0% / 0.94 | 0% / 0.97 |
| motor strength ×0.6 | 0% / 0.85 | 2% / 0.63 |

The blind student falls *less* than the privileged teacher under hard pushes, and keeps full speed with a 6 kg payload and near-ice
friction. Its one clear weakness is very weak motors: the teacher is told motor strength directly, while the student must infer it from its
joint history, and ×0.6 is outside anything it saw in training.

## What didn't work (ablations)

| Exp | Change | Outcome |
|---|---|---|
| run 1 | entropy 0.01, low init std | collapsed: reward fell to ~0 between 14M and 21M (negative reward clipped to 0), then action std blew up 0.50 → 1.09 by 33.6M |
| run 2 | conservative exploration | learned to **stand still** |
| B | positive-only reward clip off | learned to fall immediately |
| D | PD kp 20 | no improvement |
| E | fall penalty 2 | stands still |
| **C** | init std 1.0, ent 0.01, positive-only air-time reward, forward-only commands first | **walks: 89% speed tracking, 6% falls at 3.3M steps** |

Other fixes that mattered:

- **Head-sensor contacts.** The small face-sensor geoms brushing a stair edge counted as a fall. Making them a collision penalty raised stairs-down survival from 6/32 to 27/32.
- **Curriculum progress metric.** Straight-line distance never promotes robots given turning or sideways commands (the curriculum stalled at level ~1). Progress along the commanded path fixed it. Lowering the promotion threshold from 80% to 65% of the commanded path then moved the average level from ~4 to ~6 within 3M steps.
- **Curriculum state across restarts.** The trainer restarts often (it pauses for other work), and levels were reset each time (mean level 3.4 → about 1 between 42M and 50M steps). Levels are now saved in checkpoints.
- **False collapse detection.** A reward-only collapse watchdog rolled back healthy training when harder terrain lowered the reward. It now requires reward *and* speed to collapse.
- **Student curriculum.** After DAgger handed control to the student, falls rose to 43% while the terrain level *rose*: robots that fell after covering 40% of the path were never demoted. Demoting on every fall cut falls from 31% to 21–27% and the action loss from 0.48 to ~0.40.
- **Student memory.** The 200k-sample DAgger buffer used 1.8 GB. Storing it in float16 with 100k samples cut it to 0.45 GB, and halving gradient steps per iteration made distillation 1.6× faster.

## Repository layout

```
locomotion/      env.py (Go1 env, rewards, termination), terrain.py (heightfield curriculum),
                 ppo.py (actor-critic, PPO), vec_env.py (subprocess vector env), guard.py (resource guard)
scripts/         train_teacher.py, train_student.py, eval_teacher.py, compare_student.py, robustness.py,
                 render_demo.py + encode_mp4.swift (video), speed_test.py, supervisor.py, upload_to_hf.py, ...
report/          technical report (LaTeX) + figures
results/         demo GIF, speed test, robustness.json
videos/          rendered clips + 60 s captioned reel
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
uv run python scripts/train_student.py --teacher runs/teacher/latest.pt --cfg '{"demote_on_fall": true}'

# evaluate / compare / render
uv run python scripts/eval_teacher.py runs/teacher/latest.pt --flat
uv run python scripts/compare_student.py 4           # teacher vs student falls per terrain at level 4
uv run python scripts/robustness.py                  # pushes / payload / friction / motor-strength sweep

# videos: render JPEG frames, then encode with macOS AVFoundation (no ffmpeg needed)
uv run python scripts/render_demo.py stairs_up:3 push_recovery    # clip[:level], --policy teacher|student
swift scripts/encode_mp4.swift renders/student_stairs_up_L3 videos/student_stairs_up_L3.mp4 25
```

`scripts/supervisor.py` runs training at low priority and pauses it when the machine is busy (see `locomotion/guard.py`; copy `guard.example.json` to `guard.json` to set its limits).

## Limitations

This is simulation only and has not been tested on a real robot. Sideways tracking is weaker than forward and yaw tracking (0.29 of 0.5 m/s). The blind student falls more than
the teacher on stairs above level 3 because it cannot see them, and slows to 0.63 of the commanded speed with motors at 60% strength.
Fall rates per terrain come from ~45 episodes per level, so differences of a few percent are within noise.

## License

MIT. The Go1 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under its own license and is not included here.
