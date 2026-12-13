"""Teacher vs student falls per terrain column on the same levels (no curriculum updates)."""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from locomotion.vec_env import SubprocVec
from locomotion.ppo import Teacher, Student, HIST
from locomotion.terrain import DEFAULT_COLS
from locomotion.env import N_PROPRIO
def main():
    torch.set_num_threads(2)
    tck = torch.load("runs/teacher/teacher_final.pt", weights_only=False)
    T = Teacher(); T.load_state_dict(tck["net"]); T.eval()
    S = Student(T); S.load_state_dict(torch.load("runs/student/latest.pt", weights_only=False)["net"]); S.eval()
    for name in ["teacher", "student"]:
        v = SubprocVec(2, 48, seed=7)
        lv = np.full(v.n, int(sys.argv[1]) if len(sys.argv) > 1 else 6)
        obs = torch.from_numpy(v.set_levels(lv))
        hist = obs[:, None, :N_PROPRIO].repeat(1, HIST, 1)
        eps = []
        with torch.no_grad():
            for t in range(500):
                a = T.act_mean(obs) if name == "teacher" else S(hist)[0]
                o, r, d, to, inf = v.step(a.numpy())
                obs = torch.from_numpy(o)
                hist = torch.cat([hist[:, 1:], obs[:, None, :N_PROPRIO]], 1)
                dd = torch.from_numpy(d)
                if dd.any(): hist[dd] = obs[dd, None, :N_PROPRIO].repeat(1, HIST, 1)
                eps += inf
        v.close()
        out = []
        for c, cn in enumerate(DEFAULT_COLS):
            e = [i for i in eps if i["_col"] == c and i["_level"] == lv[0]]
            if e: out.append(f"{c}{cn[:9]} fell={np.mean([i['_fell'] for i in e]):.2f} prog={np.mean([i['_prog'] for i in e]):.2f} n={len(e)}")
        print(name, "level", lv[0], "|", " | ".join(out), flush=True)


if __name__ == '__main__':
    main()