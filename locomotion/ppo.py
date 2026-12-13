"""Teacher actor-critic and PPO (PyTorch, CPU only)."""
import torch
import torch.nn as nn

from .env import N_ACT, N_PRIV, N_PROPRIO, N_SCAN, OBS_DIM

LATENT = 32


def mlp(inp, hidden, out):
    layers, a = [], inp
    for h in hidden:
        layers += [nn.Linear(a, h), nn.ELU()]
        a = h
    layers.append(nn.Linear(a, out))
    return nn.Sequential(*layers)


class Teacher(nn.Module):
    """Policy sees proprio + latent z; z = encoder(privileged, height scan). Critic sees full obs."""

    def __init__(self, init_std=0.5):
        super().__init__()
        self.encoder = mlp(N_PRIV + N_SCAN, (256, 128), LATENT)
        self.actor = mlp(N_PROPRIO + LATENT, (512, 256, 128), N_ACT)
        self.critic = mlp(OBS_DIM, (512, 256, 128), 1)
        self.log_std = nn.Parameter(torch.full((N_ACT,), float(init_std)).log())

    def latent(self, obs):
        return self.encoder(obs[:, N_PROPRIO:])

    def act_mean(self, obs):
        return self.actor(torch.cat([obs[:, :N_PROPRIO], self.latent(obs)], -1))

    def dist(self, obs):
        return torch.distributions.Normal(self.act_mean(obs), self.log_std.exp().expand(obs.shape[0], -1))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class PPO:
    def __init__(self, net, lr=1e-3, epochs=5, minibatches=4, clip=0.2, gamma=0.99, lam=0.95,
                 ent=0.003, vcoef=1.0, max_grad=1.0, desired_kl=0.01):
        self.net, self.lr = net, lr
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.epochs, self.mb, self.clip = epochs, minibatches, clip
        self.gamma, self.lam, self.ent, self.vcoef = gamma, lam, ent, vcoef
        self.max_grad, self.desired_kl = max_grad, desired_kl

    def update(self, obs, act, logp, val, rew, done, last_val):
        """Tensors shaped [T, N, ...]. Returns stats dict."""
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        gae = torch.zeros_like(last_val)
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val[t + 1]
            nonterm = 1.0 - done[t]
            delta = rew[t] + self.gamma * nv * nonterm - val[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        ret = adv + val
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        obs, act, logp, val, adv, ret = map(flat, (obs, act, logp, val, adv, ret))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        B = obs.shape[0]
        mbs = B // self.mb
        stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, kl=0.0)
        n = 0
        for _ in range(self.epochs):
            perm = torch.randperm(B)
            for k in range(self.mb):
                idx = perm[k * mbs:(k + 1) * mbs]
                d = self.net.dist(obs[idx])
                new_logp = d.log_prob(act[idx]).sum(-1)
                ratio = (new_logp - logp[idx]).exp()
                with torch.no_grad():
                    kl = (logp[idx] - new_logp).mean().abs()
                    if self.desired_kl:
                        if kl > 2 * self.desired_kl:
                            self.lr = max(1e-5, self.lr / 1.5)
                        elif kl < self.desired_kl / 2:
                            self.lr = min(1e-2, self.lr * 1.5)
                        for g in self.opt.param_groups:
                            g["lr"] = self.lr
                pi = -torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                v = self.net.value(obs[idx])
                v_clip = val[idx] + (v - val[idx]).clamp(-self.clip, self.clip)
                vl = torch.max((v - ret[idx]) ** 2, (v_clip - ret[idx]) ** 2).mean()
                entropy = d.entropy().sum(-1).mean()
                loss = pi + self.vcoef * vl - self.ent * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad)
                self.opt.step()
                with torch.no_grad():  # cap action std at 1.0 so exploration can't run away
                    self.net.log_std.clamp_(max=0.0)
                stats["pi_loss"] += pi.item(); stats["v_loss"] += vl.item()
                stats["entropy"] += entropy.item(); stats["kl"] += kl.item(); n += 1
        return {k: v / n for k, v in stats.items()} | {"lr": self.lr}


HIST = 50  # proprio frames (1 s at 50 Hz) the student sees


class Student(nn.Module):
    """Proprioception-only policy: a 1-D conv encoder turns the last HIST proprio frames into an estimate of
    the teacher's latent z; the actor (initialised from the teacher) acts on current proprio + estimated z."""

    def __init__(self, teacher: Teacher):
        super().__init__()
        self.hist_enc = nn.Sequential(
            nn.Conv1d(N_PROPRIO, 64, 6, stride=3), nn.ELU(),   # 50 -> 15
            nn.Conv1d(64, 64, 5, stride=2), nn.ELU(),           # 15 -> 6
            nn.Conv1d(64, 64, 3, stride=1), nn.ELU(),           # 6 -> 4
            nn.Flatten(), nn.Linear(64 * 4, 128), nn.ELU(), nn.Linear(128, LATENT))
        self.actor = mlp(N_PROPRIO + LATENT, (512, 256, 128), N_ACT)
        self.actor.load_state_dict(teacher.actor.state_dict())

    def latent(self, hist):  # hist: [B, HIST, N_PROPRIO]
        return self.hist_enc(hist.transpose(1, 2))

    def forward(self, hist):
        z = self.latent(hist)
        return self.actor(torch.cat([hist[:, -1], z], -1)), z
