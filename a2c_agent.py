"""
A2C for the depth-gated SleepEnv (observation is (S, E, d), so obs_dim = 3).

Shared MLP trunk with an actor head (logits over WAKE/SLEEP) and a critic
head (V(s)). The actor stands in for striatal action selection and the TD
error for dopamine. mu(s) = pi(SLEEP | s) is the sleep drive.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from sleep_env import SleepEnv


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 3, n_actions: int = 2, hidden: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray):
        logits, value = self.forward(torch.as_tensor(obs, dtype=torch.float32))
        dist = Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(value.item())

    @torch.no_grad()
    def mu(self, obs: np.ndarray) -> float:
        """Sleep drive mu = pi(SLEEP | s)."""
        logits, _ = self.forward(torch.as_tensor(obs, dtype=torch.float32))
        return float(torch.softmax(logits, dim=-1)[SleepEnv.SLEEP].item())


def compute_gae(rewards, values, last_value, gamma=0.99, lam=0.95):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    gae, next_value = 0.0, last_value
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def train(episodes=1500, gamma=0.99, lam=0.95, lr=2e-3, value_coef=0.3,
          entropy_coef=0.02, entropy_coef_final=0.005, lr_final_frac=0.25,
          seed=0, log_every=100):
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = SleepEnv()
    net = ActorCritic(obs_dim=env.observation_space.shape[0], n_actions=2)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    # The policy is usually learned by mid-training but can wobble late and
    # fall into sleeping all the time. Linear lr decay helps, and we keep the
    # best checkpoint by smoothed return.
    import copy
    best_state, best_smoothed = copy.deepcopy(net.state_dict()), -1e9

    history_return, running = [], None
    for ep in range(episodes):
        frac = ep / max(episodes - 1, 1)
        for g in opt.param_groups:
            g["lr"] = lr * (1.0 + (lr_final_frac - 1.0) * frac)
        obs, _ = env.reset(seed=seed + ep)
        obs_b, act_b, val_b, rew_b = [], [], [], []
        done = False
        while not done:
            a, _, v = net.act(obs)
            nxt, r, term, trunc, _ = env.step(a)
            obs_b.append(obs); act_b.append(a); val_b.append(v); rew_b.append(r)
            obs = nxt; done = term or trunc

        with torch.no_grad():
            _, last_v = net.forward(torch.as_tensor(obs, dtype=torch.float32))
        last_value = 0.0 if term else float(last_v.item())
        adv, ret = compute_gae(rew_b, val_b, last_value, gamma, lam)

        obs_t = torch.as_tensor(np.array(obs_b), dtype=torch.float32)
        act_t = torch.as_tensor(act_b, dtype=torch.long)
        adv_t = torch.as_tensor(adv, dtype=torch.float32)
        ret_t = torch.as_tensor(ret, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        logits, values = net.forward(obs_t)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(act_t)
        entropy = dist.entropy().mean()
        ent_coef = entropy_coef + (entropy_coef_final - entropy_coef) * (ep / episodes)

        loss = (-(logp * adv_t).mean()
                + value_coef * F.mse_loss(values, ret_t)
                - ent_coef * entropy)

        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()

        ep_ret = float(np.sum(rew_b)); history_return.append(ep_ret)
        running = ep_ret if running is None else 0.98 * running + 0.02 * ep_ret

        # keep the best policy so far (after a 200-episode warm-up)
        if ep > 200 and running > best_smoothed:
            best_smoothed = running
            best_state = copy.deepcopy(net.state_dict())

        if (ep + 1) % log_every == 0:
            print(f"ep {ep+1:4d} | return {ep_ret:7.2f} | smoothed {running:7.2f} "
                  f"| entropy {entropy.item():.3f} | critic {F.mse_loss(values, ret_t).item():.3f}")

    net.load_state_dict(best_state)
    return net, history_return


@torch.no_grad()
def rollout_greedy(net, seed=123):
    """Greedy (argmax) episode. Returns S, E, d, action, reward and mu."""
    env = SleepEnv()
    obs, _ = env.reset(seed=seed)
    S_h, E_h, d_h, a_h, r_h, mu_h = [], [], [], [], [], []
    done = False
    while not done:
        logits, _ = net.forward(torch.as_tensor(obs, dtype=torch.float32))
        a = int(torch.argmax(logits).item())
        mu = float(torch.softmax(logits, dim=-1)[SleepEnv.SLEEP].item())
        S_h.append(obs[0]); E_h.append(obs[1]); d_h.append(obs[2]); mu_h.append(mu)
        obs, r, term, trunc, _ = env.step(a)
        a_h.append(a); r_h.append(r); done = term or trunc
    return (np.array(S_h), np.array(E_h), np.array(d_h),
            np.array(a_h), np.array(r_h), np.array(mu_h))


if __name__ == "__main__":
    net, _ = train()
    S, E, D, A, R, MU = rollout_greedy(net)
    frac = np.bincount(A, minlength=2) / len(A)
    print(f"\ngreedy return {R.sum():.2f} | WAKE {frac[0]:.2f} SLEEP {frac[1]:.2f}"
          f" | mu range [{MU.min():.2f}, {MU.max():.2f}]")
