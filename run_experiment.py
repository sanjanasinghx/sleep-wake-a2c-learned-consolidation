"""
Train the actor-critic on several seeds, run a greedy rollout and six checks
per seed, and save weights and figures only if most seeds pass:

  learning_curve.png   episode return over training
  learned_rollout.png  S, E, d, mu = pi(SLEEP|s) and actions for one greedy episode
  policy_map.png       greedy action over the (S, E) plane at d = 0
"""

from __future__ import annotations

import sys

import numpy as np
import matplotlib.pyplot as plt
import torch

from sleep_env import SleepEnv
from a2c_agent import ActorCritic, train, rollout_greedy

WAKE_C, SLEEP_C = "#6C4AB6", "#B79CED"

SEEDS = [0, 1, 2]


def switch_count(A: np.ndarray) -> int:
    """Number of action changes across the episode."""
    A = np.asarray(A)
    return int(np.sum(A[1:] != A[:-1]))


def sleep_bouts(A: np.ndarray):
    """(start, end) index pairs for each SLEEP run, end exclusive."""
    A = np.asarray(A)
    bouts = []
    t = 0
    n = len(A)
    while t < n:
        if A[t] == SleepEnv.SLEEP:
            start = t
            while t < n and A[t] == SleepEnv.SLEEP:
                t += 1
            bouts.append((start, t))
        else:
            t += 1
    return bouts


def plot_learning_curve(returns, path):
    returns = np.asarray(returns)
    sm = np.convolve(returns, np.ones(25) / 25, mode="valid")
    plt.figure(figsize=(9, 4))
    plt.plot(returns, color=SLEEP_C, alpha=0.4, lw=1, label="episode return")
    plt.plot(np.arange(len(sm)) + 12, sm, color=WAKE_C, lw=2.2,
             label="25-episode moving average")
    plt.xlabel("Training episode"); plt.ylabel("Episode return")
    plt.title("Actor-Critic learning curve", fontweight="bold")
    plt.legend(loc="lower right"); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_rollout(S, E, D, A, MU, path,
                 title="Greedy policy (Actor-Critic)"):
    n = len(S)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax1.plot(S, color="crimson", lw=2, label="Homeostatic Sleep Pressure (S)")
    ax1.plot(E, color="teal", lw=2, label="Energy Reserves (E)")
    ax1.plot(D, color="darkorange", lw=1.8, ls="--", label="Sleep Depth (d)")
    ax1.set_ylabel("State magnitude"); ax1.set_title(title, fontweight="bold")
    ax1.legend(loc="upper right"); ax1.grid(True, alpha=0.3)

    # sleep drive, with sleep periods shaded
    ax2.fill_between(range(n), 0, (A == 1).astype(float), step="mid",
                     color=SLEEP_C, alpha=0.35, label="Sleep period")
    ax2.plot(MU, color=WAKE_C, lw=2, label=r"$\mu = \pi(\mathrm{SLEEP}\,|\,s)$")
    ax2.set_ylim(-0.02, 1.02); ax2.set_xlabel("Time step")
    ax2.set_ylabel("Sleep drive  /  action")
    ax2.set_title(r"Sleep drive $\mu$",
                  fontweight="bold")
    ax2.legend(loc="upper right"); ax2.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_policy_map(net, path, res=160, depth=0.0):
    """Greedy action over (S, E) at a fixed depth (d=0 by default)."""
    s_vals = np.linspace(0, 1, res); e_vals = np.linspace(0, 1, res)
    grid = np.zeros((res, res), dtype=int)
    with torch.no_grad():
        for i, e in enumerate(e_vals):
            batch = np.stack([s_vals,
                              np.full_like(s_vals, e),
                              np.full_like(s_vals, depth)], axis=1)
            logits, _ = net.forward(torch.as_tensor(batch, dtype=torch.float32))
            grid[i] = torch.argmax(logits, dim=1).numpy()
    from matplotlib.colors import ListedColormap
    plt.figure(figsize=(7, 6))
    plt.imshow(grid, origin="lower", extent=[0, 1, 0, 1], aspect="auto",
               cmap=ListedColormap([WAKE_C, SLEEP_C]), vmin=0, vmax=1)
    cbar = plt.colorbar(ticks=[0.25, 0.75]); cbar.ax.set_yticklabels(["Wake", "Sleep"])
    plt.xlabel("Homeostatic Sleep Pressure (S)"); plt.ylabel("Energy Reserves (E)")
    plt.title(f"Learned wake/sleep boundary over (S, E) at d={depth:.1f}",
              fontweight="bold")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def verify(S, E, D, A, R, returns, env, seed):
    """Six checks for one seed. Returns (all_passed, summary_dict)."""
    S = np.asarray(S, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    A = np.asarray(A, dtype=int)
    R = np.asarray(R, dtype=np.float64)
    n = len(A)

    n_switch = switch_count(A)
    n_bouts = len(sleep_bouts(A))
    sleep_frac = float(np.mean(A == SleepEnv.SLEEP))

    # depth must be 0 on the first step and on any step right after a WAKE
    forfeit_ok = True
    bad_forfeit = None
    for t in range(n):
        follows_wake = (t == 0) or (A[t - 1] == SleepEnv.WAKE)
        if follows_wake and D[t] != 0.0:
            forfeit_ok = False
            bad_forfeit = (t, float(D[t]))
            break

    # no bankruptcy: full-length episode and no penalty reward
    bankrupt = bool(np.any(np.isclose(R, env.bankruptcy_penalty)) or n < env.max_steps)
    no_bankruptcy = not bankrupt

    # last-100 mean return above 90 and not collapsing
    returns = np.asarray(returns, dtype=np.float64)
    plateau = float(np.mean(returns[-100:]))
    prev = float(np.mean(returns[-200:-100])) if len(returns) >= 200 else plateau
    plateau_ok = (plateau > 90.0) and (plateau >= 0.7 * prev)

    checks = [
        ("1. greedy switch count < 25",            n_switch < 25,
         f"switches={n_switch}"),
        ("2. at most 10 contiguous sleep bouts",   n_bouts <= 10,
         f"bouts={n_bouts}"),
        ("3. sleep fraction in [0.25, 0.60]",      0.25 <= sleep_frac <= 0.60,
         f"sleep_frac={sleep_frac:.3f}"),
        ("4. d == 0 on every wake step",           forfeit_ok,
         "ok" if forfeit_ok else f"violation at t={bad_forfeit[0]} d={bad_forfeit[1]:.3f}"),
        ("5. no bankruptcy, survives 200 steps",   no_bankruptcy,
         f"len={n}, min_pre_step_E={float(np.min(E)):.3f}"),
        ("6. final-100 mean return > 90, stable",  plateau_ok,
         f"plateau={plateau:.2f}, prev100={prev:.2f}"),
    ]

    print(f"\nchecks, seed {seed}")
    print("-" * 66)
    all_passed = True
    for name, ok, detail in checks:
        all_passed &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<42} {detail}")

    summary = {"seed": seed, "switches": n_switch, "bouts": n_bouts,
               "sleep_frac": sleep_frac, "plateau": plateau,
               "bankrupt": bankrupt, "passed": all_passed}
    return all_passed, summary


if __name__ == "__main__":
    env = SleepEnv()

    results = []   # one dict per seed
    artifacts = {}  # seed -> (net, returns, rollout tuple)

    for seed in SEEDS:
        print("\n" + "=" * 66)
        print(f"TRAINING seed {seed}")
        print("=" * 66)
        net, returns = train(episodes=1500, seed=seed)

        S, E, D, A, R, MU = rollout_greedy(net, seed=123)
        frac = np.bincount(A, minlength=2) / len(A)
        print(f"\ngreedy return {R.sum():.2f} | WAKE {frac[0]:.2f} SLEEP {frac[1]:.2f}"
              f" | mu in [{MU.min():.2f}, {MU.max():.2f}]")

        passed, m = verify(S, E, D, A, R, returns, env, seed)
        results.append(m)
        artifacts[seed] = (net, returns, (S, E, D, A, MU))

    print("\n" + "=" * 66)
    print("CROSS-SEED SUMMARY")
    print("=" * 66)
    print(f"{'seed':>4} {'switches':>9} {'bouts':>6} {'sleep_frac':>11} "
          f"{'plateau':>9} {'bankrupt':>9} {'result':>7}")
    for m in results:
        print(f"{m['seed']:>4} {m['switches']:>9} {m['bouts']:>6} "
              f"{m['sleep_frac']:>11.3f} {m['plateau']:>9.2f} "
              f"{str(m['bankrupt']):>9} {'PASS' if m['passed'] else 'FAIL':>7}")

    n_pass = sum(1 for m in results if m["passed"])
    majority = n_pass > len(SEEDS) / 2
    print(f"\n{n_pass}/{len(SEEDS)} seeds passed all six checks. "
          f"Majority {'reached' if majority else 'NOT reached'}.")

    if not majority:
        print("\nmost seeds failed, not saving figures or weights")
        sys.exit(1)

    # save from the passing seed with the highest plateau
    best_seed = max((m for m in results if m["passed"]),
                    key=lambda m: m["plateau"])["seed"]
    net, returns, (S, E, D, A, MU) = artifacts[best_seed]
    print(f"\nsaving from seed {best_seed} (best plateau)")

    torch.save(net.state_dict(), "sleep_actor_critic.pt")
    plot_learning_curve(returns, "learning_curve.png")
    plot_rollout(S, E, D, A, MU, "learned_rollout.png")
    plot_policy_map(net, "policy_map.png", depth=0.0)
    print("Saved learning_curve.png, learned_rollout.png, policy_map.png, "
          "and sleep_actor_critic.pt.")
