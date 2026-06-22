"""
Gymnasium environment for the sleep-wake model with learned consolidation.

State s = (S, E, d):
    S  sleep pressure (adenosine). Rises awake, falls asleep, gates the sleep reward.
    E  energy. Drains awake, recovers asleep. E = 0 ends the episode.
    d  sleep depth. Ramps up during a sleep bout, resets to 0 on waking.

Actions: 0 = WAKE, 1 = SLEEP. No thresholds or forced sleep bouts; the A2C
agent in a2c_agent.py learns the policy. Consolidated bouts come from:
  - depth d, which ramps fast and resets on waking
  - sleep reward k_sleep * d * S, which fades as S clears so bouts end
  - a wake-exit cost charged only when waking out of a bout (d > 0), which
    stops rapid switching
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class SleepEnv(gym.Env):
    """Three-variable (S, E, d) learned-consolidation sleep-wake environment."""

    metadata = {"render_modes": ["ansi"]}

    WAKE = 0
    SLEEP = 1

    def __init__(self, max_steps: int = 200, render_mode: str | None = None):
        super().__init__()

        self.R_env = 1.0                # environmental payoff (world richness)
        self.exploration_bonus = 0.05   # small bonus for being awake
        self.bankruptcy_penalty = -3.0  # penalty when energy is exhausted
        self.adenosine_gain = 0.375     # couples pressure change to energy change

        self.wake_drain = 0.04
        self.sleep_gain = 0.06

        self.depth_rate = 0.34          # d reaches 1.0 in about 3 sleep steps
        self.k_sleep = 4.0              # sleep reward scale
        self.wake_exit_cost = 3.0       # penalty for waking out of a bout

        self.max_steps = max_steps
        self.render_mode = render_mode

        # observation (S, E, d), all in [0, 1]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)

        self.S = 0.1
        self.E = 1.0
        self.d = 0.0
        self.t = 0

    def _obs(self) -> np.ndarray:
        return np.array([self.S, self.E, self.d], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # start rested: low pressure, full energy, no depth
        self.S = 0.1
        self.E = 1.0
        self.d = 0.0
        self.t = 0
        return self._obs(), {}

    def step(self, action: int):
        self.t += 1
        action = int(action)

        if action == self.WAKE:
            # exit cost only applies when waking out of a bout (d was > 0)
            d_before = self.d
            self.E -= self.wake_drain
            self.S = min(self.S + self.adenosine_gain * self.wake_drain, 1.0)
            self.d = 0.0
            if self.E <= 0:
                reward = self.bankruptcy_penalty
            else:
                reward = self.R_env + self.exploration_bonus
                if d_before > 0.0:
                    reward -= self.wake_exit_cost
        else:  # SLEEP
            # reward grows with depth and fades as S clears, so bouts end
            # on their own
            self.E = min(self.E + self.sleep_gain, 1.0)
            self.S = max(self.S - self.adenosine_gain * self.sleep_gain, 0.0)
            self.d = min(self.d + self.depth_rate, 1.0)
            reward = self.k_sleep * self.d * self.S

        # running out of energy ends the episode, so the penalty fires once
        terminated = (self.E <= 0)
        truncated = self.t >= self.max_steps
        info = {"S": self.S, "E": self.E, "d": self.d, "action": action}
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        return f"t={self.t:3d}  S={self.S:.3f}  E={self.E:.3f}  d={self.d:.3f}"


try:
    gym.register(id="SleepEnv-v0", entry_point="sleep_env:SleepEnv")
except gym.error.Error:
    pass


if __name__ == "__main__":
    env = SleepEnv()
    obs, _ = env.reset(seed=0)
    total = 0.0
    for _ in range(env.max_steps):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        total += r
        if term or trunc:
            break
    print(f"random-policy return: {total:.2f}  |  final {env.render()}")
