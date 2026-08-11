"""
rl/dqn_agent.py  — Deep Q-Network agent for the 2D platformer.

Architecture
------------
  Input  : 12-float observation vector (normalised)
  Hidden : 256 → 128 (ReLU)
  Output : N_ACTIONS Q-values

Training
--------
  - Experience replay (circular ReplayBuffer)
  - Separate target network updated every TARGET_UPDATE episodes
  - ε-greedy exploration with exponential decay
"""

from __future__ import annotations
import os
import random
from collections import deque

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError:
    raise ImportError("PyTorch is required.  Install with:  pip install torch")

from config import (
    OBS_SIZE, N_ACTIONS,
    GAMMA, LR,
    EPSILON_START, EPSILON_END, EPSILON_DECAY,
    BATCH_SIZE, MEMORY_SIZE, TARGET_UPDATE,
)


# ─── Replay Buffer ────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Fixed-size circular experience replay buffer."""

    def __init__(self, capacity: int = MEMORY_SIZE):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size: int = BATCH_SIZE):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(np.array(actions)),
            torch.FloatTensor(np.array(rewards)),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(np.array(dones)),
        )

    def __len__(self):
        return len(self.buffer)


# ─── Neural Network ───────────────────────────────────────────────────────────

class DQNNetwork(nn.Module):
    def __init__(self, obs_size: int = OBS_SIZE, n_actions: int = N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─── DQN Agent ────────────────────────────────────────────────────────────────

class DQNAgent:
    """DQN agent with experience replay and a target network."""

    def __init__(self, obs_size: int = OBS_SIZE, n_actions: int = N_ACTIONS):
        self.n_actions = n_actions
        self.epsilon   = EPSILON_START
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQNNetwork(obs_size, n_actions).to(self.device)
        self.target_net = DQNNetwork(obs_size, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.memory    = ReplayBuffer(MEMORY_SIZE)
        self.loss_fn   = nn.MSELoss()

        self._episode = 0   # track for target update scheduling

    # ── action selection ──────────────────────────────────────────────────────
    def select_action(self, obs: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            q = self.policy_net(t)
            return int(q.argmax().item())

    # ── store ─────────────────────────────────────────────────────────────────
    def store_transition(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    # ── learn ─────────────────────────────────────────────────────────────────
    def learn(self) -> float | None:
        """One gradient step.  Returns loss value or None if buffer too small."""
        if len(self.memory) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample()
        states     = states.to(self.device)
        actions    = actions.to(self.device)
        rewards    = rewards.to(self.device)
        next_states= next_states.to(self.device)
        dones      = dones.to(self.device)

        # current Q-values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # target Q-values (Bellman equation)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0]
            target_q   = rewards + GAMMA * max_next_q * (1 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # gradient clipping for stability
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        return loss.item()

    # ── target network update ─────────────────────────────────────────────────
    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    # ── epsilon decay ─────────────────────────────────────────────────────────
    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    # ── checkpoint ────────────────────────────────────────────────────────────
    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "policy_state":  self.policy_net.state_dict(),
            "target_state":  self.target_net.state_dict(),
            "optimizer":     self.optimizer.state_dict(),
            "epsilon":       self.epsilon,
            "episode":       self._episode,
        }, path)
        print(f"[DQN] Checkpoint saved -> {path}")

    def load(self, path: str):
        if not os.path.exists(path):
            print(f"[DQN] No checkpoint found at {path}, starting fresh.")
            return
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy_state"])
        self.target_net.load_state_dict(ckpt["target_state"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon  = ckpt.get("epsilon",  EPSILON_END)
        self._episode = ckpt.get("episode",  0)
        print(f"[DQN] Loaded checkpoint from {path}  (e={self.epsilon:.3f})")
