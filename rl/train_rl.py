"""
rl/train_rl.py  — Headless DQN training loop for the 2D platformer.

Usage
-----
    # Train for 500 episodes (headless, fast):
    python rl/train_rl.py

    # Train with live rendering (slow, good for demos):
    python rl/train_rl.py --render

    # Continue from last checkpoint:
    python rl/train_rl.py --resume

    # Custom episode count:
    python rl/train_rl.py --episodes 1000
"""

import argparse
import os
import sys
import time
import json

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from rl.env       import PlatformerEnv
from rl.dqn_agent import DQNAgent
from config       import TARGET_UPDATE

CHECKPOINT_DIR  = "rl/checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "dqn_latest.pt")
LOG_PATH        = os.path.join(CHECKPOINT_DIR, "training_log.json")


def parse_args():
    p = argparse.ArgumentParser(description="Train DQN agent on 2D platformer")
    p.add_argument("--episodes", type=int, default=500,
                   help="Number of training episodes (default: 500)")
    p.add_argument("--render",   action="store_true",
                   help="Render game window during training (slower)")
    p.add_argument("--resume",   action="store_true",
                   help="Resume from last checkpoint")
    p.add_argument("--level",    type=int, default=0,
                   help="Starting level index (0-2)")
    return p.parse_args()


def train():
    args = parse_args()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    render_mode = "human" if args.render else None
    env   = PlatformerEnv(render_mode=render_mode, level=args.level)
    agent = DQNAgent()

    if args.resume:
        agent.load(CHECKPOINT_PATH)

    # Load existing log or start fresh
    log = {"rewards": [], "losses": [], "epsilons": [], "durations": []}
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH) as f:
            log = json.load(f)

    print(f"\n{'='*55}")
    print(f"  2D Platformer - DQN Training")
    print(f"  Episodes : {args.episodes}")
    print(f"  Device   : {agent.device}")
    print(f"  Render   : {args.render}")
    print(f"{'='*55}\n")

    best_reward = float("-inf")

    for episode in range(1, args.episodes + 1):
        obs, _ = env.reset()
        total_reward = 0.0
        total_loss   = 0.0
        loss_steps   = 0
        t_start      = time.time()
        done         = False

        while not done:
            action    = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done      = terminated or truncated

            agent.store_transition(obs, action, reward, next_obs, done)
            loss = agent.learn()
            if loss is not None:
                total_loss += loss
                loss_steps += 1

            obs           = next_obs
            total_reward += reward

        # ── post-episode bookkeeping ───────────────────────────────────────
        agent.decay_epsilon()
        agent._episode += 1

        if episode % TARGET_UPDATE == 0:
            agent.update_target()

        duration = time.time() - t_start
        avg_loss = total_loss / loss_steps if loss_steps > 0 else 0.0

        log["rewards"].append(round(total_reward, 3))
        log["losses"].append(round(avg_loss, 6))
        log["epsilons"].append(round(agent.epsilon, 4))
        log["durations"].append(round(duration, 2))

        # ── console output ────────────────────────────────────────────────
        bar = "█" * min(40, max(0, int((total_reward + 30) / 3)))
        print(
            f"Ep {episode:>4}/{args.episodes}  "
            f"R={total_reward:>7.2f}  "
            f"e={agent.epsilon:.3f}  "
            f"loss={avg_loss:.4f}  "
            f"t={duration:.1f}s"
        )

        # ── checkpointing ─────────────────────────────────────────────────
        if episode % 50 == 0 or episode == args.episodes:
            agent.save(CHECKPOINT_PATH)
            # save numbered snapshot every 100 episodes
            if episode % 100 == 0:
                snap = os.path.join(CHECKPOINT_DIR, f"dqn_ep{episode}.pt")
                agent.save(snap)
            with open(LOG_PATH, "w") as f:
                json.dump(log, f, indent=2)

        if total_reward > best_reward:
            best_reward = total_reward
            agent.save(os.path.join(CHECKPOINT_DIR, "dqn_best.pt"))

    env.close()
    print(f"\nTraining complete. Best reward: {best_reward:.2f}")
    print(f"Checkpoints saved in: {CHECKPOINT_DIR}/")
    _print_summary(log, args.episodes)


def _print_summary(log, n_episodes):
    rewards = log["rewards"]
    if not rewards:
        return
    last_n = rewards[-min(100, n_episodes):]
    print(f"\n{'-'*40}")
    print(f"Last {len(last_n)} episodes - avg reward: {np.mean(last_n):.2f}")
    print(f"Min: {np.min(last_n):.2f}   Max: {np.max(last_n):.2f}")
    print(f"{'-'*40}")


if __name__ == "__main__":
    train()
