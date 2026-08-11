"""
rl/env.py  — Gymnasium-compatible environment wrapping the 2D platformer.

The RL agent controls the ENEMY.

Observation (12 floats, all normalised 0-1):
    [player_x, player_y, player_vx, player_vy, player_health, player_on_ground,
     enemy_x,  enemy_y,  enemy_vx,  enemy_vy,  enemy_health,  enemy_on_ground]

Action (Discrete 5):
    0=PATROL, 1=CHASE, 2=ATTACK, 3=FLEE, 4=JUMP

Reward per step:
    +REWARD_HIT_PLAYER    when enemy lands a hit
    +REWARD_HIT_BY_PLAYER (negative) when player lands a hit
    +REWARD_WIN           when player dies  (episode win)
    +REWARD_LOSE          when enemy dies   (episode loss)
    +REWARD_ALIVE         every frame enemy is alive
    +REWARD_STEP          every step (tiny negative, encourages efficiency)
"""

from __future__ import annotations
import os
import numpy as np
import pygame

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    raise ImportError(
        "gymnasium is required. Install with:  pip install gymnasium"
    )

from config import (
    WIDTH, HEIGHT, FPS,
    PLAYER_SIZE, ENEMY_SIZE,
    OBS_SIZE, N_ACTIONS,
    REWARD_HIT_PLAYER, REWARD_HIT_BY_PLAYER,
    REWARD_WIN, REWARD_LOSE, REWARD_ALIVE, REWARD_STEP,
    BACKGROUND_COLOR,
)
from game.player import Player
from game.enemy  import Enemy
from game.world  import World


class PlatformerEnv(gym.Env):
    """2-D platformer Gymnasium environment.  Agent controls the enemy."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, render_mode: str | None = None, level: int = 0):
        super().__init__()
        self.render_mode = render_mode
        self._level      = level
        self._screen     = None
        self._clock      = None
        self._assets_loaded = False

        # spaces
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        # game objects (created in reset)
        self.player: Player | None = None
        self.enemy:  Enemy  | None = None
        self.world:  World  | None = None

        self._max_steps = 3600   # 60 fps × 60 s hard timeout
        self._steps     = 0
        self._score     = 0

    # ── gym API ───────────────────────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._ensure_pygame()

        # load / rebuild world
        if self.world is None:
            self._load_assets()
        self.world.set_level(self._level)
        ground_y = self.world.ground_y

        # reset or create entities
        if self.player is None:
            self.player = Player(300, ground_y - PLAYER_SIZE)
        else:
            self.player.reset(ground_y)

        if self.enemy is None:
            self.enemy = Enemy(900, ground_y - ENEMY_SIZE, use_rl=True)
        else:
            self.enemy.reset(ground_y)

        self._steps = 0
        self._score = 0

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action: int):
        assert self.player is not None and self.enemy is not None

        self._steps += 1
        reward = REWARD_STEP + REWARD_ALIVE

        ground_y  = self.world.ground_y
        platforms = self.world.platforms

        # ── player rule: simple rule-based human (chase + attack) ─────────────
        self._step_player_rule(ground_y, platforms)

        # ── enemy RL action ────────────────────────────────────────────────────
        enemy_died = self.enemy.step_rl(action, self.player, ground_y, platforms)

        # ── player attack ──────────────────────────────────────────────────────
        if self.player.alive:
            # Player attacks when close enough (autonomous rule)
            dist = (
                (self.player.rect.centerx - self.enemy.rect.centerx) ** 2 +
                (self.player.rect.centery - self.enemy.rect.centery) ** 2
            ) ** 0.5
            if dist <= self.player.attack_range:
                self.player.attack(self.enemy)
            self.player.update(ground_y, platforms)

        # ── reward shaping ────────────────────────────────────────────────────
        if self.enemy._hit_player_this_step:
            reward += REWARD_HIT_PLAYER
        if self.enemy._hit_by_player_this_step:
            reward += REWARD_HIT_BY_PLAYER

        terminated = False
        if enemy_died:
            reward    += REWARD_LOSE
            terminated = True
        elif not self.player.alive:
            reward    += REWARD_WIN
            terminated = True

        truncated = (self._steps >= self._max_steps)

        obs  = self._get_obs()
        info = {
            "player_health": self.player.health,
            "enemy_health":  self.enemy.health,
            "steps":         self._steps,
        }

        if self.render_mode == "human":
            self._render_frame()

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()
        self._render_frame()

    def close(self):
        if self._screen is not None:
            pygame.display.quit()
            self._screen = None

    # ── internals ─────────────────────────────────────────────────────────────
    def _get_obs(self) -> np.ndarray:
        p = self.player.get_state_vector()   # 6 floats
        e = self.enemy.get_state_vector()    # 6 floats
        return np.concatenate([p, e]).astype(np.float32)

    def _step_player_rule(self, ground_y, platforms):
        """Simple rule: move toward enemy, jump if needed, attack when close."""
        p, e = self.player, self.enemy
        if not p.alive or not e.alive:
            return
        dx = 1 if e.rect.centerx > p.rect.centerx else -1
        dist = abs(e.rect.centerx - p.rect.centerx)
        # move
        if dist > 40:
            p.move(dx)
        else:
            p.move(0)
        # jump to reach enemy on higher platform
        if e.rect.centery < p.rect.centery - 50 and p.on_ground:
            p.jump()
        p.update(ground_y, platforms)

    def _ensure_pygame(self):
        if not pygame.get_init():
            if self.render_mode != "human":
                # Use SDL dummy drivers so pygame works without a real display
                os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
                os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
            pygame.init()
        if self._clock is None:
            self._clock = pygame.time.Clock()

    def _load_assets(self):
        if self._assets_loaded:
            return
        # convert_alpha() requires a display surface — create one if needed
        if self._screen is None:
            if self.render_mode == "human":
                self._screen = pygame.display.set_mode((WIDTH, HEIGHT))
                pygame.display.set_caption("Platformer — RL Training")
            else:
                # Minimal off-screen surface for headless mode
                self._screen = pygame.display.set_mode((WIDTH, HEIGHT))
        assets = "assets"
        ground_tile = pygame.image.load(os.path.join(assets, "ground.png")).convert_alpha()
        grass_tile  = pygame.image.load(os.path.join(assets, "grass.png")).convert_alpha()
        brick_tile  = pygame.image.load(os.path.join(assets, "brick.png")).convert_alpha()
        self.world  = World(ground_tile, grass_tile, brick_tile, self._level)
        self._assets_loaded = True

    def _render_frame(self):
        self._ensure_pygame()
        if self._screen is None:
            self._screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Platformer — RL Training")

        self._screen.fill(BACKGROUND_COLOR)
        self.world.draw(self._screen)
        if self.player.alive:
            self.player.draw(self._screen)
        if self.enemy.alive:
            self.enemy.draw(self._screen)
        pygame.display.flip()
        self._clock.tick(FPS)

        if self.render_mode == "rgb_array":
            return pygame.surfarray.array3d(self._screen).transpose(1, 0, 2)
