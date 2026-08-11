"""
main.py — 2D Platformer entry point

Controls
--------
  A / D    Move left / right
  W        Jump
  SPACE    Attack
  ESC      Return to menu
  R        Restart (from game-over screen)

CLI flags
---------
  --rl     Load trained DQN agent to control the enemy
  --level  Starting level index (0-2)
"""

import argparse
import os
import sys

import numpy as np
import pygame

from config import (
    WIDTH, HEIGHT, FPS, BACKGROUND_COLOR,
    PLAYER_SIZE, ENEMY_SIZE,
)
from game.player  import Player
from game.enemy   import Enemy
from game.world   import World
from game.hud     import HUD
from game.screens import draw_menu, draw_game_over
from data.data_collector import DataCollector

# ── optional RL imports (graceful fallback) ────────────────────────────────────
RL_AVAILABLE = False
try:
    from rl.dqn_agent import DQNAgent
    RL_AVAILABLE = True
except ImportError:
    pass


# ── Game-state constants ───────────────────────────────────────────────────────
MENU      = "MENU"
PLAYING   = "PLAYING"
GAME_OVER = "GAME_OVER"


def parse_args():
    p = argparse.ArgumentParser(description="2D Platformer")
    p.add_argument("--rl",    action="store_true",
                   help="Use trained DQN agent to control the enemy")
    p.add_argument("--level", type=int, default=0,
                   help="Starting level (0-2)")
    return p.parse_args()


def load_assets():
    ground_tile = pygame.image.load("assets/ground.png").convert_alpha()
    brick_tile  = pygame.image.load("assets/brick.png").convert_alpha()
    grass_tile  = pygame.image.load("assets/grass.png").convert_alpha()
    return ground_tile, grass_tile, brick_tile


def make_entities(world, level):
    ground_y = world.ground_y
    player   = Player(300, ground_y - PLAYER_SIZE)
    enemy    = Enemy(900, ground_y - ENEMY_SIZE)
    return player, enemy


def main():
    args = parse_args()
    pygame.init()
    pygame.display.set_caption("2D Platformer — RL Edition")

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock  = pygame.time.Clock()

    # ── assets ────────────────────────────────────────────────────────────────
    ground_tile, grass_tile, brick_tile = load_assets()
    current_level = args.level % 3

    # ── RL agent setup ────────────────────────────────────────────────────────
    rl_mode  = args.rl and RL_AVAILABLE
    rl_agent = None
    if rl_mode:
        rl_agent = DQNAgent()
        rl_agent.load("rl/checkpoints/dqn_latest.pt")
        rl_agent.epsilon = 0.0   # pure exploitation during play

    if args.rl and not RL_AVAILABLE:
        print("[WARN] --rl flag set but torch/gymnasium not installed. "
              "Falling back to rule-based enemy.")

    # ── game objects ──────────────────────────────────────────────────────────
    world  = World(ground_tile, grass_tile, brick_tile, current_level)
    player, enemy = make_entities(world, current_level)
    hud    = HUD()
    collector = DataCollector("data/gameplay_data.csv")

    # ── state machine ─────────────────────────────────────────────────────────
    game_state  = MENU
    score       = 0
    data_timer  = 0
    player_won  = False

    running = True
    while running:
        dt = clock.tick(FPS)
        fps = clock.get_fps()

        # ── events ────────────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if game_state == MENU:
                    if event.key == pygame.K_RETURN:
                        game_state = PLAYING
                    elif event.key == pygame.K_r and RL_AVAILABLE:
                        rl_mode    = True
                        if rl_agent is None:
                            rl_agent = DQNAgent()
                            rl_agent.load("rl/checkpoints/dqn_latest.pt")
                            rl_agent.epsilon = 0.0
                        game_state = PLAYING

                elif game_state == GAME_OVER:
                    if event.key == pygame.K_r:
                        # restart
                        world.set_level(current_level)
                        player, enemy = make_entities(world, current_level)
                        score      = 0
                        data_timer = 0
                        game_state = PLAYING
                    elif event.key == pygame.K_ESCAPE:
                        game_state = MENU

                elif game_state == PLAYING:
                    if event.key == pygame.K_ESCAPE:
                        game_state = MENU

        # ── MENU ──────────────────────────────────────────────────────────────
        if game_state == MENU:
            draw_menu(screen, rl_available=RL_AVAILABLE)
            pygame.display.update()
            continue

        # ── GAME OVER ─────────────────────────────────────────────────────────
        if game_state == GAME_OVER:
            draw_game_over(screen, player_won, score)
            pygame.display.update()
            continue

        # ════════════════════════════════════════════════════════════════════
        # ── PLAYING ──────────────────────────────────────────────────────────
        # ════════════════════════════════════════════════════════════════════
        data_timer += 1
        keys = pygame.key.get_pressed()

        # ── player input ──────────────────────────────────────────────────────
        dx = 0
        if keys[pygame.K_a]:
            dx = -1
        if keys[pygame.K_d]:
            dx = 1
        if keys[pygame.K_w] and player.on_ground:
            player.jump()

        player_action = "IDLE"
        if player.alive:
            if keys[pygame.K_SPACE] and enemy.alive:
                player.attack(enemy)
                player_action = "ATTACK"
            elif dx != 0:
                player_action = "MOVE"
            elif not player.on_ground:
                player_action = "JUMP"
            player.move(dx)

        # ── physics update ────────────────────────────────────────────────────
        player_died = False
        if player.alive:
            player_died = player.update(world.ground_y, world.platforms)

        # ── enemy update ──────────────────────────────────────────────────────
        enemy_died = False
        if player.alive and enemy.alive:
            if rl_mode and rl_agent is not None:
                # Build observation for RL agent
                obs = np.concatenate([
                    player.get_state_vector(),
                    enemy.get_state_vector(),
                ]).astype(np.float32)
                action_idx = rl_agent.select_action(obs)
                enemy_died = enemy.step_rl(
                    action_idx, player, world.ground_y, world.platforms
                )
            else:
                enemy_died = enemy.update(
                    player, player_action, world.ground_y, world.platforms
                )

        # ── score ─────────────────────────────────────────────────────────────
        if enemy._hit_player_this_step:
            pass   # enemy scored
        if enemy._hit_by_player_this_step:
            score += 10   # player scored

        # ── data logging ──────────────────────────────────────────────────────
        distance = (
            (player.rect.centerx - enemy.rect.centerx) ** 2 +
            (player.rect.centery - enemy.rect.centery) ** 2
        ) ** 0.5

        if player_died or enemy_died:
            collector.log_data(
                player.health, enemy.health, distance,
                enemy.state, player_action,
                enemy.alive, player.alive,
            )

        if data_timer >= 30 and player.alive and enemy.alive:
            collector.log_data(
                player.health, enemy.health, distance,
                enemy.state, player_action,
                enemy.alive, player.alive,
            )
            data_timer = 0

        # ── transition to GAME OVER ───────────────────────────────────────────
        if player_died or not player.alive:
            player_won = False
            game_state = GAME_OVER
        elif enemy_died or not enemy.alive:
            score     += 50   # bonus for winning
            player_won = True
            game_state = GAME_OVER

        # ── rendering ─────────────────────────────────────────────────────────
        screen.fill(BACKGROUND_COLOR)
        world.draw(screen)

        if player.alive:
            player.draw(screen)
        if enemy.alive:
            enemy.draw(screen)

        hud.draw(screen, player, enemy, score, current_level, fps, rl_mode)

        pygame.display.update()

    pygame.quit()


if __name__ == "__main__":
    main()
