import os
import pygame
import math
import random
import numpy as np

from config import (
    HEIGHT, WIDTH,
    ENEMY_COLOR, ENEMY_DAMAGE, ENEMY_HEALTH,
    ENEMY_SIZE, ENEMY_SPEED, ENEMY_ATTACK_CD,
    CHASE_DISTANCE, ATTACK_DISTANCE,
    GRAVITY, JUMP_FORCE,
    N_ACTIONS,
)
from game.states import PATROL, CHASE, ATTACK, FLEE, JUMP, DEAD
from game.player_states import (
    IDLE, MOVE, ATTACK as P_ATTACK, DEFEND, DODGE, JUMP as P_JUMP
)
from model.predictor import EnemyAIPredictor
from game.sprite_animator import SpriteSheet, Animation, Animator

# ── Sprite sheet layout (enemy_sprites_alpha.png) ─────────────────────────────
# Sheet is 1024×1024 with 6 frames in 2 rows × 3 cols:
#  row 0: col 0 = idle,  col 1 = walk1 (patrol), col 2 = walk2 (chase)
#  row 1: col 0 = jump,  col 1 = attack (slash),  col 2 = flee (run)
#
# Pixel analysis: actual character content sits at y=6–454 within each
# 341×512 frame.  We crop to (x=0, y=6, w=341, h=448) before scaling so
# the sprite renders at its natural proportions (~0.76 wide:tall).
_ENEMY_SHEET_COLS = 3
_ENEMY_SHEET_ROWS = 2
_ENEMY_CROP       = (0, 6, 341, 448)   # (cx, cy, cw, ch) within each frame

# Render dimensions: natural aspect ratio at 128 px tall
# 448 * (128/448) = 128 tall;  341 * (128/448) ≈ 97 wide
_ENEMY_RENDER_W = 97
_ENEMY_RENDER_H = 128

# Row 0 (idle/walk) feet land at 127/128 of render height.
# Row 1 (jump/attack/flee) feet land at 109/128 of render height — 18px gap below.
# This constant compensates so feet stay at the same visual ground level.
_ENEMY_ROW1_FOOT_OFFSET = 18   # draw row-1 states this many px higher

# Which states live on row 1 of the sheet (need foot-offset compensation)
_ENEMY_ROW1_STATES = (JUMP, ATTACK, FLEE)

# Map integer -> action string (for RL agent)
ACTION_INDEX_MAP = {
    0: PATROL,
    1: CHASE,
    2: ATTACK,
    3: FLEE,
    4: JUMP,
}

# Max jump height with JUMP_FORCE = -13, GRAVITY = 0.5
# height = JUMP_FORCE^2 / (2 * GRAVITY) = 169 pixels
MAX_JUMP_HEIGHT = 169


class Enemy:
    def __init__(self, x, y, use_rl=False):
        self.start_x  = x
        self.start_y  = y
        self.rect     = pygame.Rect(x, y, ENEMY_SIZE, ENEMY_SIZE)
        self.speed    = ENEMY_SPEED
        self.color    = ENEMY_COLOR
        self.state    = PATROL
        self.health   = ENEMY_HEALTH
        self.damage   = ENEMY_DAMAGE
        self.attack_cooldown = 0
        self.alive    = True
        self.use_rl   = use_rl

        # Rule-based AI
        try:
            self.ai_predictor = EnemyAIPredictor()
        except Exception:
            self.ai_predictor = None
        self.patrol_points = [(100, y), (WIDTH - 100, y)]
        self.current_patrol_index = 0
        self.aggression = 1.2

        # Physics
        self.velocity  = pygame.math.Vector2(0, 0)
        self.gravity   = GRAVITY
        self.on_ground = False
        self.jump_cooldown = 0
        self.facing    = -1   # enemy starts facing left (toward player spawn)

        # RL reward bookkeeping (reset each step)
        self._hit_player_this_step    = False
        self._hit_by_player_this_step = False

        # Sprite animator + animation state tracking
        self._animator  = self._make_animator()
        self._prev_anim = PATROL   # mirrors player's _prev_anim pattern

        # Cached font for state label (avoids SysFont() every draw call)
        self._label_font = pygame.font.SysFont("consolas", 11, bold=True)

    # ── sprite helper ──────────────────────────────────────────────────────────
    def _make_animator(self) -> "Animator | None":
        sheet_path = os.path.join("assets", "enemy_sprites_alpha.png")
        if not os.path.exists(sheet_path):
            return None
        try:
            size  = (_ENEMY_RENDER_W, _ENEMY_RENDER_H)
            sheet = SpriteSheet(sheet_path, _ENEMY_SHEET_COLS, _ENEMY_SHEET_ROWS,
                                content_crop=_ENEMY_CROP)
            anims = {
                PATROL: Animation(sheet, 0, 1, 2, size, fps=6,  loop=True),   # patrol walk
                CHASE:  Animation(sheet, 0, 1, 2, size, fps=10, loop=True),   # chase walk (faster)
                ATTACK: Animation(sheet, 1, 1, 1, size, fps=10, loop=False),  # attack slash
                FLEE:   Animation(sheet, 1, 2, 2, size, fps=10, loop=True),   # flee run
                JUMP:   Animation(sheet, 1, 0, 0, size, fps=4,  loop=False),  # jump (scythe up)
                "idle": Animation(sheet, 0, 0, 0, size, fps=4,  loop=True),   # idle standing
            }
            return Animator(anims)
        except Exception as exc:
            print(f"[WARN] Could not create enemy animator: {exc}")
            return None

    # ── RL interface ──────────────────────────────────────────────────────────
    @staticmethod
    def get_action_from_index(idx: int) -> str:
        return ACTION_INDEX_MAP.get(idx, PATROL)

    def get_state_vector(self) -> np.ndarray:
        """Normalized float32 array: [x, y, vx, vy, health, on_ground]."""
        return np.array([
            self.rect.centerx / WIDTH,
            self.rect.centery / HEIGHT,
            self.velocity.x   / (ENEMY_SPEED * 2 + 1e-9),
            self.velocity.y   / 20.0,
            self.health        / ENEMY_HEALTH,
            float(self.on_ground),
        ], dtype=np.float32)

    def step_rl(self, action_idx: int, player, ground_y, platforms):
        """Drive enemy with a discrete RL action. Returns died_this_frame."""
        self.state = self.get_action_from_index(action_idx)
        return self._physics_and_execute(player, ground_y, platforms)

    # ── Rule-based FSM update ─────────────────────────────────────────────────
    def update(self, player, player_action, ground_y, platforms):
        """Rule-based FSM update. Returns True if enemy died this frame."""
        distance = math.hypot(
            player.rect.centerx - self.rect.centerx,
            player.rect.centery - self.rect.centery,
        )

        # Predict player's next action with the trained Decision-Tree
        predicted = IDLE
        if self.ai_predictor is not None:
            try:
                predicted = self.ai_predictor.predict_player_action(
                    player.health, self.health, distance, self.state
                )
            except Exception:
                predicted = IDLE

        # ── score each behaviour ──────────────────────────────────────────────
        attack_score = 0.0
        chase_score  = 0.0
        flee_score   = 0.0
        patrol_score = 0.0

        # ATTACK: enemy is within melee range
        if distance <= ATTACK_DISTANCE:
            attack_score = (ATTACK_DISTANCE - distance) * self.aggression * 2
        # Bump attack score if player is about to attack (counter-pressure)
        if predicted == P_ATTACK and distance <= ATTACK_DISTANCE * 2:
            attack_score += 20

        # CHASE: player is within detection range but not yet in melee range
        if ATTACK_DISTANCE < distance <= CHASE_DISTANCE:
            chase_score = (CHASE_DISTANCE - distance) * 0.5

        # FLEE: low health
        if self.health <= ENEMY_HEALTH * 0.25:
            flee_score = (1.0 - self.health / ENEMY_HEALTH) * 80

        # PATROL: default behaviour when player is far away
        if distance > CHASE_DISTANCE:
            patrol_score = 60          # strongly preferred when far
        elif predicted == IDLE:
            patrol_score = 15          # mild preference when player idle nearby

        scores = {
            PATROL: patrol_score,
            CHASE:  chase_score,
            ATTACK: attack_score,
            FLEE:   flee_score,
        }
        self.state = max(scores, key=scores.get)

        return self._physics_and_execute(player, ground_y, platforms)

    # ── Shared physics + action execution ─────────────────────────────────────
    def _physics_and_execute(self, player, ground_y, platforms):
        self._hit_player_this_step    = False
        self._hit_by_player_this_step = False

        # ── vertical physics (gravity) ────────────────────────────────────────
        self.velocity.y += self.gravity
        if self.velocity.y > 20:
            self.velocity.y = 20
        self.rect.y += int(self.velocity.y)

        # ── collision with platforms (land on top only) ────────────────────────
        self.on_ground = False
        for platform in platforms:
            if (self.rect.colliderect(platform)
                    and self.velocity.y >= 0
                    and self.rect.bottom - int(self.velocity.y) <= platform.top + 4):
                self.rect.bottom = platform.top
                self.velocity.y  = 0
                self.on_ground   = True
                break

        # ── collision with ground ──────────────────────────────────────────────
        if self.rect.bottom >= ground_y:
            self.rect.bottom = ground_y
            self.velocity.y  = 0
            self.on_ground   = True

        # ── tick cooldowns ────────────────────────────────────────────────────
        if self.attack_cooldown > 0:
            self.attack_cooldown -= 1
        if self.jump_cooldown > 0:
            self.jump_cooldown -= 1

        distance = math.hypot(
            player.rect.centerx - self.rect.centerx,
            player.rect.centery - self.rect.centery,
        )

        # ── execute chosen state action ────────────────────────────────────────
        if self.state == PATROL:
            self._do_patrol()

        elif self.state == CHASE:
            self._do_chase(player, platforms)

        elif self.state == ATTACK:
            self._do_attack(player, distance)

        elif self.state == FLEE:
            self._do_flee(player)

        elif self.state == JUMP:
            # JUMP is only used by the RL agent; guard against spam
            if self.on_ground and self.jump_cooldown == 0:
                self.velocity.y    = JUMP_FORCE
                self.jump_cooldown = 90

        # Wrap horizontally — exit left -> appear on right, and vice versa
        if self.rect.right < 0:
            self.rect.left = WIDTH
        elif self.rect.left > WIDTH:
            self.rect.right = 0

        # ── death check ───────────────────────────────────────────────────────
        if self.health <= 0:
            self.health = 0
            self.state  = DEAD
            self.alive  = False
            return True
        return False

    # ── state methods ─────────────────────────────────────────────────────────

    def _do_patrol(self):
        """Walk between two fixed patrol points. Never jumps."""
        tx, _ = self.patrol_points[self.current_patrol_index]
        dx = tx - self.rect.centerx
        if abs(dx) < 6:
            self.current_patrol_index = (
                (self.current_patrol_index + 1) % len(self.patrol_points)
            )
        else:
            move = self.speed if dx > 0 else -self.speed
            self.rect.x += move
            self.facing = 1 if dx > 0 else -1

    def _do_chase(self, player, platforms):
        """Move toward player; jump only when player is stably above on a platform."""
        dx = player.rect.centerx - self.rect.centerx
        if abs(dx) > 5:
            move = self.speed if dx > 0 else -self.speed
            self.rect.x += move
            self.facing = 1 if dx > 0 else -1

        # Only jump if player is on a platform above, within reach, and cooldown expired
        if self.on_ground and self.jump_cooldown == 0:
            player_platform = self._get_platform_of(player, platforms)
            enemy_platform  = self.current_platform(platforms)

            if (player_platform is not None             # player is ON a platform
                    and player_platform != enemy_platform
                    and player_platform.top >= self.rect.bottom - MAX_JUMP_HEIGHT
                    and abs(dx) < 200):
                self.velocity.y    = JUMP_FORCE
                self.jump_cooldown = 90  # 1.5 s — prevents spam

    def _do_attack(self, player, distance):
        """Approach and attack the player."""
        # Move toward player to close the gap
        dx = player.rect.centerx - self.rect.centerx
        if abs(dx) > ATTACK_DISTANCE * 0.5:
            move = self.speed if dx > 0 else -self.speed
            self.rect.x += move
        # Always face the player while attacking
        self.facing = 1 if player.rect.centerx > self.rect.centerx else -1

        # Deal damage if in range and cooldown expired
        if distance <= ATTACK_DISTANCE and self.attack_cooldown == 0:
            player.receive_hit(self.damage)
            self._hit_player_this_step = True
            self.attack_cooldown = ENEMY_ATTACK_CD

    def _do_flee(self, player):
        """Run away from the player."""
        dx = self.rect.centerx - player.rect.centerx
        dy = self.rect.centery - player.rect.centery
        angle = math.atan2(dy, dx)
        # Bounce off walls
        if self.rect.left < 20 or self.rect.right > WIDTH - 20:
            angle += random.uniform(-math.pi / 4, math.pi / 4)
        flee_speed = self.speed * 1.5
        flee_dx = int(math.cos(angle) * flee_speed)
        self.rect.x += flee_dx
        if flee_dx != 0:
            self.facing = 1 if flee_dx > 0 else -1

    # ── helpers ───────────────────────────────────────────────────────────────

    def _get_platform_of(self, entity, platforms):
        """Return the platform an entity is standing on, or None."""
        for p in platforms:
            if (abs(entity.rect.bottom - p.top) < 5
                    and entity.rect.right > p.left
                    and entity.rect.left  < p.right):
                return p
        return None

    def current_platform(self, platforms):
        return self._get_platform_of(self, platforms)

    # ── combat (receive hit from player) ──────────────────────────────────────
    def receive_hit(self, damage):
        """Apply damage and set the per-step hit flag."""
        self.health -= damage
        self._hit_by_player_this_step = True
        if self.health <= 0:
            self.health = 0
            self.alive  = False

    # ── rendering ─────────────────────────────────────────────────────────────
    def draw(self, screen):
        if not self.alive:
            return

        if self._animator is not None:
            # Choose desired animation key from FSM state
            desired = self.state if self.state in (PATROL, CHASE, ATTACK, FLEE, JUMP) else "idle"

            # ── One-shot animation handling ─────────────────────────────────
            # Don't interrupt ATTACK/JUMP mid-play; on completion either
            # replay (ATTACK) or transition to idle (JUMP).
            if self._prev_anim in (ATTACK, JUMP):
                if not self._animator.is_finished():
                    desired = self._prev_anim       # keep playing until done
                elif self._prev_anim == ATTACK:
                    # Replay attack so repeated attacks don't freeze
                    self._animator.play(ATTACK, force=True)
                    # _prev_anim stays ATTACK; no further action needed
                else:
                    # JUMP finished → fall back to idle
                    desired = "idle"
                    self._animator.play("idle", force=True)
                    self._prev_anim = "idle"

            # Only call play() when the state changes
            if desired != self._prev_anim:
                self._animator.play(desired)
                self._prev_anim = desired

            frame = self._animator.update(self.facing)

            # Foot-align: row-1 states (ATTACK/FLEE/JUMP) have 19px of
            # empty space below the character in the cropped render surface;
            # draw them higher to keep feet on the same visual ground line.
            foot_offset = _ENEMY_ROW1_FOOT_OFFSET if self._prev_anim in _ENEMY_ROW1_STATES else 0
            draw_x = self.rect.centerx - frame.get_width()  // 2
            draw_y = self.rect.bottom  - frame.get_height() - foot_offset
            screen.blit(frame, (draw_x, draw_y))
            sprite_top = draw_y
        else:
            # Fallback: colored rectangle
            state_colors = {
                PATROL: (180, 60,  60),
                CHASE:  (255, 130, 20),
                ATTACK: (255, 40,  40),
                FLEE:   (160, 30, 180),
                JUMP:   (80, 160, 255),
            }
            color = state_colors.get(self.state, ENEMY_COLOR)
            pygame.draw.rect(screen, color, self.rect, border_radius=6)
            sprite_top = self.rect.top

        # ── State label + health bar above the sprite's visual top ────────────
        label = self._label_font.render(self.state, True, (255, 255, 255))
        lx = self.rect.centerx - label.get_width() // 2
        ly = sprite_top - label.get_height() - 4
        screen.blit(label, (lx, ly))

        self._draw_health_bar(screen, sprite_top)

    def _draw_health_bar(self, screen, sprite_top: int | None = None):
        bar_w = _ENEMY_RENDER_W + 10
        bar_h = 6
        ratio = max(0.0, self.health / ENEMY_HEALTH)
        bx    = self.rect.centerx - bar_w // 2
        by    = (sprite_top if sprite_top is not None else self.rect.top) - bar_h - 4
        pygame.draw.rect(screen, (60, 60, 60), (bx, by, bar_w, bar_h), border_radius=3)
        fc = (int(255 * (1 - ratio)), int(255 * ratio), 0)
        if ratio > 0:
            pygame.draw.rect(screen, fc, (bx, by, int(bar_w * ratio), bar_h), border_radius=3)

    # ── reset ─────────────────────────────────────────────────────────────────
    def reset(self, ground_y):
        self.rect.topleft    = (self.start_x, ground_y - ENEMY_SIZE)
        self.health          = ENEMY_HEALTH
        self.alive           = True
        self.state           = PATROL
        self.velocity        = pygame.math.Vector2(0, 0)
        self.on_ground       = False
        self.attack_cooldown = 0
        self.jump_cooldown   = 0
        self.current_patrol_index = 0
        self.facing          = -1
        self._prev_anim      = PATROL
        self._animator       = self._make_animator()