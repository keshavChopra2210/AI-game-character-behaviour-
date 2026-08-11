import os
import pygame
import numpy as np

from config import (
    HEIGHT, WIDTH,
    PLAYER_SIZE, PLAYER_SPEED, PLAYER_COLOR,
    PLAYER_HEALTH, PLAYER_DAMAGE, PLAYER_ATTACK_RANGE,
    PLAYER_ATTACK_CD, GRAVITY, JUMP_FORCE,
)
from game.sprite_animator import SpriteSheet, Animation, Animator

# ── Sprite sheet layout (player_sprites_alpha.png) ────────────────────────────
# Sheet is 1024×1024 with 6 frames in 1 row (6 cols × 1 row).
# col 0 = idle, 1 = walk1, 2 = walk2, 3 = jump, 4 = attack, 5 = hurt
#
# Pixel analysis: actual character content sits at y=341–601 within each
# 170×1024 frame.  We crop to (x=0, y=341, w=170, h=260) before scaling so
# the sprite renders at its natural proportions (~0.65 wide:tall).
_PLAYER_SHEET_COLS = 6
_PLAYER_SHEET_ROWS = 1
_PLAYER_CROP       = (0, 341, 170, 260)   # (cx, cy, cw, ch) within each frame

# Render dimensions: natural aspect ratio at 96 px tall
# 260 * (96/260) = 96 tall;  170 * (96/260) ≈ 63 wide
_PLAYER_RENDER_W = 63
_PLAYER_RENDER_H = 96

# Frames the hurt animation stays visible before returning to normal
_HURT_DURATION = 18


class Player:
    def __init__(self, x, y):
        self.start_x = x
        self.start_y = y
        self.rect    = pygame.Rect(x, y, PLAYER_SIZE, PLAYER_SIZE)
        self.speed   = PLAYER_SPEED
        self.color   = PLAYER_COLOR
        self.health  = PLAYER_HEALTH
        self.damage  = PLAYER_DAMAGE
        self.attack_range    = PLAYER_ATTACK_RANGE
        self.attack_cooldown = 0
        self.alive   = True
        self.velocity  = pygame.math.Vector2(0, 0)
        self.gravity   = GRAVITY
        self.on_ground = False
        self.facing    = 1           # 1 = right, -1 = left
        self.is_attacking = False
        self.attack_anim  = 0        # frames left in attack animation
        self._hurt_anim   = 0        # frames left in hurt animation
        self._moving      = False    # set each frame by move(); drives walk anim
        self._prev_anim   = "idle"   # tracks last animation to avoid resets
        # Per-instance animator
        self._animator = self._make_animator()

    # ── sprite helper ──────────────────────────────────────────────────────────
    def _make_animator(self) -> "Animator | None":
        """Create a fresh per-instance Animator with content-cropped frames."""
        sheet_path = os.path.join("assets", "player_sprites_alpha.png")
        if not os.path.exists(sheet_path):
            return None
        try:
            size  = (_PLAYER_RENDER_W, _PLAYER_RENDER_H)
            sheet = SpriteSheet(sheet_path, _PLAYER_SHEET_COLS, _PLAYER_SHEET_ROWS,
                                content_crop=_PLAYER_CROP)
            anims = {
                "idle":   Animation(sheet, 0, 0, 0, size, fps=4,  loop=True),
                "walk":   Animation(sheet, 0, 1, 2, size, fps=8,  loop=True),
                "jump":   Animation(sheet, 0, 3, 3, size, fps=4,  loop=False),
                "attack": Animation(sheet, 0, 4, 4, size, fps=12, loop=False),
                "hurt":   Animation(sheet, 0, 5, 5, size, fps=8,  loop=False),
            }
            return Animator(anims)
        except Exception as exc:
            print(f"[WARN] Could not create player animator: {exc}")
            return None

    # ── movement ──────────────────────────────────────────────────────────────
    def move(self, dx):
        self._moving = (dx != 0)   # used by walk animation
        if dx != 0:
            self.facing = 1 if dx > 0 else -1
        self.rect.x += dx * self.speed
        # Wrap horizontally — exit left → appear on right, and vice versa
        if self.rect.right < 0:
            self.rect.left = WIDTH
        elif self.rect.left > WIDTH:
            self.rect.right = 0
        if self.attack_cooldown > 0:
            self.attack_cooldown -= 1
        if self.attack_anim > 0:
            self.attack_anim -= 1
            self.is_attacking = self.attack_anim > 0
        if self._hurt_anim > 0:
            self._hurt_anim -= 1

    def jump(self):
        """Call this from outside when a jump key is pressed."""
        if self.on_ground:
            self.velocity.y = JUMP_FORCE

    # ── combat ────────────────────────────────────────────────────────────────
    def attack(self, enemy):
        """Attempt a melee attack on *enemy*. Returns True if hit landed."""
        if not self.alive or not enemy.alive:
            return False
        dist = (
            (self.rect.centerx - enemy.rect.centerx) ** 2 +
            (self.rect.centery - enemy.rect.centery) ** 2
        ) ** 0.5
        if dist <= self.attack_range and self.attack_cooldown == 0:
            enemy.receive_hit(self.damage)   # routes through enemy's flag setter
            self.attack_cooldown = PLAYER_ATTACK_CD
            self.is_attacking    = True
            self.attack_anim     = 10
            return True
        return False

    def receive_hit(self, damage):
        """Apply incoming damage and trigger the hurt animation."""
        if not self.alive:
            return
        self.health -= damage
        self._hurt_anim = _HURT_DURATION
        if self.health <= 0:
            self.health = 0
            self.alive  = False

    # ── physics update ────────────────────────────────────────────────────────
    def update(self, ground_y, platforms):
        self.velocity.y += self.gravity
        if self.velocity.y > 20:
            self.velocity.y = 20
        self.rect.y += int(self.velocity.y)

        # ground collision
        if self.rect.bottom >= ground_y:
            self.rect.bottom = ground_y
            self.on_ground   = True
            self.velocity.y  = 0
        else:
            self.on_ground = False

        # platform collisions (only when falling)
        for platform in platforms:
            if (self.rect.colliderect(platform) and
                    self.velocity.y >= 0 and
                    self.rect.bottom - self.velocity.y <= platform.top + 5):
                self.rect.bottom = platform.top
                self.on_ground   = True
                self.velocity.y  = 0
                break

        if self.health <= 0:
            self.health = 0
            self.alive  = False
            return True     # died this frame
        return False

    # ── rendering ─────────────────────────────────────────────────────────────
    def draw(self, screen):
        if self._animator is not None:
            # ── decide which animation should play this frame ─────────────────
            if self._hurt_anim > 0:
                desired = "hurt"
            elif self.is_attacking:
                desired = "attack"
            elif not self.on_ground:
                desired = "jump"
            elif self._moving:
                desired = "walk"
            else:
                desired = "idle"

            # Let one-shot animations (attack, hurt) finish before switching away
            if self._prev_anim in ("attack", "hurt") and not self._animator.is_finished():
                desired = self._prev_anim

            # Only call play() when state changes — avoids resetting mid-animation
            if desired != self._prev_anim:
                self._animator.play(desired)
                self._prev_anim = desired

            frame = self._animator.update(self.facing)
            # Draw sprite foot-aligned with the collision rect bottom,
            # horizontally centered on the rect.
            draw_x = self.rect.centerx - frame.get_width() // 2
            draw_y = self.rect.bottom  - frame.get_height()
            screen.blit(frame, (draw_x, draw_y))
            sprite_top = draw_y
        else:
            # Fallback: draw colored rectangle
            body_color = self.color if not self.is_attacking else (0, 255, 255)
            pygame.draw.rect(screen, body_color, self.rect, border_radius=6)
            if self.is_attacking:
                cx = self.rect.centerx + self.facing * (PLAYER_SIZE // 2 + 8)
                cy = self.rect.centery
                pygame.draw.circle(screen, (255, 255, 100), (cx, cy), 8)
            sprite_top = self.rect.top

        # health bar above the sprite's visual top
        self._draw_health_bar(screen, sprite_top)

    def _draw_health_bar(self, screen, sprite_top: int | None = None):
        bar_w = _PLAYER_RENDER_W + 10
        bar_h = 6
        ratio = max(0, self.health / PLAYER_HEALTH)
        bx    = self.rect.centerx - bar_w // 2
        by    = (sprite_top if sprite_top is not None else self.rect.top) - bar_h - 4
        pygame.draw.rect(screen, (60, 60, 60), (bx, by, bar_w, bar_h), border_radius=3)
        fill_color = (int(255 * (1 - ratio)), int(255 * ratio), 0)
        pygame.draw.rect(screen, fill_color, (bx, by, int(bar_w * ratio), bar_h), border_radius=3)

    # ── RL observation ────────────────────────────────────────────────────────
    def get_state_vector(self):
        """Returns a normalized numpy float32 array [x, y, vx, vy, health, on_ground]."""
        return np.array([
            self.rect.centerx / WIDTH,
            self.rect.centery / HEIGHT,
            self.velocity.x   / (PLAYER_SPEED * 2 + 1e-9),
            self.velocity.y   / 20.0,
            self.health        / PLAYER_HEALTH,
            float(self.on_ground),
        ], dtype=np.float32)

    # ── reset ─────────────────────────────────────────────────────────────────
    def reset(self, ground_y):
        self.rect.topleft    = (self.start_x, ground_y - PLAYER_SIZE)
        self.health          = PLAYER_HEALTH
        self.alive           = True
        self.velocity        = pygame.math.Vector2(0, 0)
        self.on_ground       = False
        self.attack_cooldown = 0
        self.is_attacking    = False
        self.attack_anim     = 0
        self._hurt_anim      = 0
        self._moving         = False
        self._prev_anim      = "idle"
        self._animator       = self._make_animator()

    # ── helper ────────────────────────────────────────────────────────────────
    def current_platform(self, platforms):
        for p in platforms:
            if (abs(self.rect.bottom - p.top) < 5 and
                    self.rect.right > p.left and self.rect.left < p.right):
                return p
        return None