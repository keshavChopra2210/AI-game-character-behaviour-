import pygame
from config import WIDTH, HEIGHT, PLAYER_HEALTH, ENEMY_HEALTH


class HUD:
    """Draws the in-game heads-up display."""

    BAR_W  = 220
    BAR_H  = 22
    MARGIN = 20
    PAD    = 8

    def __init__(self):
        pygame.font.init()
        self.font_large = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 14)
        self.font_tiny  = pygame.font.SysFont("consolas", 12)

    # ── public draw ───────────────────────────────────────────────────────────
    def draw(self, screen, player, enemy, score: int, level: int,
             fps: float, rl_mode: bool = False):
        self._draw_panel(screen)
        self._draw_player_bar(screen, player)
        self._draw_enemy_bar(screen, enemy)
        self._draw_score(screen, score, level)
        self._draw_fps(screen, fps)
        if rl_mode:
            self._draw_rl_badge(screen)

    # ── helpers ───────────────────────────────────────────────────────────────
    def _draw_panel(self, screen):
        """Semi-transparent top bar."""
        overlay = pygame.Surface((WIDTH, 60), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 140))
        screen.blit(overlay, (0, 0))

    def _draw_player_bar(self, screen, player):
        x, y = self.MARGIN, self.MARGIN - 4
        # label
        label = self.font_small.render("PLAYER", True, (180, 255, 180))
        screen.blit(label, (x, y))
        by = y + label.get_height() + 2
        # background
        pygame.draw.rect(screen, (60, 60, 60),
                         (x, by, self.BAR_W, self.BAR_H), border_radius=5)
        # fill
        ratio = max(0.0, player.health / PLAYER_HEALTH)
        fill_color = self._health_color(ratio)
        if ratio > 0:
            pygame.draw.rect(screen, fill_color,
                             (x, by, int(self.BAR_W * ratio), self.BAR_H),
                             border_radius=5)
        # border
        pygame.draw.rect(screen, (200, 200, 200),
                         (x, by, self.BAR_W, self.BAR_H), 2, border_radius=5)
        # number
        hp_txt = self.font_tiny.render(f"{max(0,int(player.health))}/{PLAYER_HEALTH}",
                                       True, (255, 255, 255))
        screen.blit(hp_txt, (x + self.BAR_W + 6, by + 4))

    def _draw_enemy_bar(self, screen, enemy):
        x = WIDTH - self.MARGIN - self.BAR_W
        y = self.MARGIN - 4
        label = self.font_small.render("ENEMY", True, (255, 160, 160))
        screen.blit(label, (x + self.BAR_W - label.get_width(), y))
        by = y + label.get_height() + 2
        # background
        pygame.draw.rect(screen, (60, 60, 60),
                         (x, by, self.BAR_W, self.BAR_H), border_radius=5)
        if enemy.alive:
            ratio = max(0.0, enemy.health / ENEMY_HEALTH)
            fill_color = self._health_color(ratio)
            if ratio > 0:
                fw = int(self.BAR_W * ratio)
                pygame.draw.rect(screen, fill_color,
                                 (x + self.BAR_W - fw, by, fw, self.BAR_H),
                                 border_radius=5)
        # border
        pygame.draw.rect(screen, (200, 200, 200),
                         (x, by, self.BAR_W, self.BAR_H), 2, border_radius=5)
        # number
        hp_val = max(0, int(enemy.health)) if enemy.alive else 0
        hp_txt = self.font_tiny.render(f"{hp_val}/{ENEMY_HEALTH}",
                                       True, (255, 255, 255))
        screen.blit(hp_txt, (x - hp_txt.get_width() - 6, by + 4))

    def _draw_score(self, screen, score: int, level: int):
        cx = WIDTH // 2
        level_txt = self.font_small.render(f"LEVEL  {level + 1}", True, (255, 220, 80))
        screen.blit(level_txt, (cx - level_txt.get_width() // 2, 8))
        score_txt = self.font_small.render(f"Score: {score}", True, (200, 200, 255))
        screen.blit(score_txt, (cx - score_txt.get_width() // 2, 28))

    def _draw_fps(self, screen, fps: float):
        txt = self.font_tiny.render(f"FPS {fps:.0f}", True, (150, 150, 150))
        screen.blit(txt, (WIDTH - txt.get_width() - 4, HEIGHT - txt.get_height() - 4))

    def _draw_rl_badge(self, screen):
        badge = self.font_small.render("⚡ RL MODE", True, (80, 200, 255))
        screen.blit(badge, (WIDTH // 2 - badge.get_width() // 2, 46))

    @staticmethod
    def _health_color(ratio: float):
        if ratio > 0.6:
            return (50, 200, 80)
        if ratio > 0.3:
            return (230, 180, 20)
        return (220, 50, 50)
