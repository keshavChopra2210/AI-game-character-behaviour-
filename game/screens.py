import pygame
from config import WIDTH, HEIGHT

# ── Module-level font cache (initialized lazily on first draw call) ───────────
_menu_fonts    = None
_gameover_fonts = None


def _get_menu_fonts():
    global _menu_fonts
    if _menu_fonts is None:
        pygame.font.init()
        _menu_fonts = (
            pygame.font.SysFont("consolas", 72, bold=True),  # title
            pygame.font.SysFont("consolas", 26),              # sub
            pygame.font.SysFont("consolas", 18),              # small
        )
    return _menu_fonts


def _get_gameover_fonts():
    global _gameover_fonts
    if _gameover_fonts is None:
        pygame.font.init()
        _gameover_fonts = (
            pygame.font.SysFont("consolas", 64, bold=True),  # title
            pygame.font.SysFont("consolas", 28),              # sub
            pygame.font.SysFont("consolas", 20),              # small
        )
    return _gameover_fonts


def _gradient_bg(screen):
    """Dark vertical gradient background for menus."""
    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(10  + t * 20)
        g = int(10  + t * 15)
        b = int(30  + t * 40)
        pygame.draw.line(screen, (r, g, b), (0, y), (WIDTH, y))


def draw_menu(screen, rl_available: bool = False):
    """Title / main-menu screen."""
    font_title, font_sub, font_small = _get_menu_fonts()

    _gradient_bg(screen)

    # ── decorative rectangles ─────────────────────────────────────────────────
    for col, rx, ry, rw, rh in [
        ((0,  180, 80,  80),  60,  200, 80, 80),
        ((220, 50,  50, 80), WIDTH - 140, 200, 80, 80),
    ]:
        pygame.draw.rect(screen, col, (rx, ry, rw, rh), border_radius=12)
        pygame.draw.rect(screen, (255, 255, 255, 60), (rx, ry, rw, rh), 2, border_radius=12)

    # ── title ─────────────────────────────────────────────────────────────────
    title = font_title.render("PLATFORMER", True, (255, 255, 255))
    glow  = font_title.render("PLATFORMER", True, (80, 160, 255))
    # fake glow: draw offset copies
    for ox, oy in [(-2, -2), (2, -2), (-2, 2), (2, 2)]:
        screen.blit(glow, (WIDTH // 2 - glow.get_width() // 2 + ox,
                           HEIGHT // 2 - 180 + oy))
    screen.blit(title, (WIDTH // 2 - title.get_width() // 2, HEIGHT // 2 - 180))

    sub = font_sub.render("RL-Ready Edition", True, (80, 200, 255))
    screen.blit(sub, (WIDTH // 2 - sub.get_width() // 2, HEIGHT // 2 - 100))

    # ── controls hint ─────────────────────────────────────────────────────────
    controls = [
        ("A / D",  "Move Left / Right"),
        ("W",      "Jump"),
        ("SPACE",  "Attack"),
        ("ESC",    "Menu"),
    ]
    cy = HEIGHT // 2 - 30
    for key, desc in controls:
        key_surf  = font_small.render(f"[{key}]", True, (255, 220, 80))
        desc_surf = font_small.render(f"  {desc}", True, (200, 200, 200))
        kx = WIDTH // 2 - 180
        screen.blit(key_surf,  (kx, cy))
        screen.blit(desc_surf, (kx + key_surf.get_width(), cy))
        cy += 30

    # ── prompt ────────────────────────────────────────────────────────────────
    prompt = font_sub.render("Press  ENTER  to Play", True, (255, 255, 255))
    screen.blit(prompt, (WIDTH // 2 - prompt.get_width() // 2, HEIGHT // 2 + 160))

    if rl_available:
        rl_hint = font_small.render("Press  R  for RL Agent Mode", True, (80, 200, 255))
        screen.blit(rl_hint, (WIDTH // 2 - rl_hint.get_width() // 2, HEIGHT // 2 + 200))


def draw_game_over(screen, player_won: bool, score: int):
    """Game-over / win screen."""
    font_title, font_sub, font_small = _get_gameover_fonts()

    _gradient_bg(screen)

    # ── result ────────────────────────────────────────────────────────────────
    if player_won:
        result_text  = "YOU  WIN!"
        result_color = (80, 255, 120)
        detail       = "Enemy defeated!"
    else:
        result_text  = "GAME OVER"
        result_color = (255, 60, 60)
        detail       = "You were defeated."

    title = font_title.render(result_text, True, result_color)
    screen.blit(title, (WIDTH // 2 - title.get_width() // 2, HEIGHT // 2 - 160))

    det = font_sub.render(detail, True, (200, 200, 200))
    screen.blit(det, (WIDTH // 2 - det.get_width() // 2, HEIGHT // 2 - 80))

    score_txt = font_sub.render(f"Score:  {score}", True, (255, 220, 80))
    screen.blit(score_txt, (WIDTH // 2 - score_txt.get_width() // 2, HEIGHT // 2 - 20))

    # ── prompts ───────────────────────────────────────────────────────────────
    restart = font_small.render("Press  R  to Restart", True, (255, 255, 255))
    menu    = font_small.render("Press  ESC  for Menu", True, (180, 180, 180))
    screen.blit(restart, (WIDTH // 2 - restart.get_width() // 2, HEIGHT // 2 + 80))
    screen.blit(menu,    (WIDTH // 2 - menu.get_width() // 2,    HEIGHT // 2 + 120))
