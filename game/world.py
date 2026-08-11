import pygame
from config import HEIGHT, WIDTH


# ── Level layouts ─────────────────────────────────────────────────────────────
# Each level is a list of (x, y, w, h) tuples for platforms.
# ground_y is always HEIGHT - 180.

LEVEL_LAYOUTS = [
    # Level 1 — simple starter
    [
        (180,  None, 220, 30),   # y filled in relative to ground_y
        (500,  None, 220, 30),
        (850,  None, 220, 30),
    ],
    # Level 2 — tighter platforms
    [
        (100,  None, 160, 30),
        (330,  None, 160, 30),
        (560,  None, 160, 30),
        (790,  None, 160, 30),
        (1020, None, 160, 30),
    ],
    # Level 3 — multi-tier
    [
        (150,  None, 200, 30),
        (450,  None, 200, 30),
        (800,  None, 200, 30),
        (300,  None, 180, 30),
        (650,  None, 180, 30),
    ],
]

# Platform heights relative to ground_y (negative = above ground)
LEVEL_HEIGHTS = [
    [-120, -260, -120],
    [-100, -180, -260, -180, -100],
    [-120, -260, -120, -200, -310],
]


class World:
    def __init__(self, ground_tile, grass_tile, brick_tile, level: int = 0):
        self.world_width  = WIDTH
        self.ground_tile  = ground_tile
        self.grass_tile   = grass_tile
        self.brick_tile   = brick_tile
        self.ground_y     = HEIGHT - 180
        self.level        = level % len(LEVEL_LAYOUTS)
        self.platforms    = []
        self._plat_surfs  = []   # cached (brick_surf, grass_surf) per platform
        self.set_level(self.level)

    def _build_platforms(self, level_idx: int):
        layout  = LEVEL_LAYOUTS[level_idx % len(LEVEL_LAYOUTS)]
        heights = LEVEL_HEIGHTS[level_idx % len(LEVEL_HEIGHTS)]
        platforms = []
        surfs     = []
        for i, (px, _, pw, ph) in enumerate(layout):
            hy = heights[i] if i < len(heights) else -120
            rect = pygame.Rect(px, self.ground_y + hy, pw, ph)
            platforms.append(rect)
            # Pre-scale tiles once per platform (avoids scale on every draw call)
            brick_surf = pygame.transform.scale(self.brick_tile, (pw, ph))
            grass_surf = pygame.transform.scale(self.grass_tile, (pw, 22))
            surfs.append((brick_surf, grass_surf))
        return platforms, surfs

    def set_level(self, level_idx: int):
        self.level       = level_idx % len(LEVEL_LAYOUTS)
        self.platforms, self._plat_surfs = self._build_platforms(self.level)

    def draw(self, screen):
        # ── ground tiles ──────────────────────────────────────────────────────
        tile_w = self.ground_tile.get_width()
        tile_h = self.ground_tile.get_height()
        for y in range(self.ground_y, HEIGHT, tile_h):
            for x in range(0, self.world_width, tile_w):
                screen.blit(self.ground_tile, (x, y))

        # ── platform tiles (use cached surfaces) ──────────────────────────────
        for plat, (brick_surf, grass_surf) in zip(self.platforms, self._plat_surfs):
            screen.blit(brick_surf, (plat.x, plat.y))
            screen.blit(grass_surf, (plat.x, plat.y - 11))