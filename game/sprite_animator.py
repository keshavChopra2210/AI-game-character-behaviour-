"""
sprite_animator.py
──────────────────
Lightweight sprite-sheet loader and per-character animator for the 2D platformer.

SpriteSheet   – loads an image and slices it into frames (rows × cols grid).
               Supports an optional content_crop rect to trim transparent padding
               before scaling, so sprites render at their natural proportions.
Animation     – cycles through a row of frames at a given FPS.
Animator      – manages named Animation states, handles flipping for direction.
"""

import pygame


class SpriteSheet:
    """
    Loads a sprite-sheet PNG and extracts individual frames from it.

    Parameters
    ----------
    path         : str            – file path to the PNG.
    cols         : int            – number of columns in the sheet.
    rows         : int            – number of rows in the sheet.
    content_crop : tuple|None     – (x, y, w, h) crop box *within each frame*
                                    to cut away transparent padding before scaling.
                                    If None, the full frame area is used.
    """

    def __init__(self, path: str, cols: int, rows: int,
                 content_crop: tuple | None = None):
        # Always load with per-pixel alpha so transparent PNGs work correctly
        self._sheet = pygame.image.load(path).convert_alpha()

        self.total_w, self.total_h = self._sheet.get_size()
        self.cols = cols
        self.rows = rows
        self.fw   = self.total_w // cols   # full frame width
        self.fh   = self.total_h // rows   # full frame height

        # content_crop: (cx, cy, cw, ch) — sub-region inside each frame
        # that contains actual character pixels (strips transparent padding).
        self._crop = content_crop          # may be None

    def get_frame(self, col: int, row: int) -> pygame.Surface:
        """Return the sub-surface at grid position (col, row), cropped if set."""
        if self._crop:
            cx, cy, cw, ch = self._crop
            rect = pygame.Rect(col * self.fw + cx, row * self.fh + cy, cw, ch)
        else:
            rect = pygame.Rect(col * self.fw, row * self.fh, self.fw, self.fh)
        frame = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        frame.blit(self._sheet, (0, 0), rect)
        return frame

    def get_scaled_frame(self, col: int, row: int,
                         size: tuple) -> pygame.Surface:
        """Return a frame (cropped if configured) scaled to (width, height)."""
        return pygame.transform.scale(self.get_frame(col, row), size)


# ── Animation definition ───────────────────────────────────────────────────────

class Animation:
    """A single looping (or one-shot) animation made from sheet columns."""

    def __init__(self, sheet: SpriteSheet, row: int,
                 start_col: int, end_col: int,
                 size: tuple, fps: int = 8, loop: bool = True):
        self.frames = [
            sheet.get_scaled_frame(c, row, size)
            for c in range(start_col, end_col + 1)
        ]
        self.fps      = fps
        self.loop     = loop
        self._frame_i = 0
        self._timer   = 0

    def reset(self):
        self._frame_i = 0
        self._timer   = 0

    def update(self, game_fps: int = 60) -> pygame.Surface:
        """Advance the animation by one game frame; return current surface."""
        ticks_per_frame = max(1, game_fps // self.fps)
        self._timer += 1
        if self._timer >= ticks_per_frame:
            self._timer = 0
            if self._frame_i < len(self.frames) - 1:
                self._frame_i += 1
            elif self.loop:
                self._frame_i = 0
        return self.frames[self._frame_i]

    @property
    def current_frame(self) -> pygame.Surface:
        return self.frames[self._frame_i]

    @property
    def finished(self) -> bool:
        """True when a non-looping animation has played its last frame."""
        return (not self.loop) and self._frame_i == len(self.frames) - 1


# ── Per-character animator ─────────────────────────────────────────────────────

class Animator:
    """
    Manages a dictionary of named Animations, switching between them
    and flipping horizontally when the character faces left.
    """

    def __init__(self, animations: dict):
        """
        animations : dict[str, Animation]
        """
        self._anims   = animations
        self._current = next(iter(animations))  # default to first key

    def play(self, name: str, force: bool = False):
        """Switch to animation *name* (no-op if already playing unless force=True)."""
        if name not in self._anims:
            return
        if name != self._current or force:
            self._current = name
            self._anims[name].reset()

    def update(self, facing: int, game_fps: int = 60) -> pygame.Surface:
        """
        Advance animation; return the correctly flipped frame.
        facing: 1 = right, -1 = left
        """
        anim  = self._anims[self._current]
        frame = anim.update(game_fps)
        if facing == -1:
            frame = pygame.transform.flip(frame, True, False)
        return frame

    def is_finished(self) -> bool:
        return self._anims[self._current].finished
