"""Procedural NumPy ocean shoreline & beach renderer for waves.py."""

from types import SimpleNamespace
import math
import numpy as np

ROWS, COLS = 160, 135
SECONDS = 14.0
SAND_GLYPHS = np.frombuffer(b" .,:;~", dtype=np.uint8)


def _grid():
    y, x = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    u = x / COLS - 0.5
    v = y / ROWS - 0.5
    return u, v


def drift(t, swell=(2, 47)):
    """Compute diagonal shoreline edge and swash velocity."""
    u, v = _grid()
    phase = (2.0 * math.pi * t) / SECONDS
    ang = math.radians(swell[1])
    nx, ny = math.cos(ang), math.sin(ang)
    tx, ty = -ny, nx

    s = u * nx + v * ny
    a = u * tx + v * ty
    warp = 0.045 * np.sin(a * 9.0 + 0.4) + 0.02 * np.sin(a * 19.0)
    surge = 0.065 * np.sin(phase * swell[0] + a * 3.0)
    edge = s - (0.02 + warp + surge)
    vel = 0.065 * swell[0] * np.cos(phase * swell[0] + a * 3.0)
    return edge, vel


def beach(t, edge):
    """Render warm golden-amber stippled beach sand."""
    u, v = _grid()
    h = np.sin(u * 131.7 + v * 317.3) * 43758.5453
    fine = h - np.floor(h)
    dry = np.clip((edge - 0.01) / 0.28, 0.0, 1.0)

    vig = np.clip(1.15 - np.sqrt((u * 2.0) ** 2 + (v * 1.9) ** 2), 0.0, 1.0)
    bright = np.clip((0.25 + 0.72 * fine) * (0.45 + 0.55 * dry) * vig, 0.0, 1.0)

    rgb = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
    rgb[..., 0] = (bright * (145 + 95 * dry)).astype(np.uint8)
    rgb[..., 1] = (bright * (86 + 68 * dry)).astype(np.uint8)
    rgb[..., 2] = (bright * (30 + 34 * dry)).astype(np.uint8)

    chars = np.full((ROWS, COLS), 32, dtype=np.uint8)
    mask = (edge > 0.0) & (bright > 0.08)
    idx = np.clip((fine * len(SAND_GLYPHS)).astype(np.int32), 0, len(SAND_GLYPHS) - 1)
    chars[mask] = SAND_GLYPHS[idx[mask]]
    return chars, rgb


def sea(t, edge, vel, foam, swell=(2, 47)):
    """Render deep cyan sea swells, breaking crests, and lacy foam."""
    u, v = _grid()
    phase = (2.0 * math.pi * t) / SECONDS
    depth = np.maximum(0.0, -edge)
    ang = math.radians(swell[1])
    tx, ty = -math.sin(ang), math.cos(ang)
    along = u * tx + v * ty

    wave = np.power(0.5 + 0.5 * np.sin(depth * 28.0 + phase * swell[0] + along * 5.0), 2.2)
    lip = np.exp(-((depth - 0.02) * 30.0) ** 2)
    surf = np.clip(1.0 - depth / 0.48, 0.0, 1.0)
    foam_val = np.clip(lip * 1.2 + wave * surf * 0.85, 0.0, 1.0)

    vig = np.clip(1.15 - np.sqrt((u * 2.0) ** 2 + (v * 1.9) ** 2), 0.0, 1.0)
    bright = np.clip((0.2 + 0.5 * surf + 0.45 * foam_val) * vig, 0.0, 1.0)

    rgb = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
    rgb[..., 0] = (bright * (20 + 228 * foam_val ** 1.4)).astype(np.uint8)
    rgb[..., 1] = (bright * (115 + 140 * foam_val)).astype(np.uint8)
    rgb[..., 2] = (bright * (145 + 110 * foam_val)).astype(np.uint8)

    glyphs = np.frombuffer(foam.encode("ascii"), dtype=np.uint8)
    idx = np.clip((foam_val * (len(glyphs) - 1)).astype(np.int32), 0, len(glyphs) - 1)
    letters = np.full((ROWS, COLS), 32, dtype=np.uint8)
    mask = (edge <= 0.008) & (bright > 0.06)
    letters[mask] = glyphs[idx[mask]]

    return SimpleNamespace(letters=letters, rgb=rgb)
