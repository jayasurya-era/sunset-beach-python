"""
Golden Hour Beach — 100% Pure Python Procedural Cinema Art
A peaceful, Makoto Shinkai-inspired animated evening sunset beach with:
  • Volumetric sunbeams (god rays) fanning through glowing sunset clouds
  • Huge radiant setting sun with atmospheric corona & twilight stars
  • Perspective rolling ocean waves with sparkling diamond sunpath reflection
  • Organic curving lacy foam rushing onto glossy wet mirror sand
  • Graceful arching twin coconut palms with feathery wind-swaying fronds
  • Distant sailboat with a warm glowing lantern gliding along the horizon
  • Gliding seagulls & soft floating golden evening bokeh mist
  • 4 live evening moods (1-4 / Right Click) + interactive water ripples (Click/Drag)

Controls:
  1 - 4 / Right Click : Switch Evening Mood (Golden Hour, Shinkai Rose, Tropical Coral, Moonlit Blue)
  Left Click / Drag   : Create gentle expanding sunset water ripples
  F                   : Toggle Fullscreen
  Space               : Pause / Resume
  S                   : Save HD PNG Wallpaper
  Esc / Q             : Quit
"""

import math
import os
import time
import numpy as np
import cv2
import pygame

# ---------------------------------------------------------------------------
# Internal Shader Resolution (smooth & super fast 30-60 FPS on CPU)
# ---------------------------------------------------------------------------
SH_W, SH_H = 480, 270
WIN_W, WIN_H = 960, 540  # Crisp 16:9 widescreen (fits 1366x768 laptop cleanly)
FPS = 60
LOOP_SECONDS = 20.0

# ---------------------------------------------------------------------------
# 4 Cinematic Evening Moods (RGB float32 0..255)
# ---------------------------------------------------------------------------
MOODS = [
    {
        "name": "Golden Hour",
        "sky_top": np.array([28, 30, 82], dtype=np.float32),
        "sky_upper": np.array([112, 54, 114], dtype=np.float32),
        "sky_mid": np.array([224, 96, 88], dtype=np.float32),
        "sky_low": np.array([255, 168, 86], dtype=np.float32),
        "sky_horizon": np.array([255, 224, 148], dtype=np.float32),
        "cloud_dark": np.array([104, 48, 86], dtype=np.float32),
        "cloud_lit": np.array([255, 206, 138], dtype=np.float32),
        "sun_core": np.array([255, 252, 232], dtype=np.float32),
        "sun_glow": np.array([255, 168, 66], dtype=np.float32),
        "sea_far": np.array([68, 52, 108], dtype=np.float32),
        "sea_mid": np.array([34, 72, 108], dtype=np.float32),
        "sea_near": np.array([18, 58, 78], dtype=np.float32),
        "foam": np.array([255, 236, 214], dtype=np.float32),
        "sand_wet": np.array([106, 64, 52], dtype=np.float32),
        "sand_dry": np.array([56, 32, 26], dtype=np.float32),
        "sil": np.array([20, 12, 26], dtype=np.float32),
        "bokeh": np.array([255, 218, 138], dtype=np.float32),
    },
    {
        "name": "Shinkai Rose",
        "sky_top": np.array([24, 24, 88], dtype=np.float32),
        "sky_upper": np.array([98, 58, 148], dtype=np.float32),
        "sky_mid": np.array([224, 106, 152], dtype=np.float32),
        "sky_low": np.array([255, 166, 168], dtype=np.float32),
        "sky_horizon": np.array([255, 224, 198], dtype=np.float32),
        "cloud_dark": np.array([92, 48, 114], dtype=np.float32),
        "cloud_lit": np.array([255, 206, 208], dtype=np.float32),
        "sun_core": np.array([255, 248, 240], dtype=np.float32),
        "sun_glow": np.array([255, 148, 154], dtype=np.float32),
        "sea_far": np.array([76, 56, 124], dtype=np.float32),
        "sea_mid": np.array([48, 66, 118], dtype=np.float32),
        "sea_near": np.array([24, 48, 84], dtype=np.float32),
        "foam": np.array([255, 234, 238], dtype=np.float32),
        "sand_wet": np.array([98, 58, 74], dtype=np.float32),
        "sand_dry": np.array([50, 28, 38], dtype=np.float32),
        "sil": np.array([18, 12, 32], dtype=np.float32),
        "bokeh": np.array([255, 206, 214], dtype=np.float32),
    },
    {
        "name": "Tropical Coral",
        "sky_top": np.array([16, 48, 92], dtype=np.float32),
        "sky_upper": np.array([62, 112, 142], dtype=np.float32),
        "sky_mid": np.array([242, 124, 108], dtype=np.float32),
        "sky_low": np.array([255, 178, 118], dtype=np.float32),
        "sky_horizon": np.array([255, 234, 182], dtype=np.float32),
        "cloud_dark": np.array([112, 74, 96], dtype=np.float32),
        "cloud_lit": np.array([255, 220, 176], dtype=np.float32),
        "sun_core": np.array([255, 254, 236], dtype=np.float32),
        "sun_glow": np.array([255, 162, 102], dtype=np.float32),
        "sea_far": np.array([34, 108, 134], dtype=np.float32),
        "sea_mid": np.array([18, 136, 146], dtype=np.float32),
        "sea_near": np.array([14, 98, 104], dtype=np.float32),
        "foam": np.array([248, 252, 246], dtype=np.float32),
        "sand_wet": np.array([128, 92, 68], dtype=np.float32),
        "sand_dry": np.array([72, 48, 34], dtype=np.float32),
        "sil": np.array([14, 22, 30], dtype=np.float32),
        "bokeh": np.array([255, 232, 168], dtype=np.float32),
    },
    {
        "name": "Moonlit Blue",
        "sky_top": np.array([6, 12, 34], dtype=np.float32),
        "sky_upper": np.array([16, 34, 78], dtype=np.float32),
        "sky_mid": np.array([38, 72, 132], dtype=np.float32),
        "sky_low": np.array([88, 128, 178], dtype=np.float32),
        "sky_horizon": np.array([178, 206, 236], dtype=np.float32),
        "cloud_dark": np.array([18, 32, 62], dtype=np.float32),
        "cloud_lit": np.array([188, 212, 242], dtype=np.float32),
        "sun_core": np.array([246, 250, 255], dtype=np.float32),
        "sun_glow": np.array([138, 192, 255], dtype=np.float32),
        "sea_far": np.array([16, 38, 78], dtype=np.float32),
        "sea_mid": np.array([12, 52, 92], dtype=np.float32),
        "sea_near": np.array([8, 34, 58], dtype=np.float32),
        "foam": np.array([224, 240, 255], dtype=np.float32),
        "sand_wet": np.array([48, 62, 86], dtype=np.float32),
        "sand_dry": np.array([22, 28, 42], dtype=np.float32),
        "sil": np.array([6, 10, 20], dtype=np.float32),
        "bokeh": np.array([178, 224, 255], dtype=np.float32),
    },
]


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def draw_palm(canvas, base_xy, crown_xy, scale, sway, color):
    """Draw a super clean, graceful arching coconut palm tree with feathery fronds."""
    bx, by = base_xy
    cx = crown_xy[0] + int(sway * 10 * scale)
    cy = crown_xy[1] + int(abs(sway) * 2 * scale)

    # Curved segmented trunk tapering smoothly upward
    steps = 28
    for i in range(steps):
        t0 = i / steps
        t1 = (i + 1) / steps
        # Bezier curve control point leans gently outward
        ctrl_x = (bx + cx) * 0.5 + 34 * scale
        ctrl_y = (by + cy) * 0.5 - 12 * scale
        p0x = (1 - t0) ** 2 * bx + 2 * (1 - t0) * t0 * ctrl_x + t0 ** 2 * cx
        p0y = (1 - t0) ** 2 * by + 2 * (1 - t0) * t0 * ctrl_y + t0 ** 2 * cy
        p1x = (1 - t1) ** 2 * bx + 2 * (1 - t1) * t1 * ctrl_x + t1 ** 2 * cx
        p1y = (1 - t1) ** 2 * by + 2 * (1 - t1) * t1 * ctrl_y + t1 ** 2 * cy
        thickness = max(2, int((15 - 8.5 * t0) * scale))
        cv2.line(canvas, (int(p0x), int(p0y)), (int(p1x), int(p1y)), color, thickness, lineType=cv2.LINE_AA)

    # Small coconuts clustered beneath crown
    for ox, oy in [(-5, 6), (5, 7), (0, 10)]:
        cv2.circle(canvas, (cx + int(ox * scale), cy + int(oy * scale)), max(2, int(4.5 * scale)), color, -1, cv2.LINE_AA)

    # 8 sweeping feathery arching palm fronds
    fronds = [
        (-2.65, 118, 62),
        (-2.15, 134, 52),
        (-1.62, 112, 34),
        (-1.05, 132, 46),
        (-0.48, 126, 60),
        (0.05, 104, 64),
        (2.85, 106, 68),
        (2.42, 92, 62),
    ]
    for idx, (ang, length, droop) in enumerate(fronds):
        a = ang + sway * (0.055 + 0.025 * math.sin(idx * 1.3))
        dx, dy = math.cos(a), math.sin(a)
        segs = 22
        prev_pt = (cx, cy)
        for s in range(1, segs + 1):
            st = s / segs
            fx = cx + dx * length * scale * st
            fy = cy + dy * length * scale * st + droop * scale * (st ** 2.05)
            pt = (int(fx), int(fy))
            stem_w = max(1, int((3.5 - 2.4 * st) * scale))
            cv2.line(canvas, prev_pt, pt, color, stem_w, lineType=cv2.LINE_AA)

            # Feathery drooping leaflets along each frond
            if st > 0.14:
                leaf_len = (24.0 * math.sin(st * math.pi) + 4.0) * scale
                # Leaflet angles drop naturally downward from frond spine
                ang_leaf = math.atan2(fy - prev_pt[1], fx - prev_pt[0])
                lx1 = fx + math.cos(ang_leaf + 1.15) * leaf_len
                ly1 = fy + math.sin(ang_leaf + 1.15) * leaf_len + leaf_len * 0.28
                lx2 = fx + math.cos(ang_leaf - 0.95) * (leaf_len * 0.48)
                ly2 = fy + math.sin(ang_leaf - 0.95) * (leaf_len * 0.48)
                lw = max(1, int(2.2 * scale))
                cv2.line(canvas, pt, (int(lx1), int(ly1)), color, lw, cv2.LINE_AA)
                if st < 0.85:
                    cv2.line(canvas, pt, (int(lx2), int(ly2)), color, lw, cv2.LINE_AA)
            prev_pt = pt


def draw_sailboat(canvas, x, y, scale, bob, sil_col, lantern_col):
    """Distant peaceful sailboat silhouette with a tiny glowing lantern."""
    iy = int(y + bob)
    ix = int(x)
    # Hull
    hull = np.array([
        [ix - int(18 * scale), iy],
        [ix + int(20 * scale), iy],
        [ix + int(14 * scale), iy + int(7 * scale)],
        [ix - int(14 * scale), iy + int(7 * scale)],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [hull], sil_col, lineType=cv2.LINE_AA)
    # Main sail
    sail1 = np.array([
        [ix - int(1 * scale), iy - int(34 * scale)],
        [ix - int(1 * scale), iy - int(2 * scale)],
        [ix - int(15 * scale), iy - int(2 * scale)],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [sail1], sil_col, lineType=cv2.LINE_AA)
    # Jib sail
    sail2 = np.array([
        [ix + int(2 * scale), iy - int(26 * scale)],
        [ix + int(2 * scale), iy - int(2 * scale)],
        [ix + int(14 * scale), iy - int(2 * scale)],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [sail2], sil_col, lineType=cv2.LINE_AA)
    # Warm cabin lantern
    cv2.circle(canvas, (ix + int(2 * scale), iy - int(2 * scale)), max(2, int(2.5 * scale)), lantern_col, -1, cv2.LINE_AA)


def draw_seagull(canvas, x, y, span, flap, color):
    """Graceful curved silhouette seagull."""
    ix, iy = int(x), int(y)
    lift = int(math.sin(flap) * span * 0.42)
    pts_l = np.array([
        [ix, iy],
        [ix - int(span * 0.5), iy - int(span * 0.28) - lift],
        [ix - int(span), iy + int(span * 0.08) - lift],
    ], dtype=np.int32)
    pts_r = np.array([
        [ix, iy],
        [ix + int(span * 0.5), iy - int(span * 0.28) - lift],
        [ix + int(span), iy + int(span * 0.08) - lift],
    ], dtype=np.int32)
    cv2.polylines(canvas, [pts_l, pts_r], False, color, 2, lineType=cv2.LINE_AA)


def main():
    os.environ["SDL_VIDEO_CENTERED"] = "1"
    pygame.init()
    pygame.display.set_caption("Golden Hour Beach — Pure Python Cinema")
    screen = pygame.display.set_mode((WIN_W, WIN_H), pygame.DOUBLEBUF)
    clock = pygame.time.Clock()
    pygame.event.pump()

    # Normalized shader coordinate grid (SH_H, SH_W)
    yy, xx = np.mgrid[0:SH_H, 0:SH_W].astype(np.float32)
    u = (xx + 0.5) / SH_W
    v = (yy + 0.5) / SH_H
    aspect = SH_W / SH_H

    horizon_v = 0.505
    sun_u, sun_v = 0.42, 0.455
    sun_dx = (u - sun_u) * aspect
    sun_dy = v - sun_v
    sun_dist = np.sqrt(sun_dx ** 2 + sun_dy ** 2)
    sun_angle = np.arctan2(sun_dy, sun_dx)

    # Precomputed silky fBm noise field for clouds & ocean glitter
    rng = np.random.default_rng(2026)
    noise_base = rng.random((SH_H // 2, SH_W // 2), dtype=np.float32)
    noise_smooth = cv2.GaussianBlur(cv2.resize(noise_base, (SH_W, SH_H), interpolation=cv2.INTER_LINEAR), (0, 0), sigmaX=3.2)
    sand_tex = cv2.GaussianBlur(rng.random((SH_H, SH_W), dtype=np.float32), (0, 0), sigmaX=0.8)
    star_rand = rng.random((SH_H, SH_W), dtype=np.float32)
    star_phase = rng.random((SH_H, SH_W), dtype=np.float32) * (2.0 * math.pi)

    # Floating golden bokeh / evening sea-mist particles
    bokeh_pts = [
        [rng.random(), 0.35 + rng.random() * 0.62, 0.008 + rng.random() * 0.012, rng.random() * 6.28, 3 + int(rng.random() * 7)]
        for _ in range(18)
    ]

    # Seagull flock
    birds = [
        (0.16, 0.22, 0.018, 9.0, 0.0),
        (0.21, 0.25, 0.017, 7.5, 1.3),
        (0.26, 0.19, 0.020, 8.5, 2.5),
        (0.56, 0.26, 0.015, 7.0, 0.8),
        (0.61, 0.22, 0.016, 6.2, 3.2),
    ]

    ripples = []
    mood_idx = 0
    paused = False
    fullscreen = False
    sim_t = 2.5
    pointer_down = False
    last_rip = 0.0
    hint_until = time.perf_counter() + 4.8
    toast_text = ""
    toast_until = 0.0

    hud_font = pygame.font.SysFont("consolas", 15, bold=True)
    omega = 2.0 * math.pi / LOOP_SECONDS
    prev_wall = time.perf_counter()

    def show_toast(msg):
        nonlocal toast_text, toast_until
        toast_text = msg
        toast_until = time.perf_counter() + 1.8

    def add_ripple(pos):
        sw, sh = screen.get_size()
        ru = pos[0] / max(1, sw)
        rv = pos[1] / max(1, sh)
        if rv > horizon_v:
            ripples.append((ru, rv, sim_t))
            if len(ripples) > 8:
                ripples.pop(0)

    running = True
    while running:
        now_wall = time.perf_counter()
        dt = min(0.05, now_wall - prev_wall)
        prev_wall = now_wall

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    show_toast("Paused" if paused else "Playing")
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    screen = pygame.display.set_mode(
                        (0, 0) if fullscreen else (WIN_W, WIN_H),
                        (pygame.FULLSCREEN | pygame.DOUBLEBUF) if fullscreen else pygame.DOUBLEBUF,
                    )
                elif event.key == pygame.K_s:
                    fname = f"golden_hour_beach_{int(time.time())}.png"
                    pygame.image.save(screen, fname)
                    show_toast(f"Saved {fname}")
                elif pygame.K_1 <= event.key <= pygame.K_4:
                    mood_idx = event.key - pygame.K_1
                    show_toast(MOODS[mood_idx]["name"])
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    pointer_down = True
                    add_ripple(event.pos)
                    last_rip = now_wall
                elif event.button == 3:
                    mood_idx = (mood_idx + 1) % len(MOODS)
                    show_toast(MOODS[mood_idx]["name"])
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                pointer_down = False
            elif event.type == pygame.MOUSEMOTION and pointer_down:
                if now_wall - last_rip > 0.08:
                    add_ripple(event.pos)
                    last_rip = now_wall

        if not paused:
            sim_t += dt

        ripples = [rp for rp in ripples if (sim_t - rp[2]) < 4.0]
        phase = sim_t * omega
        mood = MOODS[mood_idx]

        # -------------------------------------------------------------------
        # 1. MAKOTO SHINKAI SUNSET SKY + VOLUMETRIC GOD RAYS + FLUFFY CLOUDS
        # -------------------------------------------------------------------
        sky_t = np.clip(v / horizon_v, 0.0, 1.0)
        s1 = smoothstep(0.0, 0.28, sky_t)[..., None]
        s2 = smoothstep(0.22, 0.58, sky_t)[..., None]
        s3 = smoothstep(0.50, 0.84, sky_t)[..., None]
        s4 = smoothstep(0.76, 1.0, sky_t)[..., None]

        sky = mood["sky_top"] * (1 - s1) + mood["sky_upper"] * s1
        sky = sky * (1 - s2) + mood["sky_mid"] * s2
        sky = sky * (1 - s3) + mood["sky_low"] * s3
        sky = sky * (1 - s4) + mood["sky_horizon"] * s4

        # Subtle delicate twilight stars emerging near upper sky
        twinkle = 0.35 + 0.65 * np.power(0.5 + 0.5 * np.sin(sim_t * 2.2 + star_phase), 2.5)
        is_star = (v < 0.24) & (star_rand > 0.9965)
        star_alpha = smoothstep(0.24, 0.04, v) * twinkle
        sky = np.where(is_star[..., None], sky + np.array([255, 250, 240], dtype=np.float32) * star_alpha[..., None] * 0.9, sky)

        # Soft Volumetric God Rays (sunbeams fanning diagonally across sky!)
        rays = (
            np.power(0.5 + 0.5 * np.sin(sun_angle * 11.0 + math.sin(phase) * 0.35), 4.0) * 0.55
            + np.power(0.5 + 0.5 * np.cos(sun_angle * 7.0 - phase * 0.4), 5.0) * 0.45
        )
        ray_fade = np.exp(-sun_dist * 1.45) * smoothstep(horizon_v, horizon_v - 0.14, v)
        sky += mood["sun_glow"] * (rays * ray_fade * 0.32)[..., None]

        # Huge glowing setting sun + layered atmospheric corona
        sun_disk = smoothstep(0.118, 0.106, sun_dist)
        sun_halo = np.exp(-sun_dist * 4.2) * 0.92 + np.exp(-sun_dist * 1.6) * 0.34
        sky += mood["sun_glow"] * sun_halo[..., None] * 0.72
        sky = sky * (1 - sun_disk[..., None]) + mood["sun_core"] * sun_disk[..., None]

        # Painterly drifting sunset clouds lit warmly from underneath
        cu = u * 4.4 + sim_t * 0.011
        cv_n = v * 9.5
        c_shape = (
            0.50 * np.sin(cu * 1.3 + np.sin(cv_n * 0.8 + 0.4) * 1.1)
            + 0.28 * np.sin(cu * 2.9 - cv_n * 1.6 + 1.2)
            + 0.22 * np.cos(cu * 5.2 + cv_n * 2.4 - 0.5)
            + 0.28 * (noise_smooth - 0.5)
        )
        cloud_alpha = smoothstep(0.12, 0.62, c_shape) * smoothstep(0.02, 0.12, v) * smoothstep(horizon_v - 0.02, horizon_v - 0.18, v)
        # Warm rim light along cloud undersides facing the glowing sun
        rim = np.clip(np.exp(-sun_dist * 1.55) * 0.95 + smoothstep(0.10, 0.42, v) * 0.55, 0.0, 1.0)
        c_col = mood["cloud_dark"] * (1 - rim[..., None]) + mood["cloud_lit"] * rim[..., None]
        sky = sky * (1 - cloud_alpha[..., None] * 0.74) + c_col * (cloud_alpha[..., None] * 0.74)

        # Gentle golden horizon haze
        haze = np.exp(-((v - horizon_v) * 18.0) ** 2) * 0.45
        sky += mood["sky_horizon"] * haze[..., None]

        # -------------------------------------------------------------------
        # 2. PERSPECTIVE ROLLING OCEAN + SPARKLING SUNPATH + LACY FOAM
        # -------------------------------------------------------------------
        shore_base = 0.785 + 0.036 * np.sin(u * math.pi * 1.18 - 0.35)
        surge = 0.024 * np.sin(phase * 2.0 + u * 5.2) + 0.011 * np.sin(phase * 4.0 + u * 9.0)
        shore_v = shore_base + surge

        sea_t = np.clip((v - horizon_v) / np.maximum(0.04, shore_v - horizon_v), 0.0, 1.0)
        persp = 1.0 / (0.12 + (1.0 - sea_t) * 1.95)

        # Natural rolling horizontal waves with organic curve
        w1 = np.sin(persp * 2.35 - phase * 2.0 + 0.55 * np.sin(u * 9.0 + phase * 0.6))
        w2 = np.sin(persp * 5.8 - phase * 3.4 + u * 18.0 + 0.4 * np.cos(u * 7.0))
        wave_crest = np.power(0.5 + 0.5 * w1, 2.4)
        ripple_tex = 0.5 + 0.5 * w2

        # Interactive user water ripples
        user_rip = np.zeros((SH_H, SH_W), dtype=np.float32)
        for ru, rv, born in ripples:
            age = sim_t - born
            d = np.sqrt(((u - ru) * aspect) ** 2 + ((v - rv) * 2.0) ** 2)
            ring = np.exp(-((d - age * 0.24) * 34.0) ** 2) * math.exp(-age * 1.1)
            user_rip += ring

        # Sea base gradient blending horizon reflection -> deeper mid -> rich coastal water
        st1 = smoothstep(0.0, 0.52, sea_t)[..., None]
        st2 = smoothstep(0.42, 1.0, sea_t)[..., None]
        sea = mood["sea_far"] * (1 - st1) + mood["sea_mid"] * st1
        sea = sea * (1 - st2) + mood["sea_near"] * st2

        # Sky Fresnel sheen reflected off the rolling swells
        fresnel = np.clip((0.35 + 0.55 * (1 - sea_t)) * (0.45 + 0.55 * ripple_tex), 0.0, 0.85)[..., None]
        sea = sea * (1 - fresnel * 0.52) + mood["sky_horizon"] * (fresnel * 0.34) + mood["sky_mid"] * (fresnel * 0.18)

        # Wide shimmering diamond sunpath reflection!
        path_w = 0.048 + 0.22 * sea_t
        dx_p = np.abs(u - sun_u + 0.012 * np.sin(v * 42.0 + phase * 3.0))
        spark_wave = np.power(0.5 + 0.5 * np.sin(v * 115.0 + phase * 5.0 + noise_smooth * 12.0), 3.0)
        sunpath = np.exp(-((dx_p / path_w) ** 2)) * (0.42 + 1.15 * spark_wave * (0.55 + 0.45 * ripple_tex))
        path_col = mood["sun_glow"] * 0.45 + mood["sun_core"] * 0.55
        sea += path_col * (sunpath * 0.92)[..., None]

        # Organic breaking wave foam lines rushing onto the beach!
        d_shore = np.maximum(0.0, shore_v - v)
        lace = np.clip(0.55 + 0.45 * np.sin(u * 42.0 + phase * 1.5 + noise_smooth * 8.0), 0.0, 1.0)
        lip = np.exp(-((d_shore - 0.008) * 78.0) ** 2) * (0.70 + 0.30 * lace)
        roller1 = np.exp(-((d_shore - 0.056 - 0.016 * np.sin(phase * 2.0 + u * 6.0)) * 46.0) ** 2) * smoothstep(0.24, 0.88, wave_crest + 0.28 * lace)
        roller2 = np.exp(-((d_shore - 0.118 - 0.022 * np.cos(phase * 1.8 + u * 5.0)) * 42.0) ** 2) * smoothstep(0.32, 0.90, wave_crest + 0.22) * 0.65
        foam = np.clip(lip * 1.15 + roller1 * 0.92 + roller2 + user_rip * 0.95, 0.0, 1.0)
        sea = sea * (1 - foam[..., None] * 0.88) + mood["foam"] * (foam[..., None] * 0.88)

        # -------------------------------------------------------------------
        # 3. GLOSSY WET MIRROR SAND + WARM FOREGROUND BEACH
        # -------------------------------------------------------------------
        sand_t = np.clip((v - shore_v) / np.maximum(0.04, 1.0 - shore_v), 0.0, 1.0)
        wet = np.exp(-sand_t * 4.2)
        sand = mood["sand_dry"] * (1 - wet[..., None]) + mood["sand_wet"] * wet[..., None]

        # Real warm mirror reflection of setting sun & sunset sky on wet shoreline!
        wet_mirror = wet * np.exp(-((np.abs(u - sun_u) / 0.24) ** 2)) * 0.72
        sand += mood["sun_glow"] * (wet_mirror * 0.65)[..., None] + mood["sky_horizon"] * (wet_mirror * 0.35)[..., None]
        # Subtle fine sand texture & delicate sparkle
        sand *= (0.86 + 0.28 * sand_tex[..., None])
        # Soft receding white foam edge
        edge_foam = np.exp(-((v - shore_v) * 85.0) ** 2) * 0.88
        sand = sand * (1 - edge_foam[..., None]) + mood["foam"] * (edge_foam[..., None])

        # Composite Sky + Ocean + Beach cleanly with soft anti-aliased horizon
        h_blend = smoothstep(horizon_v - 0.004, horizon_v + 0.006, v)[..., None]
        s_blend = smoothstep(shore_v - 0.004, shore_v + 0.004, v)[..., None]
        img = sky * (1 - h_blend) + sea * h_blend
        img = img * (1 - s_blend) + sand * s_blend
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)

        # Upscale smoothly to crisp HD widescreen (960x540)
        hd = cv2.resize(img_u8, (WIN_W, WIN_H), interpolation=cv2.INTER_CUBIC)

        # Draw crisp vector storytelling silhouettes at full HD resolution!
        sil_col = tuple(int(c) for c in mood["sil"])
        lantern_col = tuple(int(c) for c in mood["sun_core"])

        # Distant gliding sailboat resting naturally on the sunset horizon line
        boat_x = ((0.64 + sim_t * 0.006) % 0.92 + 0.04) * WIN_W
        boat_y = (horizon_v + 0.007) * WIN_H
        draw_sailboat(hd, boat_x, boat_y, 0.85, math.sin(phase * 2.5) * 1.4, sil_col, lantern_col)

        # Gliding seagulls across the golden sunbeams
        for bu, bv, bspd, bspan, bph in birds:
            bx = ((bu + sim_t * bspd) % 1.12 - 0.06) * WIN_W
            by = (bv + math.sin(sim_t * 1.6 + bph) * 0.012) * WIN_H
            draw_seagull(hd, bx, by, bspan, sim_t * 4.8 + bph, sil_col)

        # Iconic twin arching coconut palms framing the right side
        sway = math.sin(phase * 1.2) * 0.72 + math.sin(phase * 2.4 + 0.9) * 0.28
        draw_palm(hd, (int(WIN_W * 0.95), WIN_H + 10), (int(WIN_W * 0.81), int(WIN_H * 0.22)), 1.08, sway, sil_col)
        draw_palm(hd, (int(WIN_W * 1.02), WIN_H + 12), (int(WIN_W * 0.90), int(WIN_H * 0.36)), 0.78, sway * 0.85 + 0.12, sil_col)

        # Soft dreamy golden-hour cinema bloom
        glow_small = cv2.resize(hd, (WIN_W // 4, WIN_H // 4), interpolation=cv2.INTER_AREA)
        glow_blur = cv2.GaussianBlur(glow_small, (0, 0), sigmaX=5.2)
        bloom = cv2.resize(glow_blur, (WIN_W, WIN_H), interpolation=cv2.INTER_LINEAR)
        final_hd = cv2.addWeighted(hd, 0.92, bloom, 0.34, 0)

        # Floating soft golden evening bokeh dust motes
        bokeh_layer = np.zeros_like(final_hd)
        b_col = tuple(int(c) for c in mood["bokeh"])
        for bp in bokeh_pts:
            bx = int(((bp[0] + math.sin(sim_t * 0.4 + bp[3]) * 0.03) % 1.0) * WIN_W)
            by = int(((bp[1] - sim_t * bp[2]) % 0.85 + 0.10) * WIN_H)
            pulse = 0.22 + 0.28 * (0.5 + 0.5 * math.sin(sim_t * 1.8 + bp[3]))
            cv2.circle(bokeh_layer, (bx, by), bp[4], tuple(int(c * pulse) for c in b_col), -1, cv2.LINE_AA)
        bokeh_layer = cv2.GaussianBlur(bokeh_layer, (0, 0), sigmaX=2.2)
        final_hd = cv2.add(final_hd, bokeh_layer)

        # Present cleanly to Pygame window
        surf = pygame.surfarray.make_surface(final_hd.transpose(1, 0, 2))
        sw, sh = screen.get_size()
        if (sw, sh) != (WIN_W, WIN_H):
            surf = pygame.transform.smoothscale(surf, (sw, sh))
        screen.blit(surf, (0, 0))

        # Minimal auto-fading hint
        if now_wall < hint_until:
            alpha = int(255 * min(1.0, (hint_until - now_wall) / 1.2))
            hint = hud_font.render("1-4 Moods · Click Water Ripple · F Fullscreen · S Save", True, (255, 240, 222))
            hint.set_alpha(alpha)
            screen.blit(hint, (18, sh - 28))
        elif now_wall < toast_until and toast_text:
            alpha = int(255 * min(1.0, (toast_until - now_wall) / 0.4))
            t_surf = hud_font.render(toast_text, True, (255, 245, 232))
            t_surf.set_alpha(alpha)
            screen.blit(t_surf, (18, sh - 28))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
