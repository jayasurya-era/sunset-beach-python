"""
Generate a 1080x1920 (9:16) watermark-free Instagram Reel MP4:
  • Top    : Animated Makoto Shinkai Golden Hour Sunset Beach (pure Python shader)
  • Bottom : macOS-style live-typing Python code editor (sunset_beach.py)
  • Audio  : Soft synthesized ocean waves + evening breeze (copyright-free)
  • Output : sunset_beach_reel.mp4 (H.264, yuv420p, 30 FPS, 15 seconds)
"""

import math
import os
import re
import subprocess
import numpy as np
import cv2
import pygame
import wave

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_MP4 = os.path.join(OUT_DIR, "sunset_beach_reel.mp4")
OUT_WAV = os.path.join(OUT_DIR, "_ocean_audio.wav")

REEL_W, REEL_H = 1080, 1920
FPS = 30
SECONDS = 15
TOTAL_FRAMES = FPS * SECONDS

# Layout geometry (clean balanced 9:16 split on pure black)
PAD_X = 36
TOP_Y = 48
ART_W = REEL_W - PAD_X * 2       # 1008
ART_H = 1210
ART_X = PAD_X

CODE_Y = TOP_Y + ART_H + 34      # 1292
CODE_W = ART_W                   # 1008
CODE_H = REEL_H - CODE_Y - 48    # 580
CODE_X = PAD_X

# Shader internal resolution (crisp & fast)
SH_W, SH_H = 504, 605

# Clean, readable Python code shown live-typing in the bottom macOS editor
CODE_LINES = [
    "import numpy as np",
    "from ocean import sky, waves, shore",
    "",
    "FPS = 30",
    "SECONDS = 15",
    "SIZE = (1080, 1920)",
    "HORIZON = 0.52",
    "",
    "def sunset_beach(t):",
    "    sun = glow(0.42, 0.46 - t * 0.002)",
    "    clouds = drift(t, sun, warmth=0.92)",
    "    scene = sky(sun, clouds, rays=True)",
    "    sea = waves(t, sun, horizon=HORIZON)",
    "    beach = shore(t, mirror=sea)",
    "    return bloom(scene, sea, beach)",
]

# Syntax highlighting colors (RGB, OneDark Pro inspired)
COL_KW = (198, 120, 221)      # purple: import, from, def, return
COL_CONST = (86, 182, 194)    # cyan: FPS, SECONDS, SIZE, HORIZON
COL_NUM = (209, 154, 102)     # gold: numbers
COL_STR = (232, 181, 149)     # peach: strings
COL_FN = (229, 192, 123)      # warm yellow: function names
COL_ID = (118, 184, 248)      # soft blue: identifiers
COL_OP = (176, 184, 198)      # light gray: operators & punctuation
COL_LN = (88, 96, 110)        # muted line numbers

TOKEN_RE = re.compile(
    r'("[^"]*")'
    r'|\b(import|from|def|return|as|True|False)\b'
    r'|\b(FPS|SECONDS|SIZE|HORIZON)\b'
    r'|\b(\d+(?:\.\d+)?)\b'
    r'|\b(sunset_beach|glow|drift|sky|waves|shore|bloom)\b'
    r'|([=,:()[\]+*/-]+)'
)


def tokenize_line(text):
    tokens = []
    last = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > last:
            tokens.append((text[last:m.start()], COL_ID))
        if m.group(1):
            tokens.append((m.group(1), COL_STR))
        elif m.group(2):
            tokens.append((m.group(2), COL_KW))
        elif m.group(3):
            tokens.append((m.group(3), COL_CONST))
        elif m.group(4):
            tokens.append((m.group(4), COL_NUM))
        elif m.group(5):
            tokens.append((m.group(5), COL_FN))
        elif m.group(6):
            tokens.append((m.group(6), COL_OP))
        last = m.end()
    if last < len(text):
        tokens.append((text[last:], COL_ID))
    return tokens


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_rounded_mask(w, h, r):
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in [(r, r), (w - r, r), (r, h - r), (w - r, h - r)]:
        cv2.circle(mask, (cx, cy), r, 255, -1, lineType=cv2.LINE_AA)
    return (mask.astype(np.float32) / 255.0)[..., None]


def synthesize_ocean_audio(path, seconds=SECONDS, sr=44100):
    """Synthesize calm, copyright-free rolling ocean waves sound."""
    rng = np.random.default_rng(108)
    n = int(seconds * sr)
    white = rng.standard_normal(n).astype(np.float32)

    # Brown/pink ocean noise via moving-average smoothing
    kernel_size = 24
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    surf = np.convolve(white, kernel, mode="same")
    surf_hi = np.convolve(white, np.ones(5, dtype=np.float32) / 5.0, mode="same")

    t = np.linspace(0.0, seconds, n, endpoint=False, dtype=np.float32)
    # Slow gentle wave swell modulation
    swell = 0.42 + 0.34 * np.sin(2.0 * np.pi * (t / 6.2) - 0.5) + 0.16 * np.sin(2.0 * np.pi * (t / 3.7))
    swell = np.clip(swell, 0.12, 1.0)

    # Soft fade-in and fade-out for clean loop
    fade = np.ones(n, dtype=np.float32)
    fn = int(0.8 * sr)
    fade[:fn] = np.linspace(0.0, 1.0, fn)
    fade[-fn:] = np.linspace(1.0, 0.0, fn)

    sig_l = (surf * 0.82 * swell + surf_hi * 0.08 * swell) * fade
    sig_r = (np.roll(surf, 320) * 0.82 * swell + np.roll(surf_hi, 180) * 0.08 * swell) * fade
    peak = max(1e-5, float(max(np.max(np.abs(sig_l)), np.max(np.abs(sig_r)))))
    sig_l = (sig_l / peak * 0.36 * 32767).astype(np.int16)
    sig_r = (sig_r / peak * 0.36 * 32767).astype(np.int16)
    stereo = np.column_stack((sig_l, sig_r)).ravel()

    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def draw_palm(canvas, base_xy, crown_xy, scale, sway, color):
    bx, by = base_xy
    cx = crown_xy[0] + int(sway * 10 * scale)
    cy = crown_xy[1] + int(abs(sway) * 2 * scale)

    steps = 30
    for i in range(steps):
        t0 = i / steps
        t1 = (i + 1) / steps
        ctrl_x = (bx + cx) * 0.5 + 38 * scale
        ctrl_y = (by + cy) * 0.5 - 12 * scale
        p0x = (1 - t0) ** 2 * bx + 2 * (1 - t0) * t0 * ctrl_x + t0 ** 2 * cx
        p0y = (1 - t0) ** 2 * by + 2 * (1 - t0) * t0 * ctrl_y + t0 ** 2 * cy
        p1x = (1 - t1) ** 2 * bx + 2 * (1 - t1) * t1 * ctrl_x + t1 ** 2 * cx
        p1y = (1 - t1) ** 2 * by + 2 * (1 - t1) * t1 * ctrl_y + t1 ** 2 * cy
        thickness = max(2, int((16 - 9.0 * t0) * scale))
        cv2.line(canvas, (int(p0x), int(p0y)), (int(p1x), int(p1y)), color, thickness, lineType=cv2.LINE_AA)

    for ox, oy in [(-5, 6), (5, 7), (0, 10)]:
        cv2.circle(canvas, (cx + int(ox * scale), cy + int(oy * scale)), max(2, int(4.5 * scale)), color, -1, cv2.LINE_AA)

    fronds = [
        (-2.65, 132, 68),
        (-2.15, 152, 56),
        (-1.62, 124, 38),
        (-1.05, 146, 52),
        (-0.48, 138, 66),
        (0.05, 114, 70),
        (2.85, 118, 72),
        (2.42, 102, 66),
    ]
    for idx, (ang, length, droop) in enumerate(fronds):
        a = ang + sway * (0.055 + 0.025 * math.sin(idx * 1.3))
        dx, dy = math.cos(a), math.sin(a)
        segs = 24
        prev_pt = (cx, cy)
        for s in range(1, segs + 1):
            st = s / segs
            fx = cx + dx * length * scale * st
            fy = cy + dy * length * scale * st + droop * scale * (st ** 2.05)
            pt = (int(fx), int(fy))
            stem_w = max(1, int((3.8 - 2.6 * st) * scale))
            cv2.line(canvas, prev_pt, pt, color, stem_w, lineType=cv2.LINE_AA)

            if st > 0.14:
                leaf_len = (26.0 * math.sin(st * math.pi) + 4.0) * scale
                ang_leaf = math.atan2(fy - prev_pt[1], fx - prev_pt[0])
                lx1 = fx + math.cos(ang_leaf + 1.15) * leaf_len
                ly1 = fy + math.sin(ang_leaf + 1.15) * leaf_len + leaf_len * 0.28
                lx2 = fx + math.cos(ang_leaf - 0.95) * (leaf_len * 0.48)
                ly2 = fy + math.sin(ang_leaf - 0.95) * (leaf_len * 0.48)
                lw = max(1, int(2.4 * scale))
                cv2.line(canvas, pt, (int(lx1), int(ly1)), color, lw, cv2.LINE_AA)
                if st < 0.85:
                    cv2.line(canvas, pt, (int(lx2), int(ly2)), color, lw, cv2.LINE_AA)
            prev_pt = pt


def draw_sailboat(canvas, x, y, scale, bob, sil_col, lantern_col):
    iy = int(y + bob)
    ix = int(x)
    hull = np.array([
        [ix - int(20 * scale), iy],
        [ix + int(22 * scale), iy],
        [ix + int(15 * scale), iy + int(8 * scale)],
        [ix - int(15 * scale), iy + int(8 * scale)],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [hull], sil_col, lineType=cv2.LINE_AA)
    sail1 = np.array([
        [ix - int(1 * scale), iy - int(38 * scale)],
        [ix - int(1 * scale), iy - int(2 * scale)],
        [ix - int(16 * scale), iy - int(2 * scale)],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [sail1], sil_col, lineType=cv2.LINE_AA)
    sail2 = np.array([
        [ix + int(2 * scale), iy - int(29 * scale)],
        [ix + int(2 * scale), iy - int(2 * scale)],
        [ix + int(15 * scale), iy - int(2 * scale)],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [sail2], sil_col, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (ix + int(2 * scale), iy - int(2 * scale)), max(2, int(2.8 * scale)), lantern_col, -1, cv2.LINE_AA)


def draw_seagull(canvas, x, y, span, flap, color):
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


def build_code_window_base(code_font, title_font):
    """Pre-render static macOS-style dark code editor chrome."""
    surf = pygame.Surface((CODE_W, CODE_H), pygame.SRCALPHA)
    # Editor body
    pygame.draw.rect(surf, (22, 23, 27, 255), (0, 0, CODE_W, CODE_H), border_radius=26)
    pygame.draw.rect(surf, (46, 49, 58, 255), (0, 0, CODE_W, CODE_H), width=2, border_radius=26)

    # Header bar
    header_h = 62
    pygame.draw.rect(surf, (30, 32, 38, 255), (2, 2, CODE_W - 4, header_h), border_top_left_radius=24, border_top_right_radius=24)
    pygame.draw.line(surf, (44, 47, 56), (2, header_h), (CODE_W - 2, header_h), 2)

    # Traffic lights
    for i, col in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        pygame.draw.circle(surf, col, (34 + i * 28, header_h // 2 + 1), 9)

    # Centered file icon + filename
    title_surf = title_font.render("sunset_beach.py", True, (206, 212, 224))
    icon_w, icon_h = 18, 22
    total_tw = icon_w + 10 + title_surf.get_width()
    tx = (CODE_W - total_tw) // 2
    iy = (header_h - icon_h) // 2 + 1
    pygame.draw.rect(surf, (78, 161, 243), (tx, iy, icon_w, icon_h), border_radius=3)
    pygame.draw.polygon(surf, (30, 32, 38), [(tx + icon_w - 6, iy), (tx + icon_w, iy), (tx + icon_w, iy + 6)])
    surf.blit(title_surf, (tx + icon_w + 10, (header_h - title_surf.get_height()) // 2 + 1))

    # Minimal subtle right icons (matches clean editor vibe)
    pygame.draw.rect(surf, (118, 126, 142), (CODE_W - 88, header_h // 2 - 8, 20, 16), width=2, border_radius=3)
    pygame.draw.line(surf, (118, 126, 142), (CODE_W - 76, header_h // 2 - 8), (CODE_W - 76, header_h // 2 + 8), 2)
    for d in range(3):
        pygame.draw.circle(surf, (118, 126, 142), (CODE_W - 48 + d * 10, header_h // 2), 2)

    return surf


def render_code_overlay(base_surf, code_font, char_count, frame_idx):
    """Render live-typed syntax-highlighted code with blinking cursor & smooth scroll."""
    surf = base_surf.copy()
    line_h = 34
    top_pad = 84
    max_visible_lines = (CODE_H - top_pad - 24) // line_h

    remaining = char_count
    rendered_lines = []
    cursor_line = 0
    cursor_x = 0

    for i, line in enumerate(CODE_LINES):
        if remaining < 0:
            break
        if remaining >= len(line):
            shown = line
            remaining -= len(line) + 1
            cursor_line = i
            cursor_x = len(shown)
        else:
            shown = line[:remaining]
            cursor_line = i
            cursor_x = len(shown)
            remaining = -1
        rendered_lines.append((i + 1, shown))

    # Smooth vertical scroll if needed
    start_idx = max(0, len(rendered_lines) - max_visible_lines)
    visible = rendered_lines[start_idx:]

    y = top_pad
    for line_no, text in visible:
        ln_surf = code_font.render(f"{line_no:>2}", True, COL_LN)
        surf.blit(ln_surf, (24, y))

        x = 74
        for tok, col in tokenize_line(text):
            t_surf = code_font.render(tok, True, col)
            surf.blit(t_surf, (x, y))
            x += t_surf.get_width()

        if line_no - 1 == cursor_line and (frame_idx // 10) % 2 == 0:
            pygame.draw.rect(surf, (235, 240, 248), (x + 2, y + 3, 3, line_h - 8))
        y += line_h

    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


def main():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()

    # Load crisp monospace font for code window
    font_path = None
    for name in ["jetbrainsmono", "cascadiacode", "firacode", "consolas", "dejavusansmono", "couriernew"]:
        m = pygame.font.match_font(name, bold=False)
        if m:
            font_path = m
            break
    code_font = pygame.font.Font(font_path, 23)
    title_font = pygame.font.Font(font_path, 21)

    code_base = build_code_window_base(code_font, title_font)
    art_mask = make_rounded_mask(ART_W, ART_H, 28)

    # Golden Hour Mood (rich Makoto Shinkai sunset!)
    sky_top = np.array([26, 28, 84], dtype=np.float32)
    sky_upper = np.array([116, 52, 118], dtype=np.float32)
    sky_mid = np.array([228, 96, 88], dtype=np.float32)
    sky_low = np.array([255, 168, 86], dtype=np.float32)
    sky_horizon = np.array([255, 224, 148], dtype=np.float32)
    cloud_dark = np.array([104, 48, 86], dtype=np.float32)
    cloud_lit = np.array([255, 206, 138], dtype=np.float32)
    sun_core = np.array([255, 252, 232], dtype=np.float32)
    sun_glow = np.array([255, 166, 66], dtype=np.float32)
    sea_far = np.array([68, 52, 112], dtype=np.float32)
    sea_mid = np.array([32, 74, 112], dtype=np.float32)
    sea_near = np.array([18, 56, 78], dtype=np.float32)
    foam_col = np.array([255, 236, 214], dtype=np.float32)
    sand_wet = np.array([112, 66, 52], dtype=np.float32)
    sand_dry = np.array([56, 32, 26], dtype=np.float32)
    sil_col = (20, 12, 26)
    lantern_col = (255, 250, 222)
    bokeh_col = (255, 218, 138)

    # Coordinate grid for portrait 9:16 art card
    yy, xx = np.mgrid[0:SH_H, 0:SH_W].astype(np.float32)
    u = (xx + 0.5) / SH_W
    v = (yy + 0.5) / SH_H
    aspect = SH_W / SH_H

    horizon_v = 0.545
    sun_u = 0.43

    rng = np.random.default_rng(2026)
    noise_base = rng.random((SH_H // 2, SH_W // 2), dtype=np.float32)
    noise_smooth = cv2.GaussianBlur(cv2.resize(noise_base, (SH_W, SH_H), interpolation=cv2.INTER_LINEAR), (0, 0), sigmaX=3.2)
    sand_tex = cv2.GaussianBlur(rng.random((SH_H, SH_W), dtype=np.float32), (0, 0), sigmaX=0.8)
    star_rand = rng.random((SH_H, SH_W), dtype=np.float32)
    star_phase = rng.random((SH_H, SH_W), dtype=np.float32) * (2.0 * math.pi)

    bokeh_pts = [
        [rng.random(), 0.32 + rng.random() * 0.62, 0.008 + rng.random() * 0.014, rng.random() * 6.28, 4 + int(rng.random() * 9)]
        for _ in range(22)
    ]
    birds = [
        (0.14, 0.28, 0.022, 13.0, 0.0),
        (0.22, 0.32, 0.020, 10.5, 1.3),
        (0.30, 0.25, 0.024, 12.0, 2.5),
        (0.55, 0.33, 0.018, 9.5, 0.8),
        (0.62, 0.29, 0.020, 8.8, 3.1),
    ]

    # Synthesize gentle ocean sound
    print("Synthesizing calm ocean audio...")
    synthesize_ocean_audio(OUT_WAV, SECONDS)

    # Start FFmpeg H.264 encoder pipe (native Instagram Reels spec!)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{REEL_W}x{REEL_H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-i", OUT_WAV,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        OUT_MP4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    total_chars = sum(len(line) + 1 for line in CODE_LINES)
    typing_frames = int(FPS * 12.8)  # Finishes cleanly before final hold
    omega = 2.0 * math.pi / SECONDS

    print(f"Rendering {TOTAL_FRAMES} frames at {REEL_W}x{REEL_H} ({FPS} FPS)...")
    for fi in range(TOTAL_FRAMES):
        t = fi / FPS
        phase = t * omega

        # Gently setting sun (descends subtly over the 15s Reel!)
        sun_v = 0.485 + 0.028 * (t / SECONDS)
        sun_dx = (u - sun_u) * aspect
        sun_dy = v - sun_v
        sun_dist = np.sqrt(sun_dx ** 2 + sun_dy ** 2)
        sun_angle = np.arctan2(sun_dy, sun_dx)

        # 1. Sky + volumetric god rays + fluffy lit clouds
        sky_t = np.clip(v / horizon_v, 0.0, 1.0)
        s1 = smoothstep(0.0, 0.28, sky_t)[..., None]
        s2 = smoothstep(0.22, 0.58, sky_t)[..., None]
        s3 = smoothstep(0.50, 0.84, sky_t)[..., None]
        s4 = smoothstep(0.76, 1.0, sky_t)[..., None]

        sky = sky_top * (1 - s1) + sky_upper * s1
        sky = sky * (1 - s2) + sky_mid * s2
        sky = sky * (1 - s3) + sky_low * s3
        sky = sky * (1 - s4) + sky_horizon * s4

        # Delicate twilight stars high up
        twinkle = 0.35 + 0.65 * np.power(0.5 + 0.5 * np.sin(t * 2.4 + star_phase), 2.5)
        is_star = (v < 0.26) & (star_rand > 0.9962)
        star_a = smoothstep(0.26, 0.04, v) * twinkle
        sky = np.where(is_star[..., None], sky + np.array([255, 250, 240], dtype=np.float32) * star_a[..., None] * 0.95, sky)

        # God rays
        rays = (
            np.power(0.5 + 0.5 * np.sin(sun_angle * 11.0 + math.sin(phase) * 0.32), 4.0) * 0.55
            + np.power(0.5 + 0.5 * np.cos(sun_angle * 7.0 - phase * 0.4), 5.0) * 0.45
        )
        ray_fade = np.exp(-sun_dist * 1.35) * smoothstep(horizon_v, horizon_v - 0.14, v)
        sky += sun_glow * (rays * ray_fade * 0.36)[..., None]

        # Huge radiant sun
        sun_disk = smoothstep(0.112, 0.100, sun_dist)
        sun_halo = np.exp(-sun_dist * 4.0) * 0.94 + np.exp(-sun_dist * 1.55) * 0.35
        sky += sun_glow * sun_halo[..., None] * 0.72
        sky = sky * (1 - sun_disk[..., None]) + sun_core * sun_disk[..., None]

        # Painterly drifting sunset clouds
        cu = u * 4.2 + t * 0.015
        cv_n = v * 11.5
        c_shape = (
            0.50 * np.sin(cu * 1.3 + np.sin(cv_n * 0.8 + 0.4) * 1.1)
            + 0.28 * np.sin(cu * 2.9 - cv_n * 1.6 + 1.2)
            + 0.22 * np.cos(cu * 5.2 + cv_n * 2.4 - 0.5)
            + 0.28 * (noise_smooth - 0.5)
        )
        cloud_alpha = smoothstep(0.14, 0.62, c_shape) * smoothstep(0.04, 0.16, v) * smoothstep(horizon_v - 0.02, horizon_v - 0.18, v)
        rim = np.clip(np.exp(-sun_dist * 1.5) * 0.95 + smoothstep(0.12, 0.44, v) * 0.55, 0.0, 1.0)
        c_col = cloud_dark * (1 - rim[..., None]) + cloud_lit * rim[..., None]
        sky = sky * (1 - cloud_alpha[..., None] * 0.74) + c_col * (cloud_alpha[..., None] * 0.74)

        haze = np.exp(-((v - horizon_v) * 18.0) ** 2) * 0.42
        sky += sky_horizon * haze[..., None]

        # 2. Perspective rolling ocean + liquid gold sunpath + foamy shore
        shore_base = 0.805 + 0.032 * np.sin(u * math.pi * 1.18 - 0.35)
        surge = 0.024 * np.sin(phase * 2.0 + u * 5.0) + 0.011 * np.sin(phase * 4.0 + u * 8.6)
        shore_v = shore_base + surge

        sea_t = np.clip((v - horizon_v) / np.maximum(0.04, shore_v - horizon_v), 0.0, 1.0)
        persp = 1.0 / (0.12 + (1.0 - sea_t) * 1.95)
        w1 = np.sin(persp * 2.35 - phase * 2.2 + 0.55 * np.sin(u * 9.0 + phase * 0.6))
        w2 = np.sin(persp * 5.8 - phase * 3.6 + u * 18.0 + 0.4 * np.cos(u * 7.0))
        wave_crest = np.power(0.5 + 0.5 * w1, 2.4)
        ripple_tex = 0.5 + 0.5 * w2

        st1 = smoothstep(0.0, 0.52, sea_t)[..., None]
        st2 = smoothstep(0.42, 1.0, sea_t)[..., None]
        sea = sea_far * (1 - st1) + sea_mid * st1
        sea = sea * (1 - st2) + sea_near * st2

        fresnel = np.clip((0.35 + 0.55 * (1 - sea_t)) * (0.45 + 0.55 * ripple_tex), 0.0, 0.85)[..., None]
        sea = sea * (1 - fresnel * 0.52) + sky_horizon * (fresnel * 0.34) + sky_mid * (fresnel * 0.18)

        path_w = 0.055 + 0.24 * sea_t
        dx_p = np.abs(u - sun_u + 0.012 * np.sin(v * 42.0 + phase * 3.0))
        spark_wave = np.power(0.5 + 0.5 * np.sin(v * 118.0 + phase * 5.0 + noise_smooth * 12.0), 3.0)
        sunpath = np.exp(-((dx_p / path_w) ** 2)) * (0.42 + 1.15 * spark_wave * (0.55 + 0.45 * ripple_tex))
        path_col = sun_glow * 0.45 + sun_core * 0.55
        sea += path_col * (sunpath * 0.94)[..., None]

        d_shore = np.maximum(0.0, shore_v - v)
        lace = np.clip(0.55 + 0.45 * np.sin(u * 40.0 + phase * 1.5 + noise_smooth * 8.0), 0.0, 1.0)
        lip = np.exp(-((d_shore - 0.008) * 78.0) ** 2) * (0.72 + 0.28 * lace)
        roller1 = np.exp(-((d_shore - 0.054 - 0.015 * np.sin(phase * 2.0 + u * 6.0)) * 46.0) ** 2) * smoothstep(0.24, 0.88, wave_crest + 0.28 * lace)
        roller2 = np.exp(-((d_shore - 0.114 - 0.020 * np.cos(phase * 1.8 + u * 5.0)) * 42.0) ** 2) * smoothstep(0.32, 0.90, wave_crest + 0.22) * 0.65
        foam = np.clip(lip * 1.15 + roller1 * 0.92 + roller2, 0.0, 1.0)
        sea = sea * (1 - foam[..., None] * 0.88) + foam_col * (foam[..., None] * 0.88)

        # 3. Glossy wet mirror sand
        sand_t = np.clip((v - shore_v) / np.maximum(0.04, 1.0 - shore_v), 0.0, 1.0)
        wet = np.exp(-sand_t * 4.2)
        sand = sand_dry * (1 - wet[..., None]) + sand_wet * wet[..., None]
        wet_mirror = wet * np.exp(-((np.abs(u - sun_u) / 0.26) ** 2)) * 0.72
        sand += sun_glow * (wet_mirror * 0.65)[..., None] + sky_horizon * (wet_mirror * 0.35)[..., None]
        sand *= (0.86 + 0.28 * sand_tex[..., None])
        edge_foam = np.exp(-((v - shore_v) * 85.0) ** 2) * 0.88
        sand = sand * (1 - edge_foam[..., None]) + foam_col * (edge_foam[..., None])

        h_blend = smoothstep(horizon_v - 0.004, horizon_v + 0.006, v)[..., None]
        s_blend = smoothstep(shore_v - 0.004, shore_v + 0.004, v)[..., None]
        img = sky * (1 - h_blend) + sea * h_blend
        img = img * (1 - s_blend) + sand * s_blend
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)

        # Smooth upscale to full Reel art card size (1008x1210)
        art = cv2.resize(img_u8, (ART_W, ART_H), interpolation=cv2.INTER_CUBIC)

        # Grounded sailboat + seagulls + swaying twin palms
        boat_x = (0.64 + (t / SECONDS) * 0.09) * ART_W
        boat_y = (horizon_v + 0.005) * ART_H
        draw_sailboat(art, boat_x, boat_y, 1.25, math.sin(phase * 2.5) * 2.0, sil_col, lantern_col)

        for bu, bv, bspd, bspan, bph in birds:
            bx = ((bu + t * bspd) % 1.12 - 0.06) * ART_W
            by = (bv + math.sin(t * 1.6 + bph) * 0.012) * ART_H
            draw_seagull(art, bx, by, bspan, t * 4.8 + bph, sil_col)

        sway = math.sin(phase * 1.2) * 0.72 + math.sin(phase * 2.4 + 0.9) * 0.28
        draw_palm(art, (int(ART_W * 0.95), ART_H + 14), (int(ART_W * 0.80), int(ART_H * 0.29)), 1.65, sway, sil_col)
        draw_palm(art, (int(ART_W * 1.03), ART_H + 16), (int(ART_W * 0.91), int(ART_H * 0.42)), 1.20, sway * 0.85 + 0.12, sil_col)

        # Dreamy cinema bloom
        glow_s = cv2.resize(art, (ART_W // 4, ART_H // 4), interpolation=cv2.INTER_AREA)
        glow_b = cv2.GaussianBlur(glow_s, (0, 0), sigmaX=5.5)
        bloom = cv2.resize(glow_b, (ART_W, ART_H), interpolation=cv2.INTER_LINEAR)
        art = cv2.addWeighted(art, 0.92, bloom, 0.34, 0)

        # Floating golden bokeh dust motes
        bokeh_layer = np.zeros_like(art)
        for bp in bokeh_pts:
            bx = int(((bp[0] + math.sin(t * 0.45 + bp[3]) * 0.03) % 1.0) * ART_W)
            by = int(((bp[1] - t * bp[2]) % 0.86 + 0.08) * ART_H)
            pulse = 0.20 + 0.26 * (0.5 + 0.5 * math.sin(t * 1.8 + bp[3]))
            cv2.circle(bokeh_layer, (bx, by), bp[4], tuple(int(c * pulse) for c in bokeh_col), -1, cv2.LINE_AA)
        bokeh_layer = cv2.GaussianBlur(bokeh_layer, (0, 0), sigmaX=2.4)
        art = cv2.add(art, bokeh_layer)

        # Compose full 1080x1920 pure-black Reel frame (ZERO watermark!)
        canvas = np.zeros((REEL_H, REEL_W, 3), dtype=np.uint8)
        canvas[TOP_Y:TOP_Y + ART_H, ART_X:ART_X + ART_W] = (art.astype(np.float32) * art_mask).astype(np.uint8)

        # Bottom live-typing code editor
        char_count = int(min(1.0, fi / typing_frames) * total_chars)
        code_rgb = render_code_overlay(code_base, code_font, char_count, fi)
        canvas[CODE_Y:CODE_Y + CODE_H, CODE_X:CODE_X + CODE_W] = code_rgb

        # Save one mid-reel preview thumbnail for instant visual check
        if fi == int(FPS * 9.5):
            cv2.imwrite(os.path.join(OUT_DIR, "reel_preview.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

        proc.stdin.write(canvas.tobytes())
        if (fi + 1) % 75 == 0 or fi == TOTAL_FRAMES - 1:
            print(f"  Progress: {fi + 1}/{TOTAL_FRAMES} frames ({int((fi + 1) / TOTAL_FRAMES * 100)}%)")

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if os.path.exists(OUT_WAV):
        os.remove(OUT_WAV)

    if ret != 0:
        print("FFMPEG ERROR:", err[-800:])
        raise SystemExit(ret)

    size_mb = os.path.getsize(OUT_MP4) / (1024 * 1024)
    print(f"DONE! Saved {OUT_MP4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
