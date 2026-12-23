# Golden Hour Sunset Beach (100% Pure Python)

A procedural evening sunset beach simulation and Instagram Reel generator built with **100% pure Python** (`NumPy`, `OpenCV`, and `Pygame`) — no external images, videos, or AI assets.

![Reel Preview](reel_preview.png)

## Features
- **Interactive Real-Time App (`ascii_waves.py`)**:
  - Volumetric sunbeams (god rays) & drifting sunlit clouds
  - Twinkling early-evening stars & radiant setting sun
  - Perspective rolling ocean waves with shimmering golden sunpath reflection
  - Glossy wet mirror sand & receding lacy foam
  - Twin arching swaying coconut palms, grounded sailboat with glowing lantern, gliding seagulls & floating golden bokeh
  - **4 Evening Moods (`1`–`4` / Right-Click):** Golden Hour, Shinkai Rose, Tropical Coral, Moonlit Blue
  - **Interactive Water Ripples:** Left-click / drag anywhere on the ocean
  - `F` Fullscreen · `Space` Pause · `S` Save PNG Screenshot · `Esc` Quit
- **Instagram Reel Generator (`make_reel.py`)**:
  - Renders a watermark-free **1080×1920 (9:16)**, **30 FPS**, **15-second** H.264 MP4 (`sunset_beach_reel.mp4`)
  - Top: animated Golden Hour Sunset Beach
  - Bottom: macOS-style live-typing syntax-highlighted Python editor (`sunset_beach.py`)
  - Audio: soft synthesized rolling ocean waves (copyright-free)

## Quick Start
```bash
pip install numpy opencv-python pygame
```
*(Requires `ffmpeg` on `PATH` for `make_reel.py`.)*

Run the interactive beach window:
```bash
python ascii_waves.py
```
Or double-click `run_waves.bat` on Windows.

Generate the 9:16 Reel MP4:
```bash
python make_reel.py
```
