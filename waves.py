"""ASCII Waves — looping diagonal shoreline animation."""

from shore import beach, drift, sea

FPS = 60
SECONDS = 14
COLS, ROWS = 135, 160
SWELL = (2, 47)
FOAM = " .:~+ox008@"


def waves(t):
    t %= SECONDS
    edge, v = drift(t, SWELL)
    chars, rgb = beach(t, edge)
    surf = sea(t, edge, v, FOAM, SWELL)
    wet = surf.letters != 32
    chars[wet] = surf.letters[wet]
    rgb[wet] = surf.rgb[wet]
    return chars, rgb


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    try:
        while True:
            t = time.perf_counter() - t0
            chars, rgb = waves(t)
            # Clear terminal and print ANSI truecolor frame
            lines = []
            for r in range(min(48, chars.shape[0])):
                row = []
                for c in range(min(100, chars.shape[1])):
                    ch = chr(chars[r, c])
                    red, grn, blu = rgb[r, c]
                    row.append(f"\x1b[38;2;{red};{grn};{blu}m{ch}")
                lines.append("".join(row) + "\x1b[0m")
            print("\x1b[H" + "\n".join(lines), end="", flush=True)
            time.sleep(1 / 24)
    except KeyboardInterrupt:
        print("\x1b[0m")
