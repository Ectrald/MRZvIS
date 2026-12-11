from __future__ import annotations

import math
import os
from bmp_io import write_bmp


def create_smooth_image(width: int = 256, height: int = 256) -> list[list[list[int]]]:
    """Generates smooth color gradient image (low spatial frequency)."""
    pixels = []
    for y in range(height):
        row = []
        ny = y / float(height - 1)
        for x in range(width):
            nx = x / float(width - 1)
            r = int(255.0 * nx)
            g = int(255.0 * ny)
            b = int(255.0 * (0.5 + 0.5 * math.sin(math.pi * (nx + ny))))
            row.append([r, g, b])
        pixels.append(row)
    return pixels


def create_geometric_image(width: int = 256, height: int = 256) -> list[list[list[int]]]:
    """Generates geometric shapes image with sharp edges (medium spatial frequency)."""
    pixels = []
    cx1, cy1 = width // 3, height // 3
    cx2, cy2 = 2 * width // 3, 2 * height // 3
    r1, r2 = width // 5, width // 4

    for y in range(height):
        row = []
        for x in range(width):
            # Base background
            r, g, b = 230, 235, 245

            # Stripe pattern
            if ((x + y) // 20) % 2 == 0:
                r, g, b = 200, 210, 225

            # Circle 1
            if (x - cx1) ** 2 + (y - cy1) ** 2 <= r1 ** 2:
                r, g, b = 220, 50, 60

            # Circle 2
            if (x - cx2) ** 2 + (y - cy2) ** 2 <= r2 ** 2:
                r, g, b = 40, 120, 220

            # Central rectangle
            if 90 <= x <= 165 and 90 <= y <= 165:
                r, g, b = 40, 180, 90

            row.append([r, g, b])
        pixels.append(row)
    return pixels


def create_texture_image(width: int = 256, height: int = 256) -> list[list[list[int]]]:
    """Generates high-frequency texture/pattern (fine details, challenging for autoencoders)."""
    pixels = []
    for y in range(height):
        row = []
        for x in range(width):
            # Multi-frequency sinusoid texture
            s1 = math.sin(x * 0.25) * math.cos(y * 0.25)
            s2 = math.sin(x * 0.1 + y * 0.1)
            s3 = math.sin(math.sqrt((x - 128) ** 2 + (y - 128) ** 2) * 0.4)

            val1 = int(127.5 * (s1 + 1.0))
            val2 = int(127.5 * (s2 + 1.0))
            val3 = int(127.5 * (s3 + 1.0))

            # Checkerboard overlay
            chk = 30 if ((x // 8) + (y // 8)) % 2 == 0 else 0

            r = max(0, min(255, val1 + chk))
            g = max(0, min(255, val2 + chk))
            b = max(0, min(255, val3 + chk))
            row.append([r, g, b])
        pixels.append(row)
    return pixels


def main() -> None:
    os.makedirs("data", exist_ok=True)

    img_smooth = create_smooth_image(256, 256)
    write_bmp("data/smooth.bmp", img_smooth)
    print("[+] Generated data/smooth.bmp (256x256)")

    img_geom = create_geometric_image(256, 256)
    write_bmp("data/geometric.bmp", img_geom)
    print("[+] Generated data/geometric.bmp (256x256)")

    img_tex = create_texture_image(256, 256)
    write_bmp("data/texture.bmp", img_tex)
    print("[+] Generated data/texture.bmp (256x256)")


if __name__ == "__main__":
    main()
