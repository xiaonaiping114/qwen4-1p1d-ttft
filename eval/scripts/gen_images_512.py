#!/usr/bin/env python3
"""Generate unique 512x512 RGB JPEG images for 10k-text + 16-image MM benchmark.

Every image has a unique seed, distinct textured background, unique IMG-XXXX label,
and distinct geometric shapes so neither pixel bytes nor image hashes repeat.
Default count = 2048:
  - indices 0..1503 (94 requests x 16 images): frozen perf eval (Warmup 10 + C1 20 + C16 64)
  - indices 1504..2047 (34 requests x 16 images): dedicated online profiling probes
"""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw

W, H = 512, 512


def gen(out_dir: str, count: int = 2048) -> None:
    os.makedirs(out_dir, exist_ok=True)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = xx / float(W)
    yn = yy / float(H)

    for i in range(count):
        path = os.path.join(out_dir, f"img_{i:04d}.jpg")
        rng = np.random.RandomState(seed=100000 + i * 7919)

        # Unique smooth multi-frequency background + light texture noise
        fx = float(rng.uniform(1.0, 5.0))
        fy = float(rng.uniform(1.0, 5.0))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=3)
        base = rng.randint(40, 200, size=3).astype(np.float32)
        amp = rng.uniform(20.0, 55.0, size=3).astype(np.float32)

        arr = np.empty((H, W, 3), dtype=np.uint8)
        for c in range(3):
            wave = np.sin(2.0 * np.pi * (fx * xn + fy * yn) + ph[c])
            ch = base[c] + amp[c] * wave + rng.normal(0.0, 6.0, size=(H, W))
            arr[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)

        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)

        # Unique label IMG-XXXX with dark backing box
        tx = int(rng.randint(16, W - 140))
        ty = int(rng.randint(16, H - 48))
        draw.rectangle([tx - 6, ty - 6, tx + 118, ty + 34], fill=(0, 0, 0))
        draw.text((tx, ty), f"IMG-{i:04d}", fill=(255, 255, 255))

        # 5 distinct geometric shapes per image
        for _ in range(5):
            shape = int(rng.randint(0, 3))
            x1 = int(rng.randint(0, W - 120))
            y1 = int(rng.randint(0, H - 120))
            x2 = x1 + int(rng.randint(24, 115))
            y2 = y1 + int(rng.randint(24, 115))
            color = tuple(int(c) for c in rng.randint(50, 256, 3))
            if shape == 0:
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            elif shape == 1:
                draw.ellipse([x1, y1, x2, y2], outline=color, width=3)
            else:
                draw.line([x1, y1, x2, y2], fill=color, width=3)

        img.save(path, "JPEG", quality=88)
        if (i + 1) % 256 == 0 or (i + 1) == count:
            print(f"[gen_images_512] {i + 1}/{count}", flush=True)

    print(f"[gen_images_512] DONE: {count} unique {W}x{H} images -> {out_dir}", flush=True)


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/rsi/eval/datasets/images_512x512"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    gen(out_dir, count)
