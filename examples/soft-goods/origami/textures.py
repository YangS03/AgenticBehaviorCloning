"""Deterministic textures for examples/soft-goods/origami (numpy + Pillow).

Generates:
  origami_front.png  — vermilion Japanese washi origami paper with fine gold-ivory asanoha geometric print
  origami_back.png   — natural unbleached cream fibrous reverse side
  cutting_mat.png    — dark-teal self-healing craft cutting mat with 1 cm / 5 cm metric grid
  wood_oak.png       — warm natural oak grain for the craft workbench frame
  brass_ruler.png    — brushed brass drafting straightedge with millimeter ticks
"""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw


def _to_srgb_u8(linear):
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _paper_fibres(n, seed):
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    r = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    low = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(r / 28.0) ** 2)))
    high = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(r / 90.0) ** 2)))
    f = 0.65 * low / (np.std(low) + 1e-8) + 0.35 * high / (np.std(high) + 1e-8)
    return np.clip(f * 0.035, -0.09, 0.09)


def make_origami_front(out: Path, n=512):
    """Vermilion origami paper with crisp gold-ivory geometric diamond/fold lattice print."""
    fib = _paper_fibres(n, 11)
    base = np.array([0.58, 0.055, 0.042], dtype=np.float64)[None, None, :] * (1.0 + fib[..., None])
    img = Image.fromarray(_to_srgb_u8(base))
    draw = ImageDraw.Draw(img)
    gold = (242, 212, 146)
    step = n // 8
    # Delicate traditional asanoha / star-diamond tile motif
    for j in range(8):
        for i in range(8):
            cx, cy = (i + 0.5) * step, (j + 0.5) * step
            r = step * 0.48
            pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
            draw.polygon(pts, outline=gold, width=2)
            for px, py in pts:
                draw.line([(cx, cy), (px, py)], fill=(235, 196, 128), width=1)
            r2 = step * 0.20
            draw.line([(cx - r2, cy - r2), (cx + r2, cy + r2)], fill=(230, 185, 118), width=1)
            draw.line([(cx - r2, cy + r2), (cx + r2, cy - r2)], fill=(230, 185, 118), width=1)
    # Subtle cream inner frame border so sheet edges read crisply when folded
    m = 10
    draw.rectangle([m, m, n - 1 - m, n - 1 - m], outline=(248, 232, 192), width=3)
    img.save(out / 'origami_front.png', optimize=True)


def make_origami_back(out: Path, n=512):
    """Warm off-white fibrous reverse side (contrasts strongly with vermilion front)."""
    fib = _paper_fibres(n, 23)
    base = np.array([0.88, 0.84, 0.75], dtype=np.float64)[None, None, :] * (1.0 + fib[..., None])
    Image.fromarray(_to_srgb_u8(base)).save(out / 'origami_back.png', optimize=True)


def make_cutting_mat(out: Path, n=512):
    """Dark-teal self-healing cutting mat (0.45 x 0.45 m) with 1 cm minor and 5 cm major grid."""
    fib = _paper_fibres(n, 37) * 0.4
    base = np.array([0.045, 0.145, 0.120], dtype=np.float64)[None, None, :] * (1.0 + fib[..., None])
    img = Image.fromarray(_to_srgb_u8(base))
    draw = ImageDraw.Draw(img)
    px_per_cm = n / 45.0
    minor = (118, 178, 162)
    major = (176, 224, 210)
    margin = int(round(2.5 * px_per_cm))
    for k in range(41):
        p = int(round(margin + k * px_per_cm))
        col = major if k % 5 == 0 else minor
        w = 2 if k % 5 == 0 else 1
        draw.line([(p, margin), (p, n - margin)], fill=col, width=w)
        draw.line([(margin, p), (n - margin, p)], fill=col, width=w)
    draw.rectangle([margin, margin, n - margin, n - margin], outline=major, width=3)
    img.save(out / 'cutting_mat.png', optimize=True)


def make_wood_oak(out: Path, n=256):
    """Warm natural oak wood grain."""
    rng = np.random.default_rng(41)
    y, x = np.mgrid[0:n, 0:n] / float(n)
    noise = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-((np.fft.fftfreq(n)[:, None] * n) ** 2 + (np.fft.fftfreq(n)[None, :] * n) ** 2) / 120.0)))
    noise /= (np.std(noise) + 1e-8)
    rings = 0.5 + 0.5 * np.sin((x * 16.0 + 0.45 * noise + 0.25 * np.sin(y * 6.283)) * 2.0 * np.pi)
    grain = 0.78 + 0.22 * rings + 0.04 * np.clip(noise, -1.5, 1.5)
    base = np.array([0.36, 0.21, 0.095], dtype=np.float64)[None, None, :] * grain[..., None]
    Image.fromarray(_to_srgb_u8(base)).save(out / 'wood_oak.png', optimize=True)


def make_brass_ruler(out: Path, n=512):
    """Brushed satin brass straightedge with dark engraved millimeter graduations."""
    rng = np.random.default_rng(53)
    streak = rng.normal(0.0, 0.025, size=(n, 1)) * np.ones((1, n))
    base = np.array([0.62, 0.45, 0.14], dtype=np.float64)[None, None, :] * (1.0 + streak[..., None])
    img = Image.fromarray(_to_srgb_u8(base))
    draw = ImageDraw.Draw(img)
    ink = (42, 32, 16)
    for mm in range(10, 211):
        x = int(round(mm / 220.0 * n))
        tick = 48 if mm % 10 == 0 else 32 if mm % 5 == 0 else 18
        draw.line([(x, 0), (x, tick)], fill=ink, width=2 if mm % 10 == 0 else 1)
        draw.line([(x, n - 1), (x, n - 1 - tick)], fill=ink, width=2 if mm % 10 == 0 else 1)
    img.save(out / 'brass_ruler.png', optimize=True)


def main(out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    make_origami_front(out)
    make_origami_back(out)
    make_cutting_mat(out)
    make_wood_oak(out)
    make_brass_ruler(out)
    print('Generated origami textures in', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'textures')
