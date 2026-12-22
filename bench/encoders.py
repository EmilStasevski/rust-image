"""Experiment 2: encoder shootout (PIL / OpenCV / fpng / Rust fastsave) on synthetic + real diffusion outputs.

Per image: median ms over N runs, file size, lossless round-trip check.
Then GIL test: 8 images encoded by 1 thread vs a 4-thread pool.
"""
import io, sys, time, glob, json, statistics, random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import cv2, fpng, fastsave
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, REAL_IMAGES_DIR

cv2.setNumThreads(1)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15


def synthetic(H=1024, W=1024):
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.stack([np.sin(x/57)+np.cos(y/91), np.sin((x+y)/73), np.cos(x/37-y/53)], -1)
    f = (base - base.min()) / (base.max() - base.min())
    f = np.clip(f + rng.normal(0, 0.03, f.shape), 0, 1).astype(np.float32)
    return (f * 255).round().astype(np.uint8)


def real_images(k=3):
    if not REAL_IMAGES_DIR:
        print("REAL_IMAGES_DIR not set: synthetic image only")
        return []
    paths = sorted(glob.glob(f"{REAL_IMAGES_DIR}/**/*.png", recursive=True))
    random.Random(0).shuffle(paths)
    out = []
    for p in paths:
        im = Image.open(p)
        if im.mode == "RGB" and im.size == (832, 1248) and not any(o[0] == "real_832x1248" for o in out[:1]):
            out.append(("real_832x1248", np.asarray(im).copy()))
        elif im.mode == "RGB" and im.size == (1248, 1872) and not any(o[0] == "real_1248x1872" for o in out):
            out.append(("real_1248x1872", np.asarray(im).copy()))
        if len(out) >= 2:
            break
    return out


def pil_png(level):
    def f(u8):
        b = io.BytesIO(); Image.fromarray(u8).save(b, "PNG", compress_level=level); return b.getvalue()
    return f


def pil_jpeg(u8):
    b = io.BytesIO(); Image.fromarray(u8).save(b, "JPEG", quality=95); return b.getvalue()


def pil_webp_ll(u8):
    b = io.BytesIO(); Image.fromarray(u8).save(b, "WEBP", lossless=True, method=0, quality=0); return b.getvalue()


ENCODERS = {
    # name: (fn, lossless)
    "PIL png lvl6 (default)": (pil_png(6), True),
    "PIL png lvl4 (ComfyUI)": (pil_png(4), True),
    "PIL png lvl1": (pil_png(1), True),
    "OpenCV png lvl1": (lambda u: cv2.imencode(".png", u[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes(), True),
    "fpng (C++)": (lambda u: fpng.from_ndarray(u), True),
    "rust png fdeflate+up": (lambda u: fastsave.encode_png(u, "fast", "up"), True),
    "rust png fdeflate+sub": (lambda u: fastsave.encode_png(u, "fast", "sub"), True),
    "rust png fdeflate+paeth": (lambda u: fastsave.encode_png(u, "fast", "paeth"), True),
    "rust png fdeflate+adaptive": (lambda u: fastsave.encode_png(u, "fast", "adaptive"), True),
    "rust png zlib1+up": (lambda u: fastsave.encode_png(u, "zlib1", "up"), True),
    "rust png zlib6+adaptive": (lambda u: fastsave.encode_png(u, "zlib6", "adaptive"), True),
    "rust png stored (none)": (lambda u: fastsave.encode_png(u, "none", "none"), True),
    "rust mtpng fast 4thr": (lambda u: fastsave.encode_png_mt(u, "fast", 4), True),
    "rust mtpng default 8thr": (lambda u: fastsave.encode_png_mt(u, "default", 8), True),
    "rust webp lossless": (lambda u: fastsave.encode_webp_lossless(u), True),
    "PIL webp lossless m0": (pil_webp_ll, True),
    "PIL jpeg q95": (pil_jpeg, False),
    "rust jpeg q95": (lambda u: fastsave.encode_jpeg(u, 95), False),
}


def bench(fn, u8, n=N):
    fn(u8)
    ts = []
    for _ in range(n):
        s = time.perf_counter(); r = fn(u8); ts.append(time.perf_counter() - s)
    return statistics.median(ts) * 1e3, r


def check(data, u8):
    back = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return bool(np.array_equal(back, u8)), float(np.abs(back.astype(int) - u8).mean())


def gil_test(name, fn, u8, k=8):
    s = time.perf_counter()
    for _ in range(k): fn(u8)
    t1 = time.perf_counter() - s
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(fn, [u8] * 2))
        s = time.perf_counter(); list(ex.map(fn, [u8] * k)); t4 = time.perf_counter() - s
    return t1 / t4


results = []
imgs = [("synthetic_1024", synthetic())] + real_images()
for tag, u8 in imgs:
    print(f"\n=== {tag} {u8.shape}  raw {u8.nbytes/1e6:.2f} MB ===")
    print(f"{'encoder':30s} {'ms':>8s} {'MB':>6s}  lossless")
    for name, (fn, ll) in ENCODERS.items():
        n = 5 if "lvl6" in name or "webp" in name else N
        ms, data = bench(fn, u8, n)
        ok, mae = check(data, u8)
        flag = ("exact" if ok else "MISMATCH!") if ll else f"mae={mae:.2f}"
        print(f"{name:30s} {ms:8.1f} {len(data)/1e6:6.2f}  {flag}")
        results.append(dict(image=tag, encoder=name, ms=ms, mb=len(data)/1e6, check=flag))

# float->u8
f32 = synthetic().astype(np.float32) / 255
for name, fn in [("numpy (x*255).round().astype", lambda: (f32 * 255).round().astype(np.uint8)),
                 ("numpy clip+astype (Comfy)", lambda: np.clip(f32 * 255, 0, 255).astype(np.uint8)),
                 ("rust to_u8 1 thread", lambda: fastsave.to_u8(f32, False)),
                 ("rust to_u8 rayon", lambda: fastsave.to_u8(f32, True)),
                 ("rust fused f32->png fdeflate", lambda: fastsave.encode_png_f32(f32))]:
    ms, _ = bench(lambda _: fn(), None)
    print(f"{name:32s} {ms:7.2f} ms")
    results.append(dict(image="synthetic_1024", encoder="conv: " + name, ms=ms))

print("\n=== GIL test: speedup of 8 encodes on a 4-thread pool vs serial (4.0 = perfect) ===")
u8 = imgs[min(1, len(imgs) - 1)][1]
for name in ["PIL png lvl4 (ComfyUI)", "OpenCV png lvl1", "fpng (C++)", "rust png fdeflate+up", "PIL jpeg q95", "rust jpeg q95"]:
    sp = gil_test(name, ENCODERS[name][0], u8)
    print(f"{name:30s} {sp:4.2f}x")
    results.append(dict(image=imgs[min(1, len(imgs) - 1)][0], encoder="gil: " + name, speedup=sp))

json.dump(results, open(RESULTS / "encoders.json", "w"), indent=1)
