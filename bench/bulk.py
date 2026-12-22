"""Experiment 4: bulk encode (dataset / batch-job case). Up to 200 real 832x1248 generated PNGs from
$REAL_IMAGES_DIR pre-decoded into RAM, then written to OUT. Images/s for PIL vs Rust, serial vs 16 threads.
  bulk.py OUT_DIR"""
import glob, io, os, sys, time, shutil, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import fastsave
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, REAL_IMAGES_DIR

OUT = sys.argv[1]
assert REAL_IMAGES_DIR, "set REAL_IMAGES_DIR to a folder of generated PNGs"
paths = sorted(glob.glob(f"{REAL_IMAGES_DIR}/**/*.png", recursive=True))
imgs = []
for p in paths:
    im = Image.open(p)
    if im.mode == "RGB" and im.size == (832, 1248):
        imgs.append(np.asarray(im).copy())
    if len(imgs) == 200:
        break
print(f"{len(imgs)} images 832x1248 in RAM ({sum(i.nbytes for i in imgs)/1e9:.2f} GB)")


def pil4(i, u8):
    Image.fromarray(u8).save(f"{OUT}/{i}.png", compress_level=4)

def rust_png(i, u8):
    fastsave.save(u8, f"{OUT}/{i}.png")

def rust_webp(i, u8):
    fastsave.save(u8, f"{OUT}/{i}.webp", format="webp")


def run(name, fn, threads):
    shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
    s = time.perf_counter()
    if threads == 1:
        for i, u in enumerate(imgs): fn(i, u)
    else:
        with ThreadPoolExecutor(threads) as ex: list(ex.map(fn, range(len(imgs)), imgs))
    dt = time.perf_counter() - s
    mb = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) / 1e6
    print(f"{name:34s} {len(imgs)/dt:7.1f} img/s  {dt:6.2f} s  {mb:7.1f} MB")
    return dict(name=name, img_s=len(imgs)/dt, mb=mb)


res = [run("PIL png lvl4, serial", pil4, 1),
       run("PIL png lvl4, 16 threads", pil4, 16),
       run("rust png fast, serial", rust_png, 1),
       run("rust png fast, 16 threads", rust_png, 16),
       run("rust webp-ll, serial", rust_webp, 1),
       run("rust webp-ll, 16 threads", rust_webp, 16)]
# rayon path: one call, float batch in (like a VAE output), files out
f32 = np.stack(imgs[:64]).astype(np.float32) / 255
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
s = time.perf_counter(); fastsave.save_batch_f32(f32, [f"{OUT}/{i}.png" for i in range(64)]); dt = time.perf_counter() - s
print(f"{'rust save_batch_f32 (rayon, f32 in)':34s} {64/dt:7.1f} img/s  (64 imgs)")
res.append(dict(name="rust save_batch_f32 rayon", img_s=64/dt))
shutil.rmtree(OUT, ignore_errors=True)
json.dump(res, open(RESULTS / "bulk.json", "w"), indent=1)
