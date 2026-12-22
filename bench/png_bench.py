# How long does the CPU-side "save the generated image" step take?
# Uses a synthetic photo-like 1024x1024 image (smooth gradients + noise), similar
# in compressibility to a diffusion output. Single thread; times are per image.
import io, time, numpy as np
from PIL import Image
import cv2, fpng

rng = np.random.default_rng(0)
H = W = 1024
y, x = np.mgrid[0:H, 0:W].astype(np.float32)
base = np.stack([np.sin(x/57)+np.cos(y/91), np.sin((x+y)/73), np.cos(x/37-y/53)], -1)
img_f = (base - base.min()) / (base.max() - base.min())          # 0..1 like a VAE output
img_f = np.clip(img_f + rng.normal(0, 0.03, img_f.shape), 0, 1).astype(np.float32)

def t(fn, n=10):
    fn()
    s = time.perf_counter()
    for _ in range(n): r = fn()
    return (time.perf_counter() - s) / n * 1e3, r

ms, u8 = t(lambda: (img_f * 255).round().astype(np.uint8))
print(f"float->uint8 conversion          {ms:7.1f} ms")
pil = Image.fromarray(u8)
def pil_png(level):
    def f():
        b = io.BytesIO(); pil.save(b, "PNG", compress_level=level); return b.getbuffer().nbytes
    return f
for lvl in (6, 1, 0):
    ms, n = t(pil_png(lvl)); print(f"PIL PNG compress_level={lvl}       {ms:7.1f} ms  {n/1e6:5.2f} MB")
ms, n = t(lambda: len(cv2.imencode('.png', u8[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1])); print(f"OpenCV PNG level 1               {ms:7.1f} ms  {n/1e6:5.2f} MB")
ms, n = t(lambda: len(fpng.from_ndarray(u8))); print(f"fpng (C++, fast PNG)             {ms:7.1f} ms  {n/1e6:5.2f} MB")
def jpg():
    b = io.BytesIO(); pil.save(b, "JPEG", quality=95); return b.getbuffer().nbytes
ms, n = t(jpg); print(f"PIL JPEG q95                     {ms:7.1f} ms  {n/1e6:5.2f} MB")
def webp():
    b = io.BytesIO(); pil.save(b, "WEBP", quality=90, method=4); return b.getbuffer().nbytes
ms, n = t(webp, 3); print(f"PIL WebP q90                     {ms:7.1f} ms  {n/1e6:5.2f} MB")
