"""Compare each variant's images against a reference variant (same prompts + seeds): PSNR / SSIM.
  quality.py RESULTS_DIR REF_SUBDIR"""
import sys, glob, os, json
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

root, ref = sys.argv[1], sys.argv[2]
refs = sorted(glob.glob(f"{root}/{ref}/*.png"))
for d in sorted(os.listdir(root)):
    if d == ref or not os.path.isdir(f"{root}/{d}"):
        continue
    ps, ss = [], []
    for r in refs:
        o = f"{root}/{d}/{os.path.basename(r)}"
        if not os.path.exists(o):
            continue
        a, b = np.asarray(Image.open(r)), np.asarray(Image.open(o))
        ps.append(peak_signal_noise_ratio(a, b)); ss.append(structural_similarity(a, b, channel_axis=2))
    if ps:
        rec = dict(variant=d, ref=ref, n=len(ps), psnr=float(np.mean(ps)), ssim=float(np.mean(ss)))
        print(json.dumps(rec))
