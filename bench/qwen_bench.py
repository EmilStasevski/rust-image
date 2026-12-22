"""Experiment 5: Qwen-Image 2.1 Turbo transformer variants, same cached prompts + seeds, per-stage CUDA timing.

  qwen_bench.py MODE [--res 1024] [--n 8] [--out DIR]
MODE: bf16          full BF16 transformer on the GPU
      bf16-offload  BF16 with diffusers group offload (leaf level, CUDA streams) for 16 GB cards
      nunchaku      SVDQuant W4A4 (fp4 on Blackwell, int4 on Ada/Ampere)
Writes one PNG per prompt (for quality comparison) and a JSON line of timings.
"""
import argparse, json, os, time
import numpy as np
import torch
from pathlib import Path
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel

REPO = os.environ.get("QWEN_REPO", "tonera/Qwen-Image-2.1-Turbo-Nunchaku")  # or a local snapshot dir
ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--res", type=int, default=1024)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--embeds", default=str(Path(__file__).resolve().parent.parent / "results/qwen21_prompt_embeds.pt"))
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results/qwen"))
ap.add_argument("--compile", action="store_true")
a = ap.parse_args()
dev = "cuda"
gpu = torch.cuda.get_device_name()
t_load = time.perf_counter()

if a.mode == "nunchaku":
    from nunchaku import NunchakuQwenImage21Transformer2DModel
    from nunchaku.utils import get_precision
    prec = get_precision()
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, f"svdq-{prec}_r32-Qwen-Image-2.1-Turbo-Nunchaku.safetensors")
    tr = NunchakuQwenImage21Transformer2DModel.from_pretrained(path, torch_dtype=torch.bfloat16, device=dev)
    tag = f"svdq-{prec}"
elif a.mode == "fp8":
    # W8A8 FP8 (dynamic per-row activation scales) via torchao; quantize layer by layer on the GPU
    from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig, PerRow
    tr = QwenImage21Transformer2DModel.from_pretrained(REPO, subfolder="transformer", torch_dtype=torch.bfloat16)
    cfg = Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    for blk in tr.transformer_blocks:
        blk.to(dev); quantize_(blk, cfg)
    tr.to(dev)
    tag = "fp8-w8a8"
else:
    tr = QwenImage21Transformer2DModel.from_pretrained(REPO, subfolder="transformer", torch_dtype=torch.bfloat16)
    tag = a.mode
pipe = QwenImage21Pipeline.from_pretrained(REPO, transformer=tr, text_encoder=None, torch_dtype=torch.bfloat16)
if a.mode == "bf16-offload":
    pipe.vae.to(dev)
    tr.enable_group_offload(onload_device=torch.device(dev), offload_device=torch.device("cpu"),
                            offload_type="leaf_level", use_stream=True)
else:
    pipe.to(dev)
if a.compile:
    pipe.transformer = torch.compile(pipe.transformer)
    tag += "+compile"
pipe.set_progress_bar_config(disable=True)
t_load = time.perf_counter() - t_load

embeds = torch.load(a.embeds)[: a.n]
os.makedirs(f"{a.out}/{tag}_{a.res}", exist_ok=True)

# time denoise vs VAE: wrap vae.decode with CUDA sync timers
stage = {}
_dec = pipe.vae.decode
def timed_decode(*args, **kw):
    torch.cuda.synchronize(); t = time.perf_counter()
    r = _dec(*args, **kw)
    torch.cuda.synchronize(); stage["vae"] = time.perf_counter() - t
    return r
pipe.vae.decode = timed_decode


def gen(e, seed):
    emb = e["emb"].to(dev).repeat(a.bs, 1, 1)
    mask = None if e["mask"] is None else e["mask"].to(dev).repeat(a.bs, 1)
    g = [torch.Generator(dev).manual_seed(seed + i) for i in range(a.bs)]
    torch.cuda.synchronize(); t = time.perf_counter()
    img = pipe(prompt_embeds=emb, prompt_embeds_mask=mask, width=a.res, height=a.res, num_inference_steps=8,
               true_cfg_scale=1.0, use_kv_cache=True, generator=g, output_type="np").images
    torch.cuda.synchronize()
    return img, time.perf_counter() - t


# warm-up (kernels, compile, offload hooks)
gen(embeds[0], 0)
torch.cuda.reset_peak_memory_stats()
rows = []
for i, e in enumerate(embeds):
    img, total = gen(e, 1234 + i)
    rows.append(dict(total=total, vae=stage["vae"], denoise=total - stage["vae"]))
    u8 = (np.clip(img[0], 0, 1) * 255).round().astype(np.uint8)
    from PIL import Image
    Image.fromarray(u8).save(f"{a.out}/{tag}_{a.res}/{i:02d}.png", compress_level=1)

med = lambda k: float(np.median([r[k] for r in rows]))
rec = dict(gpu=gpu, mode=tag, res=a.res, bs=a.bs, n=len(rows), load_s=t_load,
           total_s=med("total"), denoise_s=med("denoise"), step_s=med("denoise") / 8, vae_s=med("vae"),
           img_per_s=a.bs / med("total"), peak_gb=torch.cuda.max_memory_allocated() / 2**30)
print(json.dumps(rec))
with open(f"{a.out}/bench.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
