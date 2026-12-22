"""Encode the fixed prompt set once with the 17.5 GB Qwen3-VL text encoder on the CPU (it doesn't fit the
16 GB card) and cache the embeddings, so transformer benchmarks on both GPUs skip the text encoder."""
import time, torch
from diffusers import QwenImage21Pipeline

REPO = "tonera/Qwen-Image-2.1-Turbo-Nunchaku"
from prompts import PROMPTS

pipe = QwenImage21Pipeline.from_pretrained(REPO, transformer=None, vae=None, torch_dtype=torch.bfloat16)
torch.set_num_threads(16)
out = []
with torch.inference_mode():
    for p in PROMPTS:
        t = time.perf_counter()
        emb, mask, _ = pipe.encode_prompt(prompt=p, device="cpu")
        print(f"{time.perf_counter()-t:5.1f}s  {tuple(emb.shape)}  {p[:50]}")
        out.append(dict(prompt=p, emb=emb.contiguous(), mask=None if mask is None else mask.contiguous()))
from pathlib import Path
torch.save(out, Path(__file__).resolve().parent.parent / "results/qwen21_prompt_embeds.pt")
print("saved")
