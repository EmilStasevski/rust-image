"""Make 4-bit ComfyUI checkpoints of Qwen-Image 2.1 Turbo from the official BF16 file, using ComfyUI's own
comfy_kitchen quantizers. The layer selection is copied from Comfy-Org's int8_convrot file (the 6 big linears
of each of the 32 blocks). Run with ComfyUI's venv from the ComfyUI dir:
  quantize_comfy.py nvfp4|convrot_w4a4
"""
import json, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, ".")
from comfy.quant_ops import TensorCoreNVFP4Layout
from comfy_kitchen.tensor import TensorCoreConvRotW4A4Layout

fmt = sys.argv[1]
D = "models/diffusion_models"
SRC = f"{D}/qwen_image_2.1_turbo_bf16.safetensors"
REF = f"{D}/qwen_image_2.1_turbo_int8_convrot.safetensors"
DST = f"{D}/qwen_image_2.1_turbo_{fmt}_local.safetensors"

with safe_open(REF, "pt") as r:
    qlayers = {k[: -len(".comfy_quant")] for k in r.keys() if k.endswith(".comfy_quant")}
print(len(qlayers), "layers to quantize")

out, t0 = {}, time.time()
with safe_open(SRC, "pt") as f:
    keys = list(f.keys())
    missing = [l for l in qlayers if f"{l}.weight" not in keys]
    assert not missing, f"layer names differ from int8 file: {missing[:3]}"
    for k in keys:
        layer = k[: -len(".weight")] if k.endswith(".weight") else None
        t = f.get_tensor(k)
        if layer not in qlayers:
            out[k] = t
            continue
        w = t.to("cuda", torch.bfloat16)
        if fmt == "nvfp4":
            q, p = TensorCoreNVFP4Layout.quantize(w)
            out[f"{layer}.weight"] = q.cpu()
            out[f"{layer}.weight_scale"] = p.block_scale.cpu()
            out[f"{layer}.weight_scale_2"] = p.scale.reshape(()).cpu()
            conf = {"format": "nvfp4"}
        else:
            q, p = TensorCoreConvRotW4A4Layout.quantize(w, convrot_groupsize=256)
            out[f"{layer}.weight"] = q.cpu()
            out[f"{layer}.weight_scale"] = p.scale.cpu()
            conf = {"format": "convrot_w4a4", "convrot_groupsize": 256, "linear_dtype": "int4"}
        out[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)
save_file(out, DST, metadata={"format": "pt"})
print(f"wrote {DST} in {time.time()-t0:.0f}s")
