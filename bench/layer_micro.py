"""Per-layer microbench through ComfyUI's comfy_kitchen kernels: one gate_up linear (4096 -> 24576) and one
attn linear (4096 -> 4096) at 4096 tokens (1024² image), each weight format. Run from ComfyUI dir with its venv."""
import sys, time, torch
sys.path.insert(0, ".")
import comfy.quant_ops  # registers layouts
from comfy_kitchen.tensor.base import QuantizedTensor
import torch.nn.functional as F

x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
def bench(fn, n=30):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3
for out in (24576, 4096):
    w = torch.randn(out, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    fl = 2 * 4096 * 4096 * out
    t = bench(lambda: F.linear(x, w)); print(f"[{out}] bf16            {t:6.2f} ms {fl/t/1e9:6.0f} TFLOPS")
    for layout, kw in [("TensorWiseINT8Layout", {}), ("TensorWiseINT8Layout", {"convrot": True, "convrot_groupsize": 256}),
                       ("TensorCoreFP8E4M3Layout", {}), ("TensorCoreNVFP4Layout", {}), ("TensorCoreConvRotW4A4Layout", {})]:
        try:
            q = QuantizedTensor.from_float(w, layout, **kw)
            t = bench(lambda: F.linear(x, q))
            print(f"[{out}] {layout[:22]:22s}{' rot' if kw.get('convrot') else '    '} {t:6.2f} ms {fl/t/1e9:6.0f} TFLOPS")
        except Exception as e:
            print(f"[{out}] {layout} ERR {str(e)[:150]}")
