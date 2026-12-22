"""Raw comfy_kitchen kernels, 4096 tokens x 4096 -> 24576 (Qwen gate_up at 1024²): GEMM-only vs full linear incl. activation quant."""
import time, torch, comfy_kitchen as ck
M, K, N = 4096, 4096, 24576
x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
fl = 2 * M * K * N
def bench(name, fn, n=30):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); ms = (time.perf_counter() - t) / n * 1e3
    print(f"{name:42s} {ms:6.2f} ms  {fl/ms/1e9:6.0f} TFLOPS-equiv")
bench("bf16 F.linear", lambda: torch.nn.functional.linear(x, w))
# INT8
wq, ws = ck.quantize_int8_rowwise(w)
bench("int8_linear (incl act quant)", lambda: ck.int8_linear(x, wq, ws, out_dtype=torch.bfloat16))
xq, xs = ck.quantize_int8_rowwise(x)
bench("mm_int8 GEMM only", lambda: ck.mm_int8(xq, wq.t()))
bench("  int8 act quant only", lambda: ck.quantize_int8_rowwise(x))
# NVFP4
def ts(t): return (t.abs().amax().float() / (448.0 * 6.0))
sw, sx = ts(w), ts(x)
w4, wb = ck.quantize_nvfp4(w, sw); x4, xb = ck.quantize_nvfp4(x, sx)
bench("scaled_mm_nvfp4 GEMM only", lambda: ck.scaled_mm_nvfp4(x4, w4, sx, sw, xb, wb, out_dtype=torch.bfloat16))
bench("  nvfp4 act quant only (amax+quant)", lambda: ck.quantize_nvfp4(x, ts(x)))
bench("  nvfp4 act quant only (static scale)", lambda: ck.quantize_nvfp4(x, sx))
# FP8 per-tensor via torch._scaled_mm
w8 = (w / (w.abs().max() / 448)).to(torch.float8_e4m3fn); s1 = torch.tensor(1.0, device="cuda")
x8 = (x / (x.abs().max() / 448)).to(torch.float8_e4m3fn)
bench("fp8 _scaled_mm GEMM only", lambda: torch._scaled_mm(x8, w8.t(), scale_a=s1, scale_b=s1, out_dtype=torch.bfloat16))
# ConvRot W4A4 int4
cq, cs = ck.quantize_convrot_w4a4_weight(w)
bench("convrot_w4a4_linear int4 (incl rot+quant)", lambda: ck.convrot_w4a4_linear(x, cq, cs))
