# rust-image

Where the time goes when generating images with diffusion models on a 16 GB consumer GPU, and which
optimizations actually pay off:

- **CPU side:** a Rust (PyO3) image encoder, `fastsave`, and a ComfyUI node built on it.
- **GPU side:** weight/activation formats (BF16, FP8, INT8, NVFP4, INT4) and Nunchaku SVDQuant 4-bit,
  measured end to end.

Hardware: **RTX 5060 Ti 16 GB** (Blackwell, sm_120) with an i5-14400F and 32 GB RAM, plus a shared **RTX 6000 Ada 48 GB**
(sm_89) for comparison. Model: **Qwen-Image 2.1 Turbo** (7B, 8 steps) at 1024², plus FLUX.2 klein 9B for the save experiments.
Measurements are from December 2026 (torch 2.14 + CUDA 13.0, diffusers 0.44.dev, ComfyUI with comfy_kitchen, nunchaku 1.4.1).

## TL;DR

| What | Result |
|---|---|
| Rust PNG save vs ComfyUI's PIL save | **~10x faster per prompt** (147–577 ms → 14–51 ms). Releases the GIL, so it can save in the background. |
| Rust lossless WebP | 18–25x faster than PIL PNG **and** 14–27% smaller files |
| Bulk saving (dataset jobs) | **1,894 img/s vs 71 img/s** for threaded PIL (26x) |
| Effect of faster saving on end-to-end throughput, 5060 Ti | only **+1–2.5%**, because generation takes 5–16 s per image |
| Quantized denoiser vs BF16 on 16 GB | **~3x** (13.3 s → 4.2–4.4 s): BF16 doesn't fit and needs offload; INT8/FP4 GEMMs are 3.6–5.7x faster |
| Best on the 5060 Ti | **Comfy-Org int8_convrot (W8A8)**: 0.52 s/step, 5.1 s/img, nearly identical to BF16 (30.4 dB) |
| Nunchaku SVDQuant FP4 on the 5060 Ti | 0.545 s/step, **no faster than int8**, and drifts more (18.6 dB) |
| Nunchaku SVDQuant INT4 on the RTX 6000 Ada | **0.25 s/step, 2.34 s/img: 2.6x Ada BF16** (0.64 s/step) and 2.2x the 5060 Ti; 20.1 dB vs Ada BF16 |
| Same seed, different GPU | BF16 on the 5060 Ti vs BF16 on the Ada: **13.4 dB**. Compare quality only within one GPU. |
| Not sped up by anything here | VAE decode (0.75–0.9 s per image on the 5060 Ti), attention/elementwise ops (~0.2 s/step), text encoding |

## Which stages got faster (Qwen-Image 2.1 Turbo, 1024², 8 steps, batch 1)

| Stage | Before | After | Speedup | What did it |
|---|---|---|---|---|
| Denoising, 5060 Ti | 13.3 s (BF16 + offload) | 4.2 s (int8_convrot) / 4.4 s (Nunchaku FP4) | **~3x** | the model fits in VRAM, plus quantized activations (INT8/FP4 GEMMs) |
| One linear layer (4096 tok, 4096→24576) | 16.7 ms BF16 (49 TFLOPS) | 4.6 ms INT8 (178) / 2.9 ms NVFP4 (~290) | **3.6x / 5.7x** | INT8 and FP4 tensor cores |
| Denoising, Ada | 5.14 s (BF16) | 3.90 s (FP8) / 1.99 s (Nunchaku INT4) | 1.3x / **2.6x** | INT4 tensor cores (sm_89) |
| Denoising, Ada vs 5060 Ti (Nunchaku) | 4.36 s (FP4) | 1.99 s (INT4) | **2.2x** | bigger GPU |
| VAE decode, Ada vs 5060 Ti | 0.89–0.92 s | 0.31–0.34 s | 2.7–2.9x | bigger GPU only; no format change helps |
| Model load (diffusers) | 10.2 s (BF16) | 5.6 s (Nunchaku FP4) | 1.8x | 4.35 GB instead of 14.2 GB |
| Image save, per prompt | 147–577 ms (PIL) | 14–51 ms (Rust) | **~10x** | `fastsave` (fdeflate PNG / lossless WebP) |
| Bulk save | 71 img/s | 1,894 img/s | **26x** | Rust + GIL released + 16 threads |
| VAE decode on the 5060 Ti | 0.75–0.92 s | unchanged | — | ~15–18% of every image now; the next target |
| Text encoder (Qwen3-VL 8B) | — | unchanged | — | 17.5 GB BF16 doesn't fit 16 GB. ComfyUI runs an int8 copy on the GPU; the diffusers runs used CPU-cached embeddings (~5 s/prompt) |

## Repository layout

```
fastsave/          Rust PyO3 module (abi3, Python >= 3.10): png (fdeflate), mtpng, image-webp lossless,
                   jpeg-encoder, float->u8, rayon batch save. Every call releases the GIL.
comfy_fastsave/    ComfyUI node "FastSaveImage": drop-in for SaveImage, keeps prompt/workflow tEXt chunks,
                   formats png_fast | webp_lossless | pil_png4, optional background saving
bench/
  common.py          paths (env-configurable) + ComfyUI API graphs (Qwen-Image 2.1 Turbo, FLUX.2 klein)
  png_bench.py       Exp 1: baseline PNG/JPEG/WebP timings (PIL, OpenCV, fpng)
  encoders.py        Exp 2: encoder shootout + lossless round-trip check + GIL scaling test
  e2e.py             Exp 3: end-to-end ComfyUI runs, per-node timings over the websocket
  comfy_t2i.py       Exp 3b: int8 text-to-image baseline
  bulk.py            Exp 4: bulk save throughput
  qwen_embed.py      caches Qwen3-VL prompt embeddings on the CPU (prompts in prompts.py)
  qwen_bench.py      Exp 5: diffusers runs (bf16 | bf16-offload | fp8 | nunchaku), per-stage CUDA timing
  quantize_comfy.py  Exp 6: builds NVFP4 / ConvRot-W4A4 ComfyUI checkpoints with comfy_kitchen
  comfy_variants.py  Exp 6: weight-format comparison inside ComfyUI
  kernel_micro.py    Exp 7: raw GEMM vs activation-quant per format (comfy_kitchen)
  layer_micro.py     Exp 7: per-layer dispatch through ComfyUI quantized tensors
  quality.py         PSNR / SSIM against a reference variant (same prompts and seeds)
  dl.py, pdl.sh      Hugging Face snapshot download / parallel ranged download
results/           raw numbers (*.txt, *.json, *.jsonl) and contact sheets (*.jpg). Generated PNGs are not committed.
```

## Exp 1–2: encoding a generated image on the CPU

Single thread on the i5-14400F. Real images are Qwen-Image outputs (832×1248 / 1248×1872), and every lossless output
was decoded and checked to be pixel-identical. Raw output: `results/encoders.txt`.

| Encoder | ms (832×1248 / 1248×1872) | MB | Notes |
|---|---|---|---|
| PIL PNG level 4 (ComfyUI SaveImage) | 150 / 278 | 1.32 / 3.07 | |
| PIL PNG level 6 (PIL default) | 419 / 750 | 1.30 / 2.94 | real images compress much harder than synthetic ones (124 ms) |
| OpenCV PNG level 1 | 58 / 122 | 1.44 / 3.12 | |
| fpng (C++) | 3.0 / 8.3 | 1.58 / 3.63 | holds the GIL: 4 threads run at **0.33x** serial speed |
| **Rust PNG, fdeflate + Up filter** | **4.4 / 11.9** | 1.46 / 3.55 | GIL released: 4.28x on 4 threads |
| Rust PNG, fdeflate + Paeth | 5.0 / 12.5 | 1.38 / 3.25 | |
| **Rust lossless WebP** | **5.9 / 15.2** | **1.13 / 2.23** | smallest lossless option |
| Rust mtpng (zlib, 4–8 threads) | 65 / 104–124 | ≈ PIL | not worth it |
| PIL JPEG q95 | 2.9 / 6.9 | 0.23 / 0.63 | lossy; libjpeg-turbo |
| Rust jpeg-encoder q95 | 10 / 22 | 0.28 / 0.73 | 2–3x slower than libjpeg-turbo |

float→uint8: numpy 2.7 ms, ComfyUI's clip+astype 5.5 ms, Rust rayon 0.4 ms. The ComfyUI node does the conversion on
the GPU and copies uint8 (a quarter of the bytes) to the host, in 1.6–4.8 ms.

## Exp 3: saving inside real generations (ComfyUI, 5060 Ti)

| Model, resolution, batch | s/img | Sampling | VAE | Save: stock → Rust → Rust background | Throughput gain |
|---|---|---|---|---|---|
| FLUX.2 klein 9B Q8 GGUF, 4 steps, 1024², bs1 | 15.7 | 15.2 s | 0.36 s | 147 → 14 → 5 ms | +0.7% |
| Qwen-Image 2.1 Turbo int8, 8 steps, 1024², bs4 (edit mode) | 6.6 | 22.7 s / 4 | 3.37 s / 4 | 577 → 51 → 30 ms | +2.4% |
| Qwen-Image 2.1 Turbo int8, 8 steps, 1248×1872, bs1 (edit mode) | 14.4 | 12.7 s | 1.67 s | 324 → 34 → 16 ms | +2.5% |
| Qwen-Image 2.1 Turbo int8, 8 steps, 1024², bs1 (t2i) | 4.9 | 4.09 s | 0.75 s | — | — |

Batching 4 images gives no throughput gain at 1024² (5.1 vs 4.9 s/img), because the card is compute-bound.

## Exp 4: bulk saving (138 real 832×1248 images held in RAM; writes land in the page cache)

| | img/s | Total MB |
|---|---|---|
| PIL PNG level 4, serial | 7.2 | 193 |
| PIL PNG level 4, 16 threads | 71 | 193 |
| Rust PNG fast, serial | 158 | 230 |
| **Rust PNG fast, 16 threads** | **1,894** | 230 |
| Rust lossless WebP, 16 threads | 1,293 | **172** |
| Rust `save_batch_f32` (rayon, float input) | 1,099 | — |

## Exp 5–6: weight formats for Qwen-Image 2.1 Turbo (text-to-image, 1024², 8 steps, 8 fixed prompts and seeds)

PSNR and SSIM are measured against BF16 with the same prompt and seed. They measure **drift from the BF16 image**, not
image quality: around 19 dB the composition changes but the images still look clean. Sheets: `results/comfy_q_sheet.jpg`
(ComfyUI formats), `results/nunchaku_sheet.jpg` (diffusers / Nunchaku) and `results/ada_sheet.jpg` (Ada formats + cross-GPU).

**Inside ComfyUI (comfy_kitchen kernels), RTX 5060 Ti**

| Variant | File | s/step | s/img (incl. VAE) | PSNR | SSIM |
|---|---|---|---|---|---|
| BF16 (doesn't fit; partial offload) | 14.2 GB | 1.52 | 13.1 | reference | reference |
| **int8_convrot** (Comfy-Org, W8A8 INT8) | 7.3 GB | **0.52** | **5.09** | **30.4** | **0.946** |
| NVFP4, round-to-nearest (built here) | 4.2 GB | 0.57 | 5.47 | 18.8 | 0.790 |
| INT4 ConvRot W4A4 (built here) | 3.8 GB | 0.69 | 6.45 | 18.5 | 0.779 |
| FP8 `fp8_e4m3fn_fast` | from BF16 | 0.69 | 6.46 | 23.4 | 0.867 |

**diffusers, with precomputed text embeddings**

| Variant | GPU | s/step | Denoise | VAE | s/img | Peak VRAM | PSNR | SSIM |
|---|---|---|---|---|---|---|---|---|
| BF16 + group offload (CUDA streams) | 5060 Ti | 1.66 | 13.26 s | 0.89 s | 14.16 | 7.2 GB | reference | reference |
| FP8 W8A8, torchao (eager) | 5060 Ti | 1.47 | 11.73 s | 0.89 s | 12.62 | 14.0 GB | 27.8 | 0.928 |
| **Nunchaku SVDQuant FP4 (r32)** | 5060 Ti | **0.545** | 4.36 s | 0.92 s | **5.28** | 11.6 GB | 18.6 | 0.800 |
| BF16 (fully on GPU) | RTX 6000 Ada | 0.642 | 5.14 s | 0.31 s | 5.45 | 20.5 GB | Ada reference | Ada reference |
| FP8 W8A8, torchao (eager) | RTX 6000 Ada | 0.488 | 3.90 s | 0.31 s | 4.21 | 14.0 GB | 27.9† | 0.924† |
| **Nunchaku SVDQuant INT4 (r32)** | RTX 6000 Ada | **0.249** | 1.99 s | 0.34 s | **2.34** | 11.4 GB | 20.1† | 0.812† |

† compared with BF16 on the Ada. **Cross-GPU comparisons don't work:** with the same seed and embeddings, BF16 on the
5060 Ti vs BF16 on the Ada gives only 13.4 dB / SSIM 0.57 (`results/ada_sheet.jpg`). The two GPUs' kernels round
differently and the 8-step sampler amplifies it. Ada runs: INT4 while another user's job held ~34 GB (GPU 93% busy);
BF16/FP8 later on an idle GPU.

**Per-layer kernels on the 5060 Ti** (`results/kernel_micro_5060ti.txt`; 4096 tokens × 4096→24576, the Qwen gate_up layer)

| Path | ms | Effective TFLOPS |
|---|---|---|
| BF16 `F.linear` | 16.7 | 49 |
| INT8 `int8_linear` (incl. activation quant) | 4.6 | 178 |
| FP8 `_scaled_mm` (GEMM only) | 4.7 | 175 |
| NVFP4 `scaled_mm_nvfp4` (GEMM only) | 2.6 | 317 |
| └ dynamic NVFP4 activation quant | +0.33 | |
| INT4 ConvRot `convrot_w4a4_linear` | 5.3 | 156 |

**Findings**
1. **Fitting in VRAM is the first 3x.** On 16 GB, BF16 (14.2 GB of weights) has to stream over PCIe every step
   (1.5–1.7 s/step). Any format that keeps the model on the GPU brings it to 0.52–0.69 s/step.
2. **On sm_120, FP4 tensor cores are 1.6x faster than INT8 per layer, but not end to end.** Even Nunchaku FP4 ends up
   at INT8 speed. The linears are only ~0.24–0.32 s of each step; the remaining ~0.2 s is attention, norms and
   modulation, which no weight format touches. ComfyUI's INT8 path also has fused kernels (SwiGLU folded into the
   quantized GEMM, `int8_linear_*modulated`) that its NVFP4 path lacks. That last point comes from reading the code; I didn't profile it.
3. **Comfy-Org's `int8_convrot` is already W8A8** (rotated, quantized activations), so it's a strong baseline:
   fastest on this card and nearly identical to BF16.
4. **4-bit drifts, by about the same amount everywhere:** SVDQuant FP4 18.6 dB (5060 Ti), SVDQuant INT4 20.1 dB (Ada), plain
   round-to-nearest NVFP4 18.8 dB. SVDQuant shows no clear fidelity advantage on this model. Fine for exploration
   and previews; not for seed-reproducible work.
5. **On Ada, 4-bit pays off: Nunchaku INT4 is 2.6x BF16 and 2x FP8 end to end** (the sm_89 INT4 tensor cores),
   unlike FP4 on the 5060 Ti. torchao FP8 gives 1.3x there.
6. **INT4 ConvRot is slower than INT8 on sm_120.** Blackwell consumer cards have no fast INT4 MMA, so INT4 is for Ada and older.
7. **FP8 via torchao without compile barely helps on the 5060 Ti** (1.47 vs 1.66 s/step; 1.3x on Ada). The per-call activation quantization eats the gain.
8. **Next targets:** VAE decode (~15–18% of each image), attention (comfy_kitchen INT8 attention exists, but
   checkpoints must opt in), and SVDQuant inside ComfyUI (comfy_kitchen ships `scaled_mm_svdquant_w4a4`).

**Recommendation:** on a 16 GB Blackwell card, use int8_convrot. Use Nunchaku 4-bit when you need the VRAM
(4.35 GB transformer). On Ada, Nunchaku INT4 is the fastest option (2.6x BF16) if ~20 dB drift is acceptable.

## Reproducing

```bash
# Rust module (fastsave); target-cpu=native is set in fastsave/.cargo/config.toml
uv venv .venv && uv pip install -p .venv/bin/python numpy pillow opencv-python-headless fpng maturin websocket-client huggingface_hub scikit-image
cd fastsave && env -u CONDA_PREFIX VIRTUAL_ENV=../.venv ../.venv/bin/maturin develop --release --uv && cd ..
# (for other environments: maturin build --release -o dist, then pip install the wheel)

# ComfyUI node: install the wheel into ComfyUI's venv, then link the node
ln -s "$PWD/comfy_fastsave" "$COMFY_DIR/custom_nodes/comfy_fastsave"
FASTSAVE_LOG=$PWD/results/fastsave_node.jsonl python main.py   # in $COMFY_DIR

# Exp 1-4
.venv/bin/python bench/png_bench.py
REAL_IMAGES_DIR=/path/to/generated/pngs .venv/bin/python bench/encoders.py
.venv/bin/python bench/e2e.py qwen21_turbo 1024 1024 1 4      # ComfyUI running
REAL_IMAGES_DIR=/path/to/generated/pngs .venv/bin/python bench/bulk.py /tmp/bulk_out

# Exp 5: diffusers + Nunchaku (separate venv; nunchaku wheel from tonera/vitoom-nunchaku, matching torch/CUDA/Python)
uv venv -p 3.12 .venv-nq
uv pip install -p .venv-nq/bin/python "torch==2.14.*" "torchvision==0.29.*" --index-url https://download.pytorch.org/whl/cu130
uv pip install -p .venv-nq/bin/python "git+https://github.com/huggingface/diffusers.git" transformers accelerate torchao scikit-image
uv pip install -p .venv-nq/bin/python nunchaku-1.4.1+cu13.0torch2.14-cp312-cp312-linux_x86_64.whl
.venv-nq/bin/python bench/qwen_embed.py                  # CPU, ~5 s/prompt, needs ~20 GB RAM
.venv-nq/bin/python bench/qwen_bench.py nunchaku         # also: bf16 | bf16-offload | fp8 [--compile]
.venv-nq/bin/python bench/quality.py results/qwen bf16-offload_1024

# Exp 6-7: run from $COMFY_DIR with ComfyUI's python
python /path/to/rust-image/bench/quantize_comfy.py nvfp4          # or convrot_w4a4; needs qwen_image_2.1_turbo_bf16
.venv/bin/python bench/comfy_variants.py "qwen_image_2.1_turbo_nvfp4_local.safetensors:default:nvfp4"
python /path/to/rust-image/bench/kernel_micro.py
```

Models used (not included; check each license): Comfy-Org/Qwen-Image-2.1 (BF16, int8_convrot, VAE, Qwen3-VL text encoder),
tonera/Qwen-Image-2.1-Turbo-Nunchaku (SVDQuant FP4/INT4; Qwen Research License), FLUX.2 klein 9B GGUF.

## Caveats

- One machine per GPU, median of 3–8 prompts. The Ada card is shared; the INT4 run overlapped another user's job.
- PSNR/SSIM are only meaningful within one GPU (see the cross-GPU row).
- The Nunchaku wheel is a community build (tonera/vitoom-nunchaku) for torch 2.14 / CUDA 13.0, not an official release.
- The NVFP4 and ConvRot-W4A4 checkpoints in Exp 6 are my own round-to-nearest conversions, not official releases.
- `fastsave` is built with `target-cpu=native`. Remove `fastsave/.cargo/config.toml` for a portable build.
- WebP output from the ComfyUI node carries no prompt/workflow metadata yet.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
