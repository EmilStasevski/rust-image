"""Shared paths and ComfyUI API graphs for the benchmarks.

Environment variables:
  COMFY_DIR        ComfyUI checkout (default ~/ComfyUI); outputs are read from $COMFY_DIR/output
  COMFY_URL        host:port of a running ComfyUI (default 127.0.0.1:8188)
  REAL_IMAGES_DIR  folder of real generated PNGs for the encoder benchmarks (optional)
  E2E_REF_IMAGE    image in $COMFY_DIR/input to use as an edit reference in e2e.py (optional; t2i if unset)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
COMFY_DIR = Path(os.environ.get("COMFY_DIR", Path.home() / "ComfyUI"))
COMFY_OUT = COMFY_DIR / "output"
COMFY_URL = os.environ.get("COMFY_URL", "127.0.0.1:8188")
REAL_IMAGES_DIR = os.environ.get("REAL_IMAGES_DIR")
E2E_REF_IMAGE = os.environ.get("E2E_REF_IMAGE")


def _save(g, src, prefix):
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": [src, 0], "filename_prefix": prefix}}
    return g


def qwen21_turbo(ref, prompt, W, H, seed, prefix):
    """Qwen-Image 2.1 Turbo (7B, int8_convrot), 8 steps, cfg 1 (Comfy-Org template). ref=None -> text-to-image."""
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_turbo_int8_convrot.safetensors", "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "enc": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "negative_prompt": "", "resolution": 1024}},
        "cache": {"class_type": "QwenImage21Cache", "inputs": {"model": ["unet", 0], "device": "auto", "dtype": "default"}},
        "lat": {"class_type": "EmptyLatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
        "guider": {"class_type": "CFGGuider", "inputs": {"model": ["cache", 0], "positive": ["enc", 0], "negative": ["enc", 1], "cfg": 1.0}},
        "sig": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"}},
        "smp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "run": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["smp", 0], "sigmas": ["sig", 0], "latent_image": ["lat", 0]}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["run", 0], "vae": ["vae", 0]}},
    }
    if ref:
        g["img"] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        g["enc"]["inputs"]["images.image_1"] = ["img", 0]
    return _save(g, "dec", prefix)


def flux2_klein9b(ref, prompt, W, H, seed, prefix):
    """FLUX.2 klein 9B distilled (GGUF Q8, needs ComfyUI-GGUF), 4 steps, cfg 1 (Comfy-Org template). ref=None -> t2i."""
    g = {
        "unet": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux-2-klein-9b-Q8_0.gguf"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_8b_fp8mixed.safetensors", "type": "flux2", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "pos0": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}},
        "neg0": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos0", 0]}},
        "lat": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
        "sig": {"class_type": "Flux2Scheduler", "inputs": {"steps": 4, "width": W, "height": H}},
        "guider": {"class_type": "CFGGuider", "inputs": {"model": ["unet", 0], "positive": ["pos0", 0], "negative": ["neg0", 0], "cfg": 1.0}},
        "smp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "run": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["smp", 0], "sigmas": ["sig", 0], "latent_image": ["lat", 0]}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["run", 0], "vae": ["vae", 0]}},
    }
    if ref:
        g["img"] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        g["scale"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["img", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 1}}
        g["venc"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["scale", 0], "vae": ["vae", 0]}}
        g["pos"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["pos0", 0], "latent": ["venc", 0]}}
        g["neg"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["neg0", 0], "latent": ["venc", 0]}}
        g["guider"]["inputs"].update(positive=["pos", 0], negative=["neg", 0])
    return _save(g, "dec", prefix)


MODELS = {"qwen21_turbo": qwen21_turbo, "flux2_klein9b": flux2_klein9b}
