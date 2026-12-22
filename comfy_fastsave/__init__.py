"""FastSaveImage: drop-in SaveImage replacement backed by the Rust `fastsave` module.

- png_fast: png crate + fdeflate, Up filter, keeps ComfyUI's prompt/workflow tEXt chunks
- webp_lossless: image-webp lossless (smaller than PIL PNG, no metadata)
- pil_png4: exactly what stock SaveImage does (for A/B)
- background=True: encoding runs on a thread pool after the node returns (Rust releases the GIL),
  so the next prompt's sampling overlaps with the save.
Per-image stage timings are appended to $FASTSAVE_LOG (jsonl) when set.
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
import fastsave

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fastsave")
_LOG = os.environ.get("FASTSAVE_LOG")


def _log(rec):
    if _LOG:
        with open(_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _encode(u8, path, fmt, text):
    t = time.perf_counter()
    if fmt == "pil_png4":
        meta = PngInfo()
        for k, v in text:
            meta.add_text(k, v)
        Image.fromarray(u8).save(path, pnginfo=meta, compress_level=4)
        n = os.path.getsize(path)
    elif fmt == "webp_lossless":
        n = fastsave.save(u8, path, format="webp")
    else:
        n = fastsave.save(u8, path, format="png", compression="fast", filter="up", text=text)
    return (time.perf_counter() - t) * 1e3, n


class FastSaveImage:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "format": (["png_fast", "webp_lossless", "pil_png4"],),
                "background": ("BOOLEAN", {"default": False}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def save(self, images, filename_prefix, format, background, prompt=None, extra_pnginfo=None):
        t0 = time.perf_counter()
        out_dir, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir, images[0].shape[1], images[0].shape[0])
        # float->uint8 on the GPU, then one D2H copy of 1/4 the bytes (vs Comfy's float32 .cpu())
        u8_all = (images.clamp(0, 1) * 255).round_().to(torch.uint8).cpu().numpy()
        t_conv = (time.perf_counter() - t0) * 1e3
        text = []
        if format != "webp_lossless":
            if prompt is not None:
                text.append(("prompt", json.dumps(prompt)))
            for k, v in (extra_pnginfo or {}).items():
                text.append((k, json.dumps(v)))
        ext = "webp" if format == "webp_lossless" else "png"
        results, futs = [], []
        for b, u8 in enumerate(u8_all):
            file = f"{filename.replace('%batch_num%', str(b))}_{counter:05}_.{ext}"
            path = os.path.join(out_dir, file)
            if background:
                futs.append(_POOL.submit(_encode, np.ascontiguousarray(u8), path, format, text))
            else:
                ms, n = _encode(np.ascontiguousarray(u8), path, format, text)
                _log(dict(fmt=format, bg=False, enc_ms=ms, bytes=n, h=u8.shape[0], w=u8.shape[1]))
            results.append({"filename": file, "subfolder": subfolder, "type": "output"})
            counter += 1
        for f in futs:
            f.add_done_callback(lambda f: _log(dict(fmt=format, bg=True, enc_ms=f.result()[0], bytes=f.result()[1])))
        _log(dict(fmt=format, bg=background, node_ms=(time.perf_counter() - t0) * 1e3, conv_d2h_ms=t_conv, batch=len(u8_all)))
        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {"FastSaveImage": FastSaveImage}
NODE_DISPLAY_NAME_MAPPINGS = {"FastSaveImage": "Save Image (fast, Rust)"}
