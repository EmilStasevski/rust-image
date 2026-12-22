"""int8 baseline: Qwen-Image 2.1 Turbo int8_convrot in ComfyUI, text-to-image, 8 steps.
  comfy_t2i.py RES BATCH N"""
import os, sys
sys.argv = [sys.argv[0], "qwen21_t2i", sys.argv[1], sys.argv[1], sys.argv[2], sys.argv[3], "fast png (rust)"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e, common as W

def qwen21_t2i(ref, prompt, Wd, H, seed, prefix):
    return W.qwen21_turbo(None, prompt, Wd, H, seed, prefix)
W.MODELS["qwen21_t2i"] = qwen21_t2i
e2e.main()
