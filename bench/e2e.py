"""Experiment 3: end-to-end generation on the RTX 5060 Ti via ComfyUI, comparing save paths.

For each (model, resolution, batch) and save variant, queue N prompts back-to-back (new seed each,
so sampler/VAE/save re-run while loaders + text encoder stay cached) and record:
  - per-node wall time from websocket 'executing' events
  - total wall time / images per second (throughput incl. overlap from background saving)
Usage: e2e.py MODEL W H BATCH N
"""
import json, os, sys, time, uuid, urllib.request
import websocket

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as W

COMFY = W.COMFY_URL
LOG = str(W.RESULTS / "fastsave_node.jsonl")  # start ComfyUI with FASTSAVE_LOG set to this path
REF = W.E2E_REF_IMAGE  # None -> text-to-image
PROMPT = ("A woman in an elegant black evening dress standing on a Paris street at dusk, "
          "full body, cinematic light, 35mm photo, high detail")

SAVES = {
    "stock SaveImage (PIL lvl4)": lambda src: {"class_type": "SaveImage", "inputs": {"images": [src, 0], "filename_prefix": "e2e/stock"}},
    "fast pil_png4": lambda src: {"class_type": "FastSaveImage", "inputs": {"images": [src, 0], "filename_prefix": "e2e/pil4", "format": "pil_png4", "background": False}},
    "fast png (rust)": lambda src: {"class_type": "FastSaveImage", "inputs": {"images": [src, 0], "filename_prefix": "e2e/png", "format": "png_fast", "background": False}},
    "fast webp-ll (rust)": lambda src: {"class_type": "FastSaveImage", "inputs": {"images": [src, 0], "filename_prefix": "e2e/webp", "format": "webp_lossless", "background": False}},
    "fast png (rust) bg": lambda src: {"class_type": "FastSaveImage", "inputs": {"images": [src, 0], "filename_prefix": "e2e/pngbg", "format": "png_fast", "background": True}},
    "pil_png4 bg": lambda src: {"class_type": "FastSaveImage", "inputs": {"images": [src, 0], "filename_prefix": "e2e/pil4bg", "format": "pil_png4", "background": True}},
}


def post(path, data):
    req = urllib.request.Request(f"http://{COMFY}{path}", data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read() or b"{}")


def graph(model, w, h, bs, seed, save_key):
    g = W.MODELS[model](REF, PROMPT, w, h, seed, "e2e/x")
    g["lat"]["inputs"]["batch_size"] = bs
    g["save"] = SAVES[save_key]("dec")
    return g


def run(model, w, h, bs, n, save_key, seed0, ws, cid):
    pids = [post("/prompt", {"prompt": graph(model, w, h, bs, seed0 + i, save_key), "client_id": cid})["prompt_id"] for i in range(n)]
    t_start = time.perf_counter()
    node_ms, cur, t_cur, done = {}, None, None, set()
    while len(done) < n:
        m = ws.recv()
        if not isinstance(m, str):
            continue
        m = json.loads(m)
        if m["type"] not in ("executing", "executed") or m["data"].get("prompt_id") not in pids:
            continue
        now = time.perf_counter()
        if m["type"] == "executed":  # output node finished: close it, the rest is Comfy bookkeeping
            node_ms.setdefault(m["data"]["node"], []).append((now - t_cur) * 1e3)
            cur, t_cur = "_post", now
            continue
        if cur is not None:
            node_ms.setdefault(cur, []).append((now - t_cur) * 1e3)
        cur, t_cur = m["data"]["node"], now
        if cur is None:
            done.add(m["data"]["prompt_id"])
    wall = time.perf_counter() - t_start
    return wall, node_ms


def main():
    model, w, h, bs, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    variants = sys.argv[6].split(",") if len(sys.argv) > 6 else list(SAVES)
    cid = str(uuid.uuid4())
    ws = websocket.create_connection(f"ws://{COMFY}/ws?clientId={cid}", timeout=1800)
    # warm-up: load models, compile kernels
    run(model, w, h, bs, 1, "fast png (rust)", 999, ws, cid)
    out = []
    print(f"\n### {model} {w}x{h} bs={bs}, {n} prompts per variant")
    print(f"{'save variant':28s} {'img/s':>6s} {'s/img':>6s} {'sample':>7s} {'vaedec':>7s} {'save':>7s} {'post':>6s}  (median ms per prompt)")
    for i, key in enumerate(variants):
        nlines = sum(1 for _ in open(LOG)) if os.path.exists(LOG) else 0
        wall, nm = run(model, w, h, bs, n, key, 1000 * (i + 1), ws, cid)
        med = lambda k: sorted(nm.get(k, [0]))[len(nm.get(k, [0])) // 2]
        # background saves: wait until all their encode records landed, count that tail in wall time
        if key.endswith("bg"):
            t0 = time.perf_counter()
            while sum(1 for l in open(LOG) if '"enc_ms"' in l) - sum(1 for l in list(open(LOG))[:nlines] if '"enc_ms"' in l) < n * bs:
                time.sleep(0.01)
            wall += time.perf_counter() - t0
        imgs = n * bs
        r = dict(model=model, w=w, h=h, bs=bs, n=n, variant=key, wall_s=wall, img_per_s=imgs / wall,
                 sample_ms=med("run"), vae_ms=med("dec"), save_ms=med("save"), post_ms=med("_post"))
        out.append(r)
        print(f"{key:28s} {imgs/wall:6.3f} {wall/imgs:6.2f} {r['sample_ms']:7.0f} {r['vae_ms']:7.0f} {r['save_ms']:7.0f} {r['post_ms']:6.0f}")
    with open(W.RESULTS / "e2e.jsonl", "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
