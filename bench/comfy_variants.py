"""Experiment 6: Qwen-Image 2.1 Turbo weight formats inside ComfyUI (native comfy_kitchen kernels).
Same 8 prompts + seeds per variant, t2i 1024², 8 steps. Per-node timings from the websocket;
outputs (lossless PNG via FastSaveImage) are copied to results/comfy_q/<variant>/ for PSNR/SSIM.
  comfy_variants.py VARIANT[,VARIANT...]     VARIANT = unet_file:weight_dtype:label
"""
import json, os, shutil, sys, time, uuid, urllib.request
import websocket

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as W
from prompts import PROMPTS  # same prompt set as the diffusers runs

COMFY = W.COMFY_URL
OUT = str(W.RESULTS / "comfy_q")
COUT = str(W.COMFY_OUT)


def graph(unet, wdtype, prompt, seed, label):
    g = W.qwen21_turbo(None, prompt, 1024, 1024, seed, "q")
    g["unet"]["inputs"].update(unet_name=unet, weight_dtype=wdtype)
    g["save"] = {"class_type": "FastSaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": f"cq/{label}",
                                                           "format": "png_fast", "background": False}}
    return g


def post(path, data):
    req = urllib.request.Request(f"http://{COMFY}{path}", data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read() or b"{}")


def run_one(ws, cid, g):
    pid = post("/prompt", {"prompt": g, "client_id": cid})["prompt_id"]
    times, cur, t_cur, files = {}, None, None, []
    while True:
        m = ws.recv()
        if not isinstance(m, str):
            continue
        m = json.loads(m)
        d = m.get("data", {})
        if d.get("prompt_id") != pid:
            continue
        now = time.perf_counter()
        if m["type"] == "execution_error":
            raise RuntimeError(json.dumps(d)[:1500])
        if m["type"] == "executed":
            files += [i for i in d["output"].get("images", [])]
        if m["type"] == "executing":
            if cur is not None:
                times[cur] = (now - t_cur) * 1e3
            cur, t_cur = d["node"], now
            if cur is None:
                return times, files


def main():
    cid = str(uuid.uuid4())
    ws = websocket.create_connection(f"ws://{COMFY}/ws?clientId={cid}", timeout=3600)
    for v in sys.argv[1].split(","):
        unet, wdtype, label = v.split(":")
        os.makedirs(f"{OUT}/{label}", exist_ok=True)
        post("/free", {"unload_models": True, "free_memory": True}); time.sleep(3)
        t = time.perf_counter()
        run_one(ws, cid, graph(unet, wdtype, "warm-up image of a tree", 7, label))  # load + warm-up
        load_s = time.perf_counter() - t
        rows = []
        for i, p in enumerate(PROMPTS):
            tm, files = run_one(ws, cid, graph(unet, wdtype, p, 1234 + i, label))
            rows.append(tm)
            f = files[0]
            shutil.copy(os.path.join(COUT, f["subfolder"], f["filename"]), f"{OUT}/{label}/{i:02d}.png")
        med = lambda k: sorted(r.get(k, 0) for r in rows)[len(rows) // 2]
        rec = dict(gpu=os.environ.get("GPU_NAME", "RTX 5060 Ti"), variant=label, unet=unet, weight_dtype=wdtype,
                   first_run_s=load_s, sample_ms=med("run"), step_ms=med("run") / 8, vae_ms=med("dec"),
                   s_per_img=(med("run") + med("dec") + med("save")) / 1e3)
        print(json.dumps(rec), flush=True)
        with open(f"{OUT}/bench.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
