import sys, os
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
repo, local = sys.argv[1], (sys.argv[3] if len(sys.argv) > 3 else None)
p = snapshot_download(repo, allow_patterns=sys.argv[2].split(","), local_dir=local)
print("DONE", p)
