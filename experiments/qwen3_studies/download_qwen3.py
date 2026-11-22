"""Download Qwen/Qwen3-1.7B (and optionally Qwen/Qwen3-4B) locally for the thesis pilot studies."""
import os
import sys
import time
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def download(repo_id):
    name = repo_id.split("/")[-1]
    local_dir = os.path.join(MODELS_DIR, name)
    t0 = time.time()
    print(f"Downloading {repo_id} -> {local_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab*", "merges*"],
    )
    print(f"Done {repo_id} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["Qwen/Qwen3-1.7B"]
    for repo in targets:
        download(repo)
