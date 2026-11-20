"""Download Qwen/Qwen2.5-3B-Instruct weights and tokenizer locally into the pilot workspace."""
import os
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(ROOT, "models", "Qwen2.5-3B-Instruct")
os.makedirs(DEST, exist_ok=True)

path = snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    local_dir=DEST,
    allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                    "generation_config.json", "*.safetensors", "*.safetensors.index.json"],
)
print("Downloaded to:", path)
for name in sorted(os.listdir(DEST)):
    fp = os.path.join(DEST, name)
    if os.path.isfile(fp):
        print(f"  {name:40s} {os.path.getsize(fp)/1e6:8.1f} MB")
