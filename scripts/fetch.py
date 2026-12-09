"""Downloads candidate repos (weights, config, tokenizer) into the Hugging Face cache.

    uv run python scripts/fetch.py <repo> [<repo> ...]
"""
import sys

from huggingface_hub import snapshot_download

PATTERNS = ["*.json", "*.jinja", "*.txt", "*.model", "model*.safetensors"]

for repo in sys.argv[1:]:
    print(repo, flush=True)
    try:
        print("  ->", snapshot_download(repo, allow_patterns=PATTERNS), flush=True)
    except Exception as e:   # one unreachable repo must not stop the queue
        print("  ERR", repr(e)[:200], flush=True)
print("done", flush=True)
