"""Downloads every species' transformers weights and the orchestrator GGUF into the Hugging Face cache.

    uv run python scripts/download_models.py            # everything
    uv run python scripts/download_models.py phi smol   # only these species
    uv run python scripts/download_models.py orch       # only the orchestrator

Downloads resume: finished files are kept.
"""
import sys

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, ".")
from village.models.registry import ORCH_FILE, ORCH_REPO, SPECIES  # noqa: E402


def main(argv):
    want = argv or list(SPECIES) + ["orch"]
    for key in want:
        if key == "orch":
            print(f"[orch] {ORCH_REPO}/{ORCH_FILE}", flush=True)
            print("   ->", hf_hub_download(ORCH_REPO, ORCH_FILE), flush=True)
            continue
        sp = SPECIES[key]
        print(f"[{key}] {sp.repo}", flush=True)
        print("   ->", snapshot_download(sp.repo, allow_patterns=sp.files), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
